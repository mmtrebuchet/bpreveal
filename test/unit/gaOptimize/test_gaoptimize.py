#!/usr/bin/env python3
"""Check the pure functions in bpreveal.gaOptimize that underpin sequence design.

Made with an AI tool (Claude Code).

Covers the corruptor-application state machine (``Organism.getSequence``), the
``useLegacyLogic`` flag and its propagation through the GA, the validity rules
(``validCorruptorList``), the persistence round-trips (``stringToCorruptorList`` /
``corruptorsToArray`` / ``arrayToCorruptors``), and candidate enumeration
(``getCandidateCorruptorList``). Expected values are hand-derived from the wild-type sequence
and cross-checked against the implementation.

IMPORTANT — the ``getSequence`` cases below encode a **backward-compatibility contract**, not
just current behavior. A corruptor/mutation string maps to exactly one mutated sequence, and
users load old mutation strings expecting the same result. If a test here fails, the mutation
semantics changed and *that* is the bug — do not "fix" the test.

Since 5.3.0 (commit 2620d97) ``Organism`` and ``Population`` take a required keyword
``useLegacyLogic``, and the two settings place insertions differently:

* ``useLegacyLogic=True`` reproduces pre-5.3.0 sequences, and BPReveal promises to keep it
  forever. An insertion at an unmutated locus lands *before* the locus base, until the first
  SNP or deletion anywhere upstream; from then on (and at a SNP'd locus) it lands *after*.
  (The 5.3.0 docstrings from bf0dca9 described only the per-locus half of this; the full
  rule was worked out on 2026-11-02.) ``TestGetSequenceLegacy`` pins it.
* ``useLegacyLogic=False``: every insertion lands immediately *after* its locus base (after the
  SNP'd base if the locus also has a SNP). ``TestGetSequenceFixed`` pins it. Per
  ``doc/text/breakingChanges.rst`` this becomes the default in 7.0.0.

SNPs and deletions are placed identically by both; those cases run under both settings via
``_SharedGetSequenceCases``. ``TestGetSequenceAgainstReference`` checks both settings against an
independent locus-by-locus implementation on random corruptor lists, including ``r``/``ř``.

Edited 2026-11-23 with Claude Code (Opus 5.5): ``TestValidCorruptorList`` follows 3be9c14,
where insertions at one locus keep their order instead of being sorted by code point
(review item G20). ``test_same_locus_letters_must_be_in_ord_order`` was replaced by
``test_insertions_at_one_locus_are_valid_in_any_order`` and
``test_snp_must_come_before_insertions_at_one_locus``.

Edited 2026-11-24 with Claude Code (Opus 5.5): added ``TestCorruptorOrderingAndMerging``
(``sortedCorruptors``, the stored order under each logic setting, ``joinCorruptorLists`` with
interleaved positions, and ``Organism.mixed``), for review items NEW-GA3 and NEW-GA4.

Run with::

    python -m unittest -v gaOptimize.test_gaoptimize  # from test/unit
    python -m unittest discover -s test/unit          # whole suite, from repo root
"""
import random
import unittest

import numpy as np

from bpreveal import gaOptimize as ga

import suiteSetup

# 0:A 1:C 2:G 3:T 4:A 5:C 6:G 7:T  — a fixed wild-type for the state-machine cases.
WT = "ACGTACGT"

# Letters read by _referenceSequence. ``r``/``ř`` map to A because the random-corruptor checks
# give the Organism an all-A randomSequence, so every random base drawn is an A.
_SNP_BASE = {"A": "A", "C": "C", "G": "G", "T": "T", "r": "A"}
_INSERTED_BASE = {"Ǎ": "A", "Č": "C", "Ǧ": "G", "Ť": "T", "ř": "A"}
_ALL_A_BACKGROUND = "A" * 200


def _referenceSequence(wt: str, corruptors: list[tuple[int, str]],
                       useLegacyLogic: bool) -> str:
    """Apply corruptors locus by locus, independently of getSequence's read/write heads.

    :param wt: The wild-type sequence.
    :param corruptors: A valid corruptor list. ``r``/``ř`` are read as A, which matches an
        Organism built with an all-A ``randomSequence``.
    :param useLegacyLogic: Which insertion-placement rule to apply (see module docstring).
    :return: The full corrupted sequence (no inputLength truncation).

    For example, with ``wt="ACGTACGT"`` and ``[(1, "T"), (5, "Ǎ")]`` both rules give
    ``"ATGTACAGT"`` (legacy: the SNP upstream flips placement to "after"), but with
    ``[(5, "Ǎ")]`` alone legacy gives ``"ACGTAACGT"`` and fixed gives ``"ACGTACAGT"``.
    """
    byLocus: dict[int, list[str]] = {}
    for pos, cor in sorted(corruptors):
        byLocus.setdefault(pos, []).append(cor)
    out: list[str] = []
    seenSnpOrDeletion = False  # Legacy only: placement flips to "after" for good once True.
    for i, base in enumerate(wt):
        cors = byLocus.get(i, [])
        snps = [_SNP_BASE[c] for c in cors if c in _SNP_BASE]
        inserts = [_INSERTED_BASE[c] for c in cors if c in _INSERTED_BASE]
        deleted = "d" in cors
        if snps:
            out += snps + inserts  # Both rules: SNP'd base, then the insertions.
        elif deleted:
            pass  # A deletion can't share a locus with anything (validCorruptorList).
        elif useLegacyLogic and not seenSnpOrDeletion:
            out += inserts + [base]
        else:
            out += [base] + inserts
        seenSnpOrDeletion = seenSnpOrDeletion or bool(snps) or deleted
    return "".join(out)


def _randomCorruptors(rng: random.Random, wt: str) -> list[tuple[int, str]]:
    """Draw a sorted random corruptor list over wt: 1-5 loci, each a SNP, a deletion, an
    insertion, a SNP plus an insertion, or two insertions."""
    cors: list[tuple[int, str]] = []
    for pos in rng.sample(range(len(wt)), rng.randint(1, min(5, len(wt)))):
        snp = rng.choice([b for b in "ACGT" if b != wt[pos]])
        kind = rng.choice(["snp", "del", "ins", "snp+ins", "ins+ins"])
        if kind == "snp":
            cors.append((pos, snp))
        elif kind == "del":
            cors.append((pos, "d"))
        elif kind == "ins":
            cors.append((pos, rng.choice(ga.IN_L)))
        elif kind == "snp+ins":
            cors += [(pos, snp), (pos, rng.choice(ga.IN_L))]
        else:
            cors += [(pos, c) for c in rng.sample(ga.IN_L, 2)]
    return sorted(cors)


class _SharedGetSequenceCases:
    """getSequence cases that must hold under both values of useLegacyLogic.

    Not a TestCase itself (so unittest doesn't collect it); mixed into the two classes below,
    which set ``useLegacyLogic``.
    """

    useLegacyLogic: bool

    def _apply(self, corruptors, initial=WT, inputLength=None):
        return ga.Organism(corruptors, useLegacyLogic=self.useLegacyLogic).getSequence(
            initial, inputLength)

    def test_wildtype_is_identity(self):
        """No corruptors returns the input unchanged."""
        self.assertEqual(self._apply([]), WT)

    def test_snp_replaces_base(self):
        """A SNP corruptor replaces the base at that position."""
        # pos 2 (G) -> A
        self.assertEqual(self._apply([(2, "A")]), "ACATACGT")

    def test_deletion_shortens_sequence(self):
        """A deletion removes the base at that position, shortening the output by one."""
        # delete pos 2 (G)
        self.assertEqual(self._apply([(2, "d")]), "ACTACGT")
        self.assertEqual(len(self._apply([(2, "d")])), len(WT) - 1)

    def test_snp_then_insertion_same_locus_inserts_after_the_snp(self):
        """A SNP and an insertion at the same locus: SNP'd base first, then the inserted base."""
        # pos 2 G->A, then insert T -> AC [A] [T] TACGT
        self.assertEqual(self._apply([(2, "A"), (2, "Ť")]), "ACATTACGT")

    def test_multiple_corruptors(self):
        """A deletion and a SNP at different positions both apply."""
        # delete pos1 (C); SNP pos5 (C)->A
        self.assertEqual(self._apply([(1, "d"), (5, "A")]), "AGTAAGT")

    def test_input_length_truncates(self):
        """A numeric inputLength truncates the mutated sequence to that length."""
        self.assertEqual(self._apply([(2, "A")], inputLength=5), "ACATA")

    def test_input_length_none_returns_full(self):
        """inputLength=None returns the whole corrupted sequence."""
        self.assertEqual(len(self._apply([(2, "Ť")], inputLength=None)), len(WT) + 1)

    def test_return_corruptors(self):
        """returnCorruptors=True returns (sequence, applied-corruptors).

        The applied corruptors are CORRUPTOR_T *tuples*, so with no random corruptors they
        compare equal to ``organism.corruptors``. (Before 2d10a41 they were 2-element lists
        and never compared equal; review item G26. Updated 2026-11-19 with Claude Code,
        Opus 5.5.)
        """
        org = ga.Organism([(2, "A"), (2, "Ť")], useLegacyLogic=self.useLegacyLogic)
        seq, applied = org.getSequence(WT, None, returnCorruptors=True)
        self.assertEqual(seq, "ACATTACGT")
        self.assertEqual(applied, [(2, "A"), (2, "Ť")])
        self.assertEqual(applied, org.corruptors)


class TestGetSequenceLegacy(_SharedGetSequenceCases, unittest.TestCase):
    """useLegacyLogic=True: the pre-5.3.0 placement, kept forever for old corruptor lists."""

    useLegacyLogic = True

    def test_lone_insertion_lands_before_the_locus_base(self):
        """With no SNP/deletion upstream, an insertion at locus p lands at output index p.

        i.e. the inserted base appears immediately *before* the original base at position p,
        shifting it (and everything after) one to the right.
        """
        # insert T at locus 2: ...C[T]G...  ->  ACTGTACGT
        self.assertEqual(self._apply([(2, "Ť")]), "ACTGTACGT")
        # insert C at locus 2
        self.assertEqual(self._apply([(2, "Č")]), "ACCGTACGT")

    def test_two_insertions_same_locus_keep_corruptor_order(self):
        """Two insertions at one locus emit in corruptor order, before the locus base."""
        # insert C then T at locus 2 -> AC [C][T] GTACGT
        self.assertEqual(self._apply([(2, "Č"), (2, "Ť")]), "ACCTGTACGT")

    def test_insertions_upstream_do_not_flip_placement(self):
        """An earlier insertion doesn't change the rule: both land before their bases."""
        # A before pos 1 (C), A before pos 5 (C): A[A]CGTA[A]CGT
        self.assertEqual(self._apply([(1, "Ǎ"), (5, "Ǎ")]), "AACGTAACGT")

    def test_snp_downstream_does_not_flip_placement(self):
        """A SNP *after* the insertion doesn't affect it."""
        # A before pos 5 (C), then pos 6 G->A: ACGTA[A]C[A]T
        self.assertEqual(self._apply([(5, "Ǎ"), (6, "A")]), "ACGTAACAT")

    def test_upstream_snp_flips_placement_to_after(self):
        """After a SNP anywhere upstream, an insertion lands *after* its locus base.

        This is the part of the legacy rule the 5.3.0 docstrings (bf0dca9) left out.
        """
        # pos 1 C->T; then A after pos 5 (C): A[T]GTAC[A]GT
        self.assertEqual(self._apply([(1, "T"), (5, "Ǎ")]), "ATGTACAGT")

    def test_upstream_deletion_flips_placement_to_after(self):
        """After a deletion anywhere upstream, an insertion lands *after* its locus base."""
        # delete pos 1 (C); then A after pos 5 (C): AGTAC[A]GT
        self.assertEqual(self._apply([(1, "d"), (5, "Ǎ")]), "AGTACAGT")


class TestGetSequenceFixed(_SharedGetSequenceCases, unittest.TestCase):
    """useLegacyLogic=False (new in 5.3.0): an insertion always lands after its locus base."""

    useLegacyLogic = False

    def test_lone_insertion_lands_after_the_locus_base(self):
        """An insertion at locus p appears immediately after the base at p."""
        # insert T after pos 2 (G): ACG[T]TACGT
        self.assertEqual(self._apply([(2, "Ť")]), "ACGTTACGT")
        # insert C after pos 2
        self.assertEqual(self._apply([(2, "Č")]), "ACGCTACGT")

    def test_two_insertions_same_locus_keep_corruptor_order(self):
        """Two insertions at one locus emit in corruptor order, after the locus base."""
        # insert C then T after pos 2 (G) -> ACG [C][T] TACGT
        self.assertEqual(self._apply([(2, "Č"), (2, "Ť")]), "ACGCTTACGT")

    def test_placement_does_not_depend_on_upstream_corruptors(self):
        """Upstream SNPs, deletions and insertions leave the placement unchanged.

        Each of these is a case where the legacy logic differs (lone, upstream insertion) or
        where it only agrees because of the upstream SNP/deletion.
        """
        cases = [
            ([(5, "Ǎ")], "ACGTACAGT"),                # ACGTAC[A]GT
            ([(1, "T"), (5, "Ǎ")], "ATGTACAGT"),      # A[T]GTAC[A]GT
            ([(1, "d"), (5, "Ǎ")], "AGTACAGT"),       # A GTAC[A]GT
            ([(1, "Ǎ"), (5, "Ǎ")], "ACAGTACAGT"),     # AC[A]GTAC[A]GT
        ]
        for cors, expected in cases:
            with self.subTest(corruptors=cors):
                self.assertEqual(self._apply(cors), expected)

    def test_insertion_at_last_base_appends(self):
        """An insertion at the final locus goes at the very end of the sequence."""
        self.assertEqual(self._apply([(7, "Ǎ")]), "ACGTACGTA")


class TestGetSequenceAgainstReference(unittest.TestCase):
    """Random valid corruptor lists vs. ``_referenceSequence``, for both settings.

    The reference builds the output one input locus at a time, so it shares nothing with
    getSequence's read-head/write-head bookkeeping. Each list is also re-run with SNP-to-A
    relabeled ``r`` and insert-A relabeled ``ř`` on an all-A ``randomSequence``, which must give
    the same placement (the random branches have their own copies of the placement test).
    """

    _NUM_LISTS = 3000
    _SEED = 20261103

    def _check(self, useLegacyLogic: bool) -> None:
        rng = random.Random(self._SEED)
        numRandomChecked = 0
        numRulesDiffer = 0
        for trial in range(self._NUM_LISTS):
            wt = "".join(rng.choice("ACGT") for _ in range(rng.randint(4, 14)))
            cors = _randomCorruptors(rng, wt)
            self.assertTrue(ga.validCorruptorList(cors), cors)
            expected = _referenceSequence(wt, cors, useLegacyLogic)
            got = ga.Organism(cors, useLegacyLogic=useLegacyLogic).getSequence(wt, None)
            self.assertEqual(got, expected, f"trial {trial}: wt={wt} corruptors={cors}")
            numRulesDiffer += expected != _referenceSequence(wt, cors, not useLegacyLogic)

            # Relabeling can reorder same-locus letters (ř sorts before Ť, Ǎ after it),
            # so re-sort and skip the rare relabeled list that is no longer valid.
            rCors = sorted((p, {"A": "r", "Ǎ": "ř"}.get(c, c)) for p, c in cors)
            if rCors != cors and ga.validCorruptorList(rCors):
                numRandomChecked += 1
                got = ga.Organism(rCors, useLegacyLogic=useLegacyLogic,
                                  randomSequence=_ALL_A_BACKGROUND).getSequence(wt, None)
                self.assertEqual(got, _referenceSequence(wt, rCors, useLegacyLogic),
                                 f"trial {trial}: wt={wt} corruptors={rCors}")
        # Guard against a vacuous pass: the lists must exercise r/ř and must include plenty
        # where the two rules disagree (about 40% in a 20000-list probe).
        self.assertGreater(numRandomChecked, self._NUM_LISTS // 4)
        self.assertGreater(numRulesDiffer, self._NUM_LISTS // 5)

    def test_legacy_logic_matches_reference(self):
        """useLegacyLogic=True follows the legacy rule on every random list."""
        self._check(True)

    def test_fixed_logic_matches_reference(self):
        """useLegacyLogic=False follows the always-after rule on every random list."""
        self._check(False)


class TestUseLegacyLogicFlag(unittest.TestCase):
    """useLegacyLogic is required, offspring inherit it, and it is part of an organism's identity.

    The probe corruptor list is ``[(5, "Ǎ")]``, whose sequence tells the two settings apart.
    """

    _EXPECTED = {True: "ACGTAACGT",    # legacy: ACGTA[A]CGT
                 False: "ACGTACAGT"}   # fixed:  ACGTAC[A]GT

    def test_organism_requires_the_flag(self):
        """Leaving out useLegacyLogic is an error, not a silent default."""
        with self.assertRaises(TypeError):
            ga.Organism([(5, "Ǎ")])  # pylint: disable=missing-kwoa

    def test_population_requires_the_flag(self):
        """Population also requires it (checked at call time, before any seeding)."""
        with self.assertRaises(TypeError):
            ga.Population(WT, len(WT), 1, 1, [(5, "Ǎ")], lambda c: True,  # pylint: disable=missing-kwoa
                          lambda p, c: 0.0, 1, None)

    def test_population_seeds_organisms_with_its_flag(self):
        """Organisms created by Population._seed use the population's setting.

        One allowed corruptor and populationSize=1, so the seeded organism is fully determined.
        (The predictor isn't touched until runCalculation, so None is fine.)
        """
        for legacy, expected in self._EXPECTED.items():
            with self.subTest(useLegacyLogic=legacy):
                pop = ga.Population(WT, len(WT), 1, 1, [(5, "Ǎ")], lambda c: True,
                                    lambda p, c: 0.0, 1, None, useLegacyLogic=legacy)
                self.assertEqual(pop.organisms[0].corruptors, [(5, "Ǎ")])
                self.assertEqual(pop.organisms[0].getSequence(WT, None), expected)

    def test_mutated_child_keeps_the_flag(self):
        """Organism.mutated passes the parent's setting to the child.

        The parent has one corruptor and the only allowed replacement is (5, Ǎ), so the child
        is fully determined.
        """
        for legacy, expected in self._EXPECTED.items():
            with self.subTest(useLegacyLogic=legacy):
                parent = ga.Organism([(1, "T")], useLegacyLogic=legacy)
                child = parent.mutated([(5, "Ǎ")], lambda c: True)
                self.assertEqual(child.corruptors, [(5, "Ǎ")])
                self.assertEqual(child.getSequence(WT, None), expected)

    def test_mixed_child_keeps_the_flag(self):
        """Organism.mixed passes the parents' setting to the child.

        Both parents are [(5, Ǎ)], so the child must be too.
        """
        for legacy, expected in self._EXPECTED.items():
            with self.subTest(useLegacyLogic=legacy):
                mom = ga.Organism([(5, "Ǎ")], useLegacyLogic=legacy)
                dad = ga.Organism([(5, "Ǎ")], useLegacyLogic=legacy)
                child = mom.mixed(dad, lambda c: True)
                self.assertEqual(child.corruptors, [(5, "Ǎ")])
                self.assertEqual(child.getSequence(WT, None), expected)

    def test_mixing_legacy_and_fixed_organisms_is_refused(self):
        """Mixing parents with different settings fails loudly.

        Enforced with ``assert``, so this check (and the protection) vanishes under ``python -O``.
        """
        legacy = ga.Organism([(5, "Ǎ")], useLegacyLogic=True)
        fixed = ga.Organism([(5, "Ǎ")], useLegacyLogic=False)
        with self.assertRaises(AssertionError):
            legacy.mixed(fixed, lambda c: True)

    def test_equality_depends_on_the_flag(self):
        """Same corruptors but different settings are *not* equal (1353dc2).

        They produce different sequences, so treating them as one organism would be wrong.
        Same corruptors and the same setting are still equal.
        """
        for legacy in (True, False):
            with self.subTest(useLegacyLogic=legacy):
                self.assertEqual(ga.Organism([(5, "Ǎ")], useLegacyLogic=legacy),
                                 ga.Organism([(5, "Ǎ")], useLegacyLogic=legacy))
        self.assertNotEqual(ga.Organism([(5, "Ǎ")], useLegacyLogic=True),
                            ga.Organism([(5, "Ǎ")], useLegacyLogic=False))

    def test_cmp_refuses_different_flags(self):
        """Ordering organisms across settings is meaningless, so cmp raises (1353dc2)."""
        legacy = ga.Organism([(5, "Ǎ")], useLegacyLogic=True)
        fixed = ga.Organism([(5, "Ǎ")], useLegacyLogic=False)
        with self.assertRaises(ValueError):
            legacy.cmp(fixed)
        self.assertEqual(legacy.cmp(ga.Organism([(5, "Ǎ")], useLegacyLogic=True)), 0)


class TestValidCorruptorList(unittest.TestCase):
    """validCorruptorList enforces ordering + coexistence rules.

    Positions must ascend. At one locus, a SNP (or ``r``) may only come first, every later
    corruptor there must be an insertion (``ǍČǦŤř``), and a deletion can't share a locus.
    """

    def test_empty_and_single_are_valid(self):
        """The wild-type (empty) list and any single corruptor are valid."""
        self.assertTrue(ga.validCorruptorList([]))
        self.assertTrue(ga.validCorruptorList([(5, "A")]))

    def test_ascending_positions_valid(self):
        """Corruptors at distinct, ascending positions are valid."""
        self.assertTrue(ga.validCorruptorList([(5, "A"), (10, "T")]))

    def test_descending_positions_invalid(self):
        """Positions out of order are invalid (the checker does not sort)."""
        self.assertFalse(ga.validCorruptorList([(10, "A"), (5, "T")]))

    def test_deletion_cannot_coexist(self):
        """A deletion may not share a locus with anything else, in either order."""
        self.assertFalse(ga.validCorruptorList([(5, "d"), (5, "A")]))
        self.assertFalse(ga.validCorruptorList([(5, "A"), (5, "d")]))

    def test_snp_plus_insertion_same_locus_valid(self):
        """A SNP followed by an insertion at the same locus is the one allowed coexistence."""
        self.assertTrue(ga.validCorruptorList([(5, "A"), (5, "Č")]))

    def test_two_snps_same_locus_invalid(self):
        """Two SNPs at the same locus are invalid (a SNP's only companion is an insertion)."""
        self.assertFalse(ga.validCorruptorList([(5, "A"), (5, "C")]))

    def test_insertions_at_one_locus_are_valid_in_any_order(self):
        """Several insertions at one locus are valid in either order.

        The order is the order of the inserted bases, so both lists are meaningful. (Before
        3be9c14 the letters at one locus had to be in Unicode ord order ACGTdrČřŤǍǦ, which made
        ``[(5, "Ǎ"), (5, "Č")]`` invalid; review item G20.)
        """
        self.assertTrue(ga.validCorruptorList([(5, "Č"), (5, "Ǎ")]))
        self.assertTrue(ga.validCorruptorList([(5, "Ǎ"), (5, "Č")]))

    def test_snp_must_come_before_insertions_at_one_locus(self):
        """At one locus a SNP must be first; a SNP after an insertion is invalid."""
        self.assertTrue(ga.validCorruptorList([(5, "A"), (5, "Ǎ"), (5, "Č")]))
        self.assertFalse(ga.validCorruptorList([(5, "Ǎ"), (5, "A")]))


class TestCorruptorOrderingAndMerging(unittest.TestCase):
    """sortedCorruptors, the Organism's stored order, joinCorruptorLists and Organism.mixed.

    Added 2026-11-24 with Claude Code (Opus 5.5). Since 3be9c14, insertions at one locus keep
    their given order with ``useLegacyLogic=False`` (review item G20); since 5448723 legacy
    organisms sort their corruptors by code point again, as before 5.3.0, so old lists
    reproduce. ``joinCorruptorLists`` had a dead branch (``elif x2 > x1``) that returned
    unsorted lists whenever the second list held the earlier position, which made
    ``Organism.mixed`` fail its validity assert on ordinary parents (review item NEW-GA3,
    fixed in 5448723). The join and mixing tests below are the ones Charles asked for.

    ``joinCorruptorLists`` and ``mixed`` are random, so those tests seed ``random`` and check
    properties that hold for every draw, plus that the draws actually vary.
    """

    def setUp(self):
        random.seed(20261124)

    def test_sorted_corruptors_keeps_insertion_order(self):
        """Position first; SNPs and deletions before insertions; insertions in input order."""
        cors = [(3, "Ť"), (3, "G"), (3, "Ǎ"), (1, "d")]
        self.assertEqual(ga.sortedCorruptors(cors),
                         [(1, "d"), (3, "G"), (3, "Ť"), (3, "Ǎ")])

    def test_organism_stores_insertions_by_logic_setting(self):
        """New logic keeps a hand-built insertion order; legacy logic sorts by code point.

        Č is U+010C and Ǎ is U+01CD, so the code-point order is Č, Ǎ.
        """
        cors = [(3, "Ǎ"), (3, "Č")]
        self.assertEqual(ga.Organism(cors, useLegacyLogic=False).corruptors,
                         [(3, "Ǎ"), (3, "Č")])
        self.assertEqual(ga.Organism(cors, useLegacyLogic=True).corruptors,
                         [(3, "Č"), (3, "Ǎ")])

    def test_join_interleaved_positions(self):
        """Positions alternating between the two lists come out sorted, in either argument
        order (NEW-GA3: with list 2 holding the earlier position the result was unsorted)."""
        c1 = [(1, "A"), (5, "C"), (9, "G")]
        c2 = [(3, "T"), (7, "d")]
        expected = [(1, "A"), (3, "T"), (5, "C"), (7, "d"), (9, "G")]
        self.assertEqual(ga.joinCorruptorLists(c1, c2), expected)
        self.assertEqual(ga.joinCorruptorLists(c2, c1), expected)
        self.assertEqual(ga.joinCorruptorLists([(5, "A")], [(1, "C")]), [(1, "C"), (5, "A")])

    def test_join_with_an_empty_list(self):
        """Joining with an empty list returns the other list."""
        self.assertEqual(ga.joinCorruptorLists([], [(2, "A"), (4, "Ǧ")]), [(2, "A"), (4, "Ǧ")])
        self.assertEqual(ga.joinCorruptorLists([(2, "A"), (4, "Ǧ")], []), [(2, "A"), (4, "Ǧ")])

    def test_join_puts_the_snp_before_insertions_at_one_locus(self):
        """At a shared locus the SNP comes first, whichever list it is in."""
        self.assertEqual(ga.joinCorruptorLists([(5, "Ǎ")], [(5, "C")]), [(5, "C"), (5, "Ǎ")])
        self.assertEqual(ga.joinCorruptorLists([(5, "C")], [(5, "Ǎ")]), [(5, "C"), (5, "Ǎ")])

    def test_join_merges_insertions_keeping_each_lists_order(self):
        """Insertions at a shared locus are a random merge that keeps each list's order.

        c1 inserts Ǎ then Ť, c2 inserts Ǧ then Č. Every result must hold all four, with Ǎ
        before Ť and Ǧ before Č (so it is one of the six interleavings), and over 200 draws
        more than one interleaving must appear.
        """
        c1 = [(3, "Ǎ"), (3, "Ť")]
        c2 = [(3, "Ǧ"), (3, "Č")]
        seen = set()
        for _ in range(200):
            joined = ga.joinCorruptorLists(c1, c2)
            self.assertTrue(all(pos == 3 for pos, _ in joined))
            letters = "".join(letter for _, letter in joined)
            self.assertEqual(sorted(letters), sorted("ǍŤǦČ"))
            self.assertLess(letters.index("Ǎ"), letters.index("Ť"))
            self.assertLess(letters.index("Ǧ"), letters.index("Č"))
            seen.add(letters)
        self.assertGreater(len(seen), 1)

    def test_mixing_interleaved_parents_gives_valid_children(self):
        """Children of parents with interleaved positions are valid, under both settings.

        At 3be9c14 this raised ``AssertionError: Mixing gave invalid organism.`` (NEW-GA3).
        Each child has as many corruptors as its first parent, all taken from the parents.
        """
        momCors = [(1, "A"), (5, "C"), (9, "Ǎ")]
        dadCors = [(3, "G"), (7, "d"), (9, "Ť")]
        for legacy in (False, True):
            with self.subTest(useLegacyLogic=legacy):
                mom = ga.Organism(momCors, useLegacyLogic=legacy)
                dad = ga.Organism(dadCors, useLegacyLogic=legacy)
                for _ in range(100):
                    child = mom.mixed(dad, lambda c: True)
                    self.assertTrue(ga.validCorruptorList(child.corruptors))
                    self.assertEqual(len(child.corruptors), len(momCors))
                    self.assertLessEqual(set(child.corruptors), set(momCors + dadCors))

    def test_mixing_keeps_a_parents_insertion_order(self):
        """A child that inherits both of one parent's insertions at a locus keeps their order.

        Review item NEW-GA4, fixed in 5448723 by sampling pool *indices* in order. The mother
        inserts Ǎ then Ť at locus 3. With the new logic the child must have them in that
        order; with legacy logic both the mother and the child store them in code-point
        order (Ť, Ǎ). The child takes 3 of the 4 pooled corruptors, so it gets both
        insertions half the time; 300 mixes must include that case.
        """
        for legacy in (False, True):
            with self.subTest(useLegacyLogic=legacy):
                mom = ga.Organism([(3, "Ǎ"), (3, "Ť"), (6, "C")], useLegacyLogic=legacy)
                dad = ga.Organism([(8, "G")], useLegacyLogic=legacy)
                momOrder = [c for c in mom.corruptors if c[0] == 3]
                both = 0
                for _ in range(300):
                    child = mom.mixed(dad, lambda c: True)
                    atThree = [c for c in child.corruptors if c[0] == 3]
                    if len(atThree) == 2:
                        both += 1
                        self.assertEqual(atThree, momOrder)
                self.assertGreater(both, 0)


class TestCorruptorSerialization(unittest.TestCase):
    """The two persistence paths: string form and integer-array form."""

    def test_string_round_trip(self):
        """stringToCorruptorList(str(L)) == L, including caron and deletion letters."""
        corruptors = [(1354, "C"), (1514, "Ť"), (1693, "d")]
        self.assertEqual(ga.stringToCorruptorList(str(corruptors)), corruptors)

    def test_string_malformed_raises(self):
        """Malformed input fails loudly rather than returning garbage."""
        with self.subTest(case="incomplete"):
            with self.assertRaises(SyntaxError):
                ga.stringToCorruptorList("[(1, ")
        with self.subTest(case="not-a-list"):
            with self.assertRaises(AttributeError):
                ga.stringToCorruptorList("42")

    def test_array_round_trip_all_letters(self):
        """corruptorsToArray <-> arrayToCorruptors round-trips every corruptor letter."""
        # IDX_TO_CORRUPTOR = "ACGTǍČǦŤdrř"; one corruptor per letter.
        corruptors = [(i * 10, letter) for i, letter in enumerate(ga.IDX_TO_CORRUPTOR)]
        arr = ga.corruptorsToArray(corruptors)
        self.assertEqual(ga.arrayToCorruptors(arr), corruptors)

    def test_array_accepts_numpy(self):
        """arrayToCorruptors also accepts a numpy array of shape (N, 2)."""
        corruptors = [(10, "A"), (20, "Č"), (30, "d")]
        arr = np.array(ga.corruptorsToArray(corruptors))
        self.assertEqual(ga.arrayToCorruptors(arr), corruptors)


class TestGetCandidateCorruptorList(unittest.TestCase):
    """getCandidateCorruptorList enumerates the allowed mutations per position."""

    def test_default_excludes_wildtype_base(self):
        """Each position's SNP set omits its own wild-type base and includes the indels."""
        cands = ga.getCandidateCorruptorList("ACGT")  # allowDeletion/Insertion default True
        self.assertEqual(len(cands), 4)
        # pos 0 is 'A' -> the other three bases, then deletion + the four caron insertions.
        self.assertEqual(cands[0], (0, "CGTdǍČǦŤ"))
        self.assertNotIn("A", cands[0][1])
        self.assertEqual(cands[1], (1, "AGTdǍČǦŤ"))  # 'C'

    def test_no_indels_when_disabled(self):
        """With deletion and insertion disabled, only the three alternate SNPs remain."""
        cands = ga.getCandidateCorruptorList("ACGT", allowDeletion=False, allowInsertion=False)
        self.assertEqual(cands[0], (0, "CGT"))

    def test_regions_restrict_positions(self):
        """Only positions inside the given regions are enumerated."""
        cands = ga.getCandidateCorruptorList("ACGT", regions=[(1, 3)],
                                              allowDeletion=False, allowInsertion=False)
        self.assertEqual([c[0] for c in cands], [1, 2])

    def test_overlapping_regions_deduplicate(self):
        """Overlapping regions produce each position exactly once, in sorted order."""
        cands = ga.getCandidateCorruptorList("ACGT", regions=[(0, 2), (1, 3)],
                                              allowDeletion=False, allowInsertion=False)
        positions = [c[0] for c in cands]
        self.assertEqual(positions, [0, 1, 2])
        self.assertEqual(len(positions), len(set(positions)))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
