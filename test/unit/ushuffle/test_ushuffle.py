#!/usr/bin/env python3
"""Tests for ``bpreveal.ushuffle``: k-let-preserving shuffles of strings and one-hot arrays.

Made with an AI tool (Claude Code), 2026-11-12; extended 2026-11-17 (Claude Opus 5.5) when
libushuffle was rewritten in Fortran (src/internal/libushuffle.f90), which fixed the N/NUL bug.

These shuffles make the DeepSHAP reference sequences for ``kmer-size`` >= 2 (interpretFlat,
interpretPisa), so the property that matters is checked directly: every shuffle has exactly
the same overlapping k-let counts as its input, counted here with ``collections.Counter``.
Two consequences are also checked. (1) For k >= 2 the first and last (k-1)-lets are kept:
the k-lets are the edges of an Eulerian trail through the (k-1)-let graph, and when the first
and last (k-1)-lets differ they are the only vertices with unequal in- and out-degree, so any
trail over the same edges must start and end there. (2) For k = 1 a shuffle is a uniformly
random permutation, so the expected fraction of positions that keep their base is
sum_b p_b^2 over base frequencies p_b; the mean over 20 shuffles must be close to it.
Seeding must make results reproducible.

Added 2026-11-17:

* N and NUL. An N (all-zero one-hot row) or a NUL character is an ordinary letter, so k-let
  counts that include it are preserved. The C library broke this.
* Uniformity (TestUniformity). uShuffle claims to sample uniformly from all sequences with
  the input's k-let counts and first (k-1)-let (Jiang et al. 2008,
  https://doi.org/10.1186/1471-2105-9-192). For short real windows, that whole set is listed
  by a brute-force depth-first search over the k-let multiset (no Euler-trail machinery, so
  it is independent of the code under test). 50 shuffles per valid sequence are drawn, and
  a chi-square goodness-of-fit test against the uniform distribution must give p > 1e-3.
  Seeds are fixed, so the test is deterministic. A different but correct generator would
  fail it about 1 time in 1000 per window. Power, from the noncentral chi-square with
  lambda = sum((p - q)^2 / q) * draws: if half the valid sequences were 20%
  over-represented and half 20% under-represented, each window would fail with
  probability >= 0.99. A single sequence drawn 3x too often fails every window. One drawn
  2x too often is caught only 22-87% of the time, so this test catches broad bias, not
  small defects in one cell.
* The RNG (TestXoshiro). The xoshiro128** steps in the Fortran must match the reference C
  algorithm. The reference here is a direct Python translation of ``next()`` from
  https://prng.di.unimi.it/xoshiro128starstar.c (fetched 2026-11-17).
* Thread safety (TestThreads). Shuffles made concurrently from 8 threads must equal the same
  shuffles made one after another.

Fixtures, all from ``demoData/sacCer3.fa`` (sacCer3 has no N, so Ns are put in by hand):

* chrI:100,000-102,000 (2 kb, first and last 3-lets differ), one-hot encoded here,
  independently of BPReveal.
* The same 2 kb with 30 scattered single Ns (positions drawn with numpy seed 0) and a 50 bp
  run of N at 1000-1050, like an assembly gap.
* Short windows of chrI near 100,000 for the uniformity test. They are the first windows
  (scanning in steps of 3 bp) for which 36-210 sequences share their k-let counts and first
  (k-1)-let, enough cells for the test while keeping it fast.
* The multi-hot case from the shuffleOHE docstring uses hand-made rows.

Run with::

    python -m unittest -v ushuffle.test_ushuffle   # from test/unit
    python -m unittest discover -s test/unit       # whole suite, from repo root
"""
import collections
import concurrent.futures
import unittest

import numpy as np
import pysam
import scipy.stats

from bpreveal import ushuffle
from bpreveal.internal import libushuffle

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_REGION = ("chrI", 100000, 102000)
_LETTERS = "ACGT"


def _kLets(seq: str | list, k: int) -> collections.Counter:
    """Counts of all overlapping k-lets (as tuples, so lists of row patterns work too)."""
    return collections.Counter(tuple(seq[i:i + k]) for i in range(len(seq) - k + 1))


def _oneHot(seq: str) -> np.ndarray:
    """(len, 4) uint8 one-hot encoding of an ACGTN string; N is an all-zero row."""
    out = np.zeros((len(seq), 4), dtype=np.uint8)
    for i, base in enumerate(seq):
        if base != "N":
            out[i, _LETTERS.index(base)] = 1
    return out


def _decode(ohe: np.ndarray) -> str:
    """Inverse of :func:`_oneHot`; fails on rows with more than one hot letter."""
    assert np.all(ohe.sum(axis=1) <= 1)
    return "".join(_LETTERS[np.argmax(r)] if r.any() else "N" for r in ohe)


def _withNs(seq: str) -> str:
    """seq with 30 scattered Ns (numpy seed 0) and an N run at 1000-1050 (see module doc)."""
    out = list(seq)
    for pos in np.random.default_rng(0).choice(np.arange(5, len(seq) - 5), 30, replace=False):
        out[pos] = "N"
    out[1000:1050] = "N" * 50
    return "".join(out)


def _allShuffles(seq: str, k: int) -> set[str]:
    """Every sequence with seq's k-let counts that starts with seq's first k-1 letters.

    Brute force: depth-first search that appends one letter at a time while the k-let it
    completes is still available. For k = 1 this lists the distinct permutations of seq.
    """
    remaining = collections.Counter(seq[i:i + k] for i in range(len(seq) - k + 1))
    alphabet = sorted(set(seq))
    found = set()

    def extend(cur: str) -> None:
        if len(cur) == len(seq):
            found.add(cur)
            return
        for letter in alphabet:
            kLet = (cur + letter)[-k:]
            if remaining[kLet] > 0:
                remaining[kLet] -= 1
                extend(cur + letter)
                remaining[kLet] += 1

    extend(seq[:k - 1])
    return found


def _xoshiro128ssReference(state: list[int], n: int) -> list[int]:
    """n outputs of xoshiro128**, translated line by line from the reference C code."""
    mask = 0xFFFFFFFF
    s = list(state)

    def rotl(x: int, k: int) -> int:
        return ((x << k) | (x >> (32 - k))) & mask

    out = []
    for _ in range(n):
        result = (rotl((s[1] * 5) & mask, 7) * 9) & mask
        t = (s[1] << 9) & mask
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 11)
        out.append(result)
    return out


class TestShuffleString(unittest.TestCase):
    """ushuffle.shuffleString on 2 kb of yeast chrI."""

    @classmethod
    def setUpClass(cls) -> None:
        with pysam.FastaFile(_GENOME) as genome:
            cls.seq = genome.fetch(*_REGION).upper()
        assert set(cls.seq) <= set(_LETTERS)

    def test_k_lets_are_preserved(self) -> None:
        """k = 1..4: every shuffle has the input's k-let counts and differs from it."""
        for k in (1, 2, 3, 4):
            with self.subTest(k=k):
                shuffles = ushuffle.shuffleString(self.seq, k, numShuffles=5, seed=11)
                self.assertEqual(len(shuffles), 5)
                self.assertEqual(len(set(shuffles)), 5)
                for s in shuffles:
                    self.assertEqual(len(s), len(self.seq))
                    self.assertNotEqual(s, self.seq)
                    self.assertEqual(_kLets(s, k), _kLets(self.seq, k))

    def test_end_lets_are_kept(self) -> None:
        """k >= 2: the first and last (k-1)-lets stay in place (Eulerian-trail argument)."""
        for k in (2, 3, 4):
            with self.subTest(k=k):
                self.assertNotEqual(self.seq[:k - 1], self.seq[-(k - 1):])  # precondition
                for s in ushuffle.shuffleString(self.seq, k, numShuffles=5, seed=5):
                    self.assertEqual(s[:k - 1], self.seq[:k - 1])
                    self.assertEqual(s[-(k - 1):], self.seq[-(k - 1):])

    def test_mononucleotide_shuffle_is_a_random_permutation(self) -> None:
        """k = 1: mean fraction of unchanged positions over 20 shuffles ~ sum of p_b^2."""
        freqs = np.array([self.seq.count(b) for b in _LETTERS]) / len(self.seq)
        expected = float(np.sum(freqs ** 2))  # 0.273 for this region
        shuffles = ushuffle.shuffleString(self.seq, 1, numShuffles=20, seed=2)
        same = np.mean([np.mean([a == b for a, b in zip(s, self.seq)]) for s in shuffles])
        # Binomial sd of the mean over 40,000 positions is ~0.002; allow ~10 sd.
        self.assertAlmostEqual(float(same), expected, delta=0.02)

    def test_seed_makes_it_reproducible(self) -> None:
        """Same seed: same shuffles. Different seed: different shuffles."""
        a = ushuffle.shuffleString(self.seq, 2, numShuffles=3, seed=1234)
        b = ushuffle.shuffleString(self.seq, 2, numShuffles=3, seed=1234)
        c = ushuffle.shuffleString(self.seq, 2, numShuffles=3, seed=4321)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_seed_range(self) -> None:
        """Seeds span the int64 range; the high 32 bits matter; None gives fresh shuffles."""
        for seed in (-1, -2**63, 2**63 - 1):
            with self.subTest(seed=seed):
                self.assertEqual(ushuffle.shuffleString(self.seq, 3, seed=seed),
                                 ushuffle.shuffleString(self.seq, 3, seed=seed))
        self.assertNotEqual(ushuffle.shuffleString(self.seq, 3, seed=5),
                            ushuffle.shuffleString(self.seq, 3, seed=5 + 2**32))
        self.assertNotEqual(ushuffle.shuffleString(self.seq, 3),
                            ushuffle.shuffleString(self.seq, 3))
        with self.assertRaises(OverflowError):
            ushuffle.shuffleString(self.seq, 3, seed=2**63)

    def test_nul_characters_are_letters(self) -> None:
        """NUL ("\\x00", byte 0) is shuffled like any other letter, k = 1..4."""
        seq = _withNs(self.seq).replace("N", "\x00")
        for k in (1, 2, 3, 4):
            with self.subTest(k=k):
                for s in ushuffle.shuffleString(seq, k, numShuffles=3, seed=17):
                    self.assertEqual(s.count("\x00"), seq.count("\x00"))
                    self.assertEqual(_kLets(s, k), _kLets(seq, k))

    def test_degenerate_inputs(self) -> None:
        """Empty input, k >= length (copies), and k <= 0 (a permutation, as k = 1)."""
        self.assertEqual(ushuffle.shuffleString("", 3, numShuffles=2, seed=1), ["", ""])
        self.assertEqual(ushuffle.shuffleString("ACGT", 4, numShuffles=2, seed=1),
                         ["ACGT", "ACGT"])
        self.assertEqual(ushuffle.shuffleString("ACGT", 9, seed=1), ["ACGT"])
        self.assertEqual(ushuffle.shuffleString("ACGT", 3, numShuffles=0, seed=1), [])
        s = ushuffle.shuffleString(self.seq, 0, seed=1)[0]
        self.assertEqual(sorted(s), sorted(self.seq))


class TestShuffleOHE(unittest.TestCase):
    """ushuffle.shuffleOHE on the same region, one-hot encoded."""

    @classmethod
    def setUpClass(cls) -> None:
        with pysam.FastaFile(_GENOME) as genome:
            cls.seq = genome.fetch(*_REGION).upper()
        cls.ohe = _oneHot(cls.seq)

    def test_k_lets_are_preserved(self) -> None:
        """k = 1..3: uint8 (numShuffles, length, 4), still one-hot, k-let counts kept."""
        for k in (1, 2, 3):
            with self.subTest(k=k):
                out = ushuffle.shuffleOHE(self.ohe, k, numShuffles=4, seed=99)
                self.assertEqual(out.shape, (4,) + self.ohe.shape)
                self.assertEqual(out.dtype, np.uint8)
                self.assertTrue(np.all(out.sum(axis=2) == 1))
                decoded = [_decode(o) for o in out]
                self.assertEqual(len(set(decoded)), 4)
                for s in decoded:
                    self.assertEqual(_kLets(s, k), _kLets(self.seq, k))
                    if k >= 2:
                        self.assertEqual(s[:k - 1], self.seq[:k - 1])

    def test_n_rows_are_letters(self) -> None:
        """With Ns (all-zero rows), k = 1..6: N count, k-let counts and end lets are kept."""
        seq = _withNs(self.seq)
        ohe = _oneHot(seq)
        for k in (1, 2, 3, 4, 5, 6):
            with self.subTest(k=k):
                out = ushuffle.shuffleOHE(ohe, k, numShuffles=3, seed=23)
                for o in out:
                    s = _decode(o)
                    self.assertNotEqual(s, seq)
                    self.assertEqual(s.count("N"), seq.count("N"))
                    self.assertEqual(_kLets(s, k), _kLets(seq, k))
                    if k >= 2:
                        self.assertEqual(s[:k - 1], seq[:k - 1])
                        self.assertEqual(s[-(k - 1):], seq[-(k - 1):])

    def test_input_dtype_and_layout_do_not_matter(self) -> None:
        """float32 or Fortran-ordered input gives the same result as C-ordered uint8."""
        ref = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=4)
        for name, inp in (("float32", self.ohe.astype(np.float32)),
                          ("Fortran order", np.asfortranarray(self.ohe))):
            with self.subTest(input=name):
                np.testing.assert_array_equal(
                    ushuffle.shuffleOHE(inp, 3, numShuffles=2, seed=4), ref)

    def test_seed_makes_it_reproducible(self) -> None:
        """Same seed: identical arrays; different seed: different arrays."""
        a = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=7)
        b = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=7)
        c = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=8)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_multi_hot_rows_are_shuffled_as_letters(self) -> None:
        """Rows with several hot letters (shuffleOHE docstring) are kept intact as units."""
        patterns = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 0), (0, 1, 1, 1), (0, 0, 0, 1),
                    (0, 0, 0, 0)]
        rng = np.random.default_rng(3)
        rows = [patterns[i] for i in rng.integers(0, len(patterns), 300)]
        inp = np.array(rows, dtype=np.uint8)
        for k in (1, 2, 3):
            with self.subTest(k=k):
                out = ushuffle.shuffleOHE(inp, k, numShuffles=3, seed=1)
                for o in out:
                    outRows = [tuple(int(x) for x in r) for r in o]
                    self.assertEqual(_kLets(outRows, k), _kLets(rows, k))
                    self.assertNotEqual(outRows, rows)

    def test_eight_letter_alphabet(self) -> None:
        """The 8th letter uses the sign bit of the packed byte; it must still round-trip."""
        rows = np.eye(8, dtype=np.uint8)[np.random.default_rng(5).integers(0, 8, 400)]
        out = ushuffle.shuffleOHE(rows, 2, numShuffles=2, seed=2)
        for o in out:
            self.assertEqual(_kLets([tuple(r) for r in o], 2),
                             _kLets([tuple(r) for r in rows], 2))

    def test_more_than_eight_letters_is_refused(self) -> None:
        """Rows are packed into one byte, so an alphabet of 9 letters is an error."""
        with self.assertRaises(AssertionError):
            ushuffle.shuffleOHE(np.eye(9, dtype=np.uint8), 2)


class TestUniformity(unittest.TestCase):
    """Shuffles are uniform over all valid sequences (chi-square; see module docstring)."""

    # (k, chrI start, length, position to set to N or None, number of valid sequences)
    # The last column is what _allShuffles found when the windows were chosen. It is
    # checked here so that a change to the fixture can't quietly weaken the test.
    WINDOWS = [(1, 100000, 7, None, 210),
               (2, 100015, 14, None, 144),
               (3, 100018, 18, None, 126),
               (3, 100063, 18, 9, 54),      # with an N, shuffled through shuffleOHE
               (4, 100066, 24, None, 36)]
    PER_SEQUENCE = 50   # expected draws of each valid sequence

    def test_shuffles_are_uniform(self) -> None:
        """Every draw is valid, every valid sequence appears, and chi-square p > 1e-3."""
        with pysam.FastaFile(_GENOME) as genome:
            for k, start, length, nPos, numValid in self.WINDOWS:
                seq = list(genome.fetch("chrI", start, start + length).upper())
                if nPos is not None:
                    seq[nPos] = "N"
                seq = "".join(seq)
                with self.subTest(k=k, window=seq):
                    valid = sorted(_allShuffles(seq, k))
                    self.assertEqual(len(valid), numValid)
                    numDraws = self.PER_SEQUENCE * numValid
                    if nPos is None:
                        draws = ushuffle.shuffleString(seq, k, numDraws, seed=start)
                    else:
                        draws = [_decode(o) for o in
                                 ushuffle.shuffleOHE(_oneHot(seq), k, numDraws, seed=start)]
                    counts = collections.Counter(draws)
                    self.assertLessEqual(set(counts), set(valid))
                    observed = [counts[v] for v in valid]
                    self.assertGreater(min(observed), 0)
                    p = scipy.stats.chisquare(observed).pvalue
                    self.assertGreater(p, 1e-3, f"chi-square p = {p:.2e}")


class TestXoshiro(unittest.TestCase):
    """The Fortran xoshiro128** matches the reference algorithm."""

    def test_matches_reference(self) -> None:
        """1000 draws from several states, including words with the top bit set."""
        states = [[1, 2, 3, 4],
                  [0x80000000, 0, 0, 0],
                  [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF],
                  [0x9E3779B9, 0x7F4A7C15, 0xDEADBEEF, 0x01234567]]
        for state in states:
            with self.subTest(state=[hex(s) for s in state]):
                got = libushuffle.xoshirodraws(np.array(state, dtype=np.int64), 1000)
                self.assertEqual([int(x) for x in got], _xoshiro128ssReference(state, 1000))


class TestThreads(unittest.TestCase):
    """No global state: concurrent calls give the same results as sequential calls."""

    def test_concurrent_equals_sequential(self) -> None:
        """16 calls (k = 3, 20 shuffles of 2 kb with Ns), 8 threads vs one at a time."""
        with pysam.FastaFile(_GENOME) as genome:
            ohe = _oneHot(_withNs(genome.fetch(*_REGION).upper()))
        seeds = list(range(16))

        def work(seed: int) -> np.ndarray:
            return ushuffle.shuffleOHE(ohe, 3, numShuffles=20, seed=seed)

        sequential = [work(s) for s in seeds]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            concurrent_ = list(pool.map(work, seeds))
        for seed, a, b in zip(seeds, sequential, concurrent_):
            with self.subTest(seed=seed):
                np.testing.assert_array_equal(a, b)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
