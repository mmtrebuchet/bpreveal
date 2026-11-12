#!/usr/bin/env python3
"""Tests for ``bpreveal.ushuffle``: k-let-preserving shuffles of strings and one-hot arrays.

Made with an AI tool (Claude Code), 2026-11-12.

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

Fixture: chrI:100,000-102,000 of ``demoData/sacCer3.fa`` (2 kb of real yeast sequence, no N;
first and last 3-lets differ), one-hot encoded here, independently of BPReveal. The multi-hot
case from the shuffleOHE docstring uses hand-made rows.

Not tested here because it is a bug (reported 2026-11-12; held back until fixed): one-hot
input with all-zero rows (N), which the shuffleOHE docstring allows, is corrupted, because
libushuffle.c treats the packed bytes as C strings (byte 0 ends them).

Run with::

    python -m unittest -v ushuffle.test_ushuffle   # from test/unit
    python -m unittest discover -s test/unit       # whole suite, from repo root
"""
import collections
import unittest

import numpy as np
import pysam

from bpreveal import ushuffle

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_REGION = ("chrI", 100000, 102000)
_LETTERS = "ACGT"


def _kLets(seq: str | list, k: int) -> collections.Counter:
    """Counts of all overlapping k-lets (as tuples, so lists of row patterns work too)."""
    return collections.Counter(tuple(seq[i:i + k]) for i in range(len(seq) - k + 1))


def _oneHot(seq: str) -> np.ndarray:
    """(len, 4) uint8 one-hot encoding of an ACGT string."""
    out = np.zeros((len(seq), 4), dtype=np.uint8)
    for i, base in enumerate(seq):
        out[i, _LETTERS.index(base)] = 1
    return out


def _decode(ohe: np.ndarray) -> str:
    """Inverse of :func:`_oneHot`; fails on rows that are not exactly one-hot."""
    assert np.all(ohe.sum(axis=1) == 1)
    return "".join(_LETTERS[i] for i in np.argmax(ohe, axis=1))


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


class TestShuffleOHE(unittest.TestCase):
    """ushuffle.shuffleOHE on the same region, one-hot encoded."""

    @classmethod
    def setUpClass(cls) -> None:
        with pysam.FastaFile(_GENOME) as genome:
            cls.seq = genome.fetch(*_REGION).upper()
        cls.ohe = _oneHot(cls.seq)

    def test_k_lets_are_preserved(self) -> None:
        """k = 1..3: shape (numShuffles, length, 4), still one-hot, k-let counts kept."""
        for k in (1, 2, 3):
            with self.subTest(k=k):
                out = ushuffle.shuffleOHE(self.ohe, k, numShuffles=4, seed=99)
                self.assertEqual(out.shape, (4,) + self.ohe.shape)
                decoded = [_decode(o) for o in out]
                self.assertEqual(len(set(decoded)), 4)
                for s in decoded:
                    self.assertEqual(_kLets(s, k), _kLets(self.seq, k))
                    if k >= 2:
                        self.assertEqual(s[:k - 1], self.seq[:k - 1])

    def test_seed_makes_it_reproducible(self) -> None:
        """Same seed: identical arrays; different seed: different arrays."""
        a = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=7)
        b = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=7)
        c = ushuffle.shuffleOHE(self.ohe, 3, numShuffles=2, seed=8)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_multi_hot_rows_are_shuffled_as_letters(self) -> None:
        """Rows with several hot letters (shuffleOHE docstring) are kept intact as units."""
        patterns = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 0), (0, 1, 1, 1), (0, 0, 0, 1)]
        rng = np.random.default_rng(3)
        rows = [patterns[i] for i in rng.integers(0, len(patterns), 300)]
        inp = np.array(rows, dtype=np.uint8)
        for k in (1, 2):
            with self.subTest(k=k):
                out = ushuffle.shuffleOHE(inp, k, numShuffles=3, seed=1)
                for o in out:
                    outRows = [tuple(int(x) for x in r) for r in o]
                    self.assertEqual(_kLets(outRows, k), _kLets(rows, k))
                    self.assertNotEqual(outRows, rows)

    def test_more_than_eight_letters_is_refused(self) -> None:
        """Rows are packed into one byte, so an alphabet of 9 letters is an error."""
        with self.assertRaises(AssertionError):
            ushuffle.shuffleOHE(np.eye(9, dtype=np.uint8), 2)


load_tests = suiteSetup.subprocessLoadTests()


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
