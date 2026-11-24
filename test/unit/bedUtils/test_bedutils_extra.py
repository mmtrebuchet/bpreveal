#!/usr/bin/env python3
"""Tests for the bedUtils code that test_bedutils.py does not reach.

Made with an AI tool (Claude Code), 2026-11-12.

Covers ``getCounts`` and ``ParallelCounter`` (the parallel counting behind prepareBed's
counts filters), ``createTilingRegions`` (behind tileGenome), ``sortBed``, ``lineToInterval``
on the lines a bed file can contain, and ``metapeak`` with more workers than intervals or the
default worker count. Expected values come from outside bedUtils: counts from pyBigWig's
C-level ``stats(type="sum", exact=True)``, sorting from the bedtools binary (``sortBed``'s
docstring calls it a drop-in replacement for bedtools sort), tilings from hand-worked
arithmetic on the real chromosome lengths, metapeaks from a single-threaded numpy loop.

Fixtures (``demoData/``): ``sacCer3.fa`` (+ ``.fai``), ``abf1.bed`` (656 stranded 15-bp Abf1
sites; used as real query regions, widened to 700 bp around their centers),
``data/pho4_pos.bw`` + ``data/pho4_neg.bw`` (Pho4 ChIP-nexus strands, a two-bigwig head as in
prepareBed) and ``mnase_midpoint.bw``. sacCer3 contains no N, so the N-avoidance test of the
tiler builds a small fasta from the real first 20 kb of chrI with N runs written in.

Deliberately not pinned (reported in the regions agent's FINDINGS.md, 2026-11-12):
``resize`` rejecting windows that start at 0 or end at the chromosome length, what
``lineToInterval`` does with malformed or ``track``/``browser`` lines, and ``getCounts``
summing signed values while ``_counterThread``'s docstring says absolute values.

Runtime: about 2 s on CPU (measured 2026-11-12).

Run with::

    python -m unittest -v bedUtils.test_bedutils_extra  # from test/unit
    python -m unittest discover -s test/unit            # whole suite, from repo root
"""
import os
import random
import shutil
import tempfile
import unittest

import numpy as np
import pybedtools
import pyBigWig
import pysam

from bpreveal import bedUtils

import suiteSetup

_FASTA = suiteSetup.demoDataPath("sacCer3.fa")
_FAI = suiteSetup.demoDataPath("sacCer3.fa.fai")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_PHO4 = [suiteSetup.demoDataPath("data", "pho4_pos.bw"),
         suiteSetup.demoDataPath("data", "pho4_neg.bw")]
_MNASE = suiteSetup.demoDataPath("mnase_midpoint.bw")
_WINDOW = 700

_TMP: dict[str, str] = {}
"""``{"dir": path}``: the module's scratch directory, also pybedtools' temp directory."""


def setUpModule() -> None:
    """Point pybedtools' temporary files at a scratch directory that is removed afterwards."""
    _TMP["dir"] = tempfile.mkdtemp(prefix="test_bedutils_extra_")
    pybedtools.set_tempdir(_TMP["dir"])


def tearDownModule() -> None:
    """Remove pybedtools' temporary files and the scratch directory."""
    pybedtools.cleanup()
    shutil.rmtree(_TMP["dir"], ignore_errors=True)


def _chromLengths() -> dict[str, int]:
    """Chromosome lengths read directly from the .fai text file."""
    with open(_FAI, "r") as fp:
        return {f[0]: int(f[1]) for f in (line.split("\t") for line in fp)}


def _abf1Windows() -> list[tuple[str, int, int]]:
    """700-bp windows centered on every Abf1 site, in file order."""
    out = []
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            lo = (int(start) + int(end)) // 2 - _WINDOW // 2
            out.append((chrom, lo, lo + _WINDOW))
    return out


def _statsSum(bigwigs: list[str], chrom: str, start: int, end: int) -> float:
    """Sum over [start, end) of each bigwig, added together, via pyBigWig's exact stats."""
    tot = 0.0
    for name in bigwigs:
        bw = pyBigWig.open(name)
        try:
            val = bw.stats(chrom, start, end, type="sum", exact=True)[0]
        finally:
            bw.close()
        tot += 0.0 if val is None else val
    return tot


class TestCounting(unittest.TestCase):
    """getCounts and ParallelCounter add up every bigwig of a head over a region."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.windows = _abf1Windows()
        cls.expected = np.array([_statsSum(_PHO4, *w) for w in cls.windows])

    def test_get_counts_matches_bigwig_stats(self) -> None:
        """getCounts over 50 real windows equals the exact summary sum of both strands."""
        bws = [pyBigWig.open(n) for n in _PHO4]
        try:
            for w, exp in zip(self.windows[:50], self.expected[:50]):
                got = bedUtils.getCounts(pybedtools.Interval(*w), bws)
                self.assertAlmostEqual(got, exp, places=6)
            self.assertEqual(bedUtils.getCounts(pybedtools.Interval(*self.windows[0]), []), 0)
        finally:
            for bw in bws:
                bw.close()
        self.assertGreater(float(np.sum(self.expected)), 0)

    def collect(self, numThreads: int, interleave: bool) -> np.ndarray:
        """Run every window through a ParallelCounter; return counts indexed by query id.

        :param numThreads: Worker processes.
        :param interleave: If True, call getResult after every second addQuery (so results
            are drained while queries are still in flight); otherwise add all, then get all.
        """
        counter = bedUtils.ParallelCounter(_PHO4, numThreads)
        got = np.full(len(self.windows), np.nan)
        seen = []
        try:
            for i, w in enumerate(self.windows):
                counter.addQuery(w, i)
                if interleave and i % 2 == 1:
                    val, idx = counter.getResult()
                    got[idx] = val
                    seen.append(idx)
            while len(seen) < len(self.windows):
                val, idx = counter.getResult()
                got[idx] = val
                seen.append(idx)
        finally:
            counter.done()
        self.assertEqual(sorted(seen), list(range(len(self.windows))))
        return got

    def test_parallel_counter(self) -> None:
        """Every query comes back exactly once with its index and the right total, for one
        or four workers, whether results are drained at the end or along the way."""
        for numThreads in (1, 4):
            for interleave in (False, True):
                with self.subTest(numThreads=numThreads, interleave=interleave):
                    got = self.collect(numThreads, interleave)
                    np.testing.assert_allclose(got, self.expected, rtol=1e-9)


class TestCreateTilingRegions(unittest.TestCase):
    """createTilingRegions tiles every chromosome, keeping the input windows on the genome.

    Input length 3000 and output length 1000, so every chromosome (no N in sacCer3) becomes
    one segment shrunk by 1000 bp at each end, i.e. ``[1000, length - 1000)``.
    """

    INPUT, OUTPUT, PAD = 3000, 1000, 1000

    @classmethod
    def setUpClass(cls) -> None:
        cls.lengths = _chromLengths()
        cls.genome = pysam.FastaFile(_FASTA)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.genome.close()

    def tile(self, spacing: int) -> dict[str, list[tuple[int, int]]]:
        """Tiles of sacCer3, grouped by chromosome and sorted by start."""
        tiles = bedUtils.createTilingRegions(self.INPUT, self.OUTPUT, self.genome, spacing)
        byChrom: dict[str, list[tuple[int, int]]] = {}
        for t in tiles:
            byChrom.setdefault(t.chrom, []).append((t.start, t.end))
        return {c: sorted(v) for c, v in byChrom.items()}

    def test_chrM_by_hand(self) -> None:
        """chrM (85779 bp), spacing 0: segment [1000, 84779) holds full windows starting at
        1000, 2000, ..., 83000 (the next would end at 85000 > 84779), then one end-cap window
        [83779, 84779): 84 windows."""
        chrM = self.tile(0)["chrM"]
        self.assertEqual(len(chrM), 84)
        self.assertEqual(chrM[:2], [(1000, 2000), (2000, 3000)])
        self.assertEqual(chrM[-2:], [(83000, 84000), (83779, 84779)])

    def test_spacing_zero_covers_every_chromosome_exactly(self) -> None:
        """With spacing 0, each chromosome's windows abut, and the end cap ends exactly at
        length - 1000; the union is [1000, length - 1000) and every input window fits."""
        tiles = self.tile(0)
        self.assertEqual(set(tiles), set(self.lengths))
        for chrom, wins in tiles.items():
            with self.subTest(chrom=chrom):
                length = self.lengths[chrom]
                self.assertTrue(all(e - s == self.OUTPUT for s, e in wins))
                self.assertEqual(wins[0][0], self.PAD)
                self.assertEqual(wins[-1][1], length - self.PAD)
                for (_, e1), (s2, _) in zip(wins[:-2], wins[1:-1]):
                    self.assertEqual(s2, e1)
                self.assertLessEqual(wins[-1][0], wins[-2][1])  # cap touches or overlaps
                self.assertGreaterEqual(wins[0][0] - self.PAD, 0)
                self.assertLessEqual(wins[-1][1] + self.PAD, length)

    def test_positive_and_negative_spacing(self) -> None:
        """spacing is the gap between one window's end and the next one's start: +500 leaves
        500-bp gaps, -500 makes neighbors overlap by 500 (end cap excepted).

        The end cap is placed only if the next window would *start* inside the segment. With
        -500 that always holds, so the last window ends at the segment end. With +500 it
        need not: on chrM the windows start at 1000 + 1500k, the last at 83500 (ending at
        84500), and the next would start at 85000 > 84779, so the last 279 bp stay uncovered
        - never more than one spacing.
        """
        for spacing in (500, -500):
            tiles = self.tile(spacing)
            for chrom in ("chrI", "chrM"):
                with self.subTest(spacing=spacing, chrom=chrom):
                    wins = tiles[chrom]
                    gaps = {s2 - e1 for (_, e1), (s2, _) in zip(wins[:-2], wins[1:-1])}
                    self.assertEqual(gaps, {spacing})
                    tail = self.lengths[chrom] - self.PAD - wins[-1][1]
                    if spacing < 0:
                        self.assertEqual(tail, 0)
                    else:
                        self.assertTrue(0 <= tail <= spacing)
        self.assertEqual(self.tile(500)["chrM"][-1], (83500, 84500))

    def test_windows_avoid_n(self) -> None:
        """On real chrI sequence with N runs written in, no tile's *input* window holds an N,
        and every stretch of clean sequence long enough for one window gets one.

        The fasta is the first 20 kb of chrI with N over [5000, 5100) and [12000, 12010).
        Clean segments: [0, 5000), [5100, 12000), [12010, 20000), all >= 3000 bp.
        """
        seq = list(self.genome.fetch("chrI", 0, 20000))
        for lo, hi in ((5000, 5100), (12000, 12010)):
            seq[lo:hi] = "N" * (hi - lo)
        path = os.path.join(_TMP["dir"], "nRuns.fa")
        with open(path, "w") as fp:
            fp.write(">chrN\n" + "".join(seq) + "\n")
        pysam.faidx(path)
        with pysam.FastaFile(path) as mini:
            tiles = list(bedUtils.createTilingRegions(self.INPUT, self.OUTPUT, mini, 0))
            for t in tiles:
                inSeq = mini.fetch(t.chrom, t.start - self.PAD, t.end + self.PAD)
                self.assertEqual(len(inSeq), self.INPUT)
                self.assertNotIn("N", inSeq)
        for lo, hi in ((0, 5000), (5100, 12000), (12010, 20000)):
            inside = [t for t in tiles if lo + self.PAD <= t.start and t.end <= hi - self.PAD]
            self.assertGreater(len(inside), 0, f"no tile in segment [{lo}, {hi})")


class TestSortBed(unittest.TestCase):
    """sortBed orders by chromosome name, then start, like ``bedtools sort``."""

    def test_matches_bedtools_on_shuffled_abf1(self) -> None:
        """Shuffled Abf1 sites come back in bedtools' order, with every field intact."""
        intervals = list(pybedtools.BedTool(_ABF1))
        random.Random(20261112).shuffle(intervals)
        ours = bedUtils.sortBed(intervals)
        theirs = pybedtools.BedTool(intervals).saveas().sort()
        self.assertEqual([str(i) for i in ours], [str(i) for i in theirs])

    def test_accepts_a_bedtool(self) -> None:
        """A BedTool works as input as well as a list."""
        bed = pybedtools.BedTool([pybedtools.Interval("chrII", 5, 10),
                                  pybedtools.Interval("chrI", 50, 60),
                                  pybedtools.Interval("chrI", 7, 9)])
        self.assertEqual([(i.chrom, i.start) for i in bedUtils.sortBed(bed)],
                         [("chrI", 7), ("chrI", 50), ("chrII", 5)])


class TestLineToInterval(unittest.TestCase):
    """lineToInterval skips blank and comment lines and parses bed3/bed6 lines."""

    def test_blank_and_comment_lines(self) -> None:
        """Empty, whitespace-only and '#' lines give False."""
        for line in ("", "\n", "   \t \n", "# a comment\n", "#chrI\t1\t2\n"):
            with self.subTest(line=line):
                self.assertIs(bedUtils.lineToInterval(line), False)

    def test_bed3_and_bed6(self) -> None:
        """Tab- and space-separated lines parse to the same Interval."""
        iv = bedUtils.lineToInterval("chrI\t10\t20\n")
        self.assertEqual((iv.chrom, iv.start, iv.end), ("chrI", 10, 20))
        for line in ("chrI\t10\t20\tabf1\t0.5\t-\n", "chrI 10 20 abf1 0.5 -\n"):
            with self.subTest(line=line):
                iv = bedUtils.lineToInterval(line)
                self.assertEqual((iv.chrom, iv.start, iv.end, iv.name, iv.score, iv.strand),
                                 ("chrI", 10, 20, "abf1", "0.5", "-"))


class TestMetapeakWorkers(unittest.TestCase):
    """metapeak's result does not depend on how many workers there are or get work."""

    def reference(self, intervals: list[pybedtools.Interval]) -> np.ndarray:
        """Single-threaded stranded mean profile."""
        bw = pyBigWig.open(_MNASE)
        try:
            profiles = []
            for iv in intervals:
                vals = np.nan_to_num(np.array(bw.values(iv.chrom, iv.start, iv.end)))
                profiles.append(vals[::-1] if iv.strand == "-" else vals)
        finally:
            bw.close()
        return np.mean(profiles, axis=0)

    def test_more_workers_than_intervals(self) -> None:
        """Two intervals and five workers: idle workers contribute nothing."""
        intervals = list(pybedtools.BedTool(_ABF1))[:2]
        got = bedUtils.metapeak(intervals, _MNASE, numThreads=5)
        np.testing.assert_allclose(got, self.reference(intervals), atol=1e-6)

    def test_default_worker_count(self) -> None:
        """numThreads=None (one worker per available CPU) gives the same answer."""
        intervals = list(pybedtools.BedTool(_ABF1))[:40]
        got = bedUtils.metapeak(intervals, _MNASE)
        np.testing.assert_allclose(got, self.reference(intervals), atol=1e-6)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
