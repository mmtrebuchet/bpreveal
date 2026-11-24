#!/usr/bin/env python3
"""Tests for the region utilities in bpreveal.bedUtils: resize, tileSegments, metapeak,
sequenceChecker, makeWhitelistSegments.

Made with an AI tool (Claude Code).

Fixtures (in ``demoData/``): ``sacCer3.fa`` (the yeast genome), ``mnase_midpoint.bw`` (MNase
midpoint coverage over sacCer3), and ``abf1.bed`` (656 stranded 15-bp Abf1 motif sites). The
metapeak test builds a real Abf1 MNase-midpoint metapeak and checks it against an independent
single-threaded computation.

(``TestMakeWhitelistSegments`` was added with an AI tool (Claude Code) on 2026-10-30, after
the 5.3.0 fromstring fix, as was the 5.3.0 update to ``TestResize.test_start_mode``.)

Run with::

    python -m unittest -v bedUtils.test_bedutils  # from test/unit
    python -m unittest discover -s test/unit      # whole suite, from repo root
"""
import os
import shutil
import tempfile
import unittest
import warnings

import numpy as np
import pybedtools
import pyBigWig
import pysam

from bpreveal import bedUtils

import suiteSetup

_FASTA = suiteSetup.demoDataPath("sacCer3.fa")
_BIGWIG = suiteSetup.demoDataPath("mnase_midpoint.bw")
_BED = suiteSetup.demoDataPath("abf1.bed")
_CHR1_LEN = 230218  # from sacCer3.fa.fai


class TestResize(unittest.TestCase):
    """resize repositions an interval to a fixed width, or returns False off the chrom edge."""

    @classmethod
    def setUpClass(cls):
        cls.genome = pysam.FastaFile(_FASTA)

    @classmethod
    def tearDownClass(cls):
        cls.genome.close()

    def test_center_mode_math_and_field_preservation(self):
        """center mode centers the new interval and keeps chrom/name/score/strand."""
        iv = pybedtools.Interval("chrI", 108788, 108803, name="abf1", score="0.5", strand="-")
        out = bedUtils.resize(iv, "center", 1000, self.genome)
        center = (108788 + 108803) // 2
        self.assertEqual((out.start, out.end), (center - 500, center - 500 + 1000))
        self.assertEqual(out.end - out.start, 1000)
        self.assertEqual(out.chrom, "chrI")
        self.assertEqual(out.name, "abf1")
        self.assertEqual(out.strand, "-")

    def test_start_mode(self):
        """start mode keeps the start coordinate and sets end = start + width.

        Regression test for the 5.3.0 fix (commit cd269d8). Before 5.3.0 the code shifted the
        start back by width//2 (here it would have given 108288), contradicting the docstring.
        Note that start mode ignores strand: a '-' strand interval still keeps its *left* edge.
        """
        iv = pybedtools.Interval("chrI", 108788, 108803, name="abf1", score="0.5", strand="-")
        out = bedUtils.resize(iv, "start", 1000, self.genome)
        self.assertEqual((out.start, out.end), (108788, 108788 + 1000))
        self.assertEqual(out.chrom, "chrI")
        self.assertEqual(out.name, "abf1")
        self.assertEqual(out.strand, "-")

    def test_off_edge_returns_false(self):
        """An interval that would run past either chromosome edge returns False."""
        near_start = pybedtools.Interval("chrI", 10, 25)
        self.assertIs(bedUtils.resize(near_start, "center", 1000, self.genome), False)
        near_end = pybedtools.Interval("chrI", _CHR1_LEN - 18, _CHR1_LEN - 3)
        self.assertIs(bedUtils.resize(near_end, "center", 1000, self.genome), False)

    def test_none_mode_checks_width(self):
        """none mode returns the interval when its width already matches, else raises."""
        good = pybedtools.Interval("chrI", 1000, 1015)  # width 15
        out = bedUtils.resize(good, "none", 15, self.genome)
        self.assertEqual((out.start, out.end), (1000, 1015))
        with self.assertRaises(ValueError):
            bedUtils.resize(good, "none", 1000, self.genome)

    def test_bad_mode_raises(self):
        """An unsupported mode raises ValueError."""
        iv = pybedtools.Interval("chrI", 1000, 1015)
        with self.assertRaises(ValueError):
            bedUtils.resize(iv, "bogus", 15, self.genome)


class TestTileSegments(unittest.TestCase):
    """tileSegments lays outputLength windows across shrunk segments, incl. an end-cap window."""

    def test_docstring_example(self):
        """The exact example from the docstring: inputLength 10, outputLength 6, spacing 5."""
        segments = pybedtools.BedTool([pybedtools.Interval("chrI", 0, 30)])
        tiles = list(bedUtils.tileSegments(10, 6, segments, 5))
        # padding = (10-6)//2 = 2, so the segment shrinks to [2, 28); windows are placed at
        # spacing 5, and a final window is pulled back to end exactly at 28.
        self.assertEqual([(t.start, t.end) for t in tiles], [(2, 8), (13, 19), (22, 28)])

    def test_all_windows_have_output_length(self):
        """Every emitted window is exactly outputLength wide."""
        segments = pybedtools.BedTool([pybedtools.Interval("chrI", 0, 100)])
        tiles = list(bedUtils.tileSegments(10, 6, segments, 5))
        self.assertTrue(all(t.end - t.start == 6 for t in tiles))

    def test_segment_too_small_after_shrink_is_dropped(self):
        """A segment that shrinks below outputLength yields no windows."""
        # [0, 8) shrinks by padding 2 to [2, 6), width 4 < outputLength 6 -> dropped.
        segments = pybedtools.BedTool([pybedtools.Interval("chrI", 0, 8)])
        self.assertEqual(len(list(bedUtils.tileSegments(10, 6, segments, 5))), 0)


class TestMetapeak(unittest.TestCase):
    """metapeak builds a stranded average profile across equal-width intervals."""

    @classmethod
    def setUpClass(cls):
        cls.intervals = list(pybedtools.BedTool(_BED))
        cls.width = cls.intervals[0].end - cls.intervals[0].start

    def _reference(self, intervals):
        """Independent single-threaded stranded metapeak (no multiprocessing)."""
        bw = pyBigWig.open(_BIGWIG)
        try:
            acc = np.zeros(self.width)
            for iv in intervals:
                vals = np.nan_to_num(bw.values(iv.chrom, iv.start, iv.end))
                if iv.strand == "-":
                    vals = vals[::-1]
                acc += vals
            return acc / len(intervals)
        finally:
            bw.close()

    def test_matches_independent_reference(self):
        """The real Abf1 metapeak matches an independent single-threaded computation."""
        got = bedUtils.metapeak(pybedtools.BedTool(_BED), _BIGWIG, numThreads=1)
        self.assertEqual(got.shape, (self.width,))
        np.testing.assert_allclose(got, self._reference(self.intervals), atol=1e-4)

    def test_threaded_matches_single_threaded(self):
        """Multiple workers accumulate to the same result as one worker."""
        one = bedUtils.metapeak(pybedtools.BedTool(_BED), _BIGWIG, numThreads=1)
        many = bedUtils.metapeak(pybedtools.BedTool(_BED), _BIGWIG, numThreads=4)
        np.testing.assert_allclose(one, many, atol=1e-4)

    def test_negative_strand_is_reversed(self):
        """A single '-' interval's profile is the reversed bigwig values over that span."""
        iv = self.intervals[0]
        minus = pybedtools.Interval(iv.chrom, iv.start, iv.end, name="x", strand="-")
        got = bedUtils.metapeak(pybedtools.BedTool([minus]), _BIGWIG, numThreads=1)
        bw = pyBigWig.open(_BIGWIG)
        try:
            raw = np.nan_to_num(bw.values(iv.chrom, iv.start, iv.end))
        finally:
            bw.close()
        np.testing.assert_allclose(got, raw[::-1], atol=1e-4)

    def test_unequal_width_intervals_raise(self):
        """Intervals of differing widths trip the width-consistency assertion."""
        bad = pybedtools.BedTool([
            pybedtools.Interval("chrI", 1000, 1015),
            pybedtools.Interval("chrI", 2000, 2030)])
        with self.assertRaises(AssertionError):
            bedUtils.metapeak(bad, _BIGWIG, numThreads=1)


class TestSequenceChecker(unittest.TestCase):
    """sequenceChecker returns True only when an interval's sequence is pure ACGT."""

    @classmethod
    def setUpClass(cls):
        cls.genome = pysam.FastaFile(_FASTA)

    @classmethod
    def tearDownClass(cls):
        cls.genome.close()

    def test_pure_acgt_region_passes(self):
        """A normal region of the yeast genome is all ACGT."""
        self.assertTrue(
            bedUtils.sequenceChecker(pybedtools.Interval("chrI", 1000, 1100), self.genome))

    def test_region_with_n_fails(self):
        """A region containing an N is rejected (built as a tiny temp fasta)."""
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "mini.fa")
            with open(path, "w") as fp:
                fp.write(">chrTest\nACGTNNNNACGT\n")
            pysam.faidx(path)
            with pysam.FastaFile(path) as mini:
                # [4, 8) is "NNNN"
                self.assertFalse(
                    bedUtils.sequenceChecker(pybedtools.Interval("chrTest", 4, 8), mini))
                # [0, 4) is "ACGT"
                self.assertTrue(
                    bedUtils.sequenceChecker(pybedtools.Interval("chrTest", 0, 4), mini))
        finally:
            shutil.rmtree(tmpdir)


def _readFai(faiFname: str) -> dict[str, int]:
    """Chromosome lengths straight from a ``.fai`` text file (independent of pysam).

    :param faiFname: path to a samtools fasta index.
    :return: ``{chromName: length}``.
    """
    lengths = {}
    with open(faiFname) as fp:
        for line in fp:
            fields = line.split("\t")
            lengths[fields[0]] = int(fields[1])
    return lengths


def _asTuples(bedTool: pybedtools.BedTool) -> list[tuple[str, int, int]]:
    """``(chrom, start, end)`` for every interval, sorted, for order-insensitive comparison."""
    return sorted((iv.chrom, iv.start, iv.end) for iv in bedTool)


class TestMakeWhitelistSegments(unittest.TestCase):
    """makeWhitelistSegments returns the complement of (N runs + blacklist), per chromosome.

    This function had no coverage until 5.3.0, when it turned out to have been broken by a
    lingering ``np.fromstring`` call (fixed in commit 7f67f37). Expected intervals below are
    worked out by hand from the inputs, not computed with BPReveal.

    On this env's numpy (2.0.1) the old ``np.fromstring`` call only emitted a
    DeprecationWarning, so every call here goes through ``_whitelist``, which turns
    DeprecationWarnings raised from bpreveal code into errors. That makes the old code fail
    here too (checked on 2026-10-30 by running these tests against the pre-fix code), and
    flags the next deprecated numpy call before a numpy upgrade turns it into a crash.
    """

    @classmethod
    def setUpClass(cls):
        cls.genome = pysam.FastaFile(_FASTA)
        cls.chromLengths = _readFai(_FASTA + ".fai")

    @classmethod
    def tearDownClass(cls):
        cls.genome.close()

    @staticmethod
    def _whitelist(genome: pysam.FastaFile,
                   blacklist: pybedtools.BedTool | None = None) -> pybedtools.BedTool:
        """makeWhitelistSegments with DeprecationWarnings from bpreveal modules made errors.

        The ``module`` filter matches the module the warning is attributed to, which for
        numpy's deprecations is the calling line, i.e. ``bpreveal.bedUtils``. Warnings from
        pybedtools/pysam internals are left alone, so a library update can't make this flaky.
        """
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=DeprecationWarning, module=r"bpreveal\.")
            return bedUtils.makeWhitelistSegments(genome, blacklist)

    def test_no_blacklist_gives_whole_chromosomes(self):
        """sacCer3 has no N bases, so with no blacklist every chromosome is one segment."""
        got = self._whitelist(self.genome)
        expected = sorted((c, 0, n) for c, n in self.chromLengths.items())
        self.assertEqual(_asTuples(got), expected)

    def test_blacklist_regions_are_excluded(self):
        """Blacklisted spans (overlapping, edge-touching, off-end, unknown-chrom) are cut out.

        Blacklist, against the real sacCer3 lengths (chrI 230218, chrII 813184, chrM 85779):

        * chrI [100, 200) and [150, 300): overlapping, so [100, 300) is removed.
        * chrI [230000, 240000): runs off the chromosome end; clipped, so chrI ends at 230000.
        * chrM [0, 10): touches the chromosome start, so chrM starts at 10.
        * chrII [900000, 900100): starts past the end of chrII; ignored.
        * chrFake [0, 100): not in the genome; ignored.
        """
        blacklist = pybedtools.BedTool([
            pybedtools.Interval("chrI", 100, 200), pybedtools.Interval("chrI", 150, 300),
            pybedtools.Interval("chrI", 230000, 240000), pybedtools.Interval("chrM", 0, 10),
            pybedtools.Interval("chrII", 900000, 900100),
            pybedtools.Interval("chrFake", 0, 100)])
        got = self._whitelist(self.genome, blacklist)
        expected = [(c, 0, n) for c, n in self.chromLengths.items() if c not in ("chrI", "chrM")]
        expected += [("chrI", 0, 100), ("chrI", 300, 230000), ("chrM", 10, 85779)]
        self.assertEqual(_asTuples(got), sorted(expected))

    def test_n_runs_and_blacklist_together(self):
        """N/n runs (incl. at both ends, and an all-N contig) and the blacklist combine.

        The fasta is the real first 1000 bp of sacCer3 chrI with N runs written over
        [0, 2), [100, 110), [997, 1000) and a lowercase run over [500, 505), plus a second
        contig that is all N. The blacklist adds [110, 120), abutting an N run, and [200, 250).
        Excluded on chrMini: [0,2) [100,120) [200,250) [500,505) [997,1000).
        """
        seq = list(self.genome.fetch("chrI", 0, 1000))
        for lo, hi, letter in ((0, 2, "N"), (100, 110, "N"), (500, 505, "n"), (997, 1000, "N")):
            seq[lo:hi] = letter * (hi - lo)
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "mini.fa")
            with open(path, "w") as fp:
                fp.write(">chrMini\n" + "".join(seq) + "\n>chrAllN\n" + "N" * 50 + "\n")
            pysam.faidx(path)
            with pysam.FastaFile(path) as mini:
                nOnly = self._whitelist(mini)
                self.assertEqual(_asTuples(nOnly), [("chrMini", 2, 100), ("chrMini", 110, 500),
                                                    ("chrMini", 505, 997)])
                blacklist = pybedtools.BedTool([pybedtools.Interval("chrMini", 110, 120),
                                                pybedtools.Interval("chrMini", 200, 250)])
                both = self._whitelist(mini, blacklist)
                self.assertEqual(_asTuples(both), [("chrMini", 2, 100), ("chrMini", 120, 200),
                                                   ("chrMini", 250, 500), ("chrMini", 505, 997)])
        finally:
            shutil.rmtree(tmpdir)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
