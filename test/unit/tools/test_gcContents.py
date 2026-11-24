#!/usr/bin/env python3
"""Tests for ``bin/gcContents``, which subsamples bias regions to match the peaks' GC content.

Made with an AI tool (Claude Code), 2026-11-12.

Workflow test (real data): peaks are 1 kb windows centred on all 656 Abf1 sites of
``demoData/abf1.bed``; the candidate bias regions are 1 kb windows every 2 kb along chrI,
chrIII and chrM of ``demoData/sacCer3.fa``. Yeast mitochondrial DNA is very AT-rich (the 43
chrM windows average 176 G/C per kb, against ~384 for the peaks), so a correct GC match must
throw the chrM windows out and bring the selected distribution close to the peaks'. GC is
counted independently with pysam and ``str.count``; closeness is the Kolmogorov-Smirnov
distance between the GC-count distributions. Measured 2026-11-12 at the default strictness
0.9: 180 regions selected, none from chrM, KS 0.06 (0.20 before selection), mean 381.4 G/C
(peaks 383.8); at strictness 0.98, 106 regions.

Unit tests: hand-worked correction factors for a tiny histogram, and ``getGc`` /
``applyCorrection`` on a small hand-written fasta.

Not tested here because it is a bug (reported 2026-11-12; held back until fixed): at a
lower strictness (0.8 or below with this fixture, including the help text's "lax" 0.5) the
strictness quantile is taken over mostly-empty GC bins, every factor becomes 0/0 = NaN, and
the tool selects nothing while exiting 0.

Run with::

    python -m unittest -v tools.test_gcContents   # from test/unit
    python -m unittest discover -s test/unit      # whole suite, from repo root
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pybedtools
import pysam

from bpreveal.tools import gcContents

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "gcContents")
_WIDTH = 1000
_BIAS_CHROMS = ("chrI", "chrIII", "chrM")
_BIAS_STEP = 2000
_TIMEOUT = 600


def _gcCounts(bedFname: str, genome: pysam.FastaFile) -> tuple[np.ndarray, list[str]]:
    """Count G+C (either case) in every region of a bed file.

    :return: ``(counts, chroms)``, in file order.
    """
    counts, chroms = [], []
    with open(bedFname, "r") as fp:
        for line in fp:
            chrom, start, end = line.split()[:3]
            seq = genome.fetch(chrom, int(start), int(end)).upper()
            counts.append(seq.count("G") + seq.count("C"))
            chroms.append(chrom)
    return np.array(counts), chroms


def _ksDistance(a: np.ndarray, b: np.ndarray) -> float:
    """Kolmogorov-Smirnov distance between two samples of integer GC counts."""
    grid = np.arange(0, _WIDTH + 1)
    cdfA = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdfB = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(cdfA - cdfB)))


class TestGcMatchingWorkflow(unittest.TestCase):
    """bin/gcContents on Abf1 peaks vs. nuclear + mitochondrial background windows."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.genome = pysam.FastaFile(_GENOME)
        cls.peaks = os.path.join(cls.tmpdir, "peaks.bed")
        cls.bias = os.path.join(cls.tmpdir, "bias.bed")
        with open(_ABF1, "r") as inp, open(cls.peaks, "w") as out:
            for line in inp:
                chrom, start, end = line.split()[:3]
                mid = (int(start) + int(end)) // 2
                if mid - _WIDTH // 2 >= 0 and \
                        mid + _WIDTH // 2 <= cls.genome.get_reference_length(chrom):
                    out.write(f"{chrom}\t{mid - _WIDTH // 2}\t{mid + _WIDTH // 2}\n")
        with open(cls.bias, "w") as out:
            for chrom in _BIAS_CHROMS:
                for start in range(0, cls.genome.get_reference_length(chrom) - _WIDTH,
                                   _BIAS_STEP):
                    out.write(f"{chrom}\t{start}\t{start + _WIDTH}\n")
        cls.selected = cls._run("default", [])

    @classmethod
    def tearDownClass(cls) -> None:
        cls.genome.close()
        shutil.rmtree(cls.tmpdir)

    @classmethod
    def _run(cls, name: str, extra: list[str]) -> str:
        """Run gcContents (non-interactive matplotlib); return the output bed's name."""
        out = os.path.join(cls.tmpdir, f"selected_{name}.bed")
        proc = subprocess.run([sys.executable, _TOOL, "--peaks", cls.peaks, "--bias", cls.bias,
                               "--genome", _GENOME, "--output", out] + extra,
                              capture_output=True, text=True, check=False, timeout=_TIMEOUT,
                              env=dict(os.environ, MPLBACKEND="Agg"))
        if proc.returncode != 0:
            raise AssertionError(f"gcContents exited {proc.returncode}\n{proc.stderr[-3000:]}")
        return out

    def test_selection_is_a_subset_of_the_bias_regions(self) -> None:
        """Every selected line is one of the candidate bias lines, each at most once."""
        with open(self.bias, "r") as fp:
            biasLines = set(fp.read().splitlines())
        with open(self.selected, "r") as fp:
            selLines = fp.read().splitlines()
        self.assertTrue(set(selLines) <= biasLines)
        self.assertEqual(len(selLines), len(set(selLines)))

    def test_selected_gc_matches_the_peaks(self) -> None:
        """The AT-rich chrM windows are all rejected and the GC distributions get close."""
        peakGc, _ = _gcCounts(self.peaks, self.genome)
        biasGc, biasChroms = _gcCounts(self.bias, self.genome)
        selGc, selChroms = _gcCounts(self.selected, self.genome)
        # The fixture really has the contrast the test relies on.
        self.assertEqual(biasChroms.count("chrM"), 43)
        self.assertLess(np.mean(biasGc[np.array(biasChroms) == "chrM"]), 250)
        self.assertGreater(_ksDistance(biasGc, peakGc), 0.15)
        # The selection.
        self.assertNotIn("chrM", selChroms)
        self.assertGreater(len(selGc), 100)
        self.assertLess(abs(np.mean(selGc) - np.mean(peakGc)), 0.01 * _WIDTH)
        self.assertLess(_ksDistance(selGc, peakGc), 0.5 * _ksDistance(biasGc, peakGc))

    def test_seeded_and_stricter_means_smaller(self) -> None:
        """The run is reproducible (seeded), and a higher strictness keeps fewer regions."""
        again = self._run("again", ["--strictness", "0.9"])  # 0.9 is the default
        with open(self.selected) as a, open(again) as b:
            self.assertEqual(a.read(), b.read())
        strict = self._run("strict", ["--strictness", "0.98"])
        with open(self.selected) as a, open(strict) as b:
            numDefault, numStrict = len(a.readlines()), len(b.readlines())
        self.assertGreater(numStrict, 0)
        self.assertLess(numStrict, numDefault)


class TestGcHelpers(unittest.TestCase):
    """getCorrectionFactors, getGc and applyCorrection on hand-worked inputs."""

    def test_correction_factors_hand_worked(self) -> None:
        """Peaks half GC=2, half GC=3; bias GC=1:2:3 in 1:2:1 -> factors [0, 0, 1, 2]/2.

        Sampling the bias with these factors keeps 4 * 0.5 = 2 regions at GC 2 and
        2 * 1 = 2 at GC 3, i.e. the peaks' 50/50 split. Bins without peaks get 0.
        """
        peaks = {2: 2, 3: 2}
        bias = {1: 2, 2: 4, 3: 2}
        cf = gcContents.getCorrectionFactors(peaks, bias, 1.0)
        np.testing.assert_allclose(cf, [0, 0, 0.5, 1.0])
        kept = {gc: bias[gc] * cf[gc] for gc in bias}
        self.assertAlmostEqual(kept[2], kept[3])
        self.assertEqual(kept[1], 0)
        # strictness 0.9: clip at the 0.9 quantile of [0, 0, 1, 2], which is 1.7
        # (linear interpolation at position 2.7), then rescale to a maximum of 1.
        cf = gcContents.getCorrectionFactors(peaks, bias, 0.9)
        np.testing.assert_allclose(cf, [0, 0, 1 / 1.7, 1.0])

    def test_get_gc_and_apply_correction(self) -> None:
        """G/C counted in either case; a region with N gets -1 and is never selected."""
        tmpdir = tempfile.mkdtemp()
        try:
            fasta = os.path.join(tmpdir, "tiny.fa")
            with open(fasta, "w") as fp:
                fp.write(">upper\nGGCCAATT\n>lower\nggccaatt\n>withN\nACGTNACGT\n"
                         ">withLowerN\nacgtnacgt\n>allAT\nATATATAT\n")
            pysam.faidx(fasta)
            names = ("upper", "lower", "withN", "withLowerN", "allAT")
            intervals = [pybedtools.Interval(n, 0, 8) for n in names]
            with pysam.FastaFile(fasta) as genome:
                self.assertEqual([gcContents.getGc(iv, genome) for iv in intervals],
                                 [4, 4, -1, -1, 0])
                rng = np.random.default_rng(0)
                keepAll = gcContents.applyCorrection(pybedtools.BedTool(intervals),
                                                     np.ones(9), genome, rng)
                self.assertEqual([iv.chrom for iv in keepAll], ["upper", "lower", "allAT"])
                onlyGc4 = np.zeros(9)
                onlyGc4[4] = 1.0
                kept = gcContents.applyCorrection(pybedtools.BedTool(intervals), onlyGc4,
                                                  genome, rng)
                self.assertEqual([iv.chrom for iv in kept], ["upper", "lower"])
        finally:
            shutil.rmtree(tmpdir)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
