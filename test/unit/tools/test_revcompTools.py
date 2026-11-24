#!/usr/bin/env python3
"""Workflow tests for ``bin/revcompTools``, which makes reverse-complement augmentation data.

Made with an AI tool (Claude Code), 2026-11-12.

The tool (1) writes a fasta of model inputs (``--input-length`` windows centred on each bed
region), reverse-complemented with ``--revcomp``, plus a bed of the regions that fit on the
chromosome, and (2) copies a bigwig, reversing the values inside each bed region with
``--revcomp``. For augmentation the two must stay aligned: output base ``j`` of a flipped
profile must sit over the same genomic base as input position ``pad + j`` of the
reverse-complemented sequence. That holds when ``2 * inputStart + inputLength`` equals
``regionStart + regionEnd`` for every region, which is asserted.

Expectations come from pysam (forward sequence, complemented with ``str.translate``) and
pyBigWig reads of the input, not from BPReveal's one-hot helpers.

Fixtures: ``demoData/sacCer3.fa``; ``demoData/abf1.bed``, whose 8 chrI sites become 1000-bp
output windows (non-overlapping), plus one hand-made window at chrI:200-1200, too close to
the chromosome start for a 3092-bp input, which the tool must drop; ``demoData/
mnase_midpoint.bw``, cut down to chrI and chrM in setUpClass to keep the run short.

Run with::

    python -m unittest -v tools.test_revcompTools   # from test/unit
    python -m unittest discover -s test/unit        # whole suite, from repo root
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyBigWig
import pysam

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_BIGWIG = suiteSetup.demoDataPath("mnase_midpoint.bw")
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "revcompTools")
_INPUT_LENGTH = 3092
_OUTPUT_LENGTH = 1000
_EDGE_REGION = ("chrI", 200, 1200, "nearEdge")
_BW_CHROMS = ("chrI", "chrM")
_COMPLEMENT = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")
_TIMEOUT = 600

Region = tuple[str, int, int, str]


def _readChrom(fname: str, chrom: str) -> np.ndarray:
    """Read one whole chromosome of a bigwig, NaN as 0."""
    bw = pyBigWig.open(fname)
    try:
        return np.nan_to_num(np.array(bw.values(chrom, 0, bw.chroms(chrom))))
    finally:
        bw.close()


def _readFasta(fname: str) -> list[tuple[str, str]]:
    """Read a fasta file into (header without '>', sequence) pairs, in file order."""
    records: list[tuple[str, str]] = []
    with open(fname, "r") as fp:
        for line in fp:
            line = line.rstrip("\n")
            if line.startswith(">"):
                records.append((line[1:], ""))
            elif records:
                records[-1] = (records[-1][0], records[-1][1] + line)
    return records


def _runTool(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """Run ``bin/revcompTools``; raise on failure if ``check``."""
    proc = subprocess.run([sys.executable, _TOOL] + args, capture_output=True, text=True,
                          check=False, timeout=_TIMEOUT)
    if check and proc.returncode != 0:
        raise AssertionError(f"revcompTools exited {proc.returncode}\n{proc.stderr[-3000:]}")
    return proc


class TestRevcompTools(unittest.TestCase):
    """Reverse-complement fasta/bed output and bigwig flipping."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.regions: list[Region] = []
        with open(_ABF1, "r") as fp:
            for line in fp:
                chrom, start, end = line.split()[:3]
                if chrom == "chrI":
                    mid = (int(start) + int(end)) // 2
                    cls.regions.append((chrom, mid - _OUTPUT_LENGTH // 2,
                                        mid + _OUTPUT_LENGTH // 2, f"abf1_{mid}"))
        cls.regions.sort()
        ends = [r[2] for r in cls.regions[:-1]]
        starts = [r[1] for r in cls.regions[1:]]
        assert all(e <= s for e, s in zip(ends, starts)), "fixture windows overlap"
        cls.keptRegions = list(cls.regions)
        cls.bedWithEdge = os.path.join(cls.tmpdir, "regions_withEdge.bed")
        cls.bedNoEdge = os.path.join(cls.tmpdir, "regions_noEdge.bed")
        for fname, regs in ((cls.bedWithEdge, [_EDGE_REGION] + cls.regions),
                            (cls.bedNoEdge, cls.regions)):
            with open(fname, "w") as fp:
                for chrom, start, end, name in regs:
                    fp.write(f"{chrom}\t{start}\t{end}\t{name}\n")
        cls.smallBw = os.path.join(cls.tmpdir, "small.bw")
        bw = pyBigWig.open(cls.smallBw, "w")
        bw.addHeader([(c, len(_readChrom(_BIGWIG, c))) for c in _BW_CHROMS])
        for c in _BW_CHROMS:
            bw.addEntries(c, 0, values=[float(v) for v in _readChrom(_BIGWIG, c)],
                          span=1, step=1)
        bw.close()

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _fastaAndBed(self, revcomp: bool) -> tuple[list[tuple[str, str]], list[list[str]]]:
        """Run the fasta/bed mode on the bed with the edge region; return both outputs."""
        tag = "rc" if revcomp else "fwd"
        fa = os.path.join(self.tmpdir, f"{tag}.fa")
        bed = os.path.join(self.tmpdir, f"{tag}.bed")
        _runTool(["--bed", self.bedWithEdge, "--genome", _GENOME, "--input-length",
                  str(_INPUT_LENGTH), "--output-fasta", fa, "--output-bed", bed]
                 + (["--revcomp"] if revcomp else []))
        with open(bed, "r") as fp:
            bedRows = [line.split() for line in fp]
        return _readFasta(fa), bedRows

    def test_revcomp_fasta_and_surviving_regions(self) -> None:
        """--revcomp: one revcomp input window per kept region; the edge region is dropped."""
        records, bedRows = self._fastaAndBed(True)
        self.assertEqual([r[:4] for r in bedRows],
                         [[c, str(s), str(e), n] for c, s, e, n in self.keptRegions])
        self.assertEqual(len(records), len(self.keptRegions))
        with pysam.FastaFile(_GENOME) as genome:
            for (header, seq), (chrom, start, end, _) in zip(records, self.keptRegions):
                inStart = (start + end) // 2 - _INPUT_LENGTH // 2
                self.assertEqual(header, f"{chrom},{inStart},{inStart + _INPUT_LENGTH}")
                forward = genome.fetch(chrom, inStart, inStart + _INPUT_LENGTH)
                self.assertEqual(seq, forward.translate(_COMPLEMENT)[::-1])
                # Alignment with the flipped profile (see the module docstring).
                self.assertEqual(2 * inStart + _INPUT_LENGTH, start + end)

    def test_forward_fasta_without_revcomp(self) -> None:
        """Without --revcomp, the fasta holds the forward genome windows."""
        records, _ = self._fastaAndBed(False)
        with pysam.FastaFile(_GENOME) as genome:
            for header, seq in records:
                chrom, start, end = header.split(",")
                self.assertEqual(seq, genome.fetch(chrom, int(start), int(end)))

    def test_dropping_regions_without_output_bed_is_refused(self) -> None:
        """If a region does not fit, the tool insists on --output-bed (nonzero exit)."""
        fa = os.path.join(self.tmpdir, "refused.fa")
        proc = _runTool(["--bed", self.bedWithEdge, "--genome", _GENOME, "--input-length",
                         str(_INPUT_LENGTH), "--output-fasta", fa, "--revcomp"], check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("you have to save a bed", proc.stderr)
        # When every region fits, a fasta alone is fine.
        _runTool(["--bed", self.bedNoEdge, "--genome", _GENOME, "--input-length",
                  str(_INPUT_LENGTH), "--output-fasta", fa, "--revcomp"])
        self.assertEqual(len(_readFasta(fa)), len(self.regions))

    def test_bigwig_values_are_reversed_inside_regions_only(self) -> None:
        """--revcomp bigwig: values reversed within each region, identical elsewhere."""
        out = os.path.join(self.tmpdir, "flipped.bw")
        _runTool(["--bed", self.bedNoEdge, "--input-bigwig", self.smallBw,
                  "--output-bigwig", out, "--revcomp"])
        orig = _readChrom(self.smallBw, "chrI")
        flipped = _readChrom(out, "chrI")
        expected = orig.copy()
        for _, start, end, _ in self.regions:
            expected[start:end] = orig[start:end][::-1]
            self.assertFalse(np.array_equal(orig[start:end], orig[start:end][::-1]))
        np.testing.assert_array_equal(flipped, expected)
        np.testing.assert_array_equal(_readChrom(out, "chrM"), _readChrom(self.smallBw, "chrM"))
        # Flipping is an involution: doing it again restores the original track.
        again = os.path.join(self.tmpdir, "flippedTwice.bw")
        _runTool(["--bed", self.bedNoEdge, "--input-bigwig", out, "--output-bigwig", again,
                  "--revcomp"])
        np.testing.assert_array_equal(_readChrom(again, "chrI"), orig)

    def test_bigwig_without_revcomp_is_a_copy(self) -> None:
        """Without --revcomp the bigwig is copied unchanged (all chromosomes)."""
        out = os.path.join(self.tmpdir, "copy.bw")
        _runTool(["--bed", self.bedNoEdge, "--input-bigwig", self.smallBw,
                  "--output-bigwig", out])
        bw = pyBigWig.open(out)
        self.assertEqual(set(bw.chroms()), set(_BW_CHROMS))
        bw.close()
        for chrom in _BW_CHROMS:
            np.testing.assert_array_equal(_readChrom(out, chrom),
                                          _readChrom(self.smallBw, chrom))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
