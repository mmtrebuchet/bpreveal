#!/usr/bin/env python3
"""Workflow tests for ``bin/shiftBigwigs``: MNase endpoint tracks -> midpoint track, and --scan.

Made with an AI tool (Claude Code), 2026-11-12.

``--mnase`` moves the 5' endpoint track 80 bp right and the 3' track 79 bp left and adds
them, so a fragment whose ends are 159 bp apart lands both of its counts on its centre.
``--scan`` writes the cross-correlation of the 3' track against the 5' track (lags -1000 to
999) for the first chromosome; its peak is the typical fragment length.

Fixtures: ``demoData/data/mnase_5.bw`` and ``mnase_3.bw`` (real yeast MNase fragment-end
coverage) and ``demoData/mnase_midpoint.bw`` (the matching fragment-midpoint coverage). To
keep the run short, setUpClass copies chrI (230 kb) and chrM (86 kb) of the two endpoint
tracks into small bigwigs with pyBigWig; chrI also serves the biology checks.

Expectations are computed with numpy from pyBigWig reads: the shifted sum index by index,
and the cross-correlation as explicit dot products. The biology checks compare the tool's
output with the real midpoint track (measured 2026-12-07: Pearson r = 0.566 on chrI after
the shift, -0.128 for the unshifted sum) and the --scan peak with the expected MNase
fragment length (measured peak lag: 159).

Run with::

    python -m unittest -v tools.test_shiftBigwigs   # from test/unit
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

from bpreveal.tools import shiftBigwigs

import suiteSetup

_BW5 = suiteSetup.demoDataPath("data", "mnase_5.bw")
_BW3 = suiteSetup.demoDataPath("data", "mnase_3.bw")
_MIDPOINT = suiteSetup.demoDataPath("mnase_midpoint.bw")
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "shiftBigwigs")
_CHROMS = ("chrI", "chrM")   # both small; chrI comes first, so --scan uses it
_SHIFT5 = 80                 # 5' ends move right by 80
_SHIFT3 = 79                 # 3' ends move left by 79
_TIMEOUT = 600


def _readChrom(fname: str, chrom: str) -> np.ndarray:
    """Read one whole chromosome of a bigwig as float64, with NaN (no data) as 0."""
    bw = pyBigWig.open(fname)
    try:
        return np.nan_to_num(np.array(bw.values(chrom, 0, bw.chroms(chrom))))
    finally:
        bw.close()


def _writeSmallBigwig(src: str, dst: str) -> None:
    """Copy the chromosomes in ``_CHROMS`` of ``src`` into a new bigwig ``dst``."""
    out = pyBigWig.open(dst, "w")
    out.addHeader([(c, len(_readChrom(src, c))) for c in _CHROMS])
    for c in _CHROMS:
        vals = _readChrom(src, c)
        out.addEntries(c, 0, values=[float(v) for v in vals], span=1, step=1)
    out.close()


def _runTool(args: list[str]) -> None:
    """Run ``bin/shiftBigwigs`` with a non-interactive matplotlib, raising on failure."""
    env = dict(os.environ, MPLBACKEND="Agg")
    proc = subprocess.run([sys.executable, _TOOL] + args, capture_output=True, text=True,
                          check=False, timeout=_TIMEOUT, env=env)
    if proc.returncode != 0:
        raise AssertionError(f"shiftBigwigs exited {proc.returncode}\n{proc.stderr[-3000:]}")


class TestShiftBigwigs(unittest.TestCase):
    """--mnase and --scan on chrI + chrM of the real MNase endpoint tracks."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.small5 = os.path.join(cls.tmpdir, "small_5.bw")
        cls.small3 = os.path.join(cls.tmpdir, "small_3.bw")
        _writeSmallBigwig(_BW5, cls.small5)
        _writeSmallBigwig(_BW3, cls.small3)
        cls.midOut = os.path.join(cls.tmpdir, "midpoints.bw")
        _runTool(["--mnase", "--bw5", cls.small5, "--bw3", cls.small3, "--out", cls.midOut])

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def test_mnase_output_is_the_shifted_sum(self) -> None:
        """out[p] = 5'[p - 80] + 3'[p + 79]; positions lacking either strand are 0."""
        bw = pyBigWig.open(self.midOut)
        self.assertEqual(bw.chroms(), {c: len(_readChrom(_BW5, c)) for c in _CHROMS})
        bw.close()
        for chrom in _CHROMS:
            with self.subTest(chrom=chrom):
                d5 = _readChrom(self.small5, chrom)
                d3 = _readChrom(self.small3, chrom)
                length = len(d5)
                expected = np.zeros(length)
                for p in range(_SHIFT5, length - _SHIFT3):
                    expected[p] = d5[p - _SHIFT5] + d3[p + _SHIFT3]
                # Integer counts summed in float32: exact.
                np.testing.assert_array_equal(_readChrom(self.midOut, chrom), expected)

    def test_shifted_ends_track_real_fragment_midpoints(self) -> None:
        """Biology: the shifted ends follow the real midpoint coverage; unshifted ends don't."""
        out = _readChrom(self.midOut, "chrI")
        mid = _readChrom(_MIDPOINT, "chrI")
        unshifted = _readChrom(self.small5, "chrI") + _readChrom(self.small3, "chrI")
        inner = slice(_SHIFT5, len(out) - _SHIFT3)
        rShifted = np.corrcoef(out[inner], mid[inner])[0, 1]
        rUnshifted = np.corrcoef(unshifted[inner], mid[inner])[0, 1]
        self.assertGreater(rShifted, 0.45)
        self.assertLess(rUnshifted, 0.1)

    def test_one_zero_shift_next_to_a_nonzero_one(self) -> None:
        """Shifts [0, -79] in doShift: out[p] = 5'[p] + 3'[p + 79]; the last 79 bases are 0.

        All-zero shifts raise ValueError before any file is opened.
        """
        out = os.path.join(self.tmpdir, "zeroAndMinus79.bw")
        with self.assertRaises(ValueError):
            shiftBigwigs.doShift([self.small5, self.small3], [0, 0], out)
        self.assertFalse(os.path.exists(out))
        shiftBigwigs.doShift([self.small5, self.small3], [0, -_SHIFT3], out)
        for chrom in _CHROMS:
            with self.subTest(chrom=chrom):
                d5 = _readChrom(self.small5, chrom)
                d3 = _readChrom(self.small3, chrom)
                length = len(d5)
                expected = np.zeros(length)
                for p in range(length - _SHIFT3):
                    expected[p] = d5[p] + d3[p + _SHIFT3]
                # Integer counts summed in float32: exact.
                np.testing.assert_array_equal(_readChrom(out, chrom), expected)

    def test_scan_writes_the_cross_correlation_and_peaks_at_fragment_length(self) -> None:
        """--scan: lags -1000..999 on chrI, values = sum_n 3'[n+lag] * 5'[n], peak ~159."""
        datF = os.path.join(self.tmpdir, "scan.dat")
        _runTool(["--scan", "--bw5", self.small5, "--bw3", self.small3, "--out", datF])
        table = np.loadtxt(datF)
        np.testing.assert_array_equal(table[:, 0], np.arange(-1000, 1000))
        d5 = _readChrom(self.small5, "chrI")
        d3 = _readChrom(self.small3, "chrI")
        n = len(d5)
        scale = float(np.max(table[:, 1]))
        for lag in (-1000, -159, -1, 0, 1, 80, 159, 400, 999):
            if lag >= 0:
                ref = float(np.dot(d3[lag:], d5[:n - lag]))
            else:
                ref = float(np.dot(d3[:n + lag], d5[-lag:]))
            # The tool correlates by FFT, so allow round-off relative to the largest value.
            self.assertAlmostEqual(table[lag + 1000, 1], ref, delta=1e-6 * scale,
                                   msg=f"lag {lag}")
        window = (table[:, 0] > -100) & (table[:, 0] < 400)  # the range the tool plots
        peakLag = table[window, 0][np.argmax(table[window, 1])]
        self.assertGreaterEqual(peakLag, 140)
        self.assertLessEqual(peakLag, 180)

    def test_mode_is_required_and_exclusive(self) -> None:
        """Exactly one of --scan and --mnase: neither or both is a usage error (exit status 2)."""
        out = os.path.join(self.tmpdir, "badMode.bw")
        for modeArgs, message in (([], "one of the arguments --scan --mnase is required"),
                                  (["--scan", "--mnase"], "not allowed with argument")):
            with self.subTest(modeArgs=modeArgs):
                proc = subprocess.run([sys.executable, _TOOL, "--bw5", self.small5, "--bw3",
                                       self.small3, "--out", out] + modeArgs,
                                      capture_output=True, text=True, check=False,
                                      timeout=_TIMEOUT)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(message, proc.stderr)
                self.assertFalse(os.path.exists(out))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
