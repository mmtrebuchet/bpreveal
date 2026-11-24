#!/usr/bin/env python3
"""Workflow test of makePredictions -> predictToBigwig, every mode, with overlapping regions.

Made with an AI tool (Claude Code), 2026-11-12.

``predictToBigwig`` never ran in the suite before this module. It turns a prediction h5 into a
bigwig in one of five modes (``profile``, ``logits``, ``mnlogits``, ``logcounts``,
``counts``), optionally negated. Overlapping regions are averaged base by base. Here each
mode's bigwig is compared with values computed independently from the prediction h5:

* profile  = softmax over *all* of a region's logits (both tasks jointly, as documented for
  ``makePredictions``) times exp(logcounts), for the requested task;
* logits / mnlogits = that task's logits, without / with that task's mean subtracted;
* logcounts / counts = the region's logcounts / exp(logcounts) at every base of the region.

The regions are chosen to make the averaging visible: four 1000-bp windows on chrII whose
coverage is 1-, 2- and 3-deep; a window abutting the last one (a contiguous block written
by two regions); and two isolated windows, one of them on another chromosome. Bases outside
every region must have no data.

The module also pins makePredictions' 5.3.0 coordinate naming, which ``test_pipeline_smoke``
does not: ``coords_end`` is the dataset, and ``coords_stop`` is an HDF5 hardlink to it. Because
the model is fully convolutional, overlapping windows must predict the same logits at a shared
base. That gives an independent check of where makePredictions places each window.

Fixtures: ``demoData/models/joint_0.75_residual.keras`` (yeast MNase residual model, input
3092, output 1000, 1 head x 2 tasks) and ``demoData/sacCer3.fa``.

Cost: about 30 s (one makePredictions run on a GPU, eight CPU-only predictToBigwig runs).

Not pinned (reported to Charles): ``vectorToListOfInserts`` drops a data block consisting only
of chromosome position 0 (it tests ``lastPoint > 0``), and it treats exact 0.0 values as gaps.

Run with::

    python -m unittest -v predictToBigwig.test_predict_to_bigwig  # from test/unit
    python -m unittest discover -s test/unit                      # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pyBigWig
import pysam
from scipy.special import softmax

from bpreveal import predictToBigwig

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_MODEL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_IN_LEN, _OUT_LEN = 3092, 1000
# (chrom, start) of each 1000-bp output window. chrII 100000-102200: depth 1, 2, 3, 2, 1.
# chrII 102200 abuts the window ending there. chrII 150000 and chrIII 50000 stand alone.
_STARTS = [("chrII", 100000), ("chrII", 100300), ("chrII", 100600), ("chrII", 101200),
           ("chrII", 102200), ("chrII", 150000), ("chrIII", 50000)]
_TOOL_TIMEOUT = 600


def _run(args: list[str]) -> None:
    """Run ``bin/<args[0]>`` with the remaining arguments, raising on failure."""
    proc = subprocess.run([sys.executable, os.path.join(_BIN, args[0]), *args[1:]],
                          capture_output=True, text=True, check=False, timeout=_TOOL_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(f"{args[0]} exited {proc.returncode}\n{proc.stderr[-3000:]}")


class TestPredictToBigwig(unittest.TestCase):
    """Every predictToBigwig mode against values recomputed from the prediction h5."""

    @classmethod
    def setUpClass(cls):
        """Predict on the windows, then write one bigwig per (mode, task, negate) case."""
        cls.tmpdir = tempfile.mkdtemp()
        bed = os.path.join(cls.tmpdir, "regions.bed")
        with open(bed, "w") as fp:
            fp.writelines(f"{c}\t{s}\t{s + _OUT_LEN}\n" for c, s in _STARTS)
        cls.predH5 = os.path.join(cls.tmpdir, "preds.h5")
        configFname = os.path.join(cls.tmpdir, "predict.json")
        with open(configFname, "w") as fp:
            json.dump({"genome": _GENOME, "bed-file": bed, "verbosity": "WARNING",
                       "settings": {"output-h5": cls.predH5, "batch-size": 8, "heads": 1,
                                    "architecture": {"model-file": _MODEL,
                                                     "input-length": _IN_LEN,
                                                     "output-length": _OUT_LEN}}}, fp)
        _run(["makePredictions", configFname])
        cls.cases = {"profile0": ("profile", 0, False), "profile1": ("profile", 1, False),
                     "logits0": ("logits", 0, False), "mnlogits1": ("mnlogits", 1, False),
                     "logcounts": ("logcounts", 0, False), "counts": ("counts", 1, False),
                     "negProfile0": ("profile", 0, True)}
        cls.bigwigs = {}
        for name, (mode, task, negate) in cls.cases.items():
            cls.bigwigs[name] = os.path.join(cls.tmpdir, f"{name}.bw")
            _run(["predictToBigwig", "--h5", cls.predH5, "--bw", cls.bigwigs[name],
                  "--head-id", "0", "--task-id", str(task), "--mode", mode,
                  "--threads", "2"] + (["--negate"] if negate else []))
        with h5py.File(cls.predH5, "r") as fp:
            cls.logits = np.array(fp["head_0"]["logits"], dtype=np.float64)
            cls.logcounts = np.array(fp["head_0"]["logcounts"], dtype=np.float64).ravel()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _regionValues(self, mode: str, task: int, region: int) -> np.ndarray:
        """The documented per-base value of ``mode`` for one region, from the raw h5 data."""
        logits = self.logits[region]          # (output-length, tasks)
        logcounts = self.logcounts[region]
        match mode:
            case "profile":
                joint = softmax(logits.ravel()).reshape(logits.shape)
                return joint[:, task] * np.exp(logcounts)
            case "logits":
                return logits[:, task]
            case "mnlogits":
                return logits[:, task] - logits[:, task].mean()
            case "logcounts":
                return np.full(_OUT_LEN, logcounts)
            case "counts":
                return np.full(_OUT_LEN, np.exp(logcounts))
        raise ValueError(mode)

    def _expectedTrack(self, mode: str, task: int, chrom: str, lo: int, hi: int) -> np.ndarray:
        """Base-by-base mean over covering regions on [lo, hi); NaN where nothing covers."""
        total = np.zeros(hi - lo)
        depth = np.zeros(hi - lo)
        for region, (c, start) in enumerate(_STARTS):
            if c != chrom:
                continue
            a, b = max(start, lo), min(start + _OUT_LEN, hi)
            if a >= b:
                continue
            total[a - lo:b - lo] += self._regionValues(mode, task, region)[a - start:b - start]
            depth[a - lo:b - lo] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(depth > 0, total / depth, np.nan)

    def test_predictions_name_the_last_base_end_and_keep_a_stop_hardlink(self):
        """makePredictions writes coords_end (exclusive end) plus coords_stop -> same dataset."""
        with h5py.File(self.predH5, "r") as fp:
            np.testing.assert_array_equal(fp["coords_end"][()],
                                          [s + _OUT_LEN for _, s in _STARTS])
            np.testing.assert_array_equal(fp["coords_start"][()], [s for _, s in _STARTS])
            self.assertEqual(fp["coords_stop"].id, fp["coords_end"].id, "not a hardlink")

    def test_bigwig_header_is_the_genome(self):
        """Every bigwig declares every chromosome of the genome, with the right sizes."""
        with pysam.FastaFile(_GENOME) as genome:
            expected = dict(zip(genome.references, genome.lengths))
        for name, fname in self.bigwigs.items():
            with self.subTest(case=name), pyBigWig.open(fname) as bw:
                self.assertEqual(bw.chroms(), expected)

    def test_every_mode_matches_the_recomputed_track(self):
        """Each mode/task (and --negate) equals the independently recomputed, depth-averaged
        track over chrII 99000-153000 and chrIII 49000-52000, including the gaps."""
        windows = [("chrII", 99000, 153000), ("chrIII", 49000, 52000)]
        for name, (mode, task, negate) in self.cases.items():
            with pyBigWig.open(self.bigwigs[name]) as bw:
                for chrom, lo, hi in windows:
                    written = np.array(bw.values(chrom, lo, hi), dtype=np.float64)
                    expected = self._expectedTrack(mode, task, chrom, lo, hi)
                    if negate:
                        expected = -expected
                    with self.subTest(case=name, chrom=chrom):
                        np.testing.assert_array_equal(np.isnan(written), np.isnan(expected))
                        covered = ~np.isnan(expected)
                        np.testing.assert_allclose(written[covered], expected[covered],
                                                   rtol=1e-5, atol=1e-6)

    def test_overlaps_really_are_averaged(self):
        """Sanity check on the fixture: in the 3-deep stretch, the profile and counts tracks
        differ from every single region's own values, so the comparison above is sensitive
        to the averaging. (Logits are not: see the next test.)"""
        lo, hi = 100600, 101000  # covered by the first three windows
        for mode, task in (("profile", 0), ("counts", 1)):
            track = self._expectedTrack(mode, task, "chrII", lo, hi)
            for region in range(3):
                start = _STARTS[region][1]
                own = self._regionValues(mode, task, region)[lo - start:hi - start]
                with self.subTest(mode=mode, region=region):
                    self.assertGreater(np.max(np.abs(track - own) / np.abs(own)), 1e-3)

    def test_logits_agree_where_windows_overlap(self):
        """The model is fully convolutional, so a base's logits depend only on the sequence
        in its receptive field, not on which window it was predicted in. Overlapping windows
        must therefore agree base for base. This independently checks that makePredictions
        places every window (and its input) at the right genomic offset; an off-by-one
        would break it. Measured agreement: 1.6e-6."""
        for a in range(len(_STARTS)):
            for b in range(a + 1, len(_STARTS)):
                (chromA, startA), (chromB, startB) = _STARTS[a], _STARTS[b]
                lo, hi = max(startA, startB), min(startA, startB) + _OUT_LEN
                if chromA != chromB or lo >= hi:
                    continue
                with self.subTest(regions=(a, b)):
                    np.testing.assert_allclose(
                        self.logits[a][lo - startA:hi - startA],
                        self.logits[b][lo - startB:hi - startB], atol=2e-2, rtol=1e-3)


class TestVectorToListOfInserts(unittest.TestCase):
    """The run-length splitter that decides where the bigwig has data."""

    def test_docstring_example(self):
        """The example in the docstring."""
        out = predictToBigwig.vectorToListOfInserts(
            np.array([0, 0, 0, 1, 2, 3, 0, 0, 0, 5, 6, 7], dtype=np.float32))
        self.assertEqual([(list(v), s) for v, s in out], [([1, 2, 3], 3), ([5, 6, 7], 9)])

    def test_negative_values_and_a_block_at_the_end(self):
        """Negative values are data (only exact zeros are gaps); a block may end the vector,
        and adjacent nonzero values form one block."""
        vec = np.zeros(20, dtype=np.float32)
        vec[4:7] = [-1.5, 2.0, -0.25]
        vec[10] = 3.0
        vec[17:] = [1.0, 1.0, -1.0]
        out = predictToBigwig.vectorToListOfInserts(vec)
        self.assertEqual([(list(v), s) for v, s in out],
                         [([-1.5, 2.0, -0.25], 4), ([3.0], 10), ([1.0, 1.0, -1.0], 17)])


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
