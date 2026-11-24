#!/usr/bin/env python3
"""Workflow test of interpretFlat (bed, fasta, fasta+coordinates), shapToBigwig and shapToNumpy.

Made with an AI tool (Claude Code), 2026-11-12.

Before this module, the ``interpretFlat`` CLI, ``shapToBigwig`` and ``shapToNumpy`` never
ran in the suite (``easyInterpretFlat`` covers the library path only). The tools run as a
user would run them (``bin/<tool>`` subprocesses). The outputs are checked against things
computed outside interpretFlat:

* Coordinates against the bed file and the model geometry (documented: the input window is
  the output window inflated by ``(input-length - output-length) // 2``, and the end is
  exclusive). Sequences against pysam. Descriptions against the bed name column / fasta
  headers.
* ``input_predictions`` against ``makePredictions`` on the same regions. The counts metric
  is the logcounts output. The profile metric is recomputed in numpy from the predicted
  logits with the documented formula (softmax-weighted mean-normalized logits).
* DeepSHAP's summation-to-delta for the **counts** metric: the actual contributions
  (``hyp_scores * input_seqs``) of a region sum to ``f(x) - E[f(shuffled x)]``. The
  expectation is estimated here from 64 independent base permutations per region, so the
  tolerance is set by the shuffle noise (see the test). The **profile** metric passes its
  softmax weights through a stop-gradient, so efficiency is not exact for it by design; for
  it the test asks only for a strong correlation across regions.
* Biology: on Abf1-centred windows, the yeast residual model's attributions are
  concentrated on the Abf1 motif.
* fasta mode on the same input windows reproduces bed mode, and fasta + ``coordinates`` (with
  an input-length bed) reproduces bed mode's coordinate datasets.
* shapToBigwig writes ``sum(hyp_scores * input_seqs)`` at each covered base; where input
  windows overlap, each base takes the region whose centre is nearest (the documented
  "split the overlap in half" rule). shapToNumpy transposes to ``(N, NUM_BASES, L)``.

Fixtures
--------
``demoData/models/joint_0.75_residual.keras``: the manuscript's yeast MNase *residual*
(bias-corrected) model: input 3092, output 1000, one head with two tasks.
``demoData/sacCer3.fa``. Regions: the first 24 Abf1 sites (``demoData/abf1.bed``) on
chrII-chrIV, as 1000-bp output windows centred on the 15-bp motif, named ``site_<line>``.
Several of their 3092-bp input windows overlap, which exercises shapToBigwig's overlap rule.

Measured on teak (RTX 3090 Ti), 2026-11-12, with 10 shuffles:
* counts input_predictions == makePredictions logcounts (difference 0.0)
* profile metric within 6e-7 of the numpy formula
* counts efficiency error <= 0.051 (median per-region shuffle s.d. 0.078)
* profile corr(sum contributions, delta) = 0.994
* |contribution| on the motif vs. all input bases: counts pooled 2.5x (median 2.0x); profile
  pooled 5.0x (median 3.7x)

Known problems this module deliberately does not exercise (reported, not pinned, at
Charles's request):
* A counts-only config crashes with ``KeyError: 'profile-h5'``, so every run here writes both
  files.
* Bed-mode output has no ``coords_stop`` hardlink, although the changelog says it does.
* The ``coordinates`` bed's required region length is undocumented.

Cost: about 60 s on a GPU (three interpretFlat runs, makePredictions, and 1536 model
evaluations for the efficiency check).

Run with::

    python -m unittest -v interpretFlat.test_interpret_flat  # from test/unit
    python -m unittest discover -s test/unit                 # whole suite, from repo root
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

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_MODEL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_IN_LEN, _OUT_LEN = 3092, 1000
_PAD = (_IN_LEN - _OUT_LEN) // 2   # 1046: input bases before the first output base
_NUM_REGIONS = 24
_CHROMS = ("chrII", "chrIII", "chrIV")
_NUM_SHUFFLES = 10
_NUM_REFERENCE_SHUFFLES = 64
# The 15-bp motif sits at input positions [_MOTIF_LO, _MOTIF_HI): output window centre 500,
# minus half the motif, plus the input padding.
_MOTIF_LO = _PAD + _OUT_LEN // 2 - 7
_MOTIF_HI = _MOTIF_LO + 15
_ATOL, _RTOL = 2e-2, 1e-3
_TOOL_TIMEOUT = 900
_BASES = "ACGT"


def _runTool(tool: str, config: dict, outDir: str, name: str) -> None:
    """Write ``config`` as json and run ``bin/<tool>`` on it, raising on failure."""
    configFname = os.path.join(outDir, f"{name}.json")
    with open(configFname, "w") as fp:
        json.dump(config, fp, indent=2)
    proc = subprocess.run([sys.executable, os.path.join(_BIN, tool), configFname],
                          capture_output=True, text=True, check=False, timeout=_TOOL_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(f"{tool} ({name}) exited {proc.returncode}\n"
                             f"{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}")


def _runArgs(args: list[str]) -> None:
    """Run an argparse-style ``bin/`` tool, raising on failure."""
    proc = subprocess.run([sys.executable, os.path.join(_BIN, args[0]), *args[1:]],
                          capture_output=True, text=True, check=False, timeout=_TOOL_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(f"{args[0]} exited {proc.returncode}\n{proc.stderr[-3000:]}")


def _oneHot(seq: str) -> np.ndarray:
    """(len, 4) uint8 one-hot in ACGT order; N (or anything else) is all zeros."""
    out = np.zeros((len(seq), 4), dtype=np.uint8)
    for i, base in enumerate(seq.upper()):
        if base in _BASES:
            out[i, _BASES.index(base)] = 1
    return out


def _profileMetric(logits: np.ndarray) -> np.ndarray:
    """The documented profile metric, from ``(N, output-length, tasks)`` logits.

    Flatten positions and tasks, subtract the mean, and take the softmax-weighted sum.
    """
    flat = logits.reshape(logits.shape[0], -1).astype(np.float64)
    meanNormed = flat - flat.mean(axis=1, keepdims=True)
    return np.sum(softmax(meanNormed, axis=1) * meanNormed, axis=1)


def _abf1Regions() -> list[tuple[str, int, int, str]]:
    """The test regions: ``(chrom, start, end, name)`` 1000-bp windows centred on Abf1 sites."""
    with pysam.FastaFile(_GENOME) as genome:
        sizes = dict(zip(genome.references, genome.lengths))
    regions = []
    with open(_ABF1, "r") as fp:
        for lineNum, line in enumerate(fp):
            chrom, start, end = line.split("\t")[:3]
            if chrom not in _CHROMS:
                continue
            outStart = (int(start) + int(end)) // 2 - _OUT_LEN // 2
            if outStart - _PAD <= 0 or outStart + _OUT_LEN + _PAD >= sizes[chrom]:
                continue
            regions.append((chrom, outStart, outStart + _OUT_LEN, f"site_{lineNum}"))
            if len(regions) == _NUM_REGIONS:
                break
    return regions


class TestInterpretFlatWorkflow(unittest.TestCase):
    """interpretFlat in its three input modes, plus the two converters of its output."""

    @classmethod
    def setUpClass(cls):
        """Run makePredictions, interpretFlat x3, shapToBigwig and shapToNumpy."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.regions = _abf1Regions()
        bed = os.path.join(cls.tmpdir, "regions.bed")
        with open(bed, "w") as fp:
            fp.writelines(f"{c}\t{s}\t{e}\t{n}\t0\t.\n" for c, s, e, n in cls.regions)
        # Input-length windows, written independently from the regions + model geometry.
        cls.inputWindows = [(c, s - _PAD, s - _PAD + _IN_LEN, n) for c, s, _, n in cls.regions]
        inputBed = os.path.join(cls.tmpdir, "inputWindows.bed")
        with open(inputBed, "w") as fp:
            fp.writelines(f"{c}\t{s}\t{e}\t{n}\n" for c, s, e, n in cls.inputWindows)
        fasta = os.path.join(cls.tmpdir, "inputWindows.fa")
        with pysam.FastaFile(_GENOME) as genome, open(fasta, "w") as fp:
            for c, s, e, n in cls.inputWindows:
                fp.write(f">{n}\n{genome.fetch(c, s, e)}\n")
        cls.h5 = {name: os.path.join(cls.tmpdir, f"{name}.h5") for name in
                  ("preds", "bedProfile", "bedCounts", "faProfile", "faCounts",
                   "coordProfile", "coordCounts")}
        _runTool("makePredictions", {
            "genome": _GENOME, "bed-file": bed, "verbosity": "WARNING",
            "settings": {"output-h5": cls.h5["preds"], "batch-size": 16, "heads": 1,
                         "architecture": {"model-file": _MODEL, "input-length": _IN_LEN,
                                          "output-length": _OUT_LEN}}},
            cls.tmpdir, "predict")
        base = {"model-file": _MODEL, "input-length": _IN_LEN, "output-length": _OUT_LEN,
                "heads": 1, "head-id": 0, "profile-task-ids": [0, 1],
                "num-shuffles": _NUM_SHUFFLES, "verbosity": "WARNING"}
        _runTool("interpretFlat", {**base, "genome": _GENOME, "bed-file": bed,
                                   "profile-h5": cls.h5["bedProfile"],
                                   "counts-h5": cls.h5["bedCounts"]}, cls.tmpdir, "flatBed")
        _runTool("interpretFlat", {**base, "fasta-file": fasta,
                                   "profile-h5": cls.h5["faProfile"],
                                   "counts-h5": cls.h5["faCounts"]}, cls.tmpdir, "flatFasta")
        _runTool("interpretFlat", {**base, "fasta-file": fasta,
                                   "coordinates": {"genome": _GENOME, "bed-file": inputBed},
                                   "profile-h5": cls.h5["coordProfile"],
                                   "counts-h5": cls.h5["coordCounts"]},
                 cls.tmpdir, "flatCoords")
        cls.bigwig = os.path.join(cls.tmpdir, "counts.bw")
        _runArgs(["shapToBigwig", "--h5", cls.h5["bedCounts"], "--bw", cls.bigwig])
        cls.npy = {ext: (os.path.join(cls.tmpdir, f"seqs.{ext}"),
                         os.path.join(cls.tmpdir, f"scores.{ext}")) for ext in ("npy", "npz")}
        for seqs, scores in cls.npy.values():
            _runArgs(["shapToNumpy", "--h5", cls.h5["bedCounts"], "--seqs", seqs,
                      "--scores", scores])
        cls.fp = {name: h5py.File(fname, "r") for name, fname in cls.h5.items()}

        # Reference expectation for efficiency: the model on independent base permutations.
        # Every tool subprocess has finished, so tensorflow in this process competes with
        # nothing.
        from bpreveal import utils   # noqa: PLC0415
        utils.setMemoryGrowth()
        model = utils.loadModel(_MODEL)
        rng = np.random.default_rng(20261112)
        seqs = np.array(cls.fp["bedCounts"]["input_seqs"], dtype=np.float32)
        cls.refCountsMean, cls.refCountsSd = [], []
        cls.refProfileMean = []
        for seq in seqs:
            shuffled = np.array([seq[rng.permutation(_IN_LEN)]
                                 for _ in range(_NUM_REFERENCE_SHUFFLES)])
            logits, logcounts = model.predict(shuffled, batch_size=32, verbose=0)
            cls.refCountsMean.append(float(np.mean(logcounts)))
            cls.refCountsSd.append(float(np.std(logcounts)))
            cls.refProfileMean.append(float(np.mean(_profileMetric(np.array(logits)))))

    @classmethod
    def tearDownClass(cls):
        for fp in cls.fp.values():
            fp.close()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    # --- bed mode: layout, coordinates, sequences, names ------------------------------------

    def test_output_datasets_shapes_and_dtypes(self):
        """Both files hold the documented datasets with the documented shapes/dtypes."""
        n = len(self.regions)
        for name in ("bedProfile", "bedCounts"):
            fp = self.fp[name]
            with self.subTest(file=name):
                for dset in ("hyp_scores", "input_seqs", "input_predictions", "descriptions",
                             "chrom_names", "chrom_sizes", "coords_chrom", "coords_start",
                             "coords_end", "metadata"):
                    self.assertIn(dset, fp)
                self.assertEqual(fp["hyp_scores"].shape, (n, _IN_LEN, 4))
                self.assertEqual(fp["hyp_scores"].dtype, np.float16)
                self.assertEqual(fp["input_seqs"].shape, (n, _IN_LEN, 4))
                self.assertEqual(fp["input_seqs"].dtype, np.uint8)
                self.assertEqual(fp["input_predictions"].shape, (n,))
                self.assertTrue(np.all(np.isfinite(fp["hyp_scores"])))

    def test_coordinates_are_the_inflated_input_windows(self):
        """coords_start/end are each region's input window (end exclusive); chroms index
        chrom_names, whose sizes match the genome."""
        fp = self.fp["bedCounts"]
        names = [c.decode() for c in fp["chrom_names"]]
        with pysam.FastaFile(_GENOME) as genome:
            for name, size in zip(names, fp["chrom_sizes"]):
                self.assertEqual(int(size), genome.get_reference_length(name))
        for i, (chrom, start, end, _) in enumerate(self.inputWindows):
            with self.subTest(region=i):
                self.assertEqual(names[fp["coords_chrom"][i]], chrom)
                self.assertEqual(int(fp["coords_start"][i]), start)
                self.assertEqual(int(fp["coords_end"][i]), end)

    def test_input_seqs_are_the_genome_at_those_coordinates(self):
        """input_seqs is the one-hot genome sequence of each input window (pysam)."""
        seqs = np.array(self.fp["bedCounts"]["input_seqs"])
        with pysam.FastaFile(_GENOME) as genome:
            for i, (chrom, start, end, _) in enumerate(self.inputWindows):
                with self.subTest(region=i):
                    np.testing.assert_array_equal(seqs[i], _oneHot(genome.fetch(chrom, start, end)))

    def test_descriptions_are_the_bed_names(self):
        """descriptions[i] is the bed name of region i (5.3.0)."""
        self.assertEqual(list(self.fp["bedCounts"]["descriptions"].asstr()[()]),
                         [n for *_, n in self.regions])

    # --- metric values ----------------------------------------------------------------------

    def test_counts_metric_is_the_predicted_logcounts(self):
        """The counts input_predictions equal makePredictions' logcounts for the same regions."""
        np.testing.assert_allclose(
            np.array(self.fp["bedCounts"]["input_predictions"]),
            np.array(self.fp["preds"]["head_0"]["logcounts"]).ravel(), atol=_ATOL, rtol=_RTOL)

    def test_profile_metric_is_the_documented_formula(self):
        """The profile input_predictions equal the softmax-weighted mean-normalized logits of
        makePredictions' logits (both tasks, flattened together)."""
        np.testing.assert_allclose(
            np.array(self.fp["bedProfile"]["input_predictions"]),
            _profileMetric(np.array(self.fp["preds"]["head_0"]["logits"])),
            atol=_ATOL, rtol=_RTOL)

    # --- contribution scores ----------------------------------------------------------------

    def _actualContributionSums(self, name: str) -> np.ndarray:
        """Per-region sum of hyp_scores * input_seqs."""
        fp = self.fp[name]
        return np.sum(np.array(fp["hyp_scores"], dtype=np.float64)
                      * np.array(fp["input_seqs"]), axis=(1, 2))

    def test_counts_contributions_sum_to_the_prediction_delta(self):
        """Summation-to-delta: sum of actual counts contributions = f(x) - E[f(shuffled x)].

        E is estimated here (64 shuffles) while interpretFlat used 10 of its own, so the
        allowed error per region is 4 standard errors of that difference plus 0.02 for float16
        storage and TF32: 4·sd·sqrt(1/10 + 1/64) + 0.02 (measured max error 0.051; allowed
        ~0.08-0.15)."""
        sums = self._actualContributionSums("bedCounts")
        delta = np.array(self.fp["bedCounts"]["input_predictions"]) - self.refCountsMean
        for i, (s, d, sd) in enumerate(zip(sums, delta, self.refCountsSd)):
            tolerance = 4 * sd * np.sqrt(1 / _NUM_SHUFFLES + 1 / _NUM_REFERENCE_SHUFFLES) + 0.02
            with self.subTest(region=i):
                self.assertLess(abs(s - d), tolerance, f"sum {s}, delta {d}")

    def test_profile_contributions_track_the_prediction_delta(self):
        """The profile metric's softmax weights are behind a stop-gradient, so its
        contributions explain the delta only approximately; they must still correlate
        strongly across regions (measured r = 0.994)."""
        sums = self._actualContributionSums("bedProfile")
        delta = np.array(self.fp["bedProfile"]["input_predictions"]) - self.refProfileMean
        self.assertGreater(np.corrcoef(sums, delta)[0, 1], 0.95)

    def test_attribution_is_concentrated_on_the_abf1_motif(self):
        """Mean |actual contribution| on the 15-bp Abf1 motif exceeds the input-wide mean
        (measured pooled ratios: counts 2.5, profile 5.0; medians 2.0, 3.7)."""
        for name, pooledMin, medianMin in (("bedCounts", 1.5, 1.3), ("bedProfile", 2.5, 2.0)):
            fp = self.fp[name]
            actual = np.abs(np.sum(np.array(fp["hyp_scores"], dtype=np.float64)
                                   * np.array(fp["input_seqs"]), axis=2))
            motif = actual[:, _MOTIF_LO:_MOTIF_HI].mean(axis=1)
            overall = actual.mean(axis=1)
            with self.subTest(metric=name):
                self.assertGreater(motif.mean() / overall.mean(), pooledMin)
                self.assertGreater(np.median(motif / overall), medianMin)

    # --- fasta and fasta + coordinates ------------------------------------------------------

    def test_fasta_mode_reproduces_bed_mode(self):
        """Interpreting the same input windows from a fasta gives the same sequences,
        metric values and scores; descriptions are the fasta headers; no coordinates."""
        for kind in ("Profile", "Counts"):
            bedFp, faFp = self.fp["bed" + kind], self.fp["fa" + kind]
            with self.subTest(metric=kind):
                np.testing.assert_array_equal(faFp["input_seqs"], bedFp["input_seqs"])
                np.testing.assert_allclose(faFp["input_predictions"],
                                           bedFp["input_predictions"], atol=_ATOL, rtol=_RTOL)
                bedScores = np.array(bedFp["hyp_scores"], dtype=np.float64)
                faScores = np.array(faFp["hyp_scores"], dtype=np.float64)
                scale = np.max(np.abs(bedScores))
                self.assertLess(np.max(np.abs(faScores - bedScores)), 1e-2 * scale)
                self.assertEqual(list(faFp["descriptions"].asstr()[()]),
                                 [n for *_, n in self.regions])
                for dset in ("coords_start", "coords_end", "coords_chrom", "chrom_names"):
                    self.assertNotIn(dset, faFp)

    def test_fasta_with_coordinates_has_bed_mode_coordinates(self):
        """A ``coordinates`` section with an input-length bed reproduces bed mode's coords."""
        for kind in ("Profile", "Counts"):
            bedFp, coordFp = self.fp["bed" + kind], self.fp["coord" + kind]
            with self.subTest(metric=kind):
                for dset in ("coords_start", "coords_end", "chrom_sizes"):
                    np.testing.assert_array_equal(coordFp[dset], bedFp[dset])
                bedNames = [c.decode() for c in bedFp["chrom_names"]]
                coordNames = [c.decode() for c in coordFp["chrom_names"]]
                self.assertEqual([coordNames[i] for i in coordFp["coords_chrom"]],
                                 [bedNames[i] for i in bedFp["coords_chrom"]])

    # --- shapToBigwig and shapToNumpy -------------------------------------------------------

    def test_shap_to_bigwig_writes_projected_contributions(self):
        """Each covered base holds sum_b(hyp * seq) from the covering region whose centre is
        nearest (ties, which happen at odd-length overlaps, go to the earlier region, since
        shapToBigwig stops the earlier region at ``end - overlap // 2``); uncovered bases have
        no data."""
        fp = self.fp["bedCounts"]
        actual = np.sum(np.array(fp["hyp_scores"], dtype=np.float64)
                        * np.array(fp["input_seqs"]), axis=2)
        byChrom: dict[str, list[int]] = {}
        for i, (chrom, *_) in enumerate(self.inputWindows):
            byChrom.setdefault(chrom, []).append(i)
        numOverlapping = 0
        with pyBigWig.open(self.bigwig) as bw:
            for chrom, idxs in byChrom.items():
                lo = min(self.inputWindows[i][1] for i in idxs) - 50
                hi = max(self.inputWindows[i][2] for i in idxs) + 50
                written = np.array(bw.values(chrom, lo, hi), dtype=np.float64)
                expected = np.full(hi - lo, np.nan)
                bestDistance = np.full(hi - lo, np.inf)
                # Earlier regions win ties: visit regions in start order and replace only on a
                # strictly smaller distance.
                for i in sorted(idxs, key=lambda k: self.inputWindows[k][1]):
                    start, end = self.inputWindows[i][1:3]
                    centre = (start + end) / 2
                    positions = np.arange(start, end)
                    distance = np.abs(positions + 0.5 - centre)
                    take = distance < bestDistance[start - lo:end - lo]
                    numOverlapping += int(np.any(~np.isinf(bestDistance[start - lo:end - lo])))
                    expected[start - lo:end - lo][take] = actual[i][take]
                    bestDistance[start - lo:end - lo][take] = distance[take]
                with self.subTest(chrom=chrom):
                    np.testing.assert_array_equal(np.isnan(written), np.isnan(expected))
                    covered = ~np.isnan(expected)
                    np.testing.assert_allclose(written[covered], expected[covered],
                                               atol=1e-4, rtol=1e-3)
        self.assertGreater(numOverlapping, 0, "no overlapping regions: overlap rule untested")

    def test_shap_to_numpy_transposes_for_modisco(self):
        """Scores and sequences are saved as (N, NUM_BASES, input-length), in .npy and .npz."""
        fp = self.fp["bedCounts"]
        expectSeqs = np.transpose(np.array(fp["input_seqs"]), (0, 2, 1))
        expectScores = np.transpose(np.array(fp["hyp_scores"]), (0, 2, 1))
        for ext, (seqFname, scoreFname) in self.npy.items():
            with self.subTest(format=ext):
                if ext == "npz":
                    with np.load(seqFname) as z1, np.load(scoreFname) as z2:
                        seqs, scores = z1["arr_0"], z2["arr_0"]
                else:
                    seqs, scores = np.load(seqFname), np.load(scoreFname)
                self.assertEqual(scores.shape, (len(self.regions), 4, _IN_LEN))
                np.testing.assert_array_equal(seqs, expectSeqs)
                np.testing.assert_array_equal(scores, expectScores)


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
