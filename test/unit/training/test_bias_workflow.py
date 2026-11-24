#!/usr/bin/env python3
"""Workflow test of bias correction: trainSoloModel -> trainTransformationModel -> trainCombinedModel.

Made with an AI tool (Claude Code), 2026-11-12.

Before this module, nothing in the suite ran ``trainTransformationModel`` or
``trainCombinedModel``, the transformation/combined builders in ``models.py``, or the
adaptive counts-loss callback with a ``counts-loss-frac-target``. This module runs the three
tools as a user would (``bin/<tool> config.json`` subprocesses), on real data, and then checks
the saved models against relations derived from the documentation rather than from the code:

* **Adaptive counts loss** (``doc/text/countsLossReweighting.rst``): the recorded λ history
  follows the documented update (jump for the first two epochs, then exponential damping
  with aggression 0.3; ratio clamped to 10x, then 2x). λ moves *toward* the target: up when
  the counts share of the loss is below the target, down when it is above. The starting λ is
  37·t·ĉ, with ĉ computed here from the bigwigs with pyBigWig.
* **Transformation model**: the solo weights are frozen, and the output is exactly the
  documented function of the solo output (``y = m x + b`` plus ``m₁ σ(m₂x + b₂) + b₁`` for
  ``["linear", "sigmoid"]``; relu likewise), evaluated in numpy from the fitted slopes and
  offsets. A ``passthrough`` transformation reproduces the solo model.
* **Combined model**: profile logits = transformation(centre-cropped input) + residual logits.
  The residual input is 64 bp longer, so auto-cropdown trims 32 bp per side. A crop that is
  off by one base must *fail* the same check (negative control, measured error ~2). Counts =
  log(exp(bias) + exp(residual)) with ``use-bias-counts``, else the residual's counts. The
  transformation stays frozen, and FixLossCallback's ``val_loss`` is the sum of the logged
  components.
* ``makeLossPlots`` renders the solo history.

Edited 2026-11-23 with Claude Code (Opus 5.5): the prepareTrainingData config no longer gives
``revcomp-task-order``. With ``reverse-complement`` false the key was always ignored, and since
3be9c14 the schema rejects it (review item T10).

Edited 2026-11-24 with Claude Code (Opus 5.5): the ``makeLossPlots`` pngs are kept for review
when ``BPREVEAL_TEST_FIGURE_DIR`` is set (``suiteSetup.keepFigureForReview``; ``etc/runTests.py
--plots`` sets it), and the module is tagged ``plots``.

Data
----
Real yeast MNase-seq from the demo data: ``sacCer3.fa`` and the two fragment-endpoint tracks
``data/mnase_3.bw`` / ``data/mnase_5.bw`` (two tasks in one head, as in the manuscript
models). Regions are 200-bp windows centred on the Abf1 sites in ``abf1.bed``, split by
chromosome (chrXIV-XVI for validation): 500 training and 156 validation regions. This is a
plumbing and algebra test. With these tiny models and few epochs it says nothing about whether
bias correction separates bias from biology.

Notes
-----
* A single-type ``"simple"`` transformation (e.g. ``"types": ["linear"]``) currently crashes
  training ("The loss didn't match any regex"), so both architectures here use two types.
  That bug is reported, not pinned, at Charles's request.
* ``max-jitter`` is 10 here. With 0, the λ heuristic starts at 0 and training goes NaN (also
  reported, not pinned).
* The λ₀ check accepts ĉ from either the training or the validation set: today the
  validation generator overwrites the training value (reported). Accepting either keeps the
  test valid whichever way that is resolved.

Tolerances follow the suite's policy (``atol=2e-2, rtol=1e-3`` on logits; see
``models/test_model_predictions.py``). On teak (RTX 3090 Ti, 2026-11-12) the measured
discrepancies were <= 1e-6 for every identity, and 2.04 for the off-by-one-crop control.

Cost: about 60 s of training plus ~20 s of model loading on a GPU.

Run with::

    python -m unittest -v training.test_bias_workflow  # from test/unit
    python -m unittest discover -s test/unit          # whole suite, from repo root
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

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_BIGWIGS = [suiteSetup.demoDataPath("data", "mnase_3.bw"),
            suiteSetup.demoDataPath("data", "mnase_5.bw")]
_ABF1 = suiteSetup.demoDataPath("abf1.bed")

_OUTPUT_LENGTH = 200
_WIDTH = 21                  # input and output filter widths
_SOLO_LAYERS, _SOLO_FILTERS = 4, 8
_RES_LAYERS, _RES_FILTERS = 5, 16   # one more dilated layer -> 64 bp longer input
_JITTER = 10
_VAL_CHROMS = {"chrXIV", "chrXV", "chrXVI"}
_HEAD = "mnase"
_FRAC_TARGET = 0.1
_SOLO_EPOCHS = 10
_FIXED_COUNTS_WEIGHT = 100
_TOOL_TIMEOUT = 900
_ATOL, _RTOL = 2e-2, 1e-3
# Number of validation regions pushed through the saved models for the identity checks.
_NUM_CHECK = 64


def _inputLength(numLayers: int) -> int:
    """Model input length for a bpnet with ``numLayers`` dilated layers (via lengthCalc)."""
    from bpreveal.lengthCalc import getLengthDifference   # noqa: PLC0415
    return _OUTPUT_LENGTH + getLengthDifference(numLayers, [_WIDTH], _WIDTH, False)


def _runTool(tool: str, config: dict, outDir: str, name: str) -> None:
    """Write ``config`` as json and run ``bin/<tool>`` on it, raising on failure.

    :param tool: CLI tool name, e.g. ``"trainCombinedModel"``.
    :param config: The config dict, written verbatim as json.
    :param outDir: Scratch directory for the config file.
    :param name: Label for the config file name.
    """
    configFname = os.path.join(outDir, f"{name}.json")
    with open(configFname, "w") as fp:
        json.dump(config, fp, indent=2)
    proc = subprocess.run([sys.executable, os.path.join(_BIN, tool), configFname],
                          capture_output=True, text=True, check=False,
                          timeout=_TOOL_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(
            f"{tool} ({name}) exited {proc.returncode}\n--- stdout ---\n"
            f"{proc.stdout[-3000:]}\n--- stderr ---\n{proc.stderr[-3000:]}")


def _regions(margin: int) -> dict[str, list[tuple[str, int, int]]]:
    """Output-length windows centred on Abf1 sites, split by chromosome.

    :param margin: Bases needed on each side of a window (input flank + jitter); windows that
        would run off a chromosome are dropped.
    :return: ``{"train": [...], "val": [...]}`` of ``(chrom, start, end)`` in file order.
    """
    with pysam.FastaFile(_GENOME) as genome:
        sizes = dict(zip(genome.references, genome.lengths))
    split = {"train": [], "val": []}
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            regionStart = (int(start) + int(end)) // 2 - _OUTPUT_LENGTH // 2
            if regionStart - margin <= 0 or regionStart + _OUTPUT_LENGTH + margin >= sizes[chrom]:
                continue
            split["val" if chrom in _VAL_CHROMS else "train"].append(
                (chrom, regionStart, regionStart + _OUTPUT_LENGTH))
    return split


def _meanCounts(regions: list[tuple[str, int, int]]) -> float:
    """ĉ, computed independently with pyBigWig: mean over regions of the total reads in the
    output window, summed over both tasks."""
    total = 0.0
    for fname in _BIGWIGS:
        with pyBigWig.open(fname) as bw:
            for chrom, start, end in regions:
                total += float(np.nansum(bw.values(chrom, start, end)))
    return total / len(regions)


def _settings(outDir: str, prefix: str, epochs: int) -> dict:
    """The training settings shared by every run (everything but the architecture)."""
    return {"output-prefix": os.path.join(outDir, prefix), "epochs": epochs,
            "max-jitter": _JITTER, "early-stopping-patience": epochs, "batch-size": 32,
            "learning-rate": 0.004, "learning-rate-plateau-patience": epochs}


def _architecture(inputLength: int, numLayers: int, numFilters: int) -> dict:
    """A bpnet architecture section."""
    return {"architecture-name": "bpnet", "input-length": inputLength,
            "output-length": _OUTPUT_LENGTH, "model-name": "biasWorkflow",
            "filters": numFilters, "layers": numLayers, "input-filter-width": _WIDTH,
            "output-filter-width": _WIDTH}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function."""
    return 1.0 / (1.0 + np.exp(-x))


class TestBiasWorkflow(unittest.TestCase):
    """solo -> transformation (simple and passthrough) -> combined (with/without bias counts)."""

    @classmethod
    def setUpClass(cls):
        """Prepare data, run the five training jobs, and predict with every saved model."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.soloLength = _inputLength(_SOLO_LAYERS)
        cls.resLength = _inputLength(_RES_LAYERS)
        cls.cropFlank = (cls.resLength - cls.soloLength) // 2
        cls.regions = _regions((cls.resLength - _OUTPUT_LENGTH) // 2 + _JITTER)
        h5s = {}
        for split, regions in cls.regions.items():
            bed = os.path.join(cls.tmpdir, f"{split}.bed")
            with open(bed, "w") as fp:
                fp.writelines(f"{c}\t{s}\t{e}\n" for c, s, e in regions)
            for label, length in (("solo", cls.soloLength), ("res", cls.resLength)):
                h5s[split, label] = os.path.join(cls.tmpdir, f"{split}_{label}.h5")
                _runTool("prepareTrainingData", {
                    "genome": _GENOME, "input-length": length,
                    "output-length": _OUTPUT_LENGTH, "max-jitter": _JITTER,
                    "reverse-complement": False, "verbosity": "WARNING",
                    "regions": bed, "output-h5": h5s[split, label],
                    "heads": [{"bigwig-files": _BIGWIGS}]},
                    cls.tmpdir, f"prep_{split}_{label}")
        soloData = {"train-data": h5s["train", "solo"], "val-data": h5s["val", "solo"],
                    "verbosity": "WARNING"}
        resData = {"train-data": h5s["train", "res"], "val-data": h5s["val", "res"],
                   "verbosity": "WARNING"}
        fixedHead = {"num-tasks": 2, "profile-loss-weight": 1,
                     "counts-loss-weight": _FIXED_COUNTS_WEIGHT, "head-name": _HEAD}

        _runTool("trainSoloModel", {**soloData, "settings": {
            **_settings(cls.tmpdir, "solo", _SOLO_EPOCHS),
            "architecture": _architecture(cls.soloLength, _SOLO_LAYERS, _SOLO_FILTERS)},
            "heads": [{"num-tasks": 2, "profile-loss-weight": 1,
                       "counts-loss-frac-target": _FRAC_TARGET, "head-name": _HEAD}]},
            cls.tmpdir, "trainSolo")
        transformations = {
            "transformation": ({"name": "simple", "types": ["linear", "sigmoid"]},
                               {"name": "simple", "types": ["linear", "relu"]}, 3),
            "passthrough": ({"name": "passthrough"}, {"name": "passthrough"}, 1)}
        for prefix, (profArch, countsArch, epochs) in transformations.items():
            _runTool("trainTransformationModel", {**soloData, "settings": {
                **_settings(cls.tmpdir, prefix, epochs),
                "solo-model-file": os.path.join(cls.tmpdir, "solo.keras"),
                "input-length": cls.soloLength, "output-length": _OUTPUT_LENGTH,
                "profile-architecture": profArch, "counts-architecture": countsArch},
                "heads": [fixedHead]}, cls.tmpdir, prefix)
        for prefix, useBiasCounts in (("withBiasCounts", True), ("noBiasCounts", False)):
            _runTool("trainCombinedModel", {**resData, "settings": {
                **_settings(cls.tmpdir, prefix, 3),
                "architecture": _architecture(cls.resLength, _RES_LAYERS, _RES_FILTERS),
                "transformation-model": {"transformation-model-file":
                                         os.path.join(cls.tmpdir, "transformation.keras")}},
                "heads": [{**fixedHead, "use-bias-counts": useBiasCounts}]},
                cls.tmpdir, prefix)

        cls.history = {}
        for name in ("solo", "transformation", "withBiasCounts", "noBiasCounts"):
            with open(os.path.join(cls.tmpdir, f"{name}.history.json"), "r") as fp:
                cls.history[name] = json.load(fp)

        # Everything below runs tensorflow in this (per-module) process; every tool
        # subprocess has already finished, so nothing else competes for the GPU.
        from bpreveal import utils   # noqa: PLC0415
        utils.setMemoryGrowth()
        with h5py.File(h5s["val", "res"], "r") as fp:
            # Un-jittered residual-length inputs; the solo-length window is their centre.
            cls.resSeqs = np.array(
                fp["sequence"][:_NUM_CHECK, _JITTER:_JITTER + cls.resLength, :],
                dtype=np.float32)
        cls.soloSeqs = cls.resSeqs[:, cls.cropFlank:cls.cropFlank + cls.soloLength, :]
        names = ("solo", "transformation", "passthrough", "withBiasCounts_combined",
                 "withBiasCounts_residual", "noBiasCounts_combined", "noBiasCounts_residual")
        cls.models = {n: utils.loadModel(os.path.join(cls.tmpdir, f"{n}.keras")) for n in names}
        cls.preds = {}
        for name, model in cls.models.items():
            seqs = cls.resSeqs if "Counts_" in name else cls.soloSeqs
            cls.preds[name] = [np.array(x) for x in model.predict(seqs, verbose=0)]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def assertLogitsClose(self, actual: np.ndarray, expected: np.ndarray, msg: str) -> None:
        """The suite's standard model-output tolerance."""
        np.testing.assert_allclose(actual, expected, atol=_ATOL, rtol=_RTOL, err_msg=msg)

    # --- Adaptive counts loss (solo run, counts-loss-frac-target) ---------------------------

    def _lossesAt(self, epoch: int) -> tuple[float, float]:
        """(profile, counts) loss components the λ rule uses at ``epoch``: training metrics,
        except the validation metrics at epoch 0 (as documented)."""
        hist = self.history["solo"]
        pre = "val_" if epoch == 0 else ""
        return (hist[f"{pre}solo_profile_{_HEAD}_multinomial_nll"][epoch],
                hist[f"{pre}solo_logcounts_{_HEAD}_reweightable_mse"][epoch])

    def test_lambda_history_has_one_entry_per_epoch_and_is_finite(self):
        """The recorded counts-loss-weight history covers every epoch and has no NaN/inf."""
        lambdas = self.history["solo"]["counts-loss-weight"][_HEAD]
        self.assertEqual(len(lambdas), len(self.history["solo"]["val_loss"]))
        self.assertEqual(len(lambdas), _SOLO_EPOCHS)
        self.assertTrue(np.all(np.isfinite(lambdas)) and min(lambdas) > 0, lambdas)

    def test_initial_lambda_is_the_mean_counts_heuristic(self):
        """λ₀ = 37 · target · ĉ, with ĉ the mean total reads per output window.

        ĉ is computed here from the bigwigs. Either split's ĉ is accepted (see the module
        docstring: today it is the validation split's)."""
        lambda0 = self.history["solo"]["counts-loss-weight"][_HEAD][0]
        candidates = {s: 37.0 * _FRAC_TARGET * _meanCounts(r) for s, r in self.regions.items()}
        self.assertTrue(any(np.isclose(lambda0, c, rtol=1e-3) for c in candidates.values()),
                        f"λ₀ = {lambda0}, expected one of {candidates}")

    def test_lambda_moves_toward_the_target_fraction(self):
        """λ goes up when counts are under-weighted (share < target) and down when over."""
        lambdas = self.history["solo"]["counts-loss-weight"][_HEAD]
        for epoch in range(_SOLO_EPOCHS - 1):
            profile, counts = self._lossesAt(epoch)
            share = counts / (profile + counts)
            with self.subTest(epoch=epoch, share=share):
                self.assertEqual(np.sign(lambdas[epoch + 1] - lambdas[epoch]),
                                 np.sign(_FRAC_TARGET - share))

    def test_lambda_follows_the_documented_update_rule(self):
        """λₑ₊₁ from countsLossReweighting.rst: t·p / (c_raw·(1−t)), damped 0.7/0.3 after
        epoch 1, ratio clamped to 10 (epochs 0-1) or 2."""
        lambdas = self.history["solo"]["counts-loss-weight"][_HEAD]
        for epoch in range(_SOLO_EPOCHS - 1):
            profile, counts = self._lossesAt(epoch)
            rawCounts = counts / lambdas[epoch]
            corrected = _FRAC_TARGET * profile / (rawCounts * (1 - _FRAC_TARGET))
            expected = corrected if epoch <= 1 else 0.7 * lambdas[epoch] + 0.3 * corrected
            limit = 10 if epoch <= 1 else 2
            expected = min(max(expected, lambdas[epoch] / limit), lambdas[epoch] * limit)
            with self.subTest(epoch=epoch):
                self.assertTrue(np.isclose(lambdas[epoch + 1], expected, rtol=1e-4),
                                f"λ{epoch + 1} = {lambdas[epoch + 1]}, expected {expected}")

    # --- Transformation model ----------------------------------------------------------------

    def test_transformation_keeps_the_solo_weights_frozen(self):
        """Every weighted solo layer inside the transformation model is unchanged."""
        solo, trans = self.models["solo"], self.models["transformation"]
        weighted = [layer.name for layer in solo.layers if layer.weights]
        self.assertGreater(len(weighted), 0)
        for name in weighted:
            for before, after in zip(solo.get_layer(name).get_weights(),
                                     trans.get_layer(name).get_weights()):
                with self.subTest(layer=name):
                    np.testing.assert_array_equal(before, after)

    def _slopeOffset(self, layerName: str) -> tuple[float, float]:
        """(m, b) of one fitted linearRegression in the transformation model."""
        kernel, bias = self.models["transformation"].get_layer(layerName + "_conv").get_weights()
        self.assertEqual((kernel.size, bias.size), (1, 1), "a regression has two scalars")
        return float(kernel.ravel()[0]), float(bias.ravel()[0])

    def test_transformation_applies_the_documented_functions(self):
        """profile = m·x + b + m₁·σ(m₂x + b₂) + b₁ and counts = m·x + b + m₁·relu(m₂x + b₂) + b₁,
        with x the solo model's logits / logcounts."""
        soloProfile, soloCounts = self.preds["solo"]
        transProfile, transCounts = self.preds["transformation"]
        m, b = self._slopeOffset(f"regress_linear_profile_{_HEAD}")
        m2, b2 = self._slopeOffset(f"sigmoid_in_linear_profile_{_HEAD}")
        m1, b1 = self._slopeOffset(f"sigmoid_out_linear_profile_{_HEAD}")
        self.assertLogitsClose(transProfile,
                               m * soloProfile + b + m1 * _sigmoid(m2 * soloProfile + b2) + b1,
                               "transformation profile")
        m, b = self._slopeOffset(f"regress_linear_logcounts_{_HEAD}")
        m2, b2 = self._slopeOffset(f"relu_in_linear_logcounts_{_HEAD}")
        m1, b1 = self._slopeOffset(f"relu_out_linear_logcounts_{_HEAD}")
        self.assertLogitsClose(transCounts,
                               m * soloCounts + b + m1 * np.maximum(m2 * soloCounts + b2, 0) + b1,
                               "transformation counts")

    def test_transformation_training_reduces_validation_loss(self):
        """Fitting the six regression parameters improves the validation loss."""
        valLoss = self.history["transformation"]["val_loss"]
        self.assertLess(valLoss[-1], valLoss[0])

    def test_passthrough_transformation_is_the_solo_model(self):
        """A passthrough transformation predicts exactly what the solo model predicts."""
        for passed, solo in zip(self.preds["passthrough"], self.preds["solo"]):
            self.assertLogitsClose(passed, solo, "passthrough vs solo")

    # --- Combined model ---------------------------------------------------------------------

    def test_combined_models_have_the_residual_input_length(self):
        """The combined model takes the (longer) residual input; the bias part takes less."""
        self.assertEqual(self.resLength - self.soloLength, 2 * self.cropFlank)
        self.assertGreater(self.cropFlank, 0)
        for name in ("withBiasCounts_combined", "withBiasCounts_residual"):
            self.assertEqual(tuple(self.models[name].inputs[0].shape[1:]), (self.resLength, 4))
        self.assertEqual(tuple(self.models["transformation"].inputs[0].shape[1:]),
                         (self.soloLength, 4))

    def test_combined_profile_is_cropped_bias_plus_residual(self):
        """combined logits = transformation(centre crop) + residual logits; a crop shifted by
        one base must not satisfy this (so the check can see a misaligned crop)."""
        combined = self.preds["withBiasCounts_combined"][0]
        residual = self.preds["withBiasCounts_residual"][0]
        self.assertLogitsClose(combined, self.preds["transformation"][0] + residual,
                               "combined profile")
        for offset in (self.cropFlank - 1, self.cropFlank + 1):
            shifted = self.models["transformation"].predict(
                self.resSeqs[:, offset:offset + self.soloLength, :], verbose=0)[0]
            with self.subTest(offset=offset):
                self.assertGreater(np.max(np.abs(combined - (shifted + residual))), 0.5)

    def test_combined_counts_are_logsumexp_of_bias_and_residual(self):
        """With use-bias-counts, total counts = bias counts + residual counts (log space)."""
        self.assertLogitsClose(
            self.preds["withBiasCounts_combined"][1],
            np.logaddexp(self.preds["transformation"][1],
                         self.preds["withBiasCounts_residual"][1]),
            "combined logcounts")

    def test_combined_without_bias_counts_uses_the_residual_counts(self):
        """Without use-bias-counts, counts come only from the residual; profiles still add."""
        self.assertLogitsClose(self.preds["noBiasCounts_combined"][1],
                               self.preds["noBiasCounts_residual"][1], "logcounts")
        self.assertLogitsClose(self.preds["noBiasCounts_combined"][0],
                               self.preds["transformation"][0]
                               + self.preds["noBiasCounts_residual"][0], "profile")

    def test_combined_training_keeps_the_transformation_frozen(self):
        """The nested bias (transformation) model's weights are those of transformation.keras."""
        trans = self.models["transformation"]
        for name in ("withBiasCounts_combined", "noBiasCounts_combined"):
            nested = self.models[name].get_layer("transformation_model")
            self.assertEqual(len(nested.weights), len(trans.weights))
            for before, after in zip(trans.get_weights(), nested.get_weights()):
                with self.subTest(model=name):
                    np.testing.assert_array_equal(before, after)

    def test_val_loss_is_the_sum_of_the_logged_components(self):
        """FixLossCallback rewrites val_loss as profile + counts components, for each kind of
        model (layer names differ between solo, transformation and combined models)."""
        components = {
            "solo": ("solo_profile", "solo_logcounts"),
            "transformation": ("regress_sum_profile", "regress_sum_logcounts"),
            "withBiasCounts": ("combined_add_profile", "combined_logcounts"),
            "noBiasCounts": ("combined_add_profile", "combined_logcounts")}
        for name, (profileLayer, countsLayer) in components.items():
            hist = self.history[name]
            profile = np.array(hist[f"val_{profileLayer}_{_HEAD}_multinomial_nll"])
            counts = np.array(hist[f"val_{countsLayer}_{_HEAD}_reweightable_mse"])
            with self.subTest(model=name):
                np.testing.assert_allclose(hist["val_loss"], profile + counts, rtol=1e-6)

    # --- makeLossPlots ----------------------------------------------------------------------

    def test_make_loss_plots_renders_the_history(self):
        """makeLossPlots writes a decodable png for full, total-only and excluded plots."""
        import matplotlib.image   # noqa: PLC0415
        historyFname = os.path.join(self.tmpdir, "solo.history.json")
        for label, extra in (("full", []), ("total", ["--total-only"]),
                             ("exclude", ["--exclude", ".*logcounts.*", "--start-from", "2"])):
            out = os.path.join(self.tmpdir, f"loss_{label}.png")
            proc = subprocess.run(
                [sys.executable, os.path.join(_BIN, "makeLossPlots"), "--json", historyFname,
                 "--output", out, "--dpi", "50", *extra],
                capture_output=True, text=True, check=False, timeout=120)
            with self.subTest(plot=label):
                self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
                image = matplotlib.image.imread(out)
                self.assertGreater(min(image.shape[:2]), 50)
                # Not a blank canvas: something was drawn.
                self.assertGreater(float(np.std(image[..., :3])), 0.01)
                suiteSetup.keepFigureForReview(out, f"makeLossPlots_solo_{label}",
                                               "training/test_bias_workflow.py")


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "plots", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
