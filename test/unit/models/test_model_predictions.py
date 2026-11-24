#!/usr/bin/env python3
"""Model-level tests against the four demo models in ``demoData/models``.

Made with an AI tool (Claude Code).

These are model-level tests: a characterization snapshot
(the PyTorch-migration safety net) plus the structural invariants that hold *between* the
models regardless of what numbers come out.

Fixtures
--------
``demoData/models/{solo,transformation,joint_0.75_residual,joint_0.75_combined}_0.75.keras``
are the manuscript's yeast MNase models: input-length 3092, output-length 1000, one head
with two tasks (task 0 = 3' fragment endpoint, task 1 = 5' endpoint). The four files are one
family - the transformation model wraps the frozen solo (bias) model, and the combined model
adds the transformation model's logits to the residual model's logits.

``referencePredictions.npz`` holds three real Abf1-centered chrI windows and every model's
prediction on them. Regenerate it with ``makeReferencePredictions.py`` (see that file for
when that is and is not appropriate).

Tolerances
----------
Measured in 2026-08 on teak (RTX 3090 Ti): predictions are
bit-identical across processes, across repeat calls, and across ``model.predict`` /
``BatchPredictor`` / ``ThreadedBatchPredictor``, as long as the batch *shape* is the same.
Changing the batch shape moves results by up to 3e-5 (relative ~2e-6), because cuDNN picks
different algorithms. The PyTorch backend will reshuffle the arithmetic again, so these are
deliberately not exact-equality tests.

Revised 2026-10-30 (Claude Code, at Charles's request) from ``atol=1e-3, rtol=1e-5`` to
``atol=2e-2, rtol=1e-3``. Re-measured on teak (fresh process per run,
batch shapes 1/3/8): these four models still drift <= 3.1e-5 from
the reference, with or without TF32. But TF32, which TF enables by default on Ampere and
PyTorch's ``torch.backends.cudnn.allow_tf32`` also defaults to (unverified), moves other
BPReveal models by much more: 5.7e-3 on the old yeast MNase model (|logit| <= 6.9, ~8e-4
relative) and 2.3e-3 on the test_pipeline_smoke micro-model. The port is expected to show
similar variance. The new tolerance is ~5x the larger of those at that logit scale. The rtol
term matters for the transformation/combined models, whose logits reach |137|; that is where
relative TF32 error turns into absolute error, and at softmax weights below e^-100 it is
scientifically irrelevant. In profile terms, 2e-2 in a logit (at the moderate logits where
the reads are) is a ~2% change in that base's predicted share of reads, so any change bigger
than a couple of percent still fails.

.. note::
    This module loads tensorflow and initializes the GPU in its own process. That is safe
    because every test module runs in a separate subprocess (see ``suiteSetup.py``), so
    it cannot starve later modules that start their own GPU workers.

Run with::

    python -m unittest -v models.test_model_predictions  # from test/unit
    python -m unittest discover -s test/unit             # whole suite, from repo root
"""
import os
import unittest

import numpy as np
import pysam

from bpreveal import utils
from bpreveal.utils import loadModel, logitsToProfile, oneHotEncode

import suiteSetup

_HERE = os.path.dirname(os.path.abspath(__file__))
# The reference snapshot is committed next to this file; the models and genome are demo data.
_REFERENCE = os.path.join(_HERE, "referencePredictions.npz")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")

_NAMES = ["solo_0.75", "transformation_0.75", "joint_0.75_residual", "joint_0.75_combined"]
_MODEL_PATHS = {name: suiteSetup.demoDataPath("models", f"{name}.keras") for name in _NAMES}
_INPUT_LENGTH = 3092
_OUTPUT_LENGTH = 1000
_NUM_TASKS = 2

# See the module docstring: sized for TF32 / PyTorch-port variance (~8e-4 relative), not
# for the 3e-5 batch-shape wobble seen on these models with TF.
_ATOL = 2e-2
_RTOL = 1e-3


def _modelPath(name: str) -> str:
    """Absolute path to a demo model file."""
    return _MODEL_PATHS[name]


_MODEL_CACHE: dict = {}


def _loadAll() -> dict:
    """Load every demo model once, for the whole module.

    Model loading is the expensive part of these tests (a few seconds each), and the models
    are only ever used for inference here, so they are loaded once and shared by every test
    class rather than reloaded per class.
    """
    if not _MODEL_CACHE:
        utils.setMemoryGrowth()
        for name in _NAMES:
            _MODEL_CACHE[name] = loadModel(_modelPath(name))
    return _MODEL_CACHE


def _modelInput(model):  # noqa: ANN001
    """Return a model's input tensor, working around the Keras 3.10 list-input quirk."""
    return model.input[0] if isinstance(model.input, list) else model.input


class TestDemoModelsLoad(unittest.TestCase):
    """All four demo models load and expose the documented output structure."""

    @classmethod
    def setUpClass(cls):
        """Load the models."""
        cls.models = _loadAll()

    def test_all_four_models_load(self):
        """loadModel supplies the custom objects (multinomialNll, reweightableMse, ...).

        A model saved with BPReveal's custom loss/layer classes cannot be loaded by plain
        ``keras.models.load_model``; this is the smoke test that ``loadModel``'s
        ``custom_objects`` dict still covers everything these files contain.
        """
        for name in _NAMES:
            self.assertIsNotNone(self.models[name], name)
            self.assertFalse(self.models[name].useOldKeras,
                             f"{name} is a .keras file, so it should not use tf_keras")

    def test_input_and_output_shapes(self):
        """Input is (None, 3092, 4); each head contributes a profile and a logcounts output."""
        for name, model in self.models.items():
            self.assertEqual(tuple(_modelInput(model).shape),
                             (None, _INPUT_LENGTH, 4), name)
            self.assertEqual(len(model.output), 2, f"{name} should have one head")
            self.assertEqual(tuple(model.output[0].shape),
                             (None, _OUTPUT_LENGTH, _NUM_TASKS), name)
            self.assertEqual(tuple(model.output[1].shape), (None, 1), name)

    def test_profile_outputs_come_before_counts_outputs(self):
        """The profile-then-counts output ordering that all downstream indexing assumes.

        ``interpretFlat.countsMetric`` indexes ``model.outputs[numHeads + headID]`` and
        ``BatchPredictor.runBatch`` splits the output list at ``len(preds) // 2``; both break
        silently (wrong tensor, right shape family) if the ordering ever changes.
        """
        for name, model in self.models.items():
            numHeads = len(model.output) // 2
            for headID in range(numHeads):
                profileShape = tuple(model.output[headID].shape)
                countsShape = tuple(model.output[numHeads + headID].shape)
                self.assertEqual(len(profileShape), 3,
                                 f"{name} output[{headID}] should be a profile")
                self.assertEqual(len(countsShape), 2,
                                 f"{name} output[{numHeads + headID}] should be logcounts")

    def test_architectural_receptive_field_matches_length_convention(self):
        """Walking the conv layers reproduces ``receptiveField = inputLength - outputLength + 1``.

        BPReveal's models are all-valid-padding, so the number of input bases feeding one
        output position is ``1 + sum((kernel - 1) * dilation)`` over the main path. That
        number is what ``interpretPisa`` calls the receptive field (with
        ``correct-receptive-field``, the default since 5.0.0), and it is the width of the
        ``shap`` array in a PISA hdf5. The equality asserted here is what makes the
        length convention self-consistent.

        Only top-level convolutions are counted. The combined model embeds the whole
        transformation model as a nested ``Functional`` layer - that is a parallel path
        onto the same input, not extra width - and the width-1 convolutions that implement
        ``linearRegression`` contribute ``(1 - 1) * dilation == 0`` anyway.
        """
        for name, model in self.models.items():
            span = 1
            for layer in model.layers:
                if type(layer).__name__ == "Conv1D" and layer.padding == "valid":
                    span += (layer.kernel_size[0] - 1) * layer.dilation_rate[0]
            self.assertEqual(span, _INPUT_LENGTH - _OUTPUT_LENGTH + 1,
                             f"{name}: conv span {span} disagrees with the input/output "
                             "length convention")


class TestPredictionCharacterization(unittest.TestCase):
    """Predictions on fixed real sequences match the stored reference.

    This is the migration safety net: capture the TF-backend numbers now, and check them
    again after the switch to the PyTorch backend (float32 tolerance, not bit-for-bit).
    """

    @classmethod
    def setUpClass(cls):
        """Load the reference npz and the models."""
        cls.ref = np.load(_REFERENCE, allow_pickle=True)
        cls.oneHot = cls.ref["sequence"].astype(np.float32)
        cls.models = _loadAll()

    def test_reference_input_is_the_documented_genomic_sequence(self):
        """The stored one-hot really is the Abf1-centered chrI windows it claims to be.

        Guards against the reference drifting away from its description - if someone
        regenerates it from different regions, this fails rather than silently blessing
        new inputs.
        """
        genome = pysam.FastaFile(_GENOME)
        for i, description in enumerate(self.ref["descriptions"]):
            chrom, coords = description.split(":")
            start, end = (int(x) for x in coords.split("-"))
            self.assertEqual(end - start, _INPUT_LENGTH)
            expected = oneHotEncode(genome.fetch(chrom, start, end))
            np.testing.assert_array_equal(self.ref["sequence"][i], expected,
                                          f"region {description} does not match the genome")

    def test_predictions_match_reference(self):
        """Every model reproduces its stored profile logits and logcounts."""
        for name, model in self.models.items():
            preds = model.predict(self.oneHot, verbose=0)
            np.testing.assert_allclose(np.array(preds[0]), self.ref[f"{name}_profile"],
                                       atol=_ATOL, rtol=_RTOL,
                                       err_msg=f"{name} profile drifted")
            np.testing.assert_allclose(np.array(preds[1]), self.ref[f"{name}_logcounts"],
                                       atol=_ATOL, rtol=_RTOL,
                                       err_msg=f"{name} logcounts drifted")

    def test_repeated_prediction_is_stable(self):
        """Predicting the same batch twice in one process gives the same answer."""
        model = self.models["joint_0.75_combined"]
        first = np.array(model.predict(self.oneHot, verbose=0)[0])
        second = np.array(model.predict(self.oneHot, verbose=0)[0])
        np.testing.assert_allclose(first, second, atol=_ATOL, rtol=_RTOL)

    def test_batch_shape_does_not_change_the_answer(self):
        """A sequence predicted alone agrees with the same sequence inside a batch.

        Not bit-identical: the GPU picks different kernels for different batch shapes, so
        this pins the disagreement down to the tolerance rather than to zero. Anything that
        made batching *actually* wrong (e.g. rows being mixed up) moves results by far more.
        """
        model = self.models["solo_0.75"]
        batched = np.array(model.predict(self.oneHot, verbose=0)[0])
        for i in range(self.oneHot.shape[0]):
            alone = np.array(model.predict(self.oneHot[i:i + 1], verbose=0)[0])[0]
            np.testing.assert_allclose(alone, batched[i], atol=_ATOL, rtol=_RTOL,
                                       err_msg=f"sequence {i} depends on its batch")

    def test_profile_sums_to_predicted_counts(self):
        """softmax(logits) * exp(logcounts) sums to exp(logcounts) over the whole window.

        The two outputs of a head mean different things - shape and depth - and this is the
        contract that ties them together. It is also why the counts head is described as
        ``ln(total reads in window)``.
        """
        model = self.models["joint_0.75_combined"]
        preds = model.predict(self.oneHot, verbose=0)
        for i in range(self.oneHot.shape[0]):
            logcounts = float(np.array(preds[1])[i][0])
            profile = logitsToProfile(np.array(preds[0])[i], logcounts)
            self.assertEqual(profile.dtype, np.float32)
            np.testing.assert_allclose(np.sum(profile.astype(np.float64)),
                                       np.exp(logcounts), rtol=1e-5)


class TestModelComposition(unittest.TestCase):
    """The combined model really is the transformation model plus the residual model."""

    @classmethod
    def setUpClass(cls):
        """Load the reference input and the models."""
        cls.oneHot = np.load(_REFERENCE, allow_pickle=True)["sequence"].astype(np.float32)
        cls.models = _loadAll()
        cls.preds = {name: model.predict(cls.oneHot, verbose=0)
                     for name, model in cls.models.items()}

    def test_combined_profile_is_transformation_plus_residual(self):
        """ln(P_experiment) = f(ln(P_bias)) + ln(P_biology), in logit space, as an Add layer.

        This is the whole point of the two-model bias-correction architecture: the combined
        model's profile head adds the (frozen, transformed) bias logits to the residual
        model's logits. Checking it against separately-loaded copies of the two component
        models proves the weights really are shared and frozen, not merely similar.
        """
        combined = np.array(self.preds["joint_0.75_combined"][0])
        summed = np.array(self.preds["transformation_0.75"][0]) + \
            np.array(self.preds["joint_0.75_residual"][0])
        np.testing.assert_allclose(combined, summed, atol=_ATOL, rtol=_RTOL)

    def test_combined_counts_head_ignores_the_bias_counts(self):
        """This model was trained with ``use-bias-counts: false``, i.e. an Identity layer.

        With ``use-bias-counts: true`` the counts output would instead be
        ``CountsLogSumExp(bias, residual)`` = ``log(exp(a) + exp(b))``, which is a
        materially different number - the assertions below check we get the Identity and
        emphatically not the log-sum-exp.
        """
        combined = np.array(self.preds["joint_0.75_combined"][1])
        residual = np.array(self.preds["joint_0.75_residual"][1])
        transformation = np.array(self.preds["transformation_0.75"][1])
        np.testing.assert_allclose(combined, residual, atol=_ATOL, rtol=_RTOL)
        logSumExp = np.logaddexp(residual, transformation)
        self.assertGreater(np.max(np.abs(combined - logSumExp)), 0.1,
                           "combined logcounts look like a log-sum-exp of both heads; "
                           "this model's head should be use-bias-counts: false")

    def test_transformation_model_differs_from_the_solo_model_it_wraps(self):
        """The transformation model applies a real (non-identity) transform to the bias.

        BPReveal's extension over ChromBPNet is the learned
        ``f(x) = w1*sigmoid(w2*x + w3) + w4`` applied to the bias logits before they are
        frozen into the combined model. If f were an identity (or the wrapper were failing
        to apply it), solo and transformation output would coincide.
        """
        solo = np.array(self.preds["solo_0.75"][0])
        transformed = np.array(self.preds["transformation_0.75"][0])
        self.assertGreater(np.max(np.abs(transformed - solo)), 1.0)

    def test_transformation_is_elementwise_in_the_solo_logits(self):
        """f is applied per position: equal solo logits map to equal transformed logits.

        A scalar function of the solo output is the architectural claim (linear/sigmoid
        regression layers, implemented as width-1 convolutions so SHAP can back-propagate
        through them). Sorting the (solo, transformed) pairs from one sequence and checking
        that another sequence's pairs land on the same curve tests that claim without
        needing the layer weights: any position-dependence, mixing across the window, or
        task-swapping would scatter the points off the curve.
        """
        solo = np.array(self.preds["solo_0.75"][0])
        transformed = np.array(self.preds["transformation_0.75"][0])
        curveX = solo[0].ravel()
        curveY = transformed[0].ravel()
        order = np.argsort(curveX)
        curveX, curveY = curveX[order], curveY[order]
        probeX = solo[1].ravel()
        probeY = transformed[1].ravel()
        # Only interpolate where the second sequence's logits are inside the first's range.
        inRange = (probeX > curveX[0]) & (probeX < curveX[-1])
        self.assertGreater(np.sum(inRange), 0.9 * probeX.size,
                           "the two sequences' logit ranges barely overlap; "
                           "this test needs them to")
        predicted = np.interp(probeX[inRange], curveX, curveY)
        # Interpolation error, not model error, sets the scale here: f is smooth and the
        # curve has 2000 samples, so agreement is much tighter than the transform's own
        # dynamic range (tens of logit units).
        np.testing.assert_allclose(predicted, probeY[inRange], atol=0.05)


class TestReceptiveField(unittest.TestCase):
    """A single-base change moves only the output positions that can see that base."""

    @classmethod
    def setUpClass(cls):
        """Load the solo model and one reference sequence."""
        cls.oneHot = np.load(_REFERENCE, allow_pickle=True)["sequence"].astype(np.float32)[:1]
        cls.models = _loadAll()
        cls.model = cls.models["solo_0.75"]
        cls.receptiveField = _INPUT_LENGTH - _OUTPUT_LENGTH + 1
        # One batched predict for the wild type plus every mutant.
        cls.positions = [0, 600, 2500, _INPUT_LENGTH - 1, _INPUT_LENGTH // 2]
        batch = np.repeat(cls.oneHot, len(cls.positions) + 1, axis=0)
        for i, pos in enumerate(cls.positions):
            base = int(np.argmax(batch[i + 1, pos]))
            batch[i + 1, pos] = 0
            batch[i + 1, pos, (base + 1) % 4] = 1     # any different base will do
        preds = cls.model.predict(batch, verbose=0, batch_size=len(cls.positions) + 1)
        profiles = np.array(preds[0])
        cls.deltas = {pos: np.max(np.abs(profiles[i + 1] - profiles[0]), axis=1)
                      for i, pos in enumerate(cls.positions)}
        cls.countsDeltas = {pos: abs(float(np.array(preds[1])[i + 1][0])
                                     - float(np.array(preds[1])[0][0]))
                            for i, pos in enumerate(cls.positions)}

    def test_effects_stay_inside_the_receptive_field(self):
        """Output j sees inputs [j, j + RF - 1], so base p can only move outputs [p-RF+1, p].

        The tolerance (1e-4) sits well above the ~3e-5 numerical floor and far below any
        real effect; the companion test below shows a real effect is ~1.6 logit units.

        This tests containment, not the exact width. Because the dilated stack offers
        exponentially fewer paths towards the edges of the receptive field, the *measurable*
        reach is narrower than the formal window (mutating base 2500 moves outputs
        [678, 966] out of an allowed [408, 999]), so a receptive field that was wrong by a
        couple hundred bases would still pass here. What would fail is a model that leaked
        influence outside the window at all - "same" padding, a stray global pooling on the
        profile path, or an off-by-a-lot length convention.
        ``test_architectural_receptive_field_matches_length_convention`` is what pins the
        exact width.
        """
        for pos, delta in self.deltas.items():
            lo = max(0, pos - self.receptiveField + 1)
            hi = min(_OUTPUT_LENGTH - 1, pos)
            outside = np.concatenate([delta[:lo], delta[hi + 1:]])
            if outside.size:
                self.assertLess(
                    np.max(outside), 1e-4,
                    f"changing input base {pos} moved an output outside [{lo}, {hi}]")

    def test_a_central_mutation_actually_changes_the_profile(self):
        """The containment test above would pass trivially if nothing ever changed."""
        centralDelta = self.deltas[_INPUT_LENGTH // 2]
        self.assertGreater(np.max(centralDelta), 0.01)
        self.assertGreater(self.countsDeltas[_INPUT_LENGTH // 2], 0.0)

    def test_edge_bases_have_almost_no_influence(self):
        """Bases at the very edge of the input reach only a sliver of the output window.

        Position 0 can only affect output 0, and even there the dilated stack offers very
        few paths, so the effect is tiny. This documents why the input window is much wider
        than the output window: the informative part of the receptive field is its middle.
        """
        self.assertLess(np.max(self.deltas[0]), 1e-3)
        self.assertLess(np.max(self.deltas[_INPUT_LENGTH - 1]), 1e-3)


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
