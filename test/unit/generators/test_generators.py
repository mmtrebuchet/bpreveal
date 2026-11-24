#!/usr/bin/env python3
"""Check bpreveal.generators.H5BatchGenerator against a real training-data fixture.

Made with an AI tool (Claude Code).

Fixtures: ``demoData/generatorTest/generatorTest.json`` (a 4-head, 2-task training config;
only its settings and heads are used, so its ``output-prefix``/``train-data``/``val-data`` are
placeholders under ``unused-by-test_generators/``) and
``demoData/generatorTest/nonpeak_train.h5`` (real training data).

Run with::

    python -m unittest -v generators.test_generators  # from test/unit
    python -m unittest discover -s test/unit          # whole suite, from repo root
"""
import math
import unittest

import h5py
import numpy as np

from bpreveal import generators
from bpreveal.internal import interpreter
from bpreveal.internal.constants import MODEL_ONEHOT_T, NUM_BASES, PRED_T

import suiteSetup

_CONFIG = suiteSetup.demoDataPath("generatorTest", "generatorTest.json")
_TRAIN_H5 = suiteSetup.demoDataPath("generatorTest", "nonpeak_train.h5")


class TestH5BatchGenerator(unittest.TestCase):
    """Exercise H5BatchGenerator's shapes, dtypes, and derived-value formulas.

    The generator is expensive to construct (it loads the entire dataset into
    RAM, per its docstring), so it is built once in setUpClass and treated as
    read-only by every test method.
    """

    @classmethod
    def setUpClass(cls):
        """Load the config and fixture once, and independently compute expected values."""
        # Intent: config files are parsed by interpreter.evalFile, not json.load
        # (BPReveal configs may contain Python expressions), even though this
        # particular file happens to be plain JSON too.
        cls.config = interpreter.evalFile(_CONFIG)
        arch = cls.config["settings"]["architecture"]
        cls.inputLength = arch["input-length"]
        cls.outputLength = arch["output-length"]
        cls.maxJitter = cls.config["settings"]["max-jitter"]
        cls.batchSize = cls.config["settings"]["batch-size"]
        cls.numHeads = len(cls.config["heads"])

        with h5py.File(_TRAIN_H5, "r") as trainH5:
            cls.numRegions = trainH5["sequence"].shape[0]
            cls.rawSeqLen = trainH5["sequence"].shape[1]
            cls.rawProfileLen = trainH5["head_0"].shape[1]
            # Intent: compute the expected mean-counts value independently of the
            # generator's own addMeanCounts(), straight from the raw fixture, so
            # this is a real check and not just restating the implementation.
            cls.expectedMeanCounts = []
            for i in range(cls.numHeads):
                cropped = trainH5[f"head_{i}"][:, cls.maxJitter:-cls.maxJitter, :]
                cls.expectedMeanCounts.append(np.sum(cropped) / cls.numRegions)
            # Intent: H5BatchGenerator mutates headList in place (adds
            # INTERNAL_mean-counts); use a private copy so this test doesn't
            # depend on / interfere with the raw config dict.
            headList = [dict(head) for head in cls.config["heads"]]
            cls.generator = generators.H5BatchGenerator(
                headList, trainH5, cls.inputLength, cls.outputLength,
                cls.maxJitter, cls.batchSize)

    def test_fixture_shapes_match_config(self):
        """Sanity check: the raw fixture's dimensions are consistent with the config's jitter."""
        self.assertEqual(self.rawSeqLen, self.inputLength + 2 * self.maxJitter)
        self.assertEqual(self.rawProfileLen, self.outputLength + 2 * self.maxJitter)

    def test_region_count(self):
        """The generator sees every region in the fixture."""
        self.assertEqual(self.generator.numRegions, self.numRegions)

    def test_len_matches_ceil_of_regions_over_batch_size(self):
        """__len__ is the number of batches, i.e. ceil(numRegions / batchSize)."""
        expectedLen = math.ceil(self.numRegions / self.batchSize)
        self.assertEqual(len(self.generator), expectedLen)

    def test_batch_shapes_and_dtypes(self):
        """A full (non-final) batch has the shapes and dtypes documented in generators.py."""
        seqBatch, headTuples = self.generator[0]
        self.assertEqual(seqBatch.shape, (self.batchSize, self.inputLength, NUM_BASES))
        # Intent: MODEL_ONEHOT_T must be float32 - passing uint8 to the model
        # silently destroys SHAP/PISA values (empirically; the cause is unknown).
        self.assertEqual(seqBatch.dtype, MODEL_ONEHOT_T)
        vals = headTuples[:self.numHeads]
        counts = headTuples[self.numHeads:]
        for i, head in enumerate(self.config["heads"]):
            with self.subTest(head=head["head-name"]):
                self.assertEqual(
                    vals[i].shape, (self.batchSize, self.outputLength, head["num-tasks"]))
                self.assertEqual(vals[i].dtype, PRED_T)
                self.assertEqual(counts[i].shape, (self.batchSize,))

    def test_last_batch_is_partial(self):
        """The final batch only contains the leftover regions, not a full batchSize."""
        lastIdx = len(self.generator) - 1
        seqBatch, _ = self.generator[lastIdx]
        expectedLast = self.numRegions - lastIdx * self.batchSize
        self.assertEqual(seqBatch.shape[0], expectedLast)

    def test_counts_match_profile_sum(self):
        """counts[i] must equal log(sum(profile values)) for that same batch."""
        _, headTuples = self.generator[0]
        vals = headTuples[:self.numHeads]
        counts = headTuples[self.numHeads:]
        for i in range(self.numHeads):
            with self.subTest(headIdx=i):
                expected = np.log(np.sum(vals[i], axis=(1, 2)))
                np.testing.assert_allclose(counts[i], expected, rtol=1e-5)

    def test_mean_counts_added_to_head_list(self):
        """addMeanCounts() stores the average per-region read count on each head."""
        for i, head in enumerate(self.generator.headList):
            with self.subTest(head=head["head-name"]):
                self.assertIn("INTERNAL_mean-counts", head)
                self.assertAlmostEqual(
                    head["INTERNAL_mean-counts"], self.expectedMeanCounts[i], places=2)

    def test_on_epoch_end_reshuffles_batch(self):
        """on_epoch_end() re-jitters and re-shuffles, so batch 0's contents should change."""
        seqBefore, _ = self.generator[0]
        seqBefore = seqBefore.copy()
        self.generator.on_epoch_end()
        try:
            seqAfter, _ = self.generator[0]
            self.assertEqual(seqAfter.shape, seqBefore.shape)
            self.assertFalse(
                np.array_equal(seqBefore, seqAfter),
                "expected batch 0's contents to change after on_epoch_end reshuffles regions")
        finally:
            # Intent: leave the generator in a known state for any test that runs after this one.
            self.generator.on_epoch_end()


load_tests = suiteSetup.subprocessLoadTests(tags={"slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
