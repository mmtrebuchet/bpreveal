#!/usr/bin/env python3
"""Check the PISA hdf5 contract and DeepSHAP's summation-to-delta property on real data.

Made with an AI tool (Claude Code).

Fixtures: ``demoData/pisa_006allReb1_{3,5}.h5`` — genuine :py:mod:`interpretPisa
<bpreveal.interpretPisa>` output from the manuscript's yeast MNase model, run on the same
4,000-sequence fasta for task 0 (3' endpoint) and task 1 (5' endpoint). Written by BPReveal
5.2.2, so they are in the **pre-5.3.0 layout**: ``descriptions`` has one entry per sample and
there is no ``description_index``. (5.3.0 de-duplicates ``descriptions`` and adds a
``(numSamples,)`` ``description_index`` into it, for both fasta and bed input.)

Two things are tested here.

**The file format.** The datasets, dtypes and shapes that every downstream reader
(``utils.loadPisa``, ``makePisaFigure``, ``tools.shiftPisa``, and a good deal of notebook
code) assumes, plus the tie between the stored ``receptiveField`` and the ``input-length`` /
``output-length`` recorded in the file's own metadata. Readers must still accept these
pre-5.3.0 files, so the legacy ``descriptions`` layout is asserted as-is.

**The science.** DeepLIFT's rescale rule (and hence DeepSHAP) satisfies summation-to-delta:
the contributions assigned to the input must add up to the difference between the model's
output on the real sequence and its output on the reference. Averaged over the shuffled
references that BPReveal uses, that is::

    sum_{i,b} shap[n, i, b] == input_predictions[n] - mean(shuffle_predictions[n])

This is exactly the property the manuscript leans on when it sums PISA rows to recover a
bias logit track ("Shapley efficiency", Box 2), so it is worth pinning down. It also
indirectly checks the receptive-field crop: ``PisaH5Saver`` keeps only the first
``receptiveField`` bases of each shap array, so if the crop discarded any nonzero
contribution the sums would come up short.

Measured error on these files (all 8,000 samples, both tasks): max 6.4e-4, mean 1.1e-4,
consistent with float16 storage of ~8.4k values. The tolerance below is 5e-3, ~8x that.

Run with::

    python -m unittest -v interpretPisa.test_pisa_efficiency  # from test/unit
    python -m unittest discover -s test/unit                  # whole suite, from repo root
"""
import ast
import unittest

import h5py
import numpy as np

from bpreveal.internal.constants import IMPORTANCE_T, ONEHOT_T, NUM_BASES

import suiteSetup

_PISA_3 = suiteSetup.demoDataPath("pisa_006allReb1_3.h5")
_PISA_5 = suiteSetup.demoDataPath("pisa_006allReb1_5.h5")

# Intent: comfortably above the observed 6.4e-4 float16 accumulation error, but far below
# the ~1.0 mean |delta|, so a real failure of summation-to-delta cannot hide under it.
_EFFICIENCY_ATOL = 5e-3


def _readConfig(fp: h5py.File) -> dict:
    """Pull the config dict out of a BPReveal hdf5's metadata group.

    The config is stored as the ``repr`` of a Python dict (BPReveal configs are not plain
    JSON - they are evaluated by ``internal.interpreter``), so it is read back with
    ``ast.literal_eval`` rather than ``json.loads``.
    """
    return ast.literal_eval(fp["metadata"].attrs["config"])


class TestPisaFileContract(unittest.TestCase):
    """The datasets, dtypes and shapes that downstream PISA readers depend on."""

    @classmethod
    def setUpClass(cls):
        """Open the 3' fixture and read its metadata."""
        cls.fp = h5py.File(_PISA_3, "r")
        cls.config = _readConfig(cls.fp)

    @classmethod
    def tearDownClass(cls):
        """Close the fixture."""
        cls.fp.close()

    def test_datasets_present_with_documented_dtypes(self):
        """shap/sequence/predictions datasets exist with the documented dtypes.

        This pre-5.3.0 fasta-made file carries ``descriptions`` only. A bed-made file also
        carries ``coords_chrom``/``coords_base`` (note: ``coords_base``, a single position,
        not the start/end pair that flat interpretation files use); since 5.3.0 bed-made
        files carry ``descriptions`` + ``description_index`` too, holding the bed names.
        """
        for name in ["shap", "sequence", "input_predictions",
                     "shuffle_predictions", "descriptions"]:
            self.assertIn(name, self.fp, f"missing dataset {name}")
        self.assertEqual(self.fp["shap"].dtype, IMPORTANCE_T)
        self.assertEqual(self.fp["sequence"].dtype, ONEHOT_T)
        self.assertEqual(self.fp["input_predictions"].dtype, np.float32)
        self.assertEqual(self.fp["shuffle_predictions"].dtype, np.float32)
        self.assertNotIn("coords_base", self.fp, "this fixture was made from a fasta")

    def test_metadata_group(self):
        """The metadata group records the version, creation date and the full config."""
        for attr in ["bpreveal_version", "created_date", "config"]:
            self.assertIn(attr, self.fp["metadata"].attrs)
        self.assertIn("model-file", self.config)
        self.assertIn("num-shuffles", self.config)

    def test_shap_shape_matches_receptive_field_from_config(self):
        """shap is (numSamples, receptiveField, NUM_BASES) with RF derived from the config.

        ``receptiveField = input-length - output-length + 1`` when
        ``correct-receptive-field`` is on (the default since 5.0.0); the +1 is the
        off-by-one fix, so a file written with the old convention would be one narrower.
        """
        numSamples, receptiveField, bases = self.fp["shap"].shape
        self.assertEqual(bases, NUM_BASES)
        self.assertTrue(self.config["correct-receptive-field"])
        expectedRf = self.config["input-length"] - self.config["output-length"] + 1
        self.assertEqual(receptiveField, expectedRf)
        self.assertEqual(self.fp["sequence"].shape, (numSamples, receptiveField, bases))
        self.assertEqual(self.fp["input_predictions"].shape, (numSamples,))
        # Legacy (pre-5.3.0) layout: one description per sample, no description_index.
        # A 5.3.0+ file would have shape (numUniqueDescriptions,) here.
        self.assertEqual(self.fp["descriptions"].shape, (numSamples,))
        self.assertNotIn("description_index", self.fp)

    def test_shuffle_predictions_width_matches_num_shuffles(self):
        """One shuffle prediction per requested shuffle, and they are not all identical."""
        numSamples = self.fp["shap"].shape[0]
        self.assertEqual(self.fp["shuffle_predictions"].shape,
                         (numSamples, self.config["num-shuffles"]))
        # Intent: catch a degenerate shuffler (e.g. one that returned the input unchanged).
        # Real dinucleotide-preserving shuffles give a spread of predictions.
        shuf = np.array(self.fp["shuffle_predictions"][:100])
        self.assertGreater(np.mean(np.std(shuf, axis=1)), 0.0)

    def test_sequence_is_one_hot(self):
        """Every stored sequence position has exactly one base set."""
        seq = np.array(self.fp["sequence"][:200])
        np.testing.assert_array_equal(np.unique(np.sum(seq, axis=2)), np.array([1]))


class TestSummationToDelta(unittest.TestCase):
    """Contributions sum to (prediction on the sequence) - (mean prediction on shuffles)."""

    def _checkFile(self, fname: str) -> None:
        """Assert summation-to-delta for every sample in ``fname``."""
        with h5py.File(fname, "r") as fp:
            # float64 accumulation: the stored values are float16, and summing 8.4k of
            # them in float16 would itself lose more than the property we are checking.
            shap = np.array(fp["shap"], dtype=np.float64)
            inputPreds = np.array(fp["input_predictions"], dtype=np.float64)
            shufflePreds = np.array(fp["shuffle_predictions"], dtype=np.float64)
        summed = np.sum(shap, axis=(1, 2))
        delta = inputPreds - np.mean(shufflePreds, axis=1)
        # Sanity: the deltas are of order 1, so the tolerance is not vacuous.
        self.assertGreater(np.mean(np.abs(delta)), 0.1)
        np.testing.assert_allclose(summed, delta, atol=_EFFICIENCY_ATOL, rtol=0)

    def test_summation_to_delta_task0(self):
        """The 3'-endpoint (task 0) file obeys summation-to-delta for all 4000 samples."""
        self._checkFile(_PISA_3)

    def test_summation_to_delta_task1(self):
        """The 5'-endpoint (task 1) file obeys summation-to-delta for all 4000 samples."""
        self._checkFile(_PISA_5)

    def test_contributions_are_not_confined_to_the_present_base(self):
        """PISA stores reference-differenced (not hypothetical) scores, so absent bases move.

        interpretPisa runs with ``useHypotheticalContribs=False``, whose combine step is
        ``mult * (input - reference)``. Because the shuffled reference has a different base
        at most positions, that difference is nonzero at the *reference's* base too, and the
        contribution shows up there with the opposite sign. This is why
        :py:func:`utils.loadPisa<bpreveal.utils.loadPisa>` sums over the base axis instead
        of picking out the one-hot base - a test that assumed zeros off the diagonal base
        would be enforcing the wrong convention.
        """
        with h5py.File(_PISA_3, "r") as fp:
            shap = np.array(fp["shap"][:50], dtype=np.float64)
            seq = np.array(fp["sequence"][:50])
        absentBase = shap * (1 - seq)
        self.assertGreater(np.max(np.abs(absentBase)), 0.0)

    def test_both_tasks_share_sequences_but_differ_in_attribution(self):
        """The 3' and 5' files are two tasks of one run: same inputs, different attributions.

        The MNase argument in the paper depends on this - the two endpoint tracks see the
        same DNA, and it is the *difference* in their attributions that separates enzymatic
        bias from nucleosome positioning.
        """
        with h5py.File(_PISA_3, "r") as fp3, h5py.File(_PISA_5, "r") as fp5:
            np.testing.assert_array_equal(np.array(fp3["sequence"][:20]),
                                          np.array(fp5["sequence"][:20]))
            # Direct row-wise comparison is only valid for these pre-5.3.0 files; for 5.3.0+
            # files compare descriptions[description_index[:20]] instead.
            np.testing.assert_array_equal(np.array(fp3["descriptions"][:20]),
                                          np.array(fp5["descriptions"][:20]))
            shap3 = np.array(fp3["shap"][:20], dtype=np.float64)
            shap5 = np.array(fp5["shap"][:20], dtype=np.float64)
            self.assertEqual(_readConfig(fp3)["task-id"], 0)
            self.assertEqual(_readConfig(fp5)["task-id"], 1)
        self.assertGreater(np.max(np.abs(shap3 - shap5)), 0.01)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
