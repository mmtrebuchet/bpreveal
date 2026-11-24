#!/usr/bin/env python3
# Generated with Claude Code (Anthropic), reviewed by Charles McAnany.
"""Tests for the pre-5.0 old-style (SavedModel-dir, ``useOldKeras``) model loading path.

``test_model_predictions.py`` only exercises the four ``.keras`` demo models; nothing in the
suite loaded a ``.model`` directory until this module. Three fixtures live in
``demoData/models``:

- ``yeast_mnase_residual.model`` - real MNase model, independently trained (not a re-save of
  any ``.keras`` demo model), input 3092bp, one head, profile ``(1000, 2)`` + logcounts
  ``(1,)``. Trained on the yeast genome that ships in this repo (``demoData/sacCer3.fa``), so
  this is the one old-style model that gets a real prediction-characterization snapshot
  (``oldModelReferencePredictions.npz``, built by ``makeOldModelReference.py``).
- ``noResidual.model`` - the ATAC model, input 2114bp, one unstranded head, profile
  ``(1000, 1)`` + logcounts ``(1,)``.
- ``oskn_combined.model`` - the oskn ChIP-nexus model, input 3092bp, four heads (oct4, sox2,
  klf4, nanog in that output order - matching the four subdirectories of ``demoData/oskn``),
  each with a 2-strand profile ``(1000, 2)`` + logcounts ``(1,)``.

``noResidual`` and ``oskn_combined`` were trained on genomes not present in this repo (no
mm10/dm6 fasta; checked 2026-08 when these tests were written).
Their tests therefore only check structure (shapes, ``useOldKeras``, a forward pass that
produces finite output) using real yeast sequence as *arbitrary well-formed DNA input*, not
as a biologically meaningful input for those models. Only ``yeast_mnase_residual`` gets a
prediction-value characterization, because it is the only one of the three where the input
sequence and the model's training genome match.

Tolerances for ``yeast_mnase_residual``'s snapshot are looser than
``test_model_predictions.py``'s ``atol=1e-3, rtol=1e-5``: predicting with the *other* two
old-style models earlier in the same process (as ``OldModelForwardPassTest`` does, since
unittest runs all of this module's tests in one process) measurably shifts
``yeast_mnase_residual``'s output - up to ~4e-3 absolute on the profile, ~2e-4 on logcounts,
reproduced repeatedly - versus <2e-4 when it is the only model touched. This is presumably
cuDNN autotune picking a different convolution algorithm depending on what else is resident
on the GPU, an old-SavedModel-format-specific version of the batch-shape effect
``test_model_predictions.py`` already documents. ``atol=2e-2`` (profile) / ``atol=1e-3``
(logcounts) below give roughly 5x margin over the largest shift observed in repeated runs.

Run with::

    python -m unittest -v models.test_old_model_format  # from test/unit
    python -m unittest discover -s test/unit            # whole suite, from repo root
"""
import os
import unittest

import numpy as np
import pysam

from bpreveal import utils
from bpreveal.utils import oneHotEncode

import suiteSetup

_HERE = os.path.dirname(os.path.abspath(__file__))
# The reference snapshot is committed next to this file; the models and genome are demo data.
_REFERENCE = os.path.join(_HERE, "oldModelReferencePredictions.npz")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_YEAST = suiteSetup.demoDataPath("models", "yeast_mnase_residual.model")
_NO_RESIDUAL = suiteSetup.demoDataPath("models", "noResidual.model")
_OSKN = suiteSetup.demoDataPath("models", "oskn_combined.model")


def _fetchYeastWindow(length: int) -> np.ndarray:
    """One-hot encode ``length`` bp of real (but here, arbitrary) sequence from chrI.

    Used only for structural smoke tests of models that were not trained on this genome:
    real DNA is preferable to a synthetic random string (see repo test conventions), but the
    prediction *values* from these models on this sequence carry no biological meaning.
    """
    genome = pysam.FastaFile(_GENOME)
    seq = genome.fetch("chrI", 100000, 100000 + length)
    assert len(seq) == length
    return oneHotEncode(seq)


class OldModelStructureTest(unittest.TestCase):
    """Every old-style demo model loads and reports the shapes seen by exploreOldModels.py."""

    def test_yeastMnaseResidual_structure(self) -> None:
        model = utils.loadModel(_YEAST)
        self.assertTrue(model.useOldKeras)
        inp = model.input[0] if isinstance(model.input, list) else model.input
        self.assertEqual(tuple(inp.shape), (None, 3092, 4))
        self.assertEqual(len(model.output), 2)
        self.assertEqual(tuple(model.output[0].shape), (None, 1000, 2))
        self.assertEqual(tuple(model.output[1].shape), (None, 1))

    def test_noResidual_structure(self) -> None:
        model = utils.loadModel(_NO_RESIDUAL)
        self.assertTrue(model.useOldKeras)
        inp = model.input[0] if isinstance(model.input, list) else model.input
        self.assertEqual(tuple(inp.shape), (None, 2114, 4))
        self.assertEqual(len(model.output), 2)
        self.assertEqual(tuple(model.output[0].shape), (None, 1000, 1))
        self.assertEqual(tuple(model.output[1].shape), (None, 1))

    def test_osknCombined_structure(self) -> None:
        model = utils.loadModel(_OSKN)
        self.assertTrue(model.useOldKeras)
        inp = model.input[0] if isinstance(model.input, list) else model.input
        self.assertEqual(tuple(inp.shape), (None, 3092, 4))
        self.assertEqual(len(model.output), 8)
        # Four profile heads (2-strand) followed by four logcounts heads, oct4/sox2/klf4/nanog
        # order - matches demoData/oskn's four TF subdirectories.
        tfNames = ["oct4", "sox2", "klf4", "nanog"]
        for i, tf in enumerate(tfNames):
            self.assertEqual(tuple(model.output[i].shape), (None, 1000, 2))
            self.assertIn(tf, model.output[i].name)
        for i, tf in enumerate(tfNames):
            self.assertEqual(tuple(model.output[4 + i].shape), (None, 1))
            self.assertIn(tf, model.output[4 + i].name)


class OldModelForwardPassTest(unittest.TestCase):
    """Forward-pass checks: a real characterization snapshot where the genome matches, a
    finite-output structural smoke test where it does not.
    """

    def test_yeastMnaseResidual_matchesSnapshot(self) -> None:
        ref = np.load(_REFERENCE, allow_pickle=True)
        model = utils.loadModel(_YEAST)
        profile, logcounts = model.predict(ref["sequence"].astype(np.float32), verbose=0)
        np.testing.assert_allclose(profile, ref["profile"], atol=2e-2, rtol=1e-3)
        np.testing.assert_allclose(logcounts, ref["logcounts"], atol=1e-3, rtol=1e-4)

    def test_noResidual_forwardPassIsFinite(self) -> None:
        oneHot = _fetchYeastWindow(2114)
        model = utils.loadModel(_NO_RESIDUAL)
        profile, logcounts = model.predict(oneHot[None].astype(np.float32), verbose=0)
        self.assertEqual(profile.shape, (1, 1000, 1))
        self.assertEqual(logcounts.shape, (1, 1))
        self.assertTrue(np.all(np.isfinite(profile)))
        self.assertTrue(np.all(np.isfinite(logcounts)))

    def test_osknCombined_forwardPassIsFinite(self) -> None:
        oneHot = _fetchYeastWindow(3092)
        model = utils.loadModel(_OSKN)
        outputs = model.predict(oneHot[None].astype(np.float32), verbose=0)
        self.assertEqual(len(outputs), 8)
        for i in range(4):
            self.assertEqual(outputs[i].shape, (1, 1000, 2))
            self.assertTrue(np.all(np.isfinite(outputs[i])))
        for i in range(4, 8):
            self.assertEqual(outputs[i].shape, (1, 1))
            self.assertTrue(np.all(np.isfinite(outputs[i])))


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
