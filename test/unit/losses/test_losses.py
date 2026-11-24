#!/usr/bin/env python3
"""Characterization test for bpreveal.losses.multinomialNll.

Made with an AI tool (Claude Code).

The loss is the negative multinomial log-likelihood of the observed counts under the predicted
logits, averaged over the batch. We cross-check it against an *independent* reference —
``scipy.stats.multinomial.logpmf`` on ``softmax(logits)`` — rather than re-deriving the
implementation.

This doubles as a backend-invariance snapshot for the PyTorch migration: the reference values
here were computed independently of the framework, so the same assertions must hold after the
loss is rewritten in ``keras.ops`` (the migration plan removes ``tensorflow_probability``).

Run with::

    python -m unittest -v losses.test_losses  # from test/unit
    python -m unittest discover -s test/unit  # whole suite, from repo root
"""
import unittest

import numpy as np
from scipy.special import softmax
from scipy.stats import multinomial

import suiteSetup


def multinomialNll(trueCounts: np.ndarray, logits: np.ndarray) -> float:
    """Call ``bpreveal.losses.multinomialNll``, importing it on first use.

    Do NOT move this import to the top of the file. Importing ``bpreveal.losses`` runs
    ``tf.constant(...)`` at module level (``dummyMse`` in ``src/losses.py``), which initializes
    TensorFlow's GPU device and preallocates nearly all GPU memory. Test discovery imports
    every test module into the runner process, so a top-level import would make the runner
    hold ~20 GB and starve later modules' GPU workers (see ``suiteSetup.py``). Imported here,
    it only happens in this module's own subprocess.
    """
    from bpreveal.losses import multinomialNll as impl  # pylint: disable=import-outside-toplevel
    return impl(trueCounts, logits)


def _referenceNll(trueCounts: np.ndarray, logits: np.ndarray) -> float:
    """Independent reference: -mean over the batch of the multinomial log-pmf.

    Matches multinomialNll's flattening of (batch, outLen, tasks) -> (batch, outLen*tasks).
    """
    batch = trueCounts.shape[0]
    flatC = trueCounts.reshape(batch, -1)
    flatL = logits.reshape(batch, -1)
    logprobs = [
        multinomial(n=int(round(flatC[i].sum())), p=softmax(flatL[i])).logpmf(flatC[i])
        for i in range(batch)]
    return float(-np.sum(logprobs) / batch)


class TestMultinomialNll(unittest.TestCase):
    """multinomialNll matches an independent scipy multinomial computation."""

    def test_single_task_batch(self):
        """A 2-example, single-task batch matches the scipy reference."""
        trueCounts = np.array([[[3.], [5.], [2.]],
                               [[1.], [1.], [1.]]], dtype=np.float32)  # (2, 3, 1)
        logits = np.array([[[2.], [1.], [0.]],
                           [[0.5], [0.5], [1.0]]], dtype=np.float32)
        got = float(multinomialNll(trueCounts, logits))
        self.assertAlmostEqual(got, _referenceNll(trueCounts, logits), places=4)

    def test_two_task_batch(self):
        """A two-task head (counts flattened across tasks) matches the reference."""
        rng = np.random.default_rng(0)
        trueCounts = rng.integers(0, 20, size=(4, 5, 2)).astype(np.float32)
        logits = (rng.random((4, 5, 2)).astype(np.float32) - 0.5) * 4
        got = float(multinomialNll(trueCounts, logits))
        self.assertAlmostEqual(got, _referenceNll(trueCounts, logits), places=3)

    def test_scaling_logits_uniformly_is_invariant_reference(self):
        """Sanity: our reference and the loss agree even when logits share an additive constant.

        Adding a constant to all logits leaves the softmax (and thus the loss) unchanged; both
        the implementation and the reference must reflect that.
        """
        trueCounts = np.array([[[4.], [4.], [2.]]], dtype=np.float32)
        logits = np.array([[[1.0], [2.0], [3.0]]], dtype=np.float32)
        shifted = logits + 10.0
        self.assertAlmostEqual(float(multinomialNll(trueCounts, logits)),
                               float(multinomialNll(trueCounts, shifted)), places=4)
        self.assertAlmostEqual(float(multinomialNll(trueCounts, logits)),
                               _referenceNll(trueCounts, logits), places=4)


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
