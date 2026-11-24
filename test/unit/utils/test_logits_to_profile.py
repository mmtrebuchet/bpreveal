#!/usr/bin/env python3
"""Check bpreveal.utils.logitsToProfile against an independent softmax·exp computation.

Made with an AI tool (Claude Code).

``logitsToProfile`` converts a model's logits + logcounts into a read-space profile via
``softmax(logits) * exp(logcounts)``. A subtlety the tests below pin down: the softmax is
taken over the **entire** ``(output-length, num-tasks)`` array (no ``axis=``), so the whole
profile — across both strands/tasks — sums to ``exp(logcounts)``.

Run with::

    python -m unittest -v utils.test_logits_to_profile  # from test/unit
    python -m unittest discover -s test/unit            # whole suite, from repo root
"""
import unittest

import numpy as np

from bpreveal.utils import logitsToProfile

import suiteSetup


def _referenceProfile(logits: np.ndarray, logcounts: float) -> np.ndarray:
    """Independent reference: softmax over the whole 2-D array, scaled by exp(logcounts)."""
    flat = logits.astype(np.float64).ravel()
    e = np.exp(flat - flat.max())
    softmax = (e / e.sum()).reshape(logits.shape)
    return softmax * np.exp(logcounts)


class TestLogitsToProfile(unittest.TestCase):
    """logitsToProfile == softmax(logits) * exp(logcounts), softmax over the full array."""

    def test_matches_reference(self):
        """A fixed 2-task input matches an independent softmax·exp computation."""
        logits = np.array([[2.0, 1.0], [0.0, -1.0], [0.5, 3.0]], dtype=np.float32)
        logcounts = 4.2
        got = logitsToProfile(logits, logcounts)
        np.testing.assert_allclose(got, _referenceProfile(logits, logcounts), rtol=1e-5, atol=1e-6)

    def test_softmax_is_over_whole_array(self):
        """The whole profile (all tasks) sums to exp(logcounts), not each column separately."""
        logits = np.array([[2.0, 1.0], [0.0, -1.0], [0.5, 3.0]], dtype=np.float32)
        logcounts = 1.7
        got = logitsToProfile(logits, logcounts)
        # Intent: if softmax were per-column, each column would sum to exp(logcounts) and the
        # total would be 2*exp(logcounts). A whole-array softmax makes the grand total exactly
        # exp(logcounts).
        self.assertAlmostEqual(float(np.sum(got)), float(np.exp(logcounts)), places=4)

    def test_logcounts_zero_sums_to_one(self):
        """With logcounts=0 the profile is a probability distribution summing to 1.

        This is the ``logitsToProfile(logits, 0)`` "profile-shape" convention used by GA
        fitness code to get an unscaled profile.
        """
        logits = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32).reshape(4, 1)
        got = logitsToProfile(logits, 0.0)
        self.assertAlmostEqual(float(np.sum(got)), 1.0, places=5)

    def test_returns_float32(self):
        """The result is always float32 regardless of input dtype."""
        logits = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        self.assertEqual(logitsToProfile(logits, 0.0).dtype, np.float32)

    def test_rejects_non_2d(self):
        """A 1-D or 3-D logits array trips the shape assertion."""
        with self.subTest(ndim=1):
            with self.assertRaises(AssertionError):
                logitsToProfile(np.array([1.0, 2.0, 3.0], dtype=np.float32), 0.0)
        with self.subTest(ndim=3):
            with self.assertRaises(AssertionError):
                logitsToProfile(np.zeros((2, 3, 4), dtype=np.float32), 0.0)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
