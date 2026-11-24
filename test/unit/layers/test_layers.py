#!/usr/bin/env python3
"""Characterization test for bpreveal.layers.CountsLogSumExp.

Made with an AI tool (Claude Code).

The layer computes ``log(exp(a) + exp(b))`` by hand (in float64) instead of using
``keras.ops.logaddexp`` — because ``logaddexp`` introduces a ``SelectV2`` op that breaks SHAP.
We cross-check the numeric result against ``numpy.logaddexp``.

This is also a backend-invariance snapshot for the PyTorch migration, which rewrites the layer's
``tf.*`` calls as ``keras.ops.*``: the assertions here must still hold afterward, and the SHAP
requirement (no ``SelectV2``-style op) must be re-verified separately under the Torch backend.

Run with::

    python -m unittest -v layers.test_layers  # from test/unit
    python -m unittest discover -s test/unit  # whole suite, from repo root
"""
import unittest

import keras
import numpy as np

from bpreveal.layers import CountsLogSumExp

import suiteSetup


def _clse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Run the layer on two arrays and return a numpy result."""
    layer = CountsLogSumExp()
    out = layer(keras.ops.convert_to_tensor(a), keras.ops.convert_to_tensor(b))
    return np.asarray(out)


class TestCountsLogSumExp(unittest.TestCase):
    """CountsLogSumExp == numpy.logaddexp over the range of log-counts it sees."""

    def test_matches_logaddexp(self):
        """A vector of typical log-count values matches numpy.logaddexp."""
        a = np.array([1.5, 3.2, -0.7, 0.0], dtype=np.float32)
        b = np.array([2.1, -1.0, 0.4, 0.0], dtype=np.float32)
        np.testing.assert_allclose(_clse(a, b), np.logaddexp(a, b), atol=1e-5)

    def test_symmetric(self):
        """log(exp(a)+exp(b)) is symmetric in a and b."""
        a = np.array([0.3, 5.0, -2.0], dtype=np.float32)
        b = np.array([1.1, -4.0, 2.5], dtype=np.float32)
        np.testing.assert_allclose(_clse(a, b), _clse(b, a), atol=1e-6)

    def test_wide_but_reasonable_range(self):
        """Across a wide (but not pathological) range the manual formula stays accurate.

        The layer's own docstring notes numerical error is only a concern at absurd sequencing
        depths (~10^280 coverage); ordinary log-counts are fine.
        """
        rng = np.random.default_rng(1)
        a = (rng.random(64).astype(np.float32) - 0.5) * 30
        b = (rng.random(64).astype(np.float32) - 0.5) * 30
        np.testing.assert_allclose(_clse(a, b), np.logaddexp(a, b), atol=1e-3, rtol=1e-4)

    def test_output_dtype_matches_input(self):
        """The result is cast back to the input dtype (float32)."""
        a = np.array([1.0, 2.0], dtype=np.float32)
        b = np.array([2.0, 1.0], dtype=np.float32)
        self.assertEqual(_clse(a, b).dtype, np.float32)

    def test_config_round_trip(self):
        """The layer is serializable (it carries no custom config data)."""
        rebuilt = CountsLogSumExp.from_config(CountsLogSumExp().get_config())
        self.assertIsInstance(rebuilt, CountsLogSumExp)


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
