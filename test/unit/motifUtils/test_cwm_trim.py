#!/usr/bin/env python3
"""Check bpreveal.motifUtils.cwmTrimPoints against the worked example in its docstring.

Made with an AI tool (Claude Code).

``cwmTrimPoints`` finds where a motif "really is" inside a contribution-weight matrix by
summing |contribution| per position, keeping positions above ``trimThreshold * max``, and
padding the surviving span. We reconstruct the docstring's example CWM so the expected trim
indices are the ones documented there.

Run with::

    python -m unittest -v motifUtils.test_cwm_trim  # from test/unit
    python -m unittest discover -s test/unit        # whole suite, from repo root
"""
import unittest

import numpy as np


from bpreveal.motifUtils import cwmTrimPoints

import suiteSetup


def _cwmFromSums(perPositionSum):
    """Build a (length, 4) CWM whose per-position |sum| equals the given values.

    The magnitude is placed entirely in column 0, so ``sum(|cwm|, axis=1)`` reproduces the
    requested profile exactly — letting us control the trim decision independently.
    """
    perPositionSum = np.asarray(perPositionSum, dtype=np.float32)
    cwm = np.zeros((len(perPositionSum), 4), dtype=np.float32)
    cwm[:, 0] = perPositionSum
    return cwm


class TestCwmTrimPoints(unittest.TestCase):
    """Reconstructs the docstring example: 19-long CWM trimming to the central ACGATCA."""

    def setUp(self):
        # Positions 6..12 are the real motif (>1.25 once max is 5); everything else is noise.
        # Index:      0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18
        self.sums = [1, 1, 1, 1, 1, 1, 2, 5, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]
        self.cwm = _cwmFromSums(self.sums)

    def test_trim_no_padding(self):
        """threshold 0.25 (cutoff 1.25) with padding 0 keeps indices 6..12 -> (6, 13)."""
        self.assertEqual(cwmTrimPoints(self.cwm, trimThreshold=0.25, padding=0), (6, 13))

    def test_trim_with_padding(self):
        """padding 3 widens the span symmetrically -> (3, 16)."""
        self.assertEqual(cwmTrimPoints(self.cwm, trimThreshold=0.25, padding=3), (3, 16))

    def test_padding_clamps_to_bounds(self):
        """Padding past the array edges clamps to 0 on the left and length on the right.

        (Before 2d10a41 the right side clamped to length+1, one past the array end; review
        item U1. Updated 2026-11-19 with Claude Code, Opus 5.5.)
        """
        start, stop = cwmTrimPoints(self.cwm, trimThreshold=0.25, padding=100)
        self.assertEqual(start, 0)
        self.assertEqual(stop, self.cwm.shape[0])

    def test_higher_threshold_trims_more(self):
        """A threshold above every non-peak position keeps only the single tallest base."""
        # cutoff = 5 * 0.9 = 4.5; only position 7 (sum 5) survives -> (7, 8).
        self.assertEqual(cwmTrimPoints(self.cwm, trimThreshold=0.9, padding=0), (7, 8))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
