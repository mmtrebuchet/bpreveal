#!/usr/bin/env python3
"""Check bpreveal.utils.loadPisa's shear + crop against real MNase PISA data.

Made with an AI tool (Claude Code).

Fixtures: ``demoData/pisa_006allReb1_{3,5}.h5`` — genuine PISA output from the manuscript's
yeast MNase model (3' and 5' endpoints, i.e. task 0 and task 1). Each has a
``shap`` array of shape ``(4000, 2093, 4)`` (float16), so numRegions=4000 and
receptiveField=2093 (= input-length 3092 - output-length 1000 + 1, since
correct-receptive-field is True). RF is odd, which exercises the asymmetric crop.

``loadPisa`` sums shap over the base axis, shears row ``i`` right by ``i`` columns, then crops
``receptiveField // 2`` from each side, returning a square ``(numRegions, numRegions)`` matrix.

The assertions below are derived from the documented contract (square shape, the diagonal being
the receptive-field center, empty corners where no data was sheared in) plus an independent
shift-based reconstruction of the whole matrix as a differential backstop.

Run with::

    python -m unittest -v utils.test_load_pisa  # from test/unit
    python -m unittest discover -s test/unit    # whole suite, from repo root
"""
import unittest

import h5py
import numpy as np

from bpreveal.utils import loadPisa
from bpreveal.internal.constants import IMPORTANCE_T

import suiteSetup

_PISA_3 = suiteSetup.demoDataPath("pisa_006allReb1_3.h5")
_PISA_5 = suiteSetup.demoDataPath("pisa_006allReb1_5.h5")


def _shearReference(pisaVals: np.ndarray, dtype) -> np.ndarray:
    """Independent shear+crop, computed by direct final-position formula (not loadPisa's method).

    loadPisa builds a wide ``(N, RF+N)`` matrix and slices it. Here we instead place each row
    directly at its post-crop location: output column ``j`` of row ``i`` draws from
    ``pisaVals[i, j - (i - RF//2)]`` when that index is in range, else 0. Same result by a
    different construction, so agreement is a real cross-check.
    """
    numRegions, receptiveField = pisaVals.shape
    leftCrop = receptiveField // 2
    ref = np.zeros((numRegions, numRegions), dtype=dtype)
    for i in range(numRegions):
        shift = i - leftCrop           # output col j maps to pisaVals[i, j - shift]
        jLo = max(0, shift)
        jHi = min(numRegions, shift + receptiveField)
        if jLo < jHi:
            ref[i, jLo:jHi] = pisaVals[i, jLo - shift:jHi - shift]
    return ref


class TestLoadPisa(unittest.TestCase):
    """loadPisa shears and crops real PISA data into a square matrix."""

    @classmethod
    def setUpClass(cls):
        """Load the raw shap once and compute pisaVals independently of loadPisa."""
        with h5py.File(_PISA_3, "r") as fp:
            cls.shap = np.array(fp["shap"])            # (N, RF, 4) float16
        cls.pisaVals = np.sum(cls.shap, axis=2)        # (N, RF)
        cls.numRegions, cls.receptiveField = cls.pisaVals.shape
        cls.loaded = loadPisa(_PISA_3)

    def test_is_square_and_importance_dtype(self):
        """Output is (numRegions, numRegions) and stored as the IMPORTANCE_T (float16) dtype."""
        self.assertEqual(self.loaded.shape, (self.numRegions, self.numRegions))
        self.assertEqual(self.loaded.dtype, IMPORTANCE_T)

    def test_receptive_field_is_odd_and_crop_is_asymmetric(self):
        """This fixture has an odd RF, so the left/right crops differ by one (pin the asymmetry).

        loadPisa crops ``receptiveField // 2`` on the left and ``-receptiveField // 2`` on the
        right; for odd RF Python's floor division makes the right crop one larger.
        """
        self.assertEqual(self.receptiveField, 2093)
        self.assertTrue(self.receptiveField % 2 == 1)
        leftCrop = self.receptiveField // 2
        rightCrop = -(-self.receptiveField // 2)   # ceil(RF/2)
        self.assertEqual((leftCrop, rightCrop), (1046, 1047))
        # The square output width is exactly the wide shear width minus both crops.
        wideWidth = self.receptiveField + self.numRegions
        self.assertEqual(self.loaded.shape[1], wideWidth - leftCrop - rightCrop)

    def test_diagonal_is_receptive_field_center(self):
        """The matrix diagonal is column RF//2 of the raw per-base-summed PISA for each row.

        That column is the output base explaining itself — the center of the receptive field,
        which is where local/enzymatic-bias signal sits in a PISA heatmap.
        """
        diag = np.array([self.loaded[i, i] for i in range(self.numRegions)])
        expected = self.pisaVals[:, self.receptiveField // 2].astype(IMPORTANCE_T)
        np.testing.assert_array_equal(diag, expected)

    def test_empty_corners(self):
        """The corners with no sheared-in data are exactly zero.

        Row 0 can only carry data for the first ``RF//2 + 1`` columns; the last row can only
        carry data in its rightmost ``RF//2 + 1`` columns.
        """
        leftCrop = self.receptiveField // 2
        self.assertTrue(np.all(self.loaded[0, leftCrop + 1:] == 0))
        self.assertTrue(np.all(self.loaded[self.numRegions - 1, :self.numRegions - 1 - leftCrop] == 0))

    def test_matches_independent_reconstruction(self):
        """The whole matrix matches an independent shift-based shear+crop, bit for bit."""
        ref = _shearReference(self.pisaVals, IMPORTANCE_T)
        np.testing.assert_array_equal(self.loaded, ref)

    def test_both_endpoint_files_load_to_same_square_shape(self):
        """The 5' (task 1) file loads to the same (N, N) shape as the 3' (task 0) file."""
        loaded5 = loadPisa(_PISA_5)
        self.assertEqual(loaded5.shape, (self.numRegions, self.numRegions))
        self.assertEqual(loaded5.dtype, IMPORTANCE_T)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
