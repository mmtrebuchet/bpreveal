#!/usr/bin/env python3
"""Round-trip tests for bpreveal.utils.blankChromosomeArrays and writeBigwig.

Made with an AI tool (Claude Code).

These build genome-wide tracks in memory and write them to a bigwig, then read the file back
with pyBigWig and check the values survived. Together they underpin every derived-track script
in the manuscript (fragment-length tracks, lean tracks, etc.).

Run with::

    python -m unittest -v utils.test_bigwig   # from test/unit
    python -m unittest discover -s test/unit  # whole suite, from repo root
"""
import os
import shutil
import tempfile
import unittest

import numpy as np
import pyBigWig

from bpreveal.utils import blankChromosomeArrays, writeBigwig
from bpreveal.internal.constants import PRED_T

import suiteSetup


class TestBlankChromosomeArrays(unittest.TestCase):
    """blankChromosomeArrays returns one zero array of shape (chromLen, numTracks) per chrom."""

    def test_from_chrom_sizes_dict(self):
        """A chromSizes dict yields (length, 1) float32 zero arrays by default."""
        arrays = blankChromosomeArrays(chromSizes={"chr1": 10, "chr2": 5})
        self.assertEqual(set(arrays), {"chr1", "chr2"})
        self.assertEqual(arrays["chr1"].shape, (10, 1))
        self.assertEqual(arrays["chr2"].shape, (5, 1))
        self.assertEqual(arrays["chr1"].dtype, PRED_T)  # float32
        self.assertTrue(np.all(arrays["chr1"] == 0))

    def test_num_tracks(self):
        """numTracks sets the second dimension."""
        arrays = blankChromosomeArrays(chromSizes={"chr1": 4}, numTracks=3)
        self.assertEqual(arrays["chr1"].shape, (4, 3))

    def test_custom_dtype(self):
        """The dtype argument controls the array dtype."""
        arrays = blankChromosomeArrays(chromSizes={"chr1": 4}, dtype=np.int32)
        self.assertEqual(arrays["chr1"].dtype, np.int32)

    def test_from_chrom_sizes_file(self):
        """A chrom.sizes file on disk is parsed into the same arrays."""
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "test.chrom.sizes")
            with open(path, "w") as fp:
                fp.write("chr1\t10\nchr2\t5\n")
            arrays = blankChromosomeArrays(chromSizesFname=path)
            self.assertEqual(arrays["chr1"].shape, (10, 1))
            self.assertEqual(arrays["chr2"].shape, (5, 1))
        finally:
            shutil.rmtree(tmpdir)

    def test_from_bw_header_dict(self):
        """A bigwig-header dict is accepted as a chrom-sizes source."""
        arrays = blankChromosomeArrays(bwHeader={"chrA": 7})
        self.assertEqual(arrays["chrA"].shape, (7, 1))

    def test_keyword_only(self):
        """The source cannot be passed positionally (the signature is keyword-only)."""
        with self.assertRaises(TypeError):
            blankChromosomeArrays({"chr1": 5})  # type: ignore

    def test_no_source_raises(self):
        """Calling with no source at all raises ValueError."""
        with self.assertRaises(ValueError):
            blankChromosomeArrays()


class TestWriteBigwigRoundTrip(unittest.TestCase):
    """writeBigwig writes a track that reads back identically through pyBigWig."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _readValues(self, path, chrom, start, end):
        bw = pyBigWig.open(path)
        try:
            return np.array(bw.values(chrom, start, end))
        finally:
            bw.close()

    def _readChroms(self, path):
        bw = pyBigWig.open(path)
        try:
            return bw.chroms()
        finally:
            bw.close()

    def test_chrom_dict_round_trip(self):
        """Filling blank arrays and writing them reproduces the exact per-base values on read."""
        arrays = blankChromosomeArrays(chromSizes={"chr1": 10, "chr2": 5})
        arrays["chr1"][:, 0] = np.arange(10)
        arrays["chr2"][:, 0] = [1.5, -2.0, 0.0, 3.25, 100.0]
        path = os.path.join(self.tmpdir, "dict.bw")
        writeBigwig(path, chromDict=arrays)

        self.assertEqual(self._readChroms(path), {"chr1": 10, "chr2": 5})
        np.testing.assert_allclose(self._readValues(path, "chr1", 0, 10), np.arange(10))
        np.testing.assert_allclose(
            self._readValues(path, "chr2", 0, 5), [1.5, -2.0, 0.0, 3.25, 100.0])

    def test_region_list_round_trip(self):
        """The regionList/regionData/chromSizes path writes data at regions, zeros elsewhere.

        regionData entries must match the internal (length, 1) blank-array shape.
        """
        path = os.path.join(self.tmpdir, "region.bw")
        writeBigwig(path,
                    regionList=[("chrX", 2, 5)],
                    regionData=[np.array([[10.0], [20.0], [30.0]])],
                    chromSizes={"chrX": 8})
        np.testing.assert_allclose(
            self._readValues(path, "chrX", 0, 8),
            [0.0, 0.0, 10.0, 20.0, 30.0, 0.0, 0.0, 0.0])

    def test_list_valued_chrom_dict(self):
        """A chromDict whose values are plain Python lists (not ndarrays) also round-trips."""
        path = os.path.join(self.tmpdir, "list.bw")
        writeBigwig(path, chromDict={"chrL": [1.0, 2.0, 3.0]})
        self.assertEqual(self._readChroms(path), {"chrL": 3})
        np.testing.assert_allclose(self._readValues(path, "chrL", 0, 3), [1.0, 2.0, 3.0])


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
