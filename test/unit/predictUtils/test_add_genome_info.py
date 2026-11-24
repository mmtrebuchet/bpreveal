#!/usr/bin/env python3
"""Check bpreveal.internal.predictUtils.addGenomeInfo picks the right dtypes and writes metadata.

Made with an AI tool (Claude Code).

addGenomeInfo writes ``chrom_names`` and ``chrom_sizes`` datasets into an HDF5 and returns the
integer dtypes to use for ``coords_chrom`` and ``coords_start``/``coords_end``, plus a
name->index map. The chrom-index dtype widens from uint8 to uint16 once there are more than 127
references (deliberately below the uint8 max of 255, so a downstream ``.astype(int8)`` can't
overflow), and a genome with too many references (>= 65535) is rejected outright.

Synthetic genomes are built on the fly; the number of references is what matters, so the
sequences themselves are tiny.

Run with::

    python -m unittest -v predictUtils.test_add_genome_info  # from test/unit
    python -m unittest discover -s test/unit                 # whole suite, from repo root
"""
import os
import shutil
import tempfile
import unittest

import h5py
import numpy as np
import pysam

from bpreveal.internal.predictUtils import addGenomeInfo

import suiteSetup


def _asStr(value) -> str:
    """h5py may hand back bytes or str for a utf-8 string dataset; normalize to str."""
    return value.decode() if isinstance(value, bytes) else value


class _GenomeFixtureMixin:
    """Builds temporary fasta genomes and runs addGenomeInfo on them."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _makeGenome(self, sequences):
        """Write a fasta from a list of (name, sequence) and return an opened FastaFile."""
        path = os.path.join(self.tmpdir, "genome.fa")
        with open(path, "w") as fp:
            for name, seq in sequences:
                fp.write(f">{name}\n{seq}\n")
        pysam.faidx(path)
        return pysam.FastaFile(path)

    def _runOn(self, sequences):
        """Run addGenomeInfo on a genome built from `sequences`; return (dtypes, h5, genome)."""
        genome = self._makeGenome(sequences)
        self.addCleanup(genome.close)
        h5path = os.path.join(self.tmpdir, "out.h5")
        h5 = h5py.File(h5path, "w")
        self.addCleanup(h5.close)
        chromDtype, chromPosDtype, chromNameToIndex = addGenomeInfo(h5, genome)
        return chromDtype, chromPosDtype, chromNameToIndex, h5


class TestChromDtypeBoundary(_GenomeFixtureMixin, unittest.TestCase):
    """The chrom-index dtype widens from uint8 to uint16 above 127 references."""

    def test_127_references_is_uint8(self):
        """Exactly 127 references still fits in uint8."""
        seqs = [(f"chr{i}", "ACGT") for i in range(127)]
        chromDtype, chromPosDtype, _, _ = self._runOn(seqs)
        self.assertIs(chromDtype, np.uint8)
        self.assertIs(chromPosDtype, np.uint32)

    def test_128_references_is_uint16(self):
        """128 references crosses the boundary to uint16 (staying clear of a signed-int8 flip)."""
        seqs = [(f"chr{i}", "ACGT") for i in range(128)]
        chromDtype, _, _, _ = self._runOn(seqs)
        self.assertIs(chromDtype, np.uint16)

    def test_too_many_references_raises(self):
        """A genome with 65535+ references is rejected (the current format can't store it)."""
        seqs = [(f"chr{i}", "A") for i in range(65535)]
        with self.assertRaises(AssertionError):
            self._runOn(seqs)

    # NOTE: the uint64 chromPosDtype path (a chromosome longer than 2**31-1) is not exercised
    # here; a 2.1 Gb+ sequence exceeds this stage's synthetic-fixture size budget.


class TestGenomeMetadata(_GenomeFixtureMixin, unittest.TestCase):
    """The chrom_names / chrom_sizes datasets and the name->index map are written correctly."""

    def test_names_sizes_and_index(self):
        """chrom_names, chrom_sizes and chromNameToIndex reflect the genome, in order."""
        seqs = [("chrA", "A" * 10), ("chrB", "C" * 20), ("chrC", "G" * 30)]
        _, _, chromNameToIndex, h5 = self._runOn(seqs)

        names = [_asStr(x) for x in h5["chrom_names"][:]]
        self.assertEqual(names, ["chrA", "chrB", "chrC"])
        self.assertEqual(list(h5["chrom_sizes"][:]), [10, 20, 30])
        self.assertEqual(chromNameToIndex, {"chrA": 0, "chrB": 1, "chrC": 2})

    def test_index_is_inverse_of_chrom_names(self):
        """chromNameToIndex is exactly the inverse of the chrom_names dataset."""
        seqs = [(f"chr{i}", "ACGTAC") for i in range(10)]
        _, _, chromNameToIndex, h5 = self._runOn(seqs)
        for i, rawName in enumerate(h5["chrom_names"][:]):
            self.assertEqual(chromNameToIndex[_asStr(rawName)], i)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
