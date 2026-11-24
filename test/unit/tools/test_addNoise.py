#!/usr/bin/env python3
"""Workflow tests for ``bin/addNoise`` (deprecated, to be removed in BPReveal 6.0).

Made with an AI tool (Claude Code), 2026-11-12.

addNoise reads a training hdf5 (as written by prepareTrainingData) and writes a new one with
randomly drawn, randomly perturbed copies of its regions. Only behaviour that is correct today
is pinned here:

- ``keep-original-data``: the input regions come first, unchanged, then the new samples.
- With no sequence mutation and no profile mutation (the identity), every new sample is an
  exact copy (sequence and all heads) of one input region.
- Sequence mutation (through the multiprocessing path, ``num-threads`` 2) yields valid one-hot
  sequences, each still recognisably one input region (>= 90% identical bases), with that
  region's profiles untouched.
- The output layout: same per-region shapes as the input, uint8 sequences, float32 heads.

Fixture: the first 150 regions of ``demoData/generatorTest/nonpeak_train.h5`` (real one-hot
sequences of width 3292 and four heads of 1200 x 2 integer counts), copied into a small file
in setUpClass. 150 is above the 128-row hdf5 chunk size that addNoise's writer needs.

Not tested here because they are bugs (reported 2026-11-12; held back until fixed): the
"add"/"subtract" profile mutations overwrite counts instead of adding/subtracting; "shift"
moves at most two positions and crashes on sparse profiles; the last input region is never
drawn; samples from the same region alias each other and accumulate mutations; sequence
mutations use the unseeded global numpy RNG. The exact number of mutated bases per sample is
therefore not asserted.

Run with::

    python -m unittest -v tools.test_addNoise   # from test/unit
    python -m unittest discover -s test/unit    # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np

import suiteSetup

_TRAIN_H5 = suiteSetup.demoDataPath("generatorTest", "nonpeak_train.h5")
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "addNoise")
_NUM_REGIONS = 150
_NUM_HEADS = 4
_TIMEOUT = 600


def _readH5(fname: str) -> dict[str, np.ndarray]:
    """Read the sequence and head datasets of a training hdf5."""
    with h5py.File(fname, "r") as fp:
        return {k: np.array(fp[k]) for k in fp.keys()}


class TestAddNoise(unittest.TestCase):
    """bin/addNoise on 150 real training regions."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.inputH5 = os.path.join(cls.tmpdir, "input.h5")
        with h5py.File(_TRAIN_H5, "r") as src, h5py.File(cls.inputH5, "w") as dst:
            for k in ["sequence"] + [f"head_{i}" for i in range(_NUM_HEADS)]:
                dst.create_dataset(k, data=np.array(src[k][:_NUM_REGIONS]),
                                   chunks=(128,) + src[k].shape[1:], compression="gzip")
        cls.inp = _readH5(cls.inputH5)
        cls.rowOfSeq = {s.tobytes(): i for i, s in enumerate(cls.inp["sequence"])}
        assert len(cls.rowOfSeq) == _NUM_REGIONS  # distinct sequences identify regions

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _run(self, name: str, **settings: object) -> dict[str, np.ndarray]:
        """Write a config (defaults: identity noise, one thread), run addNoise, read output."""
        config = {"input-h5": self.inputH5, "output-h5": os.path.join(self.tmpdir, name + ".h5"),
                  "keep-original-data": False, "sequence-fraction-mutated": 0.0,
                  "sequence-distribution-fraction": 0.0, "profile-mutation-types": [],
                  "num-threads": 1, "verbosity": "WARNING"}
        config.update(settings)
        configFname = os.path.join(self.tmpdir, name + ".json")
        with open(configFname, "w") as fp:
            json.dump(config, fp)
        proc = subprocess.run([sys.executable, _TOOL, configFname], capture_output=True,
                              text=True, check=False, timeout=_TIMEOUT)
        if proc.returncode != 0:
            raise AssertionError(f"addNoise exited {proc.returncode}\n{proc.stderr[-3000:]}")
        with h5py.File(config["output-h5"], "r") as fp:
            self.assertEqual(fp["sequence"].dtype, np.uint8)
            for i in range(_NUM_HEADS):
                self.assertEqual(fp[f"head_{i}"].dtype, np.float32)
        return _readH5(config["output-h5"])

    def test_keep_original_then_identity_copies(self) -> None:
        """keep-original + ratio 2 + no noise: 150 originals, then 150 exact region copies."""
        out = self._run("identity", **{"keep-original-data": True, "output-size-ratio": 2})
        self.assertEqual(out["sequence"].shape, (2 * _NUM_REGIONS,)
                         + self.inp["sequence"].shape[1:])
        for k, v in self.inp.items():
            self.assertEqual(out[k].shape[1:], v.shape[1:])
            np.testing.assert_array_equal(out[k][:_NUM_REGIONS], v, err_msg=k)
        for row in range(_NUM_REGIONS, 2 * _NUM_REGIONS):
            src = self.rowOfSeq.get(out["sequence"][row].tobytes())
            self.assertIsNotNone(src, f"row {row} is not a copy of an input region")
            for i in range(_NUM_HEADS):
                np.testing.assert_array_equal(out[f"head_{i}"][row],
                                              self.inp[f"head_{i}"][src])

    def test_sequence_mutation_with_two_workers(self) -> None:
        """1% base mutations: valid one-hot, mostly one region's sequence, profiles intact."""
        out = self._run("seqNoise", **{"num-output-samples": 130, "num-threads": 2,
                                       "sequence-fraction-mutated": 0.01,
                                       "sequence-distribution-fraction": 1.0})
        seqs = out["sequence"]
        self.assertEqual(seqs.shape, (130,) + self.inp["sequence"].shape[1:])
        self.assertTrue(np.all(seqs.sum(axis=2) == 1))  # still exactly one base per position
        inputBases = np.argmax(self.inp["sequence"], axis=2)    # (150, 3292)
        width = inputBases.shape[1]
        for row in range(len(seqs)):
            same = np.sum(np.argmax(seqs[row], axis=1)[None, :] == inputBases, axis=1)
            src = int(np.argmax(same))
            self.assertLess(same[src], width, f"row {row} was not mutated")
            self.assertGreaterEqual(same[src], 0.9 * width)
            for i in range(_NUM_HEADS):
                np.testing.assert_array_equal(out[f"head_{i}"][row],
                                              self.inp[f"head_{i}"][src])


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
