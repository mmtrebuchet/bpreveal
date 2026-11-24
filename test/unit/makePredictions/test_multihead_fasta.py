#!/usr/bin/env python3
"""makePredictions on a four-head model from a fasta: every head lands in the right dataset.

Made with an AI tool (Claude Code), 2026-11-12.

Every makePredictions run elsewhere in the suite uses a single-head model. The prediction h5
stores head *i* as ``head_i/logits`` (model output *i*) and ``head_i/logcounts`` (output
``numHeads + i``). That ordering crosses ``ThreadedBatchPredictor`` and ``H5Writer``, and a
mix-up between heads would be silent. Here the manuscript's four-head oskn ChIP-nexus model
(``demoData/models/oskn_combined.model``, pre-5.0 format, heads Oct4/Sox2/Klf4/Nanog, input
3092, output 1000, two strands each) predicts from a fasta through ``bin/makePredictions``.
Each dataset is compared with the same model's own ``predict`` output, run in-process
afterwards.

As a negative control, the four heads' predictions differ from one another by far more than the
tolerance, so a swap would be caught. Fasta-mode files must hold the fasta headers as
``descriptions`` and no coordinate datasets.

Fixture caveat: the model was trained on mm10, which is not in demoData. The sequences are
yeast (sacCer3 chrIV windows). That is fine for an ordering/plumbing test, but it says nothing
about Oct4/Sox2/Klf4/Nanog biology.

Tolerance: the suite's ``atol=2e-2, rtol=1e-3`` (old-format models moved up to 5.7e-3 under
TF32; see ``models/test_model_predictions.py``).
Cost: about 40 s (two loads of a tf_keras model).

Run with::

    python -m unittest -v makePredictions.test_multihead_fasta  # from test/unit
    python -m unittest discover -s test/unit                    # whole suite, from repo root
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
import pysam

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_MODEL = suiteSetup.demoDataPath("models", "oskn_combined.model")
_IN_LEN, _OUT_LEN, _NUM_HEADS = 3092, 1000, 4
_NUM_SEQS = 6


class TestMultiheadFastaPredictions(unittest.TestCase):
    """head_i datasets == model outputs i and numHeads + i."""

    @classmethod
    def setUpClass(cls):
        """Write a fasta, run makePredictions, then predict in-process."""
        cls.tmpdir = tempfile.mkdtemp()
        with pysam.FastaFile(_GENOME) as genome:
            cls.records = [(f"chrIV_{s}", genome.fetch("chrIV", s, s + _IN_LEN).upper())
                           for s in range(200000, 200000 + 7000 * _NUM_SEQS, 7000)]
        fasta = os.path.join(cls.tmpdir, "seqs.fa")
        with open(fasta, "w") as fp:
            fp.writelines(f">{name}\n{seq}\n" for name, seq in cls.records)
        cls.predH5 = os.path.join(cls.tmpdir, "preds.h5")
        config = os.path.join(cls.tmpdir, "predict.json")
        with open(config, "w") as fp:
            json.dump({"fasta-file": fasta, "verbosity": "WARNING",
                       "settings": {"output-h5": cls.predH5, "batch-size": 4,
                                    "heads": _NUM_HEADS,
                                    "architecture": {"model-file": _MODEL,
                                                     "input-length": _IN_LEN,
                                                     "output-length": _OUT_LEN}}}, fp)
        proc = subprocess.run([sys.executable, os.path.join(_BIN, "makePredictions"), config],
                              capture_output=True, text=True, check=False, timeout=900)
        if proc.returncode != 0:
            raise AssertionError(f"makePredictions exited {proc.returncode}\n"
                                 f"{proc.stderr[-3000:]}")
        from bpreveal import utils   # noqa: PLC0415
        utils.setMemoryGrowth()
        model = utils.loadModel(_MODEL)
        oneHot = np.array([utils.oneHotEncode(s) for _, s in cls.records], dtype=np.float32)
        cls.direct = [np.array(x) for x in model.predict(oneHot, verbose=0)]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_layout_of_a_fasta_mode_file(self):
        """head_0..head_3 with (N, 1000, 2) logits and (N,) logcounts; fasta headers as
        descriptions; no coordinate datasets."""
        with h5py.File(self.predH5, "r") as fp:
            for i in range(_NUM_HEADS):
                with self.subTest(head=i):
                    self.assertEqual(fp[f"head_{i}"]["logits"].shape, (_NUM_SEQS, _OUT_LEN, 2))
                    self.assertEqual(np.ravel(fp[f"head_{i}"]["logcounts"]).shape,
                                     (_NUM_SEQS,))
            self.assertNotIn(f"head_{_NUM_HEADS}", fp)
            self.assertEqual(list(fp["descriptions"].asstr()[()]),
                             [name for name, _ in self.records])
            for dset in ("coords_chrom", "coords_start", "coords_end", "chrom_names"):
                self.assertNotIn(dset, fp)

    def test_each_head_holds_its_own_outputs(self):
        """head_i/logits == output i and head_i/logcounts == output 4 + i."""
        with h5py.File(self.predH5, "r") as fp:
            for i in range(_NUM_HEADS):
                with self.subTest(head=i):
                    np.testing.assert_allclose(fp[f"head_{i}"]["logits"][()], self.direct[i],
                                               atol=2e-2, rtol=1e-3)
                    np.testing.assert_allclose(np.ravel(fp[f"head_{i}"]["logcounts"][()]),
                                               np.ravel(self.direct[_NUM_HEADS + i]),
                                               atol=2e-2, rtol=1e-3)

    def test_heads_are_distinguishable(self):
        """Negative control: any two heads differ by much more than the tolerance, so the
        previous test would catch a swap."""
        for i in range(_NUM_HEADS):
            for j in range(i + 1, _NUM_HEADS):
                with self.subTest(heads=(i, j)):
                    self.assertGreater(np.max(np.abs(self.direct[i] - self.direct[j])), 0.5)
                    self.assertGreater(np.max(np.abs(self.direct[_NUM_HEADS + i]
                                                     - self.direct[_NUM_HEADS + j])), 0.1)


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
