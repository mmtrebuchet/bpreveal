#!/usr/bin/env python3
"""Tests for ``bin/lossWeights``, which reads a training history and suggests a counts weight.

Made with an AI tool (Claude Code), 2026-11-12.

The fixture is a hand-written history json (synthetic numbers, so the expected ratios can be
worked by hand). Its key names are copied from a real BPReveal 5.3 ``trainSoloModel`` history
(``solo_logcounts_<head>_loss``, ``val_solo_profile_<head>_loss``, ...), including the keys
the tool must ignore: ``loss``, ``*_reweightable_mse``, ``*_multinomial_nll``,
``learning_rate``, and the dict-valued ``counts-loss-weight`` and ``config``. Two heads, one
with an underscore in its name, and three epochs (only the last one counts).

The run is described as having used a fixed counts-loss-weight of 1, so that the suggested
weight ``target / (C/P)_val`` is right whether or not the logged counts loss includes the
weight. With any other weight it is not: since the counts weight moved inside the loss
(``losses.weightedMse``), the logged counts loss is already weighted, so ``newWeight`` is the
factor to multiply the old weight by, and ``--prev-weight`` double-counts it. That is a bug
(reported 2026-11-12; held back until fixed) and is deliberately not exercised here.

Run with::

    python -m unittest -v tools.test_lossWeights   # from test/unit
    python -m unittest discover -s test/unit       # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from bpreveal.tools import lossWeights

import suiteSetup

_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "lossWeights")
_TIMEOUT = 120

# Last-epoch losses: mnase C/P = 50/1000 (train), 72/1200 = 0.06 (val);
# pho4_pos C/P = 3/300 (train), 4/200 = 0.02 (val).
_HISTORY = {
    "loss": [5000.0, 2000.0, 1700.0],
    "solo_logcounts_mnase_loss": [400.0, 80.0, 50.0],
    "solo_logcounts_mnase_reweightable_mse": [390.0, 79.0, 49.0],
    "solo_logcounts_pho4_pos_loss": [30.0, 9.0, 3.0],
    "solo_logcounts_pho4_pos_reweightable_mse": [29.0, 8.0, 2.0],
    "solo_profile_mnase_loss": [3000.0, 1500.0, 1000.0],
    "solo_profile_mnase_multinomial_nll": [3000.0, 1500.0, 1000.0],
    "solo_profile_pho4_pos_loss": [900.0, 500.0, 300.0],
    "solo_profile_pho4_pos_multinomial_nll": [900.0, 500.0, 300.0],
    "val_loss": [5100.0, 2100.0, 1500.0],
    "val_solo_logcounts_mnase_loss": [500.0, 90.0, 72.0],
    "val_solo_logcounts_pho4_pos_loss": [40.0, 10.0, 4.0],
    "val_solo_profile_mnase_loss": [3100.0, 1600.0, 1200.0],
    "val_solo_profile_pho4_pos_loss": [950.0, 400.0, 200.0],
    "learning_rate": [0.004, 0.004, 0.004],
    "counts-loss-weight": {"mnase": [1.0, 1.0, 1.0], "pho4_pos": [1.0, 1.0, 1.0]},
    "config": {"settings": {"output-prefix": "unused"}, "heads": []},
}


class TestLossWeights(unittest.TestCase):
    """Parsing a 5.3-format history and the ratios / suggested weights printed."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.historyFname = os.path.join(cls.tmpdir, "solo.history.json")
        with open(cls.historyFname, "w") as fp:
            json.dump(_HISTORY, fp)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _run(self, extra: list[str]) -> list[list[str]]:
        """Run bin/lossWeights; return the printed table as rows of whitespace-split fields."""
        proc = subprocess.run([sys.executable, _TOOL, "--json", self.historyFname] + extra,
                              capture_output=True, text=True, check=True, timeout=_TIMEOUT)
        return [line.split() for line in proc.stdout.splitlines() if line.strip()]

    def test_load_losses_takes_the_last_epoch_per_head(self) -> None:
        """loadLosses picks the four *_loss series of each head and their final values."""
        self.assertEqual(lossWeights.loadLosses(_HISTORY), {
            "mnase": {"countsTrain": 50.0, "profileTrain": 1000.0,
                      "countsVal": 72.0, "profileVal": 1200.0},
            "pho4_pos": {"countsTrain": 3.0, "profileTrain": 300.0,
                         "countsVal": 4.0, "profileVal": 200.0}})

    def test_ratios_without_target(self) -> None:
        """Default: a C/Ptrain, C/Pval, name table, one row per head."""
        table = self._run([])
        self.assertEqual(table[0], ["C/Ptrain", "C/Pval", "name"])
        rows = {r[2]: (float(r[0]), float(r[1])) for r in table[1:]}
        self.assertEqual(set(rows), {"mnase", "pho4_pos"})
        self.assertAlmostEqual(rows["mnase"][0], 0.05, places=6)
        self.assertAlmostEqual(rows["mnase"][1], 0.06, places=6)
        self.assertAlmostEqual(rows["pho4_pos"][0], 0.01, places=6)
        self.assertAlmostEqual(rows["pho4_pos"][1], 0.02, places=6)

    def test_suggested_weight_reaches_the_target_ratio(self) -> None:
        """--target-ratio 0.12 after training with weight 1: new weight = 0.12 / (C/P)_val.

        Hand-worked: mnase 0.12 / 0.06 = 2, pho4_pos 0.12 / 0.02 = 6. Retraining with these
        weights would scale each head's validation counts loss to 0.12 of its profile loss.
        """
        table = self._run(["--target-ratio", "0.12"])
        self.assertEqual(table[0], ["C/Ptrain", "C/Pval", "newWeight", "name"])
        rows = {r[3]: [float(x) for x in r[:3]] for r in table[1:]}
        self.assertAlmostEqual(rows["mnase"][2], 2.0, places=5)
        self.assertAlmostEqual(rows["pho4_pos"][2], 6.0, places=5)
        for head, (_, cpVal, newWeight) in rows.items():
            with self.subTest(head=head):
                self.assertAlmostEqual(cpVal * newWeight, 0.12, places=5)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
