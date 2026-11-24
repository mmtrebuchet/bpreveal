#!/usr/bin/env python3
"""Tests for ``bin/lengthCalc``: model input length <-> output length for a BPNet architecture.

Made with an AI tool (Claude Code), 2026-11-12.

The reference is the receptive-field arithmetic of the real demo models, read without
TensorFlow from the ``config.json`` inside each ``.keras`` file: every 'valid' Conv1D on the
profile path shortens the sequence by ``(kernel_size - 1) * dilation_rate``. From the same
config the test reads the architecture (number of dilated layers, first and last kernel
widths) and the input length, and checks that lengthCalc, given that architecture, maps the
input length to (input - total shortening) and back. For the demo models that is 3092 <-> 1000.

Fixtures: ``demoData/models/solo_0.75.keras`` and ``joint_0.75_residual.keras`` (yeast MNase
models; 9 dilated layers, 25-wide first and profile convolutions). A hand-worked example covers
``--initial-convolution-widths`` with several layers, which no demo model has.

Not tested here because it is a bug (reported 2026-11-12; held back until fixed): with
neither ``--input-filter-width`` nor ``--initial-convolution-widths``, lengthCalc calls
``args.print_help()`` on the argparse Namespace and dies with AttributeError.

Run with::

    python -m unittest -v lengthCalc.test_lengthCalc   # from test/unit
    python -m unittest discover -s test/unit           # whole suite, from repo root
"""
import json
import os
import subprocess
import sys
import unittest
import zipfile

from bpreveal import lengthCalc

import suiteSetup

_MODELS = [suiteSetup.demoDataPath("models", "solo_0.75.keras"),
           suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")]
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "lengthCalc")
_TIMEOUT = 120


class _Architecture:
    """What the test reads from a .keras file's config.json."""

    def __init__(self, inputLength: int, shrink: int, numDilated: int, firstWidth: int,
                 lastWidth: int) -> None:
        self.inputLength = inputLength
        """Model input length (bases)."""
        self.shrink = shrink
        """Sum over Conv1D layers of (kernel_size - 1) * dilation_rate."""
        self.numDilated = numDilated
        """Number of Conv1D layers with dilation > 1."""
        self.firstWidth = firstWidth
        """Kernel width of the first Conv1D (the input filter)."""
        self.lastWidth = lastWidth
        """Kernel width of the last Conv1D (the profile filter)."""


def _readArchitecture(kerasFname: str) -> _Architecture:
    """Walk the top-level layers of a functional .keras model without loading TensorFlow."""
    with zipfile.ZipFile(kerasFname) as z:
        config = json.loads(z.read("config.json"))
    inputLength = None
    convs = []
    for layer in config["config"]["layers"]:
        lc = layer["config"]
        if layer["class_name"] == "InputLayer":
            inputLength = lc["batch_shape"][1]
        elif layer["class_name"] == "Conv1D":
            assert lc["padding"] == "valid"
            convs.append((lc["kernel_size"][0], lc["dilation_rate"][0]))
    assert inputLength is not None and len(convs) >= 3
    return _Architecture(inputLength, sum((k - 1) * d for k, d in convs),
                         sum(1 for _, d in convs if d > 1), convs[0][0], convs[-1][0])


def _lengthCalc(args: list[str]) -> subprocess.CompletedProcess:
    """Run ``bin/lengthCalc``; return the completed process (not checked)."""
    return subprocess.run([sys.executable, _TOOL] + args, capture_output=True, text=True,
                          check=False, timeout=_TIMEOUT)


class TestLengthCalc(unittest.TestCase):
    """lengthCalc against real model configs and hand-worked architectures."""

    def test_demo_models_round_trip(self) -> None:
        """Input length -> output length -> input length matches each model's conv stack."""
        for fname in _MODELS:
            with self.subTest(model=os.path.basename(fname)):
                arch = _readArchitecture(fname)
                expectedOut = arch.inputLength - arch.shrink
                self.assertEqual((arch.inputLength, expectedOut), (3092, 1000))
                common = ["--layers", str(arch.numDilated),
                          "--input-filter-width", str(arch.firstWidth),
                          "--output-filter-width", str(arch.lastWidth)]
                proc = _lengthCalc(["--input-length", str(arch.inputLength)] + common)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(int(proc.stdout.strip()), expectedOut)
                proc = _lengthCalc(["--output-length", str(expectedOut)] + common)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(int(proc.stdout.strip()), arch.inputLength)
                self.assertEqual(lengthCalc.getLengthDifference(
                    arch.numDilated, [arch.firstWidth], arch.lastWidth, False), arch.shrink)

    def test_several_initial_convolutions(self) -> None:
        """Three 7-wide input convs, 4 dilated layers (2, 4, 8, 16), 25-wide profile conv.

        Hand-worked shortening: 3 * 6 + 2 * (2 + 4 + 8 + 16) + 24 = 18 + 60 + 24 = 102.
        """
        proc = _lengthCalc(["--output-length", "500", "--layers", "4",
                            "--initial-convolution-widths", "7", "7", "7",
                            "--output-filter-width", "25"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(int(proc.stdout.strip()), 602)
        self.assertEqual(lengthCalc.getOutputLength(602, 4, [7, 7, 7], 25, False), 500)

    def test_verbose_reports_receptive_fields(self) -> None:
        """--verbose prints the receptive field after each stage; the last one is shrink+1."""
        proc = _lengthCalc(["--output-length", "1000", "--layers", "9",
                            "--input-filter-width", "25", "--output-filter-width", "25",
                            "--verbose"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = proc.stdout.strip().splitlines()
        self.assertEqual(lines, [
            "Convolutional layer, width 25, receptive field 25",
            "After dilated convolutions, receptive field 2069",  # 25 + 2044
            "After final convolution, receptive field 2093",     # PISA's receptive field
            "3092"])

    def test_invalid_inputs_fail(self) -> None:
        """Too short an input, an even kernel width, or no length at all exit nonzero."""
        common = ["--layers", "9", "--input-filter-width", "25", "--output-filter-width", "25"]
        proc = _lengthCalc(["--input-length", "2000"] + common)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(int(proc.stdout.strip()), -92)  # documented: prints the negative
        proc = _lengthCalc(["--output-length", "1000", "--layers", "9",
                            "--input-filter-width", "24", "--output-filter-width", "25"])
        self.assertNotEqual(proc.returncode, 0)
        proc = _lengthCalc(common)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Must provide one of --input-len or --output-len", proc.stderr)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
