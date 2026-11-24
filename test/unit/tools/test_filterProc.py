#!/usr/bin/env python3
"""Tests for ``src/tools/filterProc.py``, which strips TensorFlow log noise from tool output.

Made with an AI tool (Claude Code), 2026-11-12.

filterProc has no ``bin/`` entry; it is run as ``python src/tools/filterProc.py``. It works
either as a parent (``filterProc [--quiet] cmd args...``, relaying the command's stdout and
stderr) or as a pipe filter (``cat log | filterProc [--quiet]``). Lines matching its "bad"
list (TensorFlow/XLA start-up chatter) are always dropped; with ``--quiet`` BPReveal's own
DEBUG/INFO lines and Keras progress lines are dropped too; anything else (warnings,
tracebacks) always gets through.

The sample lines below are hand-written in the formats TensorFlow 2.20 / absl and BPReveal's
logUtils (``LEVEL : date time :file.py:line : message``) print. The parent-mode workflow runs
filterProc with a pseudo-terminal as stdin, the situation of an interactive shell; the child
command is a small python script that prints the sample lines.

Not tested here because they are bugs (reported 2026-11-12; held back until fixed):
parent mode crashes when stdin is /dev/null (as in batch jobs) and relays nothing when stdin
is an already-finished pipe; the exit status is always 0, whatever the command returned; a
last line without a newline is dropped; output still unread when the first of the child's two
pipes closes is dropped. The child here therefore ends its output with a newline and writes
its stderr lines well before it exits.

Run with::

    python -m unittest -v tools.test_filterProc   # from test/unit
    python -m unittest discover -s test/unit      # whole suite, from repo root
"""
import os
import pty
import shutil
import subprocess
import sys
import tempfile
import unittest

from bpreveal.tools import filterProc

import suiteSetup

_TOOL = os.path.join(suiteSetup.REPO_DIR, "src", "tools", "filterProc.py")
_TIMEOUT = 60

# TensorFlow start-up noise: dropped always.
_NOISE = [
    "W0000 00:00:1762963200.123456 3456789 gpu_timer.cc:114] Skipping the delay kernel, "
    "measurement accuracy will be reduced",
    "WARNING: All log messages before absl::InitializeLog() is called are written to STDERR",
    "I0000 00:00:1762963200.123456 3456789 service.cc:152] XLA service 0x7f12a4005f60 "
    "initialized for platform CUDA (this does not guarantee that XLA will be used). Devices:",
    "I0000 00:00:1762963200.123456 3456789 service.cc:160]   StreamExecutor device (0): "
    "NVIDIA GeForce RTX 3090 Ti, Compute Capability 8.6",
    "I0000 00:00:1762963200.123456 3456789 device_compiler.h:188] Compiled cluster using XLA!"
    "  This line is logged at most once for the lifetime of the process.",
    "I0000 00:00:1762963200.123456 3456789 cuda_executor.cc:1015] successful NUMA node read "
    "from SysFS had negative value (-1), but there must be at least one NUMA node, so "
    "returning NUMA node zero.",
]
# Routine progress: dropped only with --quiet.
_ROUTINE = [
    "INFO : 2026-11-12 12:00:00 :training.py:44 : Building loss functions.",
    "DEBUG : 2026-11-12 12:00:01 :generators.py:120 : Loaded 512 regions.",
    "Epoch 3: val_loss improved from 1203.03 to 1187.83, saving model to solo.keras",
    "Epoch 12: early stopping",
    "Epoch 7: ReduceLROnPlateau reducing learning rate to 0.0019999999.",
    "Total params: 123,456 (482.25 KB)",
    "Restoring model weights from the end of the best epoch: 9.",
]
# Always kept.
_IMPORTANT = [
    "WARNING : 2026-11-12 12:00:02 :utils.py:88 : Not using GPU, or TF already loaded.",
    "ERROR : 2026-11-12 12:00:03 :slurm.py:279 : Failed to satisfy jobs!",
    "Traceback (most recent call last):",
    "ValueError: could not broadcast input array from shape (5,) into shape (0,)",
]


class TestCheckLine(unittest.TestCase):
    """Writer.checkLine on single lines (as relayed: with their trailing newline)."""

    def test_line_classes(self) -> None:
        """Noise always dropped; routine lines dropped only when quiet; the rest kept."""
        loud, quiet = filterProc.Writer(False), filterProc.Writer(True)
        for line in _NOISE:
            with self.subTest(line=line[:40]):
                self.assertFalse(loud.checkLine(line + "\n"))
                self.assertFalse(quiet.checkLine(line + "\n"))
        for line in _ROUTINE:
            with self.subTest(line=line[:40]):
                self.assertTrue(loud.checkLine(line + "\n"))
                self.assertFalse(quiet.checkLine(line + "\n"))
        for line in _IMPORTANT:
            with self.subTest(line=line[:40]):
                self.assertTrue(loud.checkLine(line + "\n"))
                self.assertTrue(quiet.checkLine(line + "\n"))


class TestFilterProcWorkflow(unittest.TestCase):
    """filterProc as a parent process (pty stdin) and as a pipe filter."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.child = os.path.join(cls.tmpdir, "chatty.py")
        # The noise and one warning go to stderr (like TensorFlow), the rest to stdout.
        stderrLines = _NOISE + [_IMPORTANT[0]]
        stdoutLines = _ROUTINE + _IMPORTANT[1:]
        with open(cls.child, "w") as fp:
            fp.write("import sys\nimport time\n"
                     f"for line in {stderrLines!r}:\n    print(line, file=sys.stderr)\n"
                     "sys.stderr.flush()\ntime.sleep(0.3)\n"
                     f"for line in {stdoutLines!r}:\n    print(line)\n")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _parentMode(self, quiet: bool) -> list[str]:
        """Run ``filterProc [--quiet] python chatty.py`` with a pty as stdin."""
        master, slave = pty.openpty()
        try:
            proc = subprocess.run([sys.executable, _TOOL] + (["--quiet"] if quiet else [])
                                  + [sys.executable, self.child], stdin=slave,
                                  capture_output=True, text=True, timeout=_TIMEOUT,
                                  check=False)
        finally:
            os.close(slave)
            os.close(master)
        self.assertEqual(proc.stderr, "")
        return proc.stdout.splitlines()

    def test_parent_mode_drops_noise(self) -> None:
        """Without --quiet: everything except the TensorFlow noise, stdout order kept."""
        out = self._parentMode(False)
        self.assertEqual(sorted(out), sorted(_ROUTINE + _IMPORTANT))
        stdoutPart = [line for line in out if line != _IMPORTANT[0]]
        self.assertEqual(stdoutPart, _ROUTINE + _IMPORTANT[1:])

    def test_parent_mode_quiet(self) -> None:
        """With --quiet: only warnings, errors and tracebacks remain."""
        self.assertEqual(sorted(self._parentMode(True)), sorted(_IMPORTANT))

    def test_pipe_mode(self) -> None:
        """``cat log | filterProc --quiet``: the log is filtered line by line, in order."""
        log = "".join(line + "\n" for line in _NOISE[:3] + _ROUTINE[:2] + _IMPORTANT
                      + _NOISE[3:] + _ROUTINE[2:])
        for quiet, expected in ((True, _IMPORTANT), (False, _ROUTINE[:2] + _IMPORTANT
                                                     + _ROUTINE[2:])):
            with self.subTest(quiet=quiet):
                proc = subprocess.run([sys.executable, _TOOL] + (["--quiet"] if quiet else []),
                                      input=log, capture_output=True, text=True,
                                      timeout=_TIMEOUT, check=False)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stdout.splitlines(), expected)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
