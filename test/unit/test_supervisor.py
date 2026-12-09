#!/usr/bin/env python3
"""The Supervisor's warning about the process-wide multiprocessing start method.

BPReveal's own children always start with fork (``supervisor.py``), whatever the process-wide
start method is. A Supervisor warns once when that method was set to something else on
purpose, since the user's other processes then start differently from BPReveal's. It must not
warn when the method is only the platform default, which the first use of the default context
fixes (a ``multiprocessing.Pool()``, say): fork on Linux before Python 3.14, forkserver from
3.14 on.

The start method can be set only once per process, so each case runs in a fresh interpreter
(``python -c``). CPU only; a few seconds.

Run with::

    python -m unittest -v test_supervisor     # from test/unit
"""
import multiprocessing
import subprocess
import sys
import unittest

import suiteSetup

# Sets the start method as sys.argv[1] says, prints it, then makes a Supervisor.
_DRIVER = """
import multiprocessing
import sys
from bpreveal import logUtils
from bpreveal.internal.supervisor import Supervisor
logUtils.setVerbosity("WARNING")
if sys.argv[1] == "default":
    multiprocessing.get_context()  # Fixes the platform default, as a Pool() would.
else:
    multiprocessing.set_start_method(sys.argv[1])
print("method:", multiprocessing.get_start_method())
Supervisor("startMethodTest")
"""
_WARNING = "BPReveal always starts its own child processes with 'fork'"
_TIMEOUT = 120


def _run(case: str) -> subprocess.CompletedProcess:
    """Run the driver for one case; return the finished process (output as text)."""
    return subprocess.run([sys.executable, "-c", _DRIVER, case], capture_output=True,
                          text=True, check=True, timeout=_TIMEOUT)


class TestStartMethodWarning(unittest.TestCase):
    """When a new Supervisor warns about the start method, and when it doesn't."""

    def test_platform_default_does_not_warn(self) -> None:
        """The default context's method is nobody's choice (forkserver on 3.14 Linux)."""
        proc = _run("default")
        # Asking for the list doesn't fix this process's start method.
        default = multiprocessing.get_all_start_methods()[0]
        self.assertIn(f"method: {default}", proc.stdout)
        self.assertNotIn(_WARNING, proc.stderr)

    def test_fork_does_not_warn(self) -> None:
        """Fork is what BPReveal uses anyway."""
        proc = _run("fork")
        self.assertIn("method: fork", proc.stdout)
        self.assertNotIn(_WARNING, proc.stderr)

    def test_spawn_set_on_purpose_warns(self) -> None:
        """Spawn is neither fork nor the Linux default on any Python version."""
        proc = _run("spawn")
        self.assertIn("method: spawn", proc.stdout)
        self.assertIn(_WARNING, proc.stderr)
        self.assertIn("set to 'spawn'", proc.stderr)


load_tests = suiteSetup.subprocessLoadTests(tags=set())
