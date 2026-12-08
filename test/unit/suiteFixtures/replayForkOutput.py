"""Fixture for test_suite_wiring: processes forked under -b print, then setUpClass fails.

Made with an AI tool (Claude Code, claude-opus-5-5), 2026-12-08.

Not a real test module. It mimics a BPReveal batcher that dies during ``setUpClass``: a forked
child prints markers to stdout and stderr. Then the parent prints its own marker and raises.
A second class forks from inside a passing test. Run through
:py:func:`suiteSetup.subprocessLoadTests` with ``-b``:

* every ``MARKER-FORKED-*`` line must reach the real stdout/stderr (the forked process's
  output is not captured by ``-b``);
* ``MARKER-PARENT-SETUP`` must not reach the real streams. It must be in the setUpClass error
  report, because ``-b`` still captures the test process's own output.
"""
import multiprocessing
import sys
import unittest

import suiteSetup


def _forkAndPrint(label: str) -> None:
    """Fork a child (like BPReveal's supervisor does) that prints one marker per stream."""
    def child() -> None:
        print(f"MARKER-FORKED-STDOUT-{label}")
        print(f"MARKER-FORKED-STDERR-{label}", file=sys.stderr)
    proc = multiprocessing.get_context("fork").Process(target=child)
    proc.start()
    proc.join()


class ForkThenFailInSetUpClass(unittest.TestCase):
    """setUpClass forks a printing child, then fails, like a dead batcher."""

    @classmethod
    def setUpClass(cls) -> None:
        _forkAndPrint("SETUPCLASS")
        print("MARKER-PARENT-SETUP", file=sys.stderr)
        raise RuntimeError("MARKER-SETUP-FAILED")

    def test_never_runs(self) -> None:
        self.fail("setUpClass should have failed")


class ForkInsideATest(unittest.TestCase):
    """A passing test whose forked child prints."""

    def test_fork_prints(self) -> None:
        _forkAndPrint("TEST")


load_tests = suiteSetup.subprocessLoadTests(tags=set())
