"""Fixture for test_suite_wiring: the child process dies in the middle of the module.

Made with an AI tool (Claude Code), 2026-11-10.

Not a real test module. ``test_2_crash`` kills its process with ``os._exit(3)``, the way a
segfault or an OOM kill would. Run in-process it would kill the whole test runner; through
:py:func:`suiteSetup.subprocessLoadTests` the parent must report test_1 as passed, and
test_2 and test_3 (which never produced a result) as errors naming exit code 3.
"""
import os
import unittest

import suiteSetup


class Crash(unittest.TestCase):
    """Tests run in name order: before, crash, after."""

    def test_1_before(self) -> None:
        self.assertTrue(True)

    def test_2_crash(self) -> None:
        os._exit(3)  # pylint: disable=protected-access

    def test_3_after(self) -> None:
        self.assertTrue(True)


load_tests = suiteSetup.subprocessLoadTests(tags=set())
