"""Fixture for test_suite_wiring: one test (or class) per kind of unittest outcome.

Made with an AI tool (Claude Code), 2026-11-10.

Not a real test module: most of these tests fail ON PURPOSE. ``test_suite_wiring`` runs this
module through :py:func:`suiteSetup.subprocessLoadTests` and checks that each outcome comes
back to the parent intact. Each message carries a unique marker string so the check can tell
that the child's traceback text, not just the outcome kind, was replayed.
"""
import unittest

import suiteSetup


class Outcomes(unittest.TestCase):
    """Every per-test outcome kind."""

    def test_pass(self) -> None:
        self.assertTrue(True)

    def test_fail(self) -> None:
        self.assertEqual(1, 2, "MARKER-FAIL")

    def test_error(self) -> None:
        raise RuntimeError("MARKER-ERROR")

    @unittest.skip("MARKER-SKIP-DECORATOR")
    def test_skip_decorator(self) -> None:
        pass

    def test_skip_raised(self) -> None:
        self.skipTest("MARKER-SKIP-RAISED")

    @unittest.expectedFailure
    def test_expected_failure(self) -> None:
        self.assertEqual(1, 2, "MARKER-XFAIL")

    @unittest.expectedFailure
    def test_unexpected_success(self) -> None:
        self.assertTrue(True)

    def test_subtests(self) -> None:
        """Three subTests: i=0 passes, i=1 fails, i=2 errors."""
        for i in range(3):
            with self.subTest(i=i):
                if i == 1:
                    self.fail("MARKER-SUBTEST-FAIL")
                if i == 2:
                    raise ValueError("MARKER-SUBTEST-ERROR")


class SetUpClassFails(unittest.TestCase):
    """setUpClass raises, so neither test runs."""

    @classmethod
    def setUpClass(cls) -> None:
        raise RuntimeError("MARKER-SETUPCLASS")

    def test_a(self) -> None:
        pass

    def test_b(self) -> None:
        pass


class SetUpClassSkips(unittest.TestCase):
    """setUpClass raises SkipTest, so the test is skipped."""

    @classmethod
    def setUpClass(cls) -> None:
        raise unittest.SkipTest("MARKER-CLASS-SKIP")

    def test_c(self) -> None:
        pass


class TearDownClassFails(unittest.TestCase):
    """The test passes, then tearDownClass raises (an error that belongs to no test)."""

    @classmethod
    def tearDownClass(cls) -> None:
        raise RuntimeError("MARKER-TEARDOWNCLASS")

    def test_d(self) -> None:
        pass


load_tests = suiteSetup.subprocessLoadTests(tags=set())
