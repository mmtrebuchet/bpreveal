#!/usr/bin/env python3
"""Tests of the test suite's own plumbing (suiteSetup.py), not of BPReveal.

Made with an AI tool (Claude Code), 2026-11-10.

Two groups:

- ``TestWiring`` checks the conventions that keep the suite honest: every ``test*.py``
  module ends with the subprocess hook (otherwise its tests would run inside the runner
  process and could grab the GPU), every test directory is a package (otherwise discovery
  silently skips it), there is no ``__init__.py`` that would turn ``test/`` into a package
  shadowing the standard library's ``test``, and ``demoDataPath`` fails loudly. Since
  2026-11-24 (Claude Code, Opus 5.5) it also checks that every module declares tags that
  ``etc/runTests.py`` can read, and that bad declarations are rejected.
- ``TestReplay`` runs the deliberately misbehaving modules in ``suiteFixtures/`` through the
  hook and checks every outcome against a hand-written table: pass, fail, error, both kinds of
  skip, expected failure, unexpected success, failing subTests, setUpClass error and skip,
  tearDownClass error, ``-k`` filtering, and a child that dies mid-module. Since 2026-12-08
  (Claude Code, claude-opus-5-5) it also checks that under ``-b``, output from processes a test
  forks reaches the real streams (``replayForkOutput``).

Run with the rest of the suite (``python -m unittest discover -s test/unit``), or alone from
``test/unit`` with ``python -m unittest -v test_suite_wiring``.
"""
import fnmatch
import os
import re
import sys
import tempfile
import unittest

import suiteSetup

_FIXTURE = "suiteFixtures.replayOutcomes."
_CRASH = "suiteFixtures.replayCrash."
_FORK = "suiteFixtures.replayForkOutput."
_HOOK_RE = re.compile(r"^load_tests = suiteSetup\.subprocessLoadTests\(", re.MULTILINE)


def _testFiles() -> list[str]:
    """Every file under test/unit that discovery's default pattern (test*.py) would load."""
    found = []
    for dirpath, dirnames, filenames in os.walk(suiteSetup.SUITE_DIR):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        found.extend(os.path.join(dirpath, f) for f in filenames
                     if fnmatch.fnmatch(f, "test*.py"))
    return sorted(found)


def _runModule(moduleName: str, namePatterns: list[str] | None = None,
               buffer: bool = False) -> unittest.TestResult:
    """Load a whole module (which goes through its load_tests hook) and run it.

    :param moduleName: Dotted name relative to test/unit, e.g. "suiteFixtures.replayCrash".
    :param namePatterns: Optional ``-k`` style patterns for the loader.
    :param buffer: Capture output, as ``-b`` and etc/runTests.py do.
    :return: The plain TestResult the stand-ins reported to.
    """
    loader = unittest.TestLoader()
    loader.testNamePatterns = namePatterns
    suite = loader.loadTestsFromName(moduleName)
    result = unittest.TestResult()
    result.buffer = buffer
    suite.run(result)
    return result


def _byId(pairs: list[tuple[object, str]]) -> dict[str, str]:
    """Map a TestResult list of (test, text) pairs to {test id: text}."""
    return {test.id(): text for test, text in pairs}  # type: ignore[attr-defined]


class TestWiring(unittest.TestCase):
    """Conventions every module and directory in test/unit must follow."""

    def test_found_the_test_modules(self) -> None:
        """Sanity check for the walk below: it sees this file and some real test modules."""
        names = {os.path.relpath(f, suiteSetup.SUITE_DIR) for f in _testFiles()}
        self.assertIn("test_suite_wiring.py", names)
        self.assertIn(os.path.join("models", "test_model_predictions.py"), names)
        self.assertGreater(len(names), 20)

    def test_every_test_module_uses_the_subprocess_hook(self) -> None:
        """A module without the hook would run its tests inside the runner process."""
        for fname in _testFiles():
            with self.subTest(module=os.path.relpath(fname, suiteSetup.SUITE_DIR)):
                with open(fname, "r", encoding="utf-8") as fp:
                    self.assertRegex(fp.read(), _HOOK_RE, "missing: load_tests = "
                                     "suiteSetup.subprocessLoadTests(tags=...)")

    # Added 2026-11-24 with Claude Code (Opus 5.5), for etc/runTests.py's tag selection.
    def test_every_test_module_declares_readable_tags(self) -> None:
        """etc/runTests.py reads each module's tags from its source; all must be readable."""
        for fname in _testFiles():
            with self.subTest(module=os.path.relpath(fname, suiteSetup.SUITE_DIR)):
                self.assertLessEqual(suiteSetup.readDeclaredTags(fname),
                                     suiteSetup.KNOWN_TAGS.keys())

    def test_bad_tag_declarations_are_rejected(self) -> None:
        """Missing, non-literal and unknown tags fail with a message naming the problem."""
        hook = "load_tests = suiteSetup.subprocessLoadTests("
        cases = [(hook + ")", "has no tags="),
                 (hook + "tags=TAGS)", "literal"),
                 (hook + 'tags={"gpuu"})', "unknown test tag"),
                 (hook + 'tags="gpu")', "set of strings"),
                 ("x = 1", "no 'load_tests")]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test_bad.py")
            for source, message in cases:
                with self.subTest(source=source):
                    with open(path, "w", encoding="utf-8") as fp:
                        fp.write(source + "\n")
                    with self.assertRaisesRegex(ValueError, re.escape(message)):
                        suiteSetup.readDeclaredTags(path)
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(hook + "tags=set())\n")
            self.assertEqual(suiteSetup.readDeclaredTags(path), frozenset())
        # Checked at import too, for runs under plain unittest.
        with self.assertRaisesRegex(ValueError, "unknown test tag"):
            suiteSetup.subprocessLoadTests(tags={"bogus"})

    def test_every_test_directory_is_a_package(self) -> None:
        """Python 3.12 discovery silently skips directories without __init__.py."""
        for fname in _testFiles():
            directory = os.path.dirname(fname)
            while os.path.abspath(directory) != suiteSetup.SUITE_DIR:
                with self.subTest(directory=os.path.relpath(directory, suiteSetup.SUITE_DIR)):
                    self.assertTrue(os.path.exists(os.path.join(directory, "__init__.py")))
                directory = os.path.dirname(directory)

    def test_test_and_unit_are_not_packages(self) -> None:
        """A test/__init__.py would make test/ shadow the standard library's ``test``."""
        self.assertFalse(os.path.exists(os.path.join(suiteSetup.SUITE_DIR, "__init__.py")))
        self.assertFalse(os.path.exists(
            os.path.join(os.path.dirname(suiteSetup.SUITE_DIR), "__init__.py")))

    def test_demo_data_path_resolves_existing_files(self) -> None:
        path = suiteSetup.demoDataPath("sacCer3.fa")
        self.assertTrue(os.path.isabs(path))
        self.assertEqual(path, os.path.join(suiteSetup.REPO_DIR, "demoData", "sacCer3.fa"))

    def test_demo_data_path_fails_loudly(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Extract the BPReveal demoData tarball"):
            suiteSetup.demoDataPath("noSuchFile.h5")


class TestReplay(unittest.TestCase):
    """Outcomes recorded in the child must reach the parent's result unchanged."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = _runModule("suiteFixtures.replayOutcomes")
        cls.failures = _byId(cls.result.failures)
        cls.errors = _byId(cls.result.errors)
        cls.skipped = _byId(cls.result.skipped)

    def test_every_selected_test_is_reported_once(self) -> None:
        # 8 in Outcomes + 2 + 1 + 1. Holder reports (tearDownClass) don't count as tests run.
        self.assertEqual(self.result.testsRun, 12)

    def test_failure(self) -> None:
        self.assertEqual(set(self.failures), {_FIXTURE + "Outcomes.test_fail"})
        text = self.failures[_FIXTURE + "Outcomes.test_fail"]
        self.assertIn("MARKER-FAIL", text)
        self.assertIn("SubprocessTestFailure", text)
        # The child's own traceback, including the failing line, is in the message.
        self.assertIn("self.assertEqual(1, 2, \"MARKER-FAIL\")", text)

    def test_errors(self) -> None:
        expected = {
            _FIXTURE + "Outcomes.test_error": ["MARKER-ERROR", "RuntimeError"],
            # One failing and one erroring subTest fold into a single ERROR.
            _FIXTURE + "Outcomes.test_subtests": ["MARKER-SUBTEST-FAIL", "(i=1)",
                                                  "MARKER-SUBTEST-ERROR", "(i=2)"],
            _FIXTURE + "SetUpClassFails.test_a": ["MARKER-SETUPCLASS", "setup failed"],
            _FIXTURE + "SetUpClassFails.test_b": ["MARKER-SETUPCLASS"],
            "tearDownClass (" + _FIXTURE + "TearDownClassFails) [in subprocess]":
                ["MARKER-TEARDOWNCLASS"],
        }
        self.assertEqual(set(self.errors), set(expected))
        for testId, markers in expected.items():
            for marker in markers:
                with self.subTest(test=testId, marker=marker):
                    self.assertIn(marker, self.errors[testId])
        self.assertNotIn("(i=0)", self.errors[_FIXTURE + "Outcomes.test_subtests"])

    def test_skips(self) -> None:
        self.assertEqual(self.skipped, {
            _FIXTURE + "Outcomes.test_skip_decorator": "MARKER-SKIP-DECORATOR",
            _FIXTURE + "Outcomes.test_skip_raised": "MARKER-SKIP-RAISED",
            _FIXTURE + "SetUpClassSkips.test_c": "MARKER-CLASS-SKIP",
        })

    def test_expected_failure_and_unexpected_success(self) -> None:
        xfail = _byId(self.result.expectedFailures)
        self.assertEqual(set(xfail), {_FIXTURE + "Outcomes.test_expected_failure"})
        self.assertIn("MARKER-XFAIL", xfail[_FIXTURE + "Outcomes.test_expected_failure"])
        self.assertEqual([t.id() for t in self.result.unexpectedSuccesses],
                         [_FIXTURE + "Outcomes.test_unexpected_success"])

    def test_passing_tests_are_not_in_any_problem_list(self) -> None:
        problems = (set(self.failures) | set(self.errors) | set(self.skipped)
                    | set(_byId(self.result.expectedFailures))
                    | {t.id() for t in self.result.unexpectedSuccesses})
        for testId in (_FIXTURE + "Outcomes.test_pass", _FIXTURE + "TearDownClassFails.test_d"):
            self.assertNotIn(testId, problems)

    def test_name_filter_reaches_the_child(self) -> None:
        """With -k selecting one passing test, nothing else runs (no errors, no teardown)."""
        result = _runModule("suiteFixtures.replayOutcomes", ["*test_pass"])
        self.assertEqual(result.testsRun, 1)
        self.assertTrue(result.wasSuccessful(), result.errors + result.failures)

    def test_child_crash_is_reported(self) -> None:
        result = _runModule("suiteFixtures.replayCrash")
        errors = _byId(result.errors)
        self.assertEqual(result.testsRun, 3)
        self.assertEqual(result.failures, [])
        self.assertEqual(set(errors), {_CRASH + "Crash.test_2_crash",
                                       _CRASH + "Crash.test_3_after",
                                       "suiteFixtures.replayCrash [subprocess exit]"})
        for testId, text in errors.items():
            with self.subTest(test=testId):
                self.assertIn("exit code 3", text)

    # Added 2026-11-24 with Claude Code (Opus 5.5).
    def test_buffered_runs_report_problems_outside_tests(self) -> None:
        """Under -b, a crashed child and a tearDownClass error are reported, not raised.

        TestResult reads its output-capture buffer when it formats an error. Reporting a
        problem that belongs to no test (outside startTest/stopTest) used to raise
        AttributeError there and stop the run; etc/runTests.py, which always buffers, found it.
        """
        crash = _byId(_runModule("suiteFixtures.replayCrash", buffer=True).errors)
        self.assertIn("exit code 3", crash["suiteFixtures.replayCrash [subprocess exit]"])
        outcomes = _byId(_runModule("suiteFixtures.replayOutcomes", buffer=True).errors)
        self.assertTrue([tid for tid in outcomes if tid.startswith("tearDownClass")
                         and tid.endswith("[in subprocess]")], sorted(outcomes))

    # Added 2026-12-08 with Claude Code (claude-opus-5-5).
    def test_forked_processes_print_past_the_buffer(self) -> None:
        """Under -b, what a forked process prints reaches the real streams, not a lost copy.

        On 2026-12-08 a BPReveal batcher died during ``test_ism_backend``'s setUpClass under
        etc/runTests.py, and its traceback was nowhere: it went into the forked copy of -b's
        StringIO. The test process's own output must still be captured (it is in the error
        report and not on the real streams). The module's real stdout and stderr (fds 1 and
        2, which the module subprocess inherits) are redirected to a file here to see what
        got past the capture.
        """
        with tempfile.TemporaryFile() as capture:
            for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
                if stream is not None:
                    stream.flush()
            savedFds = (os.dup(1), os.dup(2))
            try:
                os.dup2(capture.fileno(), 1)
                os.dup2(capture.fileno(), 2)
                result = _runModule("suiteFixtures.replayForkOutput", buffer=True)
            finally:
                os.dup2(savedFds[0], 1)
                os.dup2(savedFds[1], 2)
                os.close(savedFds[0])
                os.close(savedFds[1])
            capture.seek(0)
            realOutput = capture.read().decode("utf-8", errors="replace")
        for label in ("SETUPCLASS", "TEST"):
            for stream in ("STDOUT", "STDERR"):
                with self.subTest(label=label, stream=stream):
                    self.assertIn(f"MARKER-FORKED-{stream}-{label}", realOutput)
        # The parent's own line was captured, not printed as it happened. It reaches the real
        # stream only in the "Stderr:" block that -b prints for an errored test.
        self.assertEqual(realOutput.count("MARKER-PARENT-SETUP"),
                         realOutput.count("Stderr:\nMARKER-PARENT-SETUP"), realOutput)
        errors = _byId(result.errors)
        setupError = errors[_FORK + "ForkThenFailInSetUpClass.test_never_runs"]
        self.assertIn("MARKER-SETUP-FAILED", setupError)
        self.assertIn("MARKER-PARENT-SETUP", setupError)
        self.assertEqual(set(errors), {_FORK + "ForkThenFailInSetUpClass.test_never_runs"})
        self.assertEqual(result.failures, [])


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
