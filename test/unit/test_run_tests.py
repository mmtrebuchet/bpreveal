#!/usr/bin/env python3
"""Tests of ``etc/runTests.py``, the suite's command-line runner (not of BPReveal).

Made with an AI tool (Claude Code, Opus 5.5), 2026-11-24.

Two groups:

- ``TestRunnerEndToEnd`` runs the real script as a subprocess on a small fixture suite, which
  ``setUpClass`` writes into a temporary directory. The fixture holds a copy of the real
  ``suiteSetup.py`` and five tagged modules, with a known failure and error at known lines. Its
  tests check:
  - how flags combine (selectors add, ``--no-gpu`` removes);
  - name resolution and its error messages;
  - fast-first ordering, and the screen/log split;
  - ``--verbose`` locations, ``failed.txt`` and ``--failed``, ``-x``, ``-k`` and ``--plots``;
  - the environment the tests see (``CUDA_VISIBLE_DEVICES``, ``BPREVEAL_TEST_FIGURE_DIR``);
  - the run directory and exit codes.

  A fixture is needed because the real suite has no deliberately failing tests. The script
  never runs the real suite here, and writes only inside the temporary directory.
- ``TestRunnerBrokenModules`` does the same with a module that fails at import and one whose
  subprocess crashes: both must be reported, and the run must go on.
- ``TestSummarizeFailure`` and ``TestRerunName`` check the two text-parsing helpers on report
  texts in the exact format the suite produces. The bias-workflow and bigwig ones are copied
  from a real run at 3be9c14. The expected locations were read off those texts by hand.

Run with::

    python -m unittest -v test_run_tests      # from test/unit
    etc/runTests.py test_run_tests            # with the runner itself
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import matplotlib.image

import suiteSetup

_RUNNER = os.path.join(suiteSetup.REPO_DIR, "etc", "runTests.py")


def _importRunner():  # noqa: ANN202
    """Import etc/runTests.py as a module (it is a script, not on sys.path)."""
    spec = importlib.util.spec_from_file_location("runTests", _RUNNER)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# --- The fixture suite ---------------------------------------------------------------------
# name -> source. Every module ends with the hook line, like the real suite.

_HEADER = ('"""Fixture module for test_run_tests.py. Made with an AI tool (Claude Code, '
           'Opus 5.5), 2026-11-24."""\n')

_FIXTURE = {
    # Fast, no tags. test_env reports the environment its subprocess saw; test_noise writes
    # to the file descriptors directly, as TensorFlow and bin/ tools do.
    "test_alpha.py": _HEADER + '''import json
import os
import unittest

import suiteSetup


class TestAlpha(unittest.TestCase):
    def test_env(self):
        with open(os.environ["RUNTESTS_FIXTURE_REPORT"], "w") as fp:
            json.dump({"cuda": os.environ.get("CUDA_VISIBLE_DEVICES"),
                       "figures": os.environ.get("BPREVEAL_TEST_FIGURE_DIR")}, fp)

    def test_noise(self):
        print("STDOUT-FROM-ALPHA")
        os.write(2, b"NOISE-FROM-ALPHA\\n")


load_tests = suiteSetup.subprocessLoadTests(tags=set())
''',
    # Slow: one failure, one error (raised outside the suite, in json), one pass.
    "test_beta.py": _HEADER + '''import json
import unittest

import suiteSetup


class TestBeta(unittest.TestCase):
    def test_fails(self):
        self.assertEqual(1, 2)  # LINE-FAILS

    def test_errors(self):
        json.loads("{")  # LINE-ERRORS

    def test_passes(self):
        pass


load_tests = suiteSetup.subprocessLoadTests(tags={"slow"})
''',
    "test_delta.py": _HEADER + '''import unittest

import suiteSetup


class TestDelta(unittest.TestCase):
    def test_ok(self):
        pass


load_tests = suiteSetup.subprocessLoadTests(tags={"schema"})
''',
    "test_epsilon.py": _HEADER + '''import unittest

import suiteSetup


class TestEpsilon(unittest.TestCase):
    def test_ok(self):
        pass


load_tests = suiteSetup.subprocessLoadTests(tags={"slow"})
''',
    "gpuThings/__init__.py": "",
    # Tagged gpu (it doesn't really use one), plots and slow. Keeps a 50 x 50 figure.
    "gpuThings/test_gamma.py": _HEADER + '''import os
import tempfile
import unittest

import matplotlib.image
import numpy as np

import suiteSetup


class TestGamma(unittest.TestCase):
    def test_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = os.path.join(tmp, "g.png")
            matplotlib.image.imsave(png, np.linspace(0, 1, 2500).reshape(50, 50))
            suiteSetup.keepFigureForReview(png, "gammaFigure", "gpuThings/test_gamma.py")


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "plots", "slow"})
''',
}

_ALL_MODULES = ("test_alpha", "test_beta", "test_delta", "test_epsilon", "gpuThings.test_gamma")
_RUN_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_([0-9a-f]+|nogit)(-dirty)?(_\d+)?$")


def _lineOf(fixture: dict[str, str], fname: str, marker: str) -> int:
    """1-based line number of the line containing ``marker`` in a fixture file (found
    independently of the runner)."""
    lines = fixture[fname].split("\n")
    return next(i + 1 for i, ln in enumerate(lines) if marker in ln)


class TestRunnerEndToEnd(unittest.TestCase):
    """The real script on the fixture suite."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.mkdtemp(prefix="bprevealRunTests-")
        cls.suite = os.path.join(cls.tmp, "suite")
        cls.out = os.path.join(cls.tmp, "out")
        os.makedirs(os.path.join(cls.suite, "gpuThings"))
        shutil.copy(os.path.join(suiteSetup.SUITE_DIR, "suiteSetup.py"), cls.suite)
        for name, text in _FIXTURE.items():
            with open(os.path.join(cls.suite, name), "w", encoding="utf-8") as fp:
                fp.write(text)
        cls.report = os.path.join(cls.tmp, "envReport.json")

        # The runs whose results several tests inspect, in order (--failed reads the run
        # before it). Each one's env report is read straight after it.
        cls.full = cls.run_("--all", "--no-gpu", "-v")
        cls.fullEnv = cls.readReport()
        cls.fullRunDir = os.path.realpath(os.path.join(cls.out, "latest"))
        cls.rerun = cls.run_("--failed")
        cls.alphaOnly = cls.run_("test_alpha")
        cls.alphaEnv = cls.readReport()
        cls.byPattern = cls.run_("-k", "noise")
        cls.plots = cls.run_("--plots")
        cls.plotsRunDir = os.path.realpath(os.path.join(cls.out, "latest"))
        cls.failfast = cls.run_("-x", "--all", "--no-gpu")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def run_(cls, *args: str) -> subprocess.CompletedProcess:
        """Run etc/runTests.py on the fixture suite, from the temporary directory.

        ``CUDA_VISIBLE_DEVICES`` is set to a sentinel ("7") so that the tests can tell
        whether the runner changed it; ``BPREVEAL_TEST_FIGURE_DIR`` is unset.
        """
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="7", RUNTESTS_FIXTURE_REPORT=cls.report)
        env.pop("BPREVEAL_TEST_FIGURE_DIR", None)
        if os.path.exists(cls.report):
            os.remove(cls.report)
        return subprocess.run(
            [sys.executable, _RUNNER, *args, "--suite-dir", cls.suite, "--output-dir", cls.out],
            cwd=cls.tmp, env=env, capture_output=True, text=True, timeout=300, check=False)

    @classmethod
    def readReport(cls) -> dict | None:
        """The environment test_alpha.test_env saw in the last run, or None if it didn't run."""
        if not os.path.exists(cls.report):
            return None
        with open(cls.report, "r", encoding="utf-8") as fp:
            return json.load(fp)

    def listed(self, *args: str) -> tuple[list[str], subprocess.CompletedProcess]:
        """Modules ``--list`` would run, in order, and the process."""
        proc = self.run_("--list", *args)
        names = []
        for line in proc.stdout.splitlines():
            if line.startswith(("Removed", "Estimated")):
                break
            names += [m for m in _ALL_MODULES if re.search(rf"(^|\s){re.escape(m)}(\s|$)", line)]
        return names, proc

    def moduleLine(self, stdout: str, module: str) -> str | None:
        """The screen's per-module result line for ``module``, or None."""
        for line in stdout.splitlines():
            if re.match(rf"^(ok|FAIL|ERROR)\s+\S+ s\s+{re.escape(module)}\s", line):
                return line
        return None

    # --- choosing tests (--list runs nothing) -----------------------------------------------

    def test_selectors_add_and_no_gpu_removes(self) -> None:
        """Each selector adds its modules; --no-gpu takes the GPU ones away afterwards."""
        cases = [
            (["--fast"], {"test_alpha", "test_delta"}),
            (["--schema", "--plots"], {"test_delta", "gpuThings.test_gamma"}),
            # A union, not "fast GPU tests" (which would be empty here).
            (["--fast", "--gpu"], {"test_alpha", "test_delta", "gpuThings.test_gamma"}),
            (["--all", "--no-gpu"], set(_ALL_MODULES) - {"gpuThings.test_gamma"}),
            (["--gpu", "--no-gpu"], set()),
            ([], set(_ALL_MODULES)),  # --list alone lists everything
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                names, proc = self.listed(*args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(set(names), expected, proc.stdout)

    def test_order_is_fast_first_then_by_name(self) -> None:
        names, _ = self.listed("--all")
        self.assertEqual(names, ["test_alpha", "test_delta",  # fast
                                 "gpuThings.test_gamma", "test_beta", "test_epsilon"])  # slow

    def test_list_reports_what_no_gpu_removed(self) -> None:
        _, proc = self.listed("--all", "--no-gpu")
        self.assertIn("Removed by --no-gpu (1): gpuThings.test_gamma", proc.stdout)

    def test_names_resolve(self) -> None:
        """Short module names, directories, paths and test ids all select something."""
        cases = [("beta", ["test_beta"]), ("test_beta", ["test_beta"]),
                 ("gpuThings", ["gpuThings.test_gamma"]),
                 (os.path.join("suite", "gpuThings", "test_gamma.py"), ["gpuThings.test_gamma"]),
                 (os.path.join("gpuThings", "test_gamma.py"), ["gpuThings.test_gamma"]),
                 ("test_beta.TestBeta.test_fails", ["test_beta"])]
        for name, expected in cases:
            with self.subTest(name=name):
                names, proc = self.listed(name)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(names, expected)
        _, proc = self.listed("test_beta.TestBeta.test_fails")
        self.assertIn("only: test_beta.TestBeta.test_fails", proc.stdout)

    def test_unknown_names_are_errors_with_suggestions(self) -> None:
        for name, hint in (("test_betta", "test_beta"), ("test_beta.TestBetta", "TestBeta")):
            with self.subTest(name=name):
                proc = self.run_("--list", name)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(f"Did you mean {hint}", proc.stderr)

    def test_no_selection_prints_help(self) -> None:
        proc = self.run_()
        self.assertEqual(proc.returncode, 2)
        self.assertIn("usage: runTests.py", proc.stdout)
        self.assertIn("Selection flags add tests", proc.stdout)

    def test_no_gpu_alone_is_an_error(self) -> None:
        proc = self.run_("--no-gpu")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--no-gpu only removes tests", proc.stderr)

    def test_nothing_selected_is_an_error(self) -> None:
        proc = self.run_("--gpu", "--no-gpu")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("nothing selected (--no-gpu removed 1)", proc.stderr)

    # --- a full run: --all --no-gpu -v ------------------------------------------------------

    def test_full_run_exit_status_and_totals(self) -> None:
        self.assertEqual(self.full.returncode, 1, self.full.stdout + self.full.stderr)
        self.assertIn("7 tests in", self.full.stdout)
        self.assertIn("5 passed, 1 failed, 1 error.", self.full.stdout)

    def test_full_run_lines_are_fast_first_with_status(self) -> None:
        lines = [self.moduleLine(self.full.stdout, m)
                 for m in ("test_alpha", "test_delta", "test_beta", "test_epsilon")]
        for line in lines:
            self.assertIsNotNone(line, self.full.stdout)
        positions = [self.full.stdout.index(line) for line in lines]  # type: ignore[arg-type]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(lines[0].startswith("ok "))  # type: ignore[union-attr]
        self.assertTrue(lines[2].startswith("FAIL "))  # type: ignore[union-attr]
        self.assertIn("1 passed, 1 failed, 1 error", lines[2])  # type: ignore[arg-type]
        self.assertIsNone(self.moduleLine(self.full.stdout, "gpuThings.test_gamma"))

    def test_verbose_gives_file_and_line_in_the_test(self) -> None:
        beta = os.path.join("suite", "test_beta.py")  # relative to the runner's cwd
        failLine = _lineOf(_FIXTURE, "test_beta.py", "LINE-FAILS")
        errorLine = _lineOf(_FIXTURE, "test_beta.py", "LINE-ERRORS")
        self.assertIn("  FAIL   test_beta.TestBeta.test_fails\n"
                      f"         {beta}:{failLine}: AssertionError: 1 != 2\n", self.full.stdout)
        # The error is raised inside json; the location is the test's call into it.
        self.assertIn(f"  ERROR  test_beta.TestBeta.test_errors\n         {beta}:{errorLine}: "
                      "json.decoder.JSONDecodeError: ", self.full.stdout)

    def test_output_goes_to_the_log_not_the_screen(self) -> None:
        with open(os.path.join(self.fullRunDir, "log.txt"), "r", encoding="utf-8") as fp:
            log = fp.read()
        self.assertNotIn("NOISE-FROM-ALPHA", self.full.stdout + self.full.stderr)
        self.assertIn("NOISE-FROM-ALPHA", log)
        self.assertNotIn("Traceback", self.full.stdout)
        self.assertIn("FAILURES AND ERRORS", log)
        self.assertIn("AssertionError: 1 != 2", log)
        self.assertIn(os.path.basename(self.fullRunDir), self.full.stdout)  # log path shown

    def test_no_gpu_hides_the_gpu_from_the_tests(self) -> None:
        self.assertEqual(self.fullEnv, {"cuda": "", "figures": None})
        self.assertEqual(self.alphaEnv, {"cuda": "7", "figures": None})  # untouched without it

    def test_run_directory(self) -> None:
        self.assertRegex(os.path.basename(self.fullRunDir), _RUN_DIR_RE)
        for fname in ("log.txt", "run.txt", "failed.txt"):
            self.assertTrue(os.path.exists(os.path.join(self.fullRunDir, fname)), fname)
        with open(os.path.join(self.fullRunDir, "failed.txt"), "r", encoding="utf-8") as fp:
            failed = [ln.strip() for ln in fp if ln.strip() and not ln.startswith("#")]
        self.assertCountEqual(failed, ["test_beta.TestBeta.test_fails",
                                       "test_beta.TestBeta.test_errors"])
        with open(os.path.join(self.out, "moduleTimes.json"), "r", encoding="utf-8") as fp:
            times = json.load(fp)
        self.assertLessEqual({"test_alpha", "test_beta", "test_delta", "test_epsilon"},
                             set(times))

    # --- the other runs ---------------------------------------------------------------------

    def test_failed_reruns_only_the_failures(self) -> None:
        self.assertEqual(self.rerun.returncode, 1)
        self.assertIn("2 tests in", self.rerun.stdout)
        self.assertIn("1 failed, 1 error.", self.rerun.stdout)
        self.assertIsNone(self.moduleLine(self.rerun.stdout, "test_alpha"))
        # Not verbose: the ids, but no locations.
        self.assertIn("  FAIL   test_beta.TestBeta.test_fails\n", self.rerun.stdout)
        self.assertNotRegex(self.rerun.stdout, r"test_beta\.py:\d+")

    def test_a_passing_run_exits_zero(self) -> None:
        self.assertEqual(self.alphaOnly.returncode, 0, self.alphaOnly.stdout)
        self.assertIn("2 tests in", self.alphaOnly.stdout)
        self.assertIn(": 2 passed.", self.alphaOnly.stdout)

    def test_k_runs_matching_tests_quietly(self) -> None:
        """-k reaches every module, but modules with no match get no screen line."""
        self.assertEqual(self.byPattern.returncode, 0, self.byPattern.stdout)
        self.assertIn("1 test in", self.byPattern.stdout)
        self.assertNotIn("no tests match", self.byPattern.stdout)

    def test_plots_keeps_stamped_figures(self) -> None:
        self.assertEqual(self.plots.returncode, 0, self.plots.stdout + self.plots.stderr)
        self.assertIn("Figures for review (1):", self.plots.stdout)
        kept = os.path.join(self.plotsRunDir, "figures", "gammaFigure.png")
        image = matplotlib.image.imread(kept)
        # The 50 x 50 image keeps its width, and a stamp strip (at least one 0.16-inch text
        # line plus margin, i.e. >= 26 px at 100 dpi) is added below it. Scaled by the
        # width, so it holds even if a matplotlibrc changes the savefig dpi.
        scale = image.shape[1] / 50
        self.assertGreaterEqual(image.shape[0], (50 + 26) * scale)

    def test_failfast_stops_after_the_first_failing_module(self) -> None:
        self.assertEqual(self.failfast.returncode, 1)
        self.assertIn("Not run (--failfast): test_epsilon", self.failfast.stdout)
        self.assertIsNone(self.moduleLine(self.failfast.stdout, "test_epsilon"))


_BROKEN_FIXTURE = {
    # Fails at import, as a module does when demoData is missing.
    "test_broken.py": _HEADER + '''import unittest

import suiteSetup

raise FileNotFoundError("pretend demoData is missing")  # LINE-IMPORT


class TestBroken(unittest.TestCase):
    def test_never(self):
        pass


load_tests = suiteSetup.subprocessLoadTests(tags=set())
''',
    # The child dies mid-module, as on a segfault or OOM kill.
    "test_crash.py": _HEADER + '''import os
import unittest

import suiteSetup


class TestCrash(unittest.TestCase):
    def test_dies(self):
        os._exit(3)


load_tests = suiteSetup.subprocessLoadTests(tags=set())
''',
    "test_fine.py": _HEADER + '''import unittest

import suiteSetup


class TestFine(unittest.TestCase):
    def test_ok(self):
        pass


load_tests = suiteSetup.subprocessLoadTests(tags=set())
''',
}


class TestRunnerBrokenModules(unittest.TestCase):
    """A module that fails at import and a child that crashes are reported, and the run goes
    on. (Output buffering once turned both into a crash of the runner itself.)"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.mkdtemp(prefix="bprevealRunTestsBroken-")
        suite = os.path.join(cls.tmp, "suite")
        cls.out = os.path.join(cls.tmp, "out")
        os.makedirs(suite)
        shutil.copy(os.path.join(suiteSetup.SUITE_DIR, "suiteSetup.py"), suite)
        for name, text in _BROKEN_FIXTURE.items():
            with open(os.path.join(suite, name), "w", encoding="utf-8") as fp:
                fp.write(text)
        cls.proc = subprocess.run(
            [sys.executable, _RUNNER, "--all", "-v", "--suite-dir", suite, "--output-dir",
             cls.out], cwd=cls.tmp, capture_output=True, text=True, timeout=300, check=False)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_run_continues_and_reports_both(self) -> None:
        out = self.proc.stdout
        self.assertEqual(self.proc.returncode, 1, out + self.proc.stderr)
        self.assertEqual(self.proc.stderr, "")
        self.assertRegex(out, r"(?m)^ok\s+\S+ s\s+test_fine\s+1 passed$")
        importLine = _lineOf(_BROKEN_FIXTURE, "test_broken.py", "LINE-IMPORT")
        self.assertIn("  ERROR  test_broken [import failed]\n"
                      f"         {os.path.join('suite', 'test_broken.py')}:{importLine}: "
                      "FileNotFoundError: pretend demoData is missing", out)
        self.assertIn("  ERROR  test_crash.TestCrash.test_dies\n", out)
        self.assertIn("  ERROR  test_crash [subprocess exit]\n", out)
        self.assertIn("exit code 3", out)

    def test_failed_txt_names_what_to_rerun(self) -> None:
        with open(os.path.join(self.out, "latest", "failed.txt"), "r", encoding="utf-8") as fp:
            failed = [ln.strip() for ln in fp if ln.strip() and not ln.startswith("#")]
        self.assertCountEqual(failed, ["test_broken", "test_crash.TestCrash.test_dies",
                                       "test_crash"])


# --- Report texts in the suite's format ---------------------------------------------------

_SUITE = suiteSetup.SUITE_DIR

# training.test_bias_workflow at 3be9c14 (review item BUG-30): a failing subTest whose
# assertion message quotes a tool's traceback. The quoted frames are not the test's.
_SUBTEST_WITH_QUOTED_TRACEBACK = f"""suiteSetup.SubprocessTestFailure:

--- subTest test_make_loss_plots_renders_the_history (training.test_bias_workflow.TestBiasWorkflow.test_make_loss_plots_renders_the_history) (plot='exclude') (failure):
Traceback (most recent call last):
  File "{_SUITE}/training/test_bias_workflow.py", line 446, in test_make_loss_plots_renders_the_history
    self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
AssertionError: 1 != 0 : Traceback (most recent call last):
  File "/bigscratch/bpreveal/bin/makeLossPlots", line 203, in <module>
    main()
  File "/bigscratch/bpreveal/bin/makeLossPlots", line 133, in getTypes
    if re.search(excl, lt):
       ^^^^^^^^^^^^^^^^^^^
TypeError: unhashable type: 'list'
"""  # noqa: W291

# utils.test_bigwig at 3be9c14 (review item P10): an error raised in src/.
_ERROR_IN_SRC = f"""suiteSetup.SubprocessTestError:
Traceback (most recent call last):
  File "{_SUITE}/utils/test_bigwig.py", line 122, in test_region_list_round_trip
    writeBigwig(path,
  File "/n/projects/cm2363/bpreveal/pkg/bpreveal/utils.py", line 446, in writeBigwig
    chromDict[chrom][start:end, 0] = regionData[i]
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
ValueError: could not broadcast input array from shape (3,1) into shape (3,)
"""  # noqa: W291

_CHAINED = f"""Traceback (most recent call last):
  File "{_SUITE}/x/test_y.py", line 10, in helper
    return d["k"]
KeyError: 'k'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "{_SUITE}/x/test_y.py", line 20, in test_z
    helper()
  File "{_SUITE}/x/test_y.py", line 12, in helper
    raise RuntimeError("no k")
RuntimeError: no k
"""

_TWO_SUBTESTS = f"""suiteSetup.SubprocessTestFailure:

--- subTest test_a (x.test_y.TestY.test_a) (n=1) (failure):
Traceback (most recent call last):
  File "{_SUITE}/x/test_y.py", line 30, in test_a
    self.assertEqual(n, 0)
AssertionError: 1 != 0

--- subTest test_a (x.test_y.TestY.test_a) (n=2) (failure):
Traceback (most recent call last):
  File "{_SUITE}/x/test_y.py", line 30, in test_a
    self.assertEqual(n, 0)
AssertionError: 2 != 0
"""  # noqa: W291

_CHILD_KILLED = ("suiteSetup.SubprocessTestError: \nThis test produced no result: the "
                 "subprocess running x.test_y (3 tests) ended with killed by signal 9.\n")


class TestSummarizeFailure(unittest.TestCase):
    """runTests.summarizeFailure: the one-line --verbose location and message."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = _importRunner()

    def check(self, text: str, path: str | None, line: int | None, message: str,
              others: int = 0) -> None:
        got = self.rt.summarizeFailure(text, _SUITE)
        self.assertEqual((got.path, got.line, got.message, got.otherSubtests),
                         (path, line, message, others))

    def test_quoted_traceback_in_the_message_is_ignored(self) -> None:
        self.check(_SUBTEST_WITH_QUOTED_TRACEBACK, f"{_SUITE}/training/test_bias_workflow.py",
                   446, "AssertionError: 1 != 0 : Traceback (most recent call last):")

    def test_error_in_src_points_at_the_test_call(self) -> None:
        self.check(_ERROR_IN_SRC, f"{_SUITE}/utils/test_bigwig.py", 122,
                   "ValueError: could not broadcast input array from shape (3,1) into shape "
                   "(3,)")

    def test_chained_exception_uses_the_last_link(self) -> None:
        self.check(_CHAINED, f"{_SUITE}/x/test_y.py", 12, "RuntimeError: no k")

    def test_further_failing_subtests_are_counted(self) -> None:
        self.check(_TWO_SUBTESTS, f"{_SUITE}/x/test_y.py", 30, "AssertionError: 1 != 0", 1)

    def test_no_traceback_gives_the_first_line(self) -> None:
        self.check(_CHILD_KILLED, None, None, "This test produced no result: the subprocess "
                   "running x.test_y (3 tests) ended with killed by signal 9.")


class TestRerunName(unittest.TestCase):
    """runTests.rerunName: what --failed reruns for each kind of reported id."""

    def test_report_ids(self) -> None:
        rt = _importRunner()
        modules = {"x.test_y"}
        cases = [("x.test_y.TestZ.test_q", "x.test_y.TestZ.test_q"),
                 ("x.test_y [subprocess exit]", "x.test_y"),
                 ("tearDownClass (x.test_y.TestZ) [in subprocess]", "x.test_y.TestZ"),
                 ("unittest.loader._FailedTest.x.test_y", "x.test_y"),
                 ("x.test_y [import failed]", "x.test_y"),
                 ("test runner process 1234 [GPU check]", None),
                 ("other.test_w.TestV.test_u", None)]
        for testId, expected in cases:
            with self.subTest(testId=testId):
                self.assertEqual(rt.rerunName(testId, modules), expected)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
