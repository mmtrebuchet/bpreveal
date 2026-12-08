"""Shared support for the BPReveal unit tests: demo-data paths and per-module subprocesses.

Made with an AI tool (Claude Code), 2026-11-10. Tags, :py:func:`readDeclaredTags` and
:py:func:`keepFigureForReview` added 2026-11-24 (Claude Code, Opus 5.5) for
``etc/runTests.py``. Output of forked processes under ``-b`` (:py:class:`_ForkAwareBuffer`)
added 2026-12-08 (Claude Code, claude-opus-5-5).

Every ``test_*.py`` module in ``test/unit`` does two things with this module:

1. It finds its fixtures with :py:func:`demoDataPath`, which fails loudly (at import) when
   the demo data has not been extracted.
2. It ends with a line like::

       load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})

   which makes the module's tests run in a fresh Python subprocess, and declares the
   module's tags (see below).

Tags
----
``etc/runTests.py`` selects modules by these tags (``--fast``, ``--gpu``/``--no-gpu``,
``--plots``, ``--schema``). Every module declares its tags, even if there are none
(``tags=set()``). The tags must be a literal set, because the runner reads them from the
source without importing the module. :py:data:`KNOWN_TAGS` says what each tag means. When you
add a module, time it alone (``python -m unittest <module>`` from ``test/unit``) and watch
``nvidia-smi``, or run ``etc/runTests.py --durations <module>``. The runner warns when a module
not tagged ``slow`` takes much longer than :py:data:`FAST_LIMIT_SECONDS`.

Running the tests
-----------------
Normally with the runner, from anywhere (``etc/runTests.py --help`` has the details)::

    etc/runTests.py --fast --no-gpu      # the quick, GPU-free modules
    etc/runTests.py --all -v             # everything, with failure locations

With plain unittest, from the repository root::

    python -m unittest discover -s test/unit            # the whole suite
    python -m unittest discover -s test/unit -k Pisa    # filter by name, as usual

From ``test/unit``::

    python -m unittest                                   # same as discover
    python -m unittest -v models.test_model_predictions  # one module (still a subprocess)
    python -m unittest models.test_model_predictions.TestModelLoading.test_x
                                                         # one test or class: IN-PROCESS

Why a subprocess per module
---------------------------
TensorFlow grabs nearly all GPU memory the first time a process touches the GPU and never
hands it back. If the test-runner process ran GPU tests itself, every later test that starts
its own GPU workers (easyInterpret's batchers, ThreadedBatchPredictor, the ``bin/`` tools in
``test_pipeline_smoke``) would be starved. So the runner process never runs a test: for each
module, the first time one of its tests is due, *all* of the module's selected tests run
together in one child (``sys.executable``, working directory = the discovery top-level
directory, normally ``test/unit``). The child writes
each test's outcome to a JSON-lines file, and stand-in tests in the parent then report those
outcomes to the parent's result one by one. The output (``ok``/``FAIL``/``ERROR``/
``skipped``/``expected failure``, tracebacks, ``--durations``) therefore looks like an ordinary
in-process run; tracebacks appear as the message of a :py:class:`SubprocessTestFailure` or
:py:class:`SubprocessTestError`.

One process per *module* (not per test) keeps each module's ``setUpClass`` fixtures shared:
``test_pipeline_smoke`` trains a model once for 18 tests.

Gotchas
-------
- Naming a single class or test (``module.Class``, ``module.Class.test``) bypasses
  ``load_tests``, so those run in the current process. That is fine (nothing else competes
  for the GPU), and it is exactly what the child does.
- ``python path/to/test_x.py`` works only for the modules directly in ``test/unit`` (and runs
  them in-process); modules in subdirectories fail at ``import suiteSetup``, because
  ``test/unit`` must be on ``sys.path``. Use ``python -m unittest`` as shown above.
- A test module must not touch the GPU when it is merely *imported*: discovery imports every
  module into the runner process. In particular, import ``bpreveal.losses`` inside the tests
  (its module-level ``tf.constant`` initializes the GPU and preallocates ~all of it; see
  ``losses/test_losses.py``). Before its first subprocess, the runner asks ``nvidia-smi``
  whether it holds GPU memory and, if so, reports one ERROR saying so.
- Do not add an ``__init__.py`` to ``test/`` or ``test/unit/``: a package named ``test``
  would shadow the standard library's ``test`` package. Every *subdirectory* of ``test/unit``
  that holds tests does need an ``__init__.py``, or discovery silently skips it
  (``test_suite_wiring`` checks this).
- Anything a test prints goes straight from the child to the terminal, before that module's
  result lines. ``-b`` is passed on to the child, so buffered output still lands in the
  failure report.
- ``-b`` captures only what the test's own process prints. A process the test *forks*
  (BPReveal's batchers and savers, say) prints straight to the terminal, or to the log under
  ``etc/runTests.py``, as it happens, even during ``setUpClass``. So when a batcher dies, its
  traceback is in the module's output above the results, not in the failure report, which
  shows only the parent's "Check the log above". Without this, the forked process would
  write into its own copy of the capture buffer, and its traceback would be lost.
- ``-f`` stops the *reporting* at the first failure; the failing module's child has already
  run all of its tests by then.
- A child that dies (segfault, OOM kill, ``os._exit``) is reported as an ERROR for every test
  that has no recorded result, plus one ERROR naming the exit code.
- Outcomes of individual ``subTest`` blocks are folded into their test's single result.

CPU vs. GPU
-----------
Because each module's tests run in a fresh process, device selection belongs in the child's
environment, which also reaches any grandchild batcher processes. ``etc/runTests.py --no-gpu``
skips the modules tagged ``gpu`` and sets ``CUDA_VISIBLE_DEVICES=""`` for the rest. Running
the ``gpu`` modules on the CPU is not supported (slow, and their tolerances were measured on
a GPU).
"""
import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Callable, Iterable, Iterator
from typing import TextIO

# Directory layout. SUITE_DIR is test/unit, the discovery top-level directory: test ids like
# "models.test_model_predictions.TestX.test_y" are importable from there.
SUITE_DIR: str = os.path.dirname(os.path.abspath(__file__))
REPO_DIR: str = os.path.abspath(os.path.join(SUITE_DIR, "..", ".."))
DEMO_DATA_DIR: str = os.path.join(REPO_DIR, "demoData")

LoadTestsHook = Callable[[unittest.TestLoader, unittest.TestSuite, str | None],
                         unittest.TestSuite]
"""Signature of a module-level ``load_tests(loader, standardTests, pattern)`` hook."""

FAST_LIMIT_SECONDS: float = 5.0
"""A module is tagged ``slow`` if it takes longer than this, alone, on the reference machine
(an RTX 3090 Ti workstation). The time is wall-clock for the whole module: importing it, its
subprocess, and its setUpClass fixtures. ``etc/runTests.py`` warns when a module not tagged
``slow`` takes more than twice this. Measured 2026-11-24 at 3be9c14: 29 modules were under
4.3 s (37 s together) and the rest took 5.1 s or more."""

KNOWN_TAGS: dict[str, str] = {
    "gpu": "Something in the module's process tree uses the GPU: TensorFlow in its own "
           "process, or bin/ tools, batchers or interpretation workers it starts. "
           "etc/runTests.py --no-gpu skips these modules.",
    "slow": "The module takes longer than FAST_LIMIT_SECONDS. Modules without this tag are "
            "what etc/runTests.py --fast runs.",
    "plots": "The module saves figures for human review with keepFigureForReview() when "
             "BPREVEAL_TEST_FIGURE_DIR is set (etc/runTests.py --plots sets it).",
    "schema": "Tests of the JSON schemas and of the tools that check configs against them.",
}
"""Every tag a module may declare, and what it means."""


def demoDataPath(*parts: str) -> str:
    """Return the absolute path of a file (or directory) inside ``demoData/``, or fail loudly.

    Call it at module level, so a missing fixture makes the module fail at import with this
    message instead of producing confusing errors (or skips) deep inside a test.

    :param parts: Path components below ``demoData/``, e.g. ``("models", "solo_0.75.keras")``.
    :return: The absolute path, which is guaranteed to exist.
    :raises FileNotFoundError: If the path does not exist, with instructions for getting the
        demo data.

    Example::

        _GENOME = suiteSetup.demoDataPath("sacCer3.fa")
    """
    path = os.path.join(DEMO_DATA_DIR, *parts)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"BPReveal test data not found: {path}\n"
            f"The unit tests read their fixtures from {DEMO_DATA_DIR}. Extract the BPReveal "
            "demoData tarball into the repository root (so that demoData/ sits next to src/) "
            "and run the tests again.")
    return path


def _validateTags(tags: Iterable[str], where: str) -> frozenset[str]:
    """Check tags against KNOWN_TAGS; ``where`` names the module for the error message."""
    tagSet = frozenset(tags)
    if isinstance(tags, str) or not all(isinstance(t, str) for t in tagSet):
        raise ValueError(f"{where}: tags must be a set of strings, e.g. {{'gpu', 'slow'}}")
    unknown = tagSet - KNOWN_TAGS.keys()
    if unknown:
        raise ValueError(f"{where}: unknown test tag(s) {sorted(unknown)}; known tags are "
                         f"{sorted(KNOWN_TAGS)} (see suiteSetup.KNOWN_TAGS)")
    return tagSet


def readDeclaredTags(path: str) -> frozenset[str]:
    """Read a test module's tags from its source, without importing it.

    ``etc/runTests.py`` uses this to choose modules before importing any (importing can mean
    importing TensorFlow). The module must contain, at top level, exactly::

        load_tests = suiteSetup.subprocessLoadTests(tags=<literal>)

    where ``<literal>`` is a set, list or tuple of strings, or ``set()``.

    :param path: The module's file.
    :return: Its tags, e.g. ``frozenset({"gpu", "slow"})``.
    :raises ValueError: If the hook line is missing, has no ``tags=``, isn't a literal, or
        names an unknown tag. The message starts with ``path`` (and the line number).

    Example::

        >>> readDeclaredTags("test/unit/tools/test_slurm.py")
        frozenset()
    """
    with open(path, "r", encoding="utf-8") as fp:
        tree = ast.parse(fp.read(), path)
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "load_tests"
                and isinstance(node.value, ast.Call)):
            continue
        func = node.value.func
        funcName = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if funcName != "subprocessLoadTests":
            continue
        where = f"{path}:{node.lineno}"
        keywords = {kw.arg: kw.value for kw in node.value.keywords}
        if "tags" not in keywords:
            raise ValueError(f"{where}: the load_tests hook has no tags=...; declare them, "
                             "even if empty: subprocessLoadTests(tags=set())")
        value = keywords["tags"]
        if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                and value.func.id == "set" and not value.args and not value.keywords):
            return frozenset()
        try:
            literal = ast.literal_eval(value)
        except ValueError:
            raise ValueError(f"{where}: tags must be written as a literal, e.g. "
                             "tags={\"gpu\", \"slow\"}, so they can be read without "
                             "importing the module") from None
        if not isinstance(literal, (set, frozenset, list, tuple)):
            raise ValueError(f"{where}: tags must be a set of strings, e.g. {{'gpu', 'slow'}}")
        return _validateTags(literal, where)
    raise ValueError(f"{path}: no 'load_tests = suiteSetup.subprocessLoadTests(tags=...)' "
                     "line at top level")


def keepFigureForReview(pngFname: str, label: str, source: str) -> str | None:
    """If ``BPREVEAL_TEST_FIGURE_DIR`` is set, save a stamped copy of a png there for review.

    The copy has a line of text under the image saying it was rendered by an AI-written test.
    With the variable unset (the default), nothing happens. ``etc/runTests.py --plots`` sets
    it to the run's ``figures/`` directory. Modules that call this should be tagged
    ``plots``.

    :param pngFname: The png the test made (and checked).
    :param label: File name for the copy, without ``.png``; make it unique across the suite,
        e.g. ``"makeLossPlots_solo_full"``.
    :param source: The test module, for the stamp, e.g. ``"training/test_bias_workflow.py"``.
    :return: The path of the copy, or None if nothing was saved.
    """
    outDir = os.environ.get("BPREVEAL_TEST_FIGURE_DIR")
    if not outDir:
        return None
    # Intent: matplotlib's object API needs no pyplot and no display, so this works in any
    # child process regardless of the backend the test chose.
    import matplotlib.image  # noqa: PLC0415  (most modules never need matplotlib)
    from matplotlib.figure import Figure  # noqa: PLC0415
    import textwrap  # noqa: PLC0415
    os.makedirs(outDir, exist_ok=True)
    image = matplotlib.image.imread(pngFname)
    height, width = image.shape[:2]
    # The stamp is wrapped to the image width (about 7.5 px per character at 9 pt and
    # 100 dpi), and the strip under the image grows by one line height per line.
    stamp = textwrap.wrap(f"Rendered by {source}, a test written with an AI tool (Claude "
                          "Code). For human review of BPReveal plotting.",
                          max(20, int(width / 7.5)))
    stampInches = 0.1 + 0.16 * len(stamp)
    fig = Figure(figsize=(width / 100, height / 100 + stampInches), dpi=100)
    stampFrac = stampInches / (height / 100 + stampInches)
    ax = fig.add_axes((0, stampFrac, 1, 1 - stampFrac))
    ax.imshow(image)
    ax.set_axis_off()
    fig.text(0.01, 0.05 * stampFrac, "\n".join(stamp), fontsize=9, color="darkred",
             verticalalignment="bottom")
    outPath = os.path.join(outDir, f"{label}.png")
    fig.savefig(outPath)
    return outPath


class SubprocessTestFailure(AssertionError):
    """A test failed in its subprocess. The message is the child's formatted traceback."""


class SubprocessTestError(Exception):
    """A test errored (or did not finish) in its subprocess. The message says why."""


def _textExcInfo(text: str, failure: bool) -> tuple[type[BaseException], BaseException, None]:
    """Wrap a formatted traceback from the child in an exc_info triple for a TestResult.

    The triple has no traceback object, so the parent prints only
    ``suiteSetup.SubprocessTestFailure:`` followed by the child's own traceback text.
    """
    exc = (SubprocessTestFailure if failure else SubprocessTestError)("\n" + text.rstrip())
    return (type(exc), exc, None)


class _TestOutcome:
    """Everything the child reported about one test id."""

    def __init__(self) -> None:
        self.main: tuple[str, str | None] | None = None
        """(outcome, text) where outcome is success, failure, error, skipped,
        expectedFailure or unexpectedSuccess; text is a traceback or skip reason."""
        self.subFailures: list[tuple[str, str, str]] = []
        """(subtest description, "failure" | "error", traceback) per failed subTest."""
        self.seconds: float | None = None
        self.attributed: tuple[str, str | None] | None = None
        """A setUpClass/setUpModule error or skip that kept this test from running."""


# The child's setUpClass/setUpModule problems arrive with descriptions like
# "setUpClass (models.test_x.TestY)" (CPython's unittest.suite format). They explain why the
# tests in that scope never ran, so they are attributed to those tests.
_SETUP_SCOPE_RE = re.compile(r"^(setUpClass|setUpModule) \((?P<scope>.+)\)$")


_RUNNER_GPU_CHECK = {"done": False}
"""Whether this process has already run its one-time :py:func:`_checkRunnerGpu`."""


def _gpuMemoryOfThisProcess() -> int | None:
    """Return the GPU memory (MiB) nvidia-smi attributes to this process.

    :return: None if this process holds no CUDA context, or if nvidia-smi is unavailable
        (no NVIDIA GPU, so nothing to protect). 0 if it holds one but the driver reports
        no number (``[N/A]``).
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) == 2 and fields[0] == str(os.getpid()):
            return int(fields[1]) if fields[1].isdigit() else 0
    return None


def _checkRunnerGpu(parentResult: unittest.TestResult, moduleName: str) -> None:
    """Once per process, report an ERROR if the test runner itself holds GPU memory.

    Discovery imports every test module before the first test runs. If one of those imports
    initializes TensorFlow's GPU device (for example a top-level ``import bpreveal.losses``,
    whose module-level ``tf.constant`` does it), the runner preallocates nearly all GPU memory
    and the GPU workers of later modules starve - a hang or OOM far from its cause. This turns
    that into one up-front ERROR naming the cause. The tests still run.

    :param parentResult: Where to report.
    :param moduleName: The module about to run, for the message.
    """
    if _RUNNER_GPU_CHECK["done"]:
        return
    _RUNNER_GPU_CHECK["done"] = True
    usedMiB = _gpuMemoryOfThisProcess()
    if usedMiB is None:
        return
    holder = _SubprocessReport(f"test runner process {os.getpid()} [GPU check]")
    _reportOutsideTest(parentResult, lambda: parentResult.addError(holder, _textExcInfo(
        f"The test-runner process holds {usedMiB} MiB of GPU memory before running "
        f"{moduleName}, its first subprocess module. Something imported during test "
        "discovery initialized TensorFlow's GPU device (importing bpreveal.losses does, via "
        "a module-level tf.constant). Later tests that start their own GPU workers may run "
        "out of memory or hang. Move that import inside the tests; see suiteSetup.py.",
        failure=False)))


def _reportOutsideTest(result: unittest.TestResult, report: Callable[[], None]) -> None:
    """Run ``report`` (an addError/addSkip for a holder, not a test) with -b's capture in place.

    With ``buffer`` on (``-b``, and always under ``etc/runTests.py``), TestResult.addError
    formats the error by reading the output-capture buffer that startTest normally sets up,
    and raises AttributeError if there is none. unittest's own setUpClass/tearDownClass
    reporting (``unittest.suite``) wraps the call in the same private
    ``_setupStdout``/``_restoreStdout`` pair, and this does likewise. Without it, a crashed
    child or a tearDownClass error under ``-b`` crashed the whole run (found 2026-11-24).

    :param result: The parent's result.
    :param report: A no-argument callable that makes the addError/addSkip call.
    """
    setup = getattr(result, "_setupStdout", None)
    restore = getattr(result, "_restoreStdout", None)
    if setup is not None:
        setup()
    try:
        report()
    finally:
        if restore is not None:
            restore()


class _ModuleRun:
    """Runs one module's selected tests in a child process (once) and holds the outcomes."""

    def __init__(self, moduleName: str, testIds: list[str]) -> None:
        self.moduleName = moduleName
        # The directory the dotted names are relative to (test/unit for the suite): strip one
        # directory per package level from the module's own directory.
        topDir = os.path.dirname(os.path.abspath(sys.modules[moduleName].__file__ or ""))
        for _ in range(moduleName.count(".")):
            topDir = os.path.dirname(topDir)
        self.topDir = topDir
        self.testIds = testIds
        self.outcomes: dict[str, _TestOutcome] = {tid: _TestOutcome() for tid in testIds}
        self.unattributed: list[dict] = []
        """Child problems not tied to a test: tearDownClass errors, failed imports, ..."""
        self.returnCode: int | None = None
        self.childSucceeded = True
        self._started = False

    def ensureRun(self, parentResult: unittest.TestResult) -> None:
        """Run the child the first time any of this module's stand-ins is run."""
        if self._started:
            return
        self._started = True
        _checkRunnerGpu(parentResult, self.moduleName)
        buffer = bool(getattr(parentResult, "buffer", False))
        tmpDir = tempfile.mkdtemp(prefix="bprevealUnittest-")
        try:
            eventsPath = os.path.join(tmpDir, "events.jsonl")
            bootstrap = (f"import sys; sys.path.insert(0, {SUITE_DIR!r}); import suiteSetup; "
                         "suiteSetup.childMain(sys.argv[1:])")
            # Intent: pass -W options on so warning filters match an in-process run.
            cmd = [sys.executable, *(f"-W{w}" for w in sys.warnoptions), "-c", bootstrap,
                   eventsPath, "1" if buffer else "0", *self.testIds]
            self.returnCode = subprocess.run(cmd, cwd=self.topDir, check=False).returncode
            events = []
            if os.path.exists(eventsPath):
                with open(eventsPath, "r", encoding="utf-8") as fp:
                    events = [json.loads(line) for line in fp if line.strip()]
        finally:
            shutil.rmtree(tmpDir, ignore_errors=True)
        self._digest(events)

    def _digest(self, events: list[dict]) -> None:
        """Sort the child's events into per-test outcomes and unattributed problems."""
        for ev in events:
            kind = ev["kind"]
            if ev.get("outcome") in ("failure", "error", "unexpectedSuccess"):
                self.childSucceeded = False
            if kind == "outcome":
                self.outcomes[ev["id"]].main = (ev["outcome"], ev["text"])
            elif kind == "subtest":
                # Skips inside a subTest are not replayed; failures and errors are.
                if ev["outcome"] in ("failure", "error"):
                    self.outcomes[ev["id"]].subFailures.append(
                        (ev["description"], ev["outcome"], ev["text"]))
            elif kind == "duration":
                self.outcomes[ev["id"]].seconds = ev["seconds"]
            elif kind == "orphan":
                match = _SETUP_SCOPE_RE.match(ev["description"])
                scopeIds = []
                if match is not None:
                    prefix = match.group("scope") + "."
                    scopeIds = [tid for tid, out in self.outcomes.items()
                                if tid.startswith(prefix) and out.main is None]
                for tid in scopeIds:
                    self.outcomes[tid].attributed = (ev["outcome"], ev["text"])
                if not scopeIds:
                    self.unattributed.append(ev)

    def describeChild(self) -> str:
        """Name the child and its exit status, for error messages."""
        code = self.returnCode
        status = f"exit code {code}"
        if code is not None and code < 0:
            status = f"killed by signal {-code}"
        return (f"subprocess running {self.moduleName} ({len(self.testIds)} tests) "
                f"ended with {status}")


class _ReplayedTest(unittest.TestCase):
    """Stand-in in the parent for one real test; reports the child's outcome for it."""

    def __init__(self, moduleRun: _ModuleRun, original: unittest.TestCase) -> None:
        # "runTest" is the one method name TestCase accepts without the method existing.
        super().__init__("runTest")
        self._moduleRun = moduleRun
        self._original = original

    # Intent: look exactly like the real test in every report.
    def id(self) -> str:
        return self._original.id()

    def __str__(self) -> str:
        return str(self._original)

    def __repr__(self) -> str:
        return f"<subprocess replay of {self._original!r}>"

    def shortDescription(self) -> str | None:
        return self._original.shortDescription()

    # TestCase equality is by class and method name, which would make all stand-ins equal.
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def run(self, result: unittest.TestResult | None = None) -> unittest.TestResult:
        """Run the module's child if needed, then report this test's outcome to ``result``."""
        if result is None:
            result = self.defaultTestResult()
        # Run the child BEFORE startTest, so -b's stdout capture in the parent can't swallow it.
        self._moduleRun.ensureRun(result)
        outcome = self._moduleRun.outcomes[self.id()]
        result.startTest(self)
        try:
            self._report(result, outcome)
            if outcome.seconds is not None and hasattr(result, "addDuration"):
                result.addDuration(self, outcome.seconds)
        finally:
            result.stopTest(self)
        return result

    def _report(self, result: unittest.TestResult, outcome: _TestOutcome) -> None:
        """Translate one recorded outcome into the matching TestResult call."""
        subText = "".join(f"\n--- subTest {desc} ({kind}):\n{text}"
                          for desc, kind, text in outcome.subFailures)
        subHasError = any(kind == "error" for _, kind, _ in outcome.subFailures)
        main = outcome.main
        if main is None and outcome.attributed is not None:
            kind, text = outcome.attributed
            if kind == "skipped":
                result.addSkip(self, text or "")
            else:
                result.addError(self, _textExcInfo(
                    "This test did not run because its class or module setup failed in the "
                    f"subprocess:\n{text}", failure=False))
        elif main is None and not outcome.subFailures:
            result.addError(self, _textExcInfo(
                f"This test produced no result: the {self._moduleRun.describeChild()}.",
                failure=False))
        elif main is None or main[0] == "success":
            # A test whose subTests failed gets no main outcome from unittest.
            if not outcome.subFailures:
                result.addSuccess(self)
            elif subHasError:
                result.addError(self, _textExcInfo(subText, failure=False))
            else:
                result.addFailure(self, _textExcInfo(subText, failure=True))
        elif main[0] == "failure":
            result.addFailure(self, _textExcInfo((main[1] or "") + subText, failure=True))
        elif main[0] == "error":
            result.addError(self, _textExcInfo((main[1] or "") + subText, failure=False))
        elif main[0] == "skipped":
            result.addSkip(self, main[1] or "")
        elif main[0] == "expectedFailure":
            result.addExpectedFailure(self, _textExcInfo(main[1] or "", failure=True))
        elif main[0] == "unexpectedSuccess":
            result.addUnexpectedSuccess(self)
        else:
            raise ValueError(f"Unknown outcome {main[0]!r} recorded for {self.id()}")


class _SubprocessReport:
    """Holder for a child problem that belongs to no single test (like unittest's own
    ``_ErrorHolder`` for setUpClass errors). Reported with addError/addSkip directly."""

    failureException = None

    def __init__(self, description: str) -> None:
        self.description = description

    def id(self) -> str:
        return self.description

    def __str__(self) -> str:
        return self.description

    def shortDescription(self) -> None:
        return None

    def countTestCases(self) -> int:
        return 0

    def __call__(self, result: unittest.TestResult) -> None:
        return None


class _ModuleEpilogue:
    """Last item of a module's stand-in suite: reports child problems not tied to a test,
    and a child exit code that contradicts the recorded outcomes (a crash)."""

    def __init__(self, moduleRun: _ModuleRun) -> None:
        self._moduleRun = moduleRun

    def countTestCases(self) -> int:
        return 0

    def __call__(self, result: unittest.TestResult) -> None:
        run = self._moduleRun
        run.ensureRun(result)
        for ev in run.unattributed:
            holder = _SubprocessReport(f"{ev['description']} [in subprocess]")
            # Default arguments bind this iteration's holder and event to the lambda.
            if ev["outcome"] == "skipped":
                _reportOutsideTest(result, lambda h=holder, e=ev: result.addSkip(
                    h, e["text"] or ""))
            else:
                _reportOutsideTest(result, lambda h=holder, e=ev: result.addError(
                    h, _textExcInfo(e["text"] or "", failure=False)))
        expectedCode = 0 if run.childSucceeded else 1
        if run.returnCode != expectedCode:
            holder = _SubprocessReport(f"{run.moduleName} [subprocess exit]")
            message = (f"The {run.describeChild()}, but its recorded results imply exit code "
                       f"{expectedCode}. It probably crashed; see the output above.")
            _reportOutsideTest(result, lambda: result.addError(
                holder, _textExcInfo(message, failure=False)))


def _iterTests(suite: unittest.TestSuite) -> Iterator[unittest.TestCase]:
    """Flatten nested suites into their TestCase instances, in run order."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _iterTests(item)
        else:
            yield item


def subprocessLoadTests(*, tags: Iterable[str]) -> LoadTestsHook:
    """Make a ``load_tests`` hook that runs a module's tests in one fresh subprocess.

    Use it as the last line of every test module::

        load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})

    unittest calls the hook whenever it loads the *whole module* (discovery, or naming the
    module on the command line). The hook receives the module's tests after ``-k`` filtering,
    and returns one stand-in per test plus an epilogue; see the module docstring.

    :param tags: The module's tags, from :py:data:`KNOWN_TAGS`; ``set()`` for none. Write
        them as a literal: ``etc/runTests.py`` reads them from the source
        (:py:func:`readDeclaredTags`). Checked here too, so a misspelled tag fails at import
        under plain unittest as well.
    :return: The hook function.
    :raises ValueError: For an unknown tag.
    """
    _validateTags(tags, "subprocessLoadTests")

    def load_tests(loader: unittest.TestLoader, standardTests: unittest.TestSuite,
                   pattern: str | None) -> unittest.TestSuite:
        del loader, pattern  # Filtering has already been applied to standardTests.
        tests = list(_iterTests(standardTests))
        if any(type(t).__module__ == "__main__" for t in tests):
            # The module was executed as a script (python test_x.py -> unittest.main()). Its
            # tests can't be re-imported by id in a child, and nothing else is running, so
            # run them here, in-process.
            return standardTests
        # unittest's own placeholders (e.g. loader._FailedTest) can't be re-loaded by id in a
        # child; they only report an error, so they stay in the parent.
        passThrough = [t for t in tests if type(t).__module__.startswith("unittest")]
        real = [t for t in tests if not type(t).__module__.startswith("unittest")]
        suite = unittest.TestSuite(passThrough)
        if real:
            moduleRun = _ModuleRun(type(real[0]).__module__, [t.id() for t in real])
            suite.addTests(_ReplayedTest(moduleRun, t) for t in real)
            suite.addTest(_ModuleEpilogue(moduleRun))
        return suite
    return load_tests


class _ForkAwareBuffer(io.StringIO):
    """The ``-b`` capture buffer in the test child; forked processes write past it.

    With ``-b``, unittest swaps ``sys.stdout``/``sys.stderr`` for StringIO buffers during each
    test and during ``setUpClass``/``setUpModule``. A process forked in the meantime inherits
    its own copy of the buffer, so everything it prints, including the traceback it prints
    when it dies, goes into a copy that nobody reads. In the process that created it, this is
    an ordinary StringIO. In a forked process, it writes to (and flushes) ``realStream``
    instead.

    :param realStream: Where forked processes' output goes: ``sys.__stdout__`` or
        ``sys.__stderr__``, which ``etc/runTests.py`` points at its log.

    Example (what :py:func:`childMain` arranges)::

        buf = _ForkAwareBuffer(sys.__stderr__)
        sys.stderr = buf
        print("captured", file=sys.stderr)        # in buf.getvalue()
        # ...in a child forked now: print(..., file=sys.stderr) reaches the real stderr.
    """

    def __init__(self, realStream: TextIO) -> None:
        super().__init__()
        self._ownerPid = os.getpid()
        self._realStream = realStream

    def write(self, s: str) -> int:
        """Capture ``s`` in the creating process; pass it to the real stream in a fork."""
        if os.getpid() != self._ownerPid:
            return self._realStream.write(s)
        return super().write(s)

    def flush(self) -> None:
        """Flush the real stream too, in a forked process (it may exit with ``os._exit``)."""
        if os.getpid() != self._ownerPid:
            self._realStream.flush()
        super().flush()


def _flushRealStreams() -> None:
    """Flush the process's real stdout/stderr (an ``os.register_at_fork`` ``before`` hook).

    A forked process flushes the real streams through :py:class:`_ForkAwareBuffer`. Any text
    still sitting in their buffers at the fork would then be written twice, once by each
    process, so it is flushed before every fork.
    """
    for stream in (sys.__stdout__, sys.__stderr__):
        if stream is not None:
            try:
                stream.flush()
            except (OSError, ValueError):
                pass  # A closed or broken stream has nothing to duplicate.


def _makeChildResultClass(eventFile: TextIO, requestedIds: set[str]) \
        -> type[unittest.TextTestResult]:
    """Build the child's result class, which records every outcome as a JSON line."""

    class _ChildResult(unittest.TextTestResult):
        """A TextTestResult (writing to /dev/null) that also logs events to ``eventFile``.

        Its ``-b`` capture buffers are :py:class:`_ForkAwareBuffer` objects.
        """

        def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
            super().__init__(*args, **kwargs)
            # TestResult._setupStdout creates plain StringIO buffers only if these are None,
            # and uses them only when buffer is on (the runner sets that after construction).
            if sys.__stdout__ is not None and sys.__stderr__ is not None:
                self._stdout_buffer = _ForkAwareBuffer(sys.__stdout__)
                self._stderr_buffer = _ForkAwareBuffer(sys.__stderr__)

        def _emit(self, **event: object) -> None:
            # One line per event, flushed, so a crash keeps everything recorded before it.
            eventFile.write(json.dumps(event) + "\n")
            eventFile.flush()

        def _outcome(self, test: unittest.TestCase, outcome: str, text: str | None) -> None:
            testId = test.id()
            parent = getattr(test, "test_case", None)  # set on unittest's _SubTest objects
            if testId in requestedIds:
                self._emit(kind="outcome", id=testId, outcome=outcome, text=text)
            elif parent is not None and parent.id() in requestedIds:
                self._emit(kind="subtest", id=parent.id(), description=str(test),
                           outcome=outcome, text=text)
            else:
                self._emit(kind="orphan", description=str(test), outcome=outcome, text=text)

        def addSuccess(self, test: unittest.TestCase) -> None:
            super().addSuccess(test)
            self._outcome(test, "success", None)

        def addFailure(self, test: unittest.TestCase, err) -> None:  # noqa: ANN001
            super().addFailure(test, err)
            self._outcome(test, "failure", self.failures[-1][1])

        def addError(self, test: unittest.TestCase, err) -> None:  # noqa: ANN001
            super().addError(test, err)
            self._outcome(test, "error", self.errors[-1][1])

        def addSkip(self, test: unittest.TestCase, reason: str) -> None:
            super().addSkip(test, reason)
            self._outcome(test, "skipped", reason)

        def addExpectedFailure(self, test: unittest.TestCase, err) -> None:  # noqa: ANN001
            super().addExpectedFailure(test, err)
            self._outcome(test, "expectedFailure", self.expectedFailures[-1][1])

        def addUnexpectedSuccess(self, test: unittest.TestCase) -> None:
            super().addUnexpectedSuccess(test)
            self._outcome(test, "unexpectedSuccess", None)

        def addSubTest(self, test: unittest.TestCase, subtest: unittest.TestCase,
                       err) -> None:  # noqa: ANN001
            super().addSubTest(test, subtest, err)
            if err is not None:
                isFailure = issubclass(err[0], test.failureException)
                text = (self.failures if isFailure else self.errors)[-1][1]
                self._emit(kind="subtest", id=test.id(), description=str(subtest),
                           outcome="failure" if isFailure else "error", text=text)

        def addDuration(self, test: unittest.TestCase, elapsed: float) -> None:
            super().addDuration(test, elapsed)
            if test.id() in requestedIds:
                self._emit(kind="duration", id=test.id(), seconds=elapsed)

    return _ChildResult


def childMain(argv: list[str]) -> None:
    """Entry point of the child process started by a stand-in (not for direct use).

    :param argv: ``[eventsPath, "1" or "0" (buffer), testId, testId, ...]``.
    """
    eventsPath, buffer, testIds = argv[0], argv[1] == "1", argv[2:]
    os.register_at_fork(before=_flushRealStreams)
    # Loading by full test id bypasses load_tests, so the tests really run here.
    suite = unittest.defaultTestLoader.loadTestsFromNames(testIds)
    with open(eventsPath, "w", encoding="utf-8") as eventFile, \
            open(os.devnull, "w", encoding="utf-8") as devnull:
        runner = unittest.TextTestRunner(
            stream=devnull, verbosity=0, buffer=buffer,
            # Intent: same warning filter as `python -m unittest` (unittest.main's default).
            warnings=None if sys.warnoptions else "default",
            resultclass=_makeChildResultClass(eventFile, set(testIds)))
        result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
