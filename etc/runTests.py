#!/usr/bin/env python3
"""Run BPReveal's unit tests (test/unit), or a chosen subset, and print a short report.

Made with an AI tool (Claude Code, Opus 5.5), 2026-11-24.

Examples (run from anywhere; paths are found relative to this file)::

    etc/runTests.py --fast --no-gpu        # quick check that never touches the GPU
    etc/runTests.py --all                  # everything (about 6 min on an RTX 3090 Ti)
    etc/runTests.py prepareBed slurm       # a test directory, and tools/test_slurm.py
    etc/runTests.py prepareBed.test_prepareBed.TestResizeModeNone   # one class
    etc/runTests.py -k Pisa                # every test whose id contains "Pisa"
    etc/runTests.py --failed -v            # rerun the last run's failures, with locations
    etc/runTests.py --plots                # the figure-making tests; keeps the figures
    etc/runTests.py --list --gpu           # show what would run, without running it

Choosing tests
--------------
Selection flags ADD tests: ``--all``, ``--fast``, ``--schema``, ``--gpu``, ``--plots``,
``--failed``, ``-k`` and test names. ``--no-gpu`` REMOVES the GPU modules from whatever was
selected, and hides the GPU from the rest (``CUDA_VISIBLE_DEVICES=""``). So:

- ``--fast --no-gpu`` is the fast tests that don't use the GPU;
- ``--schema --plots`` is both groups;
- ``--fast --gpu`` is the fast tests *plus* every GPU test, not just the fast GPU tests.

With no selection flag the script prints its help. The tags behind ``--fast``, ``--gpu``,
``--plots`` and ``--schema`` are declared on each test module's last line, e.g.
``load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})``. ``suiteSetup.py``
says what each tag means.

A test name is one of:

- a directory under test/unit (``tools``);
- a module (``tools.test_slurm``, ``test_slurm`` or just ``slurm``);
- a class or test id (``tools.test_slurm.TestSlurm``, ``tools.test_slurm.TestSlurm.test_x``);
- a path (``test/unit/tools/test_slurm.py`` or ``test/unit/tools``).

Output
------
The screen gets one line per module as it finishes, then the failing tests, then totals.
``--verbose`` adds, for each failure, the ``file:line`` in the test code where it failed (the
deepest frame inside test/unit, so for an error raised in src/ it is the test's call into
src/) and the exception's message line.

Everything else goes to the log, ``test/output/<date>_<commit>/log.txt``, whose path is
printed first: unittest's full report with tracebacks, captured output, TensorFlow's chatter,
and the output of the bin/ tools the tests run. ``tail -f`` it to watch a slow module. The
directory name gets ``-dirty`` when the checkout has uncommitted changes, and ``_2``, ``_3``...
for later runs on the same day and commit. The run directory also holds:

- ``failed.txt``: the failures, read by ``--failed``;
- ``run.txt``: the command line, commit, GPU, and which ``bpreveal`` package was tested;
- ``figures/``: with ``--plots``, the figures for review.

``test/output/latest`` points at the newest run. ``test/output/moduleTimes.json`` holds each
module's last full-module run time, which ``--list`` shows.

Modules run one at a time, each in its own subprocess (see ``test/unit/suiteSetup.py``), fast
modules first. Exit status: 0 if every selected test passed, 1 if any failed, 2 for bad
arguments or nothing selected, 130 if interrupted.
"""
import argparse
import dataclasses
import datetime
import difflib
import fnmatch
import importlib
import importlib.util
import inspect
import json
import os
import re
import socket
import subprocess
import sys
import time
import types
import unittest
from collections.abc import Callable, Iterable
from typing import TextIO

REPO_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SUITE_DIR: str = os.path.join(REPO_DIR, "test", "unit")
DEFAULT_OUTPUT_DIR: str = os.path.join(REPO_DIR, "test", "output")

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130

# Outcome names used in RunResult.records and the reports.
PASSED, FAILED, ERROR, SKIPPED = "passed", "failed", "error", "skipped"
EXPECTED_FAILURE, UNEXPECTED_SUCCESS = "expected failure", "unexpected success"
BAD_OUTCOMES = (FAILED, ERROR, UNEXPECTED_SUCCESS)


class UsageError(Exception):
    """A problem with the command line or the selection, reported without a traceback."""


# ------------------------------------------------------------------------------------------
# Finding and selecting test modules (no test module is imported here)
# ------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SuiteModule:
    """One test module, as found on disk.

    :ivar name: Dotted name relative to the suite directory, e.g. ``"tools.test_slurm"``.
    :ivar path: Absolute path of the module's file.
    :ivar tags: The tags declared on its ``load_tests`` hook line, e.g. ``{"gpu", "slow"}``.
    """

    name: str
    path: str
    tags: frozenset[str]

    @property
    def fast(self) -> bool:
        """True unless the module is tagged ``slow``."""
        return "slow" not in self.tags


@dataclasses.dataclass
class Selected:
    """A module chosen to run, and which of its tests.

    :ivar module: The module.
    :ivar patterns: None to run the whole module. Otherwise unittest ``testNamePatterns``
        (fnmatch patterns matched against full test ids ``module.Class.method``); a test runs
        if it matches any of them.
    :ivar namedTests: Class or test ids given on the command line for this module, so that a
        name matching no test can be reported.
    """

    module: SuiteModule
    patterns: list[str] | None
    namedTests: list[str] = dataclasses.field(default_factory=list)


def scanModules(suiteDir: str, readTags: Callable[[str], frozenset[str]]) -> list[SuiteModule]:
    """Find the modules unittest discovery would load, and read their tags.

    Like discovery, this looks at ``test*.py`` files in ``suiteDir`` and in subdirectories
    that are packages (have an ``__init__.py``).

    :param suiteDir: The suite's top directory (normally test/unit).
    :param readTags: ``suiteSetup.readDeclaredTags``; raises ValueError for a module whose
        hook line is missing or unreadable.
    :return: The modules, sorted by name.
    :raises UsageError: If any module's tags can't be read (all such modules are listed).
    """
    found: list[SuiteModule] = []
    problems: list[str] = []
    for dirpath, dirnames, filenames in os.walk(suiteDir):
        dirnames[:] = [d for d in dirnames if not d.startswith((".", "__"))
                       and os.path.exists(os.path.join(dirpath, d, "__init__.py"))]
        for fname in filenames:
            if fnmatch.fnmatch(fname, "test*.py"):
                path = os.path.join(dirpath, fname)
                name = os.path.relpath(path, suiteDir)[:-3].replace(os.sep, ".")
                try:
                    found.append(SuiteModule(name, path, readTags(path)))
                except ValueError as exc:
                    problems.append(str(exc))
    if problems:
        raise UsageError("cannot read the tags of every test module:\n  "
                         + "\n  ".join(sorted(problems)))
    return sorted(found, key=lambda m: m.name)


def _topLevelClasses(path: str) -> set[str]:
    """Names of the classes defined at the top level of a Python file (read, not imported)."""
    import ast  # noqa: PLC0415  (only needed for named tests)
    with open(path, "r", encoding="utf-8") as fp:
        tree = ast.parse(fp.read(), path)
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


def resolveName(name: str, modules: list[SuiteModule], suiteDir: str) \
        -> list[tuple[SuiteModule, str | None]]:
    """Turn one command-line test name into modules (whole) or a module and a test id.

    :param name: A directory, module, class or test id, or a path; see the module docstring.
    :param modules: Every module in the suite.
    :param suiteDir: The suite's top directory, for paths given relative to it.
    :return: ``(module, None)`` for whole modules, or ``(module, testId)`` for a class or
        test inside a module.
    :raises UsageError: If nothing matches; the message suggests close matches.
    """
    def whole(chosen: Iterable[SuiteModule]) -> list[tuple[SuiteModule, str | None]]:
        return [(m, None) for m in chosen]

    if os.sep in name or name.endswith(".py"):
        for base in (os.getcwd(), suiteDir):
            path = os.path.abspath(os.path.join(base, name))
            if os.path.isdir(path):
                hits = whole(m for m in modules if m.path.startswith(path.rstrip(os.sep) + os.sep))
            else:
                hits = whole(m for m in modules if m.path == path)
            if hits:
                return hits
        raise UsageError(f"{name}: no test module at that path")

    byName = {m.name: m for m in modules}
    if name in byName:
        return whole([byName[name]])
    inPackage = whole(m for m in modules if m.name.startswith(name + "."))
    if inPackage:
        return inPackage
    byBase = whole(m for m in modules if m.name.rsplit(".", 1)[-1] in (name, "test_" + name))
    if byBase:
        return byBase
    for module in modules:
        if name.startswith(module.name + "."):
            className = name[len(module.name) + 1:].split(".")[0]
            classes = _topLevelClasses(module.path)
            if className not in classes:
                close = difflib.get_close_matches(className, sorted(classes), n=3)
                hint = f" Did you mean {', '.join(close)}?" if close else ""
                raise UsageError(f"{name}: {module.name} has no class {className}.{hint}")
            return [(module, name)]

    packages = {m.name.rsplit(".", i)[0] for m in modules for i in range(1, m.name.count(".") + 1)}
    shortNames = {m.name.rsplit(".", 1)[-1] for m in modules}
    close = difflib.get_close_matches(name, sorted(byName.keys() | packages | shortNames), n=3)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    raise UsageError(f"{name}: no test directory, module or test by that name.{hint}")


def kPatternToFnmatch(pattern: str) -> str:
    """Convert a ``-k`` value the way unittest does: a substring unless it has a ``*``."""
    return pattern if "*" in pattern else f"*{pattern}*"


def selectTests(modules: list[SuiteModule], args: argparse.Namespace, suiteDir: str,
                failedNames: Iterable[str] = ()) -> tuple[list[Selected], list[SuiteModule]]:
    """Apply the selection flags: the selectors' union, minus GPU modules for --no-gpu.

    :param modules: Every module in the suite.
    :param args: Parsed command line (all, fast, schema, gpu, plots, names, patterns, no_gpu).
    :param suiteDir: The suite's top directory.
    :param failedNames: Test names from the last run's failed.txt (for --failed). Names that
        no longer exist are skipped silently.
    :return: ``(selection, removedByNoGpu)``. The selection is ordered fast modules first,
        then by name.
    """
    whole: set[str] = set()
    partial: dict[str, list[str]] = {}
    named: dict[str, list[str]] = {}

    def addWhole(chosen: Iterable[SuiteModule]) -> None:
        whole.update(m.name for m in chosen)

    def addName(name: str, strict: bool) -> None:
        try:
            hits = resolveName(name, modules, suiteDir)
        except UsageError:
            if strict:
                raise
            return
        for module, testId in hits:
            if testId is None:
                whole.add(module.name)
            else:
                # The id itself (a test), or anything below it (a class's tests).
                partial.setdefault(module.name, []).extend([testId, testId + ".*"])
                named.setdefault(module.name, []).append(testId)

    if args.all:
        addWhole(modules)
    if args.fast:
        addWhole(m for m in modules if m.fast)
    for flag in ("schema", "gpu", "plots"):
        if getattr(args, flag):
            addWhole(m for m in modules if flag in m.tags)
    for name in args.names:
        addName(name, strict=True)
    for name in failedNames:
        addName(name, strict=False)
    for pattern in args.patterns or []:
        for module in modules:
            partial.setdefault(module.name, []).append(kPatternToFnmatch(pattern))

    chosen = [m for m in modules if m.name in whole or m.name in partial]
    removed: list[SuiteModule] = []
    if args.no_gpu:
        removed = [m for m in chosen if "gpu" in m.tags]
        chosen = [m for m in chosen if "gpu" not in m.tags]
    chosen.sort(key=lambda m: (not m.fast, m.name))
    return ([Selected(m, None if m.name in whole else partial[m.name], named.get(m.name, []))
             for m in chosen], removed)


def rerunName(testId: str, moduleNames: set[str]) -> str | None:
    """Turn a reported test id into a name ``--failed`` can select, or None.

    Real test ids are kept. Reports that belong to no single test become the module or class
    they name: ``"x.test_y [subprocess exit]"`` -> ``x.test_y``, ``"tearDownClass
    (x.test_y.TestZ) [in subprocess]"`` -> ``x.test_y.TestZ``, an import failure -> the
    module. The runner's GPU check maps to None (nothing to rerun).
    """
    failedImport = "unittest.loader._FailedTest."
    if testId.startswith(failedImport):
        candidate = testId[len(failedImport):]
    elif " " in testId:
        inParens = re.search(r"\(([\w.]+)\)", testId)
        candidate = inParens.group(1) if inParens else testId.split()[0]
    else:
        candidate = testId
    if candidate in moduleNames or any(candidate.startswith(n + ".") for n in moduleNames):
        return candidate
    return None


# ------------------------------------------------------------------------------------------
# Describing a failure in one line (for --verbose)
# ------------------------------------------------------------------------------------------

_FRAME_RE = re.compile(r'^\s+File "(?P<path>[^"]+)", line (?P<line>\d+)')
_SUBTEST_SPLIT_RE = re.compile(r"^--- subTest .*\((?:failure|error)\):$", re.MULTILINE)
_CHAIN_LINES = ("During handling of the above exception, another exception occurred:",
                "The above exception was the direct cause of the following exception:")
_TRACEBACK_HEADER = "Traceback (most recent call last):"
MAX_MESSAGE_CHARS = 200


@dataclasses.dataclass
class FailureSummary:
    """Where a test failed, for one line of the screen report.

    :ivar path: File of the deepest traceback frame inside the suite directory, or None.
    :ivar line: Line number in ``path``, or None.
    :ivar message: The exception line (``AssertionError: 1 != 2``) or, when there is no
        traceback, the first line of the report, cut to MAX_MESSAGE_CHARS.
    :ivar otherSubtests: How many more failing subTests the report holds.
    """

    path: str | None
    line: int | None
    message: str
    otherSubtests: int = 0


def _isInside(path: str, directory: str) -> bool:
    """True if ``path`` is inside ``directory`` (after resolving symlinks)."""
    return os.path.realpath(path).startswith(os.path.realpath(directory) + os.sep)


def _summarizeOneTraceback(text: str, suiteDir: str) -> tuple[str | None, int | None, str]:
    """Location and exception line of one report (one test, or one of its subTests).

    For a chained exception, the last link (the exception the test saw) is used. Within it,
    the frames are read up to the first unindented line, which is the exception line, so a
    traceback quoted inside the exception's message (e.g. a tool's stderr in an assertion
    message) is not mistaken for the test's own.
    """
    lines = text.splitlines()
    chainStarts = [i for i, ln in enumerate(lines) if ln.strip() in _CHAIN_LINES]
    if chainStarts:
        lines = lines[chainStarts[-1] + 1:]
    start = next((i for i, ln in enumerate(lines) if ln.strip() == _TRACEBACK_HEADER), None)
    if start is None:
        message = next((ln.strip() for ln in lines
                        if ln.strip() and not ln.startswith("suiteSetup.SubprocessTest")), "")
        return None, None, message[:MAX_MESSAGE_CHARS]
    path, lineNo, message = None, None, ""
    for ln in lines[start + 1:]:
        if not ln.strip() or ln[0] in " \t":
            frame = _FRAME_RE.match(ln)
            if frame and _isInside(frame["path"], suiteDir):
                path, lineNo = frame["path"], int(frame["line"])
            continue
        message = ln.strip()
        break
    return path, lineNo, message[:MAX_MESSAGE_CHARS]


def summarizeFailure(text: str, suiteDir: str) -> FailureSummary:
    """Summarize a failure report (as stored in TestResult.failures/errors) in one line.

    A replayed test whose subTests failed has one report per failing subTest, separated by
    ``--- subTest ... (failure):`` lines; the first report with a traceback is summarized
    and the rest are counted.

    :param text: The formatted report.
    :param suiteDir: The suite's top directory; the location is the deepest frame inside it.
    :return: The summary. ``path``/``line`` are None when no frame is inside the suite.
    """
    pieces = [p for p in _SUBTEST_SPLIT_RE.split(text) if p.strip()]
    withTraceback = [p for p in pieces if _TRACEBACK_HEADER in p]
    chosen = (withTraceback or pieces or [text])[0]
    nReports = len(withTraceback) if withTraceback else 1
    path, lineNo, message = _summarizeOneTraceback(chosen, suiteDir)
    return FailureSummary(path, lineNo, message, max(0, nReports - 1))


def testDefinition(testId: str) -> tuple[str | None, int | None]:
    """File and ``def`` line of a test (or class, or module) id, from the imported modules.

    Used when a failure's traceback has no frame inside the suite (a child that crashed,
    say). Returns ``(None, None)`` if the id names nothing that is loaded.
    """
    parts = testId.split(".")
    for cut in range(len(parts), 0, -1):
        module = sys.modules.get(".".join(parts[:cut]))
        if module is not None:
            break
    else:
        return None, None
    target: object = module
    for attr in parts[cut:]:
        nxt = getattr(target, attr, None)
        if nxt is None:
            break
        target = nxt
    try:
        sourceFile = inspect.getsourcefile(target)  # type: ignore[arg-type]
        lineNo = inspect.getsourcelines(target)[1]  # type: ignore[arg-type]
    except (TypeError, OSError):
        return getattr(module, "__file__", None), None
    return sourceFile, (lineNo or None)


def displayPath(path: str) -> str:
    """``path`` relative to the working directory if it is inside it, else absolute."""
    absPath = os.path.abspath(path)
    return os.path.relpath(absPath) if _isInside(absPath, os.getcwd()) else absPath


# ------------------------------------------------------------------------------------------
# Information about the checkout and the bpreveal under test
# ------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Checkout:
    """A directory and the git commit it is at.

    :ivar path: The git top-level directory, or the directory itself if it isn't in git.
    :ivar commit: Short commit hash, or None if not in git.
    :ivar dirty: True if tracked files have uncommitted changes.
    """

    path: str
    commit: str | None
    dirty: bool

    def describe(self) -> str:
        """e.g. ``/bigscratch/bpreveal (3be9c14 + uncommitted changes)``."""
        if self.commit is None:
            return f"{self.path} (not a git checkout)"
        return f"{self.path} ({self.commit}{' + uncommitted changes' if self.dirty else ''})"


def describeCheckout(path: str) -> Checkout:
    """Read-only git queries (``--no-optional-locks``, so not even the index is touched)."""
    def git(*gitArgs: str) -> str | None:
        try:
            proc = subprocess.run(["git", "--no-optional-locks", "-C", path, *gitArgs],
                                  capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    if top is None:
        return Checkout(path, None, False)
    status = git("status", "--porcelain", "--untracked-files=no")
    return Checkout(top, git("rev-parse", "--short", "HEAD"), bool(status))


def findBpreveal() -> str | None:
    """Where ``import bpreveal`` would come from, found without importing it."""
    try:
        spec = importlib.util.find_spec("bpreveal")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    locations = list(spec.submodule_search_locations or [])
    if locations:
        return os.path.realpath(locations[0])
    return os.path.realpath(os.path.dirname(spec.origin)) if spec.origin else None


def gpuName() -> str:
    """Name(s) of the visible NVIDIA GPU(s), or ``"none found"``."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return "none found"
    names = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return ", ".join(names) if names else "none found"


# ------------------------------------------------------------------------------------------
# Run directory, failed.txt, latest link and module times
# ------------------------------------------------------------------------------------------

def makeRunDir(outputDir: str, checkout: Checkout) -> str:
    """Create ``<outputDir>/<date>_<commit>[-dirty][_N]`` and return its path."""
    ident = (checkout.commit or "nogit") + ("-dirty" if checkout.dirty else "")
    base = os.path.join(outputDir, f"{datetime.date.today().isoformat()}_{ident}")
    path, n = base, 1
    while True:
        try:
            os.makedirs(path)
            return path
        except FileExistsError:
            n += 1
            path = f"{base}_{n}"


def pointLatestAt(outputDir: str, runDir: str) -> None:
    """Make ``<outputDir>/latest`` a symlink to ``runDir`` (replaced atomically)."""
    link = os.path.join(outputDir, "latest")
    tmpLink = os.path.join(outputDir, f".latest.{os.getpid()}")
    try:
        os.symlink(os.path.basename(runDir), tmpLink)
        os.replace(tmpLink, link)
    except OSError:
        if os.path.lexists(tmpLink):
            os.unlink(tmpLink)


def readLastFailed(outputDir: str) -> tuple[str, list[str]]:
    """Return ``(runDir, names)`` from the newest run's failed.txt.

    :raises UsageError: If there is no previous run.
    """
    runDir = os.path.realpath(os.path.join(outputDir, "latest"))
    path = os.path.join(runDir, "failed.txt")
    if not os.path.exists(path):
        raise UsageError(f"--failed: no previous run found ({path} does not exist)")
    with open(path, "r", encoding="utf-8") as fp:
        names = [ln.strip() for ln in fp if ln.strip() and not ln.startswith("#")]
    return runDir, names


def loadTimes(outputDir: str) -> dict[str, dict]:
    """``{module: {"seconds", "date", "commit", "gpuHidden"}}`` from moduleTimes.json."""
    try:
        with open(os.path.join(outputDir, "moduleTimes.json"), "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def saveTimes(outputDir: str, newTimes: dict[str, dict]) -> None:
    """Merge ``newTimes`` into moduleTimes.json (re-read first, so parallel runs mostly keep
    each other's entries) and write it atomically."""
    times = loadTimes(outputDir)
    times.update(newTimes)
    tmpPath = os.path.join(outputDir, f".moduleTimes.{os.getpid()}.json")
    with open(tmpPath, "w", encoding="utf-8") as fp:
        json.dump(times, fp, indent=1, sort_keys=True)
    os.replace(tmpPath, os.path.join(outputDir, "moduleTimes.json"))


def formatSeconds(seconds: float) -> str:
    """``12.3 s`` under a minute, else ``5 min 49 s``."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    return f"{int(seconds // 60)} min {int(round(seconds % 60))} s"


# ------------------------------------------------------------------------------------------
# Running
# ------------------------------------------------------------------------------------------

class _LogStream:
    """The stream interface TextTestResult needs (write/writeln/flush), flushed on every
    write so the log interleaves correctly with output the test subprocesses write to it."""

    def __init__(self, fp: TextIO) -> None:
        self.fp = fp

    def write(self, text: str) -> None:
        self.fp.write(text)
        self.fp.flush()

    def writeln(self, text: str = "") -> None:
        self.write(text + "\n")

    def flush(self) -> None:
        self.fp.flush()




class _ModuleImportFailure:
    """Stands in for a module that could not be imported, so the failure is reported as an
    ERROR (like discovery's ``_FailedTest``) instead of stopping the run."""

    failureException = None

    def __init__(self, moduleName: str) -> None:
        self.moduleName = moduleName

    def id(self) -> str:
        return f"{self.moduleName} [import failed]"

    def __str__(self) -> str:
        return self.id()

    def shortDescription(self) -> None:
        return None


class RunResult(unittest.TextTestResult):
    """unittest's verbose report, written to the log, plus a record per outcome.

    :ivar records: ``(outcome, test, text)`` in the order reported. ``outcome`` is one of
        PASSED, FAILED, ERROR, SKIPPED, EXPECTED_FAILURE, UNEXPECTED_SUCCESS; ``text`` is the
        formatted traceback for FAILED and ERROR, the reason for SKIPPED, else None.
    """

    def __init__(self, logStream: _LogStream) -> None:
        super().__init__(logStream, True, 2)  # type: ignore[arg-type]  (duck-typed stream)
        self.records: list[tuple[str, object, str | None]] = []

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.records.append((PASSED, test, None))

    def addFailure(self, test: unittest.TestCase, err) -> None:  # noqa: ANN001
        super().addFailure(test, err)
        self.records.append((FAILED, test, self.failures[-1][1]))

    def addError(self, test: unittest.TestCase, err) -> None:  # noqa: ANN001
        super().addError(test, err)
        self.records.append((ERROR, test, self.errors[-1][1]))

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self.records.append((SKIPPED, test, reason))

    def addExpectedFailure(self, test: unittest.TestCase, err) -> None:  # noqa: ANN001
        super().addExpectedFailure(test, err)
        self.records.append((EXPECTED_FAILURE, test, None))

    def addUnexpectedSuccess(self, test: unittest.TestCase) -> None:
        super().addUnexpectedSuccess(test)
        self.records.append((UNEXPECTED_SUCCESS, test, None))


def countOutcomes(records: Iterable[tuple[str, object, str | None]]) -> dict[str, int]:
    """``{outcome: count}`` for the given records."""
    counts: dict[str, int] = {}
    for outcome, _, _ in records:
        counts[outcome] = counts.get(outcome, 0) + 1
    return counts


def describeCounts(counts: dict[str, int]) -> str:
    """e.g. ``14 passed, 1 failed, 2 errors`` (zero counts left out)."""
    words = []
    for outcome, singular, plural in ((PASSED, "passed", "passed"),
                                      (FAILED, "failed", "failed"),
                                      (ERROR, "error", "errors"),
                                      (UNEXPECTED_SUCCESS, "unexpected success",
                                       "unexpected successes"),
                                      (SKIPPED, "skipped", "skipped"),
                                      (EXPECTED_FAILURE, "expected failure",
                                       "expected failures")):
        n = counts.get(outcome, 0)
        if n:
            words.append(f"{n} {singular if n == 1 else plural}")
    return ", ".join(words) if words else "no tests"


@dataclasses.dataclass
class ModuleRun:
    """What happened to one selected module."""

    selected: Selected
    seconds: float
    records: list[tuple[str, object, str | None]]

    @property
    def status(self) -> str:
        """``ok``, ``FAIL`` (any failure) or ``ERROR`` (errors only)."""
        counts = countOutcomes(self.records)
        if counts.get(FAILED) or counts.get(UNEXPECTED_SUCCESS):
            return "FAIL"
        return "ERROR" if counts.get(ERROR) else "ok"


class Screen:
    """The short report: the terminal the runner was started from, kept open after file
    descriptors 1 and 2 are pointed at the log. Everything said here is also logged."""

    def __init__(self, tty: TextIO, log: _LogStream) -> None:
        self.tty = tty
        self.log = log
        self.interactive = bool(getattr(tty, "isatty", lambda: False)())

    def say(self, text: str = "") -> None:
        self.tty.write(text + "\n")
        self.tty.flush()
        self.log.writeln(text)

    def progress(self, text: str) -> None:
        """A placeholder line, overwritten by the next say() (terminals only)."""
        if self.interactive:
            self.tty.write(text + "\r")
            self.tty.flush()

    def clearProgress(self) -> None:
        if self.interactive:
            self.tty.write("\x1b[K")


def moduleLine(run: ModuleRun, nameWidth: int) -> str:
    """One screen line per module: status, time, name, counts."""
    return (f"{run.status:<5} {formatSeconds(run.seconds):>9}  "
            f"{run.selected.module.name:<{nameWidth}}  {describeCounts(countOutcomes(run.records))}")


def runModule(sel: Selected, result: RunResult) -> ModuleRun:
    """Import one module, load its selected tests through its subprocess hook, and run them.

    :param sel: The module and which of its tests.
    :param result: Shared result; this module's records are appended to it.
    :return: The module's records and wall time (parent import, child process, replay).
    """
    first = len(result.records)
    start = time.monotonic()
    try:
        module = importlib.import_module(sel.module.name)
    except Exception:  # noqa: BLE001  (any import-time failure is a test error, as in discovery)
        # Reported like a test (startTest/stopTest), as discovery's _FailedTest is: with
        # buffering on, addError needs the capture buffer that startTest sets up.
        holder = _ModuleImportFailure(sel.module.name)
        excInfo = sys.exc_info()
        result.startTest(holder)  # type: ignore[arg-type]
        result.addError(holder, excInfo)  # type: ignore[arg-type]
        result.stopTest(holder)  # type: ignore[arg-type]
    else:
        loader = unittest.TestLoader()
        loader.testNamePatterns = sel.patterns
        suite = loader.loadTestsFromModule(module)
        if loader.errors:
            raise RuntimeError(f"loading {sel.module.name} failed:\n"
                               + "\n".join(map(str, loader.errors)))
        suite.run(result)
    return ModuleRun(sel, time.monotonic() - start, result.records[first:])


def failureLines(outcome: str, test: object, text: str | None, verbose: bool,
                 suiteDir: str) -> list[str]:
    """The screen lines for one failed test: its id and, if verbose, where and why."""
    label = {FAILED: "FAIL", ERROR: "ERROR", UNEXPECTED_SUCCESS: "UNEXPECTED SUCCESS"}[outcome]
    testId = test.id()  # type: ignore[attr-defined]
    lines = [f"  {label:<6} {testId}"]
    if not verbose:
        return lines
    summary = (summarizeFailure(text, suiteDir) if text
               else FailureSummary(None, None, "passed, but is marked expectedFailure"))
    path, lineNo = summary.path, summary.line
    if path is None:
        moduleNames = {n for n in sys.modules}
        target = rerunName(testId, moduleNames) or testId.split()[0]
        path, lineNo = testDefinition(target)
    where = "(location unknown)"
    if path is not None:
        where = displayPath(path) + (f":{lineNo}" if lineNo else "")
    extra = f"  (+{summary.otherSubtests} more failing subTests)" if summary.otherSubtests else ""
    lines.append(f"         {where}: {summary.message}{extra}")
    return lines


def runSelection(selection: list[Selected], args: argparse.Namespace, suiteDir: str,
                 outputDir: str, suiteSetup: types.ModuleType) -> int:
    """Run the selection with the screen/log split, write the run directory, return exit code."""
    checkout = describeCheckout(REPO_DIR)
    runDir = makeRunDir(outputDir, checkout)
    logPath = os.path.join(runDir, "log.txt")
    bpreveal = findBpreveal()
    expected = os.path.realpath(os.path.join(REPO_DIR, "src"))

    # Environment for the test subprocesses (they inherit it).
    if args.no_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    figureDir = None
    if args.plots:
        figureDir = os.path.join(runDir, "figures")
        os.environ["BPREVEAL_TEST_FIGURE_DIR"] = figureDir

    with open(os.path.join(runDir, "run.txt"), "w", encoding="utf-8") as fp:
        fp.write("BPReveal unit-test run, written by etc/runTests.py (made with an AI tool, "
                 "Claude Code).\n"
                 f"command:   {' '.join([sys.argv[0], *sys.argv[1:]])}\n"
                 f"started:   {datetime.datetime.now().isoformat(timespec='seconds')}\n"
                 f"host:      {socket.gethostname()}\n"
                 f"python:    {sys.executable}\n"
                 f"gpu:       {gpuName()}"
                 f"{' (hidden from the tests: CUDA_VISIBLE_DEVICES=)' if args.no_gpu else ''}\n"
                 f"tests:     {checkout.describe()}\n"
                 f"bpreveal:  {bpreveal}"
                 f"{'' if bpreveal is None else ' ' + describeCheckout(bpreveal).describe()}\n"
                 f"modules:   {' '.join(s.module.name for s in selection)}\n")

    # Point fds 1 and 2 (and so every test subprocess) at the log; keep the terminal.
    sys.stdout.flush()
    sys.stderr.flush()
    savedOut, savedErr = os.dup(1), os.dup(2)
    logFd = os.open(logPath, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(logFd, 1)
    os.dup2(logFd, 2)
    tty = os.fdopen(os.dup(savedOut), "w", buffering=1, encoding="utf-8")
    log = _LogStream(os.fdopen(logFd, "w", buffering=1, encoding="utf-8"))
    screen = Screen(tty, log)
    try:
        return _runWithScreen(selection, args, suiteDir, outputDir, suiteSetup, screen, log,
                              runDir, logPath, checkout, bpreveal, expected, figureDir)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(savedOut, 1)
        os.dup2(savedErr, 2)
        os.close(savedOut)
        os.close(savedErr)
        tty.close()


def _runWithScreen(selection: list[Selected], args: argparse.Namespace, suiteDir: str,
                   outputDir: str, suiteSetup: types.ModuleType, screen: Screen,
                   log: _LogStream, runDir: str, logPath: str, checkout: Checkout,
                   bpreveal: str | None, expected: str, figureDir: str | None) -> int:
    """The body of runSelection, once output is split between screen and log."""
    nModules = len(selection)
    screen.say(f"Running {nModules} test module{'s' if nModules != 1 else ''}"
               f"{'; the GPU is hidden from the tests' if args.no_gpu else ''}.")
    screen.say(f"  tests:    {checkout.describe()}")
    screen.say(f"  bpreveal: {bpreveal or 'NOT FOUND'}")
    if bpreveal != expected:
        screen.say(f"  WARNING: that is not this checkout's package ({expected}); the tests "
                   "here are testing other code.")
    screen.say(f"  log:      {displayPath(logPath)}")
    screen.say()

    result = RunResult(log)
    result.buffer = True  # Passed on to each module's subprocess; output lands in the log.
    runs: list[ModuleRun] = []
    notRun: list[Selected] = []
    interrupted = False
    nameWidth = max(len(s.module.name) for s in selection)
    start = time.monotonic()
    result.startTestRun()
    try:
        for i, sel in enumerate(selection):
            log.writeln(f"\n######## {sel.module.name} ########")
            screen.progress(f"{'..':<5} {'':>9}  {sel.module.name}")
            run = runModule(sel, result)
            screen.clearProgress()
            if not run.records:
                # Say so for a class or test named on the command line (a typo, say), but
                # not for every module a -k pattern happens to miss.
                if sel.namedTests:
                    screen.say(f"{'-':<5} {formatSeconds(run.seconds):>9}  "
                               f"{sel.module.name:<{nameWidth}}  no tests match "
                               f"{', '.join(sel.namedTests)}")
                continue
            runs.append(run)
            screen.say(moduleLine(run, nameWidth))
            if args.failfast and run.status != "ok":
                notRun = selection[i + 1:]
                break
    except KeyboardInterrupt:
        interrupted = True
        screen.clearProgress()
        done = {r.selected.module.name for r in runs}
        notRun = [s for s in selection if s.module.name not in done]
    finally:
        result.stopTestRun()
    elapsed = time.monotonic() - start

    # The full unittest report goes to the log.
    log.writeln("\n" + "=" * 70 + "\nFAILURES AND ERRORS (full tracebacks)\n" + "=" * 70)
    result.printErrors()

    allRecords = [rec for run in runs for rec in run.records]
    bad = [rec for rec in allRecords if rec[0] in BAD_OUTCOMES]
    counts = countOutcomes(allRecords)
    nTests = len(allRecords)

    if args.durations and runs:
        screen.say()
        screen.say("Module times, slowest first:")
        for run in sorted(runs, key=lambda r: -r.seconds):
            tags = " ".join(sorted(run.selected.module.tags))
            screen.say(f"  {formatSeconds(run.seconds):>9}  "
                       f"{run.selected.module.name:<{nameWidth}}  {tags}".rstrip())

    if bad:
        screen.say()
        screen.say(f"Failed ({len(bad)}):")
        for outcome, test, text in bad:
            for line in failureLines(outcome, test, text, args.verbose, suiteDir):
                screen.say(line)
    if notRun:
        why = "interrupted" if interrupted else "--failfast"
        screen.say()
        screen.say(f"Not run ({why}): {' '.join(s.module.name for s in notRun)}")

    # Tags drift: a module not tagged slow that took far longer than the limit probably should
    # be. Twice the limit, so ordinary timing noise near the limit doesn't nag.
    limit = 2 * suiteSetup.FAST_LIMIT_SECONDS
    overran = [r for r in runs if r.selected.patterns is None and r.selected.module.fast
               and r.seconds > limit]
    if overran:
        screen.say()
        screen.say(f"Not tagged slow, but took longer than {limit:g} s (tag them slow?): "
                   + ", ".join(f"{r.selected.module.name} ({formatSeconds(r.seconds)})"
                               for r in overran))

    screen.say()
    screen.say(f"{nTests} test{'s' if nTests != 1 else ''} in {formatSeconds(elapsed)}: "
               f"{describeCounts(counts)}.")
    screen.say(f"Log: {displayPath(logPath)}")
    if figureDir is not None:
        figures = sorted(os.listdir(figureDir)) if os.path.isdir(figureDir) else []
        screen.say(f"Figures for review ({len(figures)}): {displayPath(figureDir)}")

    # Bookkeeping for --failed and --list.
    moduleNames = {s.module.name for s in selection}
    with open(os.path.join(runDir, "failed.txt"), "w", encoding="utf-8") as fp:
        fp.write("# Tests that failed in this run; etc/runTests.py --failed reruns them.\n")
        names = [rerunName(test.id(), moduleNames) for _, test, _ in bad]  # type: ignore[attr-defined]
        fp.writelines(f"{n}\n" for n in dict.fromkeys(n for n in names if n))
    pointLatestAt(outputDir, runDir)
    today = datetime.date.today().isoformat()
    saveTimes(outputDir, {r.selected.module.name: {"seconds": round(r.seconds, 1), "date": today,
                                                   "commit": checkout.commit,
                                                   "gpuHidden": bool(args.no_gpu)}
                          for r in runs if r.selected.patterns is None})

    if interrupted:
        return EXIT_INTERRUPTED
    if nTests == 0:
        return EXIT_USAGE
    return EXIT_FAILED if bad else EXIT_OK


def printList(selection: list[Selected], removed: list[SuiteModule], outputDir: str,
              kPatterns: list[str]) -> None:
    """--list: what would run, with tags and the last measured time of each module.

    :param kPatterns: The ``-k`` values, shown for modules that run only some tests.
    """
    times = loadTimes(outputDir)
    nameWidth = max([len(s.module.name) for s in selection] + [10])
    total, untimed = 0.0, 0
    print(f"Would run {len(selection)} module{'s' if len(selection) != 1 else ''}, in this "
          "order (times are from earlier runs):")
    for sel in selection:
        entry = times.get(sel.module.name)
        if entry:
            total += entry["seconds"]
            when = formatSeconds(entry["seconds"])
        else:
            untimed += 1
            when = "?"
        tags = " ".join(sorted(sel.module.tags))
        only = ""
        if sel.patterns is not None:
            only = "  only: " + ", ".join(sel.namedTests + [f"-k {p}" for p in kPatterns])
        print(f"  {when:>9}  {sel.module.name:<{nameWidth}}  {tags:<22}{only}".rstrip())
    if removed:
        print(f"Removed by --no-gpu ({len(removed)}): {' '.join(m.name for m in removed)}")
    estimate = f"about {formatSeconds(total)}" if total else "unknown"
    print(f"Estimated time: {estimate}"
          f"{f' ({untimed} never timed)' if untimed and total else ''}.")


# ------------------------------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------------------------------

def makeParser() -> argparse.ArgumentParser:
    """The command-line parser; its help is the user's documentation."""
    parser = argparse.ArgumentParser(
        prog="runTests.py", allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Run BPReveal's unit tests (test/unit), or a subset, with a short report. "
                    "Made with an AI tool (Claude Code, Opus 5.5), 2026-11-24.",
        epilog="""\
Selection flags add tests; --no-gpu removes the GPU modules from the selection (and hides
the GPU from the rest). So --fast --no-gpu is the fast tests without the GPU, and
--fast --gpu is the fast tests plus all GPU tests. Tags are declared on each test module's
load_tests line; suiteSetup.py explains them.

examples:
  etc/runTests.py --fast --no-gpu       quick check, GPU untouched
  etc/runTests.py --all                 everything (about 6 min on an RTX 3090 Ti)
  etc/runTests.py prepareBed slurm      a test directory and a module
  etc/runTests.py --failed -v           rerun the last run's failures, with locations
  etc/runTests.py --list --gpu          what would run

The screen gets one line per module and the failing tests; tracebacks and all other output
go to test/output/<date>_<commit>/log.txt. Exit status: 0 passed, 1 failed, 2 bad
arguments or nothing selected, 130 interrupted. More in this script's docstring.""")
    sel = parser.add_argument_group("choosing tests (each adds to the selection)")
    sel.add_argument("names", nargs="*", metavar="TEST",
                     help="a test directory (tools), module (tools.test_slurm, test_slurm, "
                          "slurm), class or test id, or path")
    sel.add_argument("--all", action="store_true", help="every test")
    sel.add_argument("--fast", action="store_true",
                     help="modules not tagged slow (each takes seconds)")
    sel.add_argument("--schema", action="store_true",
                     help="the JSON schema tests (schematools, checkJson)")
    sel.add_argument("--gpu", action="store_true", help="modules that use the GPU")
    sel.add_argument("--plots", action="store_true",
                     help="modules that make figures; the figures are kept in the run "
                          "directory for you to review")
    sel.add_argument("--failed", action="store_true", help="the tests that failed last run")
    sel.add_argument("-k", dest="patterns", action="append", metavar="PATTERN",
                     help="tests whose id matches PATTERN (unittest's -k: a substring, or "
                          "a glob if it has a *); may be repeated")
    rem = parser.add_argument_group("removing tests")
    rem.add_argument("--no-gpu", action="store_true",
                     help="drop modules that use the GPU, and hide the GPU from the rest")
    out = parser.add_argument_group("output and control")
    out.add_argument("-v", "--verbose", action="store_true",
                     help="for each failure, also show file:line in the test and the error")
    out.add_argument("-x", "--failfast", action="store_true",
                     help="stop after the first module with a failure")
    out.add_argument("--list", action="store_true",
                     help="show what would run (all modules if nothing is selected); run "
                          "nothing")
    out.add_argument("--durations", action="store_true",
                     help="print each module's time, slowest first")
    out.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, metavar="DIR",
                     help="where run directories go (default: test/output)")
    out.add_argument("--suite-dir", default=DEFAULT_SUITE_DIR, metavar="DIR",
                     help="the test suite (default: test/unit; another value is for testing "
                          "this script)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, select tests, and list or run them. Returns the exit status."""
    parser = makeParser()
    args = parser.parse_args(argv)
    selectors = (args.all, args.fast, args.schema, args.gpu, args.plots, args.failed,
                 args.patterns, args.names)
    if not any(selectors) and not args.list:
        if args.no_gpu:
            parser.error("--no-gpu only removes tests from a selection; add one, "
                         "e.g. --all or --fast")
        parser.print_help()
        return EXIT_USAGE

    suiteDir = os.path.abspath(args.suite_dir)
    outputDir = os.path.abspath(args.output_dir)
    # Test modules import suiteSetup by name, so the suite directory goes on sys.path (as
    # discovery does); this must be the same suiteSetup the modules get.
    sys.path.insert(0, suiteDir)
    suiteSetup = importlib.import_module("suiteSetup")
    try:
        modules = scanModules(suiteDir, suiteSetup.readDeclaredTags)
        failedNames: list[str] = []
        if args.failed:
            lastRun, failedNames = readLastFailed(outputDir)
            if not failedNames and not any(selectors[:5] + selectors[6:]):
                print(f"The last run ({displayPath(lastRun)}) had no failures; nothing to "
                      "rerun.")
                return EXIT_OK
        if args.list and not any(selectors):
            args.all = True
        selection, removed = selectTests(modules, args, suiteDir, failedNames)
    except UsageError as exc:
        print(f"runTests.py: error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.list:
        printList(selection, removed, outputDir, args.patterns or [])
        return EXIT_OK
    if not selection:
        why = f" (--no-gpu removed {len(removed)})" if removed else ""
        print(f"runTests.py: nothing selected{why}.", file=sys.stderr)
        return EXIT_USAGE
    return runSelection(selection, args, suiteDir, outputDir, suiteSetup)


if __name__ == "__main__":
    sys.exit(main())
