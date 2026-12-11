#!/usr/bin/env python3
"""A child process that dies makes BPReveal fail promptly and leaves no processes behind.

Made with an AI tool (Claude Code, claude-opus-5-5), 2026-12-09.

Every place BPReveal starts child processes goes through ``bpreveal.internal.supervisor``.
When a child exits nonzero or is killed, the parent terminates the other children and raises
``ChildProcessError``, and a CLI tool exits 1. This is the regression test for gotcha 19
(``etc/claudeNotes/gotchas.md``): a dead interpretation batcher used to make
``interpretPisa`` stall for 600 s per stage and then exit 0 with an unreadable h5.

The three tests cover the three ways a parent waits on its children:

- **interpretPisa** (``InterpRunner``): the parent only joins; all data flows between
  children. The fault is a ``head-id`` the model doesn't have. Only a batcher can discover
  that, because the parent must not load TensorFlow, so the batcher raises ``IndexError``
  while building its explainer, after loading the model. (The real gotcha-19 batcher died at
  the same stage, on an assert in ``limitMemoryUsage``.) Meanwhile the generator blocks on
  the full input queue and the saver waits for results.
- **ThreadedBatchPredictor**: the parent submits and reads. One of two batchers is killed
  with SIGKILL, as the OOM killer would, while a backlog of results is flowing.
- **metrics.runMetrics**: the parent reads results in a loop. One of two calculators is
  killed with SIGKILL ``_KILL_DELAY`` s into a run that would take ~50 s.

Each case runs in a fresh interpreter (``python -c`` or ``bin/interpretPisa``) in a new
session, so leftover processes can be found by process group, and so TensorFlow is not loaded
in the process that forks the batchers. Each test asserts that:

1. the error comes out, and names the failed child (and the child's own error is printed);
2. it comes out quickly: within ``_PROMPT`` s of a kill, or within ``_INTERP_LIMIT`` s of
   starting interpretPisa, which includes loading TensorFlow and the model. The old code
   needed at least 600 s;
3. no process of the run is left: the supervisor has stopped the other children before
   raising (``multiprocessing.active_children()`` in the driver is empty), and nothing in
   the process group outlives the driver.

The partial output file a failed run leaves behind is deliberately not checked; what to do
with it is undecided.

Data: ``demoData/models/joint_0.75_residual.keras`` (1 head, 2 tasks; 3092 -> 1000), windows
of ``demoData/sacCer3.fa``, ``demoData/abf1.bed`` (Abf1 sites), and the two MNase endpoint
tracks ``demoData/data/mnase_{3,5}.bw`` as the metrics "reference" and "prediction".

Run with::

    python -m unittest -v test_child_failure     # from test/unit
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import pysam

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_MODEL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_IN_LEN, _OUT_LEN = 3092, 1000
_NUM_HEADS = 1
_REFERENCE = suiteSetup.demoDataPath("data", "mnase_3.bw")
_PREDICTED = suiteSetup.demoDataPath("data", "mnase_5.bw")

# Measured 2026-12-09 (RTX 3090 Ti, 3 runs each): a SIGKILL to the ChildProcessError took
# 0.59 s for the predictor and 0.01-0.50 s for metrics; the failed interpretPisa run took
# 3.5 s in all. The bounds leave room for a busy node.
_PROMPT = 10          # Seconds from a SIGKILL to the ChildProcessError (the design says ~1 s).
_INTERP_LIMIT = 180   # Seconds for the whole failed interpretPisa run.
_KILL_DELAY = 2.0     # Seconds into the metrics run before a calculator is killed.
_METRICS_REPEATS = 150  # Copies of the Abf1 windows: ~98k regions, ~50 s for 2 calculators.
_LEFTOVER_WAIT = 5    # Seconds to wait for the process group to empty after the driver exits.
_TIMEOUT = 300        # Seconds before a test gives up on a hung driver.

# argv: model, genome, input length. Warms up a 2-batcher ThreadedBatchPredictor, SIGKILLs
# one batcher with a backlog in flight, then keeps reading and submitting until
# ChildProcessError. Prints one "RESULT {json}" line.
_TBP_DRIVER = """
import json, multiprocessing, os, signal, sys, time
import pysam
from bpreveal.utils import ThreadedBatchPredictor, oneHotEncode

modelFname, genomeFname, inputLength = sys.argv[1], sys.argv[2], int(sys.argv[3])
with pysam.FastaFile(genomeFname) as genome:
    seq = genome.fetch("chrII", 100000, 100000 + 37 * 256 + inputLength).upper()
seqs = [oneHotEncode(seq[37 * i:37 * i + inputLength]) for i in range(256)]

predictor = ThreadedBatchPredictor(modelFname, 16, numThreads=2, start=True)
for i in range(32):  # Warm up: both batchers have loaded the model and answered.
    predictor.submitOHE(seqs[i], i)
for i in range(32):
    assert predictor.getOutput()[1] == i
batchers = [p for p in multiprocessing.active_children() if "_batcherThread" in p.name]
for i in range(32, 160):  # A backlog, so results are flowing when the batcher dies.
    predictor.submitOHE(seqs[i], i)
victim = batchers[0]
os.kill(victim.pid, signal.SIGKILL)
killTime = time.monotonic()
error = None
i = 160
try:
    while time.monotonic() - killTime < 120:
        predictor.getOutput()
        predictor.submitOHE(seqs[i % len(seqs)], i)
        i += 1
except ChildProcessError as e:
    error = str(e)
elapsed = time.monotonic() - killTime
left = [p.pid for p in multiprocessing.active_children()]
predictor.stop()  # Documented never to raise for a dead batcher.
print("RESULT " + json.dumps({"victim": victim.pid, "victimName": victim.name,
                              "numBatchers": len(batchers),
                              "error": error, "elapsed": elapsed, "left": left}))
"""

# argv: reference bw, predicted bw, regions bed, output json, kill delay. Runs runMetrics with
# 2 calculators; a thread SIGKILLs one of them after the delay. Prints one "RESULT {json}".
_METRICS_DRIVER = """
import json, multiprocessing, os, signal, sys, threading, time
from bpreveal import metrics

ref, pred, bed, outFname = sys.argv[1:5]
delay = float(sys.argv[5])
victim = {}


def killCalculator():
    time.sleep(delay)  # By now runMetrics has started every child and is reading results.
    calcs = [p for p in multiprocessing.active_children() if "calculatorThread" in p.name]
    victim.update(pid=calcs[0].pid, name=calcs[0].name, numCalculators=len(calcs))
    os.kill(calcs[0].pid, signal.SIGKILL)
    victim["time"] = time.monotonic()


threading.Thread(target=killCalculator, daemon=True).start()
error = None
try:
    metrics.runMetrics(ref, pred, bed, 2, False, True, True, outFname)
except ChildProcessError as e:
    error = str(e)
end = time.monotonic()
left = [p.pid for p in multiprocessing.active_children()]
print("RESULT " + json.dumps({"victim": victim.get("pid"), "victimName": victim.get("name"),
                              "numCalculators": victim.get("numCalculators"),
                              "error": error, "elapsed": end - victim.get("time", end),
                              "left": left}))
"""


def _groupMembers(pgid: int) -> list[int]:
    """Pids of the running processes (zombies excluded) in process group ``pgid``."""
    members = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as fp:
                # After the parenthesized command name: state, parent pid, process group.
                fields = fp.read().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if fields[0] != "Z" and int(fields[2]) == pgid:
            members.append(int(name))
    return members


def _killGroup(proc: subprocess.Popen) -> None:
    """Cleanup: kill whatever is left of a driver's process group, and reap the driver."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _abf1Windows(width: int) -> list[tuple[str, int, int]]:
    """Windows of ``width`` bases centered on the Abf1 sites, skipping any off a chromosome."""
    with pysam.FastaFile(_GENOME) as genome:
        sizes = dict(zip(genome.references, genome.lengths))
    windows = []
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            left = (int(start) + int(end)) // 2 - width // 2
            if left >= 0 and left + width <= sizes[chrom]:
                windows.append((chrom, left, left + width))
    return windows


class TestChildFailure(unittest.TestCase):
    """A dead child: prompt ChildProcessError (exit 1 for a CLI) and no processes left."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp(prefix="test_child_failure_")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _run(self, args: list[str]) -> tuple[subprocess.CompletedProcess, float]:
        """Run ``args`` in a new session; return the finished process and its run time.

        The new session's process group id is the driver's pid. It is kept as ``self.pgid``
        for :py:meth:`_assertNoneLeft`, because every child the driver forks inherits it.

        Output goes to files, not pipes: the children inherit the driver's stdout and
        stderr, so with pipes a leftover child would keep them open and stall the read
        until ``_TIMEOUT``, instead of failing in :py:meth:`_assertNoneLeft`.
        """
        logBase = os.path.join(self.tmpdir, self.id().rsplit(".", 1)[-1])
        with open(logBase + ".out", "w+") as out, open(logBase + ".err", "w+") as err:
            start = time.monotonic()
            proc = subprocess.Popen(args, stdout=out, stderr=err, start_new_session=True)
            self.addCleanup(_killGroup, proc)
            self.pgid = proc.pid
            try:
                proc.wait(timeout=_TIMEOUT)
            except subprocess.TimeoutExpired:
                _killGroup(proc)
                err.seek(0)
                self.fail(f"{args[1]} still running after {_TIMEOUT} s: a dead child hangs "
                          f"it\n{err.read()[-3000:]}")
            elapsed = time.monotonic() - start
            out.seek(0)
            err.seek(0)
            return subprocess.CompletedProcess(args, proc.returncode, out.read(), err.read()), \
                elapsed

    def _assertNoneLeft(self) -> None:
        """Nothing in the driver's process group survives it (a short wait is allowed)."""
        end = time.monotonic() + _LEFTOVER_WAIT
        while (left := _groupMembers(self.pgid)) and time.monotonic() < end:
            time.sleep(0.1)
        self.assertEqual(left, [], "processes of the failed run are still running")

    def _driverResult(self, completed: subprocess.CompletedProcess) -> dict:
        """The driver's RESULT line, parsed; fails if the driver itself crashed."""
        self.assertEqual(completed.returncode, 0,
                         f"driver crashed\n{completed.stderr[-3000:]}")
        lines = [ln for ln in completed.stdout.splitlines() if ln.startswith("RESULT ")]
        self.assertEqual(len(lines), 1, completed.stdout[-3000:])
        return json.loads(lines[0][len("RESULT "):])

    def test_interpretPisa_batcher_error_exits_1_promptly(self) -> None:
        """Gotcha 19: a batcher that raises makes interpretPisa exit 1, not hang and exit 0."""
        chrom, start, end = next(w for w in _abf1Windows(300) if w[0] == "chrII")
        bed = os.path.join(self.tmpdir, "pisa.bed")
        with open(bed, "w") as fp:
            fp.write(f"{chrom}\t{start}\t{end}\tabf1_locus\n")
        config = {"model-file": _MODEL, "genome": _GENOME, "bed-file": bed,
                  "input-length": _IN_LEN, "output-length": _OUT_LEN,
                  "head-id": _NUM_HEADS + 6, "task-id": 0, "num-shuffles": 10,
                  "correct-receptive-field": True, "verbosity": "WARNING",
                  "output-h5": os.path.join(self.tmpdir, "pisa.h5")}
        configFname = os.path.join(self.tmpdir, "interpretPisa.json")
        with open(configFname, "w") as fp:
            json.dump(config, fp)

        completed, elapsed = self._run(
            [sys.executable, os.path.join(_BIN, "interpretPisa"), configFname])
        stderr = completed.stderr
        self.assertEqual(completed.returncode, 1, stderr[-3000:])
        self.assertIn("ChildProcessError: Child process interpretation-_generalBatcherThread",
                      stderr)
        self.assertIn("exited with code 1", stderr)
        self.assertIn("IndexError", stderr)  # The batcher's own traceback reaches the user.
        self.assertLess(elapsed, _INTERP_LIMIT, f"took {elapsed:.0f} s\n{stderr[-3000:]}")
        self._assertNoneLeft()

    def test_threaded_batch_predictor_killed_batcher(self) -> None:
        """A SIGKILLed batcher: the next calls raise within seconds; the other batcher stops."""
        completed, _ = self._run([sys.executable, "-c", _TBP_DRIVER, _MODEL, _GENOME,
                                  str(_IN_LEN)])
        result = self._driverResult(completed)
        self.assertEqual(result["numBatchers"], 2)
        self.assertIsNotNone(result["error"], "no ChildProcessError within 120 s of the kill")
        self.assertIn("ThreadedBatchPredictor-_batcherThread-", result["victimName"])
        self.assertIn(f"{result['victimName']} (pid {result['victim']}) was killed by SIGKILL",
                      result["error"])
        self.assertLess(result["elapsed"], _PROMPT)
        self.assertEqual(result["left"], [], "batchers still running after the error")
        self._assertNoneLeft()

    def test_metrics_killed_calculator(self) -> None:
        """A SIGKILLed metrics calculator: runMetrics raises within seconds, not at the end."""
        bed = os.path.join(self.tmpdir, "metrics.bed")
        windows = _abf1Windows(1000)
        with open(bed, "w") as fp:
            for _ in range(_METRICS_REPEATS):
                fp.writelines(f"{c}\t{s}\t{e}\n" for c, s, e in windows)
        completed, _ = self._run([sys.executable, "-c", _METRICS_DRIVER, _REFERENCE,
                                  _PREDICTED, bed, os.path.join(self.tmpdir, "metrics.json"),
                                  str(_KILL_DELAY)])
        result = self._driverResult(completed)
        self.assertIsNotNone(result["victim"], "runMetrics finished before the kill; "
                             "make the region file longer")
        self.assertEqual(result["numCalculators"], 2)
        self.assertIsNotNone(result["error"], "runMetrics returned despite the dead calculator")
        self.assertIn("metrics-calculatorThread-", result["victimName"])
        self.assertIn(f"{result['victimName']} (pid {result['victim']}) was killed by SIGKILL",
                      result["error"])
        self.assertLess(result["elapsed"], _PROMPT)
        self.assertEqual(result["left"], [], "children still running after the error")
        self._assertNoneLeft()


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
