#!/usr/bin/env python3
"""Regression test for ThreadedBatchPredictor's semaphore backpressure logic.

Made with an AI tool (Claude Code).

This replaces an old toy simulation (``semTest.py``, now deleted, which modeled the same
queue/semaphore choreography but never touched the real class) with a test
against the actual ``bpreveal.utils.ThreadedBatchPredictor``. It targets the
bug fixed in commit 345c6e8 ("Fixed a concurrency issue where the threaded
batcher could become so full that the queues would time out."): submitting
far more sequences than the semaphore's capacity, without draining any
output until the end, is exactly the scenario that forces
``_batcherThread``'s deadlock-escape branch
(``sem.get_value() == 0 and predsInFlight > batchSize``) to run.

It also covers the 5.3.0 fix in commit 2fc9322 (added with an AI tool, Claude Code,
2026-10-30): calling ``start()`` on a predictor that is already running used to replace
``self._sem`` with a fresh semaphore while the batcher children still held the old one. How
that fails depends on the start method. With fork, the parent drains the new semaphore and
every submit past its capacity stalls for ``submitOHE``'s 6 s acquire timeout. With spawn
(the case in this test, see ``_runDriver``), the old semaphore is freed while the batchers
are still unpickling it, so they crash with ``FileNotFoundError`` and the driver hangs.
The realistic trigger is constructing with ``start=True`` and then using the predictor as a
context manager, since the outermost ``__enter__`` calls ``start()``.

Run it with::

    python -m unittest -v test_multiproc      # from test/unit
    python -m unittest discover -s test/unit  # whole suite, from repo root
"""
import json
import multiprocessing
import unittest
import zipfile

import suiteSetup

# Intent: a hard wall-clock ceiling on the child process below. If the backpressure
# bug ever regresses, the batcher can deadlock forever; without this the test
# would hang the whole suite instead of failing.
_TIMEOUT_SECONDS = 120

_MODEL = suiteSetup.demoDataPath("models", "solo_0.75.keras")

# Deliberately small, so the semaphore (batchSize * numThreads * 32 = 256 here)
# is far smaller than the number of sequences submitted before any draining.
_BATCH_SIZE = 4
_NUM_THREADS = 2
_NUM_QUERIES = 1000


def _modelInputLength(modelPath: str) -> int:
    """Read a .keras file's InputLayer shape directly, without importing keras/tensorflow.

    Intent: the driver below must build correctly-sized sequences before it
    constructs the ThreadedBatchPredictor, but this helper (and everything
    else in this test's main process) must avoid loading tensorflow, since
    ThreadedBatchPredictor's child processes assert that tensorflow was not
    already loaded in the process they were forked from.
    """
    with zipfile.ZipFile(modelPath) as z:
        config = json.loads(z.read("config.json"))
    for layer in config["config"]["layers"]:
        if layer["class_name"] == "InputLayer":
            return layer["config"]["batch_shape"][1]
    raise ValueError(f"Could not find an InputLayer in {modelPath}")


def _driveBatchPredictor(modelPath: str, batchSize: int, numThreads: int,
                          numQueries: int, resultQueue: multiprocessing.Queue,
                          restartWhileRunning: bool = False) -> None:
    """Submit numQueries sequences with no draining, then drain everything.

    Runs in its own process (see the test method below for why). Reports a
    small (status, message) tuple back rather than the full result list, to
    avoid pushing a lot of data through the result queue.

    :param restartWhileRunning: If True, call ``start()`` a second time on the
        already-running predictor before submitting. Since 5.3.0 that must be a
        warning-only no-op.
    """
    # Intent: import bpreveal.utils only inside the child, matching the rest of
    # the codebase's pattern of keeping tensorflow out of the parent process.
    from bpreveal.utils import ThreadedBatchPredictor, oneHotEncode
    import numpy as np

    rng = np.random.default_rng(1234)
    inputLength = _modelInputLength(modelPath)
    sequences = [oneHotEncode("".join(rng.choice(list("ACGT"), size=inputLength)))
                 for _ in range(numQueries)]

    predictor = ThreadedBatchPredictor(modelPath, batchSize, numThreads=numThreads, start=True)
    if restartWhileRunning:
        predictor.start()
    try:
        # Intent: submit everything up front with no draining in between. This is
        # the worst case for the semaphore/queue backpressure logic, and is what
        # commit 345c6e8 fixed a deadlock/timeout in.
        for label, seq in enumerate(sequences):
            predictor.submitOHE(seq, label)

        labelsReturned = []
        headShapes = None
        for _ in range(numQueries):
            preds, label = predictor.getOutput()
            labelsReturned.append(label)
            numHeads = len(preds) // 2
            shapes = tuple(preds[h].shape for h in range(numHeads))
            if headShapes is None:
                headShapes = shapes
            elif shapes != headShapes:
                resultQueue.put(("fail", f"inconsistent output shapes: {shapes} vs {headShapes}"))
                return
    finally:
        predictor.stop()

    if labelsReturned != list(range(numQueries)):
        resultQueue.put(("fail",
                          "labels were not returned exactly once each, in submission order"))
        return
    resultQueue.put(("ok", None))


class TestThreadedBatchPredictorBackpressure(unittest.TestCase):
    """All submitted work must come back, in order, without deadlocking."""

    def test_no_deadlock_under_backpressure(self):
        """Submitting far more than the semaphore's capacity must not hang or drop work."""
        self._runDriver(restartWhileRunning=False)

    def test_start_while_running_keeps_backpressure_working(self):
        """A second start() on a running predictor must not break the semaphore (2fc9322).

        Verified on 2026-10-30 to fail against the pre-5.3.0 ``start()`` (monkeypatched
        in): the spawned batchers crash unpickling
        the discarded semaphore and the driver times out, while the current code finishes
        in ~7 s.
        """
        self._runDriver(restartWhileRunning=True)

    def _runDriver(self, restartWhileRunning: bool) -> None:
        """Run _driveBatchPredictor in a spawned process under a hard timeout."""
        # Intent: run the whole submit/drain routine in its own process so a real
        # deadlock can be killed with a hard timeout instead of hanging the suite.
        # Use a SPAWN context (not fork) so the driver starts a fresh interpreter with
        # GLOBAL_TENSORFLOW_LOADED reset to False. If we forked, and an earlier test in
        # the same suite had already imported TF into this parent process, the driver
        # would inherit the loaded-TF flag and ThreadedBatchPredictor's batcher children
        # would trip their `assert not getTensorflowLoaded()` and deadlock. Spawning makes
        # this test independent of suite ordering. (A spawn-context child also defaults to
        # spawn, so the driver's batcher children are spawned too, not forked; checked
        # 2026-10-30.)
        ctx = multiprocessing.get_context("spawn")
        resultQueue = ctx.Queue()
        proc = ctx.Process(
            target=_driveBatchPredictor,
            args=(_MODEL, _BATCH_SIZE, _NUM_THREADS, _NUM_QUERIES, resultQueue,
                  restartWhileRunning))
        proc.start()
        proc.join(_TIMEOUT_SECONDS)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
            self.fail(
                f"ThreadedBatchPredictor did not finish within {_TIMEOUT_SECONDS}s - "
                "likely a backpressure deadlock regression")
        self.assertEqual(proc.exitcode, 0, "driver process crashed; see stderr above")
        status, message = resultQueue.get(timeout=5)
        self.assertEqual(status, "ok", message)


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
