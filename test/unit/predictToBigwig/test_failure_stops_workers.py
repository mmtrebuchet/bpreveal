#!/usr/bin/env python3
"""When ``writeBigWig`` fails partway, its worker processes stop at once.

``predictToBigwig.writeBigWig`` reads each chromosome's predictions in a
``ProcessPoolExecutor`` worker. If the parent gets an exception while workers are still busy
(Ctrl-C, or one chromosome's worker raising), it must not wait for the busy ones to finish:
``shutdown(cancel_futures=True)`` drops only chromosomes that haven't started, and interpreter
exit would join the rest.

Each test runs ``writeBigWig`` with two threads in a fresh interpreter (``python -c``), with
``getChromInserts`` replaced by a version that records its pid and then sleeps for
``_SLEEP`` seconds. Fork carries the replacement into the workers. Once both workers are
busy, the failure happens; the parent must then exit within ``_PROMPT`` seconds and leave no
worker alive.

The prediction file is written here, with ``predictUtils.addCoordsInfo`` and the real
sacCer3 genome (``demoData/sacCer3.fa``): two 1000-bp regions on each of chrI and chrII, so
there are two chromosomes for the two workers. Its predictions are zeros, because the
replaced ``getChromInserts`` never reads them. CPU only; a few seconds.

Run with::

    python -m unittest -v predictToBigwig.test_failure_stops_workers  # from test/unit
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np
import pybedtools
import pysam

from bpreveal.internal import predictUtils

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_OUT_LEN = 1000
# (chrom, start) of each region. chrI is chromosome 0 in sacCer3, so its worker's result is
# the one the parent waits for first.
_REGIONS = [("chrI", 100000), ("chrI", 120000), ("chrII", 100000), ("chrII", 120000)]
_FIRST_CHROM = 0
_SLEEP = 60      # Seconds the replaced getChromInserts sleeps in a busy worker.
_PROMPT = 10     # Seconds the parent may take to exit once the failure happens.
_TIMEOUT = 120   # Seconds before a test gives up on the parent.

# argv: prediction h5, output bigwig, pid directory, the chromosome index whose worker
# raises (or -1 for none), sleep seconds. Runs writeBigWig with two threads.
_DRIVER = """
import functools
import os
import sys
import time
from bpreveal import predictToBigwig

h5Fname, bwFname, pidDir = sys.argv[1:4]
failChrom, sleepTime = int(sys.argv[4]), float(sys.argv[5])
original = predictToBigwig.getChromInserts


def numBusy():
    return len([n for n in os.listdir(pidDir) if n.endswith(".pid")])


@functools.wraps(original)  # So pickle still finds it as predictToBigwig.getChromInserts.
def slowInserts(arg):
    chromIdx = arg[0][0].chromIdx
    pidFile = os.path.join(pidDir, f"{chromIdx}.pid")
    with open(pidFile + ".tmp", "w") as fp:
        fp.write(str(os.getpid()))
    os.replace(pidFile + ".tmp", pidFile)
    if chromIdx == failChrom:
        end = time.time() + 30
        while numBusy() < 2 and time.time() < end:
            time.sleep(0.05)  # Fail once the other worker is busy too.
        raise ValueError(f"injected failure on chromosome {chromIdx}")
    time.sleep(sleepTime)
    return original(arg)


predictToBigwig.getChromInserts = slowInserts
predictToBigwig.writeBigWig(h5Fname, bwFname, 0, 0, "logits", False, False, 2)
"""


def _writePredictions(h5Fname: str, bedFname: str) -> None:
    """Write a prediction h5 for ``_REGIONS`` (zeros for the predictions; one head, 2 tasks)."""
    with open(bedFname, "w") as fp:
        fp.writelines(f"{c}\t{s}\t{s + _OUT_LEN}\n" for c, s in _REGIONS)
    with h5py.File(h5Fname, "w") as outFile, pysam.FastaFile(_GENOME) as genome:
        predictUtils.addCoordsInfo(pybedtools.BedTool(bedFname), outFile, genome)
        head = outFile.create_group("head_0")
        head.create_dataset("logits", data=np.zeros((len(_REGIONS), _OUT_LEN, 2), np.float32))
        head.create_dataset("logcounts", data=np.zeros(len(_REGIONS), np.float32))


def _alive(pid: int) -> bool:
    """Is process ``pid`` running? A zombie (exited, not yet reaped) counts as not running."""
    try:
        with open(f"/proc/{pid}/stat") as fp:
            # The state follows the parenthesized command name.
            return fp.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _stop(proc: subprocess.Popen) -> None:
    """Kill the driver if a test left it running, and close its pipes."""
    if proc.poll() is None:
        proc.kill()
    proc.communicate()


class TestFailureStopsWorkers(unittest.TestCase):
    """A failure in the parent stops writeBigWig's busy workers without waiting for them."""

    @classmethod
    def setUpClass(cls) -> None:
        """Write the prediction file."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.h5Fname = os.path.join(cls.tmpdir, "preds.h5")
        _writePredictions(cls.h5Fname, os.path.join(cls.tmpdir, "regions.bed"))

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the prediction file and the drivers' outputs."""
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _startBusy(self, failChrom: int) -> tuple[subprocess.Popen, list[int]]:
        """Start the driver; return it and its two worker pids, once both are busy."""
        pidDir = tempfile.mkdtemp(dir=self.tmpdir)
        proc = subprocess.Popen(
            [sys.executable, "-c", _DRIVER, self.h5Fname, os.path.join(pidDir, "out.bw"),
             pidDir, str(failChrom), str(_SLEEP)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(_stop, proc)
        end = time.monotonic() + _TIMEOUT
        while len(pids := [n for n in os.listdir(pidDir) if n.endswith(".pid")]) < 2:
            if proc.poll() is not None or time.monotonic() > end:
                self.fail(f"both workers never got busy\n{proc.communicate()[1][-3000:]}")
            time.sleep(0.05)
        workerPids = []
        for name in pids:
            with open(os.path.join(pidDir, name)) as fp:
                workerPids.append(int(fp.read()))
        return proc, workerPids

    def _assertStopped(self, workerPids: list[int]) -> None:
        """Every worker is gone within a few seconds of the parent's exit."""
        end = time.monotonic() + 5
        while (left := [p for p in workerPids if _alive(p)]) and time.monotonic() < end:
            time.sleep(0.1)
        self.assertEqual(left, [], "workers still running after the parent exited")

    def test_interrupt_stops_busy_workers(self) -> None:
        """Ctrl-C while both workers are busy: the parent exits at once, and so do they."""
        proc, workerPids = self._startBusy(failChrom=-1)
        start = time.monotonic()
        proc.send_signal(signal.SIGINT)
        _, stderr = proc.communicate(timeout=_TIMEOUT)
        elapsed = time.monotonic() - start
        self.assertIn("KeyboardInterrupt", stderr)
        self.assertLess(elapsed, _PROMPT, f"exit took {elapsed:.1f} s\n{stderr[-3000:]}")
        self._assertStopped(workerPids)

    def test_failed_chromosome_stops_busy_workers(self) -> None:
        """One worker raises while the other is busy: the error comes out at once."""
        proc, workerPids = self._startBusy(failChrom=_FIRST_CHROM)
        start = time.monotonic()
        _, stderr = proc.communicate(timeout=_TIMEOUT)
        elapsed = time.monotonic() - start
        self.assertEqual(proc.returncode, 1, stderr[-3000:])
        self.assertIn(f"ValueError: injected failure on chromosome {_FIRST_CHROM}", stderr)
        self.assertLess(elapsed, _PROMPT, f"exit took {elapsed:.1f} s\n{stderr[-3000:]}")
        self._assertStopped(workerPids)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
