"""A tool to monitor communicating processes that can crash.

This module exists to manage the issues arising from BPReveal's parallel design.
If multiple processes are connected by queues and pipes and a process in the middle
dies, the other processes don't have an easy way to find out and so the whole program
hangs. Even worse, the parent process might not notice that a process that writes an
output file crashed instead of exiting cleanly - and so the parent would report that
the whole pipeline ran to completion even though your output files are invalid!

The solution takes advantage of a few tricks so that if any process crashes
the whole shebang exits soon thereafter, in a way that loudly indicates a failure
(non-zero exit code for CLI programs and exceptions for API tools).

You do have to make a few changes to take advantage of this behavior:

* Don't make queues yourself. Use the :py:func:`newQueue` factory.
* In the parent process, don't use ``get`` or ``put`` directly on the queue. Use the
  Supervisor's :py:meth:`Supervisor.get` and :py:meth:`Supervisor.put` methods.
  (Child processes use the queues directly, like normal.)
* Don't use ``maxsize`` on a queue that the parent process reads. For irritating reasons,
  the parent spawns a thread that reads from any queue it owns. (The thread
  starts once you call ``get()`` or ``empty()``, not immediately.) Queues that
  the parent `writes` to or queues between child processes can use ``maxsize``
  like normal.
* Start all of the child processes before you :py:meth:`get<Supervisor.get>` output
  from a queue (to avoid issues involving forking after creating threads).
* Don't ``close()`` or ``terminate()`` children yourself. Go through the Supervisor.
* A child that is alive but stuck (deadlocked) is not detected. That is a bug in the
  child, and finding it needs a debugger, not a timeout.

Usage, for a pipeline that runs to completion::

    from bpreveal.internal.supervisor import Supervisor, newQueue

    inQueue = newQueue()  # Note the use of the factory function!
    outQueue = newQueue()
    with Supervisor("metapeak") as sup:
        for _ in range(numWorkers):
            sup.addProcess(worker, (inQueue, outQueue))
            # That (inQueue, outQueue) tuple is the arguments to worker.
        sup.start()
        for item in work:
            sup.put(inQueue, item)
            # Note that it's calling the put method on the supervisor,
            # not the queue! This method will raise or crash if
            # any child has crashed instead of waiting forever.
        for _ in range(numWorkers):
            sup.put(inQueue, None)
        results = [sup.get(outQueue) for _ in range(numWorkers)]


If you have a structure where a ``with`` block is not appropriate, use
:py:meth:`Supervisor.start`, :py:meth:`~Supervisor.get`, :py:meth:`~Supervisor.put`,
:py:meth:`~Supervisor.check`, and :py:meth:`Supervisor.terminate`.

"""
import multiprocessing
import multiprocessing.connection
import multiprocessing.process
import multiprocessing.queues
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from typing import Any

from bpreveal import logUtils

POLL_INTERVAL: float = 0.5
"""How long, in seconds, the parent blocks on a queue before it checks on its children.

This bounds how long a failure can go unnoticed while the parent is waiting. It doesn't
limit how long a child may take: the parent keeps waiting as long as every child is alive.
"""

TERMINATE_GRACE: float = 5.0
"""After SIGTERM, how many seconds a child gets to exit before it is sent SIGKILL."""

PARENT_POLL_INTERVAL: float = 1.0
"""How often, in seconds, a child's watcher thread double-checks ``os.getppid()``.

The watcher normally wakes up the instant the parent dies, through the parent's sentinel.
The ``getppid`` check is a fallback for when that can't happen. See :py:func:`watchParent`.
"""

_FORK = multiprocessing.get_context("fork")


def _describeFailure(processName: str, pid: int | None, exitcode: int) -> str:
    """Say in words how a child failed. This is the message of the ChildProcessError.

    :param processName: The name of the child process, like ``"interpretation-_saverThread-5"``.
    :param pid: The child's process ID.
    :param exitcode: The child's exit code. A negative number ``-N`` means the child was
        killed by signal ``N``, following the :py:attr:`multiprocessing.Process.exitcode`
        convention.
    :return: For example, ``"Child process metapeak-_metapeakThread-2 (pid 1234) was
        killed by SIGKILL. Any results ..."``.

    The child's own traceback, if it had one, was printed to the child's stderr, which is
    normally the same terminal or log file as the parent's. The message points there.
    """
    if exitcode < 0:
        try:
            how = f"was killed by {signal.Signals(-exitcode).name}"
        except ValueError:
            how = f"was killed by signal {-exitcode}"
    else:
        how = f"exited with code {exitcode}"
    return (f"Child process {processName} (pid {pid}) {how}. Any results from this run "
            "are incomplete. Check the log above for the child's own error message.")


def newQueue(maxsize: int = 0) -> multiprocessing.queues.Queue:
    """Make a queue for use with a :py:class:`Supervisor`.

    :param maxsize: The most items the queue holds before ``put`` blocks. 0 (the
        default) means unbounded.
    :return: A :py:class:`multiprocessing.Queue` that's compatible with a Supervisor.
    """
    q = _FORK.Queue(maxsize)
    q.cancel_join_thread()
    # cancel_join_thread() makes it so that if a child is killed then the parent
    # won't wait to write all remaining items to the underlying queue.
    return q


class _QueueReader:
    """A daemon thread in the parent that reads one queue, so the main thread never has to.

    :param source: The queue to read. Children write to it.
    :param threadName: A name for the thread, like ``"metapeak-reader-0"``.

    This works around an issue when a child dies halfway through writing to a queue.
    In this situation, the process reading from the queue blocks forever on the get()
    method, `even with a timeout`.

    Items are moved into :py:attr:`items` as soon as they arrive. :py:attr:`items` has no
    size limit, so the thread never waits for the main thread to catch up.
    """

    source: multiprocessing.queues.Queue
    items: queue.SimpleQueue
    """What the thread has read: ``(item, None)`` for each item, or ``(None, error)`` if
    reading raised (for example, for an item that can't be unpickled). The thread exits
    after putting an error here."""
    _stopping: threading.Event

    def __init__(self, source: multiprocessing.queues.Queue, threadName: str) -> None:
        self.source = source
        self.items = queue.SimpleQueue()
        self._stopping = threading.Event()
        threading.Thread(target=self._run, name=threadName, daemon=True).start()

    def stop(self) -> None:
        """Let the thread exit the next time the queue stays empty for :py:data:`POLL_INTERVAL`.

        Call this once no child will write to the queue again. Items the thread has
        already read stay in :py:attr:`items`, and anything still in the queue is read
        first.
        """
        self._stopping.set()

    def _run(self) -> None:
        while True:
            try:
                item = self.source.get(timeout=POLL_INTERVAL)
                # This will hang if the process at the other end died while
                # writing data to the queue. (It died taking a dump; lol.)
            except queue.Empty:
                if self._stopping.is_set():
                    return
                continue
            except Exception as e:  # pylint: disable=broad-exception-caught
                # Pass it to the main thread, which raises it from Supervisor.get.
                self.items.put((None, e))
                return
            self.items.put((item, None))


class Supervisor:
    """Owns a group of child processes and turns any child's abnormal death into an exception.

    :param name: A short name for the group, used in process names and log messages.
        For example, ``"interpretation"`` gives children names like
        ``"interpretation-_saverThread-5"``.

    Supervisor objects are not thread-safe. Use one from a single thread of the parent.
    """

    name: str
    _children: list[multiprocessing.process.BaseProcess]
    """Every process added, in order. One has been started if its ``pid`` is not None."""
    _reaped: set[multiprocessing.process.BaseProcess]
    """Started children the supervisor is done with: joined (and, outside
    :py:meth:`terminate`, judged), or given up on after SIGKILL."""
    _failure: str | None
    """The message for the first child failure, or None. See :py:meth:`_raiseIfFailed`."""
    _lastCheck: float
    _readers: dict[multiprocessing.queues.Queue, _QueueReader]
    """The reader thread for each queue passed to :py:meth:`get` or :py:meth:`empty`."""

    def __init__(self, name: str) -> None:
        method = multiprocessing.get_start_method(allow_none=True)
        if method not in (None, "fork", multiprocessing.get_all_start_methods()[0]):
            # get_start_method(allow_none=True) is None until something fixes the method,
            # and the first use of the default context fixes it to the platform default,
            # which get_all_start_methods() lists first without fixing anything: fork on
            # Linux before Python 3.14, forkserver from 3.14 on. So any other value means
            # someone chose it on purpose.
            logUtils.logFirstN(
                logUtils.WARNING,
                f"The multiprocessing start method is set to {method!r}, but BPReveal "
                "always starts its own child processes with 'fork'. Your setting still "
                "applies to everything else.",
                1)
        self.name = name
        self._children = []
        self._reaped = set()
        self._failure = None
        self._lastCheck = 0.0
        self._readers = {}

    # ------------------------------------------------------------------ setup
    def addProcess(self, target: Callable[..., Any], args: Iterable[Any] = ()
                   ) -> multiprocessing.process.BaseProcess:
        """Create (but don't start) a supervised child process.

        :param target: The function the child will run.
        :param args: Positional arguments for ``target``.
        :return: The new process. You normally don't need it.

        The child is a daemon, so it is also terminated if the parent exits normally
        without joining it.
        """
        procName = f"{self.name}-{getattr(target, "__name__", "child")}-{len(self._children)}"
        proc = _FORK.Process(target=_childMain, args=(target, tuple(args)),
                             name=procName, daemon=True)
        self._children.append(proc)
        return proc

    def start(self) -> None:
        """Start every process that has been added but not started yet.

        You can call this more than once.
        """
        self._raiseIfFailed()
        for proc in self._children:
            if proc.pid is None:  # Not started yet (or its fork failed).
                proc.start()
                logUtils.debug(f"Started {proc.name} (pid {proc.pid}).")

    # ------------------------------------------------------------------ status
    def check(self, force: bool = False) -> None:
        """Raise :py:class:`ChildProcessError` if any child has failed.

        :param force: If False (the default), this does nothing when it was last run
            less than :py:data:`POLL_INTERVAL` seconds ago, so it's cheap enough to call on
            every item in a hot loop. If True, always look.
        :raise ChildProcessError: If a child failed. Every other child has been
            terminated by the time this is raised. Once a group has failed, every later
            call raises again, with the same message.

        A check costs one ``poll()`` system call, however many children there are.
        """
        self._raiseIfFailed()
        now = time.monotonic()
        if not force and now - self._lastCheck < POLL_INTERVAL:
            return
        self._lastCheck = now
        live = self.liveChildren()
        if live:
            ready = multiprocessing.connection.wait([p.sentinel for p in live], timeout=0)
            self._reap([p for p in live if p.sentinel in ready])

    def liveChildren(self) -> list[multiprocessing.process.BaseProcess]:
        """The children that have been started and that the supervisor hasn't reaped yet.

        :return: The child :py:class:`~multiprocessing.Process` objects, in the order they
            were added. An empty list means there is nothing left to wait for or stop.

        This doesn't actually check on the children; a child process that
        exited but hasn't been noticed (by calling :py:meth:`check`,
        :py:meth:`join`, :py:meth:`get` or :py:meth:`put`) will still show up
        here. Call :py:meth:`check(force=True)<check>` if you need an
        up-to-date answer.

        Example (in a ``__del__``, to clean up if the owner never finished)::

            if sup.liveChildren():
                sup.terminate()
        """
        return [p for p in self._children if p.pid is not None and p not in self._reaped]

    def get(self, q: multiprocessing.queues.Queue) -> Any:
        """Get something from the queue, but raise instead of blocking forever if a child dies.

        :param q: The queue to read from. From now on, read it only through this
            supervisor (see the module gotchas).
        :return: The next item from ``q``.
        :raise ChildProcessError: If a child fails while we wait (or had already
            failed).

        The first call for a queue starts a thread in this process that reads ``q`` and
        keeps the items until you ask for them (:py:class:`_QueueReader` says why).
        Anything else that ``q.get()`` would raise, like an error unpickling the item,
        is raised here.
        """
        self.check()
        reader = self._readerFor(q)
        while True:
            try:
                item, error = reader.items.get(timeout=POLL_INTERVAL)
                break
            except queue.Empty:
                self.check(force=True)
        if error is not None:
            del self._readers[q]  # That thread has exited. The next call starts a new one.
            raise error
        return item

    def empty(self, q: multiprocessing.queues.Queue) -> bool:  # noqa: D402
        """Like ``q.empty()``, for a queue you read with :py:meth:`get`.

        :param q: The queue.
        :return: True if nothing is waiting to be read.

        Use this instead of ``q.empty()`` on any queue you read with :py:meth:`get`. The
        reader thread takes items out of ``q`` as soon as they arrive, so the underlying
        Queue is almost always empty.
        """
        reader = self._readerFor(q)
        return reader.items.empty() and q.empty()

    def put(self, q: multiprocessing.queues.Queue, item: Any) -> None:  # noqa: D402
        """Like ``q.put(item)``, but raise instead of blocking forever if a child dies.

        :param q: The queue to write to.
        :param item: Any picklable object.
        :raise ChildProcessError: If a child fails while we wait (or had already
            failed).

        For an unbounded queue, ``put`` never blocks, so this costs only the rate-limited
        :py:meth:`check`.
        """
        self.check()
        while True:
            try:
                q.put(item, timeout=POLL_INTERVAL)
                return
            except queue.Full:
                self.check(force=True)

    # ------------------------------------------------------------------ teardown
    def join(self) -> None:
        """Wait for every started child to exit.

        :raise ChildProcessError: As soon as any child fails. The remaining
            children are terminated first.

        This blocks on the children's sentinels directly, so it wakes up the instant any
        child exits. It doesn't poll.
        If any child is writing to a queue that the parent process still hasn't read,
        be sure to start that queue's thread by calling ``empty()`` or ``get()`` on it
        at least once (Otherwise you'll deadlock waiting for the child while the child
        waits on you to read from the queue).

        """
        self._raiseIfFailed()
        while live := self.liveChildren():
            ready = multiprocessing.connection.wait([p.sentinel for p in live])
            self._reap([p for p in live if p.sentinel in ready])
        # Nothing more will arrive. The reader threads exit once their queues are drained.
        for reader in self._readers.values():
            reader.stop()

    def terminate(self) -> None:
        """Stop every child that is still running. Their exit codes are not judged.

        :raise BaseException: If you tried to <C-c> during a grace period,
            propagates that exception up to your application after killing
            all the child threads.

        Each child gets SIGTERM, then up to :py:data:`TERMINATE_GRACE` seconds, then
        SIGKILL. This is both how a long-lived object stops its children on purpose and
        how the group cleans up after a failure. A failure that was already recorded
        stays recorded. Safe to call more than once.

        Every child this stops is reaped here, without going through :py:meth:`_reap`,
        so a child killed on purpose is never reported as a failure.
        """
        for reader in self._readers.values():
            reader.stop()
        live = self.liveChildren()
        for proc in live:
            try:
                proc.terminate()
            except (OSError, ValueError):
                pass  # It exited (or was closed) in the meantime.
        deadline = time.monotonic() + TERMINATE_GRACE
        try:
            while (live := self.liveChildren()) and \
                    (remaining := deadline - time.monotonic()) > 0:
                ready = multiprocessing.connection.wait([p.sentinel for p in live],
                                                        timeout=remaining)
                for proc in live:
                    if proc.sentinel in ready:
                        proc.join()
                        self._reaped.add(proc)
        except BaseException:
            # Interrupted (Ctrl-C) during the grace period: don't leave children alive
            # behind a parent that keeps running. Kill them outright, then re-raise.
            # They count as reaped without a join (waiting now would delay the
            # interrupt), so that a later check() doesn't report them as failures.
            # multiprocessing collects the zombies later.
            for proc in self.liveChildren():
                try:
                    proc.kill()
                except (OSError, ValueError):
                    pass
                self._reaped.add(proc)
            raise
        for proc in self.liveChildren():
            logUtils.warning(f"{proc.name} ignored SIGTERM; sending SIGKILL.")
            try:
                proc.kill()
            except (OSError, ValueError):
                pass
            # Bounded: a process in uninterruptible sleep (a hung NFS mount, a GPU
            # driver call) survives even SIGKILL for a while. Don't let it stop us
            # from reporting a failure.
            proc.join(TERMINATE_GRACE)
            if proc.exitcode is None:
                logUtils.error(f"{proc.name} (pid {proc.pid}) did not exit even after "
                               "SIGKILL. Giving up on it.")
            self._reaped.add(proc)

    def __enter__(self) -> "Supervisor":
        """Use the supervisor in a ``with`` block. See the module docs."""
        return self

    def __exit__(self, excType: type[BaseException] | None, excValue: BaseException | None,
                 excTb: Any) -> bool:
        """Leave the ``with`` block.

        If the block raised, terminate all the children and let the exception continue
        (this is how a KeyboardInterrupt or an error in the parent kills the children).
        Otherwise, wait for the children to finish. That raises if one of them fails.

        :param excType: Exception type, or None.
        :param excValue: Exception, or None.
        :param excTb: Traceback, or None.
        :return: False, so exceptions are never swallowed.
        """
        del excValue, excTb
        if excType is not None:
            self.terminate()
            return False
        try:
            self.join()
        except BaseException:
            self.terminate()
            raise
        return False

    # ------------------------------------------------------------------ internals
    def _readerFor(self, q: multiprocessing.queues.Queue) -> _QueueReader:
        """Return the reader thread for ``q``, starting one if there isn't one yet."""
        if q not in self._readers:
            self._readers[q] = _QueueReader(q, f"{self.name}-reader-{len(self._readers)}")
        return self._readers[q]

    def _raiseIfFailed(self) -> None:
        """Raise a new :py:class:`ChildProcessError` if a child has failed.

        Every call that finds a failure raises a new exception object with the same
        message, so each traceback shows only the call that raised it.
        """
        if self._failure is not None:
            # Hide the queue.Empty/queue.Full from the polling loop in get() and put().
            raise ChildProcessError(self._failure) from None

    def _reap(self, exited: list[multiprocessing.process.BaseProcess]) -> None:
        """Collect children whose sentinels fired; raise if one of them failed.

        :param exited: Live children whose sentinels are readable.

        After the first failure, :py:meth:`terminate` reaps everything still live. The
        rest of ``exited`` is then only joined again (harmless) and not judged, because
        only the first failure is recorded.
        """
        for proc in exited:
            # A sentinel becomes readable when the child closes its file descriptors,
            # which can happen a moment before the kernel marks it as exited. join()
            # (a blocking waitpid) closes that gap. multiprocessing does the same in
            # Popen.wait.
            proc.join()
            self._reaped.add(proc)
            code = proc.exitcode
            assert code is not None
            if code == 0:
                logUtils.debug(f"{proc.name} finished.")
            elif self._failure is None:
                self._failure = _describeFailure(proc.name, proc.pid, code)
                logUtils.error(self._failure)
                logUtils.error(f"Terminating the other processes in {self.name}.")
                self.terminate()
        self._raiseIfFailed()


def _flushStdStreams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None:
                stream.flush()
        except (OSError, ValueError):
            pass


def _childMain(target: Callable[..., Any], args: tuple) -> None:
    """Run target in a supervised child.

    :param target: The user's function.
    :param args: Its arguments.

    This process watches its parent so that it exits if its parent dies.
    It also takes care of reporting errors (to stderr and by os._exit)
    if the child exits abnormally.
    """
    watchParent()
    try:
        target(*args)
    except SystemExit as e:
        if e.code not in (None, 0):
            if isinstance(e.code, int):
                # Exit statuses wrap modulo 256, so sys.exit(256) would look like success.
                code = e.code if 1 <= e.code <= 255 else 1
            else:
                # sys.exit("message"): print the message, as Python itself would.
                sys.stderr.write(f"{e.code}\n")
                code = 1
            _flushStdStreams()
            os._exit(code)
    except BaseException:  # noqa: B036  pylint: disable=broad-exception-caught
        sys.stderr.write(f"Process {multiprocessing.current_process().name}:\n")
        traceback.print_exc()
        _flushStdStreams()
        os._exit(1)


def watchParent() -> None:
    """In a child process, start a thread that kills this process when its parent dies.

    Safe to call more than once, and does nothing in the main process. Every supervised
    child calls this automatically. It is public so that it can be used as the
    ``initializer`` of a :py:class:`concurrent.futures.ProcessPoolExecutor`.

    This waits on the parent's sentinel (which becomes readable if the parent exits)
    and also checks to make sure that it isn't an orphan with sibling processes
    (which can happen when the parent dies but other children still hold pipes.
    Fork shenanigans!).
    """
    parent = multiprocessing.parent_process()
    me = multiprocessing.current_process()
    # Remember "already watching" on this process's own Process object rather than in a
    # module global: after a fork, current_process() is a fresh object, so the flag can't
    # leak from parent to child.
    if parent is None or getattr(me, "_bprevealWatchingParent", False):
        return
    me._bprevealWatchingParent = True  # type: ignore[attr-defined] pylint: disable=protected-access
    parentPid = parent.pid
    sentinel = parent.sentinel

    def watch() -> None:
        while True:  # pylint: disable=consider-refactoring-into-while-condition
            if multiprocessing.connection.wait([sentinel], timeout=PARENT_POLL_INTERVAL):
                break
            if os.getppid() != parentPid:
                break
        sys.stderr.write(f"{multiprocessing.current_process().name} (pid {os.getpid()}): "
                         f"parent process {parentPid} has exited, so this process is "
                         "exiting too.\n")
        _flushStdStreams()
        os._exit(1)

    threading.Thread(target=watch, name="bpreveal-parent-watch", daemon=True).start()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
