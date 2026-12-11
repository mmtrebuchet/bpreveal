# Multiprocessing

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

## Multiprocessing Architecture

Every child process is started and watched by `bpreveal.internal.supervisor` (since
`fd65429`): a dead child makes the parent raise `ChildProcessError` within about a second, and
children exit if the parent dies. See "Multiprocessing Architecture (Detailed)" below for the
design, the reasons behind it, and the per-site notes. `CrashQueue`
(`src/internal/crashQueue.py`) is no longer used.

Three-process interpretation pipeline (`InterpRunner`):
1. `_generatorThread`: calls `generator.construct()`, iterates, puts to each inQueue, puts None×numBatchers to signal end
2. `_generalBatcherThread`: loops `inQueue.get()` until None; calls `finishBatch()`, puts None to outQueue
3. `_saverThread`: loops `outQueue.get()` until `numBatchers` Nones received; calls `saver.done()`

Multi-metric: each metric gets its own (inQueue, outQueue, saver, batcher). The generator
pushes every Query to **all** inQueues. Multiple batchers on the same metric share one inQueue.

---

## Multiprocessing Architecture (Detailed)

Since `fd65429` (2026-12-07), every place BPReveal starts child processes goes through
`src/internal/supervisor.py`, except predictToBigwig, which uses a `ProcessPoolExecutor`.
Before that, six sites used `CrashQueue` (600 s timeouts), and a dead child made them hang
for 10+ minutes or exit 0 with broken output (old gotcha 19). `CrashQueue` and
`QUEUE_TIMEOUT` are now unused; whether to deprecate them (likely for 7.0) is Charles's call.
The supervisor's docstrings say how to *use* it. Charles cut the implementation reasons from
them on purpose; they are collected here.

| Site | Children | Queues (`maxsize`) | Parent |
|---|---|---|---|
| `InterpRunner` (interpretUtils) | generator, N batchers, one saver per metric | inQueue(100), outQueue(100) per metric, all child-to-child | `with sup: start(); join()`; `parentFinish()` only on success |
| `ThreadedBatchPredictor` (utils) | one batcher per `numThreads` | inQueue(10000) parent→batcher; outQueue unbounded | long-lived: `start()`, `terminate()` |
| `runMetrics` (metrics) | calculators, then the region reader | regionQueue, resultQueue, numberQueue, unbounded | reads `numberQueue`, then runs `receiveThread` itself (it was a child before) |
| `metapeak` (bedUtils) | workers | inQueue, outQueue, unbounded | puts intervals, one `None` per worker, gets one result per worker |
| `ParallelCounter` (bedUtils) | workers (daemon since fd65429) | inQueue, outQueue, unbounded | long-lived; `__del__` terminates the workers if `done()` was never called |
| `scanPatterns` (motifUtils) | N−2 scanners + a writer | queryQueue(1024) parent→scanners, hitQueue(1024) scanners→writer | puts indices, one `-1` per scanner, `join()` |
| `writeBigWig` (predictToBigwig) | `ProcessPoolExecutor(fork, initializer=watchParent)` | – | `list(executor.map(...))` |

---

### The Supervisor (`src/internal/supervisor.py`)

**Failure model.** A *failure* is a supervised child that exits nonzero or by a signal,
outside `terminate()`. The parent records the first one as a message (child name, pid, exit
code or signal), terminates the other children, and raises the builtin
`ChildProcessError(message)`. Failures are sticky: every later call raises a *new*
`ChildProcessError` with the same message (a fresh object, so tracebacks don't grow). CLI
tools don't catch it, so they print the traceback and exit 1. The child's own traceback is
already on stderr. Children are named `<supervisor name>-<target name>-<index>` (e.g.
`interpretation-_saverThread-5`), a Python-level name only, not the OS process title.

**How the parent notices.**
- `Process.sentinel` is the read end of a pipe whose write end only the child holds. The
  kernel closes it when the child exits for any reason, SIGKILL and the OOM killer included.
  `multiprocessing.connection.wait(sentinels)` checks any number of them with one `poll()`.
- `join()` blocks on the sentinels directly and doesn't poll. `get(q)` and `put(q, x)` work
  in `POLL_INTERVAL` (0.5 s) slices with a sentinel check between slices. There is **no
  overall timeout**: pyBigWig can legitimately block for minutes, and a child silent for 60 s
  was a tested case.
- `check(force=False)` is rate-limited to one real check per 0.5 s (otherwise it costs one
  `time.monotonic()`), and runs at the start of every `get` and `put`. So plain `check()`
  may not look; `check(force=True)` always does.
- `terminate()`: SIGTERM to every live child, wait up to `TERMINATE_GRACE` (5 s), then
  SIGKILL with a bounded join. A process in uninterruptible sleep (hung NFS, a GPU driver
  call) can survive SIGKILL for a while; it is logged and given up on. Children stopped by
  `terminate()` are marked reaped directly, never through `_reap`, so a deliberate stop is
  never a failure. If interrupted (Ctrl-C) during the grace wait, it SIGKILLs the rest,
  marks them reaped without joining, and re-raises.
- Per child it tracks only "started" (`pid is not None`) and "reaped" (a set). Reaped can't
  be derived from `exitcode` or `is_alive()`: both call `waitpid(WNOHANG)`, so a child that
  died between checks would drop out of `liveChildren()` before `_reap` judged it. Absence
  from `liveChildren()` does not prove death: given-up-on and interrupted-terminate children
  are absent and may still be alive briefly, and so are never-started ones (not alive at all).
- `with sup:` terminates on an exception (KeyboardInterrupt included) and re-raises. On a
  normal exit it calls `join()`, and terminates if `join()` raises.

**Rejected alternatives** (2026-11-25):
- `wait([q._reader, *sentinels])` before each `get` (what `ProcessPoolExecutor` does): uses
  a private attribute and can't cover `put`, because a full queue is a semaphore and you
  can't `select` on one. TBP, metapeak, ParallelCounter and scanPatterns all block in `put`.
- A watchdog thread that pushes a "child died" marker into the queue the main thread reads:
  a child killed while idle in `q.get()` holds that queue's read lock forever, so the marker
  never arrives.
- A SIGCHLD handler: process-global and main-thread-only, conflicts with Jupyter, TF and
  user handlers, and raising at an arbitrary bytecode can corrupt state (say, mid h5py write).
- Timeouts or heartbeats: rejected by Charles. A child that is alive but stuck is a bug to
  find with a debugger.
- Rewriting as `ProcessPoolExecutor`/loky task pools: batchers and scanners are stateful
  streaming workers, and those pools' result readers do the same blocking `recv()` that has
  the torn-message problem below.

**Reader threads (`_QueueReader`).** The first `get(q)` or `empty(q)` on a queue starts a
daemon thread that loops `q.get(timeout=POLL_INTERVAL)` and moves each item into an unbounded
`queue.SimpleQueue`. The main thread waits on that buffer in 0.5 s slices with `check()` in
between. The thread exists because of the **torn-message hang**:
- `Queue.get(timeout)` bounds only the read lock and the `poll()`. Once any byte of a message
  has arrived, `_recv_bytes` blocks until the whole message is there. Writes larger than
  `PIPE_BUF` (4 KiB) aren't atomic, so a child that dies mid-write leaves a partial message,
  and the reader never sees EOF because the parent holds its own copy of the write end. A
  direct read then blocks forever.
- It isn't only SIGKILL. `_childMain`'s `os._exit(1)` after an exception (a TF error, a GPU
  `ResourceExhaustedError`) stops the feeder thread mid-write the same way. TBP results are
  ~8 KB per head, so a handful fill the 64 KiB pipe, and from then on the feeder is
  mid-write whenever the pipe is full.
- Without the thread it was a race: the rate-limited `check()` before a read catches deaths
  older than 0.5 s, but a tight submit/drain loop can reach the torn message inside that
  window. Now only the reader thread is stranded. It keeps that queue's read lock until the
  process exits, and it's a daemon, so exit isn't delayed. A torn message between two
  children (InterpRunner, scanPatterns) blocks only the reading child; the parent sees the
  writer's sentinel and terminates everyone.
- If a read raises (an item that can't be unpickled, say), the reader passes the exception
  to `get`, which raises it. That reader exits, and the next `get` starts a new one.
- `join()` and `terminate()` stop the readers with a flag; each exits once its queue stays
  empty for one poll interval. Items already read stay readable after `join()`.
- A child-side alternative (on an exception, close the child's queues and give the feeders
  ~2 s before `os._exit`) was considered and not added: it doesn't cover SIGKILL and relies
  on multiprocessing's feeder thread naming.

Consequences, which are the usage rules in the module docstring:
- Once a queue is read through the supervisor, read it only with `get`/`empty`. The reader
  drains it, so `q.empty()` is almost always True. TBP (`outputReady`, `getOutput*`) and
  `ParallelCounter.addQuery` use `sup.empty()` for this reason.
- `maxsize` on a queue the parent reads doesn't hold the children back, because the buffer
  is unbounded. No BPReveal site has one. A bounded buffer (`maxsize=1`) would restore the
  backpressure at the cost of a timed put loop in the reader and items dropped on stop;
  Charles kept it unbounded.
- `join()` can deadlock if a child has more than 64 KiB of unread output in a queue the
  parent has never read: the child can't exit, because its feeder is blocked on the full
  pipe and a normal exit joins the feeder. Call `get` or `empty` on that queue once first.
- Start every child before the first `get`/`empty`. Forking with reader threads running is
  the usual hazard of forking a multithreaded process: only the forking thread exists in the
  child, and a thread-level lock held at that instant stays held. The readers mostly sit in
  `poll()` holding only the queue's cross-process lock, so the real exposure is small
  (unpickling can take import locks). Python 3.12 emits a `DeprecationWarning` (hidden by the
  default filters) for a fork with live threads. The parent is often multithreaded anyway:
  queue feeder threads start on its first `put`, and TF starts threads if loaded.

**`newQueue(maxsize)`** returns a fork-context `Queue` with `cancel_join_thread()` already
called in the creating (parent) process. A process that has put data on a queue normally
waits at exit until its feeder thread has flushed it into the pipe. If the reader died, or
stopped reading (a TBP left running with a backlog), the parent hangs at exit. Skipping the
wait is safe because every site consumes its results before the parent exits, and because the
flag is per process: `Queue._after_fork` resets it in children, so children still deliver
their output before exiting.

**The child wrapper (`_childMain`).**
1. `watchParent()`.
2. `target(*args)`. On a normal return, multiprocessing's normal exit flushes the child's
   queues and the child exits 0.
3. On an exception: print `Process <name>:` and the traceback, flush stdio, `os._exit(1)`.
   - Why `os._exit`: a child that put more than 64 KiB on an unread queue and then raises
     doesn't exit otherwise. It sits in multiprocessing's exit handler joining its feeder
     thread, with `exitcode None`, indistinguishable from a working child. Its unsent data is
     worthless anyway.
   - `sys.exit(1)` doesn't skip that wait: `SystemExit` unwinds into `Process._bootstrap`,
     whose `finally` runs `util._exit_function()` (the feeder joins) and then
     `threading._shutdown()`. Letting the exception propagate has the same problem, and the
     traceback would print only after the joins.
   - `sys.exit(0)` or `sys.exit(None)` counts as a normal return. `sys.exit(n)` exits with n
     for 1 ≤ n ≤ 255 and with 1 otherwise (`sys.exit(256)` would wrap to 0).
     `sys.exit("msg")` prints the message and exits 1. KeyboardInterrupt is included.

**Fork only.** Processes and queues come from `multiprocessing.get_context("fork")`,
whatever the process-wide default. Each `Supervisor()` checks
`get_start_method(allow_none=True)`; anything but `None`, `"fork"` or the platform default
(`get_all_start_methods()[0]`, which doesn't fix the method) logs one warning per process
(`logUtils.logFirstN`). Reasons:
- InterpRunner hands its batchers a metric closure (`profileMetric.<locals>.metric`), which
  can't be pickled (old gotcha 16). Fork has no pickling constraints on targets or args.
- A forked child ends with `os._exit` and never runs interpreter teardown, so a nonzero exit
  code always means it failed while working; no "finished cleanly" bookkeeping is needed.
- Charles: changing the start method around a multiprocessing library is on the user.

Consequence: a user who loaded TF and then set spawn so that TBP would work now gets a forked
batcher that fails the TF-already-loaded assert, which is an immediate `ChildProcessError`
plus the warning. The platform default is exempt because 3.14 made forkserver the Linux
default: without the exemption, any `Pool()` or `Queue()` from the default context fixes the
method to forkserver, and every later Supervisor would warn "set to 'forkserver'" although
nobody chose it. The price: on 3.14, a user who sets forkserver on purpose gets no warning.
`test_supervisor` covers the three cases.

**Parent death (`watchParent`).** A daemon thread in each child writes one line to stderr
and calls `os._exit(1)` when `multiprocessing.parent_process()`'s sentinel fires, or when a
check every `PARENT_POLL_INTERVAL` (1 s) finds `os.getppid() != parent.pid`.
- Why both checks: every process the parent forks *later* (including a user's `Pool`
  worker) inherits the parent's write end of this child's sentinel pipe, because
  multiprocessing's `Popen` keeps it open in the parent. The sentinel then fires only when
  those siblings exit too (measured: 8 s late, when the sibling exited). `getppid()` changes
  the moment the parent dies.
- Why compare with `parent.pid` and not `getppid()` taken at startup: it also catches a
  parent that died between the fork and the watcher starting.
- Why not `prctl(PR_SET_PDEATHSIG)`: Linux sends it when the parent *thread* that forked the
  child exits, not the process. A TBP started from a worker thread would die with that thread.
- Public so it can be a `ProcessPoolExecutor` initializer. The "already watching" flag lives
  on `current_process()`, which is a fresh object after a fork, so it can't leak to children.
- A child inside a long GIL-holding C call can't run the watcher until the call returns.
- No SIGTERM handler, because a library shouldn't install signal handlers. A parent killed by
  SIGTERM (which skips atexit) or SIGKILL is covered by the watcher; `scancel` kills the
  whole job cgroup anyway.

**`ChildProcessError` details.**
- It's an `OSError` subclass (the builtin is meant for ECHILD), so an `except OSError:`
  around a supervised call also catches a child's failure. Keep such `try` blocks narrow.
  Charles chose the builtin over a custom `RuntimeError` subclass on 2026-12-04, knowing this.
- It's raised `from None` in `_raiseIfFailed`. `get` and `put` notice a failure while
  handling the `queue.Empty`/`queue.Full` of a poll slice, and without `from None` every
  traceback would start with that, then "During handling of the above exception...". Side
  effect: an exception the caller was handling isn't printed either (it's in `__context__`).
- Not `queue.Empty` (what the old TBP effectively raised after 600 s): that's documented as
  "the batcher is empty", so drain loops would stop quietly with partial results.
- `scanPatterns` raised `RuntimeError` for a dead child before fd65429.

**Measured.** Stdlib scenarios: failure to exception 0.50–0.51 s; parent SIGKILL to
children gone 0.5 s (with a later-forked sibling), 0.05 s (executor). GPU integration run
(2026-12-07, `5448723` with and without the change): outputs identical for metapeak,
ParallelCounter, metrics and `easyPredict`, `easyInterpretFlat` counts within 9.5e-7. Seven
injected faults all raised within 0.6 s with no children left; the old code hung on all four
CPU-only faults until a 120 s cap.

**Not handled / known limitations.**
1. A child that is alive but stuck (deadlock, spin). Out of scope by decision.
2. An item the parent's feeder can't pickle (say, an unpicklable TBP `label`) is printed and
   dropped by multiprocessing's feeder thread, and the parent waits for its result forever.
   (With CrashQueue it got `queue.Empty` after 600 s.) Same "stuck, not dead" class.
3. A `get` after every child exited 0 without sending waits forever. Skipped by decision:
   only a bug in BPReveal's own child code can cause it.
4. A leaked feeder thread after a failure: if a child dies with input still queued for it,
   the parent's feeder thread for that queue stays blocked on the full pipe, holding its
   buffer (up to 10000 sequences per TBP batcher), until the process exits. It affects a
   Jupyter session that repeatedly catches the error and calls `clear()`, or that leaves a
   `with predictor:` block early with input queued. Not a regression; a fix would need the
   private `_reader`/`_writer`, and draining the pipe ourselves can block on a torn message.
5. Each torn message strands one daemon reader thread for the life of the process.
6. A parent busy elsewhere (long work between TBP calls) notices a death at its next call.
7. A file a saver or writer was writing is left partial on failure. Whether to delete or
   rename it is open.
8. `Supervisor` and TBP are not thread-safe. Use each from one thread.

**Tests.** `test_child_failure.py` (2026-12-09) is the dead-child regression test, one case
per way of waiting: interpretPisa with a `head-id` the model lacks (a batcher raises; the
parent only joins), a SIGKILLed TBP batcher (put/get), and a SIGKILLed metrics calculator
(get loop). Each asserts `ChildProcessError` (exit 1 for the CLI) within seconds, the failed
child named, and nothing left in the process group. Checked against mutants (2026-12-09):
with `_reap` ignoring failures, all three cases hang and fail; with `_reap` raising without
`terminate()`, only the TBP case fails, because metrics and InterpRunner still terminate
their children when the exception leaves their `with sup:` block. The 25 stdlib
scenario tests and the GPU fault-injection harness used during development lived in the
uncommitted `claude/` scratch area. `test_multiproc.py` covers submit-everything-then-read
and `start()` while running. `test_easy_functions.TestInterpretRunnerStartMethod` covers
fork-only under a spawn default.

---

### System 1: InterpRunner (`src/internal/interpretUtils.py`)

Used by PISA and flat interpretation (`interpretPisa.py`, `interpretFlat.py`).

**Topology:**
```
[Generator process]
        |
        | inQueue[0]         inQueue[1]
        ↓                         ↓
[Batcher 0] [Batcher 1]   [Batcher 2] [Batcher 3]   ← one group per metric
        |         |               |         |
        └────┬────┘               └────┬────┘
          outQueue[0]             outQueue[1]
               |                      |
          [Saver 0]              [Saver 1]
```

**Rules:**
- Generator broadcasts every `Query` to **all** `inQueue`s (one per metric).
- Multiple batchers per metric compete for items from the **same** `inQueue` (load-balanced).
- `numThreads` = total batcher processes; must be `>= len(metrics)` AND a multiple of `len(metrics)`.
- Saver counts `None` sentinels: each batcher sends one `None` when exhausted; saver waits for `numBatchers` Nones before calling `done()`.
- `memFrac` per batcher: 1 thread→0.9, 2→0.4, 3→0.25, 4+→0.7/N. Set before loading TF.
- All children are supervised, started in the order generator, batchers, savers. Queues are
  `newQueue(100)`. `run()` is `with sup: sup.start(); sup.join()`.
- If every child succeeded, `parentFinish()` is called on each Saver **in the parent**. If
  any child failed, `run()` raises `ChildProcessError`, `parentFinish()` is not called, and
  the CLI exits 1 (an h5 a saver was writing is left partial). Calling `run()` twice re-runs
  `parentFinish()` (the second `start()`/`join()` are no-ops) where the old code raised.

**Sentinel:** `None` (put into queue by generator/batcher at end of stream).

**Key classes:**
- `Query(oneHotSequence, passData, index, description, chromName=None, start=None, end=None)`
  (created by Generator, consumed by Batcher). Since 5.3.0 the coordinates and name are
  explicit fields; `passData` is now an opaque user object (`None` from the bed/fasta
  generators, `""`/user list from `ListGenerator`). Before 5.3.0 `passData` carried
  `(chrom, pos)`/`(chrom, start, end)` or the fasta `>` line. `start` = PISA output base,
  or leftmost INPUT base for flat; `end` (flat only) exclusive.
- `Result(inputPrediction, shufflePredictions, query, shap)` (created by Batcher, consumed
  by Saver) copies `sequence`, `passData`, `index`, `description`, `chromName`, `start`, `end`
  from the query. Savers write coords from `chromName`/`start`/`end` and collect one
  description per sample in `self._descriptions` (pre-filled with `""`), written as a
  fixed-length string dataset in `done()` (2620d97). `ListGenerator` gives every query `""`,
  but it only feeds `FlatListSaver` (`easyInterpretFlat`), which writes no h5.
- `Generator` subclasses: `ListGenerator`, `FastaGenerator`, `FlatBedGenerator`, `PisaBedGenerator`
- `Saver` subclasses: `FlatH5Saver`, `PisaH5Saver`, `FlatListSaver`
- `_ShapBatcher`: runs DeepSHAP (for PISA/flat interpretation)
- `_IsmBatcher`: runs ISM (in silico mutagenesis) — does its own internal batching; external batchSize is always 1

**`FlatListSaver` shared memory trick:** Since child-process data doesn't survive after the process exits, `FlatListSaver` uses `multiprocessing.Array` (ctypes `c_float`/`c_int8`) to share results with the parent. `done()` (in child) writes to the shared arrays; `parentFinish()` (in parent, after child exits) reads them. Note: stored as `float32`, not `float16` (`IMPORTANCE_T`), because ctypes has no float16.

---

### System 2: ThreadedBatchPredictor (`src/utils.py`)

Used by `makePredictions.py` and `easyPredict()`. `gaOptimize.Population` uses whatever
predictor the caller passes. `runGa.py` and `test_ga_population` pass a plain
`BatchPredictor`.

**Topology:**
```
[Parent thread]
  submit → inQueue[0] → [BatcherProcess 0] → outQueue[0] → getOutput()
  submit → inQueue[1] → [BatcherProcess 1] → outQueue[1] ↗ (via _outQueueOrder)
  submit → inQueue[0] → (round-robin)
```

**Each child process runs a `BatchPredictor`** (single-process synchronous predictor) in
`_batcherThread`, reading its `inQueue`. Inputs are `(sequence, label)` tuples; the only
control message is `"finishBatch"`. It runs until the parent terminates it. Its 0.1 s idle
poll with the partial-batch heuristic (`_inWaiting > batchSize / numWaits`) is what lets
`outputReady()` see a partial batch finish while the caller submits slowly.

**Order preservation:** parent keeps `_outQueueOrder` deque; each submission records which child queue it went to. `getOutput()` pops from `_outQueueOrder` to know which child to read from next.

**Backpressure:**
- The bounded inQueue (10000) is the backpressure: `submitOHE` (`sup.put`) blocks while a
  batcher has 10000 unread queries, so the caller can't outrun the GPU.
- The outQueue is unbounded, so a batcher never blocks on its results. Submitting
  everything and then reading works for any N (`test_multiproc`); unread results cost the
  same memory as in a plain `BatchPredictor`.
- The child's `BatchPredictor` runs a batch on its own once `_inWaiting >= batchSize * 16`.
  That constant is no longer paired with anything.
- History: a semaphore (`batchSize * numThreads * 32`), a forced-output "deadlock" branch,
  `outQueue.full()` guards and a 6 s acquire escape arrived together in `345c6e8` to fix
  "queues would time out". The root cause was a bounded outQueue plus CrashQueue's 600 s
  timeouts. All of it was removed in fd65429.

**Supervision:**
- `submitOHE` is `sup.put(inQueue, ...)`.
- `outputReady()` runs the rate-limited `check()` and returns `not sup.empty(outQueue)`.
  makePredictions only calls `getOutput` once `outputReady()` says True, so this is where
  its loop notices a dead batcher.
- `getOutput`/`getOutputProfile`: if `sup.empty(outQueue)`, send `"finishBatch"` with
  `sup.put`; then `sup.get(outQueue)`.
- After a batcher dies, a call within about a second raises `ChildProcessError` (checks are
  rate-limited, so not necessarily the very next one). In-flight results are lost.

**Lifecycle:**
- `start()`: makes a `Supervisor`, the queues and the batchers, and starts them. If that
  fails partway (fork hitting ENOMEM), it terminates the ones it started and leaves the
  object restartable. If already running, it warns and does nothing (regression test in
  `test_multiproc.py`: before 5.3.0 / `2fc9322` it replaced the semaphore while running).
- `stop()` is `sup.terminate()` and never raises for a dead batcher (you heard about that
  from whichever call noticed it). State is reset in a `finally`, so an interrupted stop
  leaves the object stopped and restartable. No grace period: unretrieved results are
  discarded anyway, and the kernel and CUDA driver reclaim GPU memory however the process
  exits.
- `clear()`: stop + start (reloads the model in the child). It works after a crash, but
  Charles's docstring recommends fixing the cause instead.
- Context manager: nestable. `__enter__` calls `start()` only at depth 0 and increments the
  depth *after* `start()` succeeds (Python doesn't call `__exit__` when `__enter__` raises, so
  incrementing first would leave the depth stuck at 1). It returns `self`, as does
  `BatchPredictor.__enter__`. `__exit__` stops at depth 0. A predictor made with
  `start=True` and then used in `with` is stopped at the end of the block; `gaOptimize`'s
  `with self.predictor:` around each generation does this.
- `__del__`: if running, `stop()`. An exception is re-raised (Python reports it as
  "Exception ignored in ..." and carries on) unless `sys is None or sys.is_finalizing()`.
  At interpreter shutdown, multiprocessing's atexit handler has already terminated the daemon
  batchers, and module globals may already be `None`: CPython wipes the dicts of surviving
  modules in reverse import order, `sys` and `builtins` last. `sys.is_finalizing()` is False
  inside atexit handlers and True during module teardown. `sys` itself is `None` once
  `utils`' own dict is wiped, hence the `is not None`. (The stdlib's alternative is binding
  what `__del__` needs as default arguments, like `subprocess.Popen.__del__`.) A raise
  mid-run means a TBP/supervisor bug or misuse, so it stays visible.

**TF isolation constraint** (critical): `_batcherThread` asserts `not constants.getTensorflowLoaded()` at entry. This means **the parent process must not import tensorflow or call `loadModel()`/`setMemoryGrowth()`/`limitMemoryUsage()` before spawning a `ThreadedBatchPredictor`**. The `GLOBAL_TENSORFLOW_LOADED` flag is set by any of those functions. Once set, `ThreadedBatchPredictor`, `easyPredict()`, and `easyInterpretFlat()` become unavailable. This is enforced at runtime and will raise an AssertionError.

**Control message:** string `"finishBatch"` to force-flush pending work. There is no
shutdown message; the batchers are terminated.

---

### System 3: `scanPatterns` in `src/motifUtils.py`

Used by `motifScan.py` for scanning contribution score HDF5 files for motif hits.

**Topology:**
```
[Main thread] → queryQueue → [Scanner 0] → hitQueue → [Writer process]
                           → [Scanner 1] ↗
                           → [Scanner N-2] ↗
```

- `numThreads` total: 1 main thread (query generator) + `(numThreads - 2)` scanner processes + 1 writer process. Minimum 3.
- Main thread feeds integer indices (0..numRegions-1) into `queryQueue`, then sends `numThreads-2` copies of `-1` (one per scanner) as sentinels.
- Each scanner process creates a `PatternScanner`, loops reading from `queryQueue`, calls `scanner.scanIndex(idx)` for each, and calls `scanner.done()` (which sends a `-1` to `hitQueue`) on receiving `-1`.
- Writer process counts down from `numThreads - 2`; when it reaches 0, closes the TSV and exits.
- **No GPU involved**; purely CPU-bound.
- Supervised; both queues are `newQueue(1024)`. The main thread feeds through `sup.put`, so a
  dead scanner or writer is noticed even while it's blocked on a full queryQueue. The writer
  waits as long as it takes for hits (the old 11 × 600 s retry loop, about 110 min, is gone).
  `sup.join()` raises `ChildProcessError` (before fd65429, an explicit `exitcode` check
  raised `RuntimeError`).

**Sentinel:** integer `-1` (not `None`).

---

### Other sites: metrics, metapeak, ParallelCounter, predictToBigwig

- **`runMetrics`:** calculators and the region reader are supervised children (calculators
  start first). The parent reads `numberQueue` with `sup.get`, then runs `receiveThread`
  itself; that was a separate writer process before fd65429. `receiveThread` requires the
  supervisor, and because it now runs in the caller's process it closes the output file
  only if it opened one, and just flushes stdout otherwise. BUG-28b (a `track` line in the
  bed) still fails, but in about 0.5 s instead of 600 s.
- **`metapeak`:** `with Supervisor(...)`, one result per worker, then `join()`. An interrupt
  (Ctrl-C in Jupyter) terminates the workers.
- **`ParallelCounter`:** workers are daemon processes owned by a supervisor. `self.threads`
  still lists them (it's a public attribute). `addQuery`, `getResult` and `done` go through
  the supervisor, and `addQuery`'s drain loop asks `sup.empty(outQueue)`. `__del__`
  terminates the workers if the counter is collected without `done()`.
- **`writeBigWig` (predictToBigwig):** `ProcessPoolExecutor(numThreads,
  mp_context=fork, initializer=watchParent).map`, collected with `list()` in order. A killed
  worker raises `BrokenProcessPool` (the old `Pool.map` hung forever). On any exception in
  the parent, including Ctrl-C, it calls `executor.terminate_workers()` (new in Python 3.14),
  which calls `shutdown(wait=False, cancel_futures=True)` and then terminates the live
  workers. Why terminate: `cancel_futures` drops only chromosomes that haven't started, and
  interpreter exit waits for running ones (measured 38.5 s vs 0.00 s for 20 s tasks).
  `predictToBigwig.test_failure_stops_workers` covers Ctrl-C and a worker that raises.

---

### Cross-system TF isolation rules

The `GLOBAL_TENSORFLOW_LOADED` flag (in `src/internal/constants.py`) prevents TF from being loaded in a parent that then forks children needing a clean TF state.

**Functions that SET the flag** (and thus block child spawning):
- `utils.loadModel()`
- `utils.setMemoryGrowth()`
- `utils.limitMemoryUsage()`
- Any direct `import tensorflow` or `import keras`

**Functions that CHECK the flag** (and will raise AssertionError if set):
- `utils.easyPredict()`
- `utils.easyInterpretFlat()`
- `_batcherThread()` (the `ThreadedBatchPredictor` child entry point)

**Safe pattern** for a script that needs both predictions and interpretation:
```python
# Do all ThreadedBatchPredictor / InterpRunner work FIRST
predictor = ThreadedBatchPredictor(modelFname, 64)
with predictor:
    # make predictions
# NOW it's safe to load TF directly
model = utils.loadModel(modelFname)
preds = model.predict(...)
```

**Footgun**: importing `bpreveal.internal.shap` or `bpreveal.losses` in the parent also triggers TF loading. Batchers do `import bpreveal.internal.shap` inside the child process function for this reason.

---

### Architectural change checklist

If you modify the model's head structure (add a head, change num_strands, etc.):

1. **InterpRunner**: `numThreads` must remain a multiple of `len(metrics)`. Adding a new metric (e.g., for a new head) means adding a new metric function, a new Saver, and possibly increasing `numThreads`.
2. **`_generalBatcherThread` memFrac**: The hard-coded fractions (0.9/0.4/0.25) are for 1/2/3 total batcher threads. If you add metrics → more batchers → fraction table needs updating.
3. **ThreadedBatchPredictor**: The child `BatchPredictor` reads model output ordering as `preds[j]` (logits) then `preds[j + numHeads]` (logcounts). If the output tensor ordering changes, the output-parsing loop in `BatchPredictor.runBatch()` breaks.
4. **`easyInterpretFlat`**: hardcodes `numThreads=2` (one per metric: profile + counts). Adding a third metric requires changing this call.
5. **motifScan**: No TF involved; immune to model changes. Only the HDF5 contrib file format matters.
