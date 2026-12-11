# Test Suite (`test/unit`)

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

*Built 2026-07 to 2026-11 with Claude Code; committed in `5846358`. Extended on 2026-11-12 by a
coverage review (23 new modules, 195 tests; not yet committed at the time of writing).*

## Running

```
etc/runTests.py --fast --no-gpu      # the runner (2026-11-24); --help for flags
python -m unittest discover -s test/unit        # from the repo root; whole suite
python -m unittest -v models.test_model_predictions   # from test/unit; one module
```

**`etc/runTests.py`** (added 2026-11-24, Claude Code) selects modules by the tags each one
declares on its hook line (`subprocessLoadTests(tags={...})`; `gpu`, `slow`, `plots`,
`schema`; see `suiteSetup.KNOWN_TAGS`). Selection flags add modules and `--no-gpu` removes
them. It prints one line per module plus the failures (`-v` adds file:line), and writes
everything else to `test/output/<date>_<commit>/log.txt` (gitignored), along with
`failed.txt` for `--failed`. "Slow" means over `suiteSetup.FAST_LIMIT_SECONDS` (5 s) for the
whole module. On 2026-11-24, `--fast --no-gpu` was 28 modules in ~30 s. A new module must
declare tags; `test_suite_wiring` checks.

As of 2026-11-12 the full suite has **431 tests**. Under coverage.py it took 613 s on an RTX
3090 Ti; the plain run time was not measured then (the 236-test suite took about 140 s). The
expected result was `OK (expected failures=1)`, the one being gotcha 16. `fd65429` fixed that
and removed the decorator, so the expected result is now plain `OK` (the full suite hasn't
been rerun since; the affected modules passed). Uses **`unittest`, not pytest.** The
`bpreveal-312test` env is the one Charles uses for this suite.

Statement coverage of `src/` was 54% before the 2026-11-12 additions and 79% after
(like for like). Still untested:
- the motif tools (motifScan, motifSeqletCutoffs, motifAddQuantiles, most of motifUtils), which
  wait for a MoDISco file that matches a demo model;
- `showTrainingProgress` (a curses TUI);
- `showModel` (deprecated);
- the MoDISco/GUI parts of `plotting`.

## Structure

- One subdirectory per source module (`bedUtils/`, `gaOptimize/`, `models/`, ...), plus
  top-level modules, among them:
  - `test_pipeline_smoke.py`: prepareTrainingData → trainSoloModel → makePredictions →
    interpretPisa on real yeast MNase data.
  - `test_multiproc.py`: ThreadedBatchPredictor backpressure (submit everything, then read)
    and `start()` regressions.
  - `test_child_failure.py` (2026-12-09): a dead child process gives a prompt
    `ChildProcessError` and leaves no processes (gotcha 19's regression test; see
    `multiprocessing.md`, "Tests"). About 15 s.
  - `test_supervisor.py`: the Supervisor's start-method warning.
  - `test_suite_wiring.py`: tests the runner itself, using `suiteFixtures/`.
- **`suiteSetup.py`** runs each test module in its own `sys.executable` subprocess. The child
  logs per-test outcomes as JSON lines, and the parent replays them, so output looks like a
  normal run. Why: TF grabs nearly all GPU memory on first touch and never frees it, which
  would starve tests that start their own GPU workers. The module docstring has the full
  rationale and gotchas. Every test module:
  1. has a "made with an AI tool" note in its docstring (`test_schemas.py` excepted, per
     Charles);
  2. finds fixtures through `suiteSetup.demoDataPath()`. Missing data fails loudly at import,
     never with a SkipTest;
  3. ends with `load_tests = suiteSetup.subprocessLoadTests()`.
- **A module must not touch the GPU at import.** Discovery imports every module into the
  runner. `import bpreveal.losses` initializes the GPU (module-level `tf.constant`, about
  20 GB preallocated), so `test_losses` imports it lazily. The runner reports an ERROR if it
  holds GPU memory.
- Which modules use the GPU in their own process (probed 2026-11-10): `losses`, `layers`,
  `models.test_old_model_format` (~20.6 GB), and `models.test_model_predictions` (~550 MB).
  `easy_functions`, `multiproc` and `pipeline_smoke` use it only in children.
  `test_multiproc`'s driver spawns its batchers.
- **Modules added 2026-11-12** (from code reading, not probed):
  - **Run `bin/` tools as subprocesses, then load TF in-process after them:**
    `training.test_bias_workflow`, `interpretFlat.test_interpret_flat`,
    `makePredictions.test_multihead_fasta`. They call `setMemoryGrowth()` first.
  - **Run an `InterpRunner` first, then TF in-process:** `interpretUtils.test_ism_backend`.
    Order matters: the runner refuses to start once TF is loaded.
  - **TF in-process only:** `gaOptimize.test_ga_population` (BatchPredictor).
  - **Subprocess tools only:** `predictToBigwig.test_predict_to_bigwig` and
    `plotting.test_make_pisa_figure`.
  - **CPU-only:** `prepareBed`, `metrics`, `interpreter`, `bedUtils.test_bedutils_extra`,
    `tools/*`, `lengthCalc`, `checkJson`, `ushuffle`.
- **Figures for review:** `suiteSetup.keepFigureForReview()` saves a stamped copy of a png to
  `$BPREVEAL_TEST_FIGURE_DIR` when that is set (default: nothing kept; `etc/runTests.py
  --plots` sets it). `plotting/test_make_pisa_figure.py` and `training/test_bias_workflow.py`
  (the makeLossPlots pngs) use it. Use it in any future figure-producing test, and tag the
  module `plots`.
- **Tests and known bugs:** tests in `test/unit` must pass. A test that has to steer around a
  known bug says so in its docstring (gotchas 20-25 and the list after them). Don't add
  `expectedFailure` tests for them (Charles, 2026-11-12).
- **Data:** fixtures live in `demoData/`: `sacCer3.fa`, `mnase_midpoint.bw`,
  `data/mnase_{3,5}.bw` (fragment ends; the two tasks of the demo models), `data/pho4_{pos,neg}.bw`,
  `abf1.bed` (656 Abf1 motif hits, BED6 with score), models, the oskn demo, the 5.2.2 PISA files
  (no coordinates. `tools/test_shiftPisa.py` locates their first 400 rows as consecutive chrII
  bases by searching sacCer3; the rest was not checked) and `generatorTest/`. Most 2026-11-12
  model tests use `models/joint_0.75_residual.keras` (input 3092, output 1000, 1 head × 2 tasks). The reference `.npz`
  snapshots are committed in `test/unit/models/`. Regenerate them with
  `makeReferencePredictions.py` or `makeOldModelReference.py`, and only after showing the
  new outputs are correct by other means. demoData has no mm10/dm6 fasta, so the
  `noResidual` and `oskn_combined` model tests are structural only.

## Philosophy (Charles's direction)

- **Real and correct beats fast.** The acceptance test (`doc/demos/osknAcceptance.ipynb`)
  takes ~6 h and runs once per release, and development is not driven by a fast test loop.
  Use real models and real data. Assert against **independently derived** expected values
  (hand-worked examples, a second reference computation, pysam/pyBigWig) rather than
  restating the implementation. Don't mock for speed. Prefer workflow tests where they cover
  the behavior.
- **Numerical tolerances.** Never assert bit-exact model output, and don't contort a test to
  keep the arithmetic identical. Size model-output tolerances for ~1e-3 *relative* noise
  (TF32 now, and the PyTorch port later), with an `rtol` term, because logits reach |137|
  in transformation and combined models. Currently:
  - `test_model_predictions` uses `atol=2e-2, rtol=1e-3`;
  - the PISA-vs-makePredictions alignment check in `test_pipeline_smoke` uses `atol=2e-2`;
  - `utils/test_easy_functions` compares profiles (reads per base) with
    `atol=1e-3, rtol=1e-2`.

  How to size them:
  - Measure spread across *separate processes* and different batch shapes, with TF32 on.
  - For stochastic quantities (SHAP with N shuffles, short training runs), assert a range
    derived from several observed runs.
  - State in the docstring what was measured.

  Reference measurements on an RTX 3090 Ti:
  - On TF 2.20 / Python 3.12, the four `.keras` demo models moved ≤3.1e-5 with TF32
    toggled, the old `yeast_mnase_residual.model` moved 5.7e-3, and a batch-shape change
    alone moved logits by up to 3e-5.
  - On TF 2.22 / Python 3.14 (2026-12-08), with TF32 on, `solo_0.75` profiles differ
    between separate easyPredict calls (or batch shapes) by up to 4.5e-3 relative per base.
    A repeat of the identical call differs as much. With `NVIDIA_TF32_OVERRIDE=0` the
    difference is ≤3.2e-5.
  - Per base, TF32 noise in profile space can therefore exceed 1e-3 relative. Charles
    judged a 1e-2 relative tolerance acceptable for profile comparisons, because the
    models themselves are far less precise than that.

## Known gaps

- `test_pipeline_smoke.test_predictions_structure` still asserts `coords_stop`, and its
  docstring describes the pre-`c8a7837` naming. (`coords_end` and the hardlink are now pinned
  in `predictToBigwig/test_predict_to_bigwig.py`.)
- The bugs in gotchas 20-25 and the list after them are deliberately not pinned; their
  regression tests come with the fixes.
- Killing only the runner PID orphans module subprocesses. Ctrl-C is fine.
- `utils/test_easy_functions.py`'s timeout kills only its worker, not that worker's batchers.
- `predictUtils.addGenomeInfo`'s uint64 path is not covered.
- `etc/runTests.py --no-gpu` skips the `gpu` modules and runs the rest with
  `CUDA_VISIBLE_DEVICES=""`. Running the `gpu` modules on the CPU is not supported (their
  tolerances were measured on a GPU).
- `demoData/generatorTest/generatorTest.json`'s `output-prefix`/`train-data`/`val-data` are
  placeholders (`unused-by-test_generators/...`). The test reads only `settings`/`heads`, and
  there is no `nonpeak_val.h5`, so the config is not runnable as a training config.
