# Gotchas

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

## Key Implementation Gotchas

1. **Output index for counts**: `model.outputs[numHeads + headID]`, not `[headID]`.
   Profile outputs come first, counts outputs second.

2. **MODEL_ONEHOT_T must be float32**: passing uint8 to the model destroys PISA values
   (reason is mysterious but empirically confirmed).

3. **SHAP breaks on `Dense` layers**: use `linearRegression` (Conv1D kernel=1) instead.
   Old models (pre-4.3.0) used Dense and cannot be shapped — `isShappable()` detects this.

4. **SHAP breaks on `logaddexp`/`SelectV2`**: use `CountsLogSumExp` layer instead of
   `tf.math.logaddexp`.

5. **FixLossCallback is mandatory**: Keras 3.0 computes total loss differently from the
   weighted sum. Without this callback, early stopping and LR reduction fire on wrong values.

6. **correct-receptive-field**: the receptiveField formula has an off-by-one. Default is True
   (correct) since 5.0.0. Old PISA files may need `correct-receptive-field: false`.

7. **Auto-cropdown**: if the residual model has larger inputLength than the solo model,
   a Cropping1D is inserted. The solo model does NOT need to have the same inputLength.
   Implemented in 3.2.0 (not 3.0.0) by Melanie Weilert; see the changelog.

8. **Config files are not plain JSON**: they are parsed by `interpreter.evalFile()`, which
   supports Python expressions. Do not use `json.load()` to parse them.

9. **`easyPredict` / `easyInterpretFlat`**: cannot be called after TF has been imported.
   They spawn a separate process to free the GPU when done. Check `GLOBAL_TENSORFLOW_LOADED`.

10. **Thread/process lifecycle**: Generators, Savers, and Batchers must only open files in
    `construct()` (called in child process), not in `__init__()` (called in parent). This
    is because file handles are not safely picklable across `multiprocessing.Process` forks.

11. **Model file extension change**: `.model` → `.keras` in BPReveal 5.0. `loadModel()` handles
    both but emits warnings for old-style `.model` files. Config files should use `.keras`.

12. **PISA shap dimension**: PisaH5Saver crops shap to `result.shap[:self.receptiveField]`
    — the input sequence has length `inputLength` but only `receptiveField` bases are stored.

13. **FlatH5Saver chunk buffering**: results arrive out-of-order (batchers run in parallel).
    Results are accumulated per chunk; a chunk is only written to HDF5 when all slots are filled.
    This keeps memory use bounded without requiring in-order arrival.

14. **`prepareTrainingData` needs ≥ H5_CHUNK_SIZE (128) regions.** This is a documented
    limitation, **not a bug** (Charles, 2026-11-11). Datasets are created with
    `chunks=(128, ...)` and h5py rejects a chunk larger than the dataset, so 127 regions crash
    and 128 work. The `regions` entry in `prepareTrainingData`'s docstring documents it, and
    `test_pipeline_smoke.TestSmallDatasetChunking` pins only that 128 works.

15. **`limitMemoryUsage()` silently no-ops when `nvidia-smi` is missing.** Not a bug
    (Charles, 2026-11-10: a machine without `nvidia-smi` is the user's problem). Seen on a
    workstation with an RTX 3090 Ti that TF can see but no `nvidia-smi` binary. The function
    warns "I don't think one is available" and returns 0. TF then preallocates all free VRAM
    in each batcher, and the second concurrent TF process runs out of memory. In tests, any
    module that runs TF in-process must call `setMemoryGrowth()` first.
    Related: `setMemoryGrowth()` logs "Not using GPU, or TF already loaded." (reworded in
    `7adb85c`) when it can't set growth, including when the GPU was already initialized.
    That doesn't necessarily mean the GPU is unused.

16. **(Fixed in `fd65429`, 2026-12-07.) The interpretation pipeline required a `fork` start
    method.** `InterpRunner` passes a locally-defined metric closure to its batcher
    processes; under a spawn default it either raised
    `AttributeError: Can't get local object 'profileMetric.<locals>.metric'` or hung with the
    batchers asleep on their queues. The supervisor now always forks BPReveal's children (and
    warns once if the user set another start method). The `expectedFailure` and the
    `set_start_method("fork", force=True)` workaround in
    `test/unit/utils/test_easy_functions.py` are gone; the test is a regular test now.

17. **BED3 input stores description `"."`.** The bed generators take `r.name` from pybedtools,
    which is `"."` for a BED3 interval. The 5.3.0 interpretPisa docs said `""`; Charles fixed
    the docstring upstream (2026-10-30), so `"."` is intended. Pinned in
    `test/unit/test_pipeline_smoke.py` (`test_pisa_unnamed_bed_description_is_dot`).

18. **TF32 makes cross-process predictions differ by ~1e-3.** On an RTX 3090 Ti (Ampere),
    TF enables TF32 by default, and cuDNN's per-process, per-batch-shape algorithm
    choice decides whether a conv uses it. The same model can then give logits up to ~2.3e-3
    apart in two tools (relative ~3e-4). `NVIDIA_TF32_OVERRIDE=0` removes it. Measured
    2026-10-30 by comparing `interpretPisa`'s `input_predictions` with `makePredictions`
    logits on the same bases, with TF32 on and off. Size test tolerances with this
    in mind (see "Numerical tolerances" in `testing.md`). PyTorch's
    `torch.backends.cudnn.allow_tf32` also defaults to True, so the port will likely see the
    same thing. (That default is from memory and has not been checked.)

19. **(Fixed in `fd65429`, 2026-12-07.) A dead interpretation batcher made `interpretPisa`
    exit 0 with a broken file.** Seen: an assert in `limitMemoryUsage`'s free-memory check
    when the GPU was busy. The batcher became a zombie, the pipeline stalled for
    `QUEUE_TIMEOUT` (600 s) per stage, and the tool exited **0** with an unreadable h5,
    because `InterpRunner.run` `join()`ed children in a fixed order and never checked
    `exitcode`. Every multiprocessing site had a variant of this. All of them now go through
    `bpreveal.internal.supervisor` (see `multiprocessing.md`): a dead
    child raises `ChildProcessError` in the parent within about a second. Regression test:
    `test/unit/test_child_failure.py` (2026-12-09).

Gotchas 20-25 are open bugs found in the 2026-11-12 review, all confirmed with real data.
Following Charles's rule, none is pinned by a test until it is fixed. The test modules that
had to work around one say so in their docstrings.

20. **A single-type `"simple"` transformation can't be trained.** With `"types": ["linear"]`
    (or any one type) the output layer is `linearRegression`'s Reshape `…_r2`. The loss-name
    regexes in `FixLossCallback` and `ApplyAdaptiveCountsLoss.getLosses` then fail, so
    `trainTransformationModel` raises "The loss didn't match any regex" at the end of epoch 0.
    Two or more types work, through the `regress_sum_*` Add, which is what every demo uses.
    Present since `b3f82c0` (2024-07).

21. **`max-jitter: 0` + `counts-loss-frac-target` without `counts-loss-weight` trains to NaN.**
    `addMeanCounts` slices `[:, 0:-0]`, which is empty, so ĉ = 0 and λ₀ = 0. Then
    `countsLoss/λ` is 0/0, λ and the loss are NaN from epoch 1, and the tool still exits 0.

22. **`H5BatchGenerator` never checks the h5 widths.** If the config's `max-jitter` is larger
    than the data's, libslide reads into the next region's row (and past the array for the last
    rows). If the config's `input-length` is smaller than the data was built for, the window is
    taken from the left of the row, so sequence and profile are misaligned by Δ/2. Neither case
    raises an error. (A smaller jitter than the data's is harmless.)

23. **`plotPisaGraph` silently draws the wrong data when the output slice passes the window
    edge.** In graphs the window is widened by Δ = output − input on each side. Once it starts
    below 0, the negative index wraps, so the wrong part of the matrix is drawn, or almost
    nothing. `plotPisa` warns in the same situation. The docs' advice to make the output slice
    ~200 wider triggers it unless the PISA window is at least input-slice + 400 bp.
    `test_make_pisa_figure` uses 200/240 on a 300-bp window for this reason.

24. **(Fixed 2026-11-17.) ushuffle corrupted one-hot sequences containing N.** An N row
    packs to byte 0, and the old `libushuffle.c` used `strncpy`/`strncmp` on the packed data.
    It was replaced by `src/internal/libushuffle.f90`. That version has no global state: the
    RNG (xoshiro128**) is seeded per call, so `seed=None` now means a fresh random seed, not
    "continue libc's random() stream". It releases the GIL, and `ushuffle.py` has no lock.
    Shuffles for a given seed differ from the C version's, so interpretFlat/interpretPisa
    results with kmer-size ≥ 2 differ slightly from earlier runs. `shuffleOHE` now returns
    uint8 (it was int8).

25. **`tools/lossWeights` counts λ twice.** The logged counts loss is already λ·MSE, so
    `--prev-weight` scaling is wrong and `newWeight` is λ× too small. The pip entry point is
    also `main` (3 arguments), so it crashes; `bin/lossWeights` works.

26. **Keras 3 input structure.** A single-input Keras 3 model records its input either bare
    or as a one-element list, and keeps that form when saved. Keras warns "The structure of
    `inputs` doesn't match the expected structure" when a call doesn't match, except that a
    list-input model called with a bare *tensor* is wrapped silently (a bare NumPy array
    still warns). Keras 3.16 checks this, and 3.13 has the same code.
    - `soloModel` builds a bare input, and Keras 3.16 saves it bare. Keras 3.3.3 saved it as
      a list, so the demoData `.keras` models (all 3.3.3) are list-input and hide bare-input
      problems. `combinedModel`'s own input is a list (`residualModel.inputs`).
    - Where BPReveal calls models: the ISM explainer is built from `model.inputs[0]` and gets
      bare arrays; `TFDeepExplainer` builds its model from the list of inputs and calls it
      with a list; `combinedModel` calls the nested bias model with a bare tensor, which
      works for both forms.
    - A saved combined model stores how it calls its nested bias model. One that stored a
      list call on a bare-input transformation model warns whenever it runs: in training,
      prediction and interpretation.
    - Tests for this need freshly trained models; the demoData ones can't show it.

Other notable open bugs from that review:
- interpretFlat with only `counts-h5` raises `KeyError: 'profile-h5'`.
- `makePisaFigure` never writes `output-pdf`.
- metrics prints all-zero quantiles for fewer than 5 regions.
- makePredictions crashes on a fasta with blank lines between records.
- The interpretPisa deprecated-name warning never fires.
- shiftPisa and shiftBigwigs crash on a shift of 0.
- filterProc always exits 0.
- `ThreadedBatchPredictor.getOutput`/`getOutputProfile` on an empty predictor raise
  `IndexError`, not the documented `queue.Empty`: they pop `_outQueueOrder` before checking
  `_inFlight`. (Noted 2026-11-25, still true at `fd65429`.)
