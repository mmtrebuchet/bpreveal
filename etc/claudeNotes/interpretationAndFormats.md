# Interpretation, prediction utilities and file formats

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

## HDF5 File Formats

### Training data (prepareTrainingData output)
```
sequence            (numRegions, inputLen+2*jitter, 4)   uint8
head_0              (numRegions, outLen+2*jitter, tasks)  float32
head_1              ...
metadata/
    bpreveal_version, created_date, config
```
Chunks: `(128, seqLen, 4)` and `(128, outLen+2j, tasks)`, compression=gzip.

Reverse-complement augmentation: if `reverse-complement=True`, the dataset is doubled and
**interleaved**: row 2i is region i forward, row 2i+1 its reverse complement. So 64 regions
already reach the 128-row chunk floor (gotcha 14). `revcomp-task-order`: list like `[1,0]` for
2-task heads, or `"auto"` (auto=`[0]` for 1-task, `[1,0]` for 2-task, error for >2). The
schema doesn't enforce the documented rule (required when true, error when false).

Input sequence padding formula: `padding = (inputLength + 2*jitter − outputLength) // 2`

### PISA output (interpretPisa output)
```
shap                (numSamples, receptiveField, 4)        float16
sequence            (numSamples, receptiveField, 4)        uint8
input_predictions   (numSamples,)                          float32
shuffle_predictions (numSamples, numShuffles)              float32
# ALWAYS (5.3.0+, bed or fasta), as of 1353dc2:
descriptions        (numSamples,)   fixed-length UTF-8 (|S<maxBytes>, min 1), gzip; row i = sample i
# No description_index (1353dc2 removed 2620d97's unused one; e887f1c's layout was never released)
# if BED input, additionally:
coords_chrom        (numSamples,)                          u1/u2/u4 (depends on chrom count)
coords_base         (numSamples,)                          u4
chrom_names, chrom_sizes
metadata/
    bpreveal_version, created_date, config
```
Note: PISA uses `coords_base` (single int), not `coords_start`/`coords_end`.

**5.3.0 descriptions (final form in 1353dc2, 2026-11-03).** e887f1c had deduped
`descriptions` plus a `description_index`. Charles reverted that ("very-breaking") in
2620d97, and that layout was **never released**, so no such files exist outside the dev
branch (Charles, 2026-11-03). As before 5.3.0, `descriptions[i]` is the name of sample `i`,
shape `(numSamples,)`. New since 5.2.x: it's also written for bed input (bed **name column**,
`"."` for BED3), and it's fixed-length UTF-8 with gzip, so read it whole
(`ds.asstr()[()]`), not element by element (changelog advice). For fasta input the strings
are the `>` lines. 5.2.2 files (`demoData/pisa_006allReb1_{3,5}.h5`) have the same
row-aligned layout but vlen strings and fasta-only.
`utils.loadPisa(description=)` is `fp["descriptions"].asstr()[()] == description` (1353dc2).
That works on vlen and fixed-length, UTF-8 and ASCII, and the 5.2.2 demo files (checked
2026-11-03 by loading both demo files with a description). 2620d97 bugs fixed in 1353dc2, now pinned
by `test/unit/interpretUtils/test_description_savers.py` and the non-ASCII bed name in
`test_pipeline_smoke`: the fixed length was sized in characters, not UTF-8 bytes, and
all-empty descriptions gave `length=0`, which crashed `done()`.
Rows sharing a name are concatenated before shearing in `loadPisa`, so a name used for two
non-adjacent bed regions gives a meaningless shear (documented: names should be distinct).
`makePisaFigure`/`plotting` exposes this as `"pisa": {"h5-name": ..., "description": ...}`.
`tools/shiftPisa` copies a **fixed list** of datasets from the first file. The list names
`description_index`, `head_id` and `task_id`, which current savers don't write, and leaves out
`metadata`, so the output has no metadata. Since `7adb85c` it asserts the copied datasets are
identical in all inputs, `descriptions` included. It shifts and averages `shap`,
`input_predictions` and `shuffle_predictions`, and masks rows near coordinate or chromosome
discontinuities. Without coords it doesn't mask the run-off edge rows (open bug), and a shift
of 0 crashes.

**Coordinate dataset naming** (5.3.0, `c8a7837`). The last base of a region is called the
**end** throughout the repo. `predictUtils.addCoordsInfo` writes `coords_end` and adds
`coords_stop` as an HDF5 **hardlink** to the same dataset (no extra space). Its `stopName`
parameter is now ignored. Readers should prefer `coords_end` and fall back to `coords_stop`
for pre-5.3.0 prediction files, as `predictToBigwig.buildRegionList` does.

| File | Datasets |
|---|---|
| `makePredictions` output | `coords_chrom`, `coords_start`, `coords_end` (+ `coords_stop` link; pre-5.3.0 files: `coords_stop` only). Pinned in `test/unit/predictToBigwig/test_predict_to_bigwig.py`. |
| `interpretFlat` output | `coords_chrom`, `coords_start`, `coords_end`. The `coords_stop` link is added **only for fasta + `coordinates`** (via `addCoordsInfo`). Bed-mode files get none from `FlatH5Saver`, although the 5.3.0 changelog says both files have both (open, 2026-11-12). |
| `interpretPisa` output | `coords_chrom`, **`coords_base`** (one base per row; unchanged) |

### Flat interpretation output (interpretFlat output)
```
hyp_scores          (numSamples, inputLength, 4)           float16
input_seqs          (numSamples, inputLength, 4)           uint8
input_predictions   (numSamples,)                          float32  [added 5.1.0]
descriptions        (numSamples,)  fixed-length UTF-8, gzip [5.3.0; bed names or fasta > lines]
# (no description_index; only the unreleased e887f1c had one)
# if BED input (or fasta + "coordinates" config section, filled in after the run):
coords_chrom, coords_start, coords_end, chrom_names, chrom_sizes
# coords_start = the INPUT window start (bed start - (in-out)//2); coords_end is EXCLUSIVE
# (= coords_start + input-length), although the docstring says "last base".
# coords_stop link: fasta + "coordinates" only (see table above).
# A "coordinates" bed is copied verbatim, so it must hold INPUT-length regions (one per fasta
# record, in order), or shapToBigwig output is shifted. makePredictions' "coordinates" bed
# must hold OUTPUT-length regions. Neither tool documents this.
metadata/
    bpreveal_version, created_date, config
```
`hyp_scores` contains **hypothetical** contribution scores. Multiply by `input_seqs` to get
actual contribution scores. This matches the SHAP `useHypotheticalContribs=True` behavior.

---

## Interpretation Engine (`src/internal/interpretUtils.py`)

### Architecture: three-process pipeline

```
generatorThread → [inQueue] → batcherThread(s) → [outQueue] → saverThread(s)
```

- `InterpRunner.__init__()`: creates one `inQueue` and one `outQueue` per *metric*
- Multiple batcher threads for the same metric pull from the same `inQueue`
- `numThreads` must be divisible by `len(metrics)`
- Memory fraction per batcher: `0.9/1`, `0.4/2`, `0.25/3`, `0.7/numThreads` for 4+

**`_ShapBatcher`** (backend="shap"):
- Batch layout in `oneHotBuf`: first `numQueries` rows = real sequences, then `numShuffles` per query
- Predicts entire batch in one call; then runs `shap_values` on only the real sequences
- Shuffles generated with `ushuffle.shuffleOHE()` (k-mer preserving) or `rng.permutation`

**`_IsmBatcher`** (backend="ism"):
- batch size is always 1 (ISMDeepExplainer does its own internal batching)
- Sliding window: shuffleWidth must be odd; `diffref = reference − mutated`

### Metric functions

**Profile metric** (`interpretFlat.profileMetric`):
```python
# Softmax-weighted sum of mean-normalized logits (measures "spikiness")
logits = reshape(stackedLogits, [-1, outputLen*numTasks])
meannormed = logits - mean(logits, axis=1)[:, None]
stopgrad_meannormed = StopGradLayer()(meannormed)  # prevents SHAP through softmax
softmax_weights = softmax(stopgrad_meannormed, axis=1)
return sum(softmax_weights * meannormed, axis=1)
```

**Counts metric** (`interpretFlat.countsMetric`):
```python
lambda model: model.outputs[numHeads + headID][:, 0]
```
Uses `numHeads + headID` because counts outputs come after all profile outputs.

### `combineMultAndDiffref` vs `standard_combine_mult_and_diffref`

- `useHypotheticalContribs=True` → `combineMultAndDiffref`: computes what each base *would*
  contribute if it were any of the four nucleotides (hypothetical scores). Used for MoDISco input.
- `useHypotheticalContribs=False` → `standard_combine_mult_and_diffref`: standard SHAP
  multiply-and-diffref. Used for PISA.

### isShappable()

Checks that no layer is an old-style `LinearRegression` (from pre-4.3.0 models, which used
`Dense` instead of `Conv1D` and cannot be shapped). Raises `TypeError` if not shappable.

---

## SHAP Engine (`src/internal/shap.py`)

Modified copy of `shap.TFDeepExplainer` (MIT licensed). Key modifications by Charles McAnany:

**op_handlers additions** (needed for BPReveal/TF2.16+):
```python
op_handlers["AddV2"] = passthrough        # basic addition
op_handlers["SpaceToBatchND"] = passthrough  # dilated conv internals
op_handlers["BatchToSpaceND"] = passthrough  # dilated conv internals
op_handlers["StopGradient"] = passthrough    # for the profile metric StopGradLayer
```

**`custom_record_gradient`**: overrides `_record_gradient` to handle `ResourceGather` ops
(temporarily lies about dtype from int32→float32 to prevent pruning from gradient graph).

**`ISMDeepExplainer`**: sliding-window in-silico mutation. `shuffleLength` (the
`kmerSize` passed to `InterpRunner`) must be odd. The shuffler gets the window centred on each
position plus that position. The score is `reference − mean(mutants)`, placed on the reference
base (other bases 0). It is **NaN** (all four bases) wherever the shuffler returned nothing,
and always for the first and last `shuffleLength//2` positions. With a shuffler that returns
the 3 alternative bases, it equals brute-force saturation mutagenesis, pinned in
`test/unit/interpretUtils/test_ism_backend.py`.

**`TFDeepExplainer.execute_with_overridden_gradients`**: hacks into `tf_ops.gradient_registry`
to redirect op gradient handlers. Restores originals in a `finally` block. This is the hack
that makes SHAP work with TF — there is no public API for this.

---

## Prediction and Utilities (`src/utils.py`)

### `loadModel(modelFname)`
- `.model` extension → `tf_keras.models.load_model()` with custom_objects; sets `model.useOldKeras=True`
- `.keras` extension → `keras.models.load_model()` with custom_objects; sets `model.useOldKeras=False`
- Falls back from `.model` to `.keras` if file not found

### `loadPisa(fname, description=None)`
Loads a PISA HDF5, sums over the 4-base axis, then **shears** the matrix:
- Shearing: row i is shifted right by i positions
- Crops `receptiveField // 2` from the left and `-receptiveField // 2` (Python floor of a
  negative, so one more for odd RF) from the right
- Returns shape `(numRegions, numRegions)` containing the 2D PISA matrix
- `description` (5.3.0): keep only rows with `descriptions[i] == description` (exact
  match); `KeyError` if none (see the PISA output format section above)

### `logitsToProfile(logits, logcounts)`
```python
profile = scipy.special.softmax(logits) * np.exp(logcounts)
```
Returns float32. Input shapes: `(outputLen, numTasks)` and scalar.

### `BatchPredictor` / `ThreadedBatchPredictor`
Both provide the same API:
- `submitOHE(sequence, label)` / `submitString(sequence, label)`
- `getOutput()` → `([profile_head_0_logits, ..., counts_head_0, ...], label)`
- `getOutputProfile()` → `([profile_head_0, ...], label)` (profiles, not logits)

Auto-tiling: if sequence > inputLength, automatically tiles and averages.

**`ThreadedBatchPredictor`** runs the model in supervised child processes (one per
`numThreads`). Backpressure is the bounded input queue (10000 per batcher); results queues
are unbounded. A dead batcher makes a TBP call raise `ChildProcessError` within about a
second. Details in "Multiprocessing Architecture (Detailed)", System 2.

---

## File Format Summary

```
*.keras          — Keras 3.0 model file (current format)
*.model/         — Old Keras 2.x SavedModel directory (pre-5.0, still supported)
*.h5 / *.hdf5   — HDF5 data files (training, predictions, SHAP scores, PISA)
*.json           — Config files (parsed by interpreter.py, not plain JSON)
*.history.json   — Training history (output from trainWithGenerators)
*.bw / *.bigwig  — BigWig files for genome browser display
*.bed            — BED format regions
```
