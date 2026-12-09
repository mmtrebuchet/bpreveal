# BPReveal — Claude's Reference Notes

*Written with an AI tool (Claude Code) for use by Claude Code sessions in this repo; reviewed
by Charles McAnany. Lives at `etc/CLAUDE_NOTES.md`. The first part was generated from the
BPReveal manuscript (`paper.tex`, not in the repo); the rest from reading the source.
Last synced with the code at `87bf989` (530dev, 2026-11-12). That day's coverage/doc review
corrected the sections on the solo/transformation/combined models, `linearRegression`, the
adaptive-λ schedule, data generators, GA result layout, ISM, `coords_stop`, `shiftPisa` and
the interpreter, and added gotchas 20-25. On 2026-12-07 (claude-opus-5-5) the
multiprocessing sections, gotchas 16 and 19, and the TBP notes were rewritten for
`bpreveal.internal.supervisor` as of `fd65429`. They absorb the design notes from that
work (`MULTIPROC_FAILURE_DESIGN.md`, never committed).*

Use this as a quick reference when working in this codebase. When it disagrees with the code,
the code wins; fix the note. The `claude/` scratch directory that some sessions keep is **not**
committed, so nothing here may depend on it. Sections at the end cover repo conventions and the
`test/unit` suite.

---

## What BPReveal Is

A suite of command-line tools for training and interpreting BPNet-derived sequence-to-profile neural network models on genomics data (ChIP-seq, ATAC-seq, MNase-seq, PRO-cap, etc.). The key scientific contribution is **PISA** (Pairwise Influence by Sequence Attribution). PI: Julia Zeitlinger, Stowers Institute. Primary developer: Charles McAnany.

---

## Model Architecture

- **Input:** one-hot encoded DNA, typical length ~3,000 bp
- **Body:** initial conv layer → stack of dilated convolutions (exponentially increasing receptive field); input length covers the full receptive field (no zero-padding beyond the window)
- **Output:** one "head" per dataset, each head has two outputs:
  - **Profile:** unnormalized logits over the output window, shape `(output_length, num_strands)`;
    the probabilities are a softmax taken jointly over all positions *and* strands of the head
  - **Counts:** scalar = ln(total reads in window)
- Supports multi-task (multiple heads) and multi-strand training simultaneously

### Loss function

```
loss_head = λ * (ln(n_obs) − ln(n_pred))²
           − γ * ln(P_mult(k_obs | p_pred))
loss_total = Σ_heads loss_head
```

- `λ` = counts loss weight (user-assigned per head)
- `γ` = profile loss weight (user-assigned per head)
- `P_mult` = multinomial log-likelihood of observed read counts given predicted logits

---

## Bias Correction (ChromBPNet-style)

Two-model architecture: a **solo model** (bias only) and a **residual model** (biology).

```
f(ln(P_bias,i)) + ln(P_biology,i) = ln(P_experiment,i)
```

- Solo model: pre-trained on bias data, weights frozen before residual training
- Residual model: its logits are added to the frozen solo logits; combined logits go into the standard loss
- BPReveal's extension over ChromBPNet: applies a nonlinear transform to bias logits before freezing:
  `f(x) = w1 * sigmoid(w2*x + w3) + w4`
- For ATAC-seq: solo trained on closed chromatin (has Tn5 bias, no pioneering TF signal)
- For MNase-seq: solo trained on a **synthetic bias track** derived via PISA (see below)

---

## PISA

For a given input sequence, PISA produces a 2D matrix where `P[i, j]` = the DeepSHAP contribution of input base `i` to the model's predicted logit at output position `j`.

Traditional attribution collapses this to 1D by summing over j (or over a reduced representation of the output). PISA keeps the full 2D structure.

### Algorithm (from paper Box 1)

```python
buf = (inputLength - outputLength) // 2
sequence = genome.fetch(j - buf, j + outputLength + buf)

target = model.outputs[headID][0, strandID]
explainer = shap.DeepExplainer(
    (model.input, target),
    ushuffle.shuffleOneHot)   # k-mer-preserving shuffle as reference

shapVals = explainer.shap_values(sequence)

for i in range(j - buf, j + buf):
    P[i + j, j] = sum(shapVals[i - j + buf])
```

One DeepExplainer call per output position `j`. Genome-wide PISA in yeast takes days on 3× A100 GPUs.

### Visualizations

- **Squid plots:** lines from input base `i` to output position `j`; color = sign (red=positive, blue=negative); only high-magnitude values drawn
- **Heatmaps:** pixel at `(x=i, y=j)` = `P[i,j]`; the diagonal `i≈j` is where local effects and enzymatic bias appear; vertical bands are motif effects
- **BAT (Base Attribution Total) plots:** `BAT(Δ) = mean_i(P[i, i+Δ])` — average contribution as a function of distance from diagonal; used to quantify and compare bias removal

---

## MNase Synthetic Bias Extraction

MNase-seq models predict both 5' and 3' fragment endpoints as separate strands.

**Key insight:** Biological signal (nucleosome positioning) affects both endpoints equally; enzymatic (MNase) bias affects only the endpoint near the cut site. Since the two endpoints are ~150 bp apart (nucleosome diameter), near-diagonal PISA signal on the 5' heatmap will not appear near the diagonal of the 3' heatmap, and vice versa.

### Algorithm (from paper Box 2)

```python
def getBias(P3, P5, strand):
    if strand == "3'":
        P5Shift = shiftLeft(P5, 179)
        difference = P3 - P5Shift
    if strand == "5'":
        P3Shift = shiftRight(P3, 179)
        difference = P5 - P3Shift
    # Zero values more than 13 bp from diagonal (not bias)
    for i, j in all_pixels:
        if abs(i - j) > 13:
            difference[j, i] = 0
    # Shapley efficiency: sum rows to get bias logit track
    biasLogits = sumRows(difference)
    bias = softmax(biasLogits)
    return bias
```

- Offset of 179 bp = empirically determined; robust for 174–184 bp range
- `sumRows` justified by the Shapley efficiency property: Σ_i P_{i→j} = model_output(j) − model_output_on_reference(j)
- Result is a genome-wide MNase bias track used to train the solo bias model

---

## Lean Values and Barrier Identification

Used to find chromatin domain boundary elements (barriers).

**Process:**
1. Insert a nucleosome-positioning motif at every genome position `k`
2. Compute `Δ_i = |WTPred_i − MutPred_i|` for each output position `i`
3. Sum differences to the left and right of the insertion site:
   - `E_left = Σ_{i=0}^{k-10} Δ_i`
   - `E_right = Σ_{i=k+10}^{N} Δ_i`
4. `L^k = E_left − E_right` (positive = left-leaning, negative = right-leaning)
5. Barriers = positions where `L^k` transitions from positive to negative

**Four test motifs used:**
- Abf1: `ATCATTGTGCACGG`
- Rsc3: `CGCG`
- Reb1: `GCCGGGTAAC`
- polyA: `AAAAAAA`

**Two barrier-calling metrics:**
- `S_count`: over ±500 bp window, count sign(L) left minus sign(L) right; peak = barrier candidate
- `S_deriv`: negative derivative of Butterworth-lowpass-filtered L (10th-order bidirectional, critical freq 1/200); peak = barrier candidate

**Calling rule:** position called as barrier if it scores in ≥7/8 tests (4 motifs × 2 metrics). 4,498 barriers identified in yeast genome, majority within 100 bp of Micro-C boundaries.

---

## Genetic Algorithm (GA)

Finds small sets of mutations that maximize a user-defined fitness over the predicted output profile.

- Operates on a pool of candidate mutations (all substitutions/insertions/deletions, minus user-excluded positions)
- User specifies: max number of mutations, fitness function (defined over a genomic window), optional PAM-site constraint for CRISPR compatibility
- Validated at PHO5 locus: 3 mutations introduced new Abf1 motif, repositioned nucleosome in vivo (CRISPR/MNase-seq confirmed)

---

## Biological Results Summary

| Dataset | Organism | Key PISA finding |
|---|---|---|
| ChIP-nexus (Oct4/Sox2/Klf4/Nanog) | mouse mESC | Oct4-Sox2 (pioneer TF) → broad ~150 bp effect; Nanog (non-pioneer) → narrow local effect |
| ATAC-seq (ChromBPNet-style) | Drosophila embryo | Zelda pioneer → ~800 bp chromatin effect; CAckle (CA repeat) → mixed +/− ~100 bp (invisible to 1D attribution) |
| H3K27ac ChIP-seq | Drosophila embryo | Zelda → central nucleosome depletion dip + flanking acetylation shoulder, ~2 kb range |
| MNase-seq (bias-corrected) | S. cerevisiae | De novo discovery of Reb1, Abf1, polyA, Rsc3; barriers match Micro-C domain boundaries at higher resolution |
| Sequence design | S. cerevisiae | GA designed 3-mutation sequence; CRISPR-validated nucleosome repositioning at PHO5 |

---

## Key Source Files

```
src/
  interpretPisa.py        # PISA computation
  interpretFlat.py        # 1D (flat) DeepSHAP/ISM attribution; profile/counts metrics
  makePredictions.py      # Predictions from bed+genome or fasta
  predictToBigwig.py      # Prediction h5 -> bigwig
  makePisaFigure.py       # PISA visualization (squid plots, heatmaps)
  plotting.py             # Plotting API (PISA configs, coordinate ticks, annotations)
  gaOptimize.py           # Genetic algorithm
  motifUtils.py           # Motif scanning / CWM trimming (motifScan etc.)
  models.py               # Model architecture
  layers.py               # SHAP-safe custom layers
  losses.py               # Loss functions (module-level tf.constant: importing it inits the GPU)
  training.py             # Training loop
  trainSoloModel.py       # Solo (bias) model training
  trainCombinedModel.py   # Combined (residual + bias) model training
  trainTransformationModel.py  # Bias transformation training
  prepareBed.py, prepareTrainingData.py  # Region selection and training h5 creation
  generators.py           # Data generators
  utils.py                # Utilities, loadModel, loadPisa, (Threaded)BatchPredictor, easy* functions
  schema.py               # JSON schema validation entry point
  schematools/            # JSON schemas for CLI tool inputs (+ testcases/ used by test_schemas)
  internal/               # interpretUtils, predictUtils, plotUtils, shap, constants, supervisor,
                          #   crashQueue (unused since fd65429),
                          #   interpreter, and sources built with f2py: libslide.c, libjaccard.c
                          #   (+ .pyf), libushuffle.f90 (Fortran, no .pyf; needs `only:` list)
  tools/                  # Auxiliary CLI tools (shiftPisa, slurm, tileGenome, ...)
  makePredictionsBed.py, makePredictionsFasta.py  # deprecated; use makePredictions
bin/                      # CLI wrappers (bin/<tool> config.json)
test/unit/                # unittest suite (see "Test suite" below)
demoData/                 # git-ignored fixtures for the tests, distributed as a tarball
doc/
  _build/man/man1/        # Man pages for CLI tools
  _build/man/man7/        # Man pages for concepts (bpreveal.7, pisa.7, etc.)
  text/                   # RST source for docs
```

## Software Stack

- Python 3.12, TensorFlow 2.20, Keras 3.11, numpy 2.0, scipy (per the paper; the
  `bpreveal-312test` dev env had TF 2.20.0 and Keras 3.13.2 on 2026-11-11)
- pybigwig, pybedtools, pysam, bedtools, MEME suite 5.5.8
- DeepSHAP (via shap package), ushuffle (k-mer-preserving sequence shuffling)
- GPL v2+, active dev on branch `530dev`

---

# Codebase Technical Reference

*Generated by reading all source files. Suitable for architectural changes.*

---

## Type System (`src/internal/constants.py`)

```python
ONEHOT_T      = uint8    # one-hot seq arrays stored on disk and in generators
MODEL_ONEHOT_T = float32  # CRITICAL: uint8 destroys SHAP/PISA values — reason unknown
PRED_T        = float32  # logits and predictions
LOGIT_T       = float32
IMPORTANCE_T  = float16  # PISA/SHAP scores saved to HDF5 (space saving)
LOGCOUNT_T    = float32

NUM_BASES     = 4
H5_CHUNK_SIZE = 128      # HDF5 chunk size for all outputs
QUEUE_TIMEOUT = 600      # seconds; used only by crashQueue.py, which nothing uses since fd65429
```

`GLOBAL_TENSORFLOW_LOADED` (bool): prevents TF from being
imported in child processes before `multiprocessing.Process` forks. (`MODEL_LOAD_LOCK`, an
unused lock left from a workaround for a Keras 3.10 same-named-temp-file bug, was removed in
`fd65429`. If that bug bites again, use a lock around model loading.) Any code that calls
`loadModel()` or `setMemoryGrowth()` sets this flag. `easyPredict()` and
`easyInterpretFlat()` assert this flag is False before running.

---

## Model Architecture (`src/models.py`)

### soloModel()

```
Input(inputLength, 4)
  → [optional Cropping1D if inputLength > needed]
  → Conv1D(numFilters, inputFilterWidth, activation=relu, padding=valid)
  → for i in range(numLayers):
        dilated = Conv1D(numFilters, 3, dilation_rate=2^(i+1), padding=valid, activation=relu)
        skip = Cropping1D to match dilated output width
        Add([dilated, skip])
  → per head:
        profile: Conv1D(numTasks, outputFilterWidth, padding=valid)  → output shape (outLen, numTasks)
        counts:  GlobalAveragePooling1D() → Dense(1)                → output shape (1,), one per head
```
(Several docstrings, `models.py:31-34, 75-78, 339-342` and `modelArchitectures.rst`, still give the
profile as `(batch, tasks, length)` and the counts as per-task. Both are wrong; see the 2026-11-12
doc review.)

**Output ordering** (critical for any downstream code):
```
model.outputs = [profile_head_0, profile_head_1, ..., profile_head_N,
                 counts_head_0,  counts_head_1,  ..., counts_head_N]
```
All profile outputs come first, then all counts outputs. This ordering is assumed
throughout `training.py`, `interpretFlat.py` (via `numHeads + headID` for counts),
`generators.py`, and `utils.py` (the `// 2` split in `BatchPredictor`).

### transformationModel()

Wraps a frozen `soloModel` (its layers are reused directly, not nested). The profile and
counts outputs of each head are transformed separately. Each uses either:
- `"passthrough"`: the solo output itself (no layer added);
- `"simple"` with types `["linear" | "sigmoid" | "relu"]`:
  - `"linear"`: `linearRegression` (y = m·x + b)
  - `"sigmoid"`: `linearRegression` → Sigmoid → `linearRegression`
  - `"relu"`: `linearRegression` → ReLU → `linearRegression`

  Several types are applied **in parallel and summed** by an `Add` layer named
  `regress_sum_<profile|logcounts>_<head>`. There is no clipping.

**Open bug (gotcha 20):** with a single type there is no `Add`. The output layer is then
`linearRegression`'s final Reshape, named `…_r2`, which the loss regexes don't match, so
training crashes.

### combinedModel()

Returns a **tuple**: `(combined_model, residual_model, readyBiasHeads)`

- `residual_model` is the part that gets trained (the `combinedModel` wraps it)
- The third element, `readyBiasHeads`, is the list of the **bias (transformation) model's
  output tensors**, not a model. The docstring says "the solo model", which is wrong.
- Auto-cropdown (added in 3.2.0): a `Cropping1D((residualIn − biasIn)/2)` named
  `auto_crop_input_tensor` is **always** inserted in front of the bias (transformation) model,
  even when the crop is 0. The difference must be even and ≥ 0. The bias model sits nested
  as a layer named `transformation_model`, called with a bare tensor (gotcha 26).
- Profile: `Add` (`combined_add_profile_<head>`) of bias logits + residual logits.
- Per head, `use-bias-counts`:
  - `True` → `CountsLogSumExp` layer adds bias logcounts + residual logcounts
  - `False` → `Identity` layer named `combined_logcounts_<head>` around the residual counts
    (renamed so no "solo" loss component appears in a combined model)
- Verified numerically in `test/unit/training/test_bias_workflow.py`: combined = transformation
  (centre crop) + residual, and counts = logaddexp.

### SHAP-compatibility layers (`src/layers.py`)

**`linearRegression(**kwargs)`** — factory function (only `name` is read from kwargs):
```python
Reshape((-1, 1), name=f"{name}_r1")          # flatten every position and task
→ Conv1D(1, kernel_size=1, kernel_initializer="Ones", name=f"{name}_conv")  # y = m*x + b
→ Reshape(inputs.shape[1:], name=f"{name}_r2")
```
So there is **one scalar slope and one scalar offset**, shared over all positions and tasks.
Dense breaks SHAP backprop; Conv1D with kernel_size=1 has identical semantics and is safe. The
docstring example calls it `LinearRegression`, which doesn't exist.

**`CountsLogSumExp(Layer)`** — registered as `@keras.saving.register_keras_serializable(package="bpreveal", name="CountsLogSumExp")`:
- Computes `log(exp(a) + exp(b))` using float64 intermediates
- Avoids `tf.math.logaddexp` (introduces `SelectV2` op, which breaks SHAP)
- Manually implements `log(exp(a) + exp(b))` step-by-step using supported ops

---

## Loss Functions (`src/losses.py`)

**`multinomialNll(trueCounts, logits)`**:
- Flattens logits to `(batch, outputLen*numTasks)`
- Uses `tfp.distributions.Multinomial` log-prob
- Returns `−sum(log_probs) / batch_size`
- Registered: `@register_keras_serializable(package="bpreveal", name="multinomialNll")`

**`weightedMse(weightTensor)`**:
- Factory function; inner closure `reweightableMse` multiplies MSE by `weightTensor` (a `tf.Variable`)
- Registered: `name="reweightableMse"` (the inner function name)
- At prediction time, `dummyMse = weightedMse(nan)` is used to avoid needing the real λ variable

**Custom objects required when loading models**:
```python
custom_objects={"multinomialNll": multinomialNll,
                "reweightableMse": dummyMse,
                "CountsLogSumExp": CountsLogSumExp}
```
Old `.model` files (pre-5.0) also need `tf_keras.models.load_model` with these objects.

---

## Training Pipeline

### `buildLosses(heads)` (`src/training.py`)

For each head, injects a `tf.Variable` called `"INTERNAL_λ-variable"` into the head dict.
Returns:
```python
losses = [multinomialNll] * N + [weightedMse(λ_i)] * N
loss_weights = [profile_weight_i] * N + [1.0] * N
```

### `trainWithGenerators()` (`src/training.py`)

- Reads `"train-data"` and `"val-data"` from config (HDF5 paths)
- Creates the train, then the val `H5BatchGenerator`. **Each constructor** calls
  `addMeanCounts()`, which writes `INTERNAL_mean-counts` into the shared `heads` dicts. The
  val generator is built second, so its value wins and λ₀ uses the *validation* ĉ (open
  question, 2026-11-12).
- Calls `trainModel()` internally
- Saves history to `output-prefix + ".history.json"`, including λHistory (key
  `counts-loss-weight`, per head: the λ used *during* each epoch)
- Also written: `<prefix>.checkpoint.keras` (ModelCheckpoint). `EarlyStopping` has
  `restore_best_weights=True`, so the saved model holds the best-validation epoch's weights.
  `ReduceLROnPlateau` uses factor 0.5. `trainCombinedModel` saves
  `<prefix>_combined.keras` and `<prefix>_residual.keras`.

### Callbacks order (`src/callbacks.py`)

`getCallbacks()` returns (in order):
1. `FixLossCallback` — rewrites `logs["loss"]`/`logs["val_loss"]` by summing component metrics
2. `EarlyStopping` — patience from config
3. `ModelCheckpoint` — saves best model
4. `ReduceLROnPlateau` — reduces LR when val loss plateaus
5. `ApplyAdaptiveCountsLoss` — updates λ each epoch
6. `DisplayCallback` — progress display

**`FixLossCallback`**: Keras 3.0 divergence — Keras computes total loss differently from the
weighted sum of components. This callback overwrites the logged `loss` by summing regex-matched
component metrics: `.*profile_{headName}_multinomial_nll` and
`.*logcounts_{headName}_reweightable_mse`. It also **multiplies each profile metric by
`profile-loss-weight` in place**. Keras appends its History callback last, so history.json,
makeLossPlots and showTrainingProgress all see the *weighted* profile loss. The counts metric
is already λ·MSE (`weightedMse`), so it is weighted too. The output layer names must match
these regexes, which is what breaks single-type transformations (gotcha 20).

**`ApplyAdaptiveCountsLoss`** (pinned by `test/unit/training/test_bias_workflow.py`):
- `aggression = 0.3`
- Initial λ (in `on_train_begin`, only for heads with `counts-loss-frac-target` and no
  `counts-loss-weight`): `ĉ * target * 37.0`. ĉ is the mean total counts per region over the
  output window (jitter trimmed), summed over tasks; the 37.0 is empirical. With
  `max-jitter: 0` ĉ is 0: see gotcha 21.
- Losses used at epoch E: the **validation** p and c at E = 0, the **training** ones after.
  p is weighted (see above), and c_raw = c/λ_E.
- corrected λ = `t·p / (c_raw·(1−t))`. For E ≤ 1 λ jumps to it (no damping); for E ≥ 2
  λ' = 0.7·λ_E + 0.3·corrected.
- Clamp the ratio λ'/λ_E to **10× for E ≤ 1** and **2× for E ≥ 2**.
- `resetCallbacks()` runs every epoch. It rewrites EarlyStopping/ReduceLROnPlateau/Checkpoint
  `best` to the record epoch's val loss recomputed with the new λ.
- `doc/text/countsLossReweighting.rst` and the class docstring still describe this
  incompletely: no "no damping early", 10× vs 2× reversed.
- In practice λ chases a moving counts loss and needn't converge to the target in ~10 epochs
  (measured on yeast MNase: the share oscillates 0.02-0.10 around a 0.10 target).

**`DisplayCallback`**: Outputs training progress in `∬row∬col∬window∬text` format for
`showTrainingProgress`. Window codes: `"E"`=epoch, `"B"`=batch, `"BH"`=batch header,
`"V"`=validation, `"λ"`=lambda.

---

## Data Generators (`src/generators.py`)

**`H5BatchGenerator(keras.utils.Sequence)`**:
- Loads **entire dataset into RAM** at construction time
- HDF5 training data format:
  - `"sequence"`: shape `(numRegions, inputLength+2*jitter, 4)`, dtype `ONEHOT_T` (uint8)
  - `"head_i"`: shape `(numRegions, outputLength+2*jitter, numTasks)`, dtype `PRED_T` (float32)
  - `"metadata"` group with bpreveal_version, created_date, config
- Uses `libslide.slide()` / `libslide.slideChar()` for efficient jitter sliding (C,
  compiled through f2py). Each row is `dest[rowIndexes[row]] = source[row, col:col+destWidth]`,
  so the *window starts at the left of the row plus the jitter offset*, and there is **no
  bounds check** (gotcha 22).
- Jitter: random offset drawn at each sample, seed=1234
- Shuffles region order each epoch
- Counts computed on-the-fly: `np.log(np.sum(profileValues, axis=(1,2)))`
- `addMeanCounts()`: stores `"INTERNAL_mean-counts"` per head, used by `ApplyAdaptiveCountsLoss`.
  It slices `[:, maxJitter:-maxJitter, :]`, which is empty when the jitter is 0 (gotcha 21).
- The constructor never checks that the h5 widths equal `input-length + 2·max-jitter` /
  `output-length + 2·max-jitter` (gotcha 22).

---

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

## Config JSON Format (from `src/schema.py`)

All config files are parsed by `interpreter.evalFile()`, which is a Python-subset evaluator
(supports arithmetic, lambdas, list/dict comprehensions, builtins: exp, log, sqrt, abs, any,
all, min, max, sum, len, range; constants: e, pi, true, false, null). This means config files
can contain expressions like `{"learning-rate": exp(-5)}`. See the Internal Interpreter section
for its quirks. Exception: `addNoise` reads its config with plain `json.load` and never
validates it.

### trainSoloModel required fields
```json
{
  "train-data": "...", "val-data": "...", "verbosity": "INFO",
  "settings": {
    "output-prefix": "...", "epochs": N, "max-jitter": N,
    "early-stopping-patience": N, "batch-size": N,
    "learning-rate": 0.001, "learning-rate-plateau-patience": N,
    "architecture": {
      "architecture-name": "bpnet",
      "input-length": N, "output-length": N,
      "model-name": "...", "filters": N, "layers": N,
      "input-filter-width": N, "output-filter-width": N
    }
  },
  "heads": [{"num-tasks": N, "profile-loss-weight": N, "head-name": "...",
             "counts-loss-weight": N  // OR "counts-loss-frac-target": 0.0-1.0
            }]
}
```
`architecture-name` must be `"bpnet"`. `model-name` and `model-args` are accepted but
**explicitly ignored** — present for future-proofing. `use-bias-counts` is **forbidden** in
soloModel/transformationModel heads (only allowed in combinedModel).

### trainCombinedModel differences
- `settings.transformation-model.transformation-model-file`: path to `.keras` transformation model
- Each head **requires** `"use-bias-counts": bool`
- `settings.architecture` same as soloModel

### trainTransformationModel differences
- `settings.solo-model-file`: path to solo model
- `settings.input-length`, `settings.output-length` (not under `architecture`)
- `settings.profile-architecture` and `settings.counts-architecture`:
  - `{"name": "passthrough"}` or
  - `{"name": "simple", "types": ["linear"|"sigmoid"|"relu", ...]}`

### interpretPisa required fields
```json
{
  "input-length": N, "output-length": N, "head-id": N, "task-id": N,
  "output-h5": "...", "num-shuffles": N, "verbosity": "INFO",
  "correct-receptive-field": true,  // default true since 5.0.0
  "kmer-size": N,
  // one of:
  "genome": "...", "bed-file": "..."
  // or:
  "fasta-file": "..."
}
```
`receptiveField = input-length − output-length [+1 if correct-receptive-field]`
This off-by-one fix was introduced in 5.0.0 and is the default. Old analyses used
`correct-receptive-field: false`. Also required: `model-file`. The code reads it
unconditionally, but it is **missing from both the interpretPisa and interpretFlat schemas**,
so a config without it validates. `kmer-size` and `correct-receptive-field` are optional.
`kmer-size` 1 uses a numpy permutation (the same permutation for every query, seed 355687);
`kmer-size` > 1 uses ushuffle (seed 355687; see gotcha 24, fixed).

### interpretFlat required fields
```json
{
  "input-length": N, "output-length": N, "heads": N (total),
  "head-id": N, "num-shuffles": N, "verbosity": "INFO",
  // at least one of:
  "profile-h5": "...", "profile-task-ids": [0, 1],
  "counts-h5": "...",
  // input:
  "genome": "...", "bed-file": "..."  // OR "fasta-file": "..."
}
```

### prepareBed required fields
```json
{
  "heads": [{"bigwig-names": [...], "max-counts": N or "max-quantile": 0-1,
             "min-counts": N or "min-quantile": 0-1}],
  "splits": {...},  // train-chroms/val-chroms/test-chroms or train-regions/val-regions/test-regions
  "genome": "...", "output-length": N, "input-length": N, "max-jitter": N,
  "remove-overlaps": bool, "overlap-max-distance": N,   // distance only (and required) when true
  "resize-mode": "center"|"start"|"none",                // required by the code, not by the schema
  "output-prefix": "..."  // OR output-train/-val/-test AND the undocumented output-all
                          //    (+ optional output-reject)
  "verbosity": "INFO"
}
```
prepareBed details (2026-11-12):
- Quantiles are computed per split.
- A head's bigwigs are summed before the cutoffs, and rejection by any head drops the region.
- `resize-mode "start"` anchors the *input + jitter* window at the bed start, so the output
  window lands (in−out)/2 + jitter downstream.
- `"none"` requires regions exactly `input-length + 2·max-jitter` wide.
- **Open bug:** `remove-overlaps` compares each region only with the first region of its
  "pile", so kept regions can still overlap.
- An empty split crashes when a head filters on counts.
- `track`/`browser` lines crash it.

### prepareTrainingData required fields
```json
{
  "genome": "...", "output-length": N, "input-length": N, "max-jitter": N,
  "regions": "path/to/bed", "output-h5": "...",
  "reverse-complement": bool,
  "verbosity": "INFO",
  "heads": [{"bigwig-files": [...], "revcomp-task-order": "auto" or [0,1,...]}]
}
```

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

## Internal Interpreter (`src/internal/interpreter.py`)

`evalFile(fname)` / `evalString(expr, env)` — Python AST evaluator (not `eval()`).

Supports: strings, ints, floats, True/False/None, lists, dicts, list/dict comprehensions,
indexing, unary/binary/boolean/comparison ops, lambda, if-else expressions.

Available builtins: `exp`, `log`, `sqrt`, `abs`, `any`, `all`, `min`, `max`, `sum`, `len`, `range`
Constants: `e`, `pi`, `true`, `false`, `null` (JSON-compatible aliases)

**Lambda extension**: default parameters that are lambdas create letrec-style mutual recursion.
```python
# Fibonacci that actually works:
(lambda n, fib=(lambda n: 1 if n <= 1 else fib(n-1) + fib(n-2)): fib(n))(10)
```
Once a default is a lambda, you cannot override other defaults in that call.

Quirks (checked 2026-11-12; pinned or avoided in `test/unit/interpreter/test_interpreter.py`):
- **Supported but undocumented:** `%` and `//` (not in the BNF), `in`/`not in`, and comments.
  `+` works only on numbers and strings: `[1]+[2]` fails with a bare AssertionError.
- **Attribute access:** only `str.format`. However, format fields such as
  `'{0.__globals__…}'.format(...)` get past that restriction and can read the process
  environment (open, low; no code execution was found).
- **Keyword arguments are silently dropped**, and extra positional arguments are ignored:
  `max(x, key=f)` ignores `key`. (Open.)
- **`and`/`or` return True/False, not an operand:** `null or 5` → True. (Open.)
- **Not exactly a JSON superset:** JSON's `\/` escape stays a backslash plus slash.
- **Asserts as type checks:** they vanish under `python -O`.
- **Rendering bug:** `doc/build.py` renders `<=` as `<` in the generated interpreter grammar.

---

## Genetic Algorithm (`src/gaOptimize.py`)

### Corruptor type system

`CORRUPTOR_T = tuple[int, letter]` where letter is:
- `"A"/"C"/"G"/"T"` — SNP to that base
- `"d"` — deletion
- `"Ǎ"/"Č"/"Ǧ"/"Ť"` — insertion of A/C/G/T (Unicode caron letters). Placement depends on
  **`useLegacyLogic`**, a required keyword on `Organism` and `Population` since 2620d97
  (default becomes `False` in 7.0.0; legacy kept forever for old corruptor lists).
  `mutated`/`mixed`/`_newOrganism` propagate it, and `mixed` asserts both parents agree.
  - `False` (fixed): always immediately **after** the locus base (or after the SNP'd base).
  - `True` (legacy, pre-5.3.0): **after** the locus base if that locus has a SNP *or any
    earlier locus has a SNP/deletion*; otherwise **before** it (verified 2026-11-02 by
    enumerating corruptor combinations against `getSequence`). The bug: `getSequence` compared
    `writeHead` (an output-ish index that lags after any SNP/deletion) with input position
    `pos`. The fix, as implemented, is `readHead == pos`. Pinned in
    `test/unit/gaOptimize/test_gaoptimize.py`.
  - The changelog says to use `False` for all new work; `True` exists only for corruptor
    lists designed before 5.3.0. `doc/demos/runGa.py` and `ga-demo.ipynb` pass `False`.
  - `randomSequence` is keyword-only on both classes (documented in 1353dc2).
  - Since 1353dc2, `Organism.__eq__` is False across settings and `cmp` raises `ValueError`;
    `__hash__` still ignores the flag (allowed: unequal objects may share a hash).
  - The `Population` and `getCandidateCorruptorList` docs say "AFTER", which is the fixed
    rule only.
- `ř` follows the same placement rule as `ǍČǦŤ`
- `"r"` — random SNP; `"ř"` — random insertion

Constants: `IN_A = "Ǎ"`, `IN_C = "Č"`, `IN_G = "Ǧ"`, `IN_T = "Ť"`, `IN_R = "ř"`

`CANDIDATE_CORRUPTOR_T = tuple[int, str]` where str contains all allowed mutations at that locus.

`GA_RESULT_T` is *documented* as `list[tuple[logits, logcounts]]`, one entry per head, but that
is **wrong**. What the fitness function actually receives (and what `Organism.profile` holds)
is the flat list from `BatchPredictor.getOutput()[0]`:
`[logits_head0, …, logits_headN-1, logcounts_head0, …, logcounts_headN-1]`. `doc/demos/runGa.py`
correctly uses `preds[4]` for the first logcounts of a 4-head model.

`Population` runtime (pinned in `test/unit/gaOptimize/test_ga_population.py`):
- `runCalculation` re-predicts every organism (survivors included) and sorts by ascending
  score, so the best organism is last.
- `nextGeneration` keeps `organisms[-numSurvivingParents:]` and fills the rest by mixing and
  mutation (a set, so no duplicates).
- **Open bug:** `numSurvivingParents=0` keeps the whole population (`[-0:]`), so the GA never
  changes.
- Survivors keep their old profile and score until re-predicted.
- `getSequence` with SNP-only corruptors equals writing the letters into the sequence.

---

## Color System (`src/internal/constants.py`, `src/colors.py`)

`COLOR_SPEC_T` — accepted color specification:
- String (matplotlib named color or hex)
- `[r, g, b]` or `[r, g, b, a]` tuple/list
- `{"rgb": [r,g,b]}` / `{"rgba": [r,g,b,a]}`
- `{"tol": int}` / `{"tol-light": int}` — Paul Tol colorblind-safe palettes
- `{"ibm": int}` / `{"wong": int}` — IBM/Wong colorblind-safe palettes

`DNA_COLOR_SPEC_T` — dict with required keys `A`, `C`, `G`, `T` and optional extended/modified
bases: `Ǎ`, `Č`, `Ǧ`, `Ť` (inserted), `r`, `ř` (random), `d` (deleted)

`GENOME_NUCLEOTIDE_FREQUENCY`: background freq dict for `danRer11`, `dm6`, `hg38`, `mm10`, `sacCer3`.

---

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

---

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
    in mind (see "Numerical tolerances" in the test-suite section). PyTorch's
    `torch.backends.cudnn.allow_tf32` also defaults to True, so the port will likely see the
    same thing. (That default is from memory and has not been checked.)

19. **(Fixed in `fd65429`, 2026-12-07.) A dead interpretation batcher made `interpretPisa`
    exit 0 with a broken file.** Seen: an assert in `limitMemoryUsage`'s free-memory check
    when the GPU was busy. The batcher became a zombie, the pipeline stalled for
    `QUEUE_TIMEOUT` (600 s) per stage, and the tool exited **0** with an unreadable h5,
    because `InterpRunner.run` `join()`ed children in a fixed order and never checked
    `exitcode`. Every multiprocessing site had a variant of this. All of them now go through
    `bpreveal.internal.supervisor` (see "Multiprocessing Architecture (Detailed)"): a dead
    child raises `ChildProcessError` in the parent within about a second. **The promised
    regression test is not in `test/unit` yet.**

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

**Tests.** Nothing in `test/unit` kills a child yet. The 25 stdlib scenario tests and the
GPU fault-injection harness used during development lived in the uncommitted `claude/`
scratch area, so a dead-child regression test is still owed (old gotcha 19 promised one with
the fix). `test_multiproc.py` covers submit-everything-then-read and `start()` while
running; its docstring still describes the removed semaphore.
`test_easy_functions.TestInterpretRunnerStartMethod` covers fork-only under a spawn default.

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

---

# PyTorch Migration

*Added after discussion with Charles McAnany, 2026-06-24.*

---

## Goal and Strategy

The goal is to switch BPReveal's Keras backend from TensorFlow to PyTorch. The mechanism is **Keras 3's multi-backend support**: setting `KERAS_BACKEND=torch` (or equivalent) at startup. The vast majority of BPReveal code is written against the Keras API and requires no changes. Only the handful of places that call TF directly (bypassing Keras) need to be updated.

**This is NOT a wholesale rewrite.** It is a targeted replacement of ~7 TF-specific call sites, plus a full replacement of `shap.py` with a collaborator's PyTorch SHAP implementation.

---

## Backward Compatibility Contract

Charles has defined the following hard requirements:

1. **Old `.keras` files must produce the same output** (within float32 tolerance; bit-for-bit identical is not required and not achievable across backends).
   - Keras 3 `.keras` files store weights in a backend-agnostic format. Old TF-trained models load correctly under the PyTorch backend. This requirement is satisfied automatically.
2. **All valid config files remain valid.** No changes to JSON schemas, `interpreter.py`, or the CLI argument structure.
3. **All HDF5 file structures are frozen.** The training data format (`prepareTrainingData` output), PISA output, flat interpretation output, and prediction output must not change. Charles has a collaborator who generates training HDF5 files independently; breaking their format is unacceptable.
   - Note (2026-10-30): Charles made a deliberate, documented breaking change to the PISA and flat-interpretation `descriptions` dataset in 5.3.0 (see the HDF5 section). So "frozen" constrains what *the port* may change, not Charles's own versioned releases. (Confirmed by Charles 2026-10-30.)
4. **All CLI interfaces remain functional.** Same tools, same flags, same behavior.
5. **Exception:** user code that directly indexes `model.outputs[i]` is acknowledged as fair game to break, since that's an internal implementation detail not part of the public API.

---

## What STAYS the Same (No Changes Needed)

- All model architecture code (`models.py`, `layers.py` after fixing `tf.` calls)
- Training pipeline, callbacks, generators (after fixing `tf.Variable` → `keras.Variable`)
- `BatchPredictor` / `ThreadedBatchPredictor` — they call `model.predict()`, which is Keras
- All HDF5 I/O code
- Config parsing (`interpreter.py`)
- All CLI tool scripts
- `motifUtils.py`, `gaOptimize.py`, visualization code — no TF dependency
- The entire `src/internal/interpretUtils.py` pipeline structure — its TF dependency is indirect (through the `shap.py` explainer objects)

---

## What MUST Change

### 1. `src/internal/shap.py` — **Full replacement** (highest priority)

This is a modified copy of `shap.TFDeepExplainer`. It is deeply coupled to TF internals:
- Imports `tensorflow.python.eager.backprop`, `tensorflow.python.eager.execute`, `tensorflow.python.framework`
- Hacks into `tf_ops.gradient_registry` to override op gradient handlers at runtime
- Uses `tf.GradientTape`, `tf.constant`, `tf.split`, `tf.where`, `tf.reduce_max`, `tf.exp`, `tf.gradients`, etc. throughout

**Action:** Replace entirely with the collaborator's PyTorch SHAP implementation. Do not port this file; it should be deleted and substituted.

**Interface requirement:** `interpretUtils.py` constructs the explainer via calls like:
```python
metric = lambda model: model.outputs[headID][0, strandID]
explainer = TFDeepExplainer((model.input, metric(model)), background_fn)
shapVals = explainer.shap_values(sequence)
```
The replacement explainer must accept this same interface (or `interpretUtils.py` gets a small adapter). Clarify the exact interface with the collaborator before coding.

**`ISMDeepExplainer`** is also defined in `shap.py` and must be preserved or re-implemented. It is used by `interpretFlat.py` when `backend="ism"`.

### 2. `src/losses.py` — Remove `tensorflow_probability`

Current implementation:
```python
import tensorflow_probability as tfp
distribution = tfp.distributions.Multinomial(total_count=totalCounts, logits=logits)
return -sum(distribution.log_prob(...)) / batch_size
```

`tensorflow_probability` is TF-specific. Replace with a manual `keras.ops` expression. The multinomial log-likelihood decomposes as:
```
log P(k | logits) = sum_i(k_i * log_softmax(logits)_i) + log(n!) - sum_i(log(k_i!))
```
The factorial terms are constant w.r.t. logits (they don't affect gradients). The loss reduces to:
```python
keras.ops.sum(trueCounts * keras.ops.log_softmax(logits, axis=-1))
```
Negate and divide by batch size to match current behavior. **Write a numerical test before and after** to verify the loss values match (to float32 tolerance) on a fixed input.

Also fix: `tf.Tensor` type annotations → `Any` or remove.

### 3. `src/layers.py` — Replace `tf.` ops with `keras.ops`

Lines 120–127 in `CountsLogSumExp.call()`:
```python
# Current (TF-specific):
x1 = tf.cast(x1, tf.float64)
x2 = tf.cast(x2, tf.float64)
expx1 = tf.math.exp(x1)
expx2 = tf.math.exp(x2)
logsumexp = tf.math.log(sumexp)
return tf.cast(logsumexp, inp1.dtype)

# Replacement (backend-agnostic):
x1 = keras.ops.cast(x1, "float64")
x2 = keras.ops.cast(x2, "float64")
expx1 = keras.ops.exp(x1)
expx2 = keras.ops.exp(x2)
logsumexp = keras.ops.log(sumexp)
return keras.ops.cast(logsumexp, inp1.dtype)
```

Also remove `import tensorflow as tf` from this file.

**Note:** The reason `CountsLogSumExp` manually implements log-sum-exp (instead of using `tf.math.logaddexp`) is that `logaddexp` introduces a `SelectV2` op that breaks SHAP. Verify that the `keras.ops` equivalent does NOT introduce a `SelectV2` op in the PyTorch backend before accepting this change.

### 4. `src/training.py` — Replace `tf.Variable` with `keras.Variable`

```python
# Current:
import tensorflow as tf
λ = tf.Variable(λInit, dtype=tf.float32)
# ...
if isinstance(cfg, tf.Variable):
    return float(cfg)

# Replacement:
λ = keras.Variable(λInit, dtype="float32", trainable=False)
# ...
if isinstance(cfg, keras.Variable):
    return float(cfg)
```

Remove `import tensorflow as tf`.

### 5. `src/interpretFlat.py` — Type annotation only

Inside `profileMetric`, the local `StopGradLayer` has `def call(self, x: tf.Tensor) -> keras.KerasTensor:`
→ Remove `tf.Tensor` annotation (use `Any` or just the return type).
Remove the function-local `import tensorflow as tf` just above it (it was imported solely for this type annotation inside a local class definition).

### 6. `src/utils.py` — GPU configuration

Current code (in `setMemoryGrowth()` and `limitMemoryUsage()`):
```python
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
tf.config.experimental.set_memory_growth(device=gpus[0], enable=True)
# and:
tf.config.set_logical_device_configuration(...)
```

PyTorch/Keras-with-PyTorch-backend handles GPU memory differently — there is no need to manually enable memory growth. These calls should be **removed** (not replaced). If GPU device selection is still needed, use `torch.cuda.set_device()` or the Keras device API.

The `setMemoryGrowth()` and `limitMemoryUsage()` functions in `utils.py` wrap these calls and are called in many places. Once TF is gone, these functions become no-ops or can be removed entirely. If removed, update all call sites.

### 7. `src/showModel.py` — Already done in code

`main()` already does `from keras.utils import plot_model`. Only the module docstring
example still says `from tensorflow.keras.utils import plot_model`. The module is deprecated
(removal planned for 6.0.0).

### 8. `src/internal/disableTensorflowLogging.py` — Delete or gut

This file suppresses TF log spam. Without TF, it is meaningless. Either:
- Replace with a no-op stub (safest — avoids breaking any import that references it)
- Delete and remove the import from every file that imports it

---

## GLOBAL_TENSORFLOW_LOADED Simplification

Once TF is fully removed, the `GLOBAL_TENSORFLOW_LOADED` flag and the entire process isolation system built around it become unnecessary. **Do this last**, after the rest of the migration is verified working.

Specifically:
- The flag in `constants.py` and `constants.getTensorflowLoaded()` / `setTensorflowLoaded()` can be removed
- (`MODEL_LOAD_LOCK` is already gone, removed in `fd65429`.)
- `setMemoryGrowth()` / `limitMemoryUsage()` become no-ops or are removed
- The assertion in `_batcherThread()` (`assert not constants.getTensorflowLoaded()`) goes away
- `easyPredict()` and `easyInterpretFlat()` no longer need to check the flag
- **The `ThreadedBatchPredictor` architecture can be dramatically simplified** since PyTorch does not require GPU context isolation between parent and child processes. Whether to simplify it is a separate decision — the existing architecture works fine, it's just more complex than necessary.

---

## Migration Order (Recommended)

Go bottom-up through the dependency graph. Do not touch `shap.py` last — its replacement defines the interface that `interpretUtils.py` uses, so it should be specified (even if not yet fully implemented) early.

1. **Write characterization tests first**: before changing any file, write a test that captures the current numerical behavior (loss values, layer outputs, model predictions) on a fixed input. These tests are the safety net.
2. `losses.py` — small, self-contained, well-tested via the characterization test
3. `layers.py` — small, verify SHAP compatibility of `keras.ops` ops in PyTorch backend
4. `training.py` — `tf.Variable` → `keras.Variable` only
5. `interpretFlat.py` and `showModel.py` — trivial
6. `utils.py` — remove GPU config; audit `setMemoryGrowth`/`limitMemoryUsage` call sites
7. `disableTensorflowLogging.py` — stub or delete
8. **`shap.py` replacement** — coordinate with collaborator; define the interface contract first
9. **`GLOBAL_TENSORFLOW_LOADED` removal** — only after everything else passes

---

## Testing Strategy

The existing `doc/demos/osknAcceptance.ipynb` is a system test — good for "did I break everything" but not for piecemeal changes. For the migration, write targeted numerical tests before each file change:

- **`losses.py` test**: forward pass with fixed `trueCounts` and `logits` arrays; assert new loss matches old loss to `atol=1e-5`.
- **`layers.py` test**: forward pass through `CountsLogSumExp` with fixed inputs; check output matches reference.
- **Model prediction test**: load a known `.keras` model, run `model.predict()` on a fixed one-hot input, assert outputs match reference values (saved from the TF backend run) to `atol=1e-4`.
- **Integration test**: run one training epoch on a small synthetic dataset; verify loss decreases.

Charles confirmed that float32 tolerance (not bit-for-bit) is acceptable for "same output" across backends.

---

# Repo Conventions

*Things not obvious from reading the code. Collected from working with Charles, 2026-07 to 2026-11.*

- **Canonical CLI names.** Use `makePredictions` and `interpretPisa`. The `*Bed`/`*Fasta`
  variants (`makePredictionsBed`, `interpretPisaBed`, `interpretPisaFasta`, ...) are
  **deprecated**. The canonical tools dispatch on whether the config has `bed-file` +
  `genome` or `fasta-file`. Write new configs and tests against the canonical names.
- **"end", not "stop"** (`c8a7837`): the last base of a region is called `end` in code, docs
  and datasets. Note that pybedtools' `Interval` still spells it `.stop`.
- **Release intent lives in `doc/text/changelog.rst` and `doc/text/breakingChanges.rst`.**
  Read them first after pulling a new version. They state intent that diffs don't show, such
  as which behavior is legacy-only or what changes in 6.0/7.0.
- **Which checkout `import bpreveal` loads.** In the dev conda env, a `.pth` file adds a
  `pkg/` directory whose `bpreveal` is a symlink to `../src` of a checkout, which may not be
  the one you are in. If two checkouts could differ, print `bpreveal.__file__`, and say which
  code ran. `bin/<tool>` runs this checkout's script but imports whatever `bpreveal`
  resolves to. Don't read files under `pkg/` (Charles's request); read `src/`.
- **Git-tracked vs. not.** `.gitignore` has `/test/*` with `!/test/unit/`, so `test/unit` is
  tracked and the rest of `test/` (acceptance-test output) isn't. `demoData/` is ignored and
  shipped as a tarball. The `claude/` scratch directory is not committed.
- **Docstrings are for users; implementation reasons go here** (Charles, 2026-12-07).
  Docstrings and the generated docs should say how to use the code, with gotchas. Why the
  code is built the way it is (rejected alternatives, CPython internals it relies on) goes in
  this file.
- **Cluster jobs.** Write SLURM scripts with BPReveal's own `src/tools/slurm.py`. Charles
  reviews and submits them; Claude never submits jobs.
- **Out of scope for tests** (Charles, 2026-07-29): the lean-value/barrier method and the MNase
  bias-extraction scripts.

---

# Test Suite (`test/unit`)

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

- One subdirectory per source module (`bedUtils/`, `gaOptimize/`, `models/`, ...), plus three
  top-level modules:
  - `test_pipeline_smoke.py`: prepareTrainingData → trainSoloModel → makePredictions →
    interpretPisa on real yeast MNase data.
  - `test_multiproc.py`: ThreadedBatchPredictor backpressure (submit everything, then read)
    and `start()` regressions. Its docstring still describes the semaphore that `fd65429`
    removed.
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

- Gotcha 19 (a dead batcher makes the tool exit 0) is not pinned by a test. That's
  deliberate: the test is to be written with the fix, and will cost ~60 s per run.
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
