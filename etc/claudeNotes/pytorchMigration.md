# PyTorch Migration

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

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
   - Note (2026-10-30): Charles made a deliberate, documented breaking change to the PISA and flat-interpretation `descriptions` dataset in 5.3.0 (see HDF5 File Formats in `interpretationAndFormats.md`). So "frozen" constrains what *the port* may change, not Charles's own versioned releases. (Confirmed by Charles 2026-10-30.)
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
