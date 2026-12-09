# Config files, the config interpreter, the GA and colors

*Part of Claude's reference notes for this repo. The index is `etc/CLAUDE_NOTES.md`.*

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
