# BPReveal — Claude's Reference Notes

*Written with an AI tool (Claude Code) for use by Claude Code sessions in this repo; reviewed
by Charles McAnany. This index lives at `etc/CLAUDE_NOTES.md` and the topic files in
`etc/claudeNotes/`. `science.md` was generated from the BPReveal manuscript (`paper.tex`,
not in the repo); the rest from reading the source. On 2026-12-09 the single 111 KB file
was split into this index and the topic files; the text moved verbatim except for
cross-references between parts.
Last synced with the code at `87bf989` (530dev, 2026-11-12). That day's coverage/doc review
corrected the sections on the solo/transformation/combined models, `linearRegression`, the
adaptive-λ schedule, data generators, GA result layout, ISM, `coords_stop`, `shiftPisa` and
the interpreter, and added gotchas 20-25. On 2026-12-07 (claude-opus-5-5) the
multiprocessing sections, gotchas 16 and 19, and the TBP notes were rewritten for
`bpreveal.internal.supervisor` as of `fd65429`. They absorb the design notes from that
work (`MULTIPROC_FAILURE_DESIGN.md`, never committed).*

Use this as a quick reference when working in this codebase. When it disagrees with the code,
the code wins; fix the note. The `claude/` scratch directory that some sessions keep is **not**
committed, so nothing here may depend on it.

**Read this index at the start of every session, then the topic file for the area you
work in.** Read `gotchas.md` before changing code: the list at the end of this index has
only the titles.

| File in `etc/claudeNotes/` | Read it before | Size |
|---|---|---|
| `gotchas.md` | changing any code (the full text of the gotcha list below) | 11 KB |
| `science.md` | science questions: the paper's model, loss, bias correction, PISA, MNase bias extraction, lean values, GA, results | 7 KB |
| `modelsAndTraining.md` | `constants.py` types, `models.py`, `layers.py`, `losses.py`, `training.py`, callbacks, generators | 11 KB |
| `interpretationAndFormats.md` | HDF5 formats, `interpretUtils.py`, `shap.py`, `utils.py` (loadModel, loadPisa, BatchPredictor), file extensions | 12 KB |
| `configAndTools.md` | config JSON and schemas, the config interpreter, `gaOptimize.py`, colors | 10 KB |
| `multiprocessing.md` | anything that starts or talks to child processes: Supervisor, InterpRunner, ThreadedBatchPredictor, scanPatterns, predictToBigwig | 32 KB |
| `testing.md` | writing or running tests in `test/unit` (layout, conventions, numerical tolerances, known gaps) | 9 KB |
| `pytorchMigration.md` | the planned switch of the Keras backend to PyTorch | 11 KB |

---

## What BPReveal Is

A suite of command-line tools for training and interpreting BPNet-derived sequence-to-profile neural network models on genomics data (ChIP-seq, ATAC-seq, MNase-seq, PRO-cap, etc.). The key scientific contribution is **PISA** (Pairwise Influence by Sequence Attribution). PI: Julia Zeitlinger, Stowers Institute. Primary developer: Charles McAnany.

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
test/unit/                # unittest suite (see claudeNotes/testing.md)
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
  these notes, in the topic file for that code.
- **Cluster jobs.** Write SLURM scripts with BPReveal's own `src/tools/slurm.py`. Charles
  reviews and submits them; Claude never submits jobs.
- **Out of scope for tests** (Charles, 2026-07-29): the lean-value/barrier method and the MNase
  bias-extraction scripts.

---

## Gotcha list

Titles only; the full text, with the open bugs after #25, is in `claudeNotes/gotchas.md`.
Other notes refer to these numbers.

1. Output index for counts
2. MODEL_ONEHOT_T must be float32
3. SHAP breaks on `Dense` layers
4. SHAP breaks on `logaddexp`/`SelectV2`
5. FixLossCallback is mandatory
6. correct-receptive-field
7. Auto-cropdown
8. Config files are not plain JSON
9. `easyPredict` / `easyInterpretFlat`
10. Thread/process lifecycle
11. Model file extension change
12. PISA shap dimension
13. FlatH5Saver chunk buffering
14. `prepareTrainingData` needs ≥ H5_CHUNK_SIZE (128) regions
15. `limitMemoryUsage()` silently no-ops when `nvidia-smi` is missing
16. (Fixed in `fd65429`, 2026-12-07.) The interpretation pipeline required a `fork` start method
17. BED3 input stores description `"."`
18. TF32 makes cross-process predictions differ by ~1e-3
19. (Fixed in `fd65429`, 2026-12-07.) A dead interpretation batcher made `interpretPisa` exit 0 with a broken file
20. A single-type `"simple"` transformation can't be trained
21. `max-jitter: 0` + `counts-loss-frac-target` without `counts-loss-weight` trains to NaN
22. `H5BatchGenerator` never checks the h5 widths
23. `plotPisaGraph` silently draws the wrong data when the output slice passes the window edge
24. (Fixed 2026-11-17.) ushuffle corrupted one-hot sequences containing N
25. `tools/lossWeights` counts λ twice
26. Keras 3 input structure
