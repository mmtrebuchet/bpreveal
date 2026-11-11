#!/usr/bin/env python3
"""End-to-end smoke test of the CLI pipeline that every BPReveal analysis is built out of.

Made with an AI tool (Claude Code).

Runs, on real yeast MNase data (``demoData/sacCer3.fa`` + ``demoData/mnase_midpoint.bw``,
regions from ``demoData/abf1.bed``) and a deliberately tiny model::

    prepareTrainingData (train + val) -> trainSoloModel -> makePredictions -> interpretPisa

In the notebooks these tools are submitted to SLURM as a DAG, so nothing in the Python test
suite otherwise touches them; a change that breaks the config schema wiring, the coordinate
handling, or the hdf5 layouts would only show up in someone's next real analysis run.

The tools are invoked as subprocesses (``bin/<tool> config.json``), exactly as a user or a
SLURM script would, which also keeps tensorflow out of the test process.

Everything asserted here is checked against something outside BPReveal wherever possible:
sequences against pysam, profiles against pyBigWig, coordinates against the bed file that
was fed in, and the two interpretation/prediction tools against each other.

Cost: about 30 s wall-clock on a GPU (train 500 regions x 6 epochs = ~10 s; PISA over a
200 bp region = ~7 s), plus ~10 MB of scratch that is deleted afterwards.

Since 5.3.0 a second, short interpretPisa run over two *named* bed entries checks the
per-row ``descriptions`` dataset and ``utils.loadPisa(description=...)``. These were added
2026-10-30 with an AI tool, Claude Code, as was the TF32 tolerance revision. They were
rewritten 2026-11-03 for 1353dc2, which dropped the unreleased ``description_index`` layout;
one name is now non-ASCII to pin a 2620d97 truncation bug.

Run with::

    python -m unittest -v test_pipeline_smoke  # from test/unit
    python -m unittest discover -s test/unit   # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pyBigWig
import pysam

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_BIGWIG = suiteSetup.demoDataPath("mnase_midpoint.bw")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")

# A tiny BPNet: 5 dilated layers, 16 filters. The input length is *derived* from the
# architecture with lengthCalc rather than hard-coded, which is itself a check that the
# length convention and the model builder agree - if they did not, training would fail.
_OUTPUT_LENGTH = 200
_NUM_LAYERS = 5
_FILTERS = 16
_INPUT_FILTER_WIDTH = 21
_OUTPUT_FILTER_WIDTH = 21
_MAX_JITTER = 20
_EPOCHS = 6
_BATCH_SIZE = 32
# Chromosome-based split, as BPReveal analyses do. These three chromosomes hold 156 of the
# 656 Abf1 sites - comfortably over the 128-region floor imposed by the hdf5 chunk size
# (see TestSmallDatasetChunking).
_VAL_CHROMS = {"chrXIV", "chrXV", "chrXVI"}
_NUM_SHUFFLES = 5
_TOOL_TIMEOUT = 900
# Widths of the two named PISA regions (bases = output positions = PISA rows).
_ALICE_LEN = 30
_BOB_LEN = 20
# Their bed names. _BOB_NAME is deliberately non-ASCII: 5 characters like "alice" but 6 UTF-8
# bytes, ending in the multi-byte "β". In 2620d97 the fixed-length descriptions dataset was
# sized in characters, so this name was stored as b"bob_\xce" and .asstr() raised.
_ALICE_NAME = "alice"
_BOB_NAME = "bob_β"
# PISA input_predictions vs makePredictions logits at the same base; see
# test_pisa_and_predictions_agree_on_where_a_base_is for how this was sized (TF32 drift).
_ALIGN_ATOL = 2e-2


def _inputLength() -> int:
    """Model input length for this architecture, from ``lengthCalc.getLengthDifference``."""
    from bpreveal.lengthCalc import getLengthDifference   # noqa: PLC0415
    return _OUTPUT_LENGTH + getLengthDifference(_NUM_LAYERS, [_INPUT_FILTER_WIDTH],
                                                _OUTPUT_FILTER_WIDTH, False)


def _runTool(tool: str, config: dict, outDir: str, name: str) -> None:
    """Write ``config`` as json and run ``bin/<tool>`` on it, raising on failure.

    :param tool: CLI tool name, e.g. ``"trainSoloModel"``.
    :param config: the config dict; written verbatim as json.
    :param outDir: scratch directory for the config file.
    :param name: label for the config file name.
    """
    configFname = os.path.join(outDir, f"{name}.json")
    with open(configFname, "w") as fp:
        json.dump(config, fp, indent=2)
    proc = subprocess.run([sys.executable, os.path.join(_BIN, tool), configFname],
                          capture_output=True, text=True, check=False,
                          timeout=_TOOL_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(
            f"{tool} exited {proc.returncode}\n--- stdout ---\n{proc.stdout[-3000:]}\n"
            f"--- stderr ---\n{proc.stderr[-3000:]}")


def _writeRegions(outDir: str, inputLength: int) -> tuple[str, str, list, list]:
    """Write train/val beds of output-length windows centered on Abf1 sites.

    Regions whose jittered input window would run off the end of a chromosome are dropped -
    the same filtering ``prepareBed`` does, done here by hand so the test does not depend on
    yet another tool.

    :return: ``(trainBed, valBed, trainRegions, valRegions)`` where the region lists hold
        ``(chrom, start, end)`` tuples in file order.
    """
    genome = pysam.FastaFile(_GENOME)
    chromSizes = dict(zip(genome.references, genome.lengths))
    margin = (inputLength - _OUTPUT_LENGTH) // 2 + _MAX_JITTER
    trainRegions, valRegions = [], []
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            center = (int(start) + int(end)) // 2
            regionStart = center - _OUTPUT_LENGTH // 2
            regionEnd = regionStart + _OUTPUT_LENGTH
            if regionStart - margin < 0 or regionEnd + margin > chromSizes[chrom]:
                continue
            target = valRegions if chrom in _VAL_CHROMS else trainRegions
            target.append((chrom, regionStart, regionEnd))
    beds = []
    for regions, fname in ((trainRegions, "train.bed"), (valRegions, "val.bed")):
        path = os.path.join(outDir, fname)
        with open(path, "w") as fp:
            fp.writelines(f"{c}\t{s}\t{e}\n" for c, s, e in regions)
        beds.append(path)
    return beds[0], beds[1], trainRegions, valRegions


def _chromNames(fp: h5py.File) -> list[str]:
    """Decode the ``chrom_names`` dataset of a BPReveal hdf5 into a list of str."""
    return [c.decode() if isinstance(c, bytes) else str(c)
            for c in np.array(fp["chrom_names"])]


def _shearReference(pisaVals: np.ndarray) -> np.ndarray:
    """Expected ``loadPisa`` output for ``(N, RF)`` base-summed PISA rows, built independently.

    Same direct-placement construction as ``utils/test_load_pisa.py`` (which validates it
    against the manuscript PISA files): output column ``j`` of row ``i`` is
    ``pisaVals[i, j - (i - RF // 2)]`` when that index is in range, else 0.

    :param pisaVals: ``(N, RF)`` array, ``shap`` summed over the base axis.
    :return: ``(N, N)`` array of the same dtype.
    """
    numRegions, receptiveField = pisaVals.shape
    ref = np.zeros((numRegions, numRegions), dtype=pisaVals.dtype)
    for i in range(numRegions):
        shift = i - receptiveField // 2
        jLo = max(0, shift)
        jHi = min(numRegions, shift + receptiveField)
        if jLo < jHi:
            ref[i, jLo:jHi] = pisaVals[i, jLo - shift:jHi - shift]
    return ref


class TestMicroPipeline(unittest.TestCase):
    """prepareTrainingData -> trainSoloModel -> makePredictions -> interpretPisa."""

    @classmethod
    def setUpClass(cls):
        """Run the whole pipeline once into a scratch directory."""
        cls.tmpdir = tempfile.mkdtemp()
        cls.inputLength = _inputLength()
        cls.trainBed, cls.valBed, cls.trainRegions, cls.valRegions = \
            _writeRegions(cls.tmpdir, cls.inputLength)

        dataConfig = {
            "genome": _GENOME, "input-length": cls.inputLength,
            "output-length": _OUTPUT_LENGTH, "max-jitter": _MAX_JITTER,
            "reverse-complement": False, "verbosity": "WARNING",
            "heads": [{"bigwig-files": [_BIGWIG], "revcomp-task-order": "auto"}]}
        cls.trainH5 = os.path.join(cls.tmpdir, "train.h5")
        cls.valH5 = os.path.join(cls.tmpdir, "val.h5")
        _runTool("prepareTrainingData",
                 {**dataConfig, "regions": cls.trainBed, "output-h5": cls.trainH5},
                 cls.tmpdir, "dataTrain")
        _runTool("prepareTrainingData",
                 {**dataConfig, "regions": cls.valBed, "output-h5": cls.valH5},
                 cls.tmpdir, "dataVal")

        cls.modelPrefix = os.path.join(cls.tmpdir, "solo")
        _runTool("trainSoloModel", {
            "train-data": cls.trainH5, "val-data": cls.valH5, "verbosity": "WARNING",
            "settings": {
                "output-prefix": cls.modelPrefix, "epochs": _EPOCHS,
                "max-jitter": _MAX_JITTER, "early-stopping-patience": _EPOCHS,
                "batch-size": _BATCH_SIZE, "learning-rate": 0.004,
                "learning-rate-plateau-patience": 3,
                "architecture": {
                    "architecture-name": "bpnet", "input-length": cls.inputLength,
                    "output-length": _OUTPUT_LENGTH, "model-name": "microSmoke",
                    "filters": _FILTERS, "layers": _NUM_LAYERS,
                    "input-filter-width": _INPUT_FILTER_WIDTH,
                    "output-filter-width": _OUTPUT_FILTER_WIDTH}},
            "heads": [{"num-tasks": 1, "profile-loss-weight": 1,
                       "counts-loss-weight": 10, "head-name": "mnase"}]},
            cls.tmpdir, "train")

        cls.predH5 = os.path.join(cls.tmpdir, "predictions.h5")
        _runTool("makePredictions", {
            "genome": _GENOME, "bed-file": cls.valBed, "verbosity": "WARNING",
            "settings": {"output-h5": cls.predH5, "batch-size": _BATCH_SIZE, "heads": 1,
                         "architecture": {"model-file": cls.modelPrefix + ".keras",
                                          "input-length": cls.inputLength,
                                          "output-length": _OUTPUT_LENGTH}}},
            cls.tmpdir, "predict")

        # PISA over the first validation region: one bed interval, so one output position
        # explained per base of the interval.
        cls.pisaRegion = cls.valRegions[0]
        pisaBed = os.path.join(cls.tmpdir, "pisa.bed")
        with open(pisaBed, "w") as fp:
            fp.write("{}\t{}\t{}\n".format(*cls.pisaRegion))
        cls.pisaH5 = os.path.join(cls.tmpdir, "pisa.h5")
        _runTool("interpretPisa", {
            "model-file": cls.modelPrefix + ".keras", "genome": _GENOME,
            "bed-file": pisaBed, "num-shuffles": _NUM_SHUFFLES, "head-id": 0, "task-id": 0,
            "output-h5": cls.pisaH5, "input-length": cls.inputLength,
            "output-length": _OUTPUT_LENGTH, "verbosity": "WARNING"},
            cls.tmpdir, "pisa")

        # (Added 2026-10-30 with Claude Code, for 5.3.0; revised 2026-11-03 for 1353dc2.) A
        # second PISA run over two short *named* bed entries, to check the descriptions
        # dataset and loadPisa(description=...). Output rows follow bed order: all of
        # alice, then bob.
        cls.namedRegions = [
            (cls.valRegions[1][0], cls.valRegions[1][1], cls.valRegions[1][1] + _ALICE_LEN,
             _ALICE_NAME),
            (cls.valRegions[2][0], cls.valRegions[2][1] + 50,
             cls.valRegions[2][1] + 50 + _BOB_LEN, _BOB_NAME)]
        namedBed = os.path.join(cls.tmpdir, "pisaNamed.bed")
        with open(namedBed, "w", encoding="utf-8") as fp:
            for region in cls.namedRegions:
                fp.write("{}\t{}\t{}\t{}\n".format(*region))
        cls.namedPisaH5 = os.path.join(cls.tmpdir, "pisaNamed.h5")
        _runTool("interpretPisa", {
            "model-file": cls.modelPrefix + ".keras", "genome": _GENOME,
            "bed-file": namedBed, "num-shuffles": _NUM_SHUFFLES, "head-id": 0, "task-id": 0,
            "output-h5": cls.namedPisaH5, "input-length": cls.inputLength,
            "output-length": _OUTPUT_LENGTH, "verbosity": "WARNING"},
            cls.tmpdir, "pisaNamed")

    @classmethod
    def tearDownClass(cls):
        """Delete the scratch directory."""
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------ training data

    def test_training_data_structure(self):
        """The training hdf5 has the documented datasets, shapes and dtypes.

        A collaborator generates training hdf5s independently of BPReveal, so this layout is
        a frozen contract: ``sequence`` is ``(N, inputLength + 2*jitter, 4)`` uint8 and each
        ``head_i`` is ``(N, outputLength + 2*jitter, numTasks)`` float32. The extra jitter
        margin is what lets the generator slide the window at training time.
        """
        for path, regions in ((self.trainH5, self.trainRegions),
                              (self.valH5, self.valRegions)):
            with h5py.File(path, "r") as fp:
                self.assertEqual(fp["sequence"].shape,
                                 (len(regions), self.inputLength + 2 * _MAX_JITTER, 4))
                self.assertEqual(fp["sequence"].dtype, np.uint8)
                self.assertEqual(fp["head_0"].shape,
                                 (len(regions), _OUTPUT_LENGTH + 2 * _MAX_JITTER, 1))
                self.assertEqual(fp["head_0"].dtype, np.float32)
                self.assertNotIn("head_1", fp)
                for attr in ("bpreveal_version", "created_date", "config"):
                    self.assertIn(attr, fp["metadata"].attrs)

    def test_training_sequences_come_from_the_right_genomic_window(self):
        """``sequence[k]`` is the genome window centered on region k, padded for jitter.

        The padding is ``(inputLength + 2*jitter - outputLength) // 2`` on each side. Getting
        this wrong by even one base would shift every training example against its profile
        and quietly degrade the model, which is the kind of bug that never announces itself.
        """
        genome = pysam.FastaFile(_GENOME)
        padding = (self.inputLength + 2 * _MAX_JITTER - _OUTPUT_LENGTH) // 2
        bases = "ACGT"
        with h5py.File(self.valH5, "r") as fp:
            stored = np.array(fp["sequence"][:5])
        for k in range(5):
            chrom, start, end = self.valRegions[k]
            expected = genome.fetch(chrom, start - padding, end + padding).upper()
            decoded = "".join(bases[i] for i in stored[k].argmax(axis=1))
            self.assertEqual(len(decoded), len(expected))
            self.assertEqual(decoded, expected, f"region {k} sequence is misaligned")

    def test_training_profiles_come_from_the_bigwig(self):
        """``head_0[k]`` is the bigwig over ``[start - jitter, end + jitter)``, unmodified.

        No normalization, no smoothing: the values are the raw counts, which is what makes
        the multinomial profile loss and the ``ln(total counts)`` counts head meaningful.
        """
        bw = pyBigWig.open(_BIGWIG)
        with h5py.File(self.valH5, "r") as fp:
            stored = np.array(fp["head_0"][:5])
        for k in range(5):
            chrom, start, end = self.valRegions[k]
            expected = np.nan_to_num(bw.values(chrom, start - _MAX_JITTER,
                                               end + _MAX_JITTER))
            np.testing.assert_allclose(stored[k][:, 0], expected, atol=0, rtol=0,
                                       err_msg=f"region {k} profile does not match bigwig")
            self.assertGreater(np.sum(expected), 0.0, "fixture region has no reads")

    # ------------------------------------------------------------------ training

    def test_model_and_history_were_written(self):
        """trainSoloModel writes ``<prefix>.keras`` and ``<prefix>.history.json``."""
        self.assertTrue(os.path.exists(self.modelPrefix + ".keras"))
        self.assertTrue(os.path.exists(self.modelPrefix + ".history.json"))

    def test_training_loss_decreases(self):
        """Both the training and validation loss improve substantially over 6 epochs.

        Measured across three runs of this exact configuration: training loss goes from
        ~1400 to ~920 (a 32-35% drop) and the best validation loss from ~1220 to ~910-1010.
        The thresholds below (10% on train, 5% on the best val) are far looser than that, so
        they tolerate a bad initialization while still failing if the model stops learning -
        a broken loss, a mis-wired generator, or a frozen optimizer.

        The *last* validation loss is not required to be the best one: with 500 regions and
        no regularization this model can overfit within six epochs, which is why BPReveal
        checkpoints on the best epoch rather than the last.
        """
        with open(self.modelPrefix + ".history.json", "r") as fp:
            history = json.load(fp)
        self.assertGreaterEqual(len(history["loss"]), 2)
        self.assertLess(history["loss"][-1], 0.9 * history["loss"][0],
                        "training loss did not come down")
        self.assertLess(min(history["val_loss"]), 0.95 * history["val_loss"][0],
                        "validation loss never improved")
        self.assertTrue(all(np.isfinite(history["loss"])))
        self.assertTrue(all(np.isfinite(history["val_loss"])))

    def test_history_records_the_component_losses_and_config(self):
        """The history carries per-head component metrics, the config, and the counts weight.

        ``makeLossPlots`` and the counts-loss-reweighting analysis both read these keys, and
        the head name is baked into them (``solo_profile_<head>_multinomial_nll``), so a
        change in head naming shows up here.
        """
        with open(self.modelPrefix + ".history.json", "r") as fp:
            history = json.load(fp)
        for key in ("solo_profile_mnase_multinomial_nll",
                    "solo_logcounts_mnase_reweightable_mse",
                    "val_solo_profile_mnase_multinomial_nll",
                    "counts-loss-weight", "config"):
            self.assertIn(key, history)
        self.assertEqual(history["config"]["settings"]["architecture"]["filters"], _FILTERS)

    # ------------------------------------------------------------------ predictions

    def test_predictions_structure(self):
        """The predictions hdf5 layout: ``head_i/logits``, ``head_i/logcounts``, coordinates.

        Note the coordinate naming: predictions files use ``coords_start``/``coords_stop``,
        flat interpretation files use ``coords_start``/``coords_end``, and PISA files use a
        single ``coords_base``. Downstream readers hard-code these names.
        """
        with h5py.File(self.predH5, "r") as fp:
            self.assertEqual(fp["head_0"]["logits"].shape,
                             (len(self.valRegions), _OUTPUT_LENGTH, 1))
            self.assertEqual(fp["head_0"]["logits"].dtype, np.float32)
            self.assertEqual(fp["head_0"]["logcounts"].shape, (len(self.valRegions),))
            self.assertNotIn("head_1", fp)
            for name in ("coords_chrom", "coords_start", "coords_stop",
                         "chrom_names", "chrom_sizes", "descriptions"):
                self.assertIn(name, fp, f"missing {name}")
            self.assertTrue(np.all(np.isfinite(np.array(fp["head_0"]["logits"]))))
            self.assertTrue(np.all(np.isfinite(np.array(fp["head_0"]["logcounts"]))))

    def test_prediction_coordinates_match_the_input_bed(self):
        """Region k of the output is region k of the bed - same chromosome, same span.

        makePredictions streams its input, so the order guarantee is worth pinning: every
        notebook that joins predictions back to a bed file assumes it.
        """
        with h5py.File(self.predH5, "r") as fp:
            chromNames = _chromNames(fp)
            chromIdx = np.array(fp["coords_chrom"])
            starts = np.array(fp["coords_start"])
            stops = np.array(fp["coords_stop"])
            chromSizes = np.array(fp["chrom_sizes"])
        genome = pysam.FastaFile(_GENOME)
        genomeSizes = dict(zip(genome.references, genome.lengths))
        for k, (chrom, start, end) in enumerate(self.valRegions):
            self.assertEqual(chromNames[chromIdx[k]], chrom, f"region {k} chromosome")
            self.assertEqual(int(starts[k]), start, f"region {k} start")
            self.assertEqual(int(stops[k]), end, f"region {k} end")
        for name, size in zip(chromNames, chromSizes):
            self.assertEqual(int(size), genomeSizes[name])

    def test_predicted_profiles_track_the_observed_data(self):
        """Held-out predictions correlate with the real MNase profile at the same region.

        This is the "did it learn anything" check, and it is deliberately paired with a
        control: correlating each region's observed profile with a *different* region's
        prediction. Every region here is Abf1-centered, so a model that had only learned the
        average shape would score equally well on both; the gap is what shows the model is
        reading sequence.

        Measured over three runs of this configuration: matched mean r = 0.15-0.21,
        mismatched control = 0.04-0.05. The thresholds allow a much weaker model than that
        while still failing if training produced noise or if predictions got shuffled
        against their coordinates.
        """
        bw = pyBigWig.open(_BIGWIG)
        with h5py.File(self.predH5, "r") as fp:
            logits = np.array(fp["head_0"]["logits"])[:, :, 0]
        observed = np.array([np.nan_to_num(bw.values(chrom, start, end))
                             for chrom, start, end in self.valRegions])
        usable = [k for k in range(len(self.valRegions)) if np.std(observed[k]) > 0]
        self.assertGreater(len(usable), 100, "not enough usable validation regions")
        matched = np.array([np.corrcoef(observed[k], logits[k])[0, 1] for k in usable])
        # A fixed 37-region offset: an arbitrary but reproducible mismatched pairing.
        offset = 37
        control = np.array([np.corrcoef(observed[k],
                                        logits[(k + offset) % len(logits)])[0, 1]
                            for k in usable])
        self.assertGreater(np.mean(matched), 0.07,
                           f"predicted profiles barely track the data (r={np.mean(matched):.3f})")
        self.assertGreater(np.mean(matched), 2 * np.mean(control),
                           f"matched r={np.mean(matched):.3f} is not clearly better than "
                           f"the mismatched control r={np.mean(control):.3f}; the model may "
                           "have learned only the average profile shape")

    # ------------------------------------------------------------------ PISA

    def test_pisa_structure(self):
        """Fresh PISA output has the receptive-field width and per-base coordinates.

        One output position is explained per base of the bed interval, and each explanation
        covers ``inputLength - outputLength + 1`` input bases.
        """
        chrom, start, end = self.pisaRegion
        receptiveField = self.inputLength - _OUTPUT_LENGTH + 1
        with h5py.File(self.pisaH5, "r") as fp:
            self.assertEqual(fp["shap"].shape, (end - start, receptiveField, 4))
            self.assertEqual(fp["shap"].dtype, np.float16)
            self.assertEqual(fp["sequence"].shape, (end - start, receptiveField, 4))
            self.assertEqual(fp["shuffle_predictions"].shape,
                             (end - start, _NUM_SHUFFLES))
            coordsBase = np.array(fp["coords_base"])
            chromNames = _chromNames(fp)
            chromIdx = np.array(fp["coords_chrom"])
        np.testing.assert_array_equal(coordsBase, np.arange(start, end))
        self.assertEqual({chromNames[i] for i in chromIdx}, {chrom})

    def test_pisa_summation_to_delta(self):
        """Freshly computed contributions sum to prediction-minus-reference.

        The same property ``interpretPisa/test_pisa_efficiency.py`` checks on archived
        manuscript output, here on output made by the code as it stands today - so a break
        in the SHAP layer handlers (very much a risk during the PyTorch migration) fails
        here even though the archived file still passes. Measured error with 5 shuffles and
        a 165-base receptive field: up to 1.8e-3, against deltas of order 0.5.
        """
        with h5py.File(self.pisaH5, "r") as fp:
            shap = np.array(fp["shap"], dtype=np.float64)
            inputPreds = np.array(fp["input_predictions"], dtype=np.float64)
            shufflePreds = np.array(fp["shuffle_predictions"], dtype=np.float64)
        delta = inputPreds - np.mean(shufflePreds, axis=1)
        self.assertGreater(np.mean(np.abs(delta)), 0.05, "the model is nearly constant, so "
                           "this test would pass trivially")
        np.testing.assert_allclose(np.sum(shap, axis=(1, 2)), delta, atol=1e-2, rtol=0)

    def test_pisa_and_predictions_agree_on_where_a_base_is(self):
        """PISA's ``input_predictions`` equals makePredictions' logit at the same base.

        Both numbers are the model's output logit for one genomic position, reached through
        completely different code: makePredictions inflates a bed region to the input length
        and reads output position ``base - start``, while interpretPisa builds a window per
        base and reads output position 0. A one-base slip in either changes the mean
        disagreement from 0 to ~0.16 logit units (measured 2026-08-24).

        Tolerance (revised 2026-10-30 with Claude Code): the two tools do NOT always agree
        exactly. On teak's RTX 3090 Ti (Ampere), cuDNN picks a conv algorithm per process and
        batch shape, and some choices use TF32 tensor cores. A run on 2026-10-30 disagreed
        by up to 1.5e-3 (relative 2.6e-4), failing the original atol=1e-3. With the model
        held fixed, ``NVIDIA_TF32_OVERRIDE=0`` removes the drift entirely (checked
        2026-10-30), so this is precision, not alignment. The largest TF32 drift observed is
        2.3e-3; ``_ALIGN_ATOL`` is ~10x that and still ~8x below the one-base-slip signal.
        The flatness guard below requires the shifted disagreement to exceed the same
        tolerance, so a slip cannot pass.
        """
        chrom, start, end = self.pisaRegion
        with h5py.File(self.pisaH5, "r") as fp:
            coordsBase = np.array(fp["coords_base"])
            inputPreds = np.array(fp["input_predictions"], dtype=np.float64)
        with h5py.File(self.predH5, "r") as fp:
            chromNames = _chromNames(fp)
            chromIdx = np.array(fp["coords_chrom"])
            starts = np.array(fp["coords_start"])
            logits = np.array(fp["head_0"]["logits"], dtype=np.float64)[:, :, 0]
        regionIdx = next(k for k in range(len(starts))
                         if chromNames[chromIdx[k]] == chrom and int(starts[k]) == start)
        offsets = coordsBase.astype(np.int64) - start
        np.testing.assert_allclose(inputPreds, logits[regionIdx][offsets], atol=_ALIGN_ATOL,
                                   rtol=0)
        # The same comparison one base over must be clearly worse, or the check above
        # would pass on a flat profile. (If the mean shifted disagreement beats the
        # tolerance, so does its max, so a one-base slip would fail the check above.)
        shifted = logits[regionIdx][np.clip(offsets + 1, 0, end - start - 1)]
        self.assertGreater(np.mean(np.abs(inputPreds - shifted)), _ALIGN_ATOL,
                           "the predicted profile is too flat for this alignment check "
                           "to mean anything")

    # ---------------------------- PISA descriptions (5.3.0 / 1353dc2, Claude Code)

    def test_pisa_descriptions_are_one_per_row(self):
        """``descriptions`` has one fixed-length UTF-8 entry per PISA row, and no index.

        This is the 5.3.0 layout as finally released (1353dc2): row-aligned like 5.2.x, but
        fixed-length so it can be gzip-compressed (``doc/text/breakingChanges.rst``). The
        unreleased e887f1c layout (deduplicated names plus ``description_index``) must not
        come back.
        """
        _, start, end = self.pisaRegion
        for fname, numRows in ((self.pisaH5, end - start),
                               (self.namedPisaH5, _ALICE_LEN + _BOB_LEN)):
            with self.subTest(file=os.path.basename(fname)):
                with h5py.File(fname, "r") as fp:
                    self.assertNotIn("description_index", fp)
                    ds = fp["descriptions"]
                    info = h5py.check_string_dtype(ds.dtype)
                    self.assertEqual(ds.shape, (numRows,))
                    self.assertEqual(ds.shape[0], fp["shap"].shape[0])
                    self.assertIsNotNone(info.length, "descriptions is variable-length")
                    self.assertEqual(info.encoding, "utf-8")
                    self.assertEqual(ds.compression, "gzip")

    def test_pisa_unnamed_bed_description_is_dot(self):
        """A missing bed name is stored as ``"."``, on every row, for BED3 input.

        ``"."`` is pybedtools' placeholder name. The 5.3.0 interpretPisa docs once said an
        empty string would be used; Charles resolved that (2026-10-30) by fixing the docstring,
        so ``"."`` is the contract.
        """
        _, start, end = self.pisaRegion
        with h5py.File(self.pisaH5, "r") as fp:
            descriptions = list(fp["descriptions"].asstr()[()])
        self.assertEqual(descriptions, ["."] * (end - start))

    def test_pisa_named_bed_records_each_rows_name(self):
        """``descriptions[i]`` is the bed name of the region row i came from.

        The expected name and coordinate of every row come from the bed we wrote (rows
        follow bed order, one per base), not from the file. ``_BOB_NAME`` is non-ASCII and
        exactly as long as ``_ALICE_NAME`` in characters, which is the case 2620d97 truncated.
        """
        expectedNames, expectedChroms, expectedBases = [], [], []
        for chrom, start, end, name in self.namedRegions:
            expectedNames += [name] * (end - start)
            expectedChroms += [chrom] * (end - start)
            expectedBases.append(np.arange(start, end))
        with h5py.File(self.namedPisaH5, "r") as fp:
            descriptions = list(fp["descriptions"].asstr()[()])
            chromNames = _chromNames(fp)
            chromIdx = np.array(fp["coords_chrom"])
            coordsBase = np.array(fp["coords_base"])
        self.assertEqual(descriptions, expectedNames)
        # And the coordinates agree with the names, row for row.
        self.assertEqual([chromNames[i] for i in chromIdx], expectedChroms)
        np.testing.assert_array_equal(coordsBase, np.concatenate(expectedBases))

    def test_load_pisa_description_selects_one_region(self):
        """``loadPisa(description=name)`` shears only that region's rows; unknown names raise.

        Rows for each name are located from the bed order (alice = first ``_ALICE_LEN``
        rows, bob = the rest), independently of the ``descriptions`` dataset. The values are
        a pure rearrangement of the stored float16 numbers, so they are compared exactly.
        """
        from bpreveal.utils import loadPisa   # noqa: PLC0415
        with h5py.File(self.namedPisaH5, "r") as fp:
            pisaVals = np.sum(np.array(fp["shap"]), axis=2)
        for name, rows in ((_ALICE_NAME, slice(0, _ALICE_LEN)),
                           (_BOB_NAME, slice(_ALICE_LEN, _ALICE_LEN + _BOB_LEN))):
            with self.subTest(name=name):
                got = loadPisa(self.namedPisaH5, description=name)
                expected = _shearReference(pisaVals[rows])
                self.assertTrue(np.any(expected != 0), "no attribution: comparison is vacuous")
                np.testing.assert_array_equal(got, expected)
        self.assertEqual(loadPisa(self.namedPisaH5).shape,
                         (_ALICE_LEN + _BOB_LEN, _ALICE_LEN + _BOB_LEN))
        with self.assertRaises(KeyError):
            loadPisa(self.namedPisaH5, description="carol")


class TestSmallDatasetChunking(unittest.TestCase):
    """Known bug: prepareTrainingData cannot write fewer than H5_CHUNK_SIZE regions."""

    @classmethod
    def setUpClass(cls):
        """Make a scratch directory."""
        cls.tmpdir = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        """Delete the scratch directory."""
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _prepare(self, numRegions: int) -> None:
        """Run prepareTrainingData on the first ``numRegions`` Abf1 regions."""
        inputLength = _inputLength()
        _, valBed, trainRegions, _valRegions = _writeRegions(self.tmpdir, inputLength)
        del valBed
        bed = os.path.join(self.tmpdir, f"small_{numRegions}.bed")
        with open(bed, "w") as fp:
            fp.writelines(f"{c}\t{s}\t{e}\n"
                          for c, s, e in trainRegions[:numRegions])
        _runTool("prepareTrainingData", {
            "genome": _GENOME, "input-length": inputLength,
            "output-length": _OUTPUT_LENGTH, "max-jitter": _MAX_JITTER,
            "reverse-complement": False, "verbosity": "ERROR", "regions": bed,
            "output-h5": os.path.join(self.tmpdir, f"small_{numRegions}.h5"),
            "heads": [{"bigwig-files": [_BIGWIG], "revcomp-task-order": "auto"}]},
            self.tmpdir, f"small_{numRegions}")

    @unittest.expectedFailure
    def test_fewer_regions_than_the_chunk_size(self):
        """A small region set should still produce a training file.

        ``prepareTrainingData`` creates its datasets with ``chunks=(H5_CHUNK_SIZE, ...)``,
        i.e. 128 regions per chunk, but h5py refuses a chunk larger than the dataset. Any
        run with fewer than 128 regions therefore dies with::

            ValueError: Chunk shape must not be greater than data shape in any dimension.
            (128, 404, 4) is not compatible with (10, 404, 4)

        The fix is to clamp the chunk to the number of regions. Small inputs are exactly
        what someone tries first when learning the tool, or when building a test fixture, so
        this is worth fixing even though production runs never hit it.

        Marked ``expectedFailure``; when the clamp lands this reports an unexpected success,
        at which point drop the decorator. 128 regions and up already work - the companion
        test below pins that so a fix cannot regress the normal path.
        """
        self._prepare(10)

    def test_exactly_the_chunk_size_works(self):
        """128 regions - the chunk size - is the smallest input that currently works."""
        self._prepare(128)
        outH5 = os.path.join(self.tmpdir, "small_128.h5")
        with h5py.File(outH5, "r") as fp:
            self.assertEqual(fp["sequence"].shape[0], 128)


load_tests = suiteSetup.subprocessLoadTests()


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
