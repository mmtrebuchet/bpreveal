#!/usr/bin/env python3
"""Shape and correctness contracts for ``utils.easyPredict`` and ``utils.easyInterpretFlat``.

Made with an AI tool (Claude Code).

These are the two functions notebooks reach for when they want predictions or contribution
scores without setting up a config file and a CLI run, and their return *shape* is indexed
by hand all over the manuscript's analysis code (``preds[seqIdx][headIdx]`` ->
``(outputLength, numTasks)``). The dimension-stripping behavior for a bare-string input, and
the automatic tiling of over-long sequences, are relied on but easy to break.

What is checked
---------------
* list input -> one result per sequence, in submission order, each a list over heads;
* bare-string input -> the sequence dimension is stripped;
* a sequence longer than the model's input length is tiled, and the tiled profile really is
  the constituent windows laid end to end (and *averaged* where tiles overlap);
* ``easyPredict`` output equals ``logitsToProfile(model.predict(...))``, i.e. the batcher's
  profile conversion agrees with doing it by hand;
* ``easyInterpretFlat`` returns the documented dict shapes for both ``keepHypotheticals``
  settings, its ``sequence`` entry is the one-hot of the input, and - on the residual
  (biology) model - contribution scores are enriched at the Abf1 motif the window is
  centered on.

Fixtures: ``demoData/models/{solo,joint_0.75_residual}_0.75.keras`` (yeast MNase models,
input 3092 / output 1000, one head, two tasks) and real chrI sequence around the first Abf1
sites in ``demoData/abf1.bed``.

Why a subprocess
----------------
Both easy functions assert that tensorflow has *not* been imported in the calling process -
they spawn children to do the work and want a clean slate to fork from. Other test modules
(``models.test_model_predictions``, ``losses``, ``layers``, ...) load tensorflow, and they
share this process whenever tests are named individually on the command line (normally each
module runs in its own subprocess; see ``suiteSetup.py``). So this module does all its work
in a **spawn**-context child process, which starts a fresh interpreter with
``GLOBAL_TENSORFLOW_LOADED`` reset. That makes the module independent of suite ordering; do
not "simplify" it to run in-process.

Run with::

    python -m unittest -v utils.test_easy_functions  # from test/unit
    python -m unittest discover -s test/unit         # whole suite, from repo root
"""
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from bpreveal.internal.constants import IMPORTANCE_T, ONEHOT_T

import suiteSetup

_SOLO = suiteSetup.demoDataPath("models", "solo_0.75.keras")
_RESIDUAL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")

_INPUT_LENGTH = 3092
_OUTPUT_LENGTH = 1000
_NUM_TASKS = 2
# tileSegments trims this much off each end of an over-long sequence before tiling, so a
# sequence of length L yields a profile of length L - 2 * padding.
_PADDING = (_INPUT_LENGTH - _OUTPUT_LENGTH) // 2
_OVERLAP_EXTRA = 500      # tiling case where two output windows overlap by 500 bp
_NUM_SHUFFLES = 20

# The whole worker takes ~35 s on a GPU. The ceiling is here so a hang (a deadlocked batcher,
# a child that never starts, a batcher that died of an OOM and left the saver waiting on a
# sentinel that will never come) fails the suite in a couple of minutes instead of stalling
# it for the CrashQueue's 600 s timeout.
_TIMEOUT_SECONDS = 300


def _abf1Windows(numRegions: int, extra: int) -> tuple[list[str], list[str]]:
    """Fetch ``(inputLength + extra)``-long windows centered on the first Abf1 sites.

    :param numRegions: how many sites to take from the top of ``demoData/abf1.bed``.
    :param extra: extra bases past the model's input length, for the tiling cases.
    :return: ``(sequences, descriptions)``; descriptions are ``chrom:start-end`` strings.

    The Abf1 motif sits at the center of the first ``inputLength`` bases of each window.
    """
    import pysam  # noqa: PLC0415  # only needed here, and the parent may not want pysam
    genome = pysam.FastaFile(_GENOME)
    seqs, descriptions = [], []
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            center = (int(start) + int(end)) // 2
            winStart = center - _INPUT_LENGTH // 2
            winEnd = winStart + _INPUT_LENGTH + extra
            seqs.append(genome.fetch(chrom, winStart, winEnd))
            descriptions.append(f"{chrom}:{winStart}-{winEnd}")
            if len(seqs) == numRegions:
                break
    return seqs, descriptions


def _abf1Coordinates() -> tuple[str, int, int]:
    """Coordinates of the first Abf1-centered input window, as ``(chrom, start, end)``.

    Same window ``_abf1Windows`` would fetch, but without needing pysam in this process.
    """
    with open(_ABF1, "r") as fp:
        chrom, start, end = fp.readline().split("\t")[:3]
    center = (int(start) + int(end)) // 2
    winStart = center - _INPUT_LENGTH // 2
    return chrom, winStart, winStart + _INPUT_LENGTH


def _runEasyFunctions(outFname: str, resultQueue: multiprocessing.Queue) -> None:
    """Exercise every easyPredict/easyInterpretFlat path and save the results to an npz.

    Runs in a spawned child (see the module docstring). Results go to disk rather than
    through the queue because they add up to a few tens of megabytes; the queue only
    carries a ``(status, message)`` tuple.

    Order is deliberate: everything that requires an un-imported tensorflow happens first,
    and the direct ``loadModel``/``predict`` comparison happens last. That is the documented
    "safe pattern" for mixing the two styles, so running in this order is itself a test of it.
    """
    try:
        # HACK - remove once the start-method bug is fixed; see
        # TestInterpretRunnerStartMethod below.
        # A process started with "spawn" also *defaults* to spawn for the children it
        # starts, and InterpRunner hands its batcher processes a locally-defined metric
        # closure, which cannot be pickled. easyInterpretFlat therefore only works when the
        # default start method is fork - as it is in ordinary use. Forcing it back here is
        # safe (this worker is a fresh interpreter with no tensorflow loaded, which is
        # exactly what the interpretation pipeline wants to fork from), but it is papering
        # over a library bug: BPReveal should pick a fork context for its own children
        # rather than inheriting whatever the caller's default happens to be.
        multiprocessing.set_start_method("fork", force=True)
        from bpreveal import utils     # noqa: PLC0415  # keep TF out of the parent
        results = {}
        longSeqs, descriptions = _abf1Windows(3, _OUTPUT_LENGTH + _OVERLAP_EXTRA)
        seqs = [s[:_INPUT_LENGTH] for s in longSeqs]
        results["sequences"] = np.array(seqs)
        results["descriptions"] = np.array(descriptions)

        # --- easyPredict: list, bare string, and reversed list (order check).
        listOut = utils.easyPredict(seqs, _SOLO)
        results["listNesting"] = np.array([len(listOut), len(listOut[0])])
        results["listProfiles"] = np.array([np.array(p[0]) for p in listOut])
        singleOut = utils.easyPredict(seqs[0], _SOLO)
        results["singleNesting"] = np.array([len(singleOut)])
        results["singleProfile"] = np.array(singleOut[0])
        revOut = utils.easyPredict(list(reversed(seqs)), _SOLO)
        results["reversedProfiles"] = np.array([np.array(p[0]) for p in revOut])

        # --- easyPredict auto-tiling, non-overlapping: two abutting output windows.
        tiledSeq = longSeqs[0][:_INPUT_LENGTH + _OUTPUT_LENGTH]
        results["tiledProfile"] = np.array(utils.easyPredict(tiledSeq, _SOLO)[0])
        parts = utils.easyPredict([tiledSeq[:_INPUT_LENGTH], tiledSeq[_OUTPUT_LENGTH:]],
                                  _SOLO)
        results["tiledParts"] = np.array([np.array(p[0]) for p in parts])

        # --- easyPredict auto-tiling, overlapping: the overlap is averaged.
        overlapSeq = longSeqs[0][:_INPUT_LENGTH + _OVERLAP_EXTRA]
        results["overlapProfile"] = np.array(utils.easyPredict(overlapSeq, _SOLO)[0])
        overParts = utils.easyPredict([overlapSeq[:_INPUT_LENGTH],
                                       overlapSeq[_OVERLAP_EXTRA:]], _SOLO)
        results["overlapParts"] = np.array([np.array(p[0]) for p in overParts])

        # --- easyInterpretFlat, hypothetical scores, list input, biology model.
        hyp = utils.easyInterpretFlat(seqs[:2], _RESIDUAL, heads=1, headID=0,
                                      taskIDs=[0, 1], numShuffles=_NUM_SHUFFLES,
                                      keepHypotheticals=True)
        results["hypKeys"] = np.array(sorted(hyp.keys()))
        for key in ("profile", "counts", "sequence"):
            results[f"hyp_{key}"] = hyp[key]

        # --- easyInterpretFlat, collapsed scores, bare-string input.
        flat = utils.easyInterpretFlat(seqs[0], _RESIDUAL, heads=1, headID=0,
                                       taskIDs=[0, 1], numShuffles=_NUM_SHUFFLES,
                                       keepHypotheticals=False)
        results["flatKeys"] = np.array(sorted(flat.keys()))
        for key in ("profile", "counts"):
            results[f"flat_{key}"] = flat[key]

        # --- Only now is it safe to pull tensorflow into this process.
        from bpreveal.internal import constants     # noqa: PLC0415
        results["tfLoadedDuringEasyCalls"] = np.array([constants.getTensorflowLoaded()])
        utils.setMemoryGrowth()
        model = utils.loadModel(_SOLO)
        oneHot = np.array([utils.oneHotEncode(s) for s in seqs], dtype=np.float32)
        preds = model.predict(oneHot, verbose=0)
        results["directProfiles"] = np.array(
            [utils.logitsToProfile(np.array(preds[0])[i], float(np.array(preds[1])[i][0]))
             for i in range(len(seqs))])
        results["directProfileDtype"] = np.array([str(results["directProfiles"].dtype)])

        np.savez(outFname, **results)
        resultQueue.put(("ok", None))
    except Exception as e:                                  # noqa: BLE001
        import traceback                                    # noqa: PLC0415
        resultQueue.put(("fail", f"{e}\n{traceback.format_exc()}"))


# Probe program for the start-method bug below. Run as its own process (not a
# multiprocessing.Process) in a new session, so that when the interpretation pipeline hangs
# instead of erroring, the whole process group - including the batcher children that are
# left sleeping on their queues - can be killed. It prints PROBE_OK on success.
_SPAWN_PROBE = '''
import multiprocessing
import sys

# Pretend to be a caller that needs spawn for some other library's sake.
multiprocessing.set_start_method("spawn", force=True)

import pysam
from bpreveal import utils

modelFname, genomeFname, chrom, start, end = sys.argv[1:6]
sequence = pysam.FastaFile(genomeFname).fetch(chrom, int(start), int(end))
# Two shuffles: this is about whether the pipeline starts at all, not score quality.
scores = utils.easyInterpretFlat(sequence, modelFname, heads=1, headID=0, taskIDs=[0, 1],
                                 numShuffles=2, keepHypotheticals=False)
assert scores["profile"].shape == (len(sequence),), scores["profile"].shape
print("PROBE_OK")
'''


class TestInterpretRunnerStartMethod(unittest.TestCase):
    """Known bug: the interpretation pipeline only works under a fork start method.

    ``InterpRunner`` builds its batcher processes with a bare ``multiprocessing.Process``,
    so they inherit whatever start method the calling process defaults to. The metric it
    hands them is a closure (``interpretFlat.profileMetric.<locals>.metric``), which is not
    picklable, so under a spawn default the run dies at startup with::

        AttributeError: Can't get local object 'profileMetric.<locals>.metric'

    In ordinary use the default on Linux is fork and nobody notices, but any caller whose
    process was itself spawned - a test worker like the one in this module, a Jupyter kernel
    configured for spawn, or code running under ``multiprocessing.set_start_method("spawn")``
    for some other library's benefit - hits it. BPReveal should choose a fork context for
    its own children (or make the metrics picklable) rather than inheriting the ambient
    default.

    The failure mode is not always the clean AttributeError: depending on which child loses
    the race, the run can instead **hang** with its batcher processes asleep on their
    queues. That is why the probe runs as a separate session whose whole process group gets
    killed on timeout - a plain ``Process.terminate()`` would leave those grandchildren
    behind to sit on the GPU.

    Marked ``expectedFailure`` until this is fixed. When it is fixed, this test starts
    reporting an *unexpected success*: at that point drop the decorator and delete the
    ``set_start_method("fork", force=True)`` hack in ``_runEasyFunctions`` above.
    """

    # A working run of the probe takes ~15 s (spawn + tensorflow import + one SHAP call).
    _PROBE_TIMEOUT = 240

    @unittest.expectedFailure
    def test_interpretation_works_under_a_spawn_default(self):
        """easyInterpretFlat should work regardless of the caller's default start method."""
        chrom, start, end = _abf1Coordinates()
        tmpdir = tempfile.mkdtemp()
        try:
            probeFname = os.path.join(tmpdir, "spawnProbe.py")
            with open(probeFname, "w") as fp:
                fp.write(_SPAWN_PROBE)
            proc = subprocess.Popen(
                [sys.executable, probeFname, _RESIDUAL, _GENOME, chrom, str(start),
                 str(end)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                start_new_session=True)
            try:
                stdout, stderr = proc.communicate(timeout=self._PROBE_TIMEOUT)
            except subprocess.TimeoutExpired:
                stdout, stderr = "", "(timed out)"
            finally:
                # start_new_session makes the child its own process group leader, so this
                # reaps the batcher children too.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            self.assertIn("PROBE_OK", stdout, f"probe failed:\n{stderr[-2000:]}")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestEasyFunctions(unittest.TestCase):
    """One worker process produces everything; each test asserts on part of it."""

    @classmethod
    def setUpClass(cls):
        """Run the worker once and load its npz."""
        cls.tmpdir = tempfile.mkdtemp()
        outFname = os.path.join(cls.tmpdir, "easyResults.npz")
        # Spawn, not fork: a forked child would inherit this process's
        # GLOBAL_TENSORFLOW_LOADED flag if an earlier test module already imported
        # tensorflow, and the easy functions would refuse to run.
        ctx = multiprocessing.get_context("spawn")
        resultQueue = ctx.Queue()
        proc = ctx.Process(target=_runEasyFunctions, args=(outFname, resultQueue))
        proc.start()
        proc.join(_TIMEOUT_SECONDS)
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
            raise AssertionError(
                f"easy-function worker did not finish within {_TIMEOUT_SECONDS}s")
        status, message = resultQueue.get(timeout=5)
        if status != "ok":
            raise AssertionError(f"easy-function worker failed: {message}")
        cls.results = dict(np.load(outFname, allow_pickle=False))

    @classmethod
    def tearDownClass(cls):
        """Delete the worker's scratch directory."""
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_tensorflow_was_not_loaded_during_the_easy_calls(self):
        """The easy functions ran on a clean process, as they require.

        If this is False, every other assertion here is still meaningful but the "safe
        pattern" ordering documented in ``utils`` has silently changed.
        """
        self.assertFalse(bool(self.results["tfLoadedDuringEasyCalls"][0]))

    def test_list_input_gives_one_result_per_sequence_per_head(self):
        """``easyPredict(list)`` -> numSequences x numHeads x (outputLength, numTasks)."""
        numSequences, numHeads = self.results["listNesting"]
        self.assertEqual(numSequences, 3)
        self.assertEqual(numHeads, 1, "these demo models have a single head")
        self.assertEqual(self.results["listProfiles"].shape,
                         (3, _OUTPUT_LENGTH, _NUM_TASKS))

    def test_bare_string_input_strips_the_sequence_dimension(self):
        """``easyPredict(str)`` -> numHeads x (outputLength, numTasks), same numbers.

        The stripped result must be the same prediction as the list form; it is only the
        indexing that changes.
        """
        self.assertEqual(self.results["singleNesting"][0], 1)
        self.assertEqual(self.results["singleProfile"].shape,
                         (_OUTPUT_LENGTH, _NUM_TASKS))
        np.testing.assert_allclose(self.results["singleProfile"],
                                   self.results["listProfiles"][0],
                                   atol=1e-3, rtol=1e-5)

    def test_results_follow_input_order(self):
        """Predictions come back in submission order, not completion order.

        Predicting the reversed list must give the reversed results. The batcher runs
        sequences out of order internally, so this is a real property, not a tautology.
        """
        reversedProfiles = self.results["reversedProfiles"]
        for i in range(3):
            np.testing.assert_allclose(reversedProfiles[2 - i],
                                       self.results["listProfiles"][i],
                                       atol=1e-3, rtol=1e-5,
                                       err_msg=f"sequence {i} came back out of order")
        # And the three sequences really are distinguishable, so the check above has teeth.
        self.assertGreater(np.max(np.abs(self.results["listProfiles"][0]
                                         - self.results["listProfiles"][1])), 0.1)

    def test_over_long_sequence_is_tiled(self):
        """A sequence of length L > inputLength yields a profile of length L - 2*padding.

        With ``L = inputLength + outputLength`` the tiling is exactly two abutting output
        windows, so the result must be the two single-window predictions concatenated. This
        is the documented "4 kb sequence into a 3 kb/1 kb model gives 2 kb of output"
        behavior, which notebooks rely on and nothing else covers.
        """
        tiled = self.results["tiledProfile"]
        expectedLength = _INPUT_LENGTH + _OUTPUT_LENGTH - 2 * _PADDING
        self.assertEqual(tiled.shape, (expectedLength, _NUM_TASKS))
        self.assertEqual(expectedLength, 2 * _OUTPUT_LENGTH)
        parts = self.results["tiledParts"]
        joined = np.concatenate([parts[0], parts[1]], axis=0)
        np.testing.assert_allclose(tiled, joined, atol=1e-3, rtol=1e-5)

    def test_overlapping_tiles_are_averaged(self):
        """Where tiles overlap, the batcher averages them in *profile* space.

        Averaging profiles (reads) is not the same as averaging logits, and the choice
        matters for anyone who tiles a long region: the totals stay in read units. A
        500 bp-longer input puts two windows 500 bp apart, so the middle 500 bp is the mean
        of the two constituent predictions while the flanks come from one window each.
        """
        over = self.results["overlapProfile"]
        expectedLength = _INPUT_LENGTH + _OVERLAP_EXTRA - 2 * _PADDING
        self.assertEqual(over.shape, (expectedLength, _NUM_TASKS))
        left, right = self.results["overlapParts"]
        expected = np.zeros_like(over)
        counts = np.zeros_like(over)
        expected[:_OUTPUT_LENGTH] += left
        counts[:_OUTPUT_LENGTH] += 1
        expected[_OVERLAP_EXTRA:_OVERLAP_EXTRA + _OUTPUT_LENGTH] += right
        counts[_OVERLAP_EXTRA:_OVERLAP_EXTRA + _OUTPUT_LENGTH] += 1
        np.testing.assert_allclose(over, expected / counts, atol=1e-3, rtol=1e-5)
        # The overlap really was averaged, not overwritten by one of the two tiles.
        overlapRegion = slice(_OVERLAP_EXTRA, _OUTPUT_LENGTH)
        self.assertGreater(
            np.max(np.abs(left[overlapRegion] - right[:_OUTPUT_LENGTH - _OVERLAP_EXTRA])),
            1e-4, "the two tiles agree exactly in the overlap, so averaging is untested")

    def test_easy_predict_matches_hand_computed_profile(self):
        """easyPredict == softmax(logits) * exp(logcounts) from a direct model.predict.

        Ties the convenience wrapper to the primitive it is sugar for; a regression in the
        batcher's profile production (wrong head, missing exp, logits returned raw) shows
        up here.
        """
        np.testing.assert_allclose(self.results["listProfiles"],
                                   self.results["directProfiles"],
                                   atol=1e-3, rtol=1e-5)
        self.assertEqual(self.results["directProfileDtype"][0], "float32")

    def test_interpret_flat_hypothetical_shapes(self):
        """keepHypotheticals=True on a list gives profile/counts/sequence, all (N, L, 4).

        Dtypes match what an interpretFlat hdf5 stores: scores as ``IMPORTANCE_T``
        (float16) and the sequence as ``ONEHOT_T`` (uint8).
        """
        np.testing.assert_array_equal(self.results["hypKeys"],
                                      np.array(["counts", "profile", "sequence"]))
        for key in ("hyp_profile", "hyp_counts", "hyp_sequence"):
            self.assertEqual(self.results[key].shape, (2, _INPUT_LENGTH, 4), key)
        self.assertEqual(self.results["hyp_profile"].dtype, IMPORTANCE_T)
        self.assertEqual(self.results["hyp_counts"].dtype, IMPORTANCE_T)
        self.assertEqual(self.results["hyp_sequence"].dtype, ONEHOT_T)

    def test_interpret_flat_returns_the_input_sequence(self):
        """The ``sequence`` entry is the one-hot encoding of the sequence that was passed in.

        This is what makes ``hyp_scores * sequence`` (the standard way to go from
        hypothetical to actual contributions) meaningful, and it catches any mix-up between
        the interpretation pipeline's input ordering and the caller's list.
        """
        from bpreveal.utils import oneHotEncode  # noqa: PLC0415
        for i in range(2):
            expected = oneHotEncode(str(self.results["sequences"][i]))
            np.testing.assert_array_equal(self.results["hyp_sequence"][i], expected,
                                          f"sequence {i} does not match the input")

    def test_interpret_flat_single_string_strips_the_sequence_dimension(self):
        """keepHypotheticals=False on a bare string gives 1-D profile and counts arrays.

        Note the asymmetry in the documented API: collapsing to actual contributions also
        drops the ``sequence`` entry, because it is no longer needed to interpret them.
        """
        np.testing.assert_array_equal(self.results["flatKeys"],
                                      np.array(["counts", "profile"]))
        self.assertEqual(self.results["flat_profile"].shape, (_INPUT_LENGTH,))
        self.assertEqual(self.results["flat_counts"].shape, (_INPUT_LENGTH,))
        self.assertTrue(np.all(np.isfinite(self.results["flat_profile"])))
        self.assertGreater(np.max(np.abs(self.results["flat_profile"])), 0.0)

    def test_contribution_scores_are_enriched_at_the_abf1_motif(self):
        """The biology model puts its profile attribution on the motif, not on background.

        Each window is centered on an Abf1 site - one of the four motifs the manuscript's
        MNase model discovers de novo - so the central 20 bp should carry much more
        contribution than the 3 kb window average. Measured with 20 shuffles: ratios of 5.3
        and 5.5 for these two regions, so the 2.5x threshold has about 2x of headroom
        against DeepSHAP's shuffle-to-shuffle variability.

        This is the only assertion here that would notice attribution becoming *wrong*
        rather than merely mis-shaped.
        """
        actual = np.sum(self.results["hyp_profile"].astype(np.float64)
                        * self.results["hyp_sequence"].astype(np.float64), axis=2)
        center = _INPUT_LENGTH // 2
        for i in range(actual.shape[0]):
            scores = np.abs(actual[i])
            motifMean = np.mean(scores[center - 10:center + 10])
            windowMean = np.mean(scores)
            self.assertGreater(motifMean, 2.5 * windowMean,
                               f"region {self.results['descriptions'][i]}: contribution at "
                               "the Abf1 motif is not clearly above background")


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
