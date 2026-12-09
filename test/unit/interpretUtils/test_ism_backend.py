#!/usr/bin/env python3
"""The ISM (in-silico mutagenesis) backend of the interpretation machinery, against brute force.

Made with an AI tool (Claude Code), 2026-11-12.

``InterpRunner(backend="ism")``, ``_IsmBatcher`` and ``shap.ISMDeepExplainer`` never ran in
the suite before this module. ISM's documented contract (``ISMDeepExplainer`` docstring):
for each position, the shuffler gets the window of ``kmerSize`` bases centered there and
returns replacement windows. The score at that position is ``f(reference) − mean f(mutants)``,
placed on the reference base (the scores "appear to have been multiplied by the one-hot
sequence"). It is NaN wherever the shuffler returns nothing.

With a shuffler that returns the three alternative bases, this is classic saturation
mutagenesis. The expected value is computed here directly with the model, independently of the
explainer. Two shufflers must agree with it:

* ``kmerSize = 1``: the window is the base itself;
* ``kmerSize = 3``: the window is the base and its neighbors, and only the center is
  mutated. This checks that ``pos`` really is the center of the window the explainer splices
  back in. An off-by-one would mutate a neighbor and give different numbers.

Both model formats run, because ``utils.loadModel`` gives the batcher a different Keras for
each (subtest ``model=``):

* ``keras3``: the manuscript's yeast residual model
  (``demoData/models/joint_0.75_residual.keras``), loaded with Keras 3. Its ``model.input``
  is a one-element list.
* ``tf_keras``: the old-format yeast MNase residual model
  (``demoData/models/yeast_mnase_residual.model``), loaded with ``tf_keras``
  (``model.useOldKeras``). Its ``model.input`` is a bare tensor.

Both have input 3092, output 1000 and one head, whose counts metric
(``interpretFlat.countsMetric(1, 0)``) is the metric here. The sequences are the input windows
around two Abf1 sites on chrII (``demoData/abf1.bed``, ``sacCer3.fa``). Only a 60-bp band
around each motif is mutated (the shuffler returns ``[]`` elsewhere), which keeps the cost to
~720 model evaluations per backend run. Outside the band the scores must be NaN.

Tolerances: atol 2e-3. Measured on teak (RTX 3090 Ti, TF32 on, Python 3.14, 2026-12-08): the
scores reach 0.021 (``keras3``) and 0.12 (``tf_keras``). For both models the explainer (in
its batcher process) and the brute force here agree to 1.2e-4, and the input predictions to
1.6e-4. The tolerance allows ~15x that for TF32/backend noise and float16 storage
(``IMPORTANCE_T``), while staying a tenth of the largest ``keras3`` score.

The batchers' stderr is captured (file descriptor 2, which forked children inherit), per
model, and checked for Keras's input-structure warning, then passed on to the real stderr.

Not pinned: the docstring says the scores are zero "wherever the input sequence was zero". At
skipped positions all four bases are NaN, because NaN × 0 is NaN (reported to Charles).

Cost: about 25 s on a GPU.

Run with::

    python -m unittest -v interpretUtils.test_ism_backend  # from test/unit
    python -m unittest discover -s test/unit              # whole suite, from repo root
"""
import contextlib
import os
import sys
import tempfile
import typing
import unittest
from collections.abc import Generator

import numpy as np
import pysam

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
# Subtest name -> model file. Both: input 3092, output 1000, one head (output 1 = logcounts).
_MODELS = {"keras3": suiteSetup.demoDataPath("models", "joint_0.75_residual.keras"),
           "tf_keras": suiteSetup.demoDataPath("models", "yeast_mnase_residual.model")}
_KMER_SIZES = (1, 3)
_IN_LEN, _OUT_LEN = 3092, 1000
_PAD = (_IN_LEN - _OUT_LEN) // 2
_NUM_SEQS = 2
_BAND_HALF = 30           # mutate input positions [center - 30, center + 30)
_BAND = (_PAD + _OUT_LEN // 2 - _BAND_HALF, _PAD + _OUT_LEN // 2 + _BAND_HALF)
_ATOL = 2e-3
_EYE = np.eye(4, dtype=np.float32)
# Keras 3.16's warning when a model gets inputs in another structure than it was built with.
_STRUCTURE_WARNING = "doesn't match the expected structure"


def _sequences() -> list[str]:
    """Input-length windows centered on the first Abf1 sites on chrII."""
    seqs = []
    with pysam.FastaFile(_GENOME) as genome, open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            if chrom != "chrII":
                continue
            inStart = (int(start) + int(end)) // 2 - _OUT_LEN // 2 - _PAD
            if inStart <= 0:
                continue
            seqs.append(genome.fetch(chrom, inStart, inStart + _IN_LEN).upper())
            if len(seqs) == _NUM_SEQS:
                return seqs
    raise RuntimeError("not enough Abf1 sites")


def _alternatives(window: np.ndarray, center: int) -> list[np.ndarray]:
    """The window with its center base replaced by each of the other three bases."""
    ref = int(np.argmax(window[center]))
    out = []
    for base in range(4):
        if base != ref:
            mutant = np.array(window, copy=True)
            mutant[center] = _EYE[base]
            out.append(mutant)
    return out


def _shuffler(kmerSize: int):
    """A saturation-mutagenesis shuffler for windows of width ``kmerSize`` (odd)."""
    def shuffle(window: np.ndarray, pos: int) -> list[np.ndarray]:
        assert window.shape == (kmerSize, 4), window.shape
        if not _BAND[0] <= pos < _BAND[1]:
            return []
        return _alternatives(window, kmerSize // 2)
    return shuffle


@contextlib.contextmanager
def _fd2To(fp: typing.BinaryIO) -> Generator[None]:
    """Point file descriptor 2 at ``fp`` while the block runs.

    Processes forked inside the block, such as the ISM batchers, inherit it, so whatever they
    write to stderr lands in ``fp``.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    os.dup2(fp.fileno(), 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)


def _runIsm(modelFname: str, seqs: list[str],
            kmerSize: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the ISM backend on ``seqs`` with the counts metric of ``modelFname``.

    Must run before tensorflow is loaded in this process: the InterpRunner refuses to start
    its batchers after that.

    :return: The scores, shape (numSeqs, 3092, 4); the input predictions (logcounts), shape
        (numSeqs,); the one-hot sequences, shape (numSeqs, 3092, 4).
    """
    from bpreveal import interpretFlat   # noqa: PLC0415
    from bpreveal.internal import interpretUtils   # noqa: PLC0415
    generator = interpretUtils.ListGenerator(seqs)
    saver = interpretUtils.FlatListSaver(generator.numSamples, generator.inputLength)
    runner = interpretUtils.InterpRunner(
        modelFname=modelFname, metrics=[interpretFlat.countsMetric(1, 0)], batchSize=32,
        generator=generator, savers=[saver], numShuffles=0, kmerSize=kmerSize,
        numThreads=1, backend="ism", shuffler=_shuffler(kmerSize))
    runner.run()
    return (np.array(saver.shap, dtype=np.float64),
            np.array(saver.inputPredictions, dtype=np.float64), np.array(saver.seq))


def _bruteForce(model: typing.Any, oneHot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Saturation mutagenesis of the counts metric, computed directly with ``model``.

    :param model: A model from ``utils.loadModel`` (Keras 3 or tf_keras); output 1 is the
        logcounts.
    :param oneHot: The sequences, shape (numSeqs, 3092, 4), float32.
    :return: The reference logcounts, shape (numSeqs,), and the expected scores, shape
        (numSeqs, 3092): f(reference) − mean over the three single-base mutants inside the
        band, NaN outside it.
    """
    reference = np.array(model.predict(oneHot, verbose=0)[1]).ravel()
    expected = np.full(oneHot.shape[:2], np.nan)
    for i, seq in enumerate(oneHot):
        mutants = []
        for pos in range(*_BAND):
            for alt in _alternatives(seq[pos:pos + 1], 0):
                mutant = np.array(seq, copy=True)
                mutant[pos] = alt[0]
                mutants.append(mutant)
        logcounts = np.array(model.predict(np.array(mutants), batch_size=64,
                                           verbose=0)[1]).ravel()
        expected[i, _BAND[0]:_BAND[1]] = reference[i] - logcounts.reshape(-1, 3).mean(axis=1)
    return reference, expected


class TestIsmBackend(unittest.TestCase):
    """ISM scores equal brute-force saturation mutagenesis of the counts metric."""

    @classmethod
    def setUpClass(cls):
        """Run the ISM backend for each model and kmerSize, then brute force in this process."""
        cls.seqs = _sequences()
        cls.results = {}        # (model name, kmerSize) -> _runIsm's three arrays
        cls.batcherStderr = {}  # model name -> what its batchers wrote to stderr
        # Every InterpRunner first: they refuse to start once tensorflow is loaded here.
        for name, modelFname in _MODELS.items():
            with tempfile.TemporaryFile() as errFile:
                with _fd2To(errFile):
                    for kmerSize in _KMER_SIZES:
                        cls.results[name, kmerSize] = _runIsm(modelFname, cls.seqs, kmerSize)
                errFile.seek(0)
                cls.batcherStderr[name] = errFile.read().decode(errors="replace")
            # Pass it on to the real stderr, where it would have gone (not unittest's -b buffer).
            sys.__stderr__.write(cls.batcherStderr[name])
            sys.__stderr__.flush()
        from bpreveal import utils   # noqa: PLC0415
        utils.setMemoryGrowth()
        oneHot = np.array([utils.oneHotEncode(s) for s in cls.seqs], dtype=np.float32)
        cls.reference = {}      # model name -> f(reference), shape (numSeqs,)
        cls.expected = {}       # model name -> brute-force scores, shape (numSeqs, 3092)
        for name, modelFname in _MODELS.items():
            cls.reference[name], cls.expected[name] = _bruteForce(utils.loadModel(modelFname),
                                                                  oneHot)

    def test_batchers_call_the_model_with_its_input_structure(self):
        """No Keras input-structure warning from either model's batchers.

        Keras 3.16 warns when a model whose inputs are a one-element list (as the ``keras3``
        model's are) is called with a bare array, which is what
        ``ISMDeepExplainer.runSample`` passes. The explainer's model must take the bare input
        tensor instead. The ``tf_keras`` model's input is a bare tensor already.
        """
        for name, stderr in self.batcherStderr.items():
            count = stderr.count(_STRUCTURE_WARNING)
            with self.subTest(model=name):
                self.assertEqual(count, 0, f"{count} Keras input-structure warnings in the "
                                           f"{name} batchers' stderr (printed before the "
                                           "test results)")

    def test_input_predictions_are_the_reference_metric(self):
        """The saved input prediction is f(reference) for every sequence."""
        for (name, kmerSize), (_, preds, _) in self.results.items():
            with self.subTest(model=name, kmerSize=kmerSize):
                np.testing.assert_allclose(preds, self.reference[name], atol=2e-2, rtol=1e-3)

    def test_scores_sit_on_the_reference_base_only(self):
        """Inside the band, only the reference base carries a score (others are exactly 0)."""
        for (name, kmerSize), (scores, _, seq) in self.results.items():
            band = scores[:, _BAND[0]:_BAND[1], :]
            mask = seq[:, _BAND[0]:_BAND[1], :] == 1
            with self.subTest(model=name, kmerSize=kmerSize):
                self.assertTrue(np.all(np.isfinite(band)))
                np.testing.assert_array_equal(band[~mask], 0)

    def test_scores_are_saturation_mutagenesis(self):
        """f(ref) − mean over the 3 single-base mutants, for both window widths."""
        for (name, kmerSize), (scores, _, _) in self.results.items():
            perBase = np.sum(scores[:, _BAND[0]:_BAND[1], :], axis=2)
            with self.subTest(model=name, kmerSize=kmerSize):
                np.testing.assert_allclose(perBase,
                                           self.expected[name][:, _BAND[0]:_BAND[1]],
                                           atol=_ATOL)
                # Not vacuous: some positions matter (measured max 0.021 for keras3, 0.12
                # for tf_keras).
                self.assertGreater(np.max(np.abs(perBase)), 2.5 * _ATOL)

    def test_unexplained_positions_are_nan(self):
        """Where the shuffler returns nothing, the score is NaN (documented)."""
        for (name, kmerSize), (scores, _, _) in self.results.items():
            outside = np.concatenate([scores[:, :_BAND[0], :], scores[:, _BAND[1]:, :]], axis=1)
            with self.subTest(model=name, kmerSize=kmerSize):
                self.assertTrue(np.all(np.isnan(np.sum(outside, axis=2))))


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
