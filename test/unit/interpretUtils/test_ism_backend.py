#!/usr/bin/env python3
"""The ISM (in-silico mutagenesis) backend of the interpretation machinery, against brute force.

Made with an AI tool (Claude Code), 2026-11-12.

``InterpRunner(backend="ism")``, ``_IsmBatcher`` and ``shap.ISMDeepExplainer`` never ran in
the suite before this module. ISM's documented contract (``ISMDeepExplainer`` docstring):
for each position, the shuffler gets the window of ``kmerSize`` bases centred there and returns
replacement windows. The score at that position is ``f(reference) − mean f(mutants)``, placed
on the reference base (the scores "appear to have been multiplied by the one-hot sequence").
It is NaN wherever the shuffler returns nothing.

With a shuffler that returns the three alternative bases, this is classic saturation
mutagenesis. The expected value is computed here directly with the model, independently of the
explainer. Two shufflers must agree with it:

* ``kmerSize = 1``: the window is the base itself;
* ``kmerSize = 3``: the window is the base and its neighbours, and only the centre is
  mutated. This checks that ``pos`` really is the centre of the window the explainer splices
  back in. An off-by-one would mutate a neighbour and give different numbers.

The metric is the counts metric (``interpretFlat.countsMetric``) of the manuscript's yeast
residual model (``demoData/models/joint_0.75_residual.keras``, input 3092). The sequences are
the input windows around two Abf1 sites on chrII (``demoData/abf1.bed``, ``sacCer3.fa``). Only
a 60-bp band around each motif is mutated (the shuffler returns ``[]`` elsewhere), which keeps
the cost to ~720 model evaluations per backend run. Outside the band the scores must be NaN.

Tolerances: atol 2e-3. Measured on teak (RTX 3090 Ti, TF32 on, 2026-11-12): scores reach 0.021,
and the explainer (in its batcher process) and the brute force here agree to 1.9e-5. The input
predictions agree to 1.1e-4. The tolerance allows ~100x that for TF32/backend noise and float16
storage (``IMPORTANCE_T``), while staying a tenth of the largest score.

Not pinned: the docstring says the scores are zero "wherever the input sequence was zero". At
skipped positions all four bases are NaN, because NaN × 0 is NaN (reported to Charles).

Cost: about 40 s on a GPU.

Run with::

    python -m unittest -v interpretUtils.test_ism_backend  # from test/unit
    python -m unittest discover -s test/unit              # whole suite, from repo root
"""
import unittest

import numpy as np
import pysam

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_MODEL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_IN_LEN, _OUT_LEN = 3092, 1000
_PAD = (_IN_LEN - _OUT_LEN) // 2
_NUM_SEQS = 2
_BAND_HALF = 30           # mutate input positions [centre - 30, centre + 30)
_BAND = (_PAD + _OUT_LEN // 2 - _BAND_HALF, _PAD + _OUT_LEN // 2 + _BAND_HALF)
_ATOL = 2e-3
_EYE = np.eye(4, dtype=np.float32)


def _sequences() -> list[str]:
    """Input-length windows centred on the first Abf1 sites on chrII."""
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


def _alternatives(window: np.ndarray, centre: int) -> list[np.ndarray]:
    """The window with its centre base replaced by each of the other three bases."""
    ref = int(np.argmax(window[centre]))
    out = []
    for base in range(4):
        if base != ref:
            mutant = np.array(window, copy=True)
            mutant[centre] = _EYE[base]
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


class TestIsmBackend(unittest.TestCase):
    """ISM scores equal brute-force saturation mutagenesis of the counts metric."""

    @classmethod
    def setUpClass(cls):
        """Run the ISM backend twice (kmerSize 1 and 3), then brute force in this process."""
        # The InterpRunner must start its batchers before tensorflow is loaded here.
        from bpreveal import interpretFlat, utils   # noqa: PLC0415
        from bpreveal.internal import interpretUtils   # noqa: PLC0415
        cls.seqs = _sequences()
        cls.results = {}
        for kmerSize in (1, 3):
            generator = interpretUtils.ListGenerator(cls.seqs)
            saver = interpretUtils.FlatListSaver(generator.numSamples, generator.inputLength)
            runner = interpretUtils.InterpRunner(
                modelFname=_MODEL, metrics=[interpretFlat.countsMetric(1, 0)], batchSize=32,
                generator=generator, savers=[saver], numShuffles=0, kmerSize=kmerSize,
                numThreads=1, backend="ism", shuffler=_shuffler(kmerSize))
            runner.run()
            cls.results[kmerSize] = (np.array(saver.shap, dtype=np.float64),
                                     np.array(saver.inputPredictions, dtype=np.float64),
                                     np.array(saver.seq))
        # Brute force with the model itself.
        utils.setMemoryGrowth()
        model = utils.loadModel(_MODEL)
        cls.oneHot = np.array([utils.oneHotEncode(s) for s in cls.seqs], dtype=np.float32)
        cls.reference = np.array(model.predict(cls.oneHot, verbose=0)[1]).ravel()
        cls.expected = np.full((_NUM_SEQS, _IN_LEN), np.nan)
        for i, seq in enumerate(cls.oneHot):
            mutants = []
            for pos in range(*_BAND):
                for alt in _alternatives(seq[pos:pos + 1], 0):
                    mutant = np.array(seq, copy=True)
                    mutant[pos] = alt[0]
                    mutants.append(mutant)
            logcounts = np.array(model.predict(np.array(mutants), batch_size=64,
                                               verbose=0)[1]).ravel()
            cls.expected[i, _BAND[0]:_BAND[1]] = \
                cls.reference[i] - logcounts.reshape(-1, 3).mean(axis=1)

    def test_input_predictions_are_the_reference_metric(self):
        """The saved input prediction is f(reference) for every sequence."""
        for kmerSize, (_, preds, _) in self.results.items():
            with self.subTest(kmerSize=kmerSize):
                np.testing.assert_allclose(preds, self.reference, atol=2e-2, rtol=1e-3)

    def test_scores_sit_on_the_reference_base_only(self):
        """Inside the band, only the reference base carries a score (others are exactly 0)."""
        for kmerSize, (scores, _, seq) in self.results.items():
            band = scores[:, _BAND[0]:_BAND[1], :]
            mask = seq[:, _BAND[0]:_BAND[1], :] == 1
            with self.subTest(kmerSize=kmerSize):
                self.assertTrue(np.all(np.isfinite(band)))
                np.testing.assert_array_equal(band[~mask], 0)

    def test_scores_are_saturation_mutagenesis(self):
        """f(ref) − mean over the 3 single-base mutants, for both window widths."""
        for kmerSize, (scores, _, _) in self.results.items():
            perBase = np.sum(scores[:, _BAND[0]:_BAND[1], :], axis=2)
            with self.subTest(kmerSize=kmerSize):
                np.testing.assert_allclose(perBase, self.expected[:, _BAND[0]:_BAND[1]],
                                           atol=_ATOL)
                # Not vacuous: some positions matter (measured max 0.021).
                self.assertGreater(np.max(np.abs(perBase)), 2.5 * _ATOL)

    def test_unexplained_positions_are_nan(self):
        """Where the shuffler returns nothing, the score is NaN (documented)."""
        for kmerSize, (scores, _, _) in self.results.items():
            outside = np.concatenate([scores[:, :_BAND[0], :], scores[:, _BAND[1]:, :]], axis=1)
            with self.subTest(kmerSize=kmerSize):
                self.assertTrue(np.all(np.isnan(np.sum(outside, axis=2))))


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
