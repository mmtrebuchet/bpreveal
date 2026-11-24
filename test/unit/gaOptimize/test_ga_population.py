#!/usr/bin/env python3
"""Workflow test of the GA's Population machinery with a real model and predictor.

Made with an AI tool (Claude Code), 2026-11-12.

``test_gaoptimize.py`` covers ``Organism`` (corruptor placement, mixing, mutation) in pure
Python. ``Population.runCalculation``, ``nextGeneration`` and the selection operators had
never run. Here a small GA runs for real: SNPs only, three per organism, at least 6 bp apart,
inside the central 200 bp of the output window around an Abf1 site on chrII. The fitness is the
predicted (natural-log) total counts of the manuscript's yeast residual model, through a
``utils.BatchPredictor``. The checks:

* every organism's corruptors come from the allowed candidate list, are sorted, satisfy
  ``checkCorruptors`` and number exactly ``numCorruptors``;
* ``getSequence`` equals the initial sequence with those SNPs written in by hand (the
  inserted/deleted cases are ``test_gaoptimize``'s job);
* the profile stored on each organism is the model's own prediction for that hand-built
  sequence, and its score is the fitness of that profile. This catches any mix-up between
  predictor labels and organisms in ``runCalculation``.
* the population is sorted by ascending score after ``runCalculation``;
* with elitism (4 surviving parents), the best score never drops between generations
  (up to TF32-scale noise, since survivors are re-predicted in different batches);
* the GA beats the wild type, and improves on its own random first generation. Measured on teak,
  2026-11-12: wild type 10.227; best of generation 0 10.246; best after 8 generations
  10.268 (corruptors (1493, G), (1523, C), (1583, A)).

Not exercised, because it is a known bug reported to Charles: ``numSurvivingParents=0`` makes
``nextGeneration`` keep the whole population (``organisms[-0:]``), so the GA never changes.

Fixtures: ``demoData/models/joint_0.75_residual.keras`` (input 3092, output 1000, 1 head x 2
tasks), ``demoData/sacCer3.fa``, ``demoData/abf1.bed``. ``random`` is seeded, so the run is
reproducible apart from GPU arithmetic.
Cost: about 30 s on a GPU (9 generations x 40 organisms).

Run with::

    python -m unittest -v gaOptimize.test_ga_population  # from test/unit
    python -m unittest discover -s test/unit            # whole suite, from repo root
"""
import random
import unittest

import numpy as np
import pysam

from bpreveal import gaOptimize

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_MODEL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_IN_LEN, _OUT_LEN = 3092, 1000
_PAD = (_IN_LEN - _OUT_LEN) // 2
_BAND = (_PAD + 400, _PAD + 600)     # central 200 bp of the output window
_POP_SIZE, _NUM_CORRUPTORS, _SURVIVORS, _GENERATIONS = 40, 3, 4, 8
_MIN_GAP = 6
_SCORE_NOISE = 1e-2                  # logcounts ~10; TF32 relative noise ~3e-4


def _fitness(preds: list, corruptors: list) -> float:
    """Predicted logcounts of the only head (preds = [logits, logcounts])."""
    del corruptors
    return float(np.ravel(preds[1])[0])


def _checkCorruptors(corruptors: list) -> bool:
    """No two corruptors closer than _MIN_GAP bases."""
    return all(b[0] - a[0] >= _MIN_GAP for a, b in zip(corruptors, corruptors[1:]))


def _applySnps(sequence: str, corruptors: list) -> str:
    """Hand-apply SNP corruptors to the first input-length bases of ``sequence``."""
    seq = list(sequence[:_IN_LEN])
    for pos, letter in corruptors:
        seq[pos] = letter
    return "".join(seq)


class TestGaPopulation(unittest.TestCase):
    """A real, small GA run: invariants of every organism and of the run as a whole."""

    @classmethod
    def setUpClass(cls):
        """Run the GA, recording the best score after every runCalculation."""
        from bpreveal import utils   # noqa: PLC0415
        utils.setMemoryGrowth()
        with open(_ABF1, "r") as fp:
            site = next(line.split("\t") for line in fp if line.startswith("chrII\t"))
        inStart = (int(site[1]) + int(site[2])) // 2 - _OUT_LEN // 2 - _PAD
        with pysam.FastaFile(_GENOME) as genome:
            cls.sequence = genome.fetch("chrII", inStart, inStart + _IN_LEN + 20).upper()
        cls.candidates = gaOptimize.getCandidateCorruptorList(
            cls.sequence, [_BAND], allowDeletion=False, allowInsertion=False)
        cls.allowed = dict(cls.candidates)
        cls.model = utils.loadModel(_MODEL)
        predictor = utils.BatchPredictor(_MODEL, 64)
        random.seed(20261112)
        cls.population = gaOptimize.Population(
            cls.sequence, _IN_LEN, _POP_SIZE, _NUM_CORRUPTORS, cls.candidates,
            _checkCorruptors, _fitness, _SURVIVORS, predictor, useLegacyLogic=False)
        cls.population.runCalculation()
        cls.bestScores = [cls.population.organisms[-1].score]
        for _ in range(_GENERATIONS):
            cls.population.nextGeneration()
            cls.population.runCalculation()
            cls.bestScores.append(cls.population.organisms[-1].score)
        wildType = cls.model.predict(np.array([utils.oneHotEncode(cls.sequence[:_IN_LEN])]),
                                     verbose=0)
        cls.wildTypeScore = _fitness([np.array(x)[0] for x in wildType], [])
        cls.handBuilt = [_applySnps(cls.sequence, o.corruptors)
                         for o in cls.population.organisms]
        cls.handPreds = cls.model.predict(
            np.array([utils.oneHotEncode(s) for s in cls.handBuilt]), verbose=0)

    def test_candidates_are_the_snps_in_the_band(self):
        """getCandidateCorruptorList (SNPs only) offers exactly the three other bases at every
        band position."""
        self.assertEqual([p for p, _ in self.candidates], list(range(*_BAND)))
        for pos, letters in self.candidates:
            with self.subTest(pos=pos):
                self.assertEqual(sorted(letters), sorted(set("ACGT") - {self.sequence[pos]}))

    def test_every_organism_obeys_the_corruptor_rules(self):
        """Allowed letters at allowed positions, sorted, spaced, exactly numCorruptors."""
        for i, organism in enumerate(self.population.organisms):
            corruptors = list(organism.corruptors)
            with self.subTest(organism=i, corruptors=corruptors):
                self.assertEqual(len(corruptors), _NUM_CORRUPTORS)
                self.assertEqual(corruptors, sorted(corruptors))
                self.assertTrue(_checkCorruptors(corruptors))
                for pos, letter in corruptors:
                    self.assertIn(letter, self.allowed[pos])

    def test_get_sequence_applies_the_snps(self):
        """getSequence == the initial sequence with the SNPs written in by hand."""
        for organism, expected in zip(self.population.organisms, self.handBuilt):
            with self.subTest(corruptors=organism.corruptors):
                self.assertEqual(organism.getSequence(self.sequence, _IN_LEN), expected)

    def test_stored_profiles_are_the_models_predictions(self):
        """Each organism's stored logits/logcounts are the model's prediction for its own
        sequence, and its score is the fitness of that prediction."""
        logits, logcounts = (np.array(x) for x in self.handPreds)
        for i, organism in enumerate(self.population.organisms):
            with self.subTest(organism=i):
                np.testing.assert_allclose(organism.profile[0], logits[i],
                                           atol=2e-2, rtol=1e-3)
                np.testing.assert_allclose(np.ravel(organism.profile[1]), logcounts[i],
                                           atol=2e-2, rtol=1e-3)
                self.assertAlmostEqual(organism.score, _fitness(organism.profile, []), places=6)

    def test_population_is_sorted_by_ascending_score(self):
        """After runCalculation the best organism is last."""
        scores = [o.score for o in self.population.organisms]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(len(scores), _POP_SIZE)

    def test_best_score_never_drops_with_elitism(self):
        """Surviving parents carry the best organism forward."""
        for gen in range(1, len(self.bestScores)):
            with self.subTest(generation=gen):
                self.assertGreaterEqual(self.bestScores[gen],
                                        self.bestScores[gen - 1] - _SCORE_NOISE)

    def test_ga_beats_the_wild_type(self):
        """Three SNPs chosen by the GA raise predicted logcounts above the wild type's
        (measured +0.041)."""
        self.assertGreater(self.bestScores[-1], self.wildTypeScore + 0.01,
                           f"best {self.bestScores}, wild type {self.wildTypeScore}")

    def test_ga_improves_on_its_first_generation(self):
        """Selection, mixing and mutation do better than the random first generation
        (measured +0.022 over 8 generations)."""
        self.assertGreater(self.bestScores[-1], self.bestScores[0] + 0.005,
                           f"best per generation {self.bestScores}")


load_tests = suiteSetup.subprocessLoadTests(tags={"gpu", "slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
