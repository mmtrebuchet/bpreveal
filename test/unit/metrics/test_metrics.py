#!/usr/bin/env python3
"""Workflow tests for the metrics CLI (bin/metrics), checked against an independent computation.

Made with an AI tool (Claude Code), 2026-11-12.

``bin/metrics --reference R --predicted P --regions B`` reports, over the regions in B, the
0/25/50/75/100% quantiles of four per-region profile metrics, plus two correlations of the
per-region total counts. Every number is checked here against a computation written
independently of BPReveal (and of the scipy routines it calls):

* ``mnll``: the multinomial log-*likelihood* (not the negative, not divided by the number of
  reads) of the reference counts ``x`` under the predicted profile ``p = y / sum(y)``:
  ``lgamma(N + 1) - sum(lgamma(x + 1)) + sum(x * log(p))``, ``N = sum(x)``.
* ``jsd``: the Jensen-Shannon *distance* (square root of the divergence) with natural logs, so
  it lies in ``[0, sqrt(ln 2)]``. The module docstring says "distance" but not the log base.
* ``pearsonr``/``spearmanr``: correlation of the raw per-base values (Spearman as the Pearson
  correlation of average ranks), via numpy.
* ``Counts pearson``/``Counts spearman``: the same two correlations across regions of the
  per-region totals (not log counts).

Fixtures: reference ``demoData/data/mnase_3.bw`` (real yeast MNase 3'-end counts; integer,
NaN-free, non-negative). Predictions are bigwigs written in ``setUpClass`` over chrI-chrIII:

* ``good``: the reference smoothed with a 15-bp boxcar, plus a pseudocount of 0.05 (strictly
  positive, so every metric is finite) - a stand-in for a decent model;
* ``shifted``: ``demoData/data/mnase_5.bw`` (the other end of the same fragments) treated the
  same way - a stand-in for a worse model;
* ``negated``: ``-good``, for ``--apply-abs``;
* ``holed``: ``good`` with zeros over the first region, for the NaN / ``--skip-zeroes`` path.

Regions: the 69 Abf1 sites on chrI-chrIII (``demoData/abf1.bed``) as 300-bp windows around
their centers. Where one region's raw value is wanted, the bed holds that region five times,
so every quantile is that region's value.

Runtime: about 10 s on CPU (four 1.36-Mb bigwigs written, then twelve ``metrics`` runs).

Run with::

    python -m unittest -v metrics.test_metrics  # from test/unit
    python -m unittest discover -s test/unit    # whole suite, from repo root
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyBigWig
import scipy.special
import scipy.stats

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_REFERENCE = suiteSetup.demoDataPath("data", "mnase_3.bw")
_OTHER_END = suiteSetup.demoDataPath("data", "mnase_5.bw")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")

_CHROMS = ["chrI", "chrII", "chrIII"]
_REGION_WIDTH = 300
_BOXCAR = 15
_PSEUDOCOUNT = 0.05
_QUANTILES = [0.0, 0.25, 0.5, 0.75, 1.0]
_PROFILE_METRICS = ["mnll", "jsd", "pearsonr", "spearmanr"]
_TOOL_TIMEOUT = 300
# The tool and this file both work in float64 on the same inputs; only summation order and
# the lgamma implementation differ.
_RTOL = 1e-8

Region = tuple[str, int, int]


def _readRegions() -> list[Region]:
    """300-bp windows centered on the Abf1 sites on chrI-chrIII, in file order."""
    regions = []
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            if chrom in _CHROMS:
                lo = (int(start) + int(end)) // 2 - _REGION_WIDTH // 2
                regions.append((chrom, lo, lo + _REGION_WIDTH))
    return regions


def _writeBigwig(fname: str, chromSizes: dict[str, int],
                 tracks: dict[str, np.ndarray]) -> None:
    """Write one value per base for each chromosome in ``tracks`` (all of them in the header)."""
    bw = pyBigWig.open(fname, "w")
    bw.addHeader([(c, chromSizes[c]) for c in _CHROMS])
    for c in _CHROMS:
        bw.addEntries(c, 0, values=tracks[c].astype(np.float64).tolist(), span=1, step=1)
    bw.close()


def _smoothed(raw: np.ndarray) -> np.ndarray:
    """Boxcar-smoothed copy of a track plus the pseudocount (strictly positive)."""
    return np.convolve(raw, np.ones(_BOXCAR) / _BOXCAR, mode="same") + _PSEUDOCOUNT


def _independentMetrics(referenceFname: str, predictedFname: str, regions: list[Region],
                        applyAbs: bool = False) -> dict[str, np.ndarray]:
    """Per-region metrics computed from first principles (see the module docstring).

    :return: ``{"mnll", "jsd", "pearsonr", "spearmanr", "refCounts", "predCounts"}`` -> one
        float per region; NaN everywhere for a region where either track sums to <= 0.
    """
    keys = _PROFILE_METRICS + ["refCounts", "predCounts"]
    out = {k: np.full(len(regions), np.nan) for k in keys}
    ref = pyBigWig.open(referenceFname)
    pred = pyBigWig.open(predictedFname)
    try:
        for i, (chrom, start, end) in enumerate(regions):
            x = np.nan_to_num(np.array(ref.values(chrom, start, end)))
            y = np.nan_to_num(np.array(pred.values(chrom, start, end)))
            if applyAbs:
                x, y = np.abs(x), np.abs(y)
            if x.sum() <= 0 or y.sum() <= 0:
                continue
            n = x.sum()
            p = y / y.sum()
            q = x / n
            mid = (p + q) / 2
            jsDivergence = 0.5 * float(np.sum(scipy.special.rel_entr(q, mid))) + \
                0.5 * float(np.sum(scipy.special.rel_entr(p, mid)))
            out["mnll"][i] = (math.lgamma(n + 1) - sum(math.lgamma(v + 1) for v in x)
                              + float(np.sum(scipy.special.xlogy(x, p))))
            out["jsd"][i] = math.sqrt(jsDivergence)
            out["pearsonr"][i] = np.corrcoef(x, y)[0, 1]
            out["spearmanr"][i] = np.corrcoef(scipy.stats.rankdata(x),
                                              scipy.stats.rankdata(y))[0, 1]
            out["refCounts"][i] = n
            out["predCounts"][i] = y.sum()
    finally:
        ref.close()
        pred.close()
    return out


def _countsCorrelations(metrics: dict[str, np.ndarray]) -> tuple[float, float]:
    """(Pearson, Spearman) of per-region totals over the regions where both are finite."""
    ok = np.isfinite(metrics["refCounts"]) & np.isfinite(metrics["predCounts"])
    a, b = metrics["refCounts"][ok], metrics["predCounts"][ok]
    return (float(np.corrcoef(a, b)[0, 1]),
            float(np.corrcoef(scipy.stats.rankdata(a), scipy.stats.rankdata(b))[0, 1]))


class TestMetricsCli(unittest.TestCase):
    """bin/metrics on real MNase data, compared with ``_independentMetrics``."""

    workDir: str
    regions: list[Region]
    preds: dict[str, str]
    regionsBed: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.workDir = tempfile.mkdtemp(prefix="test_metrics_")
        cls.regions = _readRegions()
        cls.regionsBed = cls.writeBed("regions.bed", cls.regions)
        ref = pyBigWig.open(_REFERENCE)
        other = pyBigWig.open(_OTHER_END)
        sizes = ref.chroms()
        good, shifted = {}, {}
        for c in _CHROMS:
            good[c] = _smoothed(np.nan_to_num(np.array(ref.values(c, 0, sizes[c]))))
            shifted[c] = _smoothed(np.nan_to_num(np.array(other.values(c, 0, sizes[c]))))
        ref.close()
        other.close()
        holed = {c: v.copy() for c, v in good.items()}
        hc, hs, he = cls.regions[0]
        holed[hc][hs:he] = 0.0
        cls.preds = {}
        for name, tracks in (("good", good), ("shifted", shifted), ("holed", holed),
                             ("negated", {c: -v for c, v in good.items()})):
            cls.preds[name] = os.path.join(cls.workDir, f"{name}.bw")
            _writeBigwig(cls.preds[name], sizes, tracks)

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.workDir, ignore_errors=True)

    @classmethod
    def writeBed(cls, name: str, regions: list[Region]) -> str:
        """Write a bed3 file of regions into the scratch directory; return its path."""
        fname = os.path.join(cls.workDir, name)
        with open(fname, "w") as fp:
            fp.writelines(f"{c}\t{s}\t{e}\n" for c, s, e in regions)
        return fname

    def runMetrics(self, predicted: str, regionsBed: str | None = None,
                   extra: list[str] | None = None, jsonOutput: bool = True) -> dict | str:
        """Run bin/metrics; return the parsed json (``jsonOutput``) or the stdout text."""
        args = [sys.executable, os.path.join(_BIN, "metrics"), "--reference", _REFERENCE,
                "--predicted", predicted, "--regions", regionsBed or self.regionsBed]
        args += extra or []
        outFname = None
        if jsonOutput:
            fd, outFname = tempfile.mkstemp(suffix=".json", dir=self.workDir)
            os.close(fd)
            args += ["--json-output", "--output-file", outFname]
        proc = subprocess.run(args, capture_output=True, text=True, check=False,
                              timeout=_TOOL_TIMEOUT)
        if proc.returncode != 0:
            raise AssertionError(f"metrics exited {proc.returncode}\n{proc.stderr[-3000:]}")
        if not jsonOutput:
            return proc.stdout
        with open(outFname, "r") as fp:
            return json.load(fp)

    def assertMatches(self, got: dict, expected: dict[str, np.ndarray]) -> None:
        """Tool json == quantiles and counts correlations of the independent metrics."""
        for name in _PROFILE_METRICS:
            with self.subTest(metric=name):
                self.assertEqual(got[name]["quantile-cutoffs"], _QUANTILES)
                vals = expected[name][np.isfinite(expected[name])]
                np.testing.assert_allclose(got[name]["quantiles"],
                                           np.quantile(vals, _QUANTILES), rtol=_RTOL)
        pearson, spearman = _countsCorrelations(expected)
        self.assertAlmostEqual(got["counts-pearson"], pearson, places=10)
        self.assertAlmostEqual(got["counts-spearman"], spearman, places=10)

    def test_json_matches_independent_computation(self) -> None:
        """All six metrics and the file names in --json-output (3 worker threads)."""
        got = self.runMetrics(self.preds["good"], extra=["--threads", "3"])
        self.assertEqual((got["reference"], got["predicted"], got["regions"]),
                         (_REFERENCE, self.preds["good"], self.regionsBed))
        self.assertMatches(got, _independentMetrics(_REFERENCE, self.preds["good"],
                                                    self.regions))

    def test_thread_count_does_not_change_results(self) -> None:
        """1 and 4 workers give the same numbers (results are re-ordered by region)."""
        one = self.runMetrics(self.preds["good"], extra=["--threads", "1"])
        four = self.runMetrics(self.preds["good"], extra=["--threads", "4"])
        for name in _PROFILE_METRICS:
            np.testing.assert_allclose(one[name]["quantiles"], four[name]["quantiles"],
                                       rtol=1e-12)
        self.assertAlmostEqual(one["counts-pearson"], four["counts-pearson"], places=12)

    def test_single_region_definitions(self) -> None:
        """jsd is the distance in nats, mnll the unnormalized log-likelihood, for one region.

        The bed holds the second region five times, so every quantile is that region's value.
        The alternatives a reader might assume are checked to be really different numbers.
        """
        region = self.regions[1]
        bed = self.writeBed("oneRegion.bed", [region] * 5)
        got = self.runMetrics(self.preds["good"], regionsBed=bed)
        exp = _independentMetrics(_REFERENCE, self.preds["good"], [region])
        for name in _PROFILE_METRICS:
            np.testing.assert_allclose(got[name]["quantiles"], [exp[name][0]] * 5, rtol=_RTOL)
        jsd = got["jsd"]["quantiles"][0]
        self.assertLess(jsd, math.sqrt(math.log(2)))
        self.assertGreater(abs(jsd - jsd ** 2), 0.01)                  # not the divergence
        self.assertGreater(abs(jsd - jsd / math.sqrt(math.log(2))), 0.01)  # not in bits
        mnll = got["mnll"]["quantiles"][0]
        self.assertLess(mnll, 0)                                         # log-likelihood
        self.assertGreater(abs(mnll / exp["refCounts"][0] - mnll), 1)   # not per read

    def test_table_output_matches_json(self) -> None:
        """The human-readable table carries the same numbers as the json (to 6 decimals)."""
        got = self.runMetrics(self.preds["good"])
        text = self.runMetrics(self.preds["good"], jsonOutput=False)
        lines = text.splitlines()
        self.assertEqual(lines[0], f"reference {_REFERENCE} predicted {self.preds['good']} "
                                   f"regions {self.regionsBed}")
        header = lines[1].split("\t")
        self.assertEqual(header[0].strip(), "metric")
        self.assertEqual([float(h.strip().rstrip("%")) for h in header[1:6]],
                         [100 * q for q in _QUANTILES])
        self.assertEqual(header[6], "regions")
        for name, line in zip(_PROFILE_METRICS, lines[2:6]):
            fields = line.split("\t")
            self.assertEqual(fields[0].strip(), name)
            np.testing.assert_allclose([float(f) for f in fields[1:6]],
                                       got[name]["quantiles"], atol=1e-6, rtol=0)
            self.assertEqual(int(fields[6]), len(self.regions))
        self.assertEqual(lines[6].split("\t")[0].strip(), "Counts pearson")
        self.assertAlmostEqual(float(lines[6].split("\t")[1]), got["counts-pearson"], places=6)
        self.assertEqual(lines[7].split("\t")[0].strip(), "Counts spearman")
        self.assertAlmostEqual(float(lines[7].split("\t")[1]), got["counts-spearman"], places=6)

    def test_apply_abs(self) -> None:
        """A negated prediction scores like the original with --apply-abs, and is all NaN
        (its sum is negative, so every region is "poisoned") without it."""
        withAbs = self.runMetrics(self.preds["negated"], extra=["--apply-abs"])
        self.assertMatches(withAbs, _independentMetrics(_REFERENCE, self.preds["good"],
                                                        self.regions))
        without = self.runMetrics(self.preds["negated"])
        for name in _PROFILE_METRICS:
            self.assertTrue(np.all(np.isnan(without[name]["quantiles"])))
        self.assertTrue(math.isnan(without["counts-pearson"]))

    def test_zero_region_poisons_unless_skipped(self) -> None:
        """A region whose prediction sums to 0 makes every result NaN, as documented, unless
        --skip-zeroes is given; then the results are those of the other 68 regions."""
        poisoned = self.runMetrics(self.preds["holed"])
        for name in _PROFILE_METRICS:
            with self.subTest(metric=name):
                self.assertTrue(np.all(np.isnan(poisoned[name]["quantiles"])))
        self.assertTrue(math.isnan(poisoned["counts-pearson"]))
        skipped = self.runMetrics(self.preds["holed"], extra=["--skip-zeroes"])
        expected = _independentMetrics(_REFERENCE, self.preds["holed"], self.regions)
        self.assertTrue(np.isnan(expected["mnll"][0]))
        self.assertEqual(int(np.sum(np.isfinite(expected["mnll"]))), len(self.regions) - 1)
        self.assertMatches(skipped, expected)

    def test_no_usable_regions_gives_nan_quantiles(self) -> None:
        """If --skip-zeroes drops every region, the quantiles are NaN and the count is 0."""
        bed = self.writeBed("holeOnly.bed", [self.regions[0]])
        got = self.runMetrics(self.preds["holed"], regionsBed=bed, extra=["--skip-zeroes"])
        for name in _PROFILE_METRICS:
            with self.subTest(metric=name):
                self.assertTrue(np.all(np.isnan(got[name]["quantiles"])))
        self.assertTrue(math.isnan(got["counts-pearson"]))
        text = self.runMetrics(self.preds["holed"], regionsBed=bed, extra=["--skip-zeroes"],
                               jsonOutput=False)
        for name, line in zip(_PROFILE_METRICS, text.splitlines()[2:6]):
            with self.subTest(table=name):
                fields = line.split("\t")
                self.assertTrue(all(math.isnan(float(f)) for f in fields[1:6]), line)
                self.assertEqual(int(fields[6]), 0)

    def test_better_prediction_scores_better(self) -> None:
        """Sanity (biology): the smoothed 3'-end track predicts the 3'-end data better than
        the smoothed 5'-end track does, on every profile metric's median.

        The 5' and 3' ends of MNase fragments are about a nucleosome apart, so around the
        Abf1 sites the two tracks are offset; the smoothed reference itself should correlate
        well with the reference.

        Measured 2026-11-12 (medians, good vs shifted): mnll -2601 vs -10956, jsd 0.440 vs
        0.737, Pearson 0.527 vs -0.095, Spearman 0.613 vs -0.067; counts Pearson 0.9999 for
        good. Single-base spikes in the raw cut counts cap the good track's per-base Pearson,
        hence the loose 0.4 floor.
        """
        good = self.runMetrics(self.preds["good"])
        bad = self.runMetrics(self.preds["shifted"])
        med = 2
        self.assertGreater(good["mnll"]["quantiles"][med], bad["mnll"]["quantiles"][med])
        self.assertLess(good["jsd"]["quantiles"][med], bad["jsd"]["quantiles"][med])
        self.assertGreater(good["pearsonr"]["quantiles"][med],
                           bad["pearsonr"]["quantiles"][med])
        self.assertGreater(good["spearmanr"]["quantiles"][med],
                           bad["spearmanr"]["quantiles"][med])
        self.assertGreater(good["pearsonr"]["quantiles"][med], 0.4)
        self.assertGreater(good["counts-pearson"], 0.95)


load_tests = suiteSetup.subprocessLoadTests(tags={"slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
