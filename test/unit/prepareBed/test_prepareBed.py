#!/usr/bin/env python3
"""Workflow tests for the prepareBed CLI: splits, counts filters, overlaps, blacklist, outputs.

Made with an AI tool (Claude Code), 2026-11-12.

Every test runs ``bin/prepareBed config.json`` as a subprocess, exactly as a user or a SLURM
script would, and checks the bed files it writes against expectations computed here from the
inputs alone:

* which split each region lands in, from the chromosome / name / input file it came from;
* which regions pass ``max-counts``/``min-counts`` (or the quantile versions), from counts read
  with ``pyBigWig``'s own ``stats(type="sum", exact=True)`` over the windows the prepareBed
  docstring defines ("Counts windowing"): the *max* check sums over ``input-length +
  2*max-jitter`` bases and the *min* check over ``output-length - 2*max-jitter`` bases, both
  centered on the output window, with every bigwig of a head added together;
* overlap structure, from the region coordinates.

Fixtures (all in ``demoData/``): ``sacCer3.fa``; ``abf1.bed`` (656 stranded 15-bp Abf1 motif
sites, as the source of real regions; for the regex split its name column is rewritten to
``<chrom>_<index>`` because every site is named ``abf1``); ``data/pho4_pos.bw`` +
``data/pho4_neg.bw`` (Pho4 ChIP-nexus, the two strands of one head, which is the case the
docstring describes for ``bigwig-names``); ``mnase_midpoint.bw`` (a second, very different
head). All bigwigs are integer-valued and NaN-free on sacCer3 (checked 2026-11-12), so sums are
exact. The site closest to a chromosome end is 5 kb in, so no window here ever reaches an edge.

Geometry used throughout: output-length 300, input-length 600, max-jitter 50. With the
``center`` resize mode a site whose center is ``c = (start + end) // 2`` gives the output window
``[c - 150, c + 150)``, the max-counts window ``[c - 350, c + 350)`` (700 bp) and the
min-counts window ``[c - 100, c + 100)`` (200 bp). Output beds keep name, score and strand.

Not tested here, deliberately (see the regions agent's FINDINGS.md, 2026-11-12):

* that kept regions never overlap after ``remove-overlaps``. They can (bug B-R1), so
  ``TestRemoveOverlaps`` only asserts properties that hold both now and after a fix.
* the width of the regions in the reject file (it mixes original, max-counts-window,
  overlap-max-distance and output-length widths), so rejects are matched to sites by their
  center.

(The ``start`` resize mode was removed in 3be9c14; ``none`` is tested by
``TestResizeModeNone``.)

Runtime: about 10 s on CPU (fourteen ``prepareBed`` runs of about 1 s each, plus counting).

Edited 2026-11-23 with Claude Code (Opus 5.5): added ``TestResizeModeNone`` (see its
docstring) and updated the "Not tested here" list for it.

Edited 2026-11-24 with Claude Code (Opus 5.5), review item B-R-test1:

* ``TestBedFileSplitsExplicitNames`` gained a third run with only ``output-train``/``-val``/
  ``-test`` (no ``output-all``, no ``output-reject``), which used to crash (bug B-R2, fixed
  before 3be9c14); its docstring no longer says ``output-all`` is needed.
* ``TestBlacklist`` now checks the reject file. Since 3be9c14 blacklisted regions are
  written there, and since 5448723 once each even when they overlap several blacklist
  intervals (review item NEW-PB2), so one site now gets two intervals.
* The "Not tested here" list dropped those two entries.

Run with::

    python -m unittest -v prepareBed.test_prepareBed  # from test/unit
    python -m unittest discover -s test/unit         # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Iterable

import numpy as np
import pyBigWig

import suiteSetup

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_PHO4 = [suiteSetup.demoDataPath("data", "pho4_pos.bw"),
         suiteSetup.demoDataPath("data", "pho4_neg.bw")]
_MNASE = [suiteSetup.demoDataPath("mnase_midpoint.bw")]

_OUTPUT_LENGTH = 300
_INPUT_LENGTH = 600
_MAX_JITTER = 50
_BIG_WIDTH = _INPUT_LENGTH + 2 * _MAX_JITTER      # 700: window for max-counts
_SMALL_WIDTH = _OUTPUT_LENGTH - 2 * _MAX_JITTER   # 200: window for min-counts
_TOOL_TIMEOUT = 300
_ALL_CHROMS = ["chrI", "chrII", "chrIII", "chrIV", "chrV", "chrVI", "chrVII", "chrVIII",
               "chrIX", "chrX", "chrXI", "chrXII", "chrXIII", "chrXIV", "chrXV", "chrXVI"]

Window = tuple[str, int, int]
"""``(chrom, start, end)``, half-open, 0-based."""


class _Site:
    """One line of ``abf1.bed`` and the windows prepareBed should derive from it.

    :param fields: The tab-separated fields of the bed line (bed6).
    :param index: The 0-based line number in the bed file.
    """

    def __init__(self, fields: list[str], index: int) -> None:
        self.chrom = fields[0]
        self.start = int(fields[1])
        self.end = int(fields[2])
        self.name = fields[3]
        self.score = fields[4]
        self.strand = fields[5]
        self.index = index
        self.center = (self.start + self.end) // 2

    def window(self, width: int) -> Window:
        """The ``width``-bp window centered on this site (``center - width // 2`` onward)."""
        lo = self.center - width // 2
        return (self.chrom, lo, lo + width)

    @property
    def out(self) -> Window:
        """The output-length window prepareBed writes for this site."""
        return self.window(_OUTPUT_LENGTH)

    @property
    def key(self) -> tuple[str, int]:
        """``(chrom, center)``: how a site is recognized in an output of any width."""
        return (self.chrom, self.center)

    def bedLine(self, name: str | None = None) -> str:
        """The original bed6 line, optionally with a different name column."""
        return (f"{self.chrom}\t{self.start}\t{self.end}\t{self.name if name is None else name}"
                f"\t{self.score}\t{self.strand}\n")


def _loadSites() -> list[_Site]:
    """All 656 Abf1 sites, in file order."""
    with open(_ABF1, "r") as fp:
        return [_Site(line.rstrip("\n").split("\t"), i) for i, line in enumerate(fp)]


def _readBed(fname: str) -> list[list[str]]:
    """The fields of every non-empty line of a bed file."""
    with open(fname, "r") as fp:
        return [line.rstrip("\n").split("\t") for line in fp if line.strip()]


def _windows(fname: str) -> list[Window]:
    """``(chrom, start, end)`` of every line in a bed file, in file order."""
    return [(f[0], int(f[1]), int(f[2])) for f in _readBed(fname)]


def _centerKeys(fname: str) -> list[tuple[str, int]]:
    """``(chrom, (start + end) // 2)`` of every line, to match lines of any width to sites."""
    return [(c, (s + e) // 2) for c, s, e in _windows(fname)]


def _writeBed(fname: str, lines: Iterable[str]) -> str:
    """Write the given lines to fname and return fname."""
    with open(fname, "w") as fp:
        fp.writelines(lines)
    return fname


class _Counts:
    """Total signal of a head over a window, read with pyBigWig's exact ``stats`` sum.

    This deliberately uses a different pyBigWig code path (the C-level summary) from the one
    prepareBed uses (``values()`` + numpy), so the two are independent.
    """

    def __init__(self) -> None:
        self._open: dict[str, pyBigWig.pyBigWig] = {}

    def total(self, bigwigs: list[str], window: Window) -> float:
        """Sum over ``window`` of every bigwig in ``bigwigs`` (a head), added together."""
        tot = 0.0
        for name in bigwigs:
            if name not in self._open:
                self._open[name] = pyBigWig.open(name)
            val = self._open[name].stats(window[0], window[1], window[2], type="sum",
                                         exact=True)[0]
            tot += 0.0 if val is None else val
        return tot

    def big(self, bigwigs: list[str], site: _Site) -> float:
        """Counts in the max-counts window (input-length + 2*max-jitter) of a site."""
        return self.total(bigwigs, site.window(_BIG_WIDTH))

    def small(self, bigwigs: list[str], site: _Site) -> float:
        """Counts in the min-counts window (output-length - 2*max-jitter) of a site."""
        return self.total(bigwigs, site.window(_SMALL_WIDTH))

    def close(self) -> None:
        """Close every bigwig opened so far."""
        for bw in self._open.values():
            bw.close()
        self._open = {}


def _baseConfig(workDir: str, heads: list[dict], splits: dict) -> dict:
    """A prepareBed config with this module's geometry, output-prefix ``<workDir>/out``."""
    return {"heads": heads, "splits": splits, "genome": _GENOME,
            "output-length": _OUTPUT_LENGTH, "input-length": _INPUT_LENGTH,
            "max-jitter": _MAX_JITTER, "output-prefix": os.path.join(workDir, "out"),
            "resize-mode": "center", "remove-overlaps": False, "num-threads": 3,
            "verbosity": "WARNING"}


def _noFilterHead(bigwigs: list[str]) -> dict:
    """A head that rejects nothing (max-quantile 1 and min-quantile 0 skip the counting)."""
    return {"bigwig-names": bigwigs, "max-quantile": 1, "min-quantile": 0}


def _runPrepareBed(config: dict, workDir: str, name: str,
                   expectSuccess: bool = True) -> subprocess.CompletedProcess:
    """Write ``config`` as json and run ``bin/prepareBed`` on it.

    :param config: The config dict, written verbatim.
    :param workDir: Scratch directory for the config file. The child's TMPDIR is its
        subdirectory ``tmp``, so pybedtools' temporary files are deleted with workDir.
    :param name: Label for the config file name.
    :param expectSuccess: If True, raise AssertionError (with the child's output) on a
        nonzero exit.
    :return: The finished process (stdout/stderr captured as text).
    """
    configFname = os.path.join(workDir, f"{name}.json")
    with open(configFname, "w") as fp:
        json.dump(config, fp, indent=2)
    childTmp = os.path.join(workDir, "tmp")
    os.makedirs(childTmp, exist_ok=True)
    proc = subprocess.run([sys.executable, os.path.join(_BIN, "prepareBed"), configFname],
                          capture_output=True, text=True, check=False, timeout=_TOOL_TIMEOUT,
                          env=dict(os.environ, TMPDIR=childTmp))
    if expectSuccess and proc.returncode != 0:
        raise AssertionError(f"prepareBed exited {proc.returncode}\n--- stderr ---\n"
                             f"{proc.stderr[-3000:]}")
    return proc


class _PrepareBedCase(unittest.TestCase):
    """Base class: a scratch directory per test class, the sites, and a counts reader."""

    workDir: str
    sites: list[_Site]
    counts: _Counts

    @classmethod
    def setUpClass(cls) -> None:
        cls.workDir = tempfile.mkdtemp(prefix="test_prepareBed_")
        cls.sites = _loadSites()
        cls.counts = _Counts()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.counts.close()
        shutil.rmtree(cls.workDir, ignore_errors=True)

    def out(self, suffix: str) -> str:
        """Path of ``<output-prefix>_<suffix>.bed`` for configs made by _baseConfig."""
        return os.path.join(self.workDir, f"out_{suffix}.bed")

    def assertSameWindows(self, fname: str, expectedSites: Iterable[_Site]) -> None:
        """The bed file holds exactly the output windows of these sites (order ignored)."""
        self.assertEqual(sorted(_windows(fname)), sorted(s.out for s in expectedSites))


class TestCountsFilteringChromSplit(_PrepareBedCase):
    """Chromosome split, two heads, absolute max-counts/min-counts, output-prefix.

    Train chrII-chrV (178 sites), val chrVII (61), test chrX (37); the other 380 sites are on
    chromosomes in no split. Head 0 is Pho4 (pos + neg added), head 1 is MNase midpoints.
    Each head's thresholds are *observed* counts (the max-window count of the site at the
    85th percentile, the min-window count of the site at the 15th), so some sites sit exactly
    on each threshold and the inclusive comparison the docstring describes ("having more (or
    fewer) reads than the given number will be excluded") is actually exercised.
    """

    TRAIN = ["chrII", "chrIII", "chrIV", "chrV"]
    VAL = ["chrVII"]
    TEST = ["chrX"]
    HEADS = [_PHO4, _MNASE]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        splitChroms = set(cls.TRAIN + cls.VAL + cls.TEST)
        cls.inSplits = [s for s in cls.sites if s.chrom in splitChroms]
        cls.big = {}
        cls.small = {}
        cls.thresholds = []
        heads = []
        for h, bws in enumerate(cls.HEADS):
            big = np.array([cls.counts.big(bws, s) for s in cls.inSplits])
            small = np.array([cls.counts.small(bws, s) for s in cls.inSplits])
            maxCounts = float(np.sort(big)[int(0.85 * len(big))])
            minCounts = float(np.sort(small)[int(0.15 * len(small))])
            cls.thresholds.append((maxCounts, minCounts))
            for s, b, m in zip(cls.inSplits, big, small):
                cls.big[(h, s.index)] = b
                cls.small[(h, s.index)] = m
            heads.append({"bigwig-names": bws, "max-counts": maxCounts,
                          "min-counts": minCounts})
        config = _baseConfig(cls.workDir, heads,
                             {"train-chroms": cls.TRAIN, "val-chroms": cls.VAL,
                              "test-chroms": cls.TEST, "regions": [_ABF1]})
        _runPrepareBed(config, cls.workDir, "countsChromSplit")

    def passes(self, site: _Site) -> bool:
        """Whether a site passes every head, by the documented inclusive thresholds."""
        for h, (maxCounts, minCounts) in enumerate(self.thresholds):
            if self.big[(h, site.index)] > maxCounts or self.small[(h, site.index)] < minCounts:
                return False
        return True

    def test_thresholds_hit_real_sites(self) -> None:
        """Sanity check of the fixture: thresholds reject some sites and sit on real values."""
        nPass = sum(self.passes(s) for s in self.inSplits)
        self.assertGreater(nPass, 0.4 * len(self.inSplits))
        self.assertLess(nPass, 0.9 * len(self.inSplits))
        for h, (maxCounts, minCounts) in enumerate(self.thresholds):
            self.assertIn(maxCounts, [self.big[(h, s.index)] for s in self.inSplits])
            self.assertIn(minCounts, [self.small[(h, s.index)] for s in self.inSplits])

    def test_each_split_is_exactly_its_passing_sites(self) -> None:
        """train/val/test hold exactly the passing sites of their chromosomes."""
        for suffix, chroms in (("train", self.TRAIN), ("val", self.VAL), ("test", self.TEST)):
            with self.subTest(split=suffix):
                expected = [s for s in self.inSplits if s.chrom in chroms and self.passes(s)]
                self.assertGreater(len(expected), 0)
                self.assertSameWindows(self.out(suffix), expected)

    def test_sites_on_a_threshold_are_kept(self) -> None:
        """A site whose count equals max-counts (or min-counts), and that passes everything
        else, is kept: the comparisons are inclusive."""
        kept = set(_windows(self.out("all")))
        nChecked = 0
        for h, (maxCounts, minCounts) in enumerate(self.thresholds):
            for s in self.inSplits:
                onEdge = self.big[(h, s.index)] == maxCounts or \
                    self.small[(h, s.index)] == minCounts
                if onEdge and self.passes(s):
                    self.assertIn(s.out, kept)
                    nChecked += 1
        self.assertGreater(nChecked, 0)

    def test_all_bed_is_the_sorted_union(self) -> None:
        """``_all.bed`` is train + val + test, sorted by chromosome name then start."""
        allWindows = _windows(self.out("all"))
        union = _windows(self.out("train")) + _windows(self.out("val")) + \
            _windows(self.out("test"))
        self.assertEqual(sorted(allWindows), sorted(union))
        self.assertEqual(allWindows, sorted(allWindows, key=lambda w: (w[0], w[1])))

    def test_name_score_strand_are_kept(self) -> None:
        """Output lines carry the site's name, score and strand (bed6 in, bed6 out)."""
        byWindow = {s.out: s for s in self.inSplits}
        lines = _readBed(self.out("all"))
        self.assertGreater(len(lines), 0)
        for f in lines:
            site = byWindow[(f[0], int(f[1]), int(f[2]))]
            self.assertEqual(f[3:6], [site.name, site.score, site.strand])

    def test_reject_file_accounts_for_every_other_site(self) -> None:
        """Every site is either in exactly one output split or in the reject file, once.

        The rejects are the sites on chromosomes in no split plus the sites failing a head.
        """
        keptKeys = [(c, (s + e) // 2) for c, s, e in _windows(self.out("all"))]
        rejectKeys = _centerKeys(self.out("reject"))
        expectedRejects = sorted(s.key for s in self.sites
                                 if s not in self.inSplits or not self.passes(s))
        self.assertEqual(sorted(rejectKeys), expectedRejects)
        self.assertEqual(sorted(keptKeys + rejectKeys), sorted(s.key for s in self.sites))


class TestQuantileFiltering(_PrepareBedCase):
    """max-quantile / min-quantile, and a second head that filters nothing.

    Head 0 (Pho4, pos + neg) rejects sites above the 0.9 quantile of the max-window counts or
    below the 0.2 quantile of the min-window counts. Head 1 (MNase) has max-quantile 1 and
    min-quantile 0, which must reject nothing.

    The quantiles are taken over the regions *of each split separately* (prepareBed validates
    each split on its own), and with numpy's default (linear interpolation) definition, which
    is what this test computes. With 86-276 sites per split the choice of quantile definition
    could move at most the one or two sites nearest a cutoff.
    """

    SPLITS = {"train": ["chrIV", "chrVII", "chrXII", "chrXV"],
              "val": ["chrII", "chrXI"],
              "test": ["chrXIII", "chrXVI"]}

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        heads = [{"bigwig-names": _PHO4, "max-quantile": 0.9, "min-quantile": 0.2},
                 _noFilterHead(_MNASE)]
        config = _baseConfig(cls.workDir, heads,
                             {"train-chroms": cls.SPLITS["train"],
                              "val-chroms": cls.SPLITS["val"],
                              "test-chroms": cls.SPLITS["test"], "regions": [_ABF1]})
        _runPrepareBed(config, cls.workDir, "quantiles")

    def test_each_split_uses_its_own_quantiles(self) -> None:
        """Each split keeps exactly its sites inside [q0.2(min-window), q0.9(max-window)]."""
        for suffix, chroms in self.SPLITS.items():
            with self.subTest(split=suffix):
                sites = [s for s in self.sites if s.chrom in chroms]
                big = np.array([self.counts.big(_PHO4, s) for s in sites])
                small = np.array([self.counts.small(_PHO4, s) for s in sites])
                hi = np.quantile(big, 0.9)
                lo = np.quantile(small, 0.2)
                expected = [s for s, b, m in zip(sites, big, small) if b <= hi and m >= lo]
                # About 70% survive; the exact number depends on ties.
                self.assertGreater(len(expected), 0.6 * len(sites))
                self.assertLess(len(expected), 0.8 * len(sites))
                self.assertSameWindows(self.out(suffix), expected)


class TestRegexSplit(_PrepareBedCase):
    """Regex split on the name column; regions matching no regex are rejected.

    The input is abf1.bed with its name column rewritten to ``<chrom>_<line index>``. The
    regexes are ``^chrI[IV]_`` (train: chrII and chrIV, but not chrI, chrIII or chrIX),
    ``^chrV_`` (val) and ``^chrX_`` (test). No counts filtering, and no ``num-threads`` (the
    default of one worker).
    """

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.names = {s.index: f"{s.chrom}_{s.index:03d}" for s in cls.sites}
        cls.namedBed = _writeBed(os.path.join(cls.workDir, "named.bed"),
                                 (s.bedLine(cls.names[s.index]) for s in cls.sites))
        config = _baseConfig(cls.workDir, [_noFilterHead(_PHO4)],
                             {"train-regex": "^chrI[IV]_", "val-regex": "^chrV_",
                              "test-regex": "^chrX_", "regions": [cls.namedBed]})
        del config["num-threads"]
        _runPrepareBed(config, cls.workDir, "regex")

    def test_splits_follow_the_name_regexes(self) -> None:
        """Each split holds exactly the sites whose (rewritten) name matches its regex."""
        for suffix, chroms in (("train", {"chrII", "chrIV"}), ("val", {"chrV"}),
                               ("test", {"chrX"})):
            with self.subTest(split=suffix):
                self.assertSameWindows(self.out(suffix),
                                       [s for s in self.sites if s.chrom in chroms])

    def test_output_names_are_the_input_names(self) -> None:
        """The rewritten name column survives into the outputs."""
        expected = {s.out: self.names[s.index] for s in self.sites}
        for f in _readBed(self.out("all")):
            self.assertEqual(f[3], expected[(f[0], int(f[1]), int(f[2]))])

    def test_unmatched_names_are_rejected(self) -> None:
        """Sites matching no regex are written to the reject file."""
        matched = {"chrII", "chrIV", "chrV", "chrX"}
        self.assertEqual(sorted(_centerKeys(self.out("reject"))),
                         sorted(s.key for s in self.sites if s.chrom not in matched))

    def test_name_matching_two_regexes_is_an_error(self) -> None:
        """A name matching both the train and val regex makes prepareBed fail, as documented
        ("If a bed line matches more than one regex, that will raise an error")."""
        sub = os.path.join(self.workDir, "ambiguous")
        os.mkdir(sub)
        # Every name contains "_", so every chrV site matches both train and val.
        config = _baseConfig(sub, [_noFilterHead(_PHO4)],
                             {"train-regex": "^chrV_", "val-regex": "_", "test-regex": "^x$",
                              "regions": [self.namedBed]})
        proc = _runPrepareBed(config, sub, "ambiguous", expectSuccess=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("matches multiple regexes", proc.stderr)


class TestBedFileSplitsExplicitNames(_PrepareBedCase):
    """One bed file (or several) per split, and explicitly named output files.

    Train comes from two files (the chrII sites and the chrIII sites), val from the chrIV
    sites, test from the chrV sites. The Pho4 head has only a min-counts cut (the min-window
    count at the 25th percentile, observed); its max-counts is far above any region.

    There are three runs with the same inputs and filters, differing only in which optional
    outputs they name: ``withReject`` (``output-all`` and ``output-reject``), ``noReject``
    (``output-all`` only) and ``splitsOnly`` (neither). Each must write exactly the files it
    names and nothing else. ``splitsOnly`` used to crash (bug B-R2).
    """

    FILES = {"train": [["chrII"], ["chrIII"]], "val": [["chrIV"]], "test": [["chrV"]]}

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        splits = {}
        for split, fileChroms in cls.FILES.items():
            splits[f"{split}-regions"] = [
                _writeBed(os.path.join(cls.workDir, f"in_{split}_{chroms[0]}.bed"),
                          (s.bedLine() for s in cls.sites if s.chrom in chroms))
                for chroms in fileChroms]
        cls.used = [s for s in cls.sites if s.chrom in {"chrII", "chrIII", "chrIV", "chrV"}]
        small = np.array([cls.counts.small(_PHO4, s) for s in cls.used])
        cls.minCounts = float(np.sort(small)[int(0.25 * len(small))])
        cls.smallBySite = {s.index: m for s, m in zip(cls.used, small)}
        heads = [{"bigwig-names": _PHO4, "max-counts": 1e9, "min-counts": cls.minCounts}]
        cls.configs = {}
        # run name -> the optional outputs it names, besides train/val/test.
        runs = {"withReject": ["all", "reject"], "noReject": ["all"], "splitsOnly": []}
        for run, optionalOutputs in runs.items():
            runDir = os.path.join(cls.workDir, run)
            os.mkdir(runDir)
            config = _baseConfig(runDir, heads, splits)
            del config["output-prefix"]
            names = ["train", "val", "test"] + optionalOutputs
            for n in names:
                config[f"output-{n}"] = os.path.join(runDir, f"my_{n}_regions.bed")
            _runPrepareBed(config, runDir, "explicit")
            cls.configs[run] = config

    def test_outputs_go_to_the_given_names(self) -> None:
        """Each named file holds its split's passing sites; nothing else is written."""
        for run, config in self.configs.items():
            with self.subTest(run=run):
                for split, fileChroms in self.FILES.items():
                    chroms = {c for cs in fileChroms for c in cs}
                    expected = [s for s in self.used if s.chrom in chroms
                                and self.smallBySite[s.index] >= self.minCounts]
                    self.assertSameWindows(config[f"output-{split}"], expected)
                runDir = os.path.dirname(config["output-train"])
                written = sorted(f for f in os.listdir(runDir)
                                 if os.path.isfile(os.path.join(runDir, f)))
                outKeys = [f"output-{n}" for n in ("train", "val", "test", "all", "reject")]
                expectedNames = sorted([os.path.basename(config[k]) for k in outKeys
                                        if k in config] + ["explicit.json"])
                self.assertEqual(written, expectedNames)

    def test_reject_file_holds_the_counts_rejects(self) -> None:
        """With output-reject, the reject file holds exactly the sites below min-counts."""
        rejects = _centerKeys(self.configs["withReject"]["output-reject"])
        expected = [s.key for s in self.used if self.smallBySite[s.index] < self.minCounts]
        self.assertGreater(len(expected), 0)
        self.assertEqual(sorted(rejects), sorted(expected))


class TestRemoveOverlaps(_PrepareBedCase):
    """remove-overlaps on a hand-made bed with known clusters, and on all 656 real sites.

    Only properties that a correct implementation must have are asserted. In particular the
    test does NOT assert that the kept regions are pairwise non-overlapping: with the current
    "pile" algorithm they can still overlap (bug B-R1; see the regions agent's FINDINGS.md).

    Hand-made bed (chrI, 100-bp regions, overlap-max-distance 100, so the resize to the overlap
    width leaves them unchanged):

    * ``A1-A3`` start at 20000, 20030, 20060: all overlap each other, so exactly one is kept.
    * ``B`` at 30000 overlaps nothing: kept.
    * ``C1``/``C2`` at 40000 and 40099: overlap by one base, so exactly one is kept.
    * ``D1``/``D2`` at 50000 and 50100: abut without overlapping (half-open), both kept.

    Real data: all Abf1 sites in the train split, no counts filtering, overlap-max-distance
    3000 (88 neighboring pairs of sites start < 3 kb apart).
    """

    HAND = {"A1": 20000, "A2": 20030, "A3": 20060, "B": 30000, "C1": 40000, "C2": 40099,
            "D1": 50000, "D2": 50100}
    WIDTH = 3000

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        splits = {"train-chroms": _ALL_CHROMS, "val-chroms": [], "test-chroms": []}
        # Hand-made clusters.
        handDir = os.path.join(cls.workDir, "hand")
        os.mkdir(handDir)
        handBed = _writeBed(os.path.join(handDir, "hand.bed"),
                            (f"chrI\t{s}\t{s + 100}\t{n}\t0\t+\n" for n, s in cls.HAND.items()))
        config = _baseConfig(handDir, [_noFilterHead(_PHO4)], splits | {"regions": [handBed]})
        config |= {"remove-overlaps": True, "overlap-max-distance": 100}
        _runPrepareBed(config, handDir, "hand")
        cls.handKept = [f[3] for f in _readBed(os.path.join(handDir, "out_train.bed"))]
        cls.handRejected = [f[3] for f in _readBed(os.path.join(handDir, "out_reject.bed"))]
        # Real sites.
        realDir = os.path.join(cls.workDir, "real")
        os.mkdir(realDir)
        config = _baseConfig(realDir, [_noFilterHead(_PHO4)], splits | {"regions": [_ABF1]})
        config |= {"remove-overlaps": True, "overlap-max-distance": cls.WIDTH}
        _runPrepareBed(config, realDir, "real")
        cls.realKept = set(_centerKeys(os.path.join(realDir, "out_train.bed")))
        cls.realRejected = _centerKeys(os.path.join(realDir, "out_reject.bed"))

    def test_hand_made_clusters(self) -> None:
        """One region per mutually-overlapping cluster; isolated and abutting ones all kept."""
        kept = set(self.handKept)
        self.assertEqual(len(kept & {"A1", "A2", "A3"}), 1)
        self.assertIn("B", kept)
        self.assertEqual(len(kept & {"C1", "C2"}), 1)
        self.assertLessEqual({"D1", "D2"}, kept)
        self.assertEqual(sorted(self.handKept + self.handRejected), sorted(self.HAND))

    def overlapWindows(self) -> dict[tuple[str, int], Window]:
        """The overlap-max-distance window of every real site, by site key."""
        return {s.key: s.window(self.WIDTH) for s in self.sites}

    @staticmethod
    def overlaps(a: Window, b: Window) -> bool:
        """Half-open overlap of two windows."""
        return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]

    def test_every_real_site_is_kept_or_rejected_once(self) -> None:
        """No site is lost or duplicated, and some really are removed."""
        self.assertEqual(sorted(list(self.realKept) + self.realRejected),
                         sorted(s.key for s in self.sites))
        self.assertGreater(len(self.realRejected), 20)

    def test_isolated_sites_are_kept(self) -> None:
        """A site whose window overlaps no other site's window is never removed."""
        wins = self.overlapWindows()
        byChrom: dict[str, list[Window]] = {}
        for w in wins.values():
            byChrom.setdefault(w[0], []).append(w)
        nIsolated = 0
        for key, w in wins.items():
            if sum(self.overlaps(w, o) for o in byChrom[w[0]]) == 1:  # only itself
                nIsolated += 1
                self.assertIn(key, self.realKept)
        self.assertGreater(nIsolated, 400)

    def test_each_rejected_site_overlaps_a_kept_site(self) -> None:
        """A site is only removed in favor of a kept site that it overlaps."""
        wins = self.overlapWindows()
        keptWins = [wins[k] for k in self.realKept]
        for key in self.realRejected:
            self.assertTrue(any(self.overlaps(wins[key], k) for k in keptWins),
                            f"rejected site {key} overlaps no kept site")


class TestBlacklist(_PrepareBedCase):
    """A blacklist removes every region whose max-counts window touches a blacklisted base.

    Six isolated train/val sites (no other site within 3 kb) are used. Four get a 10-bp
    blacklist interval inside their 700-bp max-counts window but outside their 300-bp output
    window (two near the left end, two near the right), so this also shows the blacklist is
    checked against the jittered input window, not just the output window. The first of the
    four gets a second interval (also inside its max-counts window, outside its output window),
    so it overlaps two blacklist entries. Two controls get an interval that only *abuts* their
    max-counts window (half-open, so no overlap) and must be kept. The blacklist also has a
    line on a chromosome that is not in the genome.

    Blacklisted regions go to the reject file (since 3be9c14), once each even if they overlap
    several blacklist entries (since 5448723, review item NEW-PB2). With no counts filter and
    no test split, the reject file holds exactly the four blacklisted sites plus every site on
    a chromosome outside the splits.
    """

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        trainChroms, valChroms = ["chrII", "chrIII"], ["chrIV"]
        used = [s for s in cls.sites if s.chrom in trainChroms + valChroms]
        isolated = [s for s in used if all(o is s or o.chrom != s.chrom
                                           or abs(o.center - s.center) > 3000 for o in used)]
        cls.blacklisted = isolated[:4]
        cls.controls = isolated[4:6]
        cls.used = used
        lines = []
        cls.hits: list[tuple[_Site, int, int]] = []
        for i, s in enumerate(cls.blacklisted):
            _, lo, hi = s.window(_BIG_WIDTH)
            start = lo + 5 if i % 2 == 0 else hi - 15
            cls.hits.append((s, start, start + 10))
            lines.append(f"{s.chrom}\t{start}\t{start + 10}\n")
        # A second blacklist entry for the first site (left side, 20 bp further in), so that
        # one region overlaps two entries.
        s0 = cls.blacklisted[0]
        _, lo0, _ = s0.window(_BIG_WIDTH)
        cls.hits.append((s0, lo0 + 25, lo0 + 35))
        lines.append(f"{s0.chrom}\t{lo0 + 25}\t{lo0 + 35}\n")
        cls.trainValChroms = trainChroms + valChroms
        for s in cls.controls:
            _, lo, hi = s.window(_BIG_WIDTH)
            lines += [f"{s.chrom}\t{lo - 10}\t{lo}\n", f"{s.chrom}\t{hi}\t{hi + 10}\n"]
        lines.append("chrNotInGenome\t100\t200\n")
        blacklist = _writeBed(os.path.join(cls.workDir, "blacklist.bed"), lines)
        config = _baseConfig(cls.workDir, [_noFilterHead(_PHO4)],
                             {"train-chroms": trainChroms, "val-chroms": valChroms,
                              "test-chroms": [], "regions": [_ABF1]})
        config["blacklist"] = blacklist
        _runPrepareBed(config, cls.workDir, "blacklist")

    def test_fixture_is_meaningful(self) -> None:
        """Each blacklist hit lies inside its site's max-counts window but outside its
        output window (and outside every other site's max-counts window)."""
        self.assertEqual(len(self.blacklisted), 4)
        self.assertEqual(len(self.controls), 2)
        self.assertEqual(len(self.hits), 5)
        for s, lo, hi in self.hits:
            _, bigLo, bigHi = s.window(_BIG_WIDTH)
            _, outLo, outHi = s.out
            self.assertTrue(bigLo <= lo and hi <= bigHi)
            self.assertTrue(hi <= outLo or lo >= outHi)
            for o in self.used:
                if o is not s and o.chrom == s.chrom:
                    _, oLo, oHi = o.window(_BIG_WIDTH)
                    self.assertFalse(lo < oHi and oLo < hi)

    def test_blacklisted_sites_are_dropped_and_others_kept(self) -> None:
        """Outputs = all used sites except the four blacklisted ones."""
        bl = {s.index for s in self.blacklisted}
        expected = [s for s in self.used if s.index not in bl]
        self.assertSameWindows(self.out("all"), expected)
        for s in self.controls:
            self.assertIn(s.out, set(_windows(self.out("all"))))

    def test_blacklisted_sites_are_in_the_reject_file_once(self) -> None:
        """The reject file holds each blacklisted site exactly once, and nothing else besides
        the sites on chromosomes outside the splits.

        The first blacklisted site overlaps two blacklist entries; with
        ``intersect(wa=True)`` (before 5448723) it was written twice.
        """
        rejectKeys = _centerKeys(self.out("reject"))
        expected = [s.key for s in self.blacklisted]
        expected += [s.key for s in self.sites if s.chrom not in self.trainValChroms]
        self.assertEqual(sorted(rejectKeys), sorted(expected))
        self.assertEqual(rejectKeys.count(self.blacklisted[0].key), 1)


class TestResizeModeNone(_PrepareBedCase):
    """``resize-mode: "none"``: the input regions are used exactly as given.

    Added 2026-11-23 with Claude Code (Opus 5.5) at Charles's request, when 3be9c14 removed
    the ``start`` mode (review item BUG-48) and pointed users who know what they're doing at
    ``none``.

    The docstring says that with ``none`` every region must already be
    ``input-length + 2*max-jitter`` (here 700) bp wide. The input is, for each Abf1 site on
    chrII-chrV (train), chrVII (val) and chrX (test), the 700-bp window centered SHIFT = 37 bp
    downstream of the site's center, so the regions are deliberately *not* centered on the
    sites: the expected outputs only come out if prepareBed uses the given regions as they
    are. By the "Counts windowing" rules each region is the max-counts window, its central
    200 bp the min-counts window, and its central 300 bp the output window. The one head is
    Pho4 (pos + neg added), with max-counts/min-counts set to the observed 85th/15th
    percentiles of those windows' counts, as in ``TestCountsFilteringChromSplit``.

    One more train region, ``offEdge``, has the right width but hangs 100 bp off the end of
    chrII. It must reach no split, and (as the "Output format" section says of every input
    region that doesn't survive) it must be in the reject file, with its original coordinates
    since it was never resized (3be9c14 started writing these to the reject file).

    A second run, where one region is 1 bp short of 700, must fail.

    For regions that already have the right width, ``none`` and ``center`` give the same
    result, so ``test_wrong_width_region_is_an_error`` is the test that tells the two modes
    apart.
    """

    SHIFT = 37
    TRAIN = ["chrII", "chrIII", "chrIV", "chrV"]
    VAL = ["chrVII"]
    TEST = ["chrX"]

    @classmethod
    def region(cls, site: _Site, width: int) -> Window:
        """The ``width``-bp window centered SHIFT bp downstream of the site's center."""
        lo = site.center + cls.SHIFT - width // 2
        return (site.chrom, lo, lo + width)

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        splitChroms = set(cls.TRAIN + cls.VAL + cls.TEST)
        cls.used = [s for s in cls.sites if s.chrom in splitChroms]
        # Counts over the windows the docstring derives from each given 700-bp region.
        big = np.array([cls.counts.total(_PHO4, cls.region(s, _BIG_WIDTH)) for s in cls.used])
        small = np.array([cls.counts.total(_PHO4, cls.region(s, _SMALL_WIDTH))
                          for s in cls.used])
        cls.maxCounts = float(np.sort(big)[int(0.85 * len(big))])
        cls.minCounts = float(np.sort(small)[int(0.15 * len(small))])
        cls.passing = [s for s, b, m in zip(cls.used, big, small)
                       if b <= cls.maxCounts and m >= cls.minCounts]
        cls.failing = [s for s in cls.used if s not in cls.passing]
        # chrII length straight from the genome index.
        with open(_GENOME + ".fai", "r") as fp:
            chromLengths = {f[0]: int(f[1]) for f in (line.split("\t") for line in fp)}
        chrIILength = chromLengths["chrII"]
        cls.offEdge = ("chrII", chrIILength - _BIG_WIDTH + 100, chrIILength + 100)
        lines = [f"{c}\t{lo}\t{hi}\t{s.name}\t{s.score}\t{s.strand}\n"
                 for s in cls.used for c, lo, hi in [cls.region(s, _BIG_WIDTH)]]
        lines.append(f"{cls.offEdge[0]}\t{cls.offEdge[1]}\t{cls.offEdge[2]}\toffEdge\t0\t+\n")
        bed = _writeBed(os.path.join(cls.workDir, "exactWidth.bed"), lines)
        heads = [{"bigwig-names": _PHO4, "max-counts": cls.maxCounts,
                  "min-counts": cls.minCounts}]
        splits = {"train-chroms": cls.TRAIN, "val-chroms": cls.VAL, "test-chroms": cls.TEST}
        config = _baseConfig(cls.workDir, heads, splits | {"regions": [bed]})
        config["resize-mode"] = "none"
        _runPrepareBed(config, cls.workDir, "resizeNone")
        # Second run: the first three regions, then one that is 1 bp too short.
        badDir = os.path.join(cls.workDir, "wrongWidth")
        os.mkdir(badDir)
        c, lo, hi = cls.region(cls.used[3], _BIG_WIDTH)
        cls.shortLine = f"{c}\t{lo}\t{hi - 1}\tshort\t0\t+\n"
        badBed = _writeBed(os.path.join(badDir, "wrongWidth.bed"), lines[:3] + [cls.shortLine])
        badConfig = _baseConfig(badDir, heads, splits | {"regions": [badBed]})
        badConfig["resize-mode"] = "none"
        cls.badProc = _runPrepareBed(badConfig, badDir, "wrongWidth", expectSuccess=False)

    def test_fixture_is_meaningful(self) -> None:
        """The counts cuts reject some sites but keep most, and the shift moves every window."""
        self.assertGreater(len(self.passing), 0.5 * len(self.used))
        self.assertGreater(len(self.failing), 0.1 * len(self.used))
        self.assertTrue(all(self.region(s, _OUTPUT_LENGTH) != s.out for s in self.used))

    def test_outputs_are_the_centers_of_the_given_regions(self) -> None:
        """Each split holds the central 300 bp of exactly its passing regions."""
        for suffix, chroms in (("train", self.TRAIN), ("val", self.VAL), ("test", self.TEST)):
            with self.subTest(split=suffix):
                expected = [self.region(s, _OUTPUT_LENGTH) for s in self.passing
                            if s.chrom in chroms]
                self.assertGreater(len(expected), 0)
                self.assertEqual(sorted(_windows(self.out(suffix))), sorted(expected))

    def test_off_edge_region_is_rejected_unchanged(self) -> None:
        """The region that runs off chrII is in no split, and is in the reject file as given."""
        self.assertNotIn("offEdge", [f[3] for f in _readBed(self.out("all"))])
        rejectLines = [f for f in _readBed(self.out("reject")) if f[3] == "offEdge"]
        self.assertEqual(len(rejectLines), 1)
        self.assertEqual((rejectLines[0][0], int(rejectLines[0][1]), int(rejectLines[0][2])),
                         self.offEdge)

    def test_every_region_is_kept_or_rejected_once(self) -> None:
        """Rejects = the counts failures (by their shifted center) plus offEdge."""
        rejectKeys = _centerKeys(self.out("reject"))
        expected = [(s.chrom, s.center + self.SHIFT) for s in self.failing]
        expected.append((self.offEdge[0], (self.offEdge[1] + self.offEdge[2]) // 2))
        self.assertEqual(sorted(rejectKeys), sorted(expected))

    def test_wrong_width_region_is_an_error(self) -> None:
        """A region that is not input-length + 2*max-jitter wide makes prepareBed fail."""
        self.assertNotEqual(self.badProc.returncode, 0)
        self.assertIn("not the expected width", self.badProc.stderr)


class TestNegativeSet(_PrepareBedCase):
    """negative-set-quantile / negative-set-include-fraction keep a random share of weak sites.

    All 656 sites: val chrXV (61), test chrXVI (49), train the rest (546). Pho4 head with
    min-quantile 0.1, negative-set-quantile 0.5, negative-set-include-fraction 0.3,
    max-quantile 1. By the docstring: sites below the 0.1 quantile of min-window counts are
    always rejected, sites at or above the 0.5 quantile are always kept, and each site in
    between is kept with probability 0.3. As with min-quantile, the quantiles are those of
    each split's own regions.

    prepareBed seeds ``random`` with a constant, so one run is deterministic; the range below
    is still the statistically justified one. For n sites in the band (summed over splits)
    the kept count is Binomial(n, 0.3); here n = 257, so the mean is 77.1 and the standard
    deviation 7.3. Calling ``prepareBed.validateRegions`` in-process on these three splits
    with 30 different seeds (2026-11-12; ``claude/review_2026-11-12/testAgents/regions/
    explore/negativeSetSpread.py``) gave 79.5 +/- 6.8 kept (range 65-93), as binomial
    sampling predicts. The test allows +/- 4.5 standard deviations (44-110).

    (Every split is non-empty on purpose: an empty split crashes prepareBed whenever a head
    filters on counts, bug B-R6.)
    """

    SPLITS = {"train": [c for c in _ALL_CHROMS if c not in ("chrXV", "chrXVI")],
              "val": ["chrXV"], "test": ["chrXVI"]}

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        head = {"bigwig-names": _PHO4, "max-quantile": 1, "min-quantile": 0.1,
                "negative-set-quantile": 0.5, "negative-set-include-fraction": 0.3}
        config = _baseConfig(cls.workDir, [head],
                             {"train-chroms": cls.SPLITS["train"],
                              "val-chroms": cls.SPLITS["val"],
                              "test-chroms": cls.SPLITS["test"], "regions": [_ABF1]})
        _runPrepareBed(config, cls.workDir, "negativeSet")
        # Classify every site against its own split's quantiles: -1 weak, 0 band, 1 strong.
        cls.cls = {}
        for chroms in cls.SPLITS.values():
            sites = [s for s in cls.sites if s.chrom in chroms]
            small = np.array([cls.counts.small(_PHO4, s) for s in sites])
            lo, mid = np.quantile(small, 0.1), np.quantile(small, 0.5)
            for s, m in zip(sites, small):
                cls.cls[s.index] = -1 if m < lo else (0 if m < mid else 1)
        cls.kept = set(_windows(os.path.join(cls.workDir, "out_all.bed")))

    def group(self, label: int) -> list[_Site]:
        """Sites classified as weak (-1), band (0) or strong (1)."""
        return [s for s in self.sites if self.cls[s.index] == label]

    def test_below_min_quantile_always_rejected(self) -> None:
        """No site below its split's 0.1 quantile survives."""
        weak = self.group(-1)
        self.assertGreater(len(weak), 30)
        self.assertFalse(any(s.out in self.kept for s in weak))

    def test_above_negative_set_quantile_always_kept(self) -> None:
        """Every site at or above its split's 0.5 quantile survives."""
        strong = self.group(1)
        self.assertGreater(len(strong), 300)
        self.assertTrue(all(s.out in self.kept for s in strong))

    def test_band_kept_fraction_is_binomial(self) -> None:
        """About 30% of the sites in [q0.1, q0.5) survive (+/- 4.5 binomial SDs)."""
        band = self.group(0)
        nKept = sum(s.out in self.kept for s in band)
        n = len(band)
        mean, sd = 0.3 * n, np.sqrt(n * 0.3 * 0.7)
        self.assertGreater(n, 200)
        self.assertGreaterEqual(nKept, mean - 4.5 * sd)
        self.assertLessEqual(nKept, mean + 4.5 * sd)


class TestOldBigwigsFormat(_PrepareBedCase):
    """The deprecated ``bigwigs`` config (prepareBed_old schema) still runs, with a warning.

    Each entry of ``bigwigs`` becomes its own head, so the Pho4 strands are judged separately
    instead of summed. Thresholds are chosen (observed per-strand 80th / 20th percentiles)
    so that "each strand separately" and "both strands summed" select different site sets,
    which the test checks first. Train chrII-chrV, val chrVII, test chrX.
    """

    TRAIN = ["chrII", "chrIII", "chrIV", "chrV"]
    VAL = ["chrVII"]
    TEST = ["chrX"]

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        chroms = set(cls.TRAIN + cls.VAL + cls.TEST)
        cls.used = [s for s in cls.sites if s.chrom in chroms]
        cls.limits = []
        bigwigs = []
        for bw in _PHO4:
            big = np.array([cls.counts.big([bw], s) for s in cls.used])
            small = np.array([cls.counts.small([bw], s) for s in cls.used])
            maxCounts = float(np.sort(big)[int(0.8 * len(big))])
            minCounts = float(np.sort(small)[int(0.2 * len(small))])
            cls.limits.append((big, small, maxCounts, minCounts))
            bigwigs.append({"file-name": bw, "max-counts": maxCounts, "min-counts": minCounts})
        config = _baseConfig(cls.workDir, [], {"train-chroms": cls.TRAIN,
                                               "val-chroms": cls.VAL, "test-chroms": cls.TEST,
                                               "regions": [_ABF1]})
        del config["heads"]
        del config["num-threads"]  # not in the old schema
        config["bigwigs"] = bigwigs
        cls.proc = _runPrepareBed(config, cls.workDir, "oldFormat")
        ok = np.ones(len(cls.used), dtype=bool)
        for big, small, maxCounts, minCounts in cls.limits:
            ok &= (big <= maxCounts) & (small >= minCounts)
        cls.expected = [s for s, k in zip(cls.used, ok) if k]

    def test_strands_are_separate_heads(self) -> None:
        """Kept sites = sites passing each strand's thresholds on that strand alone."""
        summedBig = self.limits[0][0] + self.limits[1][0]
        summedSmall = self.limits[0][1] + self.limits[1][1]
        summedOk = (summedBig <= self.limits[0][2] + self.limits[1][2]) & \
            (summedSmall >= self.limits[0][3] + self.limits[1][3])
        summed = [s for s, k in zip(self.used, summedOk) if k]
        self.assertNotEqual(sorted(s.index for s in summed),
                            sorted(s.index for s in self.expected))
        for suffix, chroms in (("train", self.TRAIN), ("val", self.VAL), ("test", self.TEST)):
            with self.subTest(split=suffix):
                self.assertSameWindows(self.out(suffix),
                                       [s for s in self.expected if s.chrom in chroms])

    def test_deprecation_is_reported(self) -> None:
        """The user is told the format is deprecated."""
        self.assertIn("deprecated JSON format", self.proc.stderr)


load_tests = suiteSetup.subprocessLoadTests(tags={"slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
