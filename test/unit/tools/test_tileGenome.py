#!/usr/bin/env python3
"""Workflow tests for ``bin/tileGenome``, which tiles a genome with output-length windows.

Made with an AI tool (Claude Code), 2026-11-12.

What a correct tiling must satisfy, derived here from the tool's documented purpose rather
than from its code: every window is ``--output-length`` wide; the model input around each
window (``(input-length - output-length) / 2`` bases on each side) lies entirely inside one
stretch of genome that is at least ``--chrom-edge-boundary`` from either chromosome end and
touches no blacklisted base; with ``--spacing 0`` the windows cover every base that can be
an output base under that rule; with a positive spacing, consecutive windows are
``output-length + spacing`` apart and no run of more than ``spacing`` usable output bases is
left uncovered: when the next window would start inside a stretch but not fit, it is pulled
back to end exactly at the stretch's usable end (the end cap of bedUtils.tileSegments' docs).
A chromosome shorter than twice the edge boundary contributes nothing.

The reference is an independent numpy computation: a per-base "usable" mask built from
``demoData/sacCer3.fa`` (pysam), the edge boundary and the blacklist; its runs are the
stretches.

Fixtures: ``demoData/sacCer3.fa`` (has no N bases, so only the blacklist and the edges cut
the genome) and ``demoData/abf1.bed``: the Abf1 sites on chrI and chrIII, widened to 601 bp,
form the blacklist (split into two files to exercise repeated ``--blacklist``). The window
sizes are the demo model's (3092 -> 1000).

Run with::

    python -m unittest -v tools.test_tileGenome   # from test/unit
    python -m unittest discover -s test/unit      # whole suite, from repo root
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pysam

import suiteSetup

_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "tileGenome")
_INPUT_LENGTH = 3092
_OUTPUT_LENGTH = 1000
_PAD = (_INPUT_LENGTH - _OUTPUT_LENGTH) // 2
_EDGE = 5000
_BLACKLIST_CHROMS = ("chrI", "chrIII")
_BLACKLIST_HALF_WIDTH = 300
_TIMEOUT = 600

Tile = tuple[str, int, int]


def _readBed(fname: str) -> list[Tile]:
    """Read the first three columns of a bed file as (chrom, start, end) tuples."""
    with open(fname, "r") as fp:
        return [(f[0], int(f[1]), int(f[2])) for f in (line.split() for line in fp)
                if len(f) >= 3]


def _usableMask(genome: pysam.FastaFile, chrom: str, edge: int,
                blacklist: list[Tile]) -> np.ndarray:
    """Bases that a model input may cover: away from the edges, not N, not blacklisted.

    :param genome: The opened genome.
    :param chrom: Chromosome name.
    :param edge: The --chrom-edge-boundary.
    :param blacklist: Intervals (any chromosome) to exclude.
    :return: A boolean array, one entry per base of ``chrom``.
    """
    seq = genome.fetch(chrom).upper()
    length = len(seq)
    mask = np.frombuffer(seq.encode(), dtype=np.uint8) != ord("N")
    if length < 2 * edge:
        return np.zeros(length, dtype=bool)
    mask[:edge] = False
    mask[length - edge:] = False
    for bChrom, start, end in blacklist:
        if bChrom == chrom:
            mask[start:end] = False
    return mask


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) runs of True in a boolean array."""
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _runTileGenome(args: list[str]) -> None:
    """Run ``bin/tileGenome`` with the given arguments, raising on failure."""
    proc = subprocess.run([sys.executable, _TOOL] + args, capture_output=True, text=True,
                          check=False, timeout=_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(f"tileGenome exited {proc.returncode}\n{proc.stderr[-3000:]}")


class TestTileGenome(unittest.TestCase):
    """Tile chrI and chrIII of sacCer3 around a real blacklist, and the whole genome."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        cls.genome = pysam.FastaFile(_GENOME)
        cls.blacklist: list[Tile] = []
        for chrom, start, end in _readBed(_ABF1):
            if chrom in _BLACKLIST_CHROMS:
                mid = (start + end) // 2
                cls.blacklist.append((chrom, mid - _BLACKLIST_HALF_WIDTH,
                                      mid + _BLACKLIST_HALF_WIDTH + 1))
        cls.blacklistFiles = []
        for part in (0, 1):
            fname = os.path.join(cls.tmpdir, f"blacklist_{part}.bed")
            with open(fname, "w") as fp:
                for chrom, start, end in cls.blacklist[part::2]:
                    fp.write(f"{chrom}\t{start}\t{end}\n")
            cls.blacklistFiles.append(fname)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.genome.close()
        shutil.rmtree(cls.tmpdir)

    def _tile(self, name: str, spacing: int, edge: int, chromArgs: list[str],
              blacklist: bool) -> list[Tile]:
        """Run tileGenome and return its tiles."""
        out = os.path.join(self.tmpdir, f"{name}.bed")
        args = ["--genome", _GENOME, "--input-length", str(_INPUT_LENGTH),
                "--output-length", str(_OUTPUT_LENGTH), "--chrom-edge-boundary", str(edge),
                "--spacing", str(spacing), "--output-bed", out] + chromArgs
        if blacklist:
            for fname in self.blacklistFiles:
                args += ["--blacklist", fname]
        _runTileGenome(args)
        return _readBed(out)

    def _checkInputsAreUsable(self, tiles: list[Tile], masks: dict[str, np.ndarray]) -> None:
        """Every tile is output-length wide and its whole input window is usable."""
        for chrom, start, end in tiles:
            self.assertEqual(end - start, _OUTPUT_LENGTH)
            self.assertGreaterEqual(start - _PAD, 0)
            window = masks[chrom][start - _PAD:end + _PAD]
            self.assertEqual(len(window), _INPUT_LENGTH)
            self.assertTrue(window.all(), f"input of {chrom}:{start}-{end} is not usable")

    def test_spacing_zero_covers_exactly_the_usable_output_bases(self) -> None:
        """--spacing 0 with two blacklists: tiles cover every possible output base, no more."""
        tiles = self._tile("spacing0", 0, _EDGE,
                           ["--allow-chrom", "chrI", "--allow-chrom", "chrIII"], True)
        self.assertEqual({t[0] for t in tiles}, {"chrI", "chrIII"})
        masks = {c: _usableMask(self.genome, c, _EDGE, self.blacklist)
                 for c in ("chrI", "chrIII")}
        self._checkInputsAreUsable(tiles, masks)
        for chrom, mask in masks.items():
            with self.subTest(chrom=chrom):
                expected = np.zeros(len(mask), dtype=bool)
                numExpected = 0
                for start, end in _runs(mask):
                    usable = (end - _PAD) - (start + _PAD)
                    if usable >= _OUTPUT_LENGTH:
                        expected[start + _PAD:end - _PAD] = True
                        numExpected += -(-usable // _OUTPUT_LENGTH)  # ceil
                covered = np.zeros(len(mask), dtype=bool)
                chromTiles = [t for t in tiles if t[0] == chrom]
                for _, start, end in chromTiles:
                    covered[start:end] = True
                np.testing.assert_array_equal(covered, expected)
                # With no gaps, ceil(usable / 1000) windows per stretch (the last one capped).
                self.assertEqual(len(chromTiles), numExpected)
                # The blacklist really did cut chrI and chrIII into several stretches.
                self.assertGreater(len(_runs(mask)), 5)

    def test_positive_spacing_and_end_caps(self) -> None:
        """--spacing 500: windows step by 1500, at most 500 bases left at a stretch's end."""
        spacing = 500
        tiles = self._tile("spacing500", spacing, _EDGE, ["--allow-chrom", "chrI"], True)
        mask = _usableMask(self.genome, "chrI", _EDGE, self.blacklist)
        self._checkInputsAreUsable(tiles, {"chrI": mask})
        stretches = [(s + _PAD, e - _PAD) for s, e in _runs(mask)
                     if (e - _PAD) - (s + _PAD) >= _OUTPUT_LENGTH]
        tails = []
        for lo, hi in stretches:
            inside = sorted((s, e) for _, s, e in tiles if lo <= s and e <= hi)
            with self.subTest(stretch=(lo, hi)):
                self.assertEqual(inside[0][0], lo)
                steps = [b[0] - a[0] for a, b in zip(inside[:-1], inside[1:])]
                self.assertTrue(all(s == _OUTPUT_LENGTH + spacing for s in steps[:-1]))
                tail = hi - inside[-1][1]
                if tail == 0:  # ended exactly, possibly by an end cap
                    if steps:
                        self.assertGreater(steps[-1], 0)
                        self.assertLessEqual(steps[-1], _OUTPUT_LENGTH + spacing)
                else:  # no cap: the next window would have started past the end
                    self.assertLessEqual(tail, spacing)
                    self.assertTrue(all(s == _OUTPUT_LENGTH + spacing for s in steps))
                tails.append(tail)
        # Both cases occur in this fixture (checked 2026-11-12), so both branches ran.
        self.assertIn(0, tails)
        self.assertTrue(any(t > 0 for t in tails))
        # Every tile was accounted for by some stretch.
        self.assertEqual(len(tiles), sum(1 for t in tiles for lo, hi in stretches
                                         if lo <= t[1] and t[2] <= hi))

    def test_all_chroms_drops_chromosomes_shorter_than_twice_the_edge(self) -> None:
        """--all-chroms with a 120 kb edge: chrI and chrM (< 240 kb) yield no windows."""
        edge = 120000
        tiles = self._tile("allChroms", 0, edge, ["--all-chroms"], False)
        lengths = dict(zip(self.genome.references, self.genome.lengths))
        expectedChroms = {c for c, n in lengths.items()
                          if (n - 2 * edge) - 2 * _PAD >= _OUTPUT_LENGTH}
        self.assertEqual({t[0] for t in tiles}, expectedChroms)
        self.assertNotIn("chrI", expectedChroms)
        self.assertNotIn("chrM", expectedChroms)
        self.assertIn("chrVI", expectedChroms)  # 270,161 bp: a 30 kb usable stretch
        masks = {c: _usableMask(self.genome, c, edge, []) for c in expectedChroms}
        self._checkInputsAreUsable(tiles, masks)
        for chrom in expectedChroms:
            chromTiles = sorted(t[1] for t in tiles if t[0] == chrom)
            self.assertEqual(chromTiles[0], edge + _PAD)

    def test_required_options_are_enforced(self) -> None:
        """Leaving out any option that has no default is a usage error (exit status 2)."""
        out = os.path.join(self.tmpdir, "missingOption.bed")
        full = {"--genome": _GENOME, "--input-length": str(_INPUT_LENGTH),
                "--output-length": str(_OUTPUT_LENGTH), "--chrom-edge-boundary": str(_EDGE),
                "--spacing": "0", "--output-bed": out}
        for missing in full:
            with self.subTest(missing=missing):
                args = [x for opt, val in full.items() if opt != missing for x in (opt, val)]
                proc = subprocess.run([sys.executable, _TOOL, "--all-chroms"] + args,
                                      capture_output=True, text=True, check=False,
                                      timeout=_TIMEOUT)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(f"the following arguments are required: {missing}",
                              proc.stderr)
                self.assertFalse(os.path.exists(out))

    def test_chromosome_options_are_required_and_exclusive(self) -> None:
        """Exactly one of --allow-chrom and --all-chroms: neither or both is a usage error."""
        out = os.path.join(self.tmpdir, "chromOptions.bed")
        common = ["--genome", _GENOME, "--input-length", str(_INPUT_LENGTH), "--output-length",
                  str(_OUTPUT_LENGTH), "--chrom-edge-boundary", str(_EDGE), "--spacing", "0",
                  "--output-bed", out]
        for chromArgs, message in (
                ([], "one of the arguments --allow-chrom --all-chroms is required"),
                (["--all-chroms", "--allow-chrom", "chrI"], "not allowed with argument")):
            with self.subTest(chromArgs=chromArgs):
                proc = subprocess.run([sys.executable, _TOOL] + common + chromArgs,
                                      capture_output=True, text=True, check=False,
                                      timeout=_TIMEOUT)
                self.assertEqual(proc.returncode, 2)
                self.assertIn(message, proc.stderr)
                self.assertFalse(os.path.exists(out))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
