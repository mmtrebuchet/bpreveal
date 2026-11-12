#!/usr/bin/env python3
"""Workflow test of makePisaFigure on real PISA data, with the tracks it is normally drawn with.

Made with an AI tool (Claude Code), 2026-11-12.

``makePisaFigure`` (0% coverage before this module) and the bigwig- and h5-reading paths of
``plotting.plotPisa`` / ``plotPisaGraph`` are exercised the way a user makes a PISA figure:

1. ``interpretPisa`` over a 300-bp window centred on an Abf1 site (chrII), using the
   manuscript's yeast MNase residual model;
2. ``makePredictions`` -> ``predictToBigwig`` (predicted 3' profile) and ``interpretFlat`` ->
   ``shapToBigwig`` (profile contribution scores) for the same locus;
3. ``makePisaFigure`` with one PISA plot and one PISA graph side by side, sequence from the
   genome fasta, importance drawn as a sequence logo, and the Abf1 bed as annotations.

Checks:
* makePisaFigure exits 0 and writes a png of exactly ``width·dpi × height·dpi`` pixels that is
  not blank and carries the documented metadata (bpreveal version, config).
* The same plot and graph configs drawn in-process (``plotting.plotPisa``/``plotPisaGraph``)
  produce their axes, and the PISA axes span the requested slices.
* The PISA graph actually draws lines. Its output slice must stay inside the PISA window,
  because a slice that runs off the edge is silently drawn from the wrong part of the matrix
  (reported to Charles; ``_GRAPH_OUTPUT_SLICE`` is chosen to stay inside).
* Biology: the Abf1 motif appears as a stripe of influence in the PISA matrix. The mean
  summed |PISA| (over output bases) of the motif's input bases is above the window's median
  input base (measured: see the test).

Figures for review: set ``BPREVEAL_TEST_FIGURE_DIR`` to a directory, and a copy of each
figure is saved there with a "made by an AI-written test" stamp in the image. With the variable
unset (the default), nothing is kept.

Not tested, because it is a known bug reported to Charles: ``output-pdf`` is never written
(``makePisaFigure`` saves ``output-png`` twice instead).

Fixtures: ``demoData/models/joint_0.75_residual.keras`` (input 3092, output 1000, 1 head x 2
tasks), ``demoData/sacCer3.fa``, ``demoData/abf1.bed``.
Cost: about 60-90 s on a GPU, mostly interpretPisa (300 bases x 10 shuffles).

Run with::

    python -m unittest -v plotting.test_make_pisa_figure  # from test/unit
    python -m unittest discover -s test/unit              # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")  # Intent: no display; must precede pyplot.
import matplotlib.image  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import suiteSetup  # noqa: E402

_BIN = os.path.join(suiteSetup.REPO_DIR, "bin")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_ABF1 = suiteSetup.demoDataPath("abf1.bed")
_MODEL = suiteSetup.demoDataPath("models", "joint_0.75_residual.keras")
_IN_LEN, _OUT_LEN = 3092, 1000
_CHROM = "chrII"
_WINDOW = 300            # PISA rows (explained output bases)
_SLICE = 200             # plotted input/output slice
_GRAPH_OUTPUT_SLICE = 240   # must stay <= 250 here: wider runs off the 300-bp window
_NUM_SHUFFLES = 10
_WIDTH, _HEIGHT, _DPI = 10, 5, 100
_TOOL_TIMEOUT = 900


def _run(args: list[str]) -> None:
    """Run ``bin/<args[0]>`` with the remaining arguments, raising on failure."""
    proc = subprocess.run([sys.executable, os.path.join(_BIN, args[0]), *args[1:]],
                          capture_output=True, text=True, check=False, timeout=_TOOL_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(f"{args[0]} exited {proc.returncode}\n{proc.stderr[-3000:]}")


def _runConfig(tool: str, config: dict, outDir: str) -> None:
    """Write a json config and run ``bin/<tool>`` on it."""
    fname = os.path.join(outDir, f"{tool}.json")
    with open(fname, "w") as fp:
        json.dump(config, fp, indent=2)
    _run([tool, fname])


def _firstAbf1Centre() -> int:
    """Centre of the first Abf1 site on _CHROM far enough from the ends for every window."""
    with open(_ABF1, "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            centre = (int(start) + int(end)) // 2
            if chrom == _CHROM and centre > 5000:
                return centre
    raise RuntimeError("no Abf1 site found")


def _keepForReview(pngFname: str, label: str) -> None:
    """If BPREVEAL_TEST_FIGURE_DIR is set, save a stamped copy of the png there."""
    outDir = os.environ.get("BPREVEAL_TEST_FIGURE_DIR")
    if not outDir:
        return
    os.makedirs(outDir, exist_ok=True)
    image = matplotlib.image.imread(pngFname)
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(width / 100, height / 100 + 0.4), dpi=100)
    ax = fig.add_axes((0, 0.4 / (height / 100 + 0.4), 1, 1 - 0.4 / (height / 100 + 0.4)))
    ax.imshow(image)
    ax.set_axis_off()
    fig.text(0.01, 0.01, "Rendered by test_make_pisa_figure.py, a test written with an AI "
             "tool (Claude Code). For human review of BPReveal plotting.", fontsize=9,
             color="darkred")
    fig.savefig(os.path.join(outDir, f"{label}.png"))
    plt.close(fig)


class TestMakePisaFigure(unittest.TestCase):
    """interpretPisa + track bigwigs -> makePisaFigure, plus the same configs in-process."""

    @classmethod
    def setUpClass(cls):
        """Generate the PISA h5 and the two bigwigs, then the figure."""
        cls.tmpdir = tempfile.mkdtemp()
        centre = _firstAbf1Centre()
        cls.windowStart = centre - _WINDOW // 2
        pisaBed = os.path.join(cls.tmpdir, "pisa.bed")
        with open(pisaBed, "w") as fp:
            fp.write(f"{_CHROM}\t{cls.windowStart}\t{cls.windowStart + _WINDOW}\tabf1_locus\n")
        trackBed = os.path.join(cls.tmpdir, "track.bed")
        with open(trackBed, "w") as fp:
            outStart = centre - _OUT_LEN // 2
            fp.write(f"{_CHROM}\t{outStart}\t{outStart + _OUT_LEN}\tabf1_locus\n")
        cls.pisaH5 = os.path.join(cls.tmpdir, "pisa.h5")
        common = {"model-file": _MODEL, "genome": _GENOME, "input-length": _IN_LEN,
                  "output-length": _OUT_LEN, "num-shuffles": _NUM_SHUFFLES,
                  "verbosity": "WARNING"}
        _runConfig("interpretPisa", {**common, "bed-file": pisaBed, "head-id": 0,
                                     "task-id": 0, "output-h5": cls.pisaH5}, cls.tmpdir)
        predH5 = os.path.join(cls.tmpdir, "preds.h5")
        _runConfig("makePredictions", {
            "genome": _GENOME, "bed-file": trackBed, "verbosity": "WARNING",
            "settings": {"output-h5": predH5, "batch-size": 4, "heads": 1,
                         "architecture": {"model-file": _MODEL, "input-length": _IN_LEN,
                                          "output-length": _OUT_LEN}}}, cls.tmpdir)
        cls.predBw = os.path.join(cls.tmpdir, "preds.bw")
        _run(["predictToBigwig", "--h5", predH5, "--bw", cls.predBw, "--head-id", "0",
              "--task-id", "0", "--mode", "profile", "--threads", "1"])
        flatH5 = os.path.join(cls.tmpdir, "flatCounts.h5")
        flatProfileH5 = os.path.join(cls.tmpdir, "flatProfile.h5")
        _runConfig("interpretFlat", {**common, "bed-file": trackBed, "heads": 1, "head-id": 0,
                                     "profile-task-ids": [0, 1], "profile-h5": flatProfileH5,
                                     "counts-h5": flatH5}, cls.tmpdir)
        cls.importanceBw = os.path.join(cls.tmpdir, "importance.bw")
        _run(["shapToBigwig", "--h5", flatProfileH5, "--bw", cls.importanceBw])

        coordinates = {"genome-fasta": _GENOME, "midpoint-offset": _WINDOW // 2,
                       "input-slice-width": _SLICE, "output-slice-width": _SLICE,
                       "genome-window-start": cls.windowStart, "genome-window-chrom": _CHROM}
        tracks = {"importance": {"bigwig-name": cls.importanceBw, "show-sequence": True},
                  "predictions": {"bigwig-name": cls.predBw, "show-sequence": False},
                  "annotations": {"bed-name": _ABF1, "name-colors": {"abf1": {"tol": 1}}}}
        cls.plotConfig = {"pisa": {"h5-name": cls.pisaH5}, "coordinates": coordinates,
                          **tracks,
                          "figure": {"left": 0.07, "bottom": 0.1, "width": 0.38,
                                     "height": 0.8, "color-span": 0.5}}
        cls.graphConfig = {"pisa": {"h5-name": cls.pisaH5},
                           "coordinates": {**coordinates,
                                           "output-slice-width": _GRAPH_OUTPUT_SLICE},
                           **tracks,
                           "figure": {"left": 0.56, "bottom": 0.1, "width": 0.4,
                                      "height": 0.8, "color-span": 0.5},
                           "min-value": 0.05}
        cls.png = os.path.join(cls.tmpdir, "figure.png")
        _runConfig("makePisaFigure", {"plot-configs": [cls.plotConfig],
                                      "graph-configs": [cls.graphConfig],
                                      "width": _WIDTH, "height": _HEIGHT, "dpi": _DPI,
                                      "output-png": cls.png, "verbosity": "WARNING"},
                   cls.tmpdir)
        _keepForReview(cls.png, "makePisaFigure_abf1_plot_and_graph")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def test_png_has_the_requested_size_and_is_not_blank(self):
        """width·dpi × height·dpi pixels, with real content."""
        image = matplotlib.image.imread(self.png)
        self.assertEqual(image.shape[:2], (_HEIGHT * _DPI, _WIDTH * _DPI))
        self.assertGreater(float(np.std(image[..., :3])), 0.05)

    def test_png_carries_the_documented_metadata(self):
        """The png text chunks hold the BPReveal version and the config."""
        import bpreveal   # noqa: PLC0415
        with Image.open(self.png) as im:
            text = im.text
        self.assertEqual(text.get("bpreveal_version"), bpreveal.__version__)
        self.assertIn("plot-configs", text.get("config", ""))

    def test_plot_and_graph_draw_in_process(self):
        """plotPisa / plotPisaGraph accept the same h5 + bigwig configs and return axes whose
        PISA panel spans the requested slice."""
        from bpreveal import plotting   # noqa: PLC0415
        fig = plt.figure(figsize=(_WIDTH, _HEIGHT), dpi=_DPI)
        try:
            plotResult = plotting.plotPisa(json.loads(json.dumps(self.plotConfig)), fig)
            graphResult = plotting.plotPisaGraph(json.loads(json.dumps(self.graphConfig)), fig)
            for result in (plotResult, graphResult):
                self.assertIn("axes", result)
            # A graph draws one PathPatch per line above min-value. Zero (or a handful) means
            # the slice ran off the data and was silently mangled (reported bug, see the
            # module docstring), so a valid config must draw many.
            self.assertGreater(len(graphResult["axes"]["pisa"].patches), 1000)
            pisaAx = plotResult["axes"]["pisa"]
            xlo, xhi = sorted(pisaAx.get_xlim())
            self.assertAlmostEqual(xhi - xlo, _SLICE, delta=1)
        finally:
            plt.close(fig)

    def test_abf1_motif_is_a_stripe_of_influence(self):
        """In the sheared PISA matrix (rows = explained output bases, columns = input bases
        in window coordinates), the 15 motif columns carry more total |influence| than a
        typical column. Measured 1.68x the median column (teak, 2026-11-12). At this locus
        other features (e.g. ~30 bp upstream) are comparably strong for the 3' track, so the
        bound is modest; it still fails if the PISA columns are misregistered by more than
        the motif width."""
        from bpreveal import utils   # noqa: PLC0415
        pisa = utils.loadPisa(self.pisaH5)
        self.assertEqual(pisa.shape, (_WINDOW, _WINDOW))
        influence = np.sum(np.abs(pisa.astype(np.float64)), axis=0)
        motif = influence[_WINDOW // 2 - 7:_WINDOW // 2 + 8]
        ratio = motif.mean() / np.median(influence)
        self.assertGreater(ratio, 1.3, f"motif/median column influence {ratio:.2f}")


load_tests = suiteSetup.subprocessLoadTests()


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
