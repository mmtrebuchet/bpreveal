#!/usr/bin/env python3
"""Workflow tests for ``src/tools/shiftPisa.py``, which slides PISA data along the output axis.

Made with an AI tool (Claude Code), 2026-11-12.

shiftPisa has no ``bin/`` entry, so it is run as ``python src/tools/shiftPisa.py ...``.

What a shift by Δ is supposed to mean (worked out from the PISA layout, not from the tool):
row ``r`` of a PISA file explains output base ``coords_base[r]``, and column ``c`` is the
input base ``rfStart(r) + c`` with ``rfStart(r) = coords_base[r] - 1046`` (receptive field
2093 for the 3092 -> 1000 demo model). After shifting by Δ, row ``r`` must hold the
contributions to output base ``coords_base[r] + Δ`` - i.e. the 3' endpoint 79 bp to the right
of a dyad for the MNase +79 - while staying in row ``r``'s genomic input frame, so that the
unshifted ``sequence`` dataset still lies under it. The reference below looks the source row
up by genomic coordinate and checks the frame against the stored one-hot sequences and
against the genome (pysam).

Fixtures: ``demoData/pisa_006allReb1_3.h5`` and ``_5.h5`` (real PISA from BPReveal 5.2.2; the
3' and 5' endpoint tasks of a yeast MNase model). They were run on a fasta of 4000 windows
that tile chrII one base apart (row 0's receptive field starts at chrII:76750; found in
setUpClass by searching the genome), so their rows are consecutive bases. The tests use the
first 400 rows (~7 MB per file), written once without coordinates (as the originals are) and
once with their true genomic coordinates, as a bed-based ``interpretPisa`` run would store
them. A third file skips 50 bases in the middle, like a bed-based run over two regions, and a
fourth relabels its second half as chrIII, to exercise the chromosome-change mask.
``demoData/sacCer3.fa`` checks the sequence frame.

``--mnase`` is checked on the files with and without coordinates against the same
by-coordinate reference: the rows are consecutive bases either way, so the first 80 and last
79 rows, where one of the shifted strands has no data, must be masked in both. (Edited
2026-12-09 with Claude Code, claude-opus-5-5: the no-coordinates case was added once the bug
that left those rows half-filled was fixed.)

Run with::

    python -m unittest -v tools.test_shiftPisa   # from test/unit
    python -m unittest discover -s test/unit     # whole suite, from repo root
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
import pysam

from bpreveal.tools import shiftPisa

import suiteSetup

_PISA3 = suiteSetup.demoDataPath("pisa_006allReb1_3.h5")
_PISA5 = suiteSetup.demoDataPath("pisa_006allReb1_5.h5")
_GENOME = suiteSetup.demoDataPath("sacCer3.fa")
_SHIFT_PISA = os.path.join(suiteSetup.REPO_DIR, "src", "tools", "shiftPisa.py")

_CHROM = "chrII"
_RF = 2093                # receptive field = 3092 - 1000 + 1
_HALF_RF = 1046           # (3092 - 1000) // 2: output base = receptive-field start + 1046
_NUM_ROWS = 400
_SHIFT3 = 79              # --mnase: the 3' file is shifted by +79 ...
_SHIFT5 = -80             # ... and the 5' file by -80
_GAP_ROWS = np.concatenate([np.arange(0, 200), np.arange(250, 450)])  # 50-base hole
_TIMEOUT = 600


def _oneHot(seq: str) -> np.ndarray:
    """One-hot encode an ACGT string (A, C, G, T columns), independently of BPReveal.

    :param seq: The sequence (any case).
    :return: A ``(len(seq), 4)`` uint8 array.
    """
    lut = {"A": 0, "C": 1, "G": 2, "T": 3}
    out = np.zeros((len(seq), 4), dtype=np.uint8)
    for i, base in enumerate(seq.upper()):
        out[i, lut[base]] = 1
    return out


def _writePisaSlice(src: str, dst: str, rows: np.ndarray,
                    coordsBase: np.ndarray | None, chromIdx: np.ndarray,
                    chromNames: list[str], chromSizes: list[int]) -> None:
    """Copy some rows of a real PISA file into a new PISA-format file.

    :param src: The PISA hdf5 to read.
    :param dst: The file to write.
    :param rows: Ascending row indexes of ``src`` to copy.
    :param coordsBase: If given, the output base of each copied row; then ``coords_base``,
        ``coords_chrom``, ``chrom_names`` and ``chrom_sizes`` are written as
        ``interpretPisa`` does for bed input. If None, the file has no coordinates.
    :param chromIdx: Per copied row, the index of its chromosome in ``chromNames``
        (``coords_chrom``).
    :param chromNames: Chromosome names of the genome, in fasta order.
    :param chromSizes: Their lengths.
    """
    with h5py.File(src, "r") as inp, h5py.File(dst, "w") as out:
        for name in ("shap", "sequence"):
            out.create_dataset(name, data=np.array(inp[name][rows]),
                               chunks=(128,) + inp[name].shape[1:], compression="gzip")
        out.create_dataset("input_predictions", data=np.array(inp["input_predictions"][rows]))
        out.create_dataset("shuffle_predictions",
                           data=np.array(inp["shuffle_predictions"][rows]))
        out.create_dataset("descriptions", data=np.array(inp["descriptions"][rows]),
                           dtype=h5py.string_dtype())
        if coordsBase is not None:
            out.create_dataset("chrom_names", data=chromNames, dtype=h5py.string_dtype())
            out.create_dataset("chrom_sizes", data=chromSizes, dtype="u4")
            out.create_dataset("coords_chrom", data=chromIdx, dtype="u1")
            out.create_dataset("coords_base", data=coordsBase, dtype="u4")


def _runShiftPisa(args: list[str]) -> None:
    """Run ``src/tools/shiftPisa.py`` with the given arguments, raising on failure.

    :param args: Command-line arguments, e.g. ``["--pisa", f, "--amount", "79", "--out", o]``.
    """
    proc = subprocess.run([sys.executable, _SHIFT_PISA] + args, capture_output=True,
                          text=True, check=False, timeout=_TIMEOUT)
    if proc.returncode != 0:
        raise AssertionError(f"shiftPisa exited {proc.returncode}\n{proc.stderr[-3000:]}")


def _load(fname: str) -> dict[str, np.ndarray]:
    """Read the datasets of a PISA file that the tests look at (shap as float32)."""
    with h5py.File(fname, "r") as fp:
        ret = {k: np.array(fp[k]) for k in fp.keys() if isinstance(fp[k], h5py.Dataset)}
    ret["shap"] = ret["shap"].astype(np.float32)
    return ret


def _expectedShift(orig: dict[str, np.ndarray], bases: np.ndarray,
                   delta: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference result of shifting a single PISA file by ``delta``, by genomic coordinate.

    Row ``r`` gets the data of the row whose output base is ``bases[r] + delta``; that row's
    receptive field starts ``delta`` bases further along, so its column ``k`` is this row's
    column ``k + delta``. Columns with no data and rows whose source base is absent are 0.

    :param orig: The input file, from :func:`_load`.
    :param bases: Output base of every row of the input (consecutive or not).
    :param delta: The shift.
    :return: ``(shap, inputPredictions, sourceRow)``; ``sourceRow[r]`` is -1 for no source.
    """
    rowOfBase = {int(b): i for i, b in enumerate(bases)}
    shap = np.zeros_like(orig["shap"])
    preds = np.zeros_like(orig["input_predictions"])
    source = np.full(len(bases), -1)
    for r, base in enumerate(bases):
        s = rowOfBase.get(int(base) + delta)
        if s is None:
            continue
        source[r] = s
        preds[r] = orig["input_predictions"][s]
        if delta >= 0:
            shap[r, delta:] = orig["shap"][s, :_RF - delta]
        else:
            shap[r, :_RF + delta] = orig["shap"][s, -delta:]
    return shap, preds, source


class TestShiftPisa(unittest.TestCase):
    """shiftPisa --amount and --mnase on real yeast MNase PISA data."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        with pysam.FastaFile(_GENOME) as genome:
            chromNames = list(genome.references)
            chromSizes = list(genome.lengths)
            chromSeq = genome.fetch(_CHROM).upper()
        with h5py.File(_PISA3, "r") as fp:
            row0 = np.array(fp["sequence"][0])
        row0Seq = "".join("ACGT"[k] for k in np.argmax(row0, axis=1))
        # Locate the fixture in the genome; it must occur exactly once.
        cls.rfStart0 = chromSeq.find(row0Seq)
        assert cls.rfStart0 >= 0 and chromSeq.find(row0Seq, cls.rfStart0 + 1) < 0
        cls.chromSeq = chromSeq
        cls.files = {}
        base0 = cls.rfStart0 + _HALF_RF
        allRows = np.arange(_NUM_ROWS)
        for strand, src in (("3", _PISA3), ("5", _PISA5)):
            chrII = np.full(_NUM_ROWS, chromNames.index(_CHROM))
            switch = chrII.copy()
            switch[200:] = chromNames.index("chrIII")
            for kind, rows, withCoords, chroms in (("nocoords", allRows, False, chrII),
                                                   ("coords", allRows, True, chrII),
                                                   ("gap", _GAP_ROWS, True, chrII),
                                                   ("chromSwitch", allRows, True, switch)):
                fname = os.path.join(cls.tmpdir, f"{kind}_{strand}.h5")
                _writePisaSlice(src, fname, rows, base0 + rows if withCoords else None,
                                chroms, chromNames, chromSizes)
                cls.files[kind, strand] = fname
        cls.bases = base0 + allRows
        cls.gapBases = base0 + _GAP_ROWS

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def _shift(self, kind: str, strand: str, amount: int) -> dict[str, np.ndarray]:
        """Run ``--amount`` on one fixture file and load the result."""
        out = os.path.join(self.tmpdir, f"out_{kind}_{strand}_{amount}.h5")
        if not os.path.exists(out):
            _runShiftPisa(["--pisa", self.files[kind, strand], "--amount", str(amount),
                           "--out", out])
        return _load(out)

    def test_positive_shift_matches_genomic_reference(self) -> None:
        """--amount 79 on the 3' file: row r explains base r+79, in row r's input frame."""
        orig = _load(self.files["coords", "3"])
        out = self._shift("coords", "3", _SHIFT3)
        expShap, expPreds, source = _expectedShift(orig, self.bases, _SHIFT3)
        self.assertEqual(int(np.sum(source < 0)), _SHIFT3)  # the last 79 rows have no source
        np.testing.assert_array_equal(out["shap"], expShap)  # a pure copy: exact
        np.testing.assert_array_equal(out["input_predictions"], expPreds)
        valid = source >= 0
        np.testing.assert_array_equal(out["shuffle_predictions"][valid],
                                      orig["shuffle_predictions"][source[valid]])
        self.assertFalse(np.any(out["shuffle_predictions"][~valid]))
        # Frame check with the data itself: the bases under the moved scores (the source
        # row's sequence) are the bases of the unshifted sequence kept in row r.
        for r in np.flatnonzero(valid)[::37]:
            np.testing.assert_array_equal(orig["sequence"][source[r], :_RF - _SHIFT3],
                                          out["sequence"][r, _SHIFT3:])

    def test_negative_shift_matches_genomic_reference(self) -> None:
        """--amount -80 on the 5' file: row r explains base r-80; first 80 rows are empty."""
        orig = _load(self.files["coords", "5"])
        out = self._shift("coords", "5", _SHIFT5)
        expShap, expPreds, source = _expectedShift(orig, self.bases, _SHIFT5)
        self.assertEqual(np.flatnonzero(source < 0).tolist(), list(range(-_SHIFT5)))
        np.testing.assert_array_equal(out["shap"], expShap)
        np.testing.assert_array_equal(out["input_predictions"], expPreds)
        self.assertFalse(np.any(out["shap"][:, _RF + _SHIFT5:]))  # columns with no data

    def test_sequence_and_metadata_are_copied_unchanged(self) -> None:
        """The one-hot sequence (still the genome at rfStart(r)) and coordinates are kept."""
        orig = _load(self.files["coords", "3"])
        out = self._shift("coords", "3", _SHIFT3)
        for name in ("sequence", "coords_base", "coords_chrom", "chrom_names", "chrom_sizes",
                     "descriptions"):
            np.testing.assert_array_equal(out[name], orig[name], err_msg=name)
        for r in (0, 123, _NUM_ROWS - 1):
            start = self.rfStart0 + r
            np.testing.assert_array_equal(out["sequence"][r],
                                          _oneHot(self.chromSeq[start:start + _RF]))

    def test_output_records_its_inputs(self) -> None:
        """The output's ``metadata`` group records the input file, shift and input config.

        The config is the ``config`` attribute of the input's own ``metadata`` group, as
        interpretPisa writes it.
        """
        src = os.path.join(self.tmpdir, "withMetadata_3.h5")
        shutil.copyfile(self.files["coords", "3"], src)
        config = '{"heads": "a stand-in for the interpretPisa config"}'
        with h5py.File(src, "a") as fp:
            fp.create_group("metadata").attrs["config"] = config
        out = os.path.join(self.tmpdir, "out_withMetadata_3.h5")
        _runShiftPisa(["--pisa", src, "--amount", str(_SHIFT3), "--out", out])
        with h5py.File(out, "r") as fp:
            attrs = dict(fp["metadata"].attrs)
        self.assertEqual(attrs["input_files"], str([src]))
        self.assertEqual(attrs["shifts"], str([_SHIFT3]))
        self.assertEqual(attrs["source_configs"], str([config]))
        self.assertIn("bpreveal_version", attrs)

    def test_without_coordinates_single_file_gives_same_scores(self) -> None:
        """A fasta-style file (no coords) shifts the same; rows off the end stay zero."""
        withCoords = self._shift("coords", "3", _SHIFT3)
        without = self._shift("nocoords", "3", _SHIFT3)
        np.testing.assert_array_equal(without["shap"], withCoords["shap"])
        np.testing.assert_array_equal(without["input_predictions"],
                                      withCoords["input_predictions"])
        self.assertNotIn("coords_base", without)

    def test_coordinate_gap_masks_rows_that_would_cross_it(self) -> None:
        """Rows whose shifted source lies across a coordinate discontinuity are zeroed.

        The gap file has rows for bases B..B+199 and B+250..B+449 (row index 0-199, 200-399).
        With +79, rows 0-120 and 200-320 have their source 79 rows further on in the same
        block. Rows 121-199 would reach across the hole and rows 321-399 off the end; per
        ``getMask``'s docstring, values near a discontinuity are masked out, so these rows
        are all zero (shap and predictions). Note that for rows 171-199 the right source
        base does exist (at rows 200-228); the tool masks them rather than fetching it.
        """
        orig = _load(self.files["gap", "3"])
        out = self._shift("gap", "3", _SHIFT3)
        masked = np.r_[121:200, 321:400]
        kept = np.r_[0:121, 200:321]
        rowAbs = np.abs(out["shap"]).sum(axis=(1, 2))
        self.assertFalse(np.any(rowAbs[masked]))
        self.assertFalse(np.any(out["input_predictions"][masked]))
        self.assertTrue(np.all(rowAbs[kept] > 0))
        expShap, expPreds, _ = _expectedShift(orig, self.gapBases, _SHIFT3)
        np.testing.assert_array_equal(out["shap"][kept], expShap[kept])
        np.testing.assert_array_equal(out["input_predictions"][kept], expPreds[kept])

    def test_chromosome_change_masks_rows_that_would_cross_it(self) -> None:
        """A change of ``coords_chrom`` is a discontinuity too, even with consecutive bases.

        The chromSwitch file labels rows 0-199 chrII and rows 200-399 chrIII while
        ``coords_base`` keeps counting up, as two bed regions on different chromosomes
        could. With +79, rows 121-199 would take their source from the other chromosome and
        rows 321-399 run off the end, so exactly those are zeroed; the rest are unchanged.
        """
        out = self._shift("chromSwitch", "3", _SHIFT3)
        same = self._shift("coords", "3", _SHIFT3)
        masked = np.r_[121:200, 321:400]
        kept = np.r_[0:121, 200:321]
        self.assertFalse(np.any(out["shap"][masked]))
        self.assertFalse(np.any(out["input_predictions"][masked]))
        np.testing.assert_array_equal(out["shap"][kept], same["shap"][kept])
        np.testing.assert_array_equal(out["input_predictions"][kept],
                                      same["input_predictions"][kept])

    def test_mnase_mode_averages_the_two_aligned_strands(self) -> None:
        """--mnase = mean of 3' shifted +79 and 5' shifted -80, masked where either is empty."""
        self._checkMnase("coords")

    def test_mnase_mode_without_coordinates(self) -> None:
        """--mnase on fasta-style files: the same result, edge rows masked by position alone."""
        self._checkMnase("nocoords")

    def _checkMnase(self, kind: str) -> None:
        """Run --mnase on one kind of fixture and compare with the by-coordinate reference.

        :param kind: ``"coords"`` or ``"nocoords"``. Both hold consecutive bases, so the
            reference uses ``self.bases`` for either.
        """
        orig3 = _load(self.files[kind, "3"])
        orig5 = _load(self.files[kind, "5"])
        outF = os.path.join(self.tmpdir, f"out_mnase_{kind}.h5")
        _runShiftPisa(["--mnase", "--pisa3", self.files[kind, "3"], "--pisa5",
                       self.files[kind, "5"], "--out", outF])
        out = _load(outF)
        e3, p3, s3 = _expectedShift(orig3, self.bases, _SHIFT3)
        e5, p5, s5 = _expectedShift(orig5, self.bases, _SHIFT5)
        both = (s3 >= 0) & (s5 >= 0)
        self.assertEqual(np.flatnonzero(both).tolist(), list(range(80, _NUM_ROWS - 79)))
        exp = np.zeros_like(e3)
        cols = slice(_SHIFT3, _RF + _SHIFT5)  # columns where both strands have data
        exp[both, cols] = (e3[both, cols] + e5[both, cols]) / 2
        # The average is rounded to float16 when it is stored.
        np.testing.assert_allclose(out["shap"], exp, rtol=1e-3, atol=1e-7)
        self.assertFalse(np.any(out["shap"][~both]))
        np.testing.assert_allclose(out["input_predictions"][both],
                                   (p3[both] + p5[both]) / 2, rtol=1e-6)
        self.assertFalse(np.any(out["input_predictions"][~both]))

    def test_mnase_shifts_align_the_two_endpoint_strands(self) -> None:
        """Biology: +79 / -80 brings the 3' and 5' PISA maps onto a common (dyad) frame.

        An MNase fragment's two ends are ~159 bp apart, so the model's 3' and 5' logits are
        most alike when the 3' track is read 79 + 80 = 159 bp further right. Measured on these
        files (2026-11-12): the lag maximising the Pearson correlation of the two
        ``input_predictions`` tracks over all 4000 rows is 159 (r = 0.932; r = 0.56 at lag 0),
        and, over the 400-row slice, the base-summed PISA maps (rows and columns where both
        shifted maps have data) correlate at r = 0.88 after the shifts and 0.08 before.
        """
        with h5py.File(_PISA3, "r") as f3, h5py.File(_PISA5, "r") as f5:
            pred3 = np.array(f3["input_predictions"], dtype=np.float64)
            pred5 = np.array(f5["input_predictions"], dtype=np.float64)
        corrs = {lag: np.corrcoef(pred3[lag:], pred5[:len(pred5) - lag])[0, 1]
                 for lag in range(0, 301)}
        bestLag = max(corrs, key=corrs.get)
        self.assertLessEqual(abs(bestLag - (_SHIFT3 - _SHIFT5)), 3)

        out3 = self._shift("nocoords", "3", _SHIFT3)["shap"].sum(axis=2)
        out5 = self._shift("nocoords", "5", _SHIFT5)["shap"].sum(axis=2)
        rows = slice(-_SHIFT5, _NUM_ROWS - _SHIFT3)
        cols = slice(_SHIFT3, _RF + _SHIFT5)
        after = np.corrcoef(out3[rows, cols].ravel(), out5[rows, cols].ravel())[0, 1]
        in3 = _load(self.files["nocoords", "3"])["shap"].sum(axis=2)
        in5 = _load(self.files["nocoords", "5"])["shap"].sum(axis=2)
        before = np.corrcoef(in3[rows, cols].ravel(), in5[rows, cols].ravel())[0, 1]
        self.assertGreater(after, 0.75)
        self.assertLess(before, 0.3)

    def test_zero_amount_is_refused(self) -> None:
        """--amount 0 exits with an error and writes no output file."""
        out = os.path.join(self.tmpdir, "out_zero.h5")
        proc = subprocess.run([sys.executable, _SHIFT_PISA, "--pisa", self.files["coords", "3"],
                               "--amount", "0", "--out", out], capture_output=True, text=True,
                              check=False, timeout=_TIMEOUT)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("At least one shift must be nonzero.", proc.stderr)
        self.assertFalse(os.path.exists(out))

    def test_one_zero_shift_next_to_a_nonzero_one(self) -> None:
        """Shifts [0, -80] in doShift: the 3' file as it is, averaged with the shifted 5' file.

        Rows and columns where the shifted 5' file has no data are masked, as in --mnase.
        All-zero shifts raise ValueError before any file is opened.
        """
        f3, f5 = self.files["coords", "3"], self.files["coords", "5"]
        outF = os.path.join(self.tmpdir, "out_zero_and_minus80.h5")
        with self.assertRaises(ValueError):
            shiftPisa.doShift([f3, f5], [0, 0], outF)
        self.assertFalse(os.path.exists(outF))
        shiftPisa.doShift([f3, f5], [0, _SHIFT5], outF)
        out = _load(outF)
        e3, p3, s3 = _expectedShift(_load(f3), self.bases, 0)
        e5, p5, s5 = _expectedShift(_load(f5), self.bases, _SHIFT5)
        both = (s3 >= 0) & (s5 >= 0)
        self.assertEqual(np.flatnonzero(both).tolist(), list(range(-_SHIFT5, _NUM_ROWS)))
        exp = np.zeros_like(e3)
        cols = slice(0, _RF + _SHIFT5)  # columns where both files have data
        exp[both, cols] = (e3[both, cols] + e5[both, cols]) / 2
        # The average is rounded to float16 when it is stored.
        np.testing.assert_allclose(out["shap"], exp, rtol=1e-3, atol=1e-7)
        self.assertFalse(np.any(out["shap"][~both]))
        np.testing.assert_allclose(out["input_predictions"][both],
                                   (p3[both] + p5[both]) / 2, rtol=1e-6)
        self.assertFalse(np.any(out["input_predictions"][~both]))


load_tests = suiteSetup.subprocessLoadTests(tags={"slow"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
