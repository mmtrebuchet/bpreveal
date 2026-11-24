#!/usr/bin/env python3
"""Check how the interpretation savers write the per-sample ``descriptions`` dataset.

Made with an AI tool (Claude Code), 2026-11-03, for BPReveal 5.3.0 (commit 1353dc2).

``FlatH5Saver`` (interpretFlat) and ``PisaH5Saver`` (interpretPisa) collect one description per
sample, i.e. the bed name column or the fasta ``>`` line, and write them in ``done()``. The
5.3.0 contract (``doc/text/breakingChanges.rst``):

* ``descriptions`` has shape ``(numSamples,)`` and ``descriptions[i]`` belongs to sample ``i``,
  whatever order the results arrive in (the batchers return them out of order).
* It is a fixed-length UTF-8 string dataset with gzip compression. There is no
  ``description_index`` (an unreleased e887f1c layout had one).

Two regressions this pins, both found in 2620d97 and fixed in 1353dc2:

* The fixed length was sized in *characters*, while ``h5py.string_dtype(length=)`` counts
  *bytes*. Non-ASCII names were silently truncated, and a cut through a multi-byte character
  made ``.asstr()`` raise UnicodeDecodeError for the whole dataset.
* All-empty descriptions (e.g. a fasta whose headers are bare ``>``) asked for
  ``length=0``, and ``done()`` raised "Size must be positive" at the end of the run.

The savers are driven directly (``construct`` / ``add`` / ``done``) with hand-built ``Result``
objects, the way ``_saverThread`` drives them, so no model or GPU is needed. The descriptions
are synthetic because they are the data under test; the shap/sequence arrays are random
filler. The end-to-end bed-name path is covered by ``test_pipeline_smoke``.

Run with::

    python -m unittest -v interpretUtils.test_description_savers  # from test/unit
    python -m unittest discover -s test/unit                      # whole suite, from repo root
"""
import os
import random
import tempfile
import unittest

import h5py
import numpy as np

from bpreveal.internal import interpretUtils as iu

import suiteSetup

_WIDTH = 8          # Stand-in receptive field (PISA) / input length (flat).
_NUM_SHUFFLES = 2   # PISA only: shuffle_predictions has shape (numSamples, _NUM_SHUFFLES).


def _results(descriptions: list[str], seed: int = 0) -> list[iu.Result]:
    """One Result per description (sample i gets descriptions[i]), in shuffled order."""
    rng = np.random.default_rng(seed)
    ret = []
    for i, desc in enumerate(descriptions):
        oneHot = np.eye(4, dtype=np.uint8)[rng.integers(0, 4, _WIDTH)]
        query = iu.Query(oneHot, None, i, desc)
        ret.append(iu.Result(np.float32(rng.normal()),
                             rng.normal(size=_NUM_SHUFFLES).astype(np.float32),
                             query,
                             rng.normal(size=(_WIDTH, 4)).astype(np.float32)))
    random.Random(seed).shuffle(ret)
    return ret


class TestDescriptionSavers(unittest.TestCase):
    """Both savers, via subTest, on each description edge case."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self._tmp.cleanup)

    def _save(self, kind: str, descriptions: list[str]) -> str:
        """Run one saver over the descriptions; return the output file name."""
        fname = os.path.join(self._tmp.name, f"{kind}.h5")
        if kind == "pisa":
            saver = iu.PisaH5Saver(fname, len(descriptions), _NUM_SHUFFLES, _WIDTH)
        else:
            saver = iu.FlatH5Saver(fname, len(descriptions), _WIDTH)
        saver.construct()
        for result in _results(descriptions):
            saver.add(result)
        saver.done()
        return fname

    def _roundTrip(self, descriptions: list[str]) -> None:
        """Both savers must store exactly these descriptions, row for row."""
        for kind in ("pisa", "flat"):
            with self.subTest(saver=kind):
                with h5py.File(self._save(kind, descriptions), "r") as fp:
                    self.assertNotIn("description_index", fp)
                    stored = list(fp["descriptions"].asstr()[()])
                self.assertEqual(stored, descriptions)

    def test_descriptions_follow_the_sample_index(self):
        """Row i holds sample i's description, though results arrive shuffled."""
        self._roundTrip(["alice"] * 3 + ["bob"] * 2 + ["carol"])

    def test_storage_is_fixed_length_utf8_with_gzip(self):
        """The documented 5.3.0 encoding: fixed-length UTF-8, gzip, shape (numSamples,)."""
        for kind in ("pisa", "flat"):
            with self.subTest(saver=kind):
                with h5py.File(self._save(kind, ["alice", "bob"]), "r") as fp:
                    ds = fp["descriptions"]
                    info = h5py.check_string_dtype(ds.dtype)
                    self.assertEqual(ds.shape, (2,))
                    self.assertIsNotNone(info.length, "descriptions is variable-length")
                    self.assertEqual(info.encoding, "utf-8")
                    self.assertEqual(ds.compression, "gzip")

    def test_multibyte_names_are_not_truncated(self):
        """The fixed length is sized in UTF-8 bytes, so non-ASCII names survive intact.

        ``"promoter_β"`` is 10 characters but 11 bytes and ends in the multi-byte character.
        Sized by characters, it was stored as ``b"promoter_\\xce"`` and ``.asstr()`` raised.
        ``"β-globin"`` (8 characters, 9 bytes) lost its last letter.
        """
        with self.subTest(case="multibyte character at the end"):
            self._roundTrip(["promoter_β", "promoter_β", "abc"])
        with self.subTest(case="multibyte character in the middle"):
            self._roundTrip(["β-globin", "abc"])

    def test_all_empty_descriptions_are_written(self):
        """All-empty descriptions (bare ``>`` fasta headers) no longer crash ``done()``."""
        self._roundTrip(["", "", ""])


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
