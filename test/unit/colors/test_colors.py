#!/usr/bin/env python3
"""Check bpreveal.colors.parseSpec turns each color-spec form into the right rgb(a) tuple.

Made with an AI tool (Claude Code).

Palette expectations are derived from the published Paul Tol / Wong / IBM RGB values
(``value / 255``), independent of the module's own tuples.

Edited 2026-11-19 with Claude Code (Opus 5.5): the palette tests now expect ``value / 255``
(``colors._toFractions`` switched from /256 to /255 in 2d10a41, review item P-out2), and a
full-intensity channel (255) must map to exactly 1.0.

Run with::

    python -m unittest -v colors.test_colors  # from test/unit
    python -m unittest discover -s test/unit  # whole suite, from repo root
"""
import unittest

import matplotlib.colors as mplcolors

from bpreveal import colors

import suiteSetup


class TestParseSpec(unittest.TestCase):
    """Each documented color-spec shape maps to the expected rgb/rgba tuple."""

    def test_rgb_tuple_passthrough(self):
        """A bare 3-tuple is returned unchanged as rgb."""
        self.assertEqual(colors.parseSpec((0.1, 0.2, 0.3)), (0.1, 0.2, 0.3))

    def test_rgb_dict(self):
        """{'rgb': (...)} is returned as rgb."""
        self.assertEqual(colors.parseSpec({"rgb": (0.1, 0.2, 0.3)}), (0.1, 0.2, 0.3))

    def test_rgba_dict(self):
        """{'rgba': (...)} preserves channel order (unlike the bare 4-tuple path — see below)."""
        self.assertEqual(colors.parseSpec({"rgba": (0.1, 0.2, 0.3, 0.4)}), (0.1, 0.2, 0.3, 0.4))

    def test_tol_palette_index(self):
        """{'tol': n} indexes the Tol muted palette (value/255 of the published RGB)."""
        self.assertEqual(colors.parseSpec({"tol": 0}), (51 / 255, 34 / 255, 136 / 255))

    def test_tol_light_palette_index(self):
        """{'tol-light': n} indexes the Tol light palette; 255 maps to exactly 1.0."""
        self.assertEqual(colors.parseSpec({"tol-light": 0}), (153 / 255, 221 / 255, 1.0))

    def test_wong_palette_index(self):
        """{'wong': n} indexes the Wong palette."""
        self.assertEqual(colors.parseSpec({"wong": 1}), (230 / 255, 159 / 255, 0.0))

    def test_ibm_palette_index(self):
        """{'ibm': n} indexes the IBM palette; 255 maps to exactly 1.0."""
        self.assertEqual(colors.parseSpec({"ibm": 0}), (100 / 255, 143 / 255, 1.0))

    def test_string_spec_uses_matplotlib(self):
        """A string spec is resolved by matplotlib.colors.to_rgb (regression for ed39522)."""
        self.assertEqual(colors.parseSpec("red"), mplcolors.to_rgb("red"))
        self.assertEqual(colors.parseSpec("#00ff00"), mplcolors.to_rgb("#00ff00"))

    def test_invalid_spec_raises(self):
        """An unrecognized spec raises ValueError."""
        with self.assertRaises(ValueError):
            colors.parseSpec({"not-a-palette": 3})

    def test_bare_rgba_tuple_preserves_order(self):
        """A bare 4-tuple passes rgba through unchanged.

        Regression test for the G/B channel swap fixed in 5.3.0 (commit 90e304f): the branch
        used to read ``case (r, b, g, a)``. Distinct values in every channel so any swap shows.
        """
        self.assertEqual(colors.parseSpec((0.1, 0.2, 0.3, 0.4)), (0.1, 0.2, 0.3, 0.4))


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
