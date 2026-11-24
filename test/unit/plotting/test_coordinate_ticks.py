#!/usr/bin/env python3
"""Check the genomic-axis tick math: getCoordinateTicks and its label-massaging helpers.

Made with an AI tool (Claude Code).

``getCoordinateTicks`` picks "nice" 1/2/5·10^n tick spacing, always includes the exact start
and end, and formats labels to strip redundant leading digits. The helpers ``replaceThousands``
and ``massageTickLabels`` are tested directly with hand-built label lists.

Run with::

    python -m unittest -v plotting.test_coordinate_ticks  # from test/unit
    python -m unittest discover -s test/unit              # whole suite, from repo root
"""
import unittest

from bpreveal.plotting import getCoordinateTicks
from bpreveal.internal.plotUtils import massageTickLabels, replaceThousands

import suiteSetup


class TestGetCoordinateTicks(unittest.TestCase):
    """Tick positions land on nice multiples, include the endpoints, and honor zeroOrigin."""

    def test_positions_and_endpoint_labels(self):
        """1000..2000 with ~5 ticks gives 200-spacing and full-number endpoint labels."""
        poses, labels = getCoordinateTicks(1000, 2000, 5, False)
        self.assertEqual(poses, [1000.0, 1200.0, 1400.0, 1600.0, 1800.0, 2000.0])
        # The endpoints are always the full coordinate (the massage loop never touches them).
        self.assertEqual(labels[0], "1,000")
        self.assertEqual(labels[-1], "2,000")
        self.assertEqual(len(poses), len(labels))

    def test_zero_origin_shifts_positions_only(self):
        """zeroOrigin subtracts start from every position but leaves the labels alone."""
        poses, labels = getCoordinateTicks(1000, 2000, 5, True)
        self.assertEqual(poses, [0.0, 200.0, 400.0, 600.0, 800.0, 1000.0])
        self.assertEqual(labels[0], "1,000")  # label still reads the true coordinate
        self.assertEqual(labels[-1], "2,000")

    def test_reverse_when_start_after_end(self):
        """start > end returns the ticks/labels reversed (descending)."""
        poses, labels = getCoordinateTicks(2000, 1000, 5, False)
        self.assertEqual(poses, [2000.0, 1800.0, 1600.0, 1400.0, 1200.0, 1000.0])
        self.assertEqual(labels[0], "2,000")
        self.assertEqual(labels[-1], "1,000")


class TestLabelMassaging(unittest.TestCase):
    """The label-prettifying helpers."""

    def test_replace_thousands_all(self):
        """When every interior label ends in ',000', all get the 'k' abbreviation."""
        self.assertEqual(
            replaceThousands(["1,000", "2,000", "3,000", "4,000"]),
            ["1k", "2k", "3k", "4k"])

    def test_replace_thousands_mixed_left_alone(self):
        """A single non-thousand interior label disables the 'k' rewrite entirely."""
        self.assertEqual(
            replaceThousands(["1,000", "2,500", "3,000"]),
            ["1,000", "2,500", "3,000"])

    def test_massage_strips_shared_leading_groups(self):
        """Interior labels sharing >1 comma-group with the prior label collapse to '’suffix'.

        Endpoints are never abbreviated.
        """
        got = massageTickLabels(
            ["180,924,000", "180,924,200", "180,924,400", "180,924,600"])
        self.assertEqual(got, ["180,924,000", "’200", "’400", "180,924,600"])


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
