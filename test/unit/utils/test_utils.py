#!/usr/bin/env python3
"""Check bpreveal.utils.oneHotEncode / oneHotDecode against the behavior documented in utils.py.

Made with an AI tool (Claude Code).

This replaced an old print-only script (``runTest.py``, now deleted): failures raise, so
the suite returns a nonzero exit code and can gate CI. Run with::

    python -m unittest -v utils.test_utils    # from test/unit
    python -m unittest discover -s test/unit  # whole suite, from repo root
"""
import unittest

import numpy as np

from bpreveal.utils import oneHotDecode, oneHotEncode

import suiteSetup


class TestOneHotRoundTrip(unittest.TestCase):
    """oneHotDecode(oneHotEncode(seq)) should recover the original sequence."""

    def test_roundtrip(self):
        """A plain uppercase sequence survives an encode/decode roundtrip."""
        seq = "ACGTTTT"
        encoded = oneHotEncode(seq)
        self.assertEqual(encoded.shape, (len(seq), 4))
        self.assertEqual(oneHotDecode(encoded), seq)

    def test_roundtrip_lowercase(self):
        """Lowercase input encodes the same as uppercase, but decode always yields uppercase."""
        upper = oneHotEncode("ACGTTTT")
        lower = oneHotEncode("acgtttt")
        np.testing.assert_array_equal(upper, lower)
        self.assertEqual(oneHotDecode(lower), "ACGTTTT")

    def test_encoding_values(self):
        """Each base maps to the one-hot vector documented in the docstring."""
        expected = {
            "A": [1, 0, 0, 0],
            "C": [0, 1, 0, 0],
            "G": [0, 0, 1, 0],
            "T": [0, 0, 0, 1],
        }
        for base, vec in expected.items():
            with self.subTest(base=base):
                np.testing.assert_array_equal(oneHotEncode(base)[0], vec)

    def test_reverse_complement_trick(self):
        """np.flip on the one-hot array gives the reverse complement, per the docstring example."""
        seq = "AAGAGGCT"
        ohe = oneHotEncode(seq)
        revcompSeq = oneHotDecode(np.flip(ohe))
        self.assertEqual(revcompSeq, "AGCCTCTT")


class TestOneHotEncodeAllowN(unittest.TestCase):
    """Behavior around unrecognized characters, controlled by allowN."""

    def test_rejects_n_by_default(self):
        """An unrecognized base raises AssertionError when allowN is False (the default)."""
        with self.assertRaises(AssertionError):
            oneHotEncode("ACGTN")

    def test_allow_n_encodes_zero_vector(self):
        """With allowN=True, unrecognized bases encode as all-zero rows."""
        encoded = oneHotEncode("ACGTN", allowN=True)
        np.testing.assert_array_equal(encoded[4], [0, 0, 0, 0])

    def test_allow_n_decodes_to_n(self):
        """An all-zero row decodes back to 'N', per the docstring mapping."""
        encoded = oneHotEncode("ACGTN", allowN=True)
        self.assertEqual(oneHotDecode(encoded), "ACGTN")


class TestOneHotCustomAlphabet(unittest.TestCase):
    """The alphabet parameter reorders the one-hot columns for both encode and decode."""

    def test_custom_alphabet_roundtrip(self):
        """A non-default column order still roundtrips, as long as encode/decode agree."""
        seq = "ACGTTTT"
        alphabet = "TGCA"
        encoded = oneHotEncode(seq, alphabet=alphabet)
        self.assertEqual(oneHotDecode(encoded, alphabet=alphabet), seq)

    def test_custom_alphabet_column_order(self):
        """The first column corresponds to the first letter of the alphabet."""
        encoded = oneHotEncode("T", alphabet="TGCA")
        np.testing.assert_array_equal(encoded[0], [1, 0, 0, 0])

    def test_alphabet_wrong_length_rejected(self):
        """An alphabet that isn't exactly NUM_BASES letters is rejected for both functions."""
        with self.assertRaises(AssertionError):
            oneHotEncode("ACGT", alphabet="ACG")
        with self.assertRaises(AssertionError):
            oneHotDecode(oneHotEncode("ACGT"), alphabet="ACG")


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
