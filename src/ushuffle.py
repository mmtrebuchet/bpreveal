"""K-let-preserving shuffles of sequences, using the uShuffle algorithm.

The algorithm is from Jiang et al. (2008), "uShuffle: a useful tool for shuffling biological
sequences while preserving the k-let counts", BMC Bioinformatics 9:192,
https://doi.org/10.1186/1471-2105-9-192. It is implemented in Fortran in
``internal/libushuffle.f90``.

A k-let-preserving shuffle of a sequence has exactly the same counts of every overlapping
k-mer as the input. For ``kmerSize >= 2`` it also starts with the same ``kmerSize - 1``
letters and ends with the same ``kmerSize - 1`` letters, and it is a uniform random draw
from all sequences with those properties. ``kmerSize == 1`` gives a plain random
permutation. A ``kmerSize`` at least as long as the sequence returns copies of the input.

Both functions are thread-safe. The Fortran code has no global state, and it releases the
GIL while it runs, so separate threads can shuffle at the same time.

..
    Changes made with an AI tool (Claude Code, Claude Opus 5.5), 2026-11-17: the C library
    (libushuffle.c) was replaced by a Fortran one (libushuffle.f90). That fixed the corruption
    of sequences containing N (all-zero one-hot rows) or NUL characters. The RNG is now created
    per call from ``seed`` instead of being libc's global random(), so the threading lock was
    removed. For the same seed, results differ from the C library. shuffleOHE now returns
    uint8, matching its annotation (the C library returned int8).
"""
import numpy as np
from bpreveal.internal import libushuffle
from bpreveal.internal.constants import ONEHOT_AR_T


def _resolveSeed(seed: int | None) -> int:
    """Return seed, or a fresh random seed if it is None.

    :param seed: None, or an integer in [-2**63, 2**63).
    :return: An integer the Fortran code accepts as a 64-bit seed.
    """
    if seed is None:
        return int(np.random.default_rng().integers(np.iinfo(np.int64).max))
    return seed


def shuffleString(sequence: str, kmerSize: int, numShuffles: int = 1,
                  seed: int | None = None) -> list[str]:
    r"""Given a string sequence, perform a shuffle that maintains the kmer distribution.

    :param sequence: The string to shuffle. It is shuffled as its UTF-8 bytes, so for pure
        ASCII, letters and bytes are the same thing. Any character can appear, including
        ``"\x00"``. Multi-byte UTF-8 characters are only kept intact if ``kmerSize`` is at
        least as long as their encoding, and even then the result may fail to decode.
        (Please don't rely on this!)
    :param kmerSize: The size of kmers that should have their distribution preserved.
    :param numShuffles: How many shuffled versions of the input do you want?
    :param seed: Seed for the random number generator, an integer in [-2**63, 2**63).
        The same seed and input always give the same shuffles. If None, a random seed
        is used.
    :return: A list of ``numShuffles`` shuffled strings, each as long as ``sequence``.

    Example::

        >>> shuffles = shuffleString("ACGTTGCAACGT", 2, numShuffles=3, seed=42)
        >>> len(shuffles), all(len(s) == 12 for s in shuffles)
        (3, True)

    The shuffles are independent draws, so two of them can be equal, and for short
    sequences one can equal the input.
    """
    ar = np.frombuffer(sequence.encode("utf-8"), dtype=np.int8)
    # Fortran array of shape (length, numShuffles): shuffle i is column i, contiguous.
    shuffled = libushuffle.shufflestr(ar, kmerSize, numShuffles, _resolveSeed(seed))
    return [shuffled[:, i].tobytes().decode("utf-8") for i in range(numShuffles)]


def shuffleOHE(sequence: ONEHOT_AR_T, kmerSize: int, numShuffles: int = 1,
               seed: int | None = None) -> ONEHOT_AR_T:
    """Given a one-hot sequence, perform a shuffle that maintains the kmer distribution.

    :param sequence: The sequence to shuffle, shape ``(length, alphabetLength)``.
        Any nonzero entry counts as hot.
    :param kmerSize: The size of kmers that should have their distribution preserved.
    :param numShuffles: How many shuffled versions of the input do you want?
    :param seed: Seed for the random number generator, an integer in [-2**63, 2**63).
        The same seed and input always give the same shuffles. If None, a random seed
        is used.
    :return: a uint8 array of shape ``(numShuffles, length, alphabetLength)``, all
        entries 0 or 1.

    For DNA, ``alphabetLength == 4``. It is an error to have an alphabet length of
    more than 8. Each distinct row pattern is treated as its own letter. So it is
    possible to have more than one letter be hot at one position, or
    no letters hot at a position (an N). For example, this
    one-hot encoded sequence is valid input, and it has five different letters::

        Pos A C G T
        0   1 0 0 0
        1   0 1 0 0
        2   1 0 1 0
        3   0 1 1 1
        4   0 0 0 0

    The k-let counts are preserved over these letters. For example, with an N in
    the input and ``kmerSize == 3``, every 3-mer containing that N, such as ``ANC``,
    appears as often in the output as in the input.
    """
    assert sequence.shape[1] <= 8, "Cannot ushuffle a one-hot encoded sequence with "\
                                   "an alphabet of more than 8 characters."
    # sequence.T has the Fortran layout (alphabetLength, length). The result has
    # Fortran layout (alphabetLength, length, numShuffles), so its transpose is a
    # C-ordered (numShuffles, length, alphabetLength) array without copying.
    shuffled = libushuffle.shuffleohe(sequence.T, kmerSize, numShuffles, _resolveSeed(seed))
    return shuffled.T.view(np.uint8)
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
