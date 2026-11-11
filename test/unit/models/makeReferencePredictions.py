#!/usr/bin/env python3
"""Regenerate ``referencePredictions.npz``, the snapshot that ``test_model_predictions.py``
checks the demo models against.

Made with an AI tool (Claude Code).

This is deliberately NOT a test (the name does not start with ``test``, so unittest will
not pick it up). Run it by hand only when the reference genuinely needs to move - for
example after the PyTorch migration, and only once the migration has been shown to be
correct by other means. Silently regenerating the snapshot to make a failing test pass
would defeat the purpose of having it.

The input is three real 3,092 bp yeast windows centered on the first three Abf1 sites in
``demoData/abf1.bed`` (all on chrI), pulled from ``demoData/sacCer3.fa``. Real sequence,
and Abf1 is one of the motifs the manuscript's MNase model actually responds to, so the
snapshot exercises a part of the model's dynamic range that a random sequence would not.

Usage::

    python test/unit/models/makeReferencePredictions.py
"""
import os

import numpy as np
import pyBigWig  # noqa: F401  # imported early; keeps pysam/h5py import order stable
import pysam

from bpreveal import utils
from bpreveal.utils import oneHotEncode

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEMO = os.path.join(_HERE, "..", "..", "..", "demoData")
_OUT = os.path.join(_HERE, "referencePredictions.npz")

MODEL_NAMES = ["solo_0.75", "transformation_0.75",
               "joint_0.75_residual", "joint_0.75_combined"]
NUM_REGIONS = 3
INPUT_LENGTH = 3092


def buildInputs() -> tuple[np.ndarray, list[str]]:
    """Fetch the three Abf1-centered windows and one-hot encode them.

    :return: ``(oneHot, descriptions)`` where oneHot is
        ``(NUM_REGIONS, INPUT_LENGTH, 4)`` uint8 and descriptions are
        ``chrom:start-end`` strings for the audit trail.
    """
    genome = pysam.FastaFile(os.path.join(_DEMO, "sacCer3.fa"))
    regions = []
    with open(os.path.join(_DEMO, "abf1.bed"), "r") as fp:
        for line in fp:
            chrom, start, end = line.split("\t")[:3]
            regions.append((chrom, int(start), int(end)))
            if len(regions) == NUM_REGIONS:
                break
    seqs, descriptions = [], []
    for chrom, start, end in regions:
        center = (start + end) // 2
        winStart = center - INPUT_LENGTH // 2
        winEnd = winStart + INPUT_LENGTH
        seq = genome.fetch(chrom, winStart, winEnd)
        assert len(seq) == INPUT_LENGTH, f"{chrom}:{winStart}-{winEnd} is off the end"
        seqs.append(oneHotEncode(seq))
        descriptions.append(f"{chrom}:{winStart}-{winEnd}")
    return np.array(seqs), descriptions


def main() -> None:
    """Predict with every demo model on the fixed inputs and write the npz."""
    utils.setMemoryGrowth()
    oneHot, descriptions = buildInputs()
    out = {"sequence": oneHot,
           "descriptions": np.array(descriptions, dtype=object)}
    for name in MODEL_NAMES:
        model = utils.loadModel(os.path.join(_DEMO, "models", f"{name}.keras"))
        preds = model.predict(oneHot.astype(np.float32), verbose=0)
        out[f"{name}_profile"] = np.array(preds[0], dtype=np.float32)
        out[f"{name}_logcounts"] = np.array(preds[1], dtype=np.float32)
        print(f"{name}: profile {out[f'{name}_profile'].shape} "
              f"logcounts {out[f'{name}_logcounts'].ravel()}")
    np.savez_compressed(_OUT, **out)
    print(f"Wrote {_OUT} ({os.path.getsize(_OUT)} bytes) for regions {descriptions}")


if __name__ == "__main__":
    main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
