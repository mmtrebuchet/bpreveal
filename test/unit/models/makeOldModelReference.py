#!/usr/bin/env python3
# Generated with Claude Code (Anthropic), reviewed by Charles McAnany.
"""Regenerate ``oldModelReferencePredictions.npz``, the snapshot
``test_old_model_format.py`` checks ``yeast_mnase_residual.model`` against.

Companion to ``makeReferencePredictions.py`` (same pattern, same three real Abf1-centered
chrI windows from ``demoData/sacCer3.fa`` / ``demoData/abf1.bed``), but for the old-style
(pre-5.0, ``useOldKeras`` SavedModel-dir) ``yeast_mnase_residual.model``, which is an
independently trained model, not a re-save of any of the ``.keras`` demo models. Only this
one old-style model gets a reference snapshot: ``noResidual.model`` and
``oskn_combined.model`` were trained on genomes not present in this repo (no mm10/dm6 fasta),
so ``test_old_model_format.py`` only smoke-tests those two structurally (shapes, no NaN/Inf)
on real-but-wrong-species yeast sequence, rather than pinning meaningless prediction values.

This is deliberately NOT a test (name does not start with ``test``). Run by hand only when
the reference genuinely needs to move.

Usage::

    python test/unit/models/makeOldModelReference.py
"""
import os

import numpy as np
import pyBigWig  # noqa: F401  # imported early; keeps pysam/h5py import order stable

from bpreveal import utils
from makeReferencePredictions import buildInputs

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEMO = os.path.join(_HERE, "..", "..", "..", "demoData")
_OUT = os.path.join(_HERE, "oldModelReferencePredictions.npz")


def main() -> None:
    """Predict with yeast_mnase_residual.model on the fixed Abf1 windows and write the npz."""
    utils.setMemoryGrowth()
    oneHot, descriptions = buildInputs()
    model = utils.loadModel(os.path.join(_DEMO, "models", "yeast_mnase_residual.model"))
    assert model.useOldKeras, "expected the old-style SavedModel-dir loader"
    preds = model.predict(oneHot.astype(np.float32), verbose=0)
    out = {"sequence": oneHot,
           "descriptions": np.array(descriptions, dtype=object),
           "profile": np.array(preds[0], dtype=np.float32),
           "logcounts": np.array(preds[1], dtype=np.float32)}
    print(f"yeast_mnase_residual.model: profile {out['profile'].shape} "
          f"logcounts {out['logcounts'].ravel()}")
    np.savez_compressed(_OUT, **out)
    print(f"Wrote {_OUT} ({os.path.getsize(_OUT)} bytes) for regions {descriptions}")


if __name__ == "__main__":
    main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
