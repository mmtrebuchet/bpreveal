#!/usr/bin/env python3
"""Config-contract tests for PISA plotting: schema validation, buildConfig, and a render smoke test.

Made with an AI tool (Claude Code).

Three layers are covered:

1. ``schema.pisaPlot`` / ``schema.pisaGraph`` — what ``plotPisa(..., validate=True)`` enforces.
   Notably, inline numpy-array ``values`` are accepted (via the custom ``ndarray`` schema type);
   the historical reason so much notebook code passes ``validate=False`` was that older schemas
   rejected arrays. ``validate=True`` is the default and the real contract.
2. ``internal.plotUtils.buildConfig`` — the normalization that fills defaults and distinguishes a
   plot config from a graph config (by the presence of ``min-value``).
3. ``plotting.plotPisa`` / ``plotPisaGraph`` end-to-end on an Agg figure — a structural smoke test
   that the documented result dict comes back (not a pixel comparison).

Run with::

    python -m unittest -v plotting.test_pisa_config  # from test/unit
    python -m unittest discover -s test/unit         # whole suite, from repo root
"""
import unittest

import matplotlib
matplotlib.use("Agg")  # Intent: no display needed; must precede pyplot import.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import jsonschema  # noqa: E402

from bpreveal import schema  # noqa: E402
from bpreveal import plotting  # noqa: E402
from bpreveal.internal import plotUtils as pu  # noqa: E402
from bpreveal import colors as bprcolors  # noqa: E402

import suiteSetup  # noqa: E402

_N = 100


def _plotConfig(**overrides):
    """A schema-valid plot config with inline numpy values (deterministic RNG)."""
    cfg = {
        "pisa": {"values": np.random.default_rng(0).random((_N, _N)) - 0.5},
        "coordinates": {"midpoint-offset": 50, "input-slice-width": 40,
                        "output-slice-width": 40, "genome-window-start": 1000,
                        "genome-window-chrom": "chrTest", "sequence": "ACGT" * (_N // 4)},
        "importance": {"values": np.random.default_rng(1).random(_N)},
        "predictions": {"values": np.random.default_rng(2).random(_N)},
        "annotations": {},
        "figure": {"bottom": 0.1, "left": 0.1, "width": 0.8, "height": 0.8, "color-span": 0.5},
    }
    cfg.update(overrides)
    return cfg


def _graphConfig(**overrides):
    """A schema-valid graph config (a plot config plus the min-value key)."""
    cfg = _plotConfig()
    cfg["min-value"] = 0.05
    cfg.update(overrides)
    return cfg


class TestPisaSchema(unittest.TestCase):
    """schema.pisaPlot / pisaGraph is the gate that plotPisa(validate=True) applies."""

    def test_valid_plot_config_with_numpy_values(self):
        """A plot config whose values are numpy arrays validates (custom 'ndarray' type)."""
        cfg = _plotConfig()
        self.assertIsInstance(cfg["pisa"]["values"], np.ndarray)
        schema.pisaPlot.validate(cfg)  # must not raise

    def test_valid_graph_config(self):
        """A graph config (with min-value) validates against the graph schema."""
        schema.pisaGraph.validate(_graphConfig())

    def test_pisa_both_h5_and_values_rejected(self):
        """The pisa section's oneOf forbids specifying both h5-name and values."""
        cfg = _plotConfig()
        cfg["pisa"] = {"h5-name": "x.h5", "values": [[1.0, 2.0]]}
        with self.assertRaises(jsonschema.ValidationError):
            schema.pisaPlot.validate(cfg)

    def test_missing_required_figure_field_rejected(self):
        """A plot figure without the required color-span is rejected."""
        cfg = _plotConfig()
        del cfg["figure"]["color-span"]
        with self.assertRaises(jsonschema.ValidationError):
            schema.pisaPlot.validate(cfg)

    def test_unknown_top_level_key_rejected(self):
        """additionalProperties:false means an unexpected top-level key is rejected."""
        cfg = _plotConfig()
        cfg["bogus"] = 1
        with self.assertRaises(jsonschema.ValidationError):
            schema.pisaPlot.validate(cfg)


class TestBuildConfig(unittest.TestCase):
    """buildConfig fills defaults and distinguishes plot configs from graph configs."""

    def test_plot_config_defaults(self):
        """A plot config gets grid-mode/diagonal-mode and the standard figure defaults."""
        built = pu.buildConfig(_plotConfig())
        self.assertEqual(built["figure"]["grid-mode"], "on")
        self.assertEqual(built["figure"]["diagonal-mode"], "edge")
        self.assertEqual(built["figure"]["annotation-height"], 0.13)
        self.assertFalse(built["figure"]["miniature"])
        self.assertTrue(built["pisa"]["rasterize"])
        self.assertNotIn("min-value", built)
        self.assertNotIn("use-annotation-colors", built)

    def test_graph_config_detected_by_min_value(self):
        """min-value marks a graph config: it gets use-annotation-colors and line-width, no grid."""
        built = pu.buildConfig(_graphConfig())
        self.assertEqual(built["min-value"], 0.05)
        self.assertFalse(built["use-annotation-colors"])
        self.assertEqual(built["figure"]["line-width"], 1)
        self.assertNotIn("grid-mode", built["figure"])

    def test_colormap_string_selection(self):
        """The color-map string 'clip'/'noclip' maps to the bpreveal PISA colormaps."""
        clip = pu.buildConfig(_plotConfig(pisa={"values": np.zeros((_N, _N)), "color-map": "clip"}))
        self.assertIs(clip["pisa"]["color-map"], bprcolors.pisaClip)
        noclip = pu.buildConfig(
            _plotConfig(pisa={"values": np.zeros((_N, _N)), "color-map": "noclip"}))
        self.assertIs(noclip["pisa"]["color-map"], bprcolors.pisaNoClip)

    def test_colormap_object_passthrough(self):
        """A real Colormap object is passed through unchanged."""
        cmap = matplotlib.colormaps["viridis"]
        built = pu.buildConfig(_plotConfig(pisa={"values": np.zeros((_N, _N)), "color-map": cmap}))
        self.assertIs(built["pisa"]["color-map"], cmap)

    def test_rasterize_override(self):
        """An explicit rasterize=False is preserved (default is True)."""
        built = pu.buildConfig(_plotConfig(pisa={"values": np.zeros((_N, _N)), "rasterize": False}))
        self.assertFalse(built["pisa"]["rasterize"])

    def test_does_not_mutate_original(self):
        """buildConfig copies its input: the caller's dict is not given the injected defaults."""
        original = _plotConfig()
        pu.buildConfig(original)
        self.assertNotIn("grid-mode", original["figure"])
        self.assertNotIn("diagonal-mode", original["figure"])
        # pisa values in the original are still the raw inline array, not a reloaded copy.
        self.assertIn("values", original["pisa"])


class TestPlotPisaRender(unittest.TestCase):
    """plotPisa / plotPisaGraph run end to end and return the documented result dict."""

    def tearDown(self):
        plt.close("all")

    def test_plot_pisa_returns_documented_dict(self):
        """plotPisa(validate=True) returns axes + coordinates for a valid config."""
        fig = plt.figure(figsize=(6, 4))
        result = plotting.plotPisa(_plotConfig(), fig, validate=True)
        self.assertEqual(set(result), {"axes", "config", "genome-start", "genome-end",
                                       "name-colors"})
        for axisName in ("pisa", "importance", "predictions", "annotations", "cbar", "legend"):
            self.assertIn(axisName, result["axes"])
        # genome-start/end come from genome-window-start + the slice bounds (1000 + 30..70).
        self.assertEqual(result["genome-start"], 1030)
        self.assertEqual(result["genome-end"], 1070)

    def test_plot_pisa_graph_returns_documented_dict(self):
        """plotPisaGraph(validate=True) also returns the documented structure."""
        fig = plt.figure(figsize=(6, 4))
        result = plotting.plotPisaGraph(_graphConfig(), fig, validate=True)
        self.assertEqual(set(result), {"axes", "config", "genome-start", "genome-end",
                                       "name-colors"})
        self.assertIn("pisa", result["axes"])

    def test_validate_true_rejects_bad_config(self):
        """With validate=True a schema-invalid config raises before rendering."""
        cfg = _plotConfig()
        cfg["bogus-key"] = 1  # additionalProperties:false
        fig = plt.figure(figsize=(6, 4))
        with self.assertRaises(jsonschema.ValidationError):
            plotting.plotPisa(cfg, fig, validate=True)

    def test_validate_false_bypasses_schema(self):
        """validate=False skips the schema check, so an extra key does not block rendering."""
        cfg = _plotConfig()
        cfg["bogus-key"] = 1  # would fail the schema, but is ignored by buildConfig
        fig = plt.figure(figsize=(6, 4))
        result = plotting.plotPisa(cfg, fig, validate=False)  # must not raise
        self.assertIn("pisa", result["axes"])


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
