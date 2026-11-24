#!/usr/bin/env python3
"""Workflow tests for ``bin/checkJson``, the pre-flight schema checker for config files.

Made with an AI tool (Claude Code), 2026-11-12.

checkJson evaluates each file with BPReveal's config interpreter (so Python expressions are
allowed) and either validates it against one named schema (``-s``) or reports, for every file,
which tool schemas accept it, exiting ``os.EX_DATAERR`` (65) if any file matches none.

Fixtures: the known-good and known-bad configs in ``src/schematools/testcases`` (the same
files test_schemas uses; their file paths point at Charles's data, which the schemas do not
check). One more config is written by the test: the good prepareBed config with its input
length given as an expression (``1000 + 2 * 1046``) and a comment, which only the interpreter,
not plain JSON, accepts.

Expectations: which schema each file belongs to comes from its testcase file name
(``<schema>_<good|bad>_<n>.json``), as in schematools/runTest.py.

Run with::

    python -m unittest -v checkJson.test_checkJson   # from test/unit
    python -m unittest discover -s test/unit         # whole suite, from repo root
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import suiteSetup

_TESTCASES = os.path.join(suiteSetup.REPO_DIR, "src", "schematools", "testcases")
_TOOL = os.path.join(suiteSetup.REPO_DIR, "bin", "checkJson")
_GOOD = ["prepareBed_good_0.json", "trainSoloModel_good_0.json", "interpretPisa_good_0.json",
         "addNoise_good_0.json"]
_BAD = "prepareBed_bad_0.json"
_TIMEOUT = 120
for _name in _GOOD + [_BAD]:  # in-repo fixtures: fail loudly at import if one is missing
    if not os.path.exists(os.path.join(_TESTCASES, _name)):
        raise FileNotFoundError(os.path.join(_TESTCASES, _name))


def _checkJson(args: list[str]) -> subprocess.CompletedProcess:
    """Run ``bin/checkJson`` from the testcases directory (so names print as given)."""
    return subprocess.run([sys.executable, _TOOL] + args, capture_output=True, text=True,
                          check=False, timeout=_TIMEOUT, cwd=_TESTCASES)


def _groups(stdout: str) -> dict[str, list[str]]:
    """Parse the ``    schema`` / ``        →file`` listing into {schema: [files]}."""
    groups: dict[str, list[str]] = {}
    current = None
    for line in stdout.splitlines():
        if line.startswith("        →"):
            groups[current].append(line[len("        →"):])
        elif line.startswith("    ") and not line.startswith("     "):
            current = line.strip()
            groups[current] = []
    return groups


class TestCheckJson(unittest.TestCase):
    """bin/checkJson on the schematools testcases."""

    tmpdir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmpdir = tempfile.mkdtemp()
        with open(os.path.join(_TESTCASES, "prepareBed_good_0.json"), "r") as fp:
            text = fp.read()
        assert text.count('"input-length": 3092') == 1
        cls.exprConfig = os.path.join(cls.tmpdir, "prepareBed_expression.json")
        with open(cls.exprConfig, "w") as fp:
            fp.write("# Input length = output length + 2 * overhang.\n"
                     + text.replace('"input-length": 3092', '"input-length": 1000 + 2 * 1046'))

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmpdir)

    def test_each_good_config_matches_exactly_its_schema(self) -> None:
        """All good: exit 0, and each file is listed under its own schema only."""
        proc = _checkJson(_GOOD)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        expected = {name.split("_")[0]: [name] for name in _GOOD}
        self.assertEqual(_groups(proc.stdout), expected)
        self.assertNotIn("Failed", proc.stdout)

    def test_a_bad_config_fails_the_run(self) -> None:
        """One bad file among good ones: it is reported and the exit status is 65."""
        proc = _checkJson(_GOOD[:2] + [_BAD])
        self.assertEqual(proc.returncode, os.EX_DATAERR)
        self.assertIn(f"{_BAD} Failed to validate", proc.stdout)
        self.assertEqual(_groups(proc.stdout),
                         {name.split("_")[0]: [name] for name in _GOOD[:2]})

    def test_named_schema(self) -> None:
        """-s: 'Validated.' and exit 0 for a match; a nonzero exit for a mismatch."""
        proc = _checkJson(["-s", "prepareBed", "prepareBed_good_0.json"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "prepareBed_good_0.json Validated.")
        proc = _checkJson(["-s", "prepareBed", _BAD])
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ValidationError", proc.stderr)
        proc = _checkJson(["-s", "trainSoloModel", "prepareBed_good_0.json"])
        self.assertNotEqual(proc.returncode, 0)

    def test_python_expressions_are_evaluated(self) -> None:
        """A config with an arithmetic expression and a comment validates as prepareBed."""
        with open(self.exprConfig, "r") as fp:
            with self.assertRaises(json.JSONDecodeError):  # not plain JSON
                json.load(fp)
        proc = _checkJson(["-s", "prepareBed", self.exprConfig])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        proc = _checkJson([self.exprConfig])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(_groups(proc.stdout), {"prepareBed": [self.exprConfig]})


load_tests = suiteSetup.subprocessLoadTests(tags={"schema"})


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
