#!/usr/bin/env python3
# Moved here from src/schematools/ on 2026-11-10 and edited with an AI tool (Claude Code):
# testcases are now found at src/schematools/testcases, the run instructions changed, and
# the suiteSetup import + load_tests hook were added. The tests themselves are unchanged.
"""Check that every schema accepts its known-good inputs and rejects known-bad ones.

Test cases live in ``src/schematools/testcases/`` and are named
``<schema>_<good|bad>_<index>.json``. For each case, two things are checked:

1. A ``good`` file validates against its own schema; a ``bad`` file does not.
2. No file validates against any *other* BPReveal schema, so the schemas stay
   mutually exclusive.

This replaces the print-only ``runTest.py``: failures now raise, so the suite
returns a nonzero exit code and can gate CI. Run it with::

    python -m unittest -v schematools.test_schemas  # from test/unit
    python -m unittest discover -s test/unit        # whole suite, from repo root
"""
import os
import unittest

import jsonschema

import bpreveal.schema as schemas
from bpreveal.internal import interpreter

import suiteSetup

# Intent: the testcases stay with the schemas in src/schematools/testcases (where runTest.py
# also reads them); resolve them from the repository root so the tests pass from any working
# directory.
_TESTCASE_DIR = os.path.join(suiteSetup.REPO_DIR, "src", "schematools", "testcases")


def _validates(schemaName: str, dats: object) -> bool:
    """Return whether dats satisfies the named schema.

    :param schemaName: A key into ``bpreveal.schema.schemaMap``.
    :param dats: The parsed config to validate.
    :return: True if validation succeeds, False if it raises a ValidationError.
    """
    try:
        schemas.schemaMap[schemaName].validate(dats)
        return True
    except jsonschema.ValidationError:
        return False


class TestSchemaTestcases(unittest.TestCase):
    """Validate every file in testcases/ against the schema named in its filename."""

    def test_all_testcases(self):
        """Each testcase validates (or not) as its name claims, and only its own schema."""
        files = sorted(os.listdir(_TESTCASE_DIR))
        self.assertTrue(files, f"No testcases found in {_TESTCASE_DIR}")
        for fname in files:
            schemaName, goodBad = fname.split("_")[:2]
            shouldValidate = goodBad == "good"
            # Intent: wrap each file so an unparseable case is reported against that
            # file and the remaining cases still run.
            with self.subTest(case=fname):
                dats = interpreter.evalFile(os.path.join(_TESTCASE_DIR, fname))
                with self.subTest(check="own schema", schema=schemaName):
                    self.assertEqual(
                        _validates(schemaName, dats), shouldValidate,
                        f"expected this {'good' if shouldValidate else 'bad'} file to "
                        f"{'pass' if shouldValidate else 'fail'} schema {schemaName!r}")
                # Intent: the file must not also match some other schema, or the
                # schemas would be ambiguous.
                for otherName in schemas.schemaMap:
                    if otherName == schemaName:
                        continue
                    with self.subTest(check="wrong schema", schema=otherName):
                        self.assertFalse(
                            _validates(otherName, dats),
                            f"unexpectedly validated against unrelated schema {otherName!r}")


load_tests = suiteSetup.subprocessLoadTests(tags={"schema"})  # tags added with Claude Code, 2026-11-24


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
