#!/usr/bin/env python3
"""Tests for the configuration language, ``bpreveal.internal.interpreter``.

Made with an AI tool (Claude Code), 2026-11-12.

Every BPReveal CLI tool reads its JSON config with ``interpreter.evalFile``, which evaluates a
documented subset of Python (module docstring; ``doc/bnf/interpreter.bnf``) by walking the
parsed AST, never with ``eval``. These tests check:

* the documented features, each against an answer worked out by hand (arithmetic and
  precedence, strings and ``.format``, lists/dicts/indexing, list and dict comprehensions,
  chained comparisons, ``and``/``or``/``not``, conditional expressions, lambdas including the
  letrec-style "lambda as default argument" recursion, the builtins ``exp log sqrt abs any
  all min max sum len range`` and the constants ``e pi true false null``);
* the environment handling (caller variables, shadowing, ``addFunctions=False``, no leaks);
* that things outside the language are *rejected*. Config files are user-supplied (and get
  shared between people), so imports, statements, attribute access other than ``.format``,
  dunder names and calls to anything but the builtins must fail, and payloads that would
  create a file if executed are checked to leave no file behind. The exception type is not
  part of the documented interface, so any ``Exception`` counts as a rejection.
* ``evalFile`` on real configs: every plain-JSON test case in ``src/schematools/testcases``
  (31 files) and ``demoData/generatorTest/generatorTest.json`` must load exactly as
  ``json.load`` loads it; ``makePisaFigure_good_0.json`` (a real figure config built from
  nested letrec lambdas) and a prepareBed config written here with expressions must expand
  to what was worked out by hand from their text, and pass their schemas.

Deliberately not pinned, because they are bugs reported in the regions agent's FINDINGS.md
(2026-11-12): ``and``/``or`` returning True/False instead of an operand (``null or 5``),
keyword and surplus positional arguments being silently ignored in calls, and ``str.format``
field syntax (``"{0.__class__}"``) reaching attributes that the ``.`` operator may not. Boolean
operators are therefore only tested with boolean operands here.

Runtime: under a second.

Run with::

    python -m unittest -v interpreter.test_interpreter  # from test/unit
    python -m unittest discover -s test/unit            # whole suite, from repo root
"""
import ast
import glob
import json
import math
import os
import shutil
import tempfile
import unittest

import bpreveal.schema
from bpreveal.internal import interpreter

import suiteSetup

_TESTCASE_DIR = os.path.join(suiteSetup.REPO_DIR, "src", "schematools", "testcases")
_GENERATOR_CONFIG = suiteSetup.demoDataPath("generatorTest", "generatorTest.json")


def _ev(expr: str, env: dict | None = None) -> object:
    """Evaluate ``expr`` with the builtins, as a config file would be."""
    return interpreter.evalString(expr, env)


class _Cases(unittest.TestCase):
    """Helper for tables of ``(expression, expected value)``."""

    def assertCases(self, cases: list[tuple[str, object]], env: dict | None = None) -> None:
        """Each expression evaluates to its expected value (with the same type)."""
        for expr, expected in cases:
            with self.subTest(expr=expr):
                got = _ev(expr, env)
                self.assertEqual(got, expected)
                self.assertIs(type(got), type(expected))


class TestArithmetic(_Cases):
    """Numbers and the binary/unary operators, with Python's precedence and associativity."""

    def test_precedence_and_associativity(self) -> None:
        """``**`` binds tighter than unary minus and is right-associative; ``-`` is left."""
        self.assertCases([
            ("1 + 2 * 3 ** 2", 19),     # 3**2 = 9, *2 = 18, +1
            ("(1 + 2) * 3", 9),
            ("-2 ** 2", -4),            # -(2**2)
            ("2 ** 3 ** 2", 512),       # 2**(3**2) = 2**9
            ("10 - 2 - 3", 5),          # (10-2)-3
            ("-(3 - 5)", 2),
            ("2 * -3", -6),
        ])

    def test_division_and_powers(self) -> None:
        """True division gives floats; negative powers give floats; ints stay ints."""
        self.assertCases([
            ("7 / 2", 3.5), ("1 / 4", 0.25), ("2 ** -1", 0.5), ("2 ** 10", 1024),
            ("1e3 + 0.5", 1000.5), ("-1e-3", -0.001), ("1E5", 100000.0),
        ])

    def test_floor_division_and_modulo(self) -> None:
        """``//`` and ``%`` (implemented, though not in the BNF) follow Python's flooring."""
        self.assertCases([("7 // 2", 3), ("-7 // 2", -4), ("7 % 3", 1), ("-7 % 3", 2)])


class TestStrings(_Cases):
    """String literals, ``+``/``*``, ``in``, and the ``.format`` method."""

    def test_concatenation_and_repetition(self) -> None:
        """``+`` joins strings and ``*`` repeats them."""
        self.assertCases([("'ab' + 'cd'", "abcd"), ("'ab' * 3", "ababab"),
                          ('"chr" + "I"', "chrI")])

    def test_format(self) -> None:
        """``.format`` with positional fields, repeated fields and format specs."""
        self.assertCases([
            ("'{0}-{1}'.format(1, 'b')", "1-b"),
            ("'{0:s}h{0:s}'.format('aoeu')", "aoeuhaoeu"),
            ("'{}_{}'.format('chr', 1)", "chr_1"),
            ("'{0:.2f}'.format(pi)", "3.14"),
            ("['chr{0}'.format(x) for x in ['I', 'II']]", ["chrI", "chrII"]),
        ])

    def test_membership_and_indexing(self) -> None:
        """Substring tests and indexing a string."""
        self.assertCases([("'a' in 'cat'", True), ("'z' not in 'cat'", True),
                          ("'abc'[1]", "b")])


class TestCollections(_Cases):
    """List and dict literals, indexing, and comprehensions."""

    def test_literals(self) -> None:
        """Nested JSON-like literals, including the JSON constant names and trailing commas."""
        self.assertCases([
            ("[]", []), ("{}", {}),
            ("[1, 'a', [2.5, null]]", [1, "a", [2.5, None]]),
            ("{'a': [1, {'b': null}], 'c': true}", {"a": [1, {"b": None}], "c": True}),
            ("[1, 2,]", [1, 2]),
            ("{'k': 1,}", {"k": 1}),
        ])

    def test_indexing(self) -> None:
        """Indexing lists (incl. negative and nested) and dicts (incl. a float key)."""
        self.assertCases([
            ("[10, 20, 30][1]", 20), ("[10, 20, 30][-1]", 30), ("[[1, 2], [3, 4]][1][0]", 3),
            ("{'k': 'v'}['k']", "v"), ("{0.2: 5, 'x': 6}[0.2]", 5),
            ("(lambda x: [x[0.2], x['aoeu']])({0.2: 5, 'aoeu': 'htns'})", [5, "htns"]),
        ])

    def test_list_comprehensions(self) -> None:
        """Filters, several ``if`` clauses, nested and dependent ``for`` clauses."""
        self.assertCases([
            ("[x * x for x in range(5) if x % 2 == 0]", [0, 4, 16]),
            ("[x for x in range(20) if x % 2 == 0 if x % 3 == 0]", [0, 6, 12, 18]),
            ("[[i, j] for i in range(3) for j in range(i)]", [[1, 0], [2, 0], [2, 1]]),
            ("[y for x in [[1, 2], [3, 4]] for y in x]", [1, 2, 3, 4]),
            ("[x for x in [3, 1, 2]][-1]", 2),
            ("[x for x in []]", []),
        ])

    def test_dict_comprehensions(self) -> None:
        """Dict comprehensions, with a filter and with two ``for`` clauses."""
        self.assertCases([
            ("{x: x * 2 for x in range(3) if x > 0}", {1: 2, 2: 4}),
            ("{y: x for x in [[1, 2], [3, 4]] for y in x if y > 2}", {3: [3, 4], 4: [3, 4]}),
            ("{'chr' + c: len(c) for c in ['I', 'IV']}", {"chrI": 1, "chrIV": 2}),
        ])

    def test_comprehension_variable_does_not_leak(self) -> None:
        """The loop variable is local to the comprehension, as in Python 3."""
        self.assertCases([("[[x for x in range(2)], x]", [[0, 1], 7])], env={"x": 7})


class TestComparisonsAndLogic(_Cases):
    """Comparisons (incl. chains and membership), boolean operators, conditionals."""

    def test_comparisons(self) -> None:
        """Every comparison operator, in true and false cases, and chains."""
        self.assertCases([
            ("1 < 2", True), ("2 < 1", False), ("2 > 1", True), ("1 > 2", False),
            ("1 <= 1", True), ("2 <= 1", False), ("1 >= 1", True), ("1 >= 2", False),
            ("1 == 1.0", True), ("1 == 2", False), ("'a' != 'b'", True), ("1 != 1", False),
            ("1 < 2 < 3", True), ("1 < 3 < 2", False), ("3 > 2 >= 2 != 1 == 1", True),
            ("0.2 < 0.3 < 0.5", True),
            ("1 in [1, 2]", True), ("3 in [1, 2]", False), ("3 not in [1, 2]", True),
            ("1 not in [1, 2]", False), ("'k' in {'k': 1}", True),
        ])

    def test_chained_comparison_short_circuits(self) -> None:
        """Once a link of a chain is false, later operands are not evaluated."""
        self.assertIs(_ev("1 > 2 < (1 / 0)"), False)

    def test_boolean_operators_on_booleans(self) -> None:
        """``and``/``or``/``not`` with boolean operands (JSON and Python spellings)."""
        self.assertCases([
            ("true and false", False), ("true and true", True), ("false or true", True),
            ("false or false", False), ("not true", False), ("not false", True),
            ("True and not False", True), ("true and true and false", False),
            ("false or false or true", True), ("not []", True), ("not [0]", False),
        ])

    def test_boolean_operators_short_circuit(self) -> None:
        """The right operand is not evaluated when the left one decides."""
        self.assertIs(_ev("false and (1 / 0)"), False)
        self.assertIs(_ev("true or (1 / 0)"), True)

    def test_conditional_expression(self) -> None:
        """``a if c else b`` picks by truthiness and evaluates only the chosen branch."""
        self.assertCases([
            ("1 if 3 > 2 else 0", 1), ("'yes' if [] else 'no'", "no"),
            ("1 if true else (1 / 0)", 1), ("(1 / 0) if false else 2", 2),
        ])


class TestBuiltins(_Cases):
    """The documented builtin functions and constants."""

    def test_math_functions(self) -> None:
        """exp, log (natural, or with a base), sqrt, abs."""
        self.assertCases([("exp(0)", 1.0), ("log(e)", 1.0), ("sqrt(16)", 4.0),
                          ("abs(-3.5)", 3.5), ("abs(-2)", 2), ("log(1)", 0.0)])
        self.assertAlmostEqual(_ev("exp(1)"), math.e)
        self.assertAlmostEqual(_ev("log(1000, 10)"), 3.0)
        self.assertAlmostEqual(_ev("exp(log(7))"), 7.0)

    def test_aggregates(self) -> None:
        """any, all, min, max (on a list or on several arguments), sum, len."""
        self.assertCases([
            ("any([0, 0, 1])", True), ("any([])", False), ("all([1, 0])", False),
            ("all([])", True), ("min([4, 2, 8])", 2), ("min(4, 2)", 2), ("max(3, 1, 2)", 3),
            ("max([3, 1, 2])", 3), ("sum([1, 2, 3])", 6), ("sum([0.5, 0.25])", 0.75),
            ("sum(range(5))", 10), ("len('abc')", 3), ("len([1, [2, 3]])", 2),
            ("len({'a': 1})", 1),
        ])

    def test_range(self) -> None:
        """range returns a range object, usable in comprehensions."""
        self.assertEqual(_ev("range(5)"), range(5))
        self.assertCases([("[x for x in range(2, 10, 3)]", [2, 5, 8])])

    def test_constants(self) -> None:
        """e, pi, and the JSON spellings true/false/null next to Python's."""
        self.assertEqual(_ev("e"), math.e)
        self.assertEqual(_ev("pi"), math.pi)
        for expr, value in (("true", True), ("false", False), ("null", None),
                            ("True", True), ("False", False), ("None", None)):
            with self.subTest(expr=expr):
                self.assertIs(_ev(expr), value)


class TestLambdas(_Cases):
    """User functions, closures, defaults, and the letrec-style default-lambda extension."""

    def test_plain_lambdas(self) -> None:
        """Calls with zero, one and two arguments; defaults used and overridden."""
        self.assertCases([
            ("(lambda: 42)()", 42), ("(lambda x: x + 1)(3)", 4),
            ("(lambda x, y: x * y)(6, 7)", 42),
            ("(lambda x, y=3: x + y)(2)", 5), ("(lambda x, y=3: x + y)(2, 9)", 11),
        ])

    def test_closures_and_higher_order(self) -> None:
        """Lambdas capture their defining scope lexically and can be passed around."""
        self.assertCases([
            ("(lambda x: (lambda y: x + y))(1)(2)", 3),
            ("(lambda f, x: f(f(x)))(lambda v: v * 3, 2)", 18),
            ("[(lambda v: v * v)(i) for i in range(4)]", [0, 1, 4, 9]),
            ("(lambda x, y: y(x - 1))(3, lambda a: a * 3)", 6),
        ])
        # The inner lambda sees the parameter x = 1, not the caller's x = 100.
        self.assertCases([("(lambda x: (lambda y: x + y))(1)(2)", 3)], env={"x": 100})

    def test_recursion_by_passing_self(self) -> None:
        """Plain recursion without the extension: pass the function to itself (5! = 120)."""
        self.assertCases([
            ("(lambda x, y: y(x, y))(5, lambda a, b: 1 if a <= 1 else a * b(a - 1, b))", 120),
        ])

    def test_docstring_letrec_example(self) -> None:
        """The module docstring's example: a default lambda sees the other defaults."""
        self.assertCases([("(lambda x=5, y=(lambda q: x + q): y(7))()", 12),
                          ("(lambda a=5, b=(lambda: a): b)()()", 5)])

    def test_overriding_defaults_with_a_default_lambda_is_an_error(self) -> None:
        """Documented: once a default is a lambda, a call may not override any default."""
        with self.assertRaises(SyntaxError):
            _ev("(lambda x=5, y=(lambda q: x + q): y(7))(3)")

    def test_letrec_recursion(self) -> None:
        """Self- and mutually-recursive default lambdas.

        fib with fib(0) = fib(1) = 1 runs 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, so
        fib(10) = 89. isOdd/isEven recurse into each other down to 0.
        """
        fib = "(lambda n, fib=(lambda n: 1 if n <= 1 else fib(n - 1) + fib(n - 2)): fib(n))"
        parity = ("(lambda n, isOdd=(lambda n: False if n == 0 else isEven(n - 1)), "
                  "isEven=(lambda n: True if n == 0 else isOdd(n - 1)): isOdd(n))")
        fact = "(lambda x, f=(lambda n: 1 if n <= 1 else n * f(n - 1)): f(x))"
        self.assertCases([(f"{fib}(10)", 89), (f"{fib}(1)", 1), (f"{parity}(7)", True),
                          (f"{parity}(10)", False), (f"{fact}(5)", 120)])


class TestEnvironment(_Cases):
    """Caller-supplied variables, shadowing, addFunctions, and evalAst on a reused tree."""

    def test_caller_variables(self) -> None:
        """Names are looked up in the environment the caller passes."""
        self.assertCases([("x - 1", 2), ("x * x", 9)], env={"x": 3})

    def test_caller_variables_shadow_builtins(self) -> None:
        """A caller variable named like a builtin wins."""
        self.assertCases([("e", 2)], env={"e": 2})

    def test_add_functions_false(self) -> None:
        """Without addFunctions the builtins are absent; caller variables still work."""
        self.assertEqual(interpreter.evalString("x * 2", {"x": 4}, addFunctions=False), 8)
        with self.assertRaises(Exception):  # noqa: B017 - the error type is not documented
            interpreter.evalString("exp(0)", {}, addFunctions=False)

    def test_callers_environment_is_not_modified(self) -> None:
        """Evaluation neither adds builtins to nor rebinds names in the caller's dict."""
        env = {"x": 1}
        _ev("[x for x in range(3)]", env)
        _ev("(lambda x: x)(5)", env)
        self.assertEqual(env, {"x": 1})

    def test_eval_ast_on_a_reused_tree(self) -> None:
        """A filter parsed once and evaluated per record, as bestMotifsOnly does."""
        tree = ast.parse("score > 0.5 and name == 'abf1'")
        self.assertIs(interpreter.evalAst(tree, {"score": 0.7, "name": "abf1"}), True)
        self.assertIs(interpreter.evalAst(tree, {"score": 0.2, "name": "abf1"}), False)
        self.assertIs(interpreter.evalAst(tree, {"score": 0.7, "name": "reb1"}), False)
        self.assertEqual(interpreter.evalAst(ast.parse("2 * pi")), 2 * math.pi)  # no env

    def test_comments_are_ignored(self) -> None:
        """Python comments may annotate a config."""
        self.assertEqual(_ev("{'a': 1,  # the a value\n 'b': 2}  # trailing\n"),
                         {"a": 1, "b": 2})


class TestRejected(unittest.TestCase):
    """Anything outside the language raises, and payloads with side effects have none.

    ``CANARY`` in a payload is replaced by the repr of a path in a fresh temp directory; each
    such payload would create that file or directory if it were executed.
    """

    def setUp(self) -> None:
        self.tmpDir = tempfile.mkdtemp(prefix="test_interpreter_")
        self.canary = os.path.join(self.tmpDir, "canary")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpDir, ignore_errors=True)

    def assertRejected(self, exprs: list[str]) -> None:
        """Each expression raises, and no canary file appears."""
        for expr in exprs:
            expr = expr.replace("CANARY", repr(self.canary))
            with self.subTest(expr=expr):
                with self.assertRaises(Exception):  # noqa: B017 - see the class docstring
                    _ev(expr)
                self.assertFalse(os.path.exists(self.canary))

    def test_side_effect_payloads(self) -> None:
        """Ways to reach open/os through names, builtins, lambdas, formats and statements."""
        self.assertRejected([
            "open(CANARY, 'w')",
            "__import__('os').mkdir(CANARY)",
            "exec('open(CANARY, \"w\")')",
            "eval(\"open(CANARY, 'w')\")",
            "compile('1', 'f', 'eval')",
            "__builtins__['open'](CANARY, 'w')",
            "exp.__globals__['__builtins__']['open'](CANARY, 'w')",
            "[open(CANARY, 'w') for _ in [1]]",
            "(lambda: open(CANARY, 'w'))()",
            "'{0}'.format(open(CANARY, 'w'))",
            "f'{open(CANARY, \"w\")}'",
            "import os; os.mkdir(CANARY)",
            "x = open(CANARY, 'w')",
            "(x := open(CANARY, 'w'))",
        ])

    def test_attribute_access(self) -> None:
        """Only ``.format`` on a string may be used; nothing may be reached through it."""
        self.assertRejected([
            "(1).__class__", "'abc'.upper()", "''.join(['a'])", "[].append(1)",
            "{}.keys()", "exp.__globals__", "(lambda: 0).__code__",
            "''.__class__.__mro__[1].__subclasses__()", "'x'.format.__globals__",
            "(5).format", "[1].format(2)",
        ])

    def test_names_outside_the_environment(self) -> None:
        """Dunder names and Python builtins that are not in the documented list."""
        self.assertRejected([
            "__builtins__", "__name__", "__import__", "globals()", "locals()", "vars()",
            "getattr(1, 'real')", "type(1)", "print(1)", "str(1)", "int('3')",
            "undefinedName",
        ])

    def test_statements(self) -> None:
        """A config is one expression; statements of any kind are refused."""
        self.assertRejected([
            "import os", "from os import path", "x = 1", "x += 1", "del x",
            "def f(): pass", "class A: pass", "for i in range(3): pass", "while False: pass",
            "assert False", "raise ValueError", "pass", "1; 2", "", "global x",
        ])

    def test_other_expression_forms(self) -> None:
        """Syntax outside the BNF: generators, sets, starred args, slices, bit operations,
        identity tests, unary plus/invert, and calling a non-function."""
        self.assertRejected([
            "(x for x in range(3))", "sum(x for x in range(3))", "{1, 2}",
            "{x for x in range(3)}", "[*range(3)]", "max(*[1, 2])", "{**{'a': 1}}",
            "[1, 2, 3][0:2]", "5 & 3", "5 | 3", "5 ^ 3", "1 << 2", "~5", "+5", "3 is 3",
            "3 is not 4", "5(1)", "'abc'(1)",
        ])


class TestEvalFile(unittest.TestCase):
    """evalFile on real config files."""

    def test_json_configs_load_like_json(self) -> None:
        """Every schema test case that is plain JSON (31 of the 35 real configs; the other
        four, makePisaFigure_*, use the expression language) and the generator test config
        load exactly as the json module loads them."""
        fnames = sorted(glob.glob(os.path.join(_TESTCASE_DIR, "*.json"))) + [_GENERATOR_CONFIG]
        nPlain = 0
        for fname in fnames:
            with open(fname, "r") as fp:
                text = fp.read()
            try:
                expected = json.loads(text)
            except json.JSONDecodeError:
                self.assertTrue(os.path.basename(fname).startswith("makePisaFigure"), fname)
                continue
            nPlain += 1
            with self.subTest(config=os.path.basename(fname)):
                self.assertEqual(interpreter.evalFile(fname), expected)
        self.assertGreaterEqual(nPlain, 30)

    def test_real_config_with_nested_lambdas(self) -> None:
        """``makePisaFigure_good_0.json``, a real figure config built from nested letrec
        lambdas and comprehensions, expands as worked out by hand from its text.

        It binds workdir/tf="klf4"/strand="positive"/mode="graph" as outer defaults, then
        defines per-model config builders as inner default lambdas, and builds one
        "graph-configs" entry per model in ["solo", "transformation", "combined",
        "residual"] (mode is "graph", so "plot-configs" is empty).
        """
        got = interpreter.evalFile(os.path.join(_TESTCASE_DIR, "makePisaFigure_good_0.json"))
        workdir = "/n/projects/cm2363/bpreveal/test/acceptance/oskn-5.0.0-rc2"
        self.assertEqual(got["plot-configs"], [])
        self.assertEqual((got["width"], got["height"]), (7, 6))
        self.assertEqual(got["output-png"], workdir + "/shap/pisa_klf4_positive_graph.png")
        models = ["solo", "transformation", "combined", "residual"]
        self.assertEqual(len(got["graph-configs"]), 4)
        left = {"combined": 0.1, "residual": 0.6, "solo": 0.1, "transformation": 0.6}
        bottom = {"combined": 0.1, "residual": 0.1, "solo": 0.6, "transformation": 0.6}
        for model, cfg in zip(models, got["graph-configs"]):
            with self.subTest(model=model):
                self.assertEqual(cfg["pisa"],
                                 {"h5-name": f"{workdir}/shap/pisa_{model}_klf4_positive.h5"})
                self.assertEqual(cfg["importance"],
                                 {"bigwig-name": f"{workdir}/shap/klf4_{model}_profile.bw",
                                  "show-sequence": True})
                self.assertEqual(cfg["predictions"],
                                 {"bigwig-name": f"{workdir}/pred/klf4_{model}_positive.bw"})
                self.assertEqual(cfg["annotations"],
                                 {"bed-name": f"{workdir}/scan/klf4_{model}_profile_filt.bed"})
                self.assertEqual(cfg["coordinates"]["genome-window-start"], 180923752)
                self.assertEqual(cfg["figure"]["left"], left[model])
                self.assertEqual(cfg["figure"]["bottom"], bottom[model])
                self.assertEqual(cfg["min-value"], 0.1)
        bpreveal.schema.makePisaFigure.validate(got)

    def test_config_with_expressions(self) -> None:
        """A prepareBed config written with comments and expressions expands as worked out
        by hand, and the result passes the prepareBed schema."""
        text = """# prepareBed config, written with the expression language.
{
    "genome": "sacCer3.fa",
    "output-length": 1000,
    "input-length": 1000 + 2 * 1046,          # receptive-field padding
    "max-jitter": 2 ** 7,
    "splits": {
        "train-chroms": ["chr" + c for c in ["I", "II", "III", "IV"]],
        "val-chroms": ["chr{0}".format(c) for c in ["V"]],
        "test-chroms": [],
        "regions": ["peaks.bed"],
    },
    "heads": [{"bigwig-names": ["{0}_{1}.bw".format(p, s) for s in ["pos", "neg"]],
               "max-quantile": 1 - 1 / 4,
               "min-quantile": 1 / 8 if p == "pho4" else 0}
              for p in ["pho4", "abf1"]],
    "output-prefix": "out",
    "resize-mode": "center",
    "remove-overlaps": false,
    "num-threads": max(1, min(20, 4 * 8)),
    "verbosity": "INFO",
}
"""
        expected = {
            "genome": "sacCer3.fa", "output-length": 1000, "input-length": 3092,
            "max-jitter": 128,
            "splits": {"train-chroms": ["chrI", "chrII", "chrIII", "chrIV"],
                       "val-chroms": ["chrV"], "test-chroms": [], "regions": ["peaks.bed"]},
            "heads": [{"bigwig-names": ["pho4_pos.bw", "pho4_neg.bw"], "max-quantile": 0.75,
                       "min-quantile": 0.125},
                      {"bigwig-names": ["abf1_pos.bw", "abf1_neg.bw"], "max-quantile": 0.75,
                       "min-quantile": 0}],
            "output-prefix": "out", "resize-mode": "center", "remove-overlaps": False,
            "num-threads": 20, "verbosity": "INFO"}
        tmpDir = tempfile.mkdtemp(prefix="test_interpreter_")
        try:
            fname = os.path.join(tmpDir, "config.json")
            with open(fname, "w") as fp:
                fp.write(text)
            got = interpreter.evalFile(fname)
        finally:
            shutil.rmtree(tmpDir)
        self.assertEqual(got, expected)
        bpreveal.schema.prepareBed.validate(got)


load_tests = suiteSetup.subprocessLoadTests(tags=set())


if __name__ == "__main__":
    unittest.main()
# Copyright 2022-2025 Charles McAnany. This file is part of BPReveal. BPReveal is free software: You can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 2 of the License, or (at your option) any later version. BPReveal is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details. You should have received a copy of the GNU General Public License along with BPReveal. If not, see <https://www.gnu.org/licenses/>.  # noqa
