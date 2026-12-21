"""APEDP Safety: hardened string-in parsing and bounded symbolic limits.

Threat model (string-in paths):
- Attacker controls a formula string via REST API (``/repair/anomalies``,
  ``/metrology/propagate``, ``/discover/*`` template priors), CSV content,
  or epistemic tournament inputs.
- Raw ``sympy.parse_expr`` / ``sympify`` on such input allows attribute
  access (``__class__``, ``__import__``) and dunder traversal, plus
  denial-of-service via pathological ``limit`` / integration calls that
  never return.
- Mitigations here: strict allowlist pre-checks, length caps, no attribute
  access, restricted ``local_dict``, and wall-clock timeouts on ``limit``.

This module is deliberately dependency-free (stdlib + sympy only).
"""
from __future__ import annotations

import ast
import contextlib
import io
import keyword
import logging
import operator
import re
import threading
import tokenize
import unicodedata
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import convert_xor, standard_transformations, stringify_expr

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_FORMULA_DEPTH",
    "MAX_FORMULA_LENGTH",
    "MAX_NAME_LENGTH",
    "FormulaResourceError",
    "LimitTimeout",
    "limit_with_timeout",
    "parse_within",
    "plain_names",
    "quiet_float_warnings",
    "safe_parse_expr",
    "safe_parse_pde",
]

MAX_FORMULA_LENGTH = 2000

#: How deeply a formula may nest, counted on the syntax tree of the code SymPy's parser writes for it (each sign,
#: operator, call and name is one level). Python's own tokenizer already stops brackets at 200 levels, so only chains
#: of signs or operators (``------x``, ``x+x+…+x``) go deeper. Until 30 November 2026 the only bound on them was the
#: interpreter's recursion limit, so the same formula was refused or accepted depending on what else had run in the
#: process: on the stage branch's CI something had raised the limit, and ``"-" * 1900 + "x"`` was accepted where it is
#: refused under the default. The deepest of the 53,659 formula texts in the repository nests 30 levels; at the
#: default limit of 1000, chains up to about 980 levels were accepted. 500 keeps every formula well inside the default
#: limit, so the answer no longer depends on it.
MAX_FORMULA_DEPTH = 500

#: Rejected wherever they appear: dunder access, attribute access on the modules
#: that lead to execution, calls to IO/execution primitives, statement separators
#: and shell/backtick forms. These are unambiguous prefixes of an attack, so a
#: substring test is the right test for them.
@contextlib.contextmanager
def quiet_float_warnings() -> Iterator[None]:
    """Silence numpy's floating-point warnings around a *deliberate* probe.

    The falsifier and the boundary auditor evaluate models **at** their singular
    points on purpose (x -> 0, M -> 1, v -> c, eps -> 0). numpy reports every
    resulting divide-by-zero / invalid / overflow through the warnings machinery,
    while the caller turns the non-finite value into a finding, so at those call
    sites the warning is pure duplication -- and roughly 125 of them per test run
    made a *real* numerical warning impossible to spot.

    Narrowing the silence to the probe is the point: it keeps the noise out of the
    suite without hiding numerical problems in an ordinary fit elsewhere.
    Usable both as a context manager and as a decorator.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


_FORBIDDEN_SUBSTRINGS = (
    "__",
    "os.",
    "sys.",
    "open(",
    "eval(",
    "exec(",
    "compile(",
    "globals(",
    "locals(",
    "class ",
    "def ",
    ";",
    "\n",
    "\r",
    "`",
)

#: Rejected only as whole words. Matching these as substrings rejected legitimate
#: engineering names -- ``importance``, ``getattr_index``, ``hasattr_flag`` were
#: refused with "Forbidden token", which is a false positive on real work rather
#: than a defence. A word-boundary test keeps the defence and drops the noise; the
#: executed-expression protections are the symbol allowlist below plus the dunder
#: and call forms above, not this list.
_FORBIDDEN_IDENTIFIERS = (
    "import",
    "getattr",
    "setattr",
    "hasattr",
    "eval",
    "exec",
    "compile",
    "globals",
    "locals",
    "lambda",
    "class",
    "def",
)

_SAFE_FUNCS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sign": sp.sign,
    # Lowercase aliases, for the same reason every other function here has one:
    # ``min(...)`` is the natural way to write a bounded physical law (the canonical
    # benchmark contracts all use it), and without the alias the parser resolves
    # ``min`` to a plain Symbol, so ``min(a, b)`` fails with "'Symbol' object is not
    # callable". The allowlist below governs what survives parsing either way, so
    # this closes an ergonomics gap rather than opening a surface.
    "min": sp.Min,
    "max": sp.Max,
    "Min": sp.Min,
    "Max": sp.Max,
    # ``ln`` is the engineering spelling of the natural log and shows up in
    # hand-written priors and in laws the search returns. Without the alias the
    # parser resolves it to a plain Symbol, so ``ln(x)`` fails with "'Symbol'
    # object is not callable" -- the same ergonomics gap as min/max above, and
    # closed the same way: the allowlist bounds what survives parsing, so adding
    # a name here widens the accepted vocabulary, not the executable surface.
    "ln": sp.log,
    "Heaviside": sp.Heaviside,
    "re": sp.re,
    "im": sp.im,
    "conjugate": sp.conjugate,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "gamma": sp.gamma,
    "zeta": sp.zeta,
    "besselj": sp.besselj,
    "bessely": sp.bessely,
    "besseli": sp.besseli,
    "besselk": sp.besselk,
    "Piecewise": sp.Piecewise,
    "piecewise": sp.Piecewise,
    "pi": sp.pi,
    "E": sp.E,
    "EulerGamma": sp.EulerGamma,
}

#: Public name for the allowlist above. ``apedp.safety`` is a re-export
#: façade, and ``apedp.epistemic`` needs to know which identifiers the parser
#: resolves to functions so it can shadow every *other* identifier with a
#: Symbol (physics ``I`` is current, not sqrt(-1)). Importing ``_SAFE_FUNCS``
#: from the façade made a private name part of a cross-package contract, and
#: the façade never declared it, so the import failed. Same dict object, not a
#: copy: extending one name extends both.
SAFE_FUNCTIONS = _SAFE_FUNCS

_TRANSFORMATIONS = (*standard_transformations, convert_xor)

#: Characters that have no place in a formula. Quotes make text literals and, with a prefix, f-strings, whose contents
#: Python evaluates as code and which the tokenizer of Python 3.11 and earlier hands to the parser as one opaque token,
#: so no check on identifiers ever sees inside. Braces and brackets make sets, dictionaries, lists and comprehensions.
#: A colon makes a lambda, a slice or an assignment expression. A backslash continues a line.
_FORBIDDEN_CHARACTERS = frozenset("'\"{}[]\\:#@$?")

#: What the parser's rewritten source may name besides the caller's symbols and the functions of the allowlist: the
#: constructors SymPy's own token and tree rewriting emit (also with ``evaluate=False``). Nothing else, and no builtin.
_PARSER_NAMESPACE: dict[str, Any] = {
    name: getattr(sp, name) for name in (
        "Integer", "Float", "Rational", "Number", "Symbol", "Function", "Lambda", "I", "oo", "nan", "zoo",
        "factorial", "factorial2", "Add", "Mul", "Pow", "And", "Or", "Not", "Eq", "Ne", "Lt", "Le", "Gt", "Ge")
}


def _parser_globals() -> dict[str, Any]:
    """The namespace a formula is evaluated in: SymPy's constructors, and no Python builtin.

    ``sympy.parse_expr`` runs the rewritten formula through ``eval``. Left to itself it does that in a namespace into
    which it has copied every builtin function (``eval``, ``open``, ``getattr`` and the rest), and ``eval`` adds
    ``__builtins__`` to any namespace that lacks it. A formula that got a call past the checks above would reach them.
    Here ``__builtins__`` is empty and the only names are the ones the rewriting needs. A new dictionary each time:
    ``eval`` may write to it.
    """
    return {"__builtins__": {}, **_PARSER_NAMESPACE}


# A number such as ``1e999999999`` is twelve characters and held a worker for more than ten minutes: sympy builds the
# power of ten exactly (found by this module's own adversarial sweep, 28 November 2026; it was so before the audit's
# repairs too). A literal's decimal exponent is bounded like any other numeric exponent here; the limit is on work.
_LITERAL_EXPONENT_LIMIT = 308      # a float64 holds no more (lowered from 9999 on 30 November 2026)
_MAX_EXPONENT_DIGITS = len(str(_LITERAL_EXPONENT_LIMIT))
_DECIMAL_EXPONENT = re.compile(r"[eE]([+-]?[0-9_]+)[jJ]?\Z")


_NOT_PART_OF_THE_FORMULA = frozenset({tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT,
                                      tokenize.ENDMARKER})

#: SymPy's number constructors, which a formula may spell out: ``x**Rational(1, 2)`` is one of the ways a square
#: root is written here. Each with the most arguments it takes, whether they must be whole numbers, and the words
#: for a refusal. They are allowed on plain numbers only, which makes them another way of writing a literal and
#: nothing more: ``Float(1, 5000000)`` asks for five million digits, ``Rational(9**9**9, 1)`` for the power, and
#: ``Integer(1e9999)`` for a whole number far longer than the formula.
_NUMBER_CONSTRUCTORS: dict[str, tuple[int, bool, str]] = {
    "Rational": (2, True, "one or two whole numbers"),
    "Integer": (1, True, "one whole number"),
    "Float": (1, False, "one plain number"),
}
_WHOLE_NUMBER = re.compile(r"[0-9]+\Z")


def _written_as_plain_numbers(tokens: Sequence[tokenize.TokenInfo], opening: int, most: int, whole: bool) -> bool:
    """Whether the call whose bracket opens at ``opening`` holds one to ``most`` numbers, each with at most a sign."""
    count, position = 0, opening + 1
    while position < len(tokens):
        if tokens[position].type == tokenize.OP and tokens[position].string in ("+", "-"):
            position += 1
        if position >= len(tokens) or tokens[position].type != tokenize.NUMBER:
            return False
        text = tokens[position].string
        if text[-1] in "jJ" or (whole and not _WHOLE_NUMBER.match(text)):
            return False
        count, position = count + 1, position + 1
        if position >= len(tokens) or tokens[position].type != tokenize.OP:
            return False
        if tokens[position].string == ")":
            return 1 <= count <= most
        if tokens[position].string != ",":
            return False
        position += 1
    return False


_COMPARISONS = frozenset({"<", ">", "<=", ">=", "==", "!="})


def _chained_comparison(tokens: Sequence[tokenize.TokenInfo]) -> bool:
    """Whether two comparisons stand in one bracket level, as in ``x > 1 > 0``.

    Python reads that as ``(x > 1) and (1 > 0)``. An evaluated parse cannot decide the ``and`` and refused it; the
    unevaluated parse the bounds are checked in keeps only ``x > 1``. Refused, as before 30 November 2026.
    """
    counts = [0]
    for token in tokens:
        if token.type != tokenize.OP:
            continue
        if token.string in "([{":
            counts.append(0)
        elif token.string in ")]}" and len(counts) > 1:
            counts.pop()
        elif token.string in _COMPARISONS:
            counts[-1] += 1
            if counts[-1] > 1:
                return True
    return False


def _token_objection(s: str, may_call: Callable[[str], bool] | None = None) -> str | None:
    """Why the tokens of ``s`` are not a formula's, or ``None``.

    Read with Python's own tokenizer, so ``.5`` and ``1.e-5`` are numbers and ``x.real`` is attribute access; a check
    on the text cannot tell these apart, and the earlier one refused the two numbers. Text literals of every kind are
    refused here as well as by character, whatever their prefix.

    With ``may_call``, every call in the formula is checked as well: only a name may be called, and only one that
    ``may_call`` passes, or one of SymPy's number constructors on plain numbers. Without this, ``Float(1, 5000000)``
    reached SymPy's own constructor and made a number of five million digits, and a call of a name that is no
    function failed only after its arguments had been worked out, however large (an outside review of 28 November
    2026 reproduced both).
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(s).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError) as exc:
        return f"Unparseable formula {s!r}: {exc}"
    tokens = [token for token in tokens if token.type not in _NOT_PART_OF_THE_FORMULA]
    if _chained_comparison(tokens):
        return f"Unparseable formula {s!r}: a chained comparison is not a formula"
    before: tokenize.TokenInfo | None = None
    for index, token in enumerate(tokens):
        if may_call is not None and token.type == tokenize.OP and token.string == "(" and before is not None:
            if before.type == tokenize.NAME and not keyword.iskeyword(before.string):
                # worded as the ordinary parse worded a call it could not make: callers match on the first words
                if before.string in _NUMBER_CONSTRUCTORS:
                    most, whole, takes = _NUMBER_CONSTRUCTORS[before.string]
                    if not _written_as_plain_numbers(tokens, index, most, whole):
                        return f"Unparseable formula {s!r}: {before.string!r} may be given {takes} only"
                elif not may_call(before.string):
                    return f"Unparseable formula {s!r}: {before.string!r} is not a function a formula may call"
            elif before.type == tokenize.NUMBER or before.string in (")", "!", "!!"):
                return f"Unparseable formula {s!r}: a formula may call a named function only"
        before = token
        kind = tokenize.tok_name.get(token.type, "")
        if token.type == tokenize.OP and token.string in (".", "..."):
            return "Attribute access ('.') is not allowed in formulas"
        if token.type == tokenize.STRING or kind.startswith("FSTRING") or kind.startswith("TSTRING"):
            return "Text literals are not allowed in formulas"
        if token.type == tokenize.NUMBER and token.string[:2].lower() not in ("0x", "0o", "0b"):
            exponent = _DECIMAL_EXPONENT.search(token.string)
            digits = exponent.group(1).replace("_", "").lstrip("+-0") if exponent is not None else ""
            if len(digits) > _MAX_EXPONENT_DIGITS or (digits and int(digits) > _LITERAL_EXPONENT_LIMIT):
                return (f"The number {token.string[:24]!r} has a decimal exponent beyond 1e{_LITERAL_EXPONENT_LIMIT}; "
                        "sympy would build it digit by digit")
    return None


def _rejects_attribute_access(s: str) -> bool:
    """Return True if the string contains attribute access. Floats such as ``3.14``, ``.5`` and ``1.e-5`` do not."""
    return _token_objection(s) == "Attribute access ('.') is not allowed in formulas"


MAX_NAME_LENGTH = 64


def _is_plain_name(name: str) -> bool:
    """Return True iff ``name`` matches ``[A-Za-z][A-Za-z0-9_]*`` within ``MAX_NAME_LENGTH`` in O(n) time."""
    if not name or len(name) > MAX_NAME_LENGTH or not name.isascii():
        return False
    first = name[0]
    if not ("A" <= first <= "Z" or "a" <= first <= "z"):
        return False
    return all(ch.isalnum() or ch == "_" for ch in name[1:])


def plain_names(names: Iterable[Any]) -> list[str]:
    """``names`` as a list of strings, if every one is a plain name; otherwise ``ValueError`` naming the first that is not.

    **Why.** The name of a column ends up inside formulas, and the discovery routes read formulas with
    ``sympy.sympify``, which evaluates them as Python. A "name" that is more than a name (``a+b``, ``f(1)``,
    ``x.real``) is therefore run as code. The route modules that do this are frozen by preregistrations and cannot be
    changed, so the rule is enforced where names come in: every place that takes column names from outside calls this
    first.

    **A plain name** is ASCII letters, digits and underscores, starting with a letter, at most ``MAX_NAME_LENGTH``
    long, not a Python keyword (``lambda``, ``in``, ``is``: a formula cannot use those as symbols), without a double
    underscore, and not used twice. A leading underscore is refused because the system's own fitted parameters are
    named that way (``_c0``, ``_k1``), and a column of that name would be taken for one of them.
    """
    out: list[str] = []
    for raw in names:
        name = raw if isinstance(raw, str) else str(raw)
        if not _is_plain_name(name) or "__" in name or keyword.iskeyword(name):
            raise ValueError(
                f"column name {name[:40]!r} is not a plain name: use letters, digits and underscores, starting with a "
                "letter (not a Python keyword, no double underscore)")
        if name in out:
            raise ValueError(f"column name {name!r} is used twice")
        out.append(name)
    return out


#: Function heads a parsed formula may contain. ``Piecewise`` is in the table of names a formula may use above; it
#: was missing here, so every formula that used it was refused after it had parsed.
_ALLOWED_FUNCTION_NAMES = frozenset({
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "exp", "log", "sqrt", "Abs", "sign", "Min", "Max", "min", "max",
    "Heaviside", "re", "im", "conjugate", "sinh", "cosh", "tanh",
    "erf", "erfc", "gamma", "zeta",
    "besselj", "bessely", "besseli", "besselk", "Piecewise",
})

#: Names the parser itself needs to resolve; never shadowed with Symbols.
_PARSER_INTERNALS = frozenset({"Integer", "Float", "Rational", "Symbol", "I", "oo", "nan", "zoo"})

#: The names a formula may call: the functions of the allowlist, and nothing the parser's own rewriting uses.
_CALLABLE_NAMES = frozenset(name for name, value in _SAFE_FUNCS.items() if callable(value))


def _may_call_in_a_formula(name: str) -> bool:
    return name in _CALLABLE_NAMES


def _may_call_in_a_pde(name: str) -> bool:
    """Any name but the parser's own: an unknown one is the equation's own function, such as ``T(x, t)``."""
    return name == "I" or name not in _PARSER_INTERNALS


def _validate_formula_string(formula_str: str, max_length: int, may_call: Callable[[str], bool]) -> str:
    """Apply the shared string-in policy and return the stripped formula.

    Single source of truth for the pre-parse checks: type, non-emptiness,
    length cap, forbidden substrings/identifiers, and attribute access. Both
    :func:`safe_parse_expr` and :func:`safe_parse_pde` call this, so the two
    allow-lists cannot drift apart -- the duplication is the risk, not the
    policy, which is deliberately identical for both entry points.

    Raises:
        ValueError: on empty input, over-length input, forbidden tokens,
            attribute access, or a call of anything ``may_call`` does not pass.
        TypeError: if ``formula_str`` is not a string.
    """
    if not isinstance(formula_str, str):
        raise TypeError(f"Formula must be a string, got {type(formula_str)}")
    s = formula_str.strip()
    if not s:
        raise ValueError("Empty formula string")
    if len(s) > max_length:
        raise ValueError(f"Formula exceeds max length {max_length} (got {len(s)})")
    # Python reads identifiers in normal form NFKC: full-width or mathematical letters are the plain ones to the
    # compiler and other letters to every check on the text. A formula that changes under that normal form is refused,
    # not rewritten: ``x²`` must not quietly become a symbol named ``x2``.
    if unicodedata.normalize("NFKC", s) != s:
        raise ValueError("Formula contains look-alike characters (it is not in Unicode normal form NFKC)")
    bad = sorted(set(s) & _FORBIDDEN_CHARACTERS)
    if bad:
        raise ValueError(f"Forbidden character in formula: {bad[0]!r}")
    lowered = s.lower()
    for token in _FORBIDDEN_SUBSTRINGS:
        if token.lower() in lowered:
            raise ValueError(f"Forbidden token in formula: {token!r}")
    for identifier in _FORBIDDEN_IDENTIFIERS:
        if re.search(rf"\b{identifier}\b", lowered):
            raise ValueError(f"Forbidden identifier in formula: {identifier!r}")
    objection = _token_objection(s, may_call)
    if objection is not None:
        raise ValueError(objection)
    return s


#: Bounds on what the parser is allowed to *evaluate*. SymPy folds numeric
#: sub-expressions while parsing, so ``9**9**9**9`` or ``zeta(10**7)`` is not a
#: large expression but an unbounded computation, and the allowlist above never
#: sees it because it runs after the parse returns. These are far above anything
#: a physical law uses (exponents are single digits; special-function arguments
#: are order one) and far below what costs time or memory.
MAX_NUMERIC_EXPONENT = 1000
MAX_NUMERIC_POWER_BITS = 20_000
MAX_SPECIAL_FUNCTION_ARGUMENT = 1000
#: The largest size either part of a constant argument may have where SymPy will work the function out to full
#: precision: when the argument has a decimal number or an imaginary part in it. The work grows faster than the
#: number's digits: ``exp`` took about 0.005 s at 1e100, 0.15 s at 1e600, 0.4 s at 1e999 and more than 20 s at
#: 1e9999, and ``sin``, ``cos``, ``tan``, ``tanh``, ``erf`` and ``erfc`` of a number with an imaginary part of 1e9999
#: did the same (measured 30 November 2026). Every allowed function took under 0.05 s at 1e100. A float64 overflows
#: from exp(710), so no law has an argument anywhere near this.
MAX_COMPUTED_ARGUMENT = sp.Float("1e100")
#: The most bits an exact number may have as the argument of a function or under a root (1,000 bits: 301 digits).
#: SymPy takes square factors out of a number before it takes a root of it, and its assumptions ask whether an
#: integer argument is prime, which runs a probable-prime test. Both grow with the number's size: a root took 0.02 s
#: at 1,000 bits and 2.5 s for ``sqrt(1000! + 1)`` (8,530 bits), and ``Abs`` of 127 numbers like ``1000! - 1`` in
#: one formula took 17.6 s (measured 30 November 2026).
MAX_EXACT_ARGUMENT_BITS = 1000
#: The largest sum of the whole exponents in an argument of ``re`` or ``im`` (100). They split the argument into its
#: real and imaginary parts, and so write a power of anything that may be complex out in full: ``cos(y)**n`` becomes
#: n + 1 terms with binomial coefficients, which took 0.2 s at n = 100, 1 s at 200 and did not end at 1,000 (found by a
#: random sweep on 30 November 2026; ``re((x + I)**1000)`` too). The repository's formulas use ``re`` and ``im`` on
#: plain arguments only.
MAX_SPLIT_POWER = 100

#: Functions whose value at a large numeric argument stays symbolic or is cheap.
#: Every other function head (gamma, zeta, the Bessel family, factorial written
#: as ``n!``) is held to ``MAX_SPECIAL_FUNCTION_ARGUMENT``.
_CHEAP_AT_LARGE_ARGUMENT = frozenset({
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log",
    "Abs", "sign", "Heaviside", "re", "im", "conjugate",
    "sinh", "cosh", "tanh", "erf", "erfc",
})


class FormulaResourceError(ValueError):
    """A formula whose evaluation would exceed the parser's resource bounds."""


#: Function heads that are not held to that limit though they are not in the set above: ``sqrt`` is a power, which
#: the rule for powers bounds, and the others compare or choose among their arguments.
_NOT_HELD_TO_THE_LIMIT = _CHEAP_AT_LARGE_ARGUMENT | {"sqrt", "Min", "Max", "Piecewise"}



def _bits(number: sp.Rational) -> tuple[int, int]:
    return abs(int(number.p)).bit_length(), int(number.q).bit_length()


def _numbers_within_reach(arg: sp.Basic, where: str) -> None:
    """Refuse a number inside a function's argument, or under a root, that SymPy would work on at length.

    Every number in ``arg`` counts, whatever stands beside it: ``sqrt((1000! + 1)*x)`` takes square factors out of the
    integer though ``x`` is there, and ``sin(pi + 1e9999*I)`` works out ``sinh(1e9999)``. An exact number may have at
    most ``MAX_EXACT_ARGUMENT_BITS`` bits; a decimal one at most ``MAX_COMPUTED_ARGUMENT`` in size.
    """
    for atom in arg.atoms(sp.Number):
        if atom.is_Rational:
            if max(_bits(atom)) > MAX_EXACT_ARGUMENT_BITS:
                raise FormulaResourceError(f"An exact number of more than {MAX_EXACT_ARGUMENT_BITS} bits {where}")
        elif atom.is_finite is not True or abs(atom) > MAX_COMPUTED_ARGUMENT:
            raise FormulaResourceError(f"A number beyond {MAX_COMPUTED_ARGUMENT:.0e} {where}")


def _size(expr: Any, memo: dict[Any, int]) -> int:
    """An upper bound, in bits, on the exact numbers SymPy builds from ``expr`` by its arithmetic.

    Only exact numbers grow: a decimal one keeps its precision, and a power of a sum or a function (``(x + 1)**512``,
    ``sin(x)**512``) is left as it is written. An exact number counts its numerator's and denominator's bits; a sum or
    a product the sum of its parts (a sum collects its terms' coefficients over a common denominator); a power to a
    whole number ``n`` its base's exact coefficient ``n`` times, since SymPy raises that (``(1000!*x)**1000`` is
    ``1000!**1000*x**1000``); anything else the largest of its parts.
    """
    if not isinstance(expr, sp.Basic):
        return 0
    if expr in memo:
        return memo[expr]
    if expr.is_Rational:
        size = sum(_bits(expr))
    elif not expr.args:
        size = 0
    elif isinstance(expr, (sp.Add, sp.Mul)):
        size = sum(_size(arg, memo) for arg in expr.args)
    elif isinstance(expr, sp.Pow):
        base, exponent = expr.args
        size = _size(base, memo) + _size(exponent, memo)
        if exponent.is_Integer:
            size += _coefficient_size(base, memo) * int(min(abs(exponent), MAX_NUMERIC_EXPONENT + 1))
    else:
        size = max(_size(arg, memo) for arg in expr.args)
    memo[expr] = size
    return size


def _coefficient_size(base: Any, memo: dict[Any, int]) -> int:
    """The bits of the exact numbers a power to a whole number raises: the base itself, or a product's exact factors."""
    if isinstance(base, sp.Basic) and base.is_Rational:
        return _size(base, memo)
    if isinstance(base, sp.Mul):
        return sum(_size(arg, memo) for arg in base.args if arg.is_Rational)
    return 0


def _held(function: Any) -> bool:
    """Whether a function is held to ``MAX_SPECIAL_FUNCTION_ARGUMENT``: one of SymPy's own that grows at length.

    A function the formula names and SymPy does not define (``u(2000)`` in an equation) is not: nothing is worked out.
    """
    from sympy.core.function import UndefinedFunction

    if isinstance(function, UndefinedFunction) or not isinstance(function, type):
        return False
    if function in (sp.Derivative, sp.Integral):         # left as they are written; a derivative's order has its own bound
        return False
    return getattr(function, "__name__", "") not in _NOT_HELD_TO_THE_LIMIT


def _numeric_value(arg: sp.Basic) -> complex | None:
    """A constant argument's value to 15 digits, or None where it has a symbol. Its numbers are bounded by then."""
    if arg.free_symbols:
        return None
    try:
        return complex(sp.N(arg, 15))
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return complex("nan")


#: What ``_value_bits`` gives for a value that is not a finite number: more than any bound.
_NOT_A_FINITE_NUMBER = 1 << 62


def _magnitude_bits(number: sp.Float) -> int:
    """How many bits the integer part of a decimal number has, or of its reciprocal below 1: its binary exponent."""
    _sign, mantissa, exponent, bit_count = number._mpf_
    if not mantissa:                                     # zero, or mpmath's infinity or nan
        return 0 if number.is_zero else _NOT_A_FINITE_NUMBER
    return abs(int(exponent) + int(bit_count))


def _parts(value: sp.Expr) -> list[sp.Basic] | None:
    """A constant's real and imaginary parts worked out to 15 digits.

    ``None`` where SymPy leaves the constant as it is written, so nothing is worked out (an integral of a function the
    formula names, ``Integral(T(x), (x, 0, 2000))``); ``[nan]`` where it has no finite value. The constant's own parts
    are within the bounds by then, so working it out is quick: a function's constant argument is at most
    ``MAX_COMPUTED_ARGUMENT`` and every other constant at most ``MAX_NUMERIC_POWER_BITS`` bits.
    """
    try:
        real, imaginary = sp.N(value, 15).as_real_imag()
    except (TypeError, ValueError, OverflowError, ZeroDivisionError, ArithmeticError):
        return [sp.nan]
    if any(part.has(sp.nan, sp.zoo, sp.oo, sp.S.NegativeInfinity) for part in (real, imaginary)):
        return [sp.nan]
    if not (real.is_Number and imaginary.is_Number):
        return None
    return [real, imaginary]


def _value_bits(value: sp.Expr) -> int:
    """The magnitude in bits of a constant's real and imaginary parts (the larger), as ``_magnitude_bits`` counts it."""
    parts = _parts(value)
    if parts is None:
        return 0
    bits = 0
    for part in parts:
        if isinstance(part, sp.Float):
            bits = max(bits, _magnitude_bits(part))
        elif part.is_Rational:
            bits = max(bits, *_bits(part))
        else:
            return _NOT_A_FINITE_NUMBER
    return bits


def _built_within_reach(value: Any) -> None:
    """Refuse a number a step built that is too large: a decimal or a constant beyond ``MAX_NUMERIC_POWER_BITS`` bits.

    Exact numbers are estimated before they are built (``_size``). Decimal numbers and constants (``exp(10**9)``,
    ``E**1000``) are cheap to build at any size, so they are looked at once built, before anything else uses them. A
    decimal counts the bits its integer part has, which is what ``// 1`` builds from it: on 30 November 2026 an outside
    review built a 996-million-bit integer from ``((1e300)**1000)**1000 // 1`` in 0.16 s and held the parser with
    ``... % pi``. A constant counts the same of its value: ``exp(10**9)`` was accepted, and SymPy then worked out
    ``Heaviside(sin(exp(10**9)))`` and ``(exp(10**9) + 1)**2 - exp(2*10**9) - 2*exp(10**9) > 0`` to more than a
    thousand million bits to find their signs, without end.
    """
    if not isinstance(value, sp.Basic):
        return
    if isinstance(value, sp.Float):
        numbers: list[sp.Basic] = [value]
    elif value.args and isinstance(value, sp.Expr) and value.is_number:
        if _value_bits(value) > MAX_NUMERIC_POWER_BITS:
            raise FormulaResourceError(f"A constant beyond {MAX_NUMERIC_POWER_BITS} bits")
        return
    else:
        numbers = [arg for arg in value.args if isinstance(arg, sp.Float)]
    for number in numbers:
        if _magnitude_bits(number) > MAX_NUMERIC_POWER_BITS:
            raise FormulaResourceError(f"A decimal number beyond {MAX_NUMERIC_POWER_BITS} bits")


def _each_value(value: Any) -> Iterator[sp.Basic]:
    """The SymPy objects in an argument: the argument, or the members of a tuple or list such as Piecewise's pairs."""
    if isinstance(value, sp.Basic):
        yield value
    elif isinstance(value, (tuple, list)):
        for member in value:
            yield from _each_value(member)


#: The constructors the parser's own rewriting writes (``Integer (2 )``, ``Float ('1.5' )``, ``Symbol ('x' )``). The
#: token checks allow a formula to call them on plain numbers only, so their arguments need no other bound.
_CONSTRUCTORS = frozenset({"Integer", "Float", "Rational", "Symbol", "Function", "Number"})

_BINARY: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_,                 # ``(x > 0) & (x < 2)``: SymPy's And and Or
}
_UNARY: dict[type, Callable[[Any], Any]] = {
    ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_, ast.Invert: operator.invert,  # ``~``: Not
}
_COMPARE: dict[type, Callable[[Any, Any], Any]] = {
    ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class _BoundedEvaluation:
    """Evaluate the code SymPy's parser writes for a formula, as ``eval`` would, checking each step before taking it.

    SymPy's ``parse_expr`` rewrites a formula into a line of Python and ``eval``s it. This walks that line's syntax
    tree instead and performs the same operations in the same order (the same operators on the same objects), so an
    accepted formula comes out exactly as ``eval`` would give it, to the last bit of every decimal. Before a power, a
    product, a sum or a function is worked out, its operands are checked, so nothing is worked out unbounded.

    Since 30 November 2026 this is the parse. The guard before it replayed SymPy's own unevaluated tree, threw the
    replay away and parsed a second time with SymPy evaluating freely. Every way the two differed was a way past the
    bounds: a function whose arguments were not plain numbers (``re(9 + I)``, ``log(E)``, ``Min(9, 9 + pi)``) stayed
    inert in the replay and was worked out without bounds in the second parse (an outside review of that day
    reproduced 20 such formulas). SymPy's unevaluated tree cannot serve as the result either: it flattens ``(a*b)*c``
    and ``a*(b*c)`` into one product, which builds a different expression from the one ``eval`` builds.
    """

    def __init__(self, local_dict: Mapping[str, Any], global_dict: Mapping[str, Any]) -> None:
        self._local, self._global = local_dict, global_dict
        self._memo: dict[Any, int] = {}

    def size(self, value: Any) -> int:
        return _size(value, self._memo)

    def __call__(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self._local:
                return self._local[node.id]
            if node.id in self._global:
                return self._global[node.id]
            raise NameError(f"name {node.id!r} is not defined")
        if isinstance(node, (ast.Tuple, ast.List)):
            members = [self(member) for member in node.elts]
            return tuple(members) if isinstance(node, ast.Tuple) else members
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](self(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = self(node.left), self(node.right)
            self.check_binary(type(node.op), left, right)
            built = _BINARY[type(node.op)](left, right)
            _built_within_reach(built)
            return built
        if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
            left = self(node.left)
            result: Any = True
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                right = self(comparator)
                result = _COMPARE[type(op)](left, right)
                if len(node.ops) > 1 and not result:     # Python's ``a < b < c``: ``bool`` of a relational raises,
                    return result                        # as it did in ``eval``
                left = right
            return result
        if isinstance(node, ast.BoolOp):
            outcome: Any = None
            for member in node.values:
                outcome = self(member)
                if (not outcome) if isinstance(node.op, ast.And) else bool(outcome):
                    return outcome
            return outcome
        if isinstance(node, ast.Call) and not any(isinstance(arg, ast.Starred) for arg in node.args):
            function = self(node.func)
            args = [self(arg) for arg in node.args]
            if any(keyword.arg is None for keyword in node.keywords):
                raise ValueError("a call with ** is not a formula")
            keywords = {str(keyword.arg): self(keyword.value) for keyword in node.keywords}
            self.check_call(function, args)
            built = function(*args, **keywords)
            _built_within_reach(built)
            return built
        raise ValueError(f"{type(node).__name__} is not part of a formula")

    def check_binary(self, op: type, left: Any, right: Any) -> None:
        if op is ast.Pow:
            if isinstance(right, sp.Basic) and right.is_Number and (
                    right.is_finite is not True or abs(right) > MAX_NUMERIC_EXPONENT):
                raise FormulaResourceError(f"Numeric exponent exceeds the limit of {MAX_NUMERIC_EXPONENT}")
            whole = isinstance(right, sp.Basic) and bool(right.is_Integer)
            if not whole:
                for base in _each_value(left):
                    _numbers_within_reach(base, "under a root or a power that is not a whole number")
                for exponent in _each_value(right):
                    _numbers_within_reach(exponent, "in an exponent that is not a whole number")
            times = int(abs(right)) if whole else 0
            estimate = self.size(left) + self.size(right) + _coefficient_size(left, self._memo) * times
        else:
            estimate = self.size(left) + self.size(right)
        if estimate > MAX_NUMERIC_POWER_BITS:
            names: dict[type, str] = {ast.Pow: "power", ast.Mult: "product", ast.Div: "quotient"}
            what = names.get(op, "sum")
            raise FormulaResourceError(f"Numeric {what} is too large to evaluate (over {MAX_NUMERIC_POWER_BITS} bits)")

    def check_call(self, function: Any, args: Sequence[Any]) -> None:
        name = getattr(function, "__name__", "")
        if name in _CONSTRUCTORS and function is self._global.get(name, self._local.get(name)):
            return
        values = [value for arg in args for value in _each_value(arg)]
        for value in values:
            _numbers_within_reach(value, f"in an argument to {name!r}")
            # A constant such as exp(1000) or 2*pi + 10**300 is held as an exact number is: SymPy works out its sign
            # (Heaviside, Abs, sign, a comparison) to as many bits as it has.
            if (isinstance(value, sp.Expr) and value.args and value.is_number
                    and _value_bits(value) > MAX_EXACT_ARGUMENT_BITS):
                raise FormulaResourceError(f"A constant of more than {MAX_EXACT_ARGUMENT_BITS} bits in an argument to {name!r}")
        if function in (sp.re, sp.im):
            split = sum(int(abs(power.exp)) for value in values for power in value.atoms(sp.Pow)
                        if power.exp.is_Integer and not power.base.is_extended_real)
            if split > MAX_SPLIT_POWER:
                raise FormulaResourceError(f"Whole powers adding up to more than {MAX_SPLIT_POWER} in an argument to {name!r}")
        if function is sp.Derivative:
            for value in values[1:]:
                if value.is_Number and (value.is_finite is not True or abs(value) > MAX_NUMERIC_EXPONENT):
                    raise FormulaResourceError(f"A derivative of order above {MAX_NUMERIC_EXPONENT}")
        elif _held(function):
            for value in values:
                number = _numeric_value(value) if isinstance(value, sp.Expr) else None
                if number is not None and not (abs(number.real) <= MAX_SPECIAL_FUNCTION_ARGUMENT
                                               and abs(number.imag) <= MAX_SPECIAL_FUNCTION_ARGUMENT):
                    raise FormulaResourceError(
                        f"Numeric argument to {name!r} exceeds the limit of {MAX_SPECIAL_FUNCTION_ARGUMENT}"
                    )


def _depth(tree: ast.AST) -> int:
    """How many expression levels ``tree`` nests, counted without recursion (the count must not need the stack)."""
    deepest, waiting = 0, [(tree, 0)]
    while waiting:
        node, depth = waiting.pop()
        depth += isinstance(node, ast.expr)
        deepest = max(deepest, depth)
        waiting.extend((child, depth) for child in ast.iter_child_nodes(node))
    return deepest


def _bounded_parse(s: str, local_dict: dict[str, object], what: str = "formula") -> Any:
    """Parse ``s`` once, evaluating it step by step under the bounds; the result is the formula.

    Raises :class:`FormulaResourceError` if the evaluation would run unbounded, ``ValueError`` if it cannot be parsed.
    SymPy's own rewriting (numbers, symbols, ``^``, ``n!``) writes the code; :class:`_BoundedEvaluation` runs it.
    SymPy's parser itself works nothing out: it only rewrites the text.
    """
    global_dict = _parser_globals()
    try:
        code = stringify_expr(s, local_dict, global_dict, _TRANSFORMATIONS)
        tree = ast.parse(code.strip(), mode="eval")
        if _depth(tree) > MAX_FORMULA_DEPTH:
            raise FormulaResourceError(f"Formula is nested too deeply to evaluate safely (over {MAX_FORMULA_DEPTH} levels)")
        return _BoundedEvaluation(local_dict, global_dict)(tree)
    except FormulaResourceError:
        raise
    except RecursionError as exc:
        raise FormulaResourceError("Formula is nested too deeply to evaluate safely") from exc
    except Exception as exc:
        raise ValueError(f"Unparseable {what} {s!r}: {exc}") from exc


def _a_safe_function_by_name(parsed: Any) -> bool:
    """True if the formula was the bare name of an allowed function, such as ``gamma`` with no argument.

    The parser has always handed back the function itself for that, and one caller reads it:
    ``apedp/mathematical/mathematical_layer.py`` treats it as a candidate with nothing to check. Nothing was called
    and the function is one of the allowed ones, so it is returned as before. The first version of the 27 November
    repair refused it with every other non-expression, and that caller's test failed on the stage branch.
    """
    return isinstance(parsed, sp.FunctionClass) and any(parsed is value for value in _SAFE_FUNCS.values())


def safe_parse_expr(
    formula_str: str,
    extra_symbols: dict[str, sp.Symbol] | None = None,
    max_length: int = MAX_FORMULA_LENGTH,
) -> sp.Expr:
    """Parse a user-supplied formula string with an allowlist policy.

    Raises:
        ValueError: on empty input, over-length input, forbidden tokens,
            attribute access, or unparseable content.
        TypeError: if ``formula_str`` is not a string.
    """
    s = _validate_formula_string(formula_str, max_length, _may_call_in_a_formula)
    # Power operator normalization: allow ^ as alias for **
    # (convert_xor transformation handles this too, kept explicit for clarity)
    # Shadow sympy globals (e.g. beta/gamma/zeta functions) with plain
    # Symbols so variable names like ``beta`` parse as symbols, not as
    # sympy special functions. Parser internals must keep resolving.
    local_dict: dict[str, Any] = dict(_SAFE_FUNCS)
    if extra_symbols:
        local_dict.update(extra_symbols)
    for ident in set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", s)):
        if ident not in local_dict and ident not in _PARSER_INTERNALS:
            local_dict[ident] = sp.Symbol(ident)
    expr = _bounded_parse(s, local_dict)
    if _a_safe_function_by_name(expr):
        return expr
    if not isinstance(expr, sp.Basic):
        # A tuple, a truth value, a number of Python's own: evaluated, and not a formula. Without this check the
        # caller got an AttributeError from the next line instead of the ValueError it handles.
        raise ValueError(f"Unparseable formula {s!r}: it does not evaluate to an expression")
    # Post-check: no unexpected function applications survived (allowlist by name).
    for atom in expr.atoms(sp.Function):
        func_type = type(atom)
        if func_type not in {type(v) for v in _SAFE_FUNCS.values() if isinstance(v, sp.FunctionClass | type)}:
            # Allowlist by name instead of fragile type comparison.
            name = getattr(func_type, "__name__", str(func_type))
            if name not in _ALLOWED_FUNCTION_NAMES:
                raise ValueError(f"Function {name!r} is not in the allowlist")
    return expr


_PDE_FUNCS = ("Derivative", "Integral", "Function")


def _scan_pde_identifiers(s: str) -> tuple[set[str], set[str]]:
    """Return ``(called_identifiers, all_identifiers)`` from ``s`` in strict O(n) time without regex backtracking."""
    called: set[str] = set()
    idents: set[str] = set()
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ch.isascii() and (ch.isalpha() or ch == "_"):
            start = i
            i += 1
            while i < n and s[i].isascii() and (s[i].isalnum() or s[i] == "_"):
                i += 1
            ident = s[start:i]
            idents.add(ident)
            j = i
            while j < n and s[j].isspace():
                j += 1
            if j < n and s[j] == "(":
                called.add(ident)
        else:
            i += 1
    return called, idents


def safe_parse_pde(
    formula_str: str,
    max_length: int = MAX_FORMULA_LENGTH,
) -> sp.Expr:
    """Parse a PDE/ODE residual string (``= 0`` form) with a tight allowlist.

    Same forbidden-token, length-cap, and no-attribute-access policy as
    :func:`safe_parse_expr`, plus ``Derivative`` / ``Integral`` / named
    ``Function`` heads. Unknown callables (``T(x, t)``) become undefined
    functions; bare identifiers become symbols. Anything else that survives
    as a function application must be in the scalar allowlist or be an
    undefined function / Derivative / Integral, else ``ValueError``.
    """
    s = _validate_formula_string(formula_str, max_length, _may_call_in_a_pde)
    local_dict: dict[str, Any] = dict(_SAFE_FUNCS)
    local_dict.update({"Derivative": sp.Derivative, "Integral": sp.Integral, "Function": sp.Function})
    called, idents = _scan_pde_identifiers(s)
    for ident in called:
        if ident in ("E", "pi", "EulerGamma", "I"):
            # Field call form (E(x,t), B(x,t)) beats the scalar constant.
            local_dict[ident] = sp.Function(ident)
        elif ident not in local_dict and ident not in _PARSER_INTERNALS:
            local_dict[ident] = sp.Function(ident)
    for ident in idents:
        if ident not in local_dict and ident not in _PARSER_INTERNALS:
            local_dict[ident] = sp.Symbol(ident)
    expr = _bounded_parse(s, local_dict, "PDE formula")
    if _a_safe_function_by_name(expr):
        return expr
    if not isinstance(expr, sp.Basic):
        raise ValueError(f"Unparseable PDE formula {s!r}: it does not evaluate to an expression")
    for atom in expr.atoms(sp.Function):
        func_type = type(atom)
        name = getattr(func_type, "__name__", str(func_type))
        if name in _ALLOWED_FUNCTION_NAMES or name == "Derivative":
            continue
        # Undefined functions (T, u, psi, ...) are the point of PDE input.
        from sympy.core.function import AppliedUndef

        if isinstance(atom, AppliedUndef):
            continue
        raise ValueError(f"Function {name!r} is not in the PDE allowlist")
    return expr


#: The wall-clock seconds and the memory a parse in its own process may take (:func:`parse_within`).
PARSE_SECONDS = 5.0
PARSE_MEMORY_BYTES = 1 << 30
_PROCESS_CONTEXT: Any = None
_PROCESS_LOCK = threading.Lock()


def _parse_in_a_child(connection: Any, text: str, kind: str, memory_bytes: int) -> None:
    """In the child: hold its memory, parse, and send back the expression or the refusal."""
    with contextlib.suppress(ImportError, ValueError, OSError):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    try:
        parse = safe_parse_pde if kind == "pde" else safe_parse_expr
        connection.send(("ok", parse(text)))
    except Exception as exc:  # noqa: BLE001 - every refusal goes back to the caller by its kind
        connection.send(("refused", type(exc).__name__, str(exc)))
    finally:
        connection.close()


def _process_context() -> Any:
    global _PROCESS_CONTEXT
    with _PROCESS_LOCK:
        if _PROCESS_CONTEXT is None:
            import multiprocessing

            if "forkserver" in multiprocessing.get_all_start_methods():
                server = multiprocessing.get_context("forkserver")
                server.set_forkserver_preload(["apedp_dyn.safety"])
                _PROCESS_CONTEXT = server
            else:
                _PROCESS_CONTEXT = multiprocessing.get_context("spawn")
        return _PROCESS_CONTEXT


def parse_within(text: str, *, seconds: float = PARSE_SECONDS, memory_bytes: int = PARSE_MEMORY_BYTES,
                 kind: str = "expr") -> Any:
    """:func:`safe_parse_expr` (or, with ``kind="pde"``, :func:`safe_parse_pde`) in a process of its own, killed when
    it takes more than ``seconds`` or asks for more than ``memory_bytes``.

    For a formula that comes from outside, such as a web request. The bounds in this module are checks of what SymPy
    would work out, and SymPy has more ways of working things out than any list of checks: three outside reviews in
    three days found ways past them. This is the bound that does not depend on finding them all. A parse that is
    stopped is refused with :class:`FormulaResourceError`. Each call starts a process from a server that has the
    parser loaded already, which costs some milliseconds; the search's own parses do not go through it.
    """
    if not isinstance(text, str):
        raise TypeError("formula must be a string")
    context = _process_context()
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_parse_in_a_child, args=(sender, text, kind, memory_bytes), daemon=True)
    child.start()
    sender.close()
    try:
        if not receiver.poll(seconds):
            raise FormulaResourceError(f"Parsing the formula took longer than {seconds:g} s and was stopped")
        try:
            outcome = receiver.recv()
        except EOFError as exc:
            raise FormulaResourceError("Parsing the formula ran out of the memory it may use and was stopped") from exc
    finally:
        receiver.close()
        if child.is_alive():
            child.kill()
        child.join(5)
    if outcome[0] == "ok":
        return outcome[1]
    kind_of_refusal, message = outcome[1], outcome[2]
    if kind_of_refusal == "FormulaResourceError":
        raise FormulaResourceError(message)
    if kind_of_refusal == "TypeError":
        raise TypeError(message)
    raise ValueError(message)


class LimitTimeout(Exception):
    """Raised when a symbolic limit exceeds its wall-clock budget."""


#: Bound on concurrent/abandoned symbolic-limit workers. ``sp.limit`` cannot
#: be cancelled, so each timeout abandons a daemon thread until SymPy returns.
#: Without a bound, a burst of adversarial timeouts exhausts threads. When the
#: bound is reached the call fails fast with :class:`LimitTimeout` instead of
#: spawning another worker.
_MAX_LIMIT_WORKERS = 32
_LIMIT_SEMAPHORE = threading.Semaphore(_MAX_LIMIT_WORKERS)


def limit_with_timeout(
    expr: sp.Expr,
    sym: sp.Symbol,
    value: float | sp.Expr,
    timeout: float = 2.0,
    dir: str | None = None,
) -> sp.Expr:
    """Compute ``sp.limit`` with a wall-clock timeout.

    The symbolic attempt runs on a daemon thread and the caller waits at most
    ``timeout`` seconds. ``sp.limit`` cannot be cancelled cooperatively, so on
    expiry the worker thread is abandoned rather than joined: the caller is
    guaranteed to regain control at ``timeout`` no matter how long the symbolic
    engine would have run. (Joining an un-cancellable worker is precisely how a
    timeout stops bounding anything -- ``ThreadPoolExecutor.__exit__`` calls
    ``shutdown(wait=True)`` and blocks on the hung thread.)

    An abandoned worker keeps consuming a thread until SymPy returns. Per call
    that is bounded either way; the abandoned thread cannot block process exit
    because it is a daemon.

    On expiry a short numeric probe is attempted; :class:`LimitTimeout` is
    raised only when both the symbolic path and the numeric probe fail to
    produce a value within budget.

    Args:
        expr: expression to take the limit of.
        sym: symbol approaching ``value``.
        value: limit point (may be ``sp.oo``).
        timeout: wall-clock seconds for the symbolic attempt.
        dir: optional one-sided direction ``"+"`` / ``"-"``.
    """
    def _symbolic() -> sp.Expr:
        if dir is None:
            return sp.limit(expr, sym, value)
        return sp.limit(expr, sym, value, dir=dir)

    box: dict[str, sp.Expr] = {}
    failure: list[BaseException] = []

    def _worker() -> None:
        try:
            box["result"] = _symbolic()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            failure.append(exc)
        finally:
            _LIMIT_SEMAPHORE.release()

    if not _LIMIT_SEMAPHORE.acquire(blocking=False):
        raise LimitTimeout(
            f"limit({expr}, {sym} -> {value}) refused: too many symbolic-limit "
            f"workers (>= {_MAX_LIMIT_WORKERS}) in flight"
        )
    worker = threading.Thread(target=_worker, name="apedp-symbolic-limit", daemon=True)
    try:
        worker.start()
    except Exception:
        _LIMIT_SEMAPHORE.release()
        raise
    worker.join(timeout)

    if not worker.is_alive():
        if failure:
            raise failure[0]
        return box["result"]

    # Timed out. Do not join: the symbolic worker has no cancellation hook.
    logger.warning("sp.limit timed out after %.1fs for %s -> %s", timeout, sym, value)
    # Numeric fallback: probe approaching the point (a handful of evaluations).
    try:
        import math

        f = sp.lambdify(sym, expr, modules=["numpy"])

        if value in (sp.oo, -sp.oo, sp.zoo):
            probes = [1e6, 1e7] if value == sp.oo else [-1e6, -1e7]
        else:
            v = float(value)
            probes = [v + d for d in (1e-6, -1e-6, 1e-7, -1e-7)]
        vals = []
        for p in probes:
            try:
                # Deliberately at the singularity; the non-finite results are
                # handled below, so numpy's warning about them is noise here.
                with quiet_float_warnings():
                    vals.append(float(f(p)))
            except (ValueError, TypeError, ArithmeticError):
                continue

        finite = [x for x in vals if math.isfinite(x)]
        if finite:
            # FLAW-11: symmetric probe pairs cancel across odd poles —
            # f(x) = 1/x at x -> 0 averages (+1e6, -1e6) to exactly 0.0 and
            # the fallback reported a smooth limit across a vertical
            # asymptote. Detect sign opposition across the approach point:
            # probing on both sides (finite value less than +/- oo -> both
            # directions present) with non-negligible opposite-signed
            # magnitudes is asymptote evidence, not a finite two-sided limit.
            if value not in (sp.oo, -sp.oo, sp.zoo) and len(finite) >= 2:
                left = [x for x, p in zip(vals, probes, strict=False) if math.isfinite(x) and p < float(value)]
                right = [x for x, p in zip(vals, probes, strict=False) if math.isfinite(x) and p > float(value)]
                if left and right:
                    l_val, r_val = left[-1], right[-1]
                    if (l_val < 0.0) != (r_val < 0.0) and min(abs(l_val), abs(r_val)) > 1e-6:
                        raise LimitTimeout(
                            f"limit({expr}, {sym} -> {value}) timed out; numerically "
                            f"detected opposed one-sided behaviour (f(v-)={l_val:.3e} "
                            f"vs f(v+)={r_val:.3e}) — refusing to average across a "
                            "probable pole/asymptote"
                        )
            return sp.Float(sum(finite) / len(finite))
    except (ValueError, TypeError, ArithmeticError):
        logger.warning("Numeric limit fallback failed", exc_info=True)
    raise LimitTimeout(f"limit({expr}, {sym} -> {value}) timed out after {timeout}s")
