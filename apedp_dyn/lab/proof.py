"""Exact polynomial identities for the experimental lab.

Status: experimental

A proof compares two formulas over the rationals. It says nothing about
whether either formula describes observations. Decimal literals denote
exact base-ten rationals. Use lean=True to require a local kernel check.
"""

from __future__ import annotations

import ast
import json
import keyword
import os
import re
import subprocess
import tempfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from sympy.polys.domains import QQ
from sympy.polys.rings import PolyElement, ring

# Resource budgets for an untrusted expression, independent of scientific criteria.
_MAX_CHARS = 2048
_MAX_NODES = 256
_MAX_VARS = 32
_MAX_POWER = 64
_MAX_TERMS = 1024
_MAX_BITS = 2048
_MAX_PRODUCTS = 65536
_NUMBER = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE]([+-]?[0-9]+))?")


def _bounded(p: PolyElement) -> PolyElement:
    if len(p) > _MAX_TERMS:
        raise ValueError("polynomial expansion too large")
    for powers, c in p.items():
        if (
            sum(powers) > _MAX_POWER
            or max(int(c.numerator).bit_length(), int(c.denominator).bit_length()) > _MAX_BITS
        ):
            raise ValueError("polynomial degree or coefficient too large")
    return p


def _compile(text: str, names: list[str], algebra: Any) -> tuple[PolyElement, str]:
    """Build an exact sparse polynomial and a separate Lean term from the syntax."""
    if (
        not isinstance(text, str)
        or len(text) > _MAX_CHARS
        or not re.fullmatch(r"[a-zA-Z0-9_().* +/\-]+", text)
    ):
        raise ValueError("expected a short arithmetic expression")
    text = text.strip()
    root = ast.parse(text, mode="eval").body
    if sum(1 for _ in ast.walk(root)) > _MAX_NODES:
        raise ValueError("expression too large")
    remaining = _MAX_PRODUCTS

    def multiply(a: PolyElement, b: PolyElement) -> PolyElement:
        nonlocal remaining
        remaining -= len(a) * len(b)
        if remaining < 0:
            raise ValueError("multiplication budget exceeded")
        return _bounded(a * b)

    def visit(node: ast.AST) -> tuple[PolyElement, str]:
        if isinstance(node, ast.Name) and node.id in names:
            i = names.index(node.id)
            return algebra.gens[i], f"_v{i}"
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(text, node) or ""
            match = _NUMBER.fullmatch(token)
            if not match or abs(int(match[1] or "0")) > _MAX_BITS:
                raise ValueError("expected a bounded decimal or integer")
            q = Fraction(token)
            literal = f"({q.numerator} : Rat)"
            if q.denominator != 1:
                literal = f"({literal} / {q.denominator})"
            return _bounded(algebra(QQ(q.numerator, q.denominator))), literal
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            a, x = visit(node.operand)
            return (-a, f"(-{x})") if isinstance(node.op, ast.USub) else (a, x)
        if not isinstance(node, ast.BinOp):
            raise ValueError("unsupported operation or unknown variable")
        a, x = visit(node.left)
        if isinstance(node.op, ast.Pow):
            right = node.right
            if (
                not isinstance(right, ast.Constant)
                or type(right.value) is not int
                or not 0 <= right.value <= _MAX_POWER
            ):
                raise ValueError("expected a bounded nonnegative integer power")
            result = algebra.one
            for _ in range(right.value):
                result = multiply(result, a)
            return result, f"({x} ^ {right.value})"
        b, y = visit(node.right)
        if isinstance(node.op, ast.Add):
            return _bounded(a + b), f"({x} + {y})"
        if isinstance(node.op, ast.Sub):
            return _bounded(a - b), f"({x} - {y})"
        if isinstance(node.op, ast.Mult):
            return multiply(a, b), f"({x} * {y})"
        if isinstance(node.op, ast.Div):
            if not b or any(isinstance(v, ast.Name) for v in ast.walk(node.right)):
                raise ValueError("denominators must be nonzero constants")
            return _bounded(a / b[(0,) * len(names)]), f"({x} / {y})"
        raise ValueError("unsupported operator")

    return visit(root)


def _witness(residual: PolyElement) -> list[int]:
    """A nonzero polynomial of degree d cannot vanish at all d+1 substitutions."""
    point = []
    for variable in residual.ring.gens:
        for i in range(int(residual.degree(variable)) + 1):
            reduced = residual.subs(variable, i)
            if reduced:
                point.append(i)
                residual = _bounded(reduced)
                break
        else:
            raise ArithmeticError("no exact witness found")
    return point


def _lean_source(lhs: str, rhs: str, n: int, point: list[int] | None) -> str:
    # A formula may use only part of the feature schema. Leading underscores
    # tell Lean that unused binders are intentional while retaining all inputs.
    args = " ".join(f"_v{i}" for i in range(n))
    equality = f"{lhs} = {rhs}"
    claim = f"∀ ({args} : Rat), {equality}" if args else equality
    tactic = "grind"
    if point is not None:
        claim = f"¬ ({claim})"
        if point:
            values = " ".join(f"({v} : Rat)" for v in point)
            tactic = f"intro h\n  have bad := h {values}\n  grind"
    return (
        f"import Std\ntheorem labIdentity : {claim} := by\n  {tactic}\n#print axioms labIdentity\n"
    )


def _kernel(source: str) -> str:
    toolchain = (
        (Path(__file__).resolve().parents[2] / "lean_checked" / "lean-toolchain")
        .read_text()
        .strip()
    )
    if not re.fullmatch(r"leanprover/lean4:v[0-9.]+", toolchain):
        raise ValueError("unsupported local Lean toolchain")
    home = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    lean = home / "toolchains" / toolchain.replace("/", "--").replace(":", "---") / "bin" / "lean"
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(  # noqa: S603 - fixed local binary, validated generated terms via stdin
            [str(lean), "-j1", "-T1000000", "-M512", "--stdin"],
            input=source,
            cwd=work,
            env={},
            capture_output=True,
            text=True,
            timeout=30,
        )
    axioms = result.stdout.strip()
    if (
        result.returncode
        or result.stderr
        or axioms
        not in {
            "'labIdentity' does not depend on any axioms",
            "'labIdentity' depends on axioms: [propext, Classical.choice, Quot.sound]",
        }
    ):
        raise ValueError("Lean could not verify the generated identity")
    return toolchain


def _terms(poly: PolyElement) -> list[list[Any]]:
    return [[list(power), str(value)] for power, value in sorted(poly.items())]


def prove_identity(
    left: str, right: str, variables: Sequence[str], *, lean: bool = False
) -> dict[str, Any]:
    """Check a polynomial identity, optionally requiring verification by Lean."""
    method = "lean4" if lean else "rational_polynomial"
    if (
        not isinstance(variables, Sequence)
        or isinstance(variables, str)
        or len(variables) > _MAX_VARS
        or any(
            not isinstance(s, str)
            or not s.isascii()
            or not s.isidentifier()
            or len(s) > _MAX_CHARS
            or keyword.iskeyword(s)
            for s in variables
        )
        or len(set(variables)) != len(variables)
    ):
        return {"method": method, "status": "unsupported", "reason": "invalid variable names"}
    names = list(variables)
    algebra, *_ = ring(tuple(f"v{i}" for i in range(len(names))), QQ)
    try:
        a, lhs = _compile(left, names, algebra)
        b, rhs = _compile(right, names, algebra)
        residual = _bounded(a - b)
        point = _witness(residual) if residual else None
    except (SyntaxError, ValueError, ArithmeticError, RecursionError) as exc:
        return {"method": method, "status": "unsupported", "reason": str(exc)}
    source = _lean_source(lhs, rhs, len(names), point)
    certificate = {
        "left": _terms(a),
        "right": _terms(b),
        "lean_source": source,
        "counterexample": None if point is None else dict(zip(names, point, strict=True)),
    }
    if lean:
        try:
            certificate["toolchain"] = _kernel(source)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return {"method": method, "status": "unknown", "reason": str(exc)}
    return {
        "status": "proved" if point is None else "disproved",
        "method": method,
        "left": left,
        "right": right,
        "variables": names,
        "certificate": certificate,
    }


def verify_identity(report: dict[str, Any], *, lean: bool = False) -> bool:
    """Reconstruct evidence, never running source supplied in a report."""
    if not isinstance(report, dict) or report.get("status") not in ("proved", "disproved"):
        return False
    try:
        via_lean = report.get("method") == "lean4"
        fresh = prove_identity(report["left"], report["right"], report["variables"], lean=via_lean)
        if json.dumps(report, sort_keys=True, allow_nan=False) != json.dumps(fresh, sort_keys=True):
            return False
        if lean and not via_lean:
            _kernel(fresh["certificate"]["lean_source"])
        return True
    except (KeyError, OSError, TypeError, ValueError, RecursionError, subprocess.TimeoutExpired):
        return False
