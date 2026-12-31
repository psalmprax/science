"""Audit-only exact real-algebra equivalence checker for scalar equations.

No dependency on the optimizer. Reciprocals, unsupported power cases and analytic calls are opaque atoms
with canonical arguments AND a preserved domain ledger.
This deliberately proves fewer identities than a general symbolic CAS.
"""
from __future__ import annotations

import ast
import json
from fractions import Fraction
from typing import TypeAlias

from apedp_dyn.independent_equation_audit import Expression

_MAX_TERMS = 2048
_MAX_BITS = 8192

Monomial: TypeAlias = tuple[str, ...]
Polynomial: TypeAlias = dict[Monomial, Fraction]


def _normal(expr: str, inputs: int) -> tuple[Polynomial, frozenset[str]]:
    # Grammar/size validation is reused, polynomial arithmetic is independent.
    Expression(expr, inputs)
    domain: set[str] = set()

    def limit(poly: Polynomial) -> Polynomial:
        if len(poly) > _MAX_TERMS or any(
            max(v.numerator.bit_length(), v.denominator.bit_length()) > _MAX_BITS
            for v in poly.values()
        ):
            raise ValueError("exact proof resource bound")
        return {k: v for k, v in poly.items() if v}

    def add(a: Polynomial, b: Polynomial, sign: int = 1) -> Polynomial:
        out = dict(a)
        for k, v in b.items():
            out[k] = out.get(k, Fraction(0)) + sign * v
        return limit(out)

    def multiply(a: Polynomial, b: Polynomial) -> Polynomial:
        if len(a) * len(b) > _MAX_TERMS * 4:
            raise ValueError("proof product bound")
        out: Polynomial = {}
        for k, v in a.items():
            for j, w in b.items():
                key = tuple(sorted(k + j))
                out[key] = out.get(key, Fraction(0)) + v * w
        return limit(out)

    def encode(poly: Polynomial) -> list[tuple[list[str], str]]:
        return [(list(k), str(v)) for k, v in sorted(poly.items())]

    def walk(node: ast.expr) -> Polynomial:
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(expr, node)
            if token is None:
                raise ValueError("missing constant source token")
            return limit({(): Fraction(token)})
        if isinstance(node, ast.Name):
            return {(node.id,): Fraction(1)}
        if isinstance(node, ast.UnaryOp):
            p = walk(node.operand)
            return p if isinstance(node.op, ast.UAdd) else {k: -v for k, v in p.items()}
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add):
                return add(a, b)
            if isinstance(node.op, ast.Sub):
                return add(a, b, -1)
            if isinstance(node.op, ast.Mult):
                return multiply(a, b)
            if isinstance(node.op, ast.Div):
                atom = json.dumps(['inverse', encode(b)], separators=(',', ':'))
                domain.add(atom)
                return multiply(a, {(atom,): Fraction(1)})
            if isinstance(node.op, ast.Pow) and set(b) == {()} and b[()].denominator == 1 and 1 <= b[()] <= 8:
                value: Polynomial = {(): Fraction(1)}
                for _ in range(int(b[()])):
                    value = multiply(value, a)
                return value
            op, args = type(node.op).__name__, [a, b]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            op, args = node.func.id, [walk(node.args[0])]
        else:
            raise ValueError("unsupported verifier node")
        atom = json.dumps([op, *[encode(p) for p in args]], separators=(",", ":"))
        domain.add(atom)
        return {(atom,): Fraction(1)}

    return walk(ast.parse(expr, mode="eval").body), frozenset(domain)


def equivalent(source: str, candidate: str, inputs: int) -> bool:
    """Strictly prove identical exact real value and conservative domain ledger."""
    try:
        return _normal(source, inputs) == _normal(candidate, inputs)
    except (ValueError, ArithmeticError, SyntaxError, RecursionError, TypeError):
        return False
