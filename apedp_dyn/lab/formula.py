"""A restricted real-valued expression language for laboratory formulas.

Status: experimental
"""

from __future__ import annotations

import ast
import keyword
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

_FUNCTIONS = {
    "Abs": np.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
    "atan2": np.arctan2,
}
_RESERVED = {*_FUNCTIONS, "target", "numpy", "abs", "arctan2"}
_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide}
# Parser and execution budgets for expressions supplied by callers.
_MAX_CHARS = 32_768
_MAX_NODES = 4096
_MAX_DEPTH = 256
_MAX_POWER = 64


def validate_names(names: Sequence[str]) -> None:
    """Require a nonempty, unambiguous schema for formula construction."""
    if names is None or isinstance(names, str) or not len(names):
        raise ValueError("expected at least one feature name")
    seen: set[str] = set()
    for name in names:
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", name)
            or "__" in name
            or keyword.iskeyword(name)
            or name in _RESERVED
            or name in seen
        ):
            raise ValueError("invalid, reserved or duplicate feature name")
        seen.add(name)


def _literal(node: ast.expr) -> float:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (float, int))
        and not isinstance(node.value, bool)
    ):
        try:
            value = float(node.value)
        except OverflowError as exc:
            raise ValueError("number too large") from exc
        if math.isfinite(value):
            return sign * value
    raise ValueError("expected a finite number")


def _power(node: ast.expr) -> float:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        divisor = _literal(node.right)
        if divisor == 0:
            raise ValueError("zero denominator in exponent")
        value = _literal(node.left) / divisor
    else:
        value = _literal(node)
    if abs(value) > _MAX_POWER:
        raise ValueError("power exceeds evaluator budget")
    return value


def _parse(formula: str) -> tuple[str, ast.expr, list[ast.Name]]:
    if (
        not isinstance(formula, str)
        or len(formula) > _MAX_CHARS
        or not re.fullmatch(r"[a-zA-Z0-9_().,* +/\-]+", formula)
    ):
        raise ValueError("expected a single arithmetic expression")
    text = formula.strip()
    try:
        root = ast.parse(text, mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid formula syntax") from exc
    if sum(1 for _ in ast.walk(root)) > _MAX_NODES:
        raise ValueError("formula too large")
    refs: list[ast.Name] = []

    def check(node: ast.expr, depth: int) -> None:
        if depth > _MAX_DEPTH:
            raise ValueError("formula too deeply nested")
        if isinstance(node, ast.Name):
            validate_names([node.id])
            refs.append(node)
        elif isinstance(node, ast.Constant):
            _literal(node)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            check(node.operand, depth + 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            check(node.left, depth + 1)
            check(node.right, depth + 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            check(node.left, depth + 1)
            _power(node.right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _FUNCTIONS.get(node.func.id)
            if fn is None or node.keywords or len(node.args) != fn.nin:
                raise ValueError("unsupported function or wrong arity")
            for arg in node.args:
                check(arg, depth + 1)
        else:
            raise ValueError("unsupported formula operation")

    check(root, 0)
    return text, root, refs


def rename(formula: str, mapping: Mapping[str, str]) -> str:
    """Apply a simultaneous, injective rename, preserving functions and numeric tokens."""
    text, _, refs = _parse(formula)
    if not isinstance(mapping, dict):
        raise ValueError("expected a feature mapping")
    if mapping:
        validate_names(list(mapping))
        validate_names(list(mapping.values()))
    if refs:
        validate_names([mapping.get(k, k) for k in sorted({node.id for node in refs})])
    # AST offsets are byte positions. The accepted grammar is single-line ASCII.
    for ref in reversed(refs):
        text = text[: ref.col_offset] + mapping.get(ref.id, ref.id) + text[ref.end_col_offset :]
    return text


def evaluate(formula: str, features: pd.DataFrame) -> np.ndarray:
    """Evaluate validated arithmetic on a finite real feature matrix without executing code."""
    _, root, refs = _parse(formula)
    if not isinstance(features, pd.DataFrame):
        raise ValueError("expected a feature DataFrame")
    if len(features.columns):
        validate_names(features.columns.tolist())
    if any(
        not is_numeric_dtype(t) or is_complex_dtype(t) or is_bool_dtype(t) for t in features.dtypes
    ):
        raise ValueError("expected real numeric features")
    if features.isna().to_numpy().any():
        raise ValueError("missing feature value")
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite feature value")
    columns = dict(zip(features.columns, values.T, strict=True))
    if any(ref.id not in columns for ref in refs):
        raise ValueError("unknown feature in formula")

    def visit(node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            return columns[node.id]
        if isinstance(node, ast.Constant):
            return _literal(node)
        if isinstance(node, ast.UnaryOp):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                return np.power(visit(node.left), _power(node.right))
            return _BINARY[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = [visit(arg) for arg in node.args]
            if node.func.id == "atan2" and np.any((args[0] == 0) & (args[1] == 0)):
                raise ValueError("angle is undefined at the origin")
            return _FUNCTIONS[node.func.id](*args)
        raise ValueError("unknown expression")

    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            result: np.ndarray = np.broadcast_to(visit(root), (len(features),)).copy()
    except FloatingPointError as exc:
        raise ValueError("formula undefined on supplied rows") from exc
    if not np.isfinite(result).all():
        raise ValueError("nonfinite prediction")
    return result
