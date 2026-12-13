"""Views of the target: the value-once search on log y, 1/y, y squared and the square root of y (idea S8).

Status: experimental. A development prototype of ``docs/SEARCH_RECALL_LEDGER.md``; nothing in force calls it.

The owner's non-neural program search project found (its study 31) that offering a search other views of the same
data nearly doubled the tasks it got right. For formulas the views are of the target. The value-once search
(``value_once_search.py``, idea S5) builds a law as a sum of pieces, so it cannot reach a law that is a product or a
quotient of pieces, or a root or a power of a sum. Each of those is a plain sum in one view:

* a **product or quotient** of pieces is a sum in the **log** view;
* **one over a sum** is a sum in the **reciprocal** view;
* a **square root of a sum** is a sum in the **squared** view;
* the **square of a sum** is a sum in the **root** view.

1. S5 itself runs on ``y``, unchanged; its candidates are returned as they are.
2. In each view, a beam over S5's leaves alone looks for the transformed target as a sum of at most
   ``value_once_search.TERMS`` leaves. Leaves are enough there (that is the point of the view), and they keep a
   view cheap. A view is searched on the rows where the target has its usual sign and is not close to zero, where a
   logarithm or a reciprocal would only magnify the noise; the views apply when that is most of the rows.
3. Each model found is turned back into a formula for ``y``. In the log view the coefficient of ``log(u)`` becomes
   the exponent of ``u``; an exponent is part of a law's form, so one close to a half or a whole number is set to it.
4. Every constant that is not an exponent is fitted again on ``y`` itself. The error, the size and the description
   length are taken on ``y``, so a view only proposes: what it proposes is judged like any other candidate.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

from apedp_dyn.recursion import value_once_search as v

__all__ = ["VIEWS", "VIEW_KEEP", "search"]

VIEWS = ("log", "reciprocal", "square", "root")
#: Models of each number of terms turned back from a view.
PER_TERMS = 4
#: Candidates the views may add to S5's own.
VIEW_KEEP = 10
#: An exponent this close to a half or a whole number is set to it.
SNAP = 0.1
HALVES = tuple(sp.Rational(k, 2) for k in range(-6, 7) if k)
#: A view is searched on the rows where the target is at least this share of its largest size, with its usual sign.
AWAY = 0.02
#: The views apply when at least this share of the rows are such rows.
MOST = 0.8
#: Evaluations the fit on ``y`` may spend for one formula.
REFIT_STEPS = 80


def _rows(y: np.ndarray) -> tuple[np.ndarray, int] | None:
    """The rows a view is searched on and the target's sign there; ``None`` when they are not most of the rows."""
    sign = 1 if float(np.median(y)) > 0 else -1
    rows: np.ndarray = sign * y >= AWAY * float(np.max(np.abs(y)))
    return (rows, sign) if float(np.mean(rows)) >= MOST else None


def _forward(view: str, y: np.ndarray) -> np.ndarray:
    """The target in a view, on rows where it keeps one sign and is away from zero."""
    size = np.abs(y)
    if view == "log":
        out: np.ndarray = np.log(size)
    elif view == "reciprocal":
        out = 1.0 / y
    elif view == "square":
        out = y ** 2
    elif view == "root":
        out = np.sqrt(size)
    else:
        raise ValueError(f"no view {view!r}")
    return out


def _exponent(value: float) -> sp.Expr:
    nearest = min(HALVES, key=lambda h: abs(float(h) - value))
    return nearest if abs(float(nearest) - value) <= SNAP else v._c(value)


def _back(view: str, form: sp.Expr, sign: int) -> sp.Expr | None:
    """The formula for ``y`` that a model of the view stands for."""
    if view == "reciprocal":
        return 1 / form
    if view == "square":
        return sign * sp.sqrt(form)
    if view == "root":
        return sign * form ** 2
    constant, powers, rest = 0.0, sp.Integer(1), sp.Integer(0)
    for term in sp.Add.make_args(form):
        coefficient, piece = term.as_coeff_Mul()
        if piece == 1:
            constant += float(coefficient)
        elif piece.func == sp.log:
            powers = powers * piece.args[0] ** _exponent(float(coefficient))
        else:
            rest = rest + term
    if abs(constant) > 700:
        return None
    return sign * v._c(math.exp(constant)) * powers * (sp.exp(rest) if rest != 0 else sp.Integer(1))


def _fitted(
    expr: sp.Expr, names: Sequence[str], X: np.ndarray, y: np.ndarray,
    deadline: float | None = None,
) -> sp.Expr | None:
    """The formula with every constant that is not an exponent fitted to ``y`` by least squares."""
    exponents = {e for power in expr.atoms(sp.Pow) for e in power.exp.atoms(sp.Float)}
    floats = sorted(set(expr.atoms(sp.Float)) - exponents, key=str)
    if not floats:
        return expr
    params = [sp.Symbol(f"_p{i}") for i in range(len(floats))]
    function = sp.lambdify([*params, *[sp.Symbol(n) for n in names]], expr.xreplace(dict(zip(floats, params, strict=True))), "numpy")
    scale = max(float(np.sqrt(np.mean(y ** 2))), 1e-300)

    def residual(theta: np.ndarray) -> np.ndarray:
        v._check_deadline(deadline)
        with np.errstate(all="ignore"):
            value = np.asarray(function(*theta, *X.T), dtype=complex) * np.ones(len(y))
        real = np.where(np.isfinite(value.real) & (np.abs(value.imag) == 0), value.real, 1e6 * scale)
        out: np.ndarray = (real - y) / scale
        return out

    start = np.array([float(f) for f in floats])
    theta = start
    try:
        fit = least_squares(residual, start, method="lm" if len(start) < len(y) else "trf", max_nfev=REFIT_STEPS)
        if np.all(np.isfinite(fit.x)) and float(np.sum(fit.fun ** 2)) <= float(np.sum(residual(start) ** 2)):
            theta = fit.x
    except v._BudgetExpired:
        raise
    except Exception:  # noqa: BLE001 - a fit that fails leaves the constants as the view gave them
        theta = start
    return expr.xreplace({old: v._c(float(new)) for old, new in zip(floats, theta, strict=True)})


def _from_views(
    X: np.ndarray, y: np.ndarray, names: Sequence[str], functions: Sequence[str],
    deadline: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Candidates for ``y`` found as sums of leaves in a view of it, shortest description first."""
    usual = _rows(y)
    if usual is None:
        return [], {}
    rows, sign = usual
    inside, there = X[rows], y[rows]
    bank = v._Bank(len(there))
    v._leaves(bank, inside, names, functions, deadline)
    if not bank.exprs:
        return [], {}
    Z = bank.matrix()
    found: dict[str, dict[str, Any]] = {}
    applied: dict[str, int] = {}
    for view in VIEWS:
        v._check_deadline(deadline)
        target = _forward(view, there)
        applied[view] = 0
        models = v._beam(Z, target - target.mean(), deadline)
        for terms in range(1, v.TERMS + 1):
            v._check_deadline(deadline)
            for idx, _ in sorted((m for m in models if len(m[0]) == terms), key=lambda m: m[1])[:PER_TERMS]:
                v._check_deadline(deadline)
                form = v._refined([bank.formula(i) for i in idx], names, inside, target, deadline)
                expr = None if form is None else _back(view, form, sign)
                expr = None if expr is None else _fitted(expr, names, X, y, deadline)
                error = None if expr is None else v._table_error(expr, names, X, y)
                if expr is None or error is None or str(expr) in found:
                    continue
                size = v.size_of(expr)
                found[str(expr)] = {"law": str(expr), "table_error": error, "size": size,
                                    "bits": v.description_bits(error, size, len(y)), "view": view}
                applied[view] += 1
    return sorted(found.values(), key=lambda item: item["bits"]), applied


def search(
    X: np.ndarray, y: np.ndarray, names: Sequence[str],
    functions: Sequence[str] = v.IN_FORCE_FUNCTIONS, *, max_seconds: float | None = None,
) -> dict[str, Any]:
    """S5 candidates plus target views, optionally sharing a cooperative CPU budget.

    The plain search receives at most 60% of the requested CPU budget; any
    unused budget is available to the views. The overall deadline is checked
    between search/refit units, not inside non-preemptible numerical kernels.
    """
    if max_seconds is not None and (not math.isfinite(float(max_seconds)) or max_seconds < 0):
        raise ValueError("max_seconds must be finite and non-negative")
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    started = time.process_time()
    deadline = None if max_seconds is None else started + float(max_seconds)
    plain_budget = None if max_seconds is None else float(max_seconds) * 0.60
    plain = v.search(X, y, names, functions, max_seconds=plain_budget)
    view_started = time.process_time()
    viewed: list[dict[str, Any]] = []
    applied: dict[str, int] = {}
    view_budget_exhausted = False
    try:
        v._check_deadline(deadline)
        viewed, applied = _from_views(X, y, names, functions, deadline)
    except v._BudgetExpired:
        view_budget_exhausted = True
    known = {c["law"] for c in plain["candidates"]}
    added = [c for c in viewed if c["law"] not in known][:VIEW_KEEP]
    plain_budget_exhausted = bool(plain.get("budget_exhausted", False))
    budget_exhausted = view_budget_exhausted
    if deadline is not None and time.process_time() >= deadline:
        budget_exhausted = True
    return {
        "candidates": [dict(c, view="plain") for c in plain["candidates"]] + added,
        "seconds": plain["seconds"],
        "view_seconds": round(time.process_time() - view_started, 2),
        "total_seconds": round(time.process_time() - started, 2),
        "leaves": plain["leaves"],
        "bank": plain["bank"],
        "views": applied,
        "plain_budget_exhausted": plain_budget_exhausted,
        "view_budget_exhausted": view_budget_exhausted,
        "budget_exhausted": budget_exhausted,
    }
