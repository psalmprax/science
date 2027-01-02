"""The edge test of a reported law: hold out each input's edges in turn, refit inside, test on the edges.

Status: deprecated

**Dropped from further runs on the owner's word (30 November 2026), kept to reproduce the one run it had.** Behind the
product's search it withheld 2 wrong reports of 16 and no right law, and both were already withheld by never switching
(``benchmarks/edge_rows/dev_run1.json``): the wrong reports that are left agree with the true law on the table's edges
too. Nothing calls it but its tests and that run's script.

**Faults an outside review found in it the same day, not repaired since it will not run again:** a law with ``Abs``
gives a gradient NumPy's printer cannot write, the refit is skipped, and the law is then tested as reported rather than
refused (the test fails open); constants that are written alike are found as one (``atoms(sp.Float)``), so ``1.0`` in
two places is refitted as one constant; and the stand-in residual for a row that is not a number, ``1e6`` times the
size of the target, is in the target's units even under relative noise.

The owner's word for building it: an outside design of 30 November 2026, passed on and approved for a development run
(``docs/OUTSIDE_PROPOSALS_CHECKED_2026-11-30.md``).

**Why.** By the counting decided on 29 November, a reported law that is not the
law's own form is wrong unless it stays accurate beyond its table. The first
attempt to catch such laws inside the route compared the laws that passed with
one another on rows beyond the table. Those rows had no labels, so any rival
that parted from the law could veto it, and behind a real search it withheld 23
of 35 right laws (``benchmarks/search_repairs/dev_run1.json``). This test uses
only the table's own rows, all of them labelled.

**What it does.** For one input at a time, the rows whose value of that input is
among the lowest ``share`` of the table, and those among the highest ``share``,
are held out together. The law's numeric constants are refitted on the other
rows (least squares from their reported values), and each held-out row's
residual is divided by its standard error: the noise, estimated from the
refitted rows, and the uncertainty the refit leaves in the law's prediction
there (the gradient of the prediction in the constants, through the
constants' covariance). Since every held-out row shares the one refit, their
errors are correlated, and the test takes the whole covariance into account:
the held-out residuals' squared length in it, over the number of held-out rows
and the noise estimated inside, is compared with an F distribution (the
predictive test of a fitted model on rows it was not fitted on). The law fails the test when, for any
input, that has a p-value below ``level`` divided by the number of inputs.

An approximation that is accurate on the table because it was fitted on all of
it tends to bend away at the edges once its constants are fitted without them.
The true law, refitted on the inside, still predicts the edges to within the
noise and the refit's own uncertainty, which is what keeps a steep true law
from being refused. A law that fits only by its constants' being set on the
whole range is what this test is meant to catch.

**What it does not do.** It does not search and does not decide anything in the
route; ``edge_test`` only returns what it found. It cannot see an approximation that
holds on the edges of the table and fails only further out. With ``share`` the
fraction of rows held out at each end, each refit keeps about ``1 - 2*share`` of
the rows (0.7 for 0.15), the same for any number of inputs. The noise model is
absolute or relative (``noise``), as the route's.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import sympy as sp
from scipy import stats
from scipy.optimize import least_squares

from apedp_dyn.discovery_l2 import main_search

#: The most constants a law may have for its constants to be refitted; a law with more is tested with them as reported.
MAX_CONSTANTS = 12


def _compiled(law: str, names: Sequence[str]) -> tuple[Any, Any, list[float]]:
    """The law as a function of the inputs and its constants, its gradient in the constants, and their reported values."""
    symbols = [sp.Symbol(name) for name in names]
    expr = sp.sympify(law, locals=dict(zip(names, symbols, strict=True)))
    floats = sorted(expr.atoms(sp.Float), key=str)
    if len(floats) > MAX_CONSTANTS:
        floats = []
    params = [sp.Symbol(f"_c{k}") for k in range(len(floats))]
    body = expr.xreplace(dict(zip(floats, params, strict=True)))
    value = sp.lambdify([*symbols, *params], body, "numpy")
    gradient = sp.lambdify([*symbols, *params], [sp.diff(body, p) for p in params], "numpy") if params else None
    return value, gradient, [float(f) for f in floats]


def _scale(predicted: np.ndarray, y: np.ndarray, noise: str) -> np.ndarray:
    """Each row's noise scale up to one factor: one for absolute noise, the prediction's size for relative noise."""
    if noise != "relative":
        ones: np.ndarray = np.ones(len(y))
        return ones
    floor = main_search.NUMERIC_FLOOR * max(float(np.sqrt(np.mean(y ** 2))), 1e-300)
    sized: np.ndarray = np.maximum(np.abs(predicted), floor)
    return sized


def _values(value: Any, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        out: np.ndarray = np.asarray(value(*X.T, *theta), dtype=float) * np.ones(len(X))
    return out


def edge_fold(law: str, names: Sequence[str], X: np.ndarray, y: np.ndarray, axis: int, *, share: float,
              noise: str = "absolute") -> dict[str, Any]:
    """The test on one input's two edges: the p-value, with what it rests on."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    low, high = (float(v) for v in np.asarray(np.quantile(X[:, axis], [share, 1.0 - share])))
    edge = (X[:, axis] < low) | (X[:, axis] > high)
    inside = ~edge
    value, gradient, start = _compiled(law, names)
    theta: np.ndarray = np.asarray(start, dtype=float)
    out: dict[str, Any] = {"axis": axis, "edge_rows": int(edge.sum()), "inside_rows": int(inside.sum()), "constants": len(theta)}
    dof = int(inside.sum()) - len(theta)
    if edge.sum() == 0 or dof <= 1:
        out.update({"p": None, "why": "too few rows"})
        return out
    Xi, yi = X[inside], y[inside]
    weights = 1.0 / _scale(_values(value, Xi, theta), yi, noise)
    jac: np.ndarray | None = None
    if len(theta):
        big = 1e6 * max(float(np.sqrt(np.mean(yi ** 2))), 1e-300)

        def residuals(t: np.ndarray) -> np.ndarray:
            r = (_values(value, Xi, t) - yi) * weights
            fixed: np.ndarray = np.where(np.isfinite(r), r, big)
            return fixed

        try:
            fit = least_squares(residuals, theta, max_nfev=400)
            if np.all(np.isfinite(fit.x)):
                theta, jac = fit.x, np.asarray(fit.jac, dtype=float)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            jac = None
    inner = (_values(value, Xi, theta) - yi) * weights
    if not np.all(np.isfinite(inner)):
        out.update({"p": 0.0, "why": "not a finite number on the rows inside"})
        return out
    s2 = float(np.sum(inner ** 2) / dof)
    predicted = _values(value, X[edge], theta)
    if not np.all(np.isfinite(predicted)):
        out.update({"p": 0.0, "why": "not a finite number on the edge rows"})
        return out
    scale = _scale(predicted, y[edge], noise)
    residual = (y[edge] - predicted) / scale
    share_of_refit = np.eye(int(edge.sum()))       # the edge rows' errors, in units of the noise, share the refit's error
    if len(theta) and jac is not None and gradient is not None:
        with np.errstate(all="ignore"):
            g = np.column_stack([np.asarray(col, dtype=float) * np.ones(int(edge.sum()))
                                 for col in gradient(*X[edge].T, *theta)]) / scale[:, None]
        if np.all(np.isfinite(g)):
            share_of_refit = share_of_refit + g @ np.linalg.pinv(jac.T @ jac) @ g.T
    if s2 <= 0.0:
        out.update({"p": None, "why": "no noise to judge by"})
        return out
    try:
        statistic = float(residual @ np.linalg.solve(share_of_refit, residual)) / (s2 * int(edge.sum()))
    except np.linalg.LinAlgError:
        out.update({"p": None, "why": "the refit leaves the edge rows' errors singular"})
        return out
    out.update({"p": float(stats.f.sf(statistic, int(edge.sum()), dof)), "statistic": statistic, "noise_rms": float(np.sqrt(s2))})
    return out


def edge_test(law: str, names: Sequence[str], X: np.ndarray, y: np.ndarray, *, share: float, level: float,
         noise: str = "absolute") -> dict[str, Any]:
    """Whether the law holds on each input's edges once refitted without them: ``passed``, and each fold's numbers."""
    X = np.asarray(X, dtype=float)
    folds = []
    for axis in range(X.shape[1]):
        try:
            folds.append(edge_fold(law, names, X, y, axis, share=share, noise=noise))
        except Exception as exc:  # noqa: BLE001 - a law the test cannot be run on is recorded as that
            folds.append({"axis": axis, "p": None, "why": f"{type(exc).__name__}: {exc}"[:120]})
    tested = [f["p"] for f in folds if f.get("p") is not None]
    per_input = level / max(X.shape[1], 1)
    failed = [f["axis"] for f in folds if f.get("p") is not None and f["p"] < per_input]
    return {"applied": bool(tested), "passed": not failed, "failed_on": failed, "level": level, "share": share,
            "per_input_level": per_input, "folds": folds}
