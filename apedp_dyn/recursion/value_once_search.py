"""Value-once bottom-up formula search with scale-and-shift pieces (idea S5 of ``docs/SEARCH_RECALL_LEDGER.md``).

Status: experimental. A development prototype measured against the search in force; nothing in force calls it.

The owner's non-neural program search project found that a plain bottom-up search which keeps each computed value
once beats a learned search per CPU second (its study 25). This carries that search over to formulas:

1. Leaves: each input, its powers on a small grid of fractions, and pieces ``f(b*(x - c))`` for f in 1/., sqrt,
   log, exp, sin and tanh. b and c sit on a grid set by the input's own range, never by a generator of laws: b of
   either sign, c also beyond the range.
2. The shifted inverse ``1/(v - c)`` is applied to the most promising leaves too, so a denominator can carry an
   offset of its own.
3. Products of promising terms.
4. Every vector is kept once: two formulas whose values on the rows differ only by scale and offset are one, and
   the shorter is kept.
5. Models are sums of up to ``TERMS`` terms with outer constants fitted by least squares (a forward beam over the
   bank). The best are refined jointly, every constant at once, and ranked by description length, so a piece whose
   shift or phase is zero is shorter and wins when the data allow.

"Promising" is judged as in the non-neural project's study 27: a term's values compared with the target passed
through each one-argument function (y, log|y|, 1/y, y**2, a signed square root).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

__all__ = ["BITS_PER_SIZE", "FUNCTIONS", "IN_FORCE_FUNCTIONS", "KEEP", "TERMS", "description_bits", "search", "size_of"]

#: The one-argument functions pieces are made of. The search in force (PySR, ``apedp_dyn/proposers/pysr_proposer.py``)
#: has sqrt, exp, log, sin, cos and square (cos is sin with a phase; division gives the inverse), but not tanh; a fair
#: comparison with it uses ``IN_FORCE_FUNCTIONS``.
FUNCTIONS = ("inverse", "sqrt", "log", "exp", "sin", "tanh")
IN_FORCE_FUNCTIONS = ("inverse", "sqrt", "log", "exp", "sin")
#: Powers tried on every input (exact fractions: they are part of the form and are never refitted).
POWERS = tuple(sp.Rational(p) for p in ("-3", "-2", "-1", "-1/2", "1/2", "1", "3/2", "2", "3"))
#: How far beyond an input's range a pole or an edge sits, in spans of that range.
OUTSIDE = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
#: Rates of exp, times the span (both signs are tried).
RATES = tuple(round(0.25 * 1.25 ** k, 4) for k in range(18))   # 0.25 to about 11, steps of a quarter
#: Angular rates of sin, times the span, and its phases (a phase beyond pi only flips the sign).
WAVES = tuple(0.5 * k for k in range(1, 33))   # steps of half a radian across the range, up to 16
PHASES = tuple(k * math.pi / 8 for k in range(8))
#: Steepness of tanh, times the span, and its centre at ``low + t * span`` (and at zero).
STEEPNESS = tuple(round(0.5 * 1.5 ** k, 4) for k in range(8))   # 0.5 to about 8.5
CENTRES = (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
SCREENED = 120   #: leaves given a shifted inverse of their own
COMPOSED = 60    #: promising terms multiplied by every leaf
TRIPLED = 30     #: promising products multiplied once more by every leaf
CANCELLING = 100  #: a term larger than this many times the table's spread is cancelling another; the model is dropped
PAIRED = 400     #: terms among which every pair is fitted exactly
BEAM = 40        #: models kept for each number of terms
BRANCH = 8       #: next terms tried from each kept model
TERMS = 4        #: most terms in one model
REFINED = 6      #: models refined for each lane and number of terms (and as many more by description length)
REFIT_STEPS = 60  #: evaluations one joint refit may spend
KEEP = 20        #: candidates returned
#: The description length's price of one unit of size, the same as ``scripts/analyse_wrong_reports.py`` uses.
BITS_PER_SIZE = 4
ERROR_FLOOR = 1e-9


class _BudgetExpired(TimeoutError):
    """Cooperative CPU deadline reached inside the value-once search."""


def _check_deadline(deadline: float | None) -> None:
    if deadline is not None and time.process_time() >= deadline:
        raise _BudgetExpired("value-once CPU budget exhausted")


def size_of(expr: sp.Expr) -> int:
    """Operations plus constants: the size every ledger of this repository uses."""
    return int(sp.count_ops(expr)) + len(expr.atoms(sp.Float))


def description_bits(table_error: float, size: int, rows: int) -> float:
    """Two-part code length up to a constant shared by every candidate of a table."""
    error = max(float(table_error), ERROR_FLOOR)
    return rows / 2 * math.log2(error ** 2) + BITS_PER_SIZE * size


def _c(value: float) -> sp.Float:
    return sp.Float(value, 6)


class _Bank:
    """Terms kept once by their values up to scale and offset; the shorter formula wins a tie."""

    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.exprs: list[Any] = []   #: a formula, or (i, k) for the product of two earlier entries, built when used
        self.cost: list[int] = []
        self.raw: list[np.ndarray] = []
        self.unit: list[np.ndarray] = []
        self.where: dict[bytes, int] = {}

    def add(self, expr: sp.Expr, values: np.ndarray, cost: int) -> None:
        with np.errstate(all="ignore"):
            values = np.asarray(values, dtype=float) * np.ones(self.rows)
            if not np.all(np.isfinite(values)) or float(np.max(np.abs(values))) > 1e12:
                return
            centred = values - values.mean()
            norm = float(np.linalg.norm(centred))
        if not np.isfinite(norm) or norm < 1e-9 * max(float(np.linalg.norm(values)), 1e-300):
            return
        unit = centred / norm
        first = int(np.argmax(np.abs(unit) > 1e-3))
        if unit[first] < 0:
            unit = -unit
        key = np.round(unit * 1e5).astype(np.int64).tobytes()
        at = self.where.get(key)
        if at is None:
            self.where[key] = len(self.exprs)
            self.exprs.append(expr)
            self.cost.append(cost)
            self.raw.append(values)
            self.unit.append(unit)
        elif cost < self.cost[at]:
            self.exprs[at], self.cost[at], self.raw[at] = expr, cost, values

    def matrix(self) -> np.ndarray:
        stacked: np.ndarray = np.stack(self.unit, axis=1)
        return stacked

    def formula(self, at: int) -> sp.Expr:
        entry = self.exprs[at]
        if isinstance(entry, tuple):
            entry = self.formula(entry[0]) * self.formula(entry[1])
            self.exprs[at] = entry
        return entry


def _leaves(
    bank: _Bank, X: np.ndarray, names: Sequence[str], functions: Sequence[str],
    deadline: float | None = None,
) -> None:
    for j, name in enumerate(names):
        _check_deadline(deadline)
        x, s = X[:, j], sp.Symbol(name)
        low, high = float(x.min()), float(x.max())
        span = max(high - low, 1e-9)
        with np.errstate(all="ignore"):
            for p in POWERS:
                _check_deadline(deadline)
                if (p.q != 1 and low <= 0) or (p < 0 and float(np.min(np.abs(x))) < 1e-12):
                    continue
                bank.add(s ** p, x ** float(p), 0 if p == 1 else 2)
            below = [round(low - span * t, 6) for t in OUTSIDE]
            above = [round(high + span * t, 6) for t in OUTSIDE]
            for c in below + above if "inverse" in functions else ():
                _check_deadline(deadline)
                bank.add(1 / (s - _c(c)), 1 / (x - c), 3)
            for c in below + ([0.0] if low > 0 else []):
                _check_deadline(deadline)
                if "sqrt" in functions:
                    bank.add(sp.sqrt(s - _c(c)), np.sqrt(x - c), 3)
                if "log" in functions:
                    bank.add(sp.log(s - _c(c)), np.log(x - c), 3)
            for c in above:
                _check_deadline(deadline)
                if "sqrt" in functions:
                    bank.add(sp.sqrt(_c(c) - s), np.sqrt(c - x), 3)
                if "log" in functions:
                    bank.add(sp.log(_c(c) - s), np.log(c - x), 3)
            for rate in RATES if "exp" in functions else ():
                _check_deadline(deadline)
                for sign in (1.0, -1.0):
                    b = round(sign * rate / span, 6)
                    bank.add(sp.exp(_c(b) * s), np.exp(b * x), 3)
            for wave in WAVES if "sin" in functions else ():
                _check_deadline(deadline)
                b = round(wave / span, 6)
                for phase in PHASES:
                    phase = round(phase, 6)
                    expr = sp.sin(_c(b) * s + _c(phase)) if phase else sp.sin(_c(b) * s)
                    bank.add(expr, np.sin(b * x + phase), 4 if phase else 3)
            for steep in STEEPNESS if "tanh" in functions else ():
                _check_deadline(deadline)
                b = round(steep / span, 6)
                bank.add(sp.tanh(_c(b) * s), np.tanh(b * x), 3)
                for t in CENTRES:
                    _check_deadline(deadline)
                    c = round(low + span * t, 6)
                    bank.add(sp.tanh(_c(b) * (s - _c(c))), np.tanh(b * (x - c)), 5)


def _relations(y: np.ndarray) -> np.ndarray:
    """The target passed through each one-argument function, centred and of unit length (study 27's relations)."""
    targets = [y, y ** 2, np.sign(y) * np.sqrt(np.abs(y))]
    if np.all(y > 0) or np.all(y < 0):
        targets.append(np.log(np.abs(y)))
    if float(np.min(np.abs(y))) > 1e-9 * float(np.max(np.abs(y))):
        targets.append(1 / y)
    out = []
    for t in targets:
        centred = t - t.mean()
        norm = float(np.linalg.norm(centred))
        if np.isfinite(norm) and norm > 0:
            out.append(centred / norm)
    stacked: np.ndarray = np.stack(out, axis=1)
    return stacked


def _promising(Z: np.ndarray, relations: np.ndarray, count: int) -> np.ndarray:
    score = np.max(np.abs(Z.T @ relations), axis=1)
    count = min(count, len(score))
    order: np.ndarray = np.argsort(-score, kind="stable")[:count]
    return order


def _compose(bank: _Bank, y: np.ndarray, leaves: int, deadline: float | None = None) -> int:
    """Add shifted inverses and products; return where the shifted inverses end."""
    Z = bank.matrix()
    relations = _relations(y)
    for i in _promising(Z, relations, SCREENED):
        _check_deadline(deadline)
        v, expr, cost = bank.raw[i], bank.formula(int(i)), bank.cost[i]
        low, high = float(v.min()), float(v.max())
        span = max(high - low, 1e-12)
        for t in OUTSIDE:
            for c in (round(low - span * t, 6), round(high + span * t, 6)):
                with np.errstate(all="ignore"):
                    bank.add(1 / (expr - _c(c)), 1 / (v - c), cost + 3)
    inverses = len(bank.exprs)
    Z = bank.matrix()
    chosen = [int(i) for i in _promising(Z, relations, COMPOSED)]
    before = len(bank.exprs)
    for i in chosen:
        _check_deadline(deadline)
        for k in range(leaves):
            _check_deadline(deadline)
            with np.errstate(all="ignore"):
                bank.add((i, k), bank.raw[i] * bank.raw[k], bank.cost[i] + bank.cost[k] + 1)
    products = np.arange(before, len(bank.exprs))
    if len(products):
        Z = bank.matrix()
        for i in products[_promising(Z[:, products], relations, TRIPLED)]:
            _check_deadline(deadline)
            for k in range(leaves):
                _check_deadline(deadline)
                with np.errstate(all="ignore"):
                    bank.add((int(i), k), bank.raw[int(i)] * bank.raw[k], bank.cost[int(i)] + bank.cost[k] + 1)
    return inverses


def _beam(
    Z: np.ndarray, yc: np.ndarray, deadline: float | None = None,
) -> list[tuple[tuple[int, ...], float]]:
    """Sums of up to ``TERMS`` columns: a forward beam, each next column judged after removing the ones chosen."""
    r = Z.T @ yc
    total = float(yc @ yc)
    singles = np.argsort(-(r ** 2), kind="stable")[:BEAM]
    models: list[tuple[tuple[int, ...], float]] = [((int(i),), total - float(r[i]) ** 2) for i in singles]
    # Every pair among the terms most related to y (alone or with any one other): exact two-term fits.
    top = np.argsort(-np.abs(r), kind="stable")[:PAIRED]
    g = Z[:, top].T @ Z[:, top]
    rt = r[top]
    with np.errstate(all="ignore"):
        explained = (rt[:, None] ** 2 + rt[None, :] ** 2 - 2 * rt[:, None] * rt[None, :] * g) / (1 - g ** 2)
    explained[~np.isfinite(explained) | (1 - g ** 2 < 1e-6)] = -np.inf
    np.fill_diagonal(explained, -np.inf)
    flat = np.argsort(-explained, axis=None, kind="stable")[: 2 * BEAM]
    pairs: dict[tuple[int, ...], float] = {}
    for f in flat:
        a, b = divmod(int(f), len(top))
        pair = (min(int(top[a]), int(top[b])), max(int(top[a]), int(top[b])))
        pairs[pair] = total - float(explained[a, b])
    models.extend(sorted(pairs.items(), key=lambda item: item[1])[:BEAM])
    states: list[tuple[tuple[int, ...], np.ndarray, np.ndarray]] = [
        (idx, Z[:, list(idx)], yc - r[idx[0]] * Z[:, idx[0]]) for idx, _ in models[:BEAM]]
    for idx, _ in models[BEAM:]:
        Q, _r = np.linalg.qr(Z[:, list(idx)])
        states.append((idx, Q, yc - Q @ (Q.T @ yc)))
    for _ in range(TERMS - 1):
        _check_deadline(deadline)
        found: dict[frozenset[int], tuple[tuple[int, ...], float]] = {}
        for idx, Q, e in states:
            _check_deadline(deadline)
            if len(idx) >= TERMS:
                continue
            numerator = (Z.T @ e) ** 2
            denominator = 1 - np.sum((Z.T @ Q) ** 2, axis=1)
            gain = np.where(denominator > 1e-6, numerator / np.maximum(denominator, 1e-6), 0.0)
            gain[list(idx)] = 0.0
            residual = float(e @ e)
            for t in np.argsort(-gain, kind="stable")[:BRANCH]:
                key = frozenset((*idx, int(t)))
                if key not in found or residual - gain[t] < found[key][1]:
                    found[key] = ((*idx, int(t)), residual - float(gain[t]))
        best = sorted(found.values(), key=lambda item: item[1])[:BEAM]
        if not best:
            break
        models.extend(best)
        states = []
        for idx, _ in best:
            Q, _r = np.linalg.qr(Z[:, list(idx)])
            states.append((idx, Q, yc - Q @ (Q.T @ yc)))
    return models


def _refined(
    terms: Sequence[sp.Expr], names: Sequence[str], X: np.ndarray, y: np.ndarray,
    deadline: float | None = None,
) -> sp.Expr | None:
    """The model ``c + sum(a_i * term_i)``: inner constants refitted together, outer ones solved exactly at each step.

    Variable projection: only the constants inside the terms are searched; for each trial the outer coefficients are
    the least-squares solution, so a refit costs a few hundred evaluations however many terms there are.
    """
    floats = sorted({f for term in terms for f in term.atoms(sp.Float)}, key=str)
    params = [sp.Symbol(f"_p{i}") for i in range(len(floats))]
    swap = dict(zip(floats, params, strict=True))
    symbols = [sp.Symbol(n) for n in names]
    functions = [sp.lambdify([*params, *symbols], term.xreplace(swap), "numpy") for term in terms]
    scale = max(float(np.sqrt(np.mean(y ** 2))), 1e-300)

    def design(theta: np.ndarray) -> np.ndarray:
        _check_deadline(deadline)
        with np.errstate(all="ignore"):
            columns = [np.asarray(f(*theta, *X.T), dtype=float) * np.ones(len(y)) for f in functions]
        stacked: np.ndarray = np.column_stack([np.ones(len(y)), *columns])
        return stacked

    def solve(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        D = design(theta)
        if not np.all(np.isfinite(D)):
            return np.full(len(y), 1e6), np.zeros(D.shape[1])
        coef, *_ = np.linalg.lstsq(D, y, rcond=None)
        return (D @ coef - y) / scale, coef

    start = np.array([float(f) for f in floats])
    theta = start
    if len(start):
        try:
            fit = least_squares(lambda th: solve(th)[0], start, method="lm" if len(start) < len(y) else "trf",
                                max_nfev=REFIT_STEPS)
            if np.all(np.isfinite(fit.x)) and float(np.sum(fit.fun ** 2)) <= float(np.sum(solve(start)[0] ** 2)):
                theta = fit.x
        except _BudgetExpired:
            raise
        except Exception:  # noqa: BLE001 - a refit that fails leaves the inner constants as found
            theta = start
    _, coef = solve(theta)
    spread = max(float(np.std(y)), 1e-300)
    if np.any(np.std(design(theta)[:, 1:] * coef[1:], axis=0) > CANCELLING * spread):
        return None
    inner = {p: _c(float(v)) for p, v in zip(params, theta, strict=True)}
    return _c(float(coef[0])) + sum((_c(float(a)) * term.xreplace(swap).xreplace(inner)
                                     for a, term in zip(coef[1:], terms, strict=True)), sp.Integer(0))


def _table_error(expr: sp.Expr, names: Sequence[str], X: np.ndarray, y: np.ndarray) -> float | None:
    try:
        function = sp.lambdify([sp.Symbol(n) for n in names], expr, "numpy")
        with np.errstate(all="ignore"):
            predicted = np.asarray(function(*X.T), dtype=float) * np.ones(len(y))
        error = float(np.sqrt(np.mean((predicted - y) ** 2)) / max(float(np.sqrt(np.mean(y ** 2))), 1e-300))
    except Exception:  # noqa: BLE001 - a formula that cannot be evaluated has no error
        return None
    return error if np.isfinite(error) else None


def search(
    X: np.ndarray, y: np.ndarray, names: Sequence[str], functions: Sequence[str] = FUNCTIONS,
    *, max_seconds: float | None = None,
) -> dict[str, Any]:
    """Candidates for the table, shortest description first, with an optional cooperative CPU budget.

    The default unbounded behavior is retained when max_seconds is None. A
    finite budget is checked between generation/refinement units and inside
    least-squares residual evaluation. A single NumPy/SciPy kernel call is not
    preempted, so this is a cooperative CPU bound rather than a hard deadline.
    """
    if max_seconds is not None and (not math.isfinite(float(max_seconds)) or max_seconds < 0):
        raise ValueError("max_seconds must be finite and non-negative")
    started = time.process_time()
    deadline = None if max_seconds is None else started + float(max_seconds)
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    bank = _Bank(len(y))
    leaves = 0
    inverses = 0
    chosen: dict[frozenset[int], tuple[int, ...]] = {}
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    budget_exhausted = False
    try:
        _check_deadline(deadline)
        _leaves(bank, X, names, functions, deadline)
        leaves = len(bank.exprs)
        if bank.exprs:
            inverses = _compose(bank, y, leaves, deadline)
            Z = bank.matrix()
            yc = y - y.mean()
            rms = max(float(np.sqrt(np.mean(y ** 2))), 1e-300)
            # Lanes keep a simple sum from being crowded out by products.
            for lane in (leaves, inverses, len(bank.exprs)):
                _check_deadline(deadline)
                if lane <= 0:
                    continue
                try:
                    quick = []
                    for idx, sse in _beam(Z[:, :lane], yc, deadline):
                        _check_deadline(deadline)
                        error = math.sqrt(max(sse, 0.0) / len(y)) / rms
                        quick.append((description_bits(error, sum(bank.cost[i] + 2 for i in idx) + 1, len(y)), sse, idx))
                except _BudgetExpired:
                    budget_exhausted = True
                    break
                for terms in range(1, TERMS + 1):
                    _check_deadline(deadline)
                    same = sorted((q for q in quick if len(q[2]) == terms), key=lambda q: q[1])[:REFINED]
                    for q in same:
                        chosen.setdefault(frozenset(q[2]), q[2])
                for q in sorted(quick, key=lambda q: q[0])[:REFINED]:
                    chosen.setdefault(frozenset(q[2]), q[2])
    except _BudgetExpired:
        budget_exhausted = True

    if bank.exprs:
        for idx in chosen.values():
            try:
                _check_deadline(deadline)
                form = _refined([bank.formula(i) for i in idx], names, X, y, deadline)
                if form is None:
                    continue
                text = str(form)
                fitted = _table_error(form, names, X, y)
                if text in seen or fitted is None:
                    continue
                seen.add(text)
                size = size_of(form)
                out.append({"law": text, "table_error": fitted, "size": size, "bits": description_bits(fitted, size, len(y))})
            except _BudgetExpired:
                budget_exhausted = True
                break
    if deadline is not None and time.process_time() >= deadline:
        budget_exhausted = True
    out.sort(key=lambda item: item["bits"])
    return {
        "candidates": out[:KEEP],
        "seconds": round(time.process_time() - started, 2),
        "leaves": leaves,
        "bank": len(bank.exprs),
        "budget_exhausted": budget_exhausted,
    }
