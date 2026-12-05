"""Ask for a measurement beyond the table: which formula that fits the table holds where it was not measured.

Status: experimental. Idea 12 of ``docs/WRONG_REPORTS_LEDGER.md``. Nothing in force calls it.

A table cannot tell a law from an approximation that agrees with it on every row of the table: the wrong reports left
by every filter of the wrong-reports ledger are accurate on the table and smooth beyond it. One row beyond the table
carries what the rows inside do not. This module spends at most ``MEASUREMENTS`` such rows, chosen by the system, and
reports only what they confirm.

It is the protocol of the owner's non-neural program search project (its build of 5 December 2026: keep several fits,
group them by what they give on rows without an answer, ask for the one or two rows that split them), carried to
formulas, and it is this repository's own contrast confirmation (``contrast_confirmation.py``) pointed at the range
twice as wide instead of a pool inside the table's range.

1. **Contenders.** The incumbent (the route's report, if any) and every candidate whose error on the table is within
   ``1 + SLACK`` of the best.
2. **Rows to choose from.** Uniform draws from the range twice as wide (``wider_rows.wide_range``) and its corners. No
   law is consulted to draw them.
3. **Each contender's prediction and how sure it is.** The formula's value on those rows, and the standard deviation
   that the uncertainty of its fitted constants gives there (the delta method, from the table's rows). A prediction
   is **sharp** at a row where that deviation, times ``K``, stays within the accuracy line of the contender's own
   spread.
4. **Pinned.** A contender takes part only if the table pins it down beyond the table: its uncertainty, times ``K``,
   in mean square over its usable rows of the range, stays within the accuracy line of its own spread. A formula
   with many constants fits a table and says little beyond it; its own error bars say so, and one or two readings
   cannot confirm it over the range. It is set aside and no reading is spent on it.
5. **Where to ask.** The row at which the fewest contenders can survive whatever value comes back; two contenders
   are told apart at a row when their predictions differ by more than their joint tolerance, or when only one of
   them has a value there. If no row tells any two apart: a row where the leading contender has no value, if it has
   such rows; then the row furthest outside the table, sharp or not (a reading there can refute a formula even
   where it cannot confirm it); then the row furthest from the rows already asked, a sharp one until the contender
   has met a reading at a sharp row.
6. **Surviving.** A reading refutes a contender that has no value there, and one whose prediction is further from it
   than ``K`` standard deviations, counting the table's noise and its own constants' uncertainty. "No reading"
   refutes nobody: a source can fail for reasons no formula predicts.
7. **Confirmed.** A contender that survived, met a reading at a row where it predicts sharply, and, if it has no
   value somewhere in the range, was borne out there by a "no reading".
8. **Report.** ``verify``: the incumbent, if confirmed. ``choose``: the confirmed contender with the shortest
   description, if every confirmed contender agrees with it on the rows by the accuracy line; otherwise nothing.

``pinned_beyond`` is rule 4 alone, for one formula: it needs no measurement.

The measurement comes from a callable the caller supplies (an experiment, a simulator, or a benchmark's true law with
noise). This module never reads a target it did not ask for, and it decides nothing about what is in force.

``K`` and the accuracy line are imported by what they mean. The other constants below are a prototype's own; a mode in
force would need each one named and pinned first, with the owner's word (AGENTS.md 1.3 and 1.5).
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy as sp

from apedp_dyn.conf.discovery_checks import DISCOVERY_ACCURACY_R2
from apedp_dyn.conf.discovery_checks_additions import WIDER_ROWS_CAP
from apedp_dyn.discovery_l2 import wider_rows
from apedp_dyn.epistemic.active_disambiguation.policy import DEFAULT_DETECTABILITY_K
from apedp_dyn.recursion.value_once_search import description_bits

__all__ = ["MEASUREMENTS", "MODES", "POOL_ROWS", "SLACK", "Asked", "K", "Outcome", "decide", "outside", "pinned_beyond",
           "pool_rows"]

#: A contender's error on the table is within ``1 + SLACK`` of the best (the wrong-reports ledger's slack).
SLACK = 0.5
#: The most measurements one table may ask for.
MEASUREMENTS = 2
#: Detectability, in standard deviations: the pinned constant of the active-disambiguation policy.
K = DEFAULT_DETECTABILITY_K
#: Rows drawn from the wider range to choose from (its corners are added).
POOL_ROWS = 600
MODES = ("verify", "choose")
#: Numerical, not statistical: a table error below this share of the table's size is rounding, not noise.
NUMERICAL_FLOOR = 1e-6
#: Candidates are compared with the best error, or with this where the best is an exact fit.
EXACT_FIT = 1e-9
#: A direction of the constants the table fixes this much less well than its best one counts as not fixed at all.
#: It also keeps a constant that only repeats another (a scale shared by a numerator and a denominator) from
#: adding the rounding of the derivatives to the uncertainty.
UNFIXED = 1e-6
#: A formula with more fitted constants than this is not differentiated; it is treated as unsure everywhere.
MAX_CONSTANTS = 60
#: How far apart two predictions can count, in joint tolerances, when rows are ranked (a pole must not decide).
STRENGTH_CAP = 10.0


@dataclass(frozen=True)
class Asked:
    """One measurement: where, what came back, and what it did."""

    row: tuple[float, ...]
    reading: float | None          #: ``None``: nothing could be measured there
    why: str                       #: "split" (to tell contenders apart), "no value" or "check" (to test the leader)
    alive_before: int
    alive_after: int


@dataclass(frozen=True)
class Outcome:
    """What the measurements left standing."""

    report: Mapping[str, Any] | None   #: the caller's own candidate record, untouched
    #: "confirmed", "refuted", "not confirmed", "still ambiguous", "not pinned" or "no contender"
    verdict: str
    asked: tuple[Asked, ...]
    contenders: int
    pinned: int
    confirmed: int

    def as_dict(self) -> dict[str, Any]:
        return {"verdict": self.verdict, "contenders": self.contenders, "pinned": self.pinned, "confirmed": self.confirmed,
                "asked": [{"row": list(a.row), "reading": a.reading, "why": a.why, "alive_before": a.alive_before,
                           "alive_after": a.alive_after} for a in self.asked]}


def pool_rows(ranges: Sequence[tuple[float, float]], seed: int, draws: int = POOL_ROWS) -> np.ndarray:
    """Rows of the range twice as wide to choose from: uniform draws, then its corners. No law is consulted."""
    if not ranges:
        raise ValueError("a table has at least one input")
    wide = [wider_rows.wide_range(low, high) for low, high in ranges]
    rng = np.random.default_rng(seed)
    drawn = np.column_stack([rng.uniform(low, high, draws) for low, high in wide])
    corners = np.array(list(itertools.product(*wide)), dtype=float)
    rows: np.ndarray = np.vstack([drawn, corners])
    return rows


def outside(rows: np.ndarray, ranges: Sequence[tuple[float, float]]) -> np.ndarray:
    """How far each row lies outside the table's range, in widths of that range, input by input (0 inside)."""
    low = np.array([r[0] for r in ranges], dtype=float)
    high = np.array([r[1] for r in ranges], dtype=float)
    beyond: np.ndarray = np.maximum(np.maximum(low - rows, rows - high), 0.0) / (high - low)
    return beyond


@functools.lru_cache(maxsize=8192)
def _parsed(text: str, names: tuple[str, ...]) -> tuple[Callable[..., Any], tuple[float, ...]]:
    """The formula as a function of its fitted constants (every decimal number in it) and its inputs."""
    symbols = [sp.Symbol(n) for n in names]
    expr = sp.sympify(text, locals=dict(zip(names, symbols, strict=True)))
    floats = sorted(expr.atoms(sp.Float), key=str)
    params = [sp.Symbol(f"_c{i}") for i in range(len(floats))]
    function = sp.lambdify([*params, *symbols], expr.xreplace(dict(zip(floats, params, strict=True))), "numpy")
    return function, tuple(float(v) for v in floats)


class _Contender:
    """One formula: its values on the rows to choose from and how sure the table makes them."""

    def __init__(self, record: Mapping[str, Any], names: Sequence[str], X: np.ndarray, pool: np.ndarray,
                 size_of_table: float) -> None:
        self.record = record
        self.text = str(record["law"])
        self.error = max(float(record["table_error"]), NUMERICAL_FLOOR)
        self.bits = description_bits(float(record["table_error"]), int(record.get("size") or 0), len(X))
        self._function, theta = _parsed(self.text, tuple(names))
        self._theta = np.array(theta, dtype=float)
        on_table = self._values(self._theta, X)
        self.prediction = self._values(self._theta, pool)
        self.valued: np.ndarray = np.isfinite(self.prediction)
        # usable rows, as the owner's counting defines them for a true law: a value, and not beyond the cap
        largest = float(np.nanmax(np.abs(on_table))) if np.any(np.isfinite(on_table)) else math.inf
        with np.errstate(invalid="ignore"):
            self.usable: np.ndarray = self.valued & (np.abs(self.prediction) <= WIDER_ROWS_CAP * largest)
        spread = float(np.std(self.prediction[self.usable])) if int(self.usable.sum()) > 1 else 0.0
        self.spread = spread if spread > 0 else size_of_table
        self.sd = self._uncertainty(X, pool, self.error * size_of_table)
        allowed = (1.0 - DISCOVERY_ACCURACY_R2) * self.spread ** 2
        with np.errstate(all="ignore"):
            self.sharp: np.ndarray = self.usable & ((K * self.sd) ** 2 <= allowed)
            unsure = float(np.mean((K * self.sd[self.usable]) ** 2)) if np.any(self.usable) else math.inf
        #: the table pins the formula down over the range: its own error bars stay within the accuracy line
        self.pinned = bool(unsure <= allowed)

    def _values(self, theta: np.ndarray, rows: np.ndarray) -> np.ndarray:
        values: np.ndarray = wider_rows.real_values(lambda R: self._function(*theta, *R.T), rows)
        return values

    def _jacobian(self, rows: np.ndarray) -> np.ndarray:
        columns = []
        for i, value in enumerate(self._theta):
            step = 1e-6 * max(abs(float(value)), 1e-3)
            up, down = self._theta.copy(), self._theta.copy()
            up[i] += step
            down[i] -= step
            columns.append((self._values(up, rows) - self._values(down, rows)) / (2.0 * step))
        jacobian: np.ndarray = np.column_stack(columns)
        return jacobian

    def _uncertainty(self, X: np.ndarray, pool: np.ndarray, sigma: float) -> np.ndarray:
        """The delta method: the standard deviation of the prediction that the fitted constants' uncertainty gives."""
        if len(self._theta) == 0:
            return np.zeros(len(pool))
        unsure = np.full(len(pool), np.inf)
        if len(self._theta) > MAX_CONSTANTS:
            return unsure
        on_table = self._jacobian(X)
        on_table = on_table[np.all(np.isfinite(on_table), axis=1)]
        if len(on_table) <= len(self._theta):
            return unsure
        scale = np.linalg.norm(on_table, axis=0)
        scale[scale == 0] = 1.0
        try:
            _, singular, vt = np.linalg.svd(on_table / scale, full_matrices=False)
        except np.linalg.LinAlgError:
            return unsure
        if not np.all(np.isfinite(singular)) or singular[0] <= 0:
            return unsure
        fixed = np.maximum(singular, UNFIXED * singular[0])
        with np.errstate(all="ignore"):
            leverage = np.sum((((self._jacobian(pool) / scale) @ vt.T) / fixed) ** 2, axis=1)
            sd: np.ndarray = sigma * np.sqrt(leverage)
        sd[~np.isfinite(sd)] = np.inf
        return sd

    def tolerance(self, noise: float) -> np.ndarray:
        with np.errstate(all="ignore"):
            tolerance: np.ndarray = K * np.sqrt(noise ** 2 + self.sd ** 2)
        return tolerance


def _contenders(candidates: Sequence[Mapping[str, Any]], incumbent: Mapping[str, Any] | None, names: Sequence[str],
                X: np.ndarray, pool: np.ndarray, size_of_table: float) -> tuple[list[_Contender], _Contender | None]:
    usable = [c for c in candidates if c.get("law") and c.get("table_error") is not None]
    best = min((float(c["table_error"]) for c in usable), default=math.inf)
    chosen: dict[str, Mapping[str, Any]] = {}
    if incumbent is not None and incumbent.get("law") and incumbent.get("table_error") is not None:
        chosen[str(incumbent["law"])] = incumbent
    for candidate in usable:
        if float(candidate["table_error"]) <= max(best * (1.0 + SLACK), EXACT_FIT):
            chosen.setdefault(str(candidate["law"]), candidate)
    built: list[_Contender] = []
    leader: _Contender | None = None
    for text, record in chosen.items():
        contender = _read(record, names, X, pool, size_of_table)
        if contender is None:
            continue
        built.append(contender)
        if incumbent is not None and text == str(incumbent.get("law")):
            leader = contender
    return built, leader


def _read(record: Mapping[str, Any], names: Sequence[str], X: np.ndarray, pool: np.ndarray,
          size_of_table: float) -> _Contender | None:
    """The formula as a contender; ``None`` if it cannot be read, or has no value on any row to choose from."""
    try:
        contender = _Contender(record, names, X, pool, size_of_table)
    except Exception:  # noqa: BLE001 - a formula that cannot be read or evaluated is no contender
        return None
    return contender if np.any(contender.valued) else None


def _splitting_row(alive: Sequence[_Contender], noise: float, barred: np.ndarray) -> int | None:
    """The row at which the fewest contenders can survive whatever value comes back; ``None`` if no row tells two apart."""
    if len(alive) < 2:
        return None
    prediction = np.stack([c.prediction for c in alive])              # contenders x rows
    tolerance = np.stack([c.tolerance(noise) for c in alive])
    valued = np.stack([c.valued for c in alive])
    with np.errstate(all="ignore"):
        low, high = prediction - tolerance, prediction + tolerance
        # the most intervals that share a point: it is reached at some interval's lower end
        holds = (low[None, :, :] <= low[:, None, :]) & (low[:, None, :] <= high[None, :, :])
        holds &= valued[None, :, :] & valued[:, None, :]
        depth = np.where(valued, holds.sum(axis=1), 0).max(axis=0)
        gap = np.abs(prediction[:, None, :] - prediction[None, :, :]) / (tolerance[:, None, :] + tolerance[None, :, :])
    both = valued[:, None, :] & valued[None, :, :]
    apart = np.where(both, gap > 1.0, False)
    with_value = valued.sum(axis=0)
    # a contender with no value at a row is refuted by any reading there: it is apart from every one that has a value
    pairs = apart.sum(axis=(0, 1)) // 2 + with_value * (len(alive) - with_value)
    strength = np.where(apart, np.minimum(gap, STRENGTH_CAP), 0.0).sum(axis=(0, 1))
    rows = [int(row) for row in np.flatnonzero((pairs > 0) & ~barred)]
    if not rows:
        return None
    return min(rows, key=lambda row: (int(depth[row]), -int(pairs[row]), -float(strength[row]), row))


def _furthest_outside(rows: np.ndarray, beyond: np.ndarray) -> int:
    return int(min(rows, key=lambda row: (-float(beyond[row].max()), -float(beyond[row].sum()), int(row))))


def _checking_row(head: _Contender, pool: np.ndarray, ranges: Sequence[tuple[float, float]], barred: np.ndarray,
                  asked: Sequence[int], borne_out: bool, met_sharply: bool) -> tuple[int | None, str]:
    """A test of the leading contender when no row tells contenders apart.

    First where it says there is no value, if it says so anywhere. Then the row furthest outside the table, sharp or
    not: a wrong formula is most wrong where it is stretched furthest, and a reading there can refute it even where
    it cannot confirm it. After that the row furthest from the rows already asked, a sharp one for as long as the
    contender has not met a reading at a sharp row.
    """
    beyond = outside(pool, ranges)
    silent = np.flatnonzero(~head.valued & ~barred)
    if len(silent) and not borne_out:
        return _furthest_outside(silent, beyond), "no value"
    out_of_table = (beyond.max(axis=1) > 0) & ~barred
    if not asked:
        rows = np.flatnonzero(head.usable & out_of_table)
        return (_furthest_outside(rows, beyond) if len(rows) else None), "check"
    rows = np.flatnonzero((head.usable if met_sharply else head.sharp) & out_of_table)
    if len(rows) == 0:
        return None, "check"
    width = np.array([high - low for low, high in ranges], dtype=float)
    apart = np.min(np.stack([np.linalg.norm((pool[rows] - pool[row]) / width, axis=1) for row in asked]), axis=0)
    return int(rows[int(np.argmax(apart))]), "check"


def _agree(best: _Contender, other: _Contender) -> bool:
    """Whether another contender agrees with the best one, by the accuracy line, on the best one's usable rows."""
    rows = best.usable
    if int(rows.sum()) < 2:
        return False
    r2 = wider_rows.r_squared(best.prediction[rows], other.prediction[rows])
    return r2 is not None and r2 >= DISCOVERY_ACCURACY_R2


def decide(candidates: Sequence[Mapping[str, Any]], names: Sequence[str], X: np.ndarray, y: np.ndarray,
           ranges: Sequence[tuple[float, float]], measure: Callable[[np.ndarray], float | None], *,
           incumbent: Mapping[str, Any] | None = None, mode: str = "choose", measurements: int = MEASUREMENTS,
           seed: int = 0) -> Outcome:
    """Spend at most ``measurements`` readings beyond the table and return what they confirm.

    ``candidates`` are records with ``law`` (a formula in ``names``), ``table_error`` (relative, as the route records
    it) and ``size``. ``measure(row)`` returns one reading at that row, or ``None`` where nothing can be measured.
    """
    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES}, not {mode!r}")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(names) or len(ranges) != len(names):
        raise ValueError("one column of X and one range for each name")
    size_of_table = max(float(np.sqrt(np.mean(y ** 2))), 1e-300)
    pool = pool_rows(ranges, seed)
    built, leader = _contenders(candidates, incumbent, names, X, pool, size_of_table)
    if not built or (mode == "verify" and leader is None):
        return Outcome(None, "no contender", (), len(built), 0, 0)
    noise = min(c.error for c in built) * size_of_table
    alive = [c for c in built if c.pinned]
    pinned = len(alive)
    if not alive or (mode == "verify" and leader not in alive):
        return Outcome(None, "not pinned", (), len(built), pinned, 0)
    barred: np.ndarray = np.zeros(len(pool), dtype=bool)      # rows not to ask at again
    asked_rows: list[int] = []
    asked: list[Asked] = []
    met: dict[int, list[int]] = {id(c): [] for c in built}    # rows at which each contender met a reading
    borne_out: set[int] = set()                               # contenders whose "no value" a "no reading" bore out
    for _ in range(max(0, int(measurements))):
        if not alive or (mode == "verify" and leader not in alive):
            break
        row = _splitting_row(alive, noise, barred)
        why = "split"
        if row is None:
            head = leader if mode == "verify" and leader is not None else min(alive, key=lambda c: c.bits)
            row, why = _checking_row(head, pool, ranges, barred, asked_rows, id(head) in borne_out,
                                     any(bool(head.sharp[r]) for r in met[id(head)]))
        if row is None:
            break
        reading = measure(pool[row].copy())
        value = None if reading is None or not math.isfinite(float(reading)) else float(reading)
        before = len(alive)
        barred[row] = True
        if value is None:
            for contender in alive:
                if not contender.valued[row]:
                    borne_out.add(id(contender))
                    barred |= ~contender.valued           # where it has no value, a reading is not expected either
        else:
            kept = []
            for contender in alive:
                if contender.valued[row] and abs(float(contender.prediction[row]) - value) <= float(contender.tolerance(noise)[row]):
                    kept.append(contender)
                    met[id(contender)].append(row)
            alive = kept
        asked_rows.append(row)
        asked.append(Asked(tuple(float(v) for v in pool[row]), value, why, before, len(alive)))
    confirmed = [c for c in alive if any(bool(c.sharp[row]) for row in met[id(c)])
                 and (bool(c.valued.all()) or id(c) in borne_out)]
    done = tuple(asked)
    if mode == "verify":
        if leader is not None and leader in confirmed:
            return Outcome(leader.record, "confirmed", done, len(built), pinned, len(confirmed))
        refuted = leader is not None and leader not in alive
        return Outcome(None, "refuted" if refuted else "not confirmed", done, len(built), pinned, len(confirmed))
    if not confirmed:
        return Outcome(None, "refuted" if not alive else "not confirmed", done, len(built), pinned, 0)
    best = min(confirmed, key=lambda c: c.bits)
    if not all(_agree(best, other) for other in confirmed if other is not best):
        return Outcome(None, "still ambiguous", done, len(built), pinned, len(confirmed))
    return Outcome(best.record, "confirmed", done, len(built), pinned, len(confirmed))


def pinned_beyond(record: Mapping[str, Any], names: Sequence[str], X: np.ndarray, y: np.ndarray,
                  ranges: Sequence[tuple[float, float]], *, seed: int = 0) -> bool | None:
    """Whether the table pins one formula down over the range twice as wide; ``None`` if it cannot be read.

    No measurement is asked for. The formula's own error bars, from the table's rows and its own error on them, are
    compared with the accuracy line over rows of the range twice as wide (rule 4 of this module).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(names) or len(ranges) != len(names):
        raise ValueError("one column of X and one range for each name")
    size_of_table = max(float(np.sqrt(np.mean(y ** 2))), 1e-300)
    contender = _read(record, names, X, pool_rows(ranges, seed), size_of_table) if record.get("table_error") is not None else None
    return None if contender is None else contender.pinned
