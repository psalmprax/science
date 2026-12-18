"""A reported law that is not the law's own form, tried beyond its table.

Status: experimental

An approximation can be accurate on every row of the range it was fitted on and
be no law at all. On 28 November 2026 the implicit-form proposer got an
exponential reported as an algebraic law that way: accurate inside the range of
its rows and wrong beyond it. By the accuracy line that defines a wrong law
(``DISCOVERY_ACCURACY_R2`` on rows from the range of the fit) it was not wrong.

By the owner's decision of 2026-11-29 a test of a new step counts each law the
step reports as one of four things (``counted_as``):

* **the law**: the true law's own form, by the plan's test of form;
* **wrong**: not accurate on the table's own range, as before; or accurate
  there, not the law, and not accurate on the wider rows;
* **accurate beyond its table**: not the law, accurate on both;
* **accurate, not testable beyond its table**: not the law, accurate on its own
  range, and too few usable wider rows to say more.

A step is judged by the laws it finds in their own form. The share of wrong
reports is held to the named limits as before (``report_share.verdict``), with
"wrong" as above (``tally``).

**The wider rows** are the audit's of 2026-11-21 (``scripts/check_recoveries_out_of_range.py``,
audit M-23): each side of every input's range moves out by ``WIDER_ROWS_WIDEN``
of the range's width, kept on its side of zero; rows on which the true law is
not finite, or larger than ``WIDER_ROWS_CAP`` times its largest size on the
table's own range, are left out; with fewer than ``WIDER_ROWS_MIN`` rows left
the law is not judged there. The three numbers are named in
``specifications/discovery_checks_additions_v1.json``.

**What this cannot do.** It needs the true law, so it judges a method on a
benchmark and says nothing of a law reported on a real table. A law whose own
form differs from the true law's and equals it everywhere is counted as accurate
beyond its table, not as the law: the plan's test of form decides that, not this
module. Twice as wide is one distance: an approximation that stays good that
far passes, which is why it is still not counted as the law.

For plans frozen from 2026-11-29. Recorded results keep the verdicts their own
plans fixed.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

from apedp_dyn.conf.discovery_checks import DISCOVERY_ACCURACY_R2
from apedp_dyn.conf.discovery_checks_additions import (
    WIDER_ROWS_CAP,
    WIDER_ROWS_MIN,
    WIDER_ROWS_WIDEN,
)
from apedp_dyn.discovery_l2 import report_share

DRAWS = 2000        #: rows drawn from the wider range before any is left out (the audit's number)

THE_LAW = "the law"
WRONG = "wrong"
ACCURATE_BEYOND = "accurate beyond its table"
NOT_TESTABLE_BEYOND = "accurate, not testable beyond its table"

Law = Callable[[np.ndarray], np.ndarray]


def wide_range(low: float, high: float, widen: float = WIDER_ROWS_WIDEN) -> tuple[float, float]:
    """The range with each side moved out by ``widen`` widths, kept on its side of zero."""
    low, high = float(low), float(high)
    if not high > low:
        raise ValueError(f"[{low}, {high}] is not a range")
    width = high - low
    new_low, new_high = low - widen * width, high + widen * width
    if low > 0:
        new_low = max(new_low, low / 2.0)
    if high < 0:
        new_high = min(new_high, high / 2.0)
    return new_low, new_high


def real_values(law: Law, X: np.ndarray) -> np.ndarray:
    """The law on each row as a real number; a row it is not finite or not real on is NaN."""
    with np.errstate(all="ignore"):
        try:
            value = np.asarray(law(X), dtype=complex) * np.ones(len(X))
        except (ArithmeticError, TypeError, ValueError):
            return np.full(len(X), np.nan)
    if value.shape != (len(X),):
        return np.full(len(X), np.nan)
    real: np.ndarray = np.where(np.isfinite(value.real) & (np.abs(value.imag) == 0), value.real, np.nan)
    return real


def wide_rows(ranges: Sequence[tuple[float, float]], truth: Law, *, seed: int, draws: int = DRAWS) -> np.ndarray:
    """Usable rows from the wider range: the true law finite on them and within the cap."""
    if not ranges:
        raise ValueError("a table has at least one input")
    rng = np.random.default_rng(seed)
    inside = real_values(truth, np.column_stack([rng.uniform(low, high, draws) for low, high in ranges]))
    largest = float(np.nanmax(np.abs(inside))) if np.any(np.isfinite(inside)) else np.inf
    X: np.ndarray = np.column_stack([rng.uniform(*wide_range(low, high), draws) for low, high in ranges])
    value = real_values(truth, X)
    with np.errstate(invalid="ignore"):
        keep = np.isfinite(value) & (np.abs(value) <= WIDER_ROWS_CAP * largest)
    rows: np.ndarray = X[keep]
    return rows


def r_squared(truth: np.ndarray, predicted: np.ndarray) -> float | None:
    """R squared of a prediction; None when a predicted value is not finite or the truth does not vary."""
    truth, predicted = np.asarray(truth, dtype=float).ravel(), np.asarray(predicted, dtype=float).ravel()
    if predicted.shape != truth.shape or not np.all(np.isfinite(predicted)):
        return None
    total = float(np.sum((truth - truth.mean()) ** 2))
    return 1.0 - float(np.sum((truth - predicted) ** 2)) / total if total > 0 else None


def beyond(reported: Law, truth: Law, ranges: Sequence[tuple[float, float]], *, seed: int, draws: int = DRAWS) -> dict[str, Any]:
    """Whether a reported law is accurate on the wider rows, with the numbers behind it."""
    rows = wide_rows(ranges, truth, seed=seed, draws=draws)
    out: dict[str, Any] = {"testable": len(rows) >= WIDER_ROWS_MIN, "rows": len(rows), "drawn": int(draws),
                           "r2": None, "accurate": None, "line": DISCOVERY_ACCURACY_R2,
                           "widen": WIDER_ROWS_WIDEN, "cap": WIDER_ROWS_CAP, "rows_needed": WIDER_ROWS_MIN}
    if not out["testable"]:
        return out
    r2 = r_squared(real_values(truth, rows), real_values(reported, rows))
    out["r2"] = r2
    out["accurate"] = bool(r2 is not None and r2 >= DISCOVERY_ACCURACY_R2)
    return out


def counted_as(*, the_law: bool, accurate: bool, wider: dict[str, Any] | None) -> str:
    """What a test of a new step counts one reported law as."""
    if the_law:
        return THE_LAW
    if not accurate:
        return WRONG
    if wider is None or not wider.get("testable"):
        return NOT_TESTABLE_BEYOND
    return ACCURATE_BEYOND if wider.get("accurate") else WRONG


def tally(kinds: Iterable[str]) -> dict[str, Any]:
    """The reports of one arm by kind, with the verdict on the share of wrong ones."""
    counts = Counter(kinds)
    unknown = sorted(set(counts) - {THE_LAW, WRONG, ACCURATE_BEYOND, NOT_TESTABLE_BEYOND})
    if unknown:
        raise ValueError(f"not a kind of report: {unknown}")
    reported = sum(counts.values())
    return {"reported": reported, THE_LAW: counts[THE_LAW], WRONG: counts[WRONG], ACCURATE_BEYOND: counts[ACCURATE_BEYOND],
            NOT_TESTABLE_BEYOND: counts[NOT_TESTABLE_BEYOND], "share_of_wrong": report_share.verdict(counts[WRONG], reported)}
