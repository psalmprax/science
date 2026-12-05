"""A mode that asks for measurements beyond the table, for a caller who can run the experiment again.

Status: experimental. Opt-in: without it the reading of a table is what it was.

The owner's decision of 5 December 2026 (``docs/OWNER_DECISIONS_2026-12-05.md``): the product has a mode that asks.
On one table the route cannot tell a law from an approximation that agrees with it on every row. A measurement
beyond the table can. This module is the product's side of idea 12 of ``docs/WRONG_REPORTS_LEDGER.md``:

* ``opened`` takes what the route concluded on a table (its report and the candidates of its search) and keeps it.
* ``step`` says which row to measure next, or, once the readings are in, what they left of the route's report.

The check is ``contrast_beyond.decide`` in its ``verify`` use: the route's report is kept only if at most
``MEASUREMENTS`` readings confirm it, and no other formula is ever put in its place. A caller measures one row at a
time, so a step is replayed from the start with the readings sent so far; the same table asks for the same rows.

What it is not. Its record is development evidence on tables that had been inspected, and by the pass marks set
before that run it failed on trap tables, where it withholds true laws their tables do not pin down. Its constants
are a prototype's and are not named thresholds. A formula it confirms is still a screened predictive equation: it
has met one or two readings beyond its table, not a second table. ``Store`` keeps what ``opened`` returns in this
process only, so that no formula ever comes back from a caller to be parsed.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_beyond, refined_search

__all__ = ["FRESH_RECORD", "LABEL", "MEASUREMENTS", "RECORD", "TRACK_RECORD", "Store", "contender", "opened", "step"]

MEASUREMENTS = contrast_beyond.MEASUREMENTS
#: What a formula is called once its readings confirm it. Still not "the law" (docs/DECISION_MEMORY.md, D-13).
LABEL = "screened predictive equation, confirmed by measurements beyond its table"
#: The development record of this check: rounds 1 and 2 and the traps of the wrong-report loop, 654 tables that had
#: been inspected, the benchmark answering each measurement (tests/test_ask_mode.py ties these numbers to the file).
RECORD = "benchmarks/wrong_reports/idea12_run1.json"
#: Round 3 of that loop (5 December 2026), the first tables this check was not developed on: 299 curriculum tables
#: whose structures no earlier round had, and 120 traps written against the check. A screening round.
FRESH_RECORD = "benchmarks/wrong_reports/round3_arms.json"
TRACK_RECORD: dict[str, dict[str, int]] = {
    "the route's reports": {"reports": 435, "the law": 211, "accurate, not the law": 134, "wrong": 90},
    "kept after the measurements": {"reports": 272, "the law": 200, "accurate, not the law": 70, "wrong": 2},
    "fresh tables: the route's reports": {"reports": 196, "the law": 60, "accurate, not the law": 72, "wrong": 64},
    "fresh tables: kept after the measurements": {"reports": 98, "the law": 59, "accurate, not the law": 35, "wrong": 4},
    "traps written against this check: the route's reports": {"reports": 87, "the law": 38, "accurate, not the law": 19, "wrong": 30},
    "traps written against this check: kept after the measurements": {"reports": 37, "the law": 26, "accurate, not the law": 10, "wrong": 1},
}
EXPLAINED = {
    "ask": "Measure the target at this row and send the value back; send null if nothing can be measured there.",
    "confirmed": "Every measurement asked for agreed with the equation, one of them at a row where its prediction is sharp.",
    "refuted": "A measurement beyond the table disagrees with the equation by more than three standard deviations.",
    "not pinned": ("The table does not fix the equation's constants well enough to say what it does beyond the table. "
                   "No measurement was asked for."),
    "not confirmed": "The equation was not refuted, and no measurement fell where its prediction is sharp enough to confirm it.",
    "no report": "The route reported nothing on this table; this mode checks a report.",
    "no contender": "The route's report could not be read as a formula of the table's columns.",
}
NOTE = ("Development evidence. The first two rows are tables that had been inspected. On fresh tables the check kept 59 "
        "of the route's 60 true laws. On trap tables written against it, it withheld 12 of 38 true laws their tables do "
        "not pin down, and so missed the mark set for it before that round. A confirmed equation has met one or two "
        "readings beyond its table, not a second table.")


def contender(formula: str, names: Sequence[str], X: np.ndarray, y: np.ndarray, *, noise: str = "absolute",
              refit: bool = True) -> dict[str, Any] | None:
    """A formula as a contender: its text, its size and its error on the table's rows; ``None`` if it cannot be read.

    ``refit`` gives it one fitted coefficient for each term, as the route refits its own law before it reports it.
    """
    try:
        expr = (refined_search.confirmed_and_pruned(str(formula), list(names), X, y, noise)[0] if refit
                else sp.sympify(str(formula), locals={n: sp.Symbol(n) for n in names}))
        function = sp.lambdify([sp.Symbol(n) for n in names], expr, "numpy")
        with np.errstate(all="ignore"):
            predicted = np.asarray(function(*X.T), dtype=float) * np.ones(len(y))
        error = float(np.sqrt(np.mean((predicted - y) ** 2)) / max(float(np.sqrt(np.mean(y ** 2))), 1e-300))
    except Exception:  # noqa: BLE001 - a formula that cannot be read or evaluated is no contender
        return None
    if not np.isfinite(error):
        return None
    return {"law": str(expr), "size": int(sp.count_ops(expr)) + len(expr.atoms(sp.Float)), "table_error": error}


def opened(report: str | None, candidates: Sequence[str], names: Sequence[str], X: np.ndarray, y: np.ndarray,
           every_row: np.ndarray, *, noise: str = "absolute") -> dict[str, Any]:
    """What ``step`` needs: the table's rows, the range of each column, the route's report and its rivals."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    every_row = np.asarray(every_row, dtype=float)
    ranges = [(float(every_row[:, j].min()), float(every_row[:, j].max())) for j in range(every_row.shape[1])]
    if any(not high > low for low, high in ranges):
        raise ValueError("a column that does not vary has no range to measure beyond")
    seed = int.from_bytes(hashlib.sha256(X.tobytes() + y.tobytes()).digest()[:4], "big")
    rivals = [c for c in (contender(text, names, X, y, noise=noise) for text in candidates) if c is not None]
    return {"names": list(names), "X": X, "y": y, "ranges": ranges, "seed": seed, "contenders": rivals,
            "incumbent": None if report is None else contender(report, names, X, y, noise=noise, refit=False),
            "reported": report is not None}


class _Wanted(Exception):
    """The next reading has not been sent yet."""

    def __init__(self, row: np.ndarray) -> None:
        super().__init__("a reading is wanted")
        self.row = row


def _row(names: Sequence[str], given: Any) -> list[float]:
    if isinstance(given, Mapping):
        return [float(given[n]) for n in names]
    return [float(v) for v in given]


def step(context: Mapping[str, Any], readings: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """The next row to measure, or what the readings sent so far left of the route's report.

    Each reading is ``{"row": {column: value}, "value": number or null}``, in the order the rows were asked for.
    Raises ``ValueError`` when a reading is not at the row that was asked, or more were sent than asked for.
    """
    names = list(context["names"])
    if not context["reported"]:
        return {"status": "no report", "explained": EXPLAINED["no report"], "law": None, "label": None, "asked": []}
    used: list[int] = []

    def measure(row: np.ndarray) -> float | None:
        at = len(used)
        if at >= len(readings):
            raise _Wanted(row)
        sent = _row(names, readings[at].get("row", ()))
        if len(sent) != len(names) or not np.allclose(sent, row, rtol=1e-9, atol=1e-12):
            raise ValueError(f"measurement {at + 1} was not made at the row that was asked for")
        used.append(at)
        value = readings[at].get("value")
        return None if value is None else float(value)

    answer: Callable[[np.ndarray], float | None] = measure
    try:
        outcome = contrast_beyond.decide(context["contenders"], names, context["X"], context["y"], context["ranges"], answer,
                                         incumbent=context["incumbent"], mode="verify", measurements=MEASUREMENTS,
                                         seed=int(context["seed"]))
    except _Wanted as wanted:
        return {"status": "ask", "explained": EXPLAINED["ask"], "law": None, "label": None,
                "ask": {"row": {n: float(v) for n, v in zip(names, wanted.row, strict=True)}, "number": len(used) + 1,
                        "of_at_most": MEASUREMENTS}}
    if len(used) < len(readings):
        raise ValueError("more measurements were sent than were asked for")
    confirmed = outcome.verdict == "confirmed" and outcome.report is not None
    return {"status": outcome.verdict, "explained": EXPLAINED.get(outcome.verdict, ""),
            "law": str(outcome.report["law"]) if confirmed and outcome.report is not None else None,
            "label": LABEL if confirmed else None, "asked": outcome.as_dict()["asked"],
            "contenders": outcome.contenders, "pinned": outcome.pinned,
            "track_record": {**{k: dict(v) for k, v in TRACK_RECORD.items()}, "source": RECORD,
                             "source of the fresh tables and traps": FRESH_RECORD, "note": NOTE}}


class Store:
    """What ``opened`` returned, kept in this process under a random name, for a while.

    A caller sends the name back with each reading, never a formula. A restart forgets every name; the caller then
    asks for the reading again.
    """

    def __init__(self, keep: int = 32, seconds: float = 7200.0) -> None:
        self.keep, self.seconds = keep, seconds
        self._held: OrderedDict[str, tuple[float, Mapping[str, Any]]] = OrderedDict()

    def put(self, context: Mapping[str, Any]) -> str:
        name = secrets.token_urlsafe(16)
        self._held[name] = (time.monotonic(), context)
        while len(self._held) > self.keep:
            self._held.popitem(last=False)
        return name

    def get(self, name: Any) -> Mapping[str, Any] | None:
        held = self._held.get(name) if isinstance(name, str) else None
        if held is None:
            return None
        if time.monotonic() - held[0] > self.seconds:
            del self._held[name]
            return None
        return held[1]
