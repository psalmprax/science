"""The opt-in mode that asks for measurements (apedp_dyn/discovery_l2/ask_mode.py; the owner's decision of 5 December
2026): which row to measure beyond the table, and whether the route's report stands once the readings are in."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp

from apedp_dyn.discovery_l2 import ask_mode, contrast_beyond

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["x0", "x1"]


def _law(X: np.ndarray) -> np.ndarray:
    return X[:, 0] / (1 + 0.2 * X[:, 1])


def _table(noise: float = 0.05, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 5.0, (700, 2))
    clean = _law(X)
    return X, clean + noise * float(np.sqrt(np.mean(clean ** 2))) * rng.standard_normal(len(X))


def _fitted(terms: list[str], X: np.ndarray, y: np.ndarray) -> str:
    symbols = [sp.Symbol(n) for n in NAMES]
    basis = np.column_stack([np.asarray(sp.lambdify(symbols, sp.sympify(t), "numpy")(*X.T), dtype=float) for t in terms])
    coef = np.linalg.lstsq(basis, y, rcond=None)[0]
    return " + ".join(f"{float(c)!r}*({t})" for c, t in zip(coef, terms, strict=True))


def _answer(context: dict[str, Any], truth: Any = _law, limit: int = 5) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Play the caller: measure each row asked for with the true law, until the mode says what is left."""
    readings: list[dict[str, Any]] = []
    for _ in range(limit):
        reply = ask_mode.step(context, readings)
        if reply["status"] != "ask":
            return reply, readings
        row = reply["ask"]["row"]
        readings.append({"row": row, "value": float(truth(np.array([[row[n] for n in NAMES]]))[0])})
    raise AssertionError("the mode went on asking")


def test_a_report_that_is_the_law_is_asked_about_twice_and_confirmed() -> None:
    X, y = _table()
    report = _fitted(["x0/(1 + 0.2*x1)"], X, y)
    context = ask_mode.opened(report, [_fitted(["x0", "x0*x1"], X, y)], NAMES, X, y, X)
    first = ask_mode.step(context)
    assert first["status"] == "ask" and first["ask"]["number"] == 1 and first["ask"]["of_at_most"] == ask_mode.MEASUREMENTS
    assert set(first["ask"]["row"]) == set(NAMES) and first == ask_mode.step(context)          # the same table asks the same row
    low, high = context["ranges"][0]
    assert not all(low <= first["ask"]["row"][n] <= high for n in NAMES)                       # beyond the table
    reply, readings = _answer(context)
    assert reply["status"] == "confirmed" and reply["label"] == ask_mode.LABEL and "law" not in ask_mode.LABEL.replace("equation", "")
    assert sp.sympify(reply["law"]) == sp.sympify(context["incumbent"]["law"])                 # the route's own formula, untouched
    assert len(readings) == len(reply["asked"]) == ask_mode.MEASUREMENTS
    assert reply["track_record"]["source"] == ask_mode.RECORD and "trap" in reply["track_record"]["note"]
    assert reply["track_record"]["source of the fresh tables and traps"] == ask_mode.FRESH_RECORD


def test_a_rigid_wrong_report_is_refuted_and_nothing_is_put_in_its_place() -> None:
    X, y = _table()
    wrong, law = _fitted(["x0", "x0*x1"], X, y), _fitted(["x0/(1 + 0.2*x1)"], X, y)
    reply, readings = _answer(ask_mode.opened(wrong, [law], NAMES, X, y, X))
    assert reply["status"] == "refuted" and reply["law"] is None and reply["label"] is None and len(readings) == 1
    assert reply["explained"] == ask_mode.EXPLAINED["refuted"]


def test_a_report_the_table_does_not_pin_down_is_withheld_without_a_measurement() -> None:
    X, y = _table(noise=0.01)
    loose = _fitted(["x0", "x0/x1", "x0/x1**2", "x0/x1**3", "x0*x1", "x0*x1**2"], X, y)
    reply = ask_mode.step(ask_mode.opened(loose, [], NAMES, X, y, X))
    assert reply["status"] == "not pinned" and reply["asked"] == [] and reply["law"] is None


def test_without_a_report_there_is_nothing_to_check() -> None:
    X, y = _table()
    context = ask_mode.opened(None, [_fitted(["x0/(1 + 0.2*x1)"], X, y)], NAMES, X, y, X)
    reply = ask_mode.step(context)
    assert reply["status"] == "no report" and context["incumbent"] is None and context["reported"] is False
    assert ask_mode.step(ask_mode.opened("x0 +* x1", [], NAMES, X, y, X))["status"] == "no contender"


def test_a_reading_must_be_at_the_row_asked_for_and_no_more_than_were_asked() -> None:
    X, y = _table()
    context = ask_mode.opened(_fitted(["x0/(1 + 0.2*x1)"], X, y), [], NAMES, X, y, X)
    row = ask_mode.step(context)["ask"]["row"]
    with pytest.raises(ValueError, match="not made at the row"):
        ask_mode.step(context, [{"row": {"x0": row["x0"] + 0.5, "x1": row["x1"]}, "value": 1.0}])
    with pytest.raises(ValueError, match="not made at the row"):
        ask_mode.step(context, [{"value": 1.0}])
    reply, readings = _answer(context)
    with pytest.raises(ValueError, match="more measurements"):
        ask_mode.step(context, [*readings, readings[-1]])
    as_list = [{"row": [r["row"][n] for n in NAMES], "value": r["value"]} for r in readings]        # a row may be a list
    assert ask_mode.step(context, as_list)["status"] == reply["status"] == "confirmed"


def test_no_reading_refutes_nothing_and_confirms_nothing() -> None:
    X, y = _table()
    context = ask_mode.opened(_fitted(["x0/(1 + 0.2*x1)"], X, y), [], NAMES, X, y, X)
    readings: list[dict[str, Any]] = []
    for _ in range(ask_mode.MEASUREMENTS + 1):
        reply = ask_mode.step(context, readings)
        if reply["status"] != "ask":
            break
        readings.append({"row": reply["ask"]["row"], "value": None})
    assert reply["status"] == "not confirmed" and len(readings) == ask_mode.MEASUREMENTS and reply["law"] is None


def test_a_candidate_is_refitted_as_the_route_refits_its_own_law_and_the_report_is_left_as_it_is() -> None:
    X, y = _table()
    refit = ask_mode.contender("0.5*x0 + 0.1*x0*x1", NAMES, X, y)
    assert refit is not None and refit["table_error"] < ask_mode.contender("0.5*x0 + 0.1*x0*x1", NAMES, X, y, refit=False)["table_error"]  # type: ignore[index]
    kept = ask_mode.contender("0.5*x0 + 0.1*x0*x1", NAMES, X, y, refit=False)
    assert kept is not None and sp.sympify(kept["law"]) == sp.sympify("0.5*x0 + 0.1*x0*x1") and kept["size"] == 6
    assert ask_mode.contender("x0 +* x1", NAMES, X, y) is None and ask_mode.contender("log(-x0)", NAMES, X, y) is None
    with pytest.raises(ValueError, match="does not vary"):
        ask_mode.opened("x0", [], NAMES, X, y, np.column_stack([X[:, 0], np.ones(len(X))]))


def test_open_checks_are_kept_under_random_names_for_a_while_and_only_so_many() -> None:
    store = ask_mode.Store(keep=2, seconds=60.0)
    a, b = store.put({"k": 1}), store.put({"k": 2})
    assert a != b and store.get(a) == {"k": 1} and store.get(b) == {"k": 2}
    c = store.put({"k": 3})
    assert store.get(a) is None and store.get(c) == {"k": 3}                    # the oldest gives way
    assert store.get("no such name") is None and store.get(None) is None and store.get(7) is None
    gone = ask_mode.Store(seconds=0.0)
    name = gone.put({"k": 4})
    assert gone.get(name) is None                                                # too old


def test_the_record_it_shows_is_the_committed_one() -> None:
    record = json.loads((ROOT / ask_mode.RECORD).read_text(encoding="utf-8"))
    totals = {"the route in force": dict.fromkeys(("reports", "the law", "accurate, not the law", "wrong"), 0),
              "12: verify, 2 measurements": dict.fromkeys(("reports", "the law", "accurate, not the law", "wrong"), 0)}
    for which in record["sets"].values():
        for tallies in which["by_noise"].values():
            for name, total in totals.items():
                for key in total:
                    total[key] += tallies[name][key]
    kinds = ("reports", "the law", "accurate, not the law", "wrong")
    fresh = json.loads((ROOT / ask_mode.FRESH_RECORD).read_text(encoding="utf-8"))
    assert fresh["arms"]["V2"]["variant"] == "12: verify, 2 measurements"         # the check this mode runs
    expected = {"the route's reports": totals["the route in force"],
                "kept after the measurements": totals["12: verify, 2 measurements"]}
    for label, which in (("fresh tables", "round3"), ("traps written against this check", "traps3")):
        there = fresh["sets"][which]
        expected[f"{label}: the route's reports"] = {k: there["the route in force"][k] for k in kinds}
        expected[f"{label}: kept after the measurements"] = {k: there["arms"]["V2"][k] for k in kinds}
    assert ask_mode.TRACK_RECORD == expected
    # what the note says of the fresh round is what the record holds
    kept, had = fresh["sets"]["round3"]["arms"]["V2"]["laws_kept"]
    trap_kept, trap_had = fresh["sets"]["traps3"]["arms"]["V2"]["laws_kept"]
    assert f"kept {kept} of the route's {had} true laws" in ask_mode.NOTE
    assert f"withheld {trap_had - trap_kept} of {trap_had} true laws" in ask_mode.NOTE
    assert fresh["pass_marks"]["V2"]["meets every mark"] is False and "missed the mark" in ask_mode.NOTE
    assert ask_mode.MEASUREMENTS == contrast_beyond.MEASUREMENTS == 2
