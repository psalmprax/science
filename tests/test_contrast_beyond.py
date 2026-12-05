"""Idea 12 of the wrong-reports ledger (apedp_dyn/discovery_l2/contrast_beyond.py): at most two measurements beyond the
table, asked where the formulas that fit it disagree, and a report only of what they confirm."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
import sympy as sp
from scipy.optimize import least_squares

from apedp_dyn.discovery_l2 import contrast_beyond as cb

TWO = ["x0", "x1"]
RANGES = [(1.0, 5.0), (1.0, 5.0)]
Law = Callable[[np.ndarray], np.ndarray]


def _table(law: Law, noise: float, seed: int = 0, inputs: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 5.0, (700, inputs))
    clean = law(X)
    return X, clean + noise * float(np.sqrt(np.mean(clean ** 2))) * rng.standard_normal(len(X))


def _function(text: str, names: Sequence[str]) -> Law:
    symbols = [sp.Symbol(n) for n in names]
    f = sp.lambdify(symbols, sp.sympify(text, locals=dict(zip(names, symbols, strict=True))), "numpy")
    return lambda X: np.asarray(f(*X.T), dtype=float) * np.ones(len(X))


def _record(text: str, X: np.ndarray, y: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    expr = sp.sympify(text, locals={n: sp.Symbol(n) for n in names})
    error = float(np.sqrt(np.mean((_function(text, names)(X) - y) ** 2)) / np.sqrt(np.mean(y ** 2)))
    return {"law": text, "size": int(sp.count_ops(expr)) + len(expr.atoms(sp.Float)), "table_error": error}


def _fitted(terms: Sequence[str], X: np.ndarray, y: np.ndarray, names: Sequence[str]) -> str:
    """One least-squares coefficient for each term, as a search would hand the formula over."""
    coef = np.linalg.lstsq(np.column_stack([_function(t, names)(X) for t in terms]), y, rcond=None)[0]
    return " + ".join(f"{float(c)!r}*({t})" for c, t in zip(coef, terms, strict=True))


def _exactly(law: Law) -> Callable[[np.ndarray], float | None]:
    return lambda row: float(law(np.asarray(row, dtype=float)[None, :])[0])


def _saturating() -> tuple[Law, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """A law, and a rigid wrong formula of two constants that fits its table as well."""
    def law(X: np.ndarray) -> np.ndarray:
        return X[:, 0] / (1 + 0.2 * X[:, 1])

    X, y = _table(law, 0.05)
    return (law, X, y, _record(_fitted(["x0/(1 + 0.2*x1)"], X, y, TWO), X, y, TWO),
            _record(_fitted(["x0", "x0*x1"], X, y, TWO), X, y, TWO))


def test_a_formula_of_many_constants_is_not_pinned_beyond_its_table_and_the_law_is() -> None:
    def law(X: np.ndarray) -> np.ndarray:
        return 2.0 * X[:, 0] / (X[:, 1] + 0.5)

    X, y = _table(law, 0.01)
    true = _record(_fitted(["x0/(x1 + 0.5)"], X, y, TWO), X, y, TWO)
    alike = _record(_fitted(["x0", "x0/x1", "x0/x1**2", "x0/x1**3"], X, y, TWO), X, y, TWO)
    assert alike["table_error"] <= true["table_error"]                 # the look-alike fits the table better
    assert cb.pinned_beyond(true, TWO, X, y, RANGES) is True
    assert cb.pinned_beyond(alike, TWO, X, y, RANGES) is False
    asked: list[np.ndarray] = []

    def measure(row: np.ndarray) -> float | None:
        asked.append(row)
        return _exactly(law)(row)

    out = cb.decide([true, alike], TWO, X, y, RANGES, measure, incumbent=alike, mode="verify")
    assert (out.verdict, out.report, out.asked, asked) == ("not pinned", None, (), [])    # no measurement is spent on it
    out = cb.decide([true, alike], TWO, X, y, RANGES, measure, incumbent=alike, mode="choose")
    assert out.verdict == "confirmed" and out.report is true and (out.contenders, out.pinned) == (2, 1)


def test_a_rigid_wrong_formula_is_refuted_at_the_row_furthest_outside_the_table() -> None:
    law, X, y, _, wrong = _saturating()
    assert cb.pinned_beyond(wrong, TWO, X, y, RANGES) is True          # its own error bars do not give it away
    out = cb.decide([wrong], TWO, X, y, RANGES, _exactly(law), incumbent=wrong, mode="verify")
    assert out.verdict == "refuted" and out.report is None
    assert [(a.why, a.row, a.alive_after) for a in out.asked] == [("check", (7.0, 7.0), 0)]


def test_the_first_row_is_asked_where_the_contenders_disagree_and_the_law_is_then_confirmed() -> None:
    law, X, y, true, wrong = _saturating()
    out = cb.decide([true, wrong], TWO, X, y, RANGES, _exactly(law), incumbent=wrong, mode="choose")
    assert out.verdict == "confirmed" and out.report is true
    assert [(a.why, a.alive_before, a.alive_after) for a in out.asked] == [("split", 2, 1), ("check", 1, 1)]
    kept = cb.decide([true, wrong], TWO, X, y, RANGES, _exactly(law), incumbent=true, mode="verify")
    assert kept.verdict == "confirmed" and kept.report is true
    swapped = cb.decide([true, wrong], TWO, X, y, RANGES, _exactly(law), incumbent=wrong, mode="verify")
    assert swapped.verdict == "refuted" and swapped.report is None     # verify never puts another formula in its place


def test_a_reading_confirms_only_where_the_prediction_is_sharp() -> None:
    law, X, y, true, wrong = _saturating()
    one = cb.decide([true, wrong], TWO, X, y, RANGES, _exactly(law), incumbent=true, mode="verify", measurements=1)
    assert one.verdict == "not confirmed" and one.asked[0].alive_after == 1     # it survived a row where it is unsure
    assert cb.decide([true], TWO, X, y, RANGES, _exactly(law), incumbent=true, mode="verify", measurements=0).verdict == "not confirmed"


def test_no_more_readings_are_asked_than_allowed_and_the_same_table_gives_the_same_rows() -> None:
    law, X, y, true, wrong = _saturating()
    for allowed in (0, 1, 2, 3):
        calls: list[np.ndarray] = []

        def measure(row: np.ndarray, calls: list[np.ndarray] = calls) -> float | None:
            calls.append(row)
            return _exactly(law)(row)

        out = cb.decide([true, wrong], TWO, X, y, RANGES, measure, incumbent=true, mode="choose", measurements=allowed)
        assert len(calls) == len(out.asked) <= allowed
    first = cb.decide([true, wrong], TWO, X, y, RANGES, _exactly(law), mode="choose", seed=5)
    again = cb.decide([true, wrong], TWO, X, y, RANGES, _exactly(law), mode="choose", seed=5)
    assert first.as_dict() == again.as_dict()


def test_a_reading_refutes_a_formula_that_says_there_is_no_value_and_no_reading_bears_it_out() -> None:
    def law(X: np.ndarray) -> np.ndarray:
        return 2 * np.sqrt(X[:, 0] - 0.8) + 1

    X, y = _table(law, 0.01, inputs=1)
    record = _record("2.0*sqrt(x0 - 0.8) + 1.0", X, y, ["x0"])

    def valued_everywhere(row: np.ndarray) -> float | None:
        return float(2 * np.sqrt(abs(row[0] - 0.8)) + 1)

    def as_the_formula_says(row: np.ndarray) -> float | None:
        return float(2 * np.sqrt(row[0] - 0.8) + 1) if row[0] >= 0.8 else None

    out = cb.decide([record], ["x0"], X, y, [(1.0, 5.0)], valued_everywhere, incumbent=record, mode="verify")
    assert out.verdict == "refuted" and [(a.why, a.row) for a in out.asked] == [("no value", (0.5,))]
    out = cb.decide([record], ["x0"], X, y, [(1.0, 5.0)], as_the_formula_says, incumbent=record, mode="verify")
    assert out.verdict == "confirmed" and [(a.why, a.reading is None) for a in out.asked] == [("no value", True), ("check", False)]


def test_no_reading_refutes_nobody_and_confirms_nobody() -> None:
    _, X, y, true, wrong = _saturating()
    out = cb.decide([true, wrong], TWO, X, y, RANGES, lambda row: None, incumbent=true, mode="verify")
    assert out.verdict == "not confirmed" and len(out.asked) == 2
    assert all(a.reading is None and a.alive_after == a.alive_before == 2 for a in out.asked)
    assert out.asked[0].row != out.asked[1].row


def test_confirmed_formulas_that_disagree_beyond_the_table_leave_choose_with_nothing() -> None:
    def law(X: np.ndarray) -> np.ndarray:
        return X[:, 0]

    X, y = _table(law, 0.05, seed=2)
    plain = _record("x0", X, y, TWO)                       # neither formula has a fitted constant: both are sharp everywhere
    tilted = _record("x0 + (x1 - 3)/16", X, y, TWO)        # within the noise of any one reading, not within the accuracy line
    out = cb.decide([plain, tilted], TWO, X, y, RANGES, _exactly(law), mode="choose")
    assert (out.verdict, out.report, out.confirmed) == ("still ambiguous", None, 2)
    assert all(a.why == "check" for a in out.asked)
    kept = cb.decide([plain, tilted], TWO, X, y, RANGES, _exactly(law), incumbent=plain, mode="verify")
    assert kept.verdict == "confirmed" and kept.report is plain


def test_a_constant_that_only_repeats_another_does_not_unpin_the_law() -> None:
    def law(X: np.ndarray) -> np.ndarray:
        return 2.0 * X[:, 0] / (X[:, 1] + 0.5)

    X, y = _table(law, 0.01, seed=1)
    record = _record("4.0*x0/(2.0*x1 + 1.0)", X, y, TWO)     # one scale shared by the numerator and the denominator
    out = cb.decide([record], TWO, X, y, RANGES, _exactly(law), incumbent=record, mode="verify")
    assert out.verdict == "confirmed" and [a.row for a in out.asked] == [(7.0, 7.0), (0.5, 0.5)]


def test_an_exact_law_on_exact_rows_is_confirmed_and_an_exact_fit_that_drifts_beyond_is_refuted() -> None:
    def law(X: np.ndarray) -> np.ndarray:
        return X[:, 0] ** 2

    X = np.column_stack([np.tile(np.arange(1.0, 6.0), 140)])           # the table has only whole numbers
    y = law(X)
    true = _record("x0**2", X, y, ["x0"])
    alike = _record("x0**2 + sin(pi*x0)/2", X, y, ["x0"])              # equal on every row of the table
    assert alike["table_error"] < 1e-12
    out = cb.decide([true, alike], ["x0"], X, y, [(1.0, 5.0)], _exactly(law), incumbent=alike, mode="verify")
    assert out.verdict == "refuted" and out.asked[0].why == "split"
    out = cb.decide([true, alike], ["x0"], X, y, [(1.0, 5.0)], _exactly(law), incumbent=alike, mode="choose")
    assert out.verdict == "confirmed" and out.report is true


def test_candidates_far_worse_on_the_table_and_unreadable_ones_are_no_contenders() -> None:
    law, X, y, true, _ = _saturating()
    poor = _record("0.5*x0", X, y, TWO)
    broken = {"law": "x0 +* x1", "size": 3, "table_error": true["table_error"]}
    unscored = {"law": "x0", "size": 1, "table_error": None}
    out = cb.decide([true, poor, broken, unscored], TWO, X, y, RANGES, _exactly(law), mode="choose")
    assert out.contenders == 1 and out.report is true
    assert cb.decide([true], TWO, X, y, RANGES, _exactly(law), incumbent=broken, mode="verify").verdict == "no contender"
    assert cb.decide([true], TWO, X, y, RANGES, _exactly(law), incumbent=None, mode="verify").verdict == "no contender"
    assert cb.decide([], TWO, X, y, RANGES, _exactly(law), mode="choose").verdict == "no contender"
    assert cb.pinned_beyond(broken, TWO, X, y, RANGES) is None
    kept = cb.decide([true], TWO, X, y, RANGES, _exactly(law), incumbent=poor, mode="verify")      # the report is always a contender
    assert kept.contenders == 2 and kept.report is None
    assert kept.verdict == "not pinned" and kept.asked == ()      # its error on the table is its own error bar: too wide


def test_the_rows_to_choose_from_cover_the_range_twice_as_wide_with_its_corners_and_consult_no_law() -> None:
    rows = cb.pool_rows(RANGES, seed=4)
    assert rows.shape == (cb.POOL_ROWS + 4, 2) and np.array_equal(rows, cb.pool_rows(RANGES, seed=4))
    assert rows.min() == 0.5 and rows.max() == 7.0
    assert {tuple(r) for r in rows[-4:]} == set(itertools.product((0.5, 7.0), repeat=2))
    beyond = cb.outside(np.array([[3.0, 3.0], [7.0, 1.0], [0.5, 6.0]]), RANGES)
    assert beyond.tolist() == [[0.0, 0.0], [0.5, 0.0], [0.125, 0.25]]
    with pytest.raises(ValueError, match="at least one input"):
        cb.pool_rows([], seed=0)


def test_what_is_asked_for_must_make_sense() -> None:
    law, X, y, true, _ = _saturating()
    with pytest.raises(ValueError, match="mode"):
        cb.decide([true], TWO, X, y, RANGES, _exactly(law), mode="guess")
    with pytest.raises(ValueError, match="one range for each name"):
        cb.decide([true], TWO, X, y, RANGES[:1], _exactly(law))
    with pytest.raises(ValueError, match="one range for each name"):
        cb.pinned_beyond(true, ["x0"], X, y, RANGES)


def _own_form(text: str, X: np.ndarray, y: np.ndarray, names: Sequence[str]) -> dict[str, Any]:
    """The law's own form with least-squares constants, as a search that found the form would hand it over."""
    expr = sp.sympify(text)
    floats = sorted(expr.atoms(sp.Float), key=str)
    params = [sp.Symbol(f"_c{i}") for i in range(len(floats))]
    f = sp.lambdify([*params, *[sp.Symbol(n) for n in names]], expr.xreplace(dict(zip(floats, params, strict=True))), "numpy")
    fit = least_squares(lambda th: np.asarray(f(*th, *X.T), dtype=float) - y, np.array([float(v) for v in floats]), method="lm")
    return _record(str(expr.xreplace({old: sp.Float(float(new), 17) for old, new in zip(floats, fit.x, strict=True)})), X, y, names)


def test_the_hybrid_learns_a_report_its_table_does_not_pin_down_and_then_tests_it() -> None:
    law = _function("2.8/(6.5 - x0)", ["x0"])                 # its pole lies past the table: the table leaves it loose
    X, y = _table(law, 0.01, seed=22, inputs=1)
    report = dict(_own_form("2.8/(6.5 - x0)", X, y, ["x0"]), counted="a label of the caller's")
    one = [(1.0, 5.0)]
    assert cb.pinned_beyond(report, ["x0"], X, y, one) is False
    assert cb.decide([report], ["x0"], X, y, one, _exactly(law), incumbent=report, mode="verify").verdict == "not pinned"
    assert cb.hybrid([report], ["x0"], X, y, one, _exactly(law), incumbent=report, learn=0).verdict == "not pinned"
    out = cb.hybrid([report], ["x0"], X, y, one, _exactly(law), incumbent=report)
    assert out.verdict == "confirmed" and out.report is not None and out.report is not report
    assert out.report["refitted_from"] == report["law"] and out.report["law"] != report["law"]
    assert set(out.report) == {"law", "size", "table_error", "refitted_from"}       # nothing of the caller's is carried over
    whys = [a.why for a in out.asked]
    assert whys[0] == "learn" and set(whys[1:]) == {"check"} and len(whys) <= cb.HYBRID_MEASUREMENTS
    assert out.asked[0].alive_before == 0 and out.asked[1].alive_before == 1         # it joins only once it is pinned


def test_the_hybrid_confirms_only_by_readings_asked_to_test_the_contender_that_leads() -> None:
    def law(X: np.ndarray) -> np.ndarray:
        return X[:, 0] ** 2

    X = np.column_stack([np.tile(np.arange(1.0, 6.0), 140)])
    y = law(X)
    true, alike = _record("x0**2", X, y, ["x0"]), _record("x0**2 + sin(pi*x0)/2", X, y, ["x0"])
    one = [(1.0, 5.0)]
    chosen = cb.decide([true, alike], ["x0"], X, y, one, _exactly(law), mode="choose", measurements=1)
    assert chosen.verdict == "confirmed" and [a.why for a in chosen.asked] == ["split"]     # choose trusts the reading that selected
    selected = cb.hybrid([true, alike], ["x0"], X, y, one, _exactly(law), measurements=1)
    assert selected.verdict == "not confirmed" and selected.report is None                 # the hybrid does not
    tested = cb.hybrid([true, alike], ["x0"], X, y, one, _exactly(law), measurements=2)
    assert tested.verdict == "confirmed" and tested.report is true and [a.why for a in tested.asked] == ["split", "check"]


def test_the_hybrid_picks_the_law_whatever_the_route_reported_and_says_nothing_while_contenders_disagree() -> None:
    law, X, y, true, wrong = _saturating()
    for report in (wrong, true, None):
        out = cb.hybrid([true, wrong], TWO, X, y, RANGES, _exactly(law), incumbent=report)
        assert out.verdict == "confirmed" and out.report is true and out.asked[0].why == "split"
        assert len(out.asked) <= cb.HYBRID_MEASUREMENTS
    assert cb.hybrid([], TWO, X, y, RANGES, _exactly(law)).verdict == "no contender"

    def line(X: np.ndarray) -> np.ndarray:
        return X[:, 0]

    X, y = _table(line, 0.05, seed=2)
    plain, tilted = _record("x0", X, y, TWO), _record("x0 + (x1 - 3)/16", X, y, TWO)
    for report in (None, plain):
        out = cb.hybrid([plain, tilted], TWO, X, y, RANGES, _exactly(line), incumbent=report)
        assert out.verdict == "still ambiguous" and out.report is None and len(out.asked) == cb.HYBRID_MEASUREMENTS
    first = cb.hybrid([plain, tilted], TWO, X, y, RANGES, _exactly(line), incumbent=plain, verify_first=True)
    assert first.verdict == "confirmed" and first.report is plain and len(first.asked) == cb.MEASUREMENTS


def test_the_thresholds_are_the_named_ones() -> None:
    from apedp_dyn.epistemic.active_disambiguation.policy import DEFAULT_DETECTABILITY_K

    assert cb.K == DEFAULT_DETECTABILITY_K and cb.MEASUREMENTS == 2 and cb.SLACK == 0.5
    assert (cb.HYBRID_MEASUREMENTS, cb.LEARN) == (4, 2)
    assert cb.MODES == ("verify", "choose")
