"""A reported law that is not the law's own form, tried on rows from a range twice as wide (owner's decision, 2026-11-29)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from apedp_dyn.conf import discovery_checks, discovery_checks_additions
from apedp_dyn.discovery_l2 import report_share, wider_rows

ROOT = Path(__file__).resolve().parents[1]


def _one(function):
    """A law of one input from a function of its column."""
    return lambda X: function(X[:, 0])


def _fitted_polynomial(function, low: float, high: float, degree: int):
    xs = np.random.default_rng(1).uniform(low, high, 400)
    coefficients = np.polyfit(xs, function(xs), degree)
    return lambda X: np.polyval(coefficients, X[:, 0])


def _inside(reported, truth, low: float, high: float) -> float:
    X = np.column_stack([np.random.default_rng(2).uniform(low, high, 2000)])
    value = wider_rows.r_squared(truth(X), reported(X))
    assert value is not None
    return value


@pytest.fixture(scope="module")
def audit():
    name = "check_recoveries_out_of_range"
    if name in sys.modules:
        return sys.modules[name]
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_the_wider_range_is_twice_as_wide_and_stays_on_its_side_of_zero() -> None:
    assert wider_rows.wide_range(1.0, 5.0) == (0.5, 7.0)              # 1 - 2 would cross zero: half the lower end
    assert wider_rows.wide_range(-5.0, -1.0) == (-7.0, -0.5)
    assert wider_rows.wide_range(-1.0, 1.0) == (-2.0, 2.0)            # a range across zero simply doubles
    assert wider_rows.wide_range(10.0, 12.0) == (9.0, 13.0)
    low, high = wider_rows.wide_range(10.0, 12.0)
    assert high - low == pytest.approx(2 * (12.0 - 10.0))
    with pytest.raises(ValueError, match="not a range"):
        wider_rows.wide_range(2.0, 2.0)


def test_the_rows_are_the_audit_s_of_the_recorded_recoveries(audit) -> None:
    """The measure named on 29 November is the one of audit M-23, number for number."""
    assert wider_rows.DRAWS == audit.DRAWS
    assert discovery_checks_additions.WIDER_ROWS_WIDEN == audit.WIDEN
    assert discovery_checks_additions.WIDER_ROWS_CAP == audit.CAP
    assert discovery_checks_additions.WIDER_ROWS_MIN == audit.MIN_ROWS
    for low, high in ((1.0, 5.0), (-5.0, -1.0), (-1.0, 1.0), (0.1, 10.0), (-3.0, 0.0), (0.0, 4.0)):
        assert wider_rows.wide_range(low, high) == audit.wide_range(low, high)


def test_an_approximation_accurate_on_its_own_range_is_wrong_beyond_it() -> None:
    """What got an exponential reported as an algebraic law on 28 November."""
    truth = _one(lambda x: np.exp(-x))
    for low, high, degree in ((1.0, 2.0, 2), (1.0, 3.0, 3)):
        approximation = _fitted_polynomial(lambda x: np.exp(-x), low, high, degree)
        assert _inside(approximation, truth, low, high) >= discovery_checks.DISCOVERY_ACCURACY_R2     # not wrong by the old line
        wider = wider_rows.beyond(approximation, truth, [(low, high)], seed=5)
        assert wider["testable"] and wider["rows"] == wider_rows.DRAWS
        assert wider["r2"] < discovery_checks.DISCOVERY_ACCURACY_R2 and wider["accurate"] is False
        assert wider_rows.counted_as(the_law=False, accurate=True, wider=wider) == wider_rows.WRONG
    saturating = _one(lambda x: x / (1.0 + x))
    cubic = _fitted_polynomial(lambda x: x / (1.0 + x), 1.0, 5.0, 3)
    assert _inside(cubic, saturating, 1.0, 5.0) >= 0.999 and wider_rows.beyond(cubic, saturating, [(1.0, 5.0)], seed=5)["r2"] < 0.95


def test_the_law_in_another_form_holds_beyond_its_table_and_is_still_not_called_the_law() -> None:
    truth = _one(lambda x: np.sin(x) ** 2)
    same_everywhere = _one(lambda x: 1.0 - np.cos(x) ** 2)
    wider = wider_rows.beyond(same_everywhere, truth, [(0.5, 2.5)], seed=3)
    assert wider["accurate"] is True and wider["r2"] == pytest.approx(1.0)
    # whether it is the law is the plan's test of form, handed in; this module does not decide it
    assert wider_rows.counted_as(the_law=False, accurate=True, wider=wider) == wider_rows.ACCURATE_BEYOND
    assert wider_rows.counted_as(the_law=True, accurate=True, wider=wider) == wider_rows.THE_LAW


def test_rows_next_to_a_pole_are_left_out_and_too_few_rows_decide_nothing() -> None:
    pole = _one(lambda x: 1.0 / (x - 3.2))                       # the wider range of [1, 3] is [0.5, 4] and holds the pole
    rows = wider_rows.wide_rows([(1.0, 3.0)], pole, seed=1)
    inside_largest = 1.0 / (3.2 - 3.0)
    assert 0 < len(rows) < wider_rows.DRAWS
    assert np.all(np.abs(pole(rows)) <= discovery_checks_additions.WIDER_ROWS_CAP * inside_largest * 1.001)
    assert wider_rows.beyond(pole, pole, [(1.0, 3.0)], seed=1)["accurate"] is True
    rarely = _one(lambda x: np.sqrt(np.sin(40.0 * x) - 0.97))    # real on a few rows in a hundred
    few = wider_rows.beyond(rarely, rarely, [(1.0, 2.0)], seed=1)
    assert few["rows"] < discovery_checks_additions.WIDER_ROWS_MIN and few["testable"] is False
    assert few["r2"] is None and few["accurate"] is None
    assert wider_rows.counted_as(the_law=False, accurate=True, wider=few) == wider_rows.NOT_TESTABLE_BEYOND
    assert wider_rows.counted_as(the_law=False, accurate=True, wider=None) == wider_rows.NOT_TESTABLE_BEYOND


def test_a_reported_law_that_is_not_defined_where_the_true_law_is_does_not_hold_there() -> None:
    truth = _one(lambda x: x ** 2)
    reported = _one(lambda x: x ** 2 + 0.0 * np.log(x - 0.9))     # equal on [1, 2]; not a number below 0.9
    assert _inside(reported, truth, 1.0, 2.0) == pytest.approx(1.0)
    wider = wider_rows.beyond(reported, truth, [(1.0, 2.0)], seed=4)
    assert wider["testable"] and wider["r2"] is None and wider["accurate"] is False
    assert wider_rows.counted_as(the_law=False, accurate=True, wider=wider) == wider_rows.WRONG


def test_values_that_are_not_real_numbers_are_no_values() -> None:
    X = np.array([[-1.0], [4.0]])
    assert np.isnan(wider_rows.real_values(lambda rows: np.sqrt(rows[:, 0].astype(complex)), X)[0])
    assert wider_rows.real_values(lambda rows: np.sqrt(rows[:, 0].astype(complex)), X)[1] == 2.0
    assert np.all(np.isnan(wider_rows.real_values(lambda rows: np.ones(5), X)))              # the wrong shape
    assert np.all(np.isnan(wider_rows.real_values(lambda rows: 1 / 0, X)))                   # a law that cannot be worked out
    assert list(wider_rows.real_values(lambda rows: 7.0, X)) == [7.0, 7.0]                   # a constant fills its rows
    assert wider_rows.r_squared(np.array([1.0, 2.0, 3.0]), np.array([1.0, np.inf, 3.0])) is None
    assert wider_rows.r_squared(np.array([2.0, 2.0]), np.array([2.0, 2.0])) is None          # a truth that does not vary


def test_several_inputs_and_the_seed() -> None:
    truth = lambda X: X[:, 0] * np.exp(-X[:, 1])
    ranges = [(1.0, 5.0), (-2.0, -1.0)]
    rows = wider_rows.wide_rows(ranges, truth, seed=9)
    assert rows.shape[1] == 2 and len(rows) <= wider_rows.DRAWS
    assert rows[:, 0].min() >= 0.5 and rows[:, 0].max() <= 7.0 and rows[:, 1].min() >= -2.5 and rows[:, 1].max() <= -0.5
    assert np.array_equal(rows, wider_rows.wide_rows(ranges, truth, seed=9))
    assert not np.array_equal(rows, wider_rows.wide_rows(ranges, truth, seed=10))
    assert wider_rows.beyond(truth, truth, ranges, seed=9)["accurate"] is True
    with pytest.raises(ValueError, match="at least one input"):
        wider_rows.wide_rows([], truth, seed=1)


def test_how_one_report_is_counted() -> None:
    holds, fails, untestable = {"testable": True, "accurate": True}, {"testable": True, "accurate": False}, {"testable": False, "accurate": None}
    count = wider_rows.counted_as
    assert count(the_law=True, accurate=True, wider=fails) == wider_rows.THE_LAW            # the plan's test of form comes first
    assert count(the_law=False, accurate=False, wider=holds) == wider_rows.WRONG             # the old line still decides
    assert count(the_law=False, accurate=True, wider=holds) == wider_rows.ACCURATE_BEYOND
    assert count(the_law=False, accurate=True, wider=fails) == wider_rows.WRONG              # the new part
    assert count(the_law=False, accurate=True, wider=untestable) == wider_rows.NOT_TESTABLE_BEYOND


def test_the_share_of_wrong_reports_uses_the_wider_meaning_of_wrong() -> None:
    kinds = [wider_rows.THE_LAW] * 40 + [wider_rows.ACCURATE_BEYOND] * 5 + [wider_rows.NOT_TESTABLE_BEYOND] + [wider_rows.WRONG] * 0
    held = wider_rows.tally(kinds)
    assert held["reported"] == 46 and held[wider_rows.THE_LAW] == 40 and held[wider_rows.WRONG] == 0
    assert held["share_of_wrong"] == report_share.verdict(0, 46) and held["share_of_wrong"]["verdict"] == report_share.HELD
    # five accurate reports that are not the law, wrong beyond their tables: by the old line 0 of 46, by this one 5 of 46
    missed = wider_rows.tally([wider_rows.THE_LAW] * 41 + [wider_rows.WRONG] * 5)
    assert missed["share_of_wrong"]["verdict"] == report_share.MISSED
    assert wider_rows.tally([])["share_of_wrong"]["verdict"] == report_share.NOT_SHOWN
    with pytest.raises(ValueError, match="not a kind of report"):
        wider_rows.tally(["accurate"])
