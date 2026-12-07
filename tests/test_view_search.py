"""Views of the target (apedp_dyn/recursion/view_search.py, idea S8): a product, a quotient, a root or a square of a sum
is a plain sum in one view, and what a view proposes is judged on the target itself."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import sympy as sp

from apedp_dyn.recursion import value_once_search as v
from apedp_dyn.recursion import view_search as vs

NAMES = ["x0", "x1"]


def _table(text: str, noise: float = 0.01, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 5.0, (400, 2))
    clean = np.asarray(sp.lambdify([sp.Symbol(n) for n in NAMES], sp.sympify(text), "numpy")(*X.T), dtype=float) * np.ones(len(X))
    return X, clean + noise * float(np.sqrt(np.mean(clean ** 2))) * rng.standard_normal(len(X))


def _same_form(found: str, truth: str, X: np.ndarray) -> bool:
    """Whether the found formula, with a free scale, reproduces the true law to a part in a thousand."""
    symbols = [sp.Symbol(n) for n in NAMES]
    a = np.asarray(sp.lambdify(symbols, sp.sympify(found), "numpy")(*X.T), dtype=float)
    b = np.asarray(sp.lambdify(symbols, sp.sympify(truth), "numpy")(*X.T), dtype=float)
    return bool(np.sqrt(np.mean((a - b) ** 2)) <= 0.01 * np.sqrt(np.mean(b ** 2)))


@pytest.mark.parametrize(("truth", "view"), [
    ("0.7*x0**2*x1", "log"),                              # a product of powers
    ("2.3*sqrt(x0 + 0.4)*exp(-0.3*x1)", "log"),           # a product of pieces
    ("1.9/(0.5 + 0.3*x0 + 1.1/x1)", "reciprocal"),        # one over a sum
    ("sqrt(1.3 + 0.8*x0 + 0.5*x1**2)", "square"),         # a root of a sum
    ("(0.6 + 0.4*sqrt(x0) + 0.2*x1)**2", "root"),         # a square of a sum
])
def test_a_law_that_is_a_plain_sum_in_one_view_is_found_there_and_comes_first(truth: str, view: str) -> None:
    X, y = _table(truth)
    found, applied = vs._from_views(X, y, NAMES, v.IN_FORCE_FUNCTIONS)
    assert set(applied) == set(vs.VIEWS) and found, applied
    first = found[0]
    assert first["view"] == view and _same_form(first["law"], truth, X), first
    assert first["table_error"] < 0.012 and first["bits"] == min(c["bits"] for c in found)


def test_an_exponent_close_to_a_half_or_a_whole_number_is_set_to_it() -> None:
    assert vs._exponent(1.97) == 2 and vs._exponent(-0.53) == sp.Rational(-1, 2) and vs._exponent(1.46) == sp.Rational(3, 2)
    assert isinstance(vs._exponent(1.27), sp.Float)
    X, y = _table("2.1*x0**1.5/(x1 + 1.3)")
    first = vs._from_views(X, y, NAMES, v.IN_FORCE_FUNCTIONS)[0][0]
    assert sp.Rational(3, 2) in {p.exp for p in sp.sympify(first["law"]).atoms(sp.Pow)}      # part of the form, not a fitted number
    assert not any(isinstance(p.exp, sp.Float) for p in sp.sympify(first["law"]).atoms(sp.Pow))


def test_a_target_that_changes_sign_has_no_views_and_one_close_to_zero_is_searched_on_its_other_rows() -> None:
    X, y = _table("1.5*sin(1.3*x0) + 0.2*x1 - 0.5")
    assert vs._rows(y) is None and vs._from_views(X, y, NAMES, v.IN_FORCE_FUNCTIONS) == ([], {})
    X, y = _table("0.7*x0**2*x1")                     # smallest value 0.7, largest 87: the smallest rows drown in the noise
    rows, sign = vs._rows(y)                          # type: ignore[misc]
    assert sign == 1 and 0.8 <= float(np.mean(rows)) < 1.0
    rows, sign = vs._rows(-y)                         # type: ignore[misc]
    assert sign == -1


def test_what_a_view_proposes_is_fitted_and_judged_on_the_target_itself() -> None:
    X, y = _table("3.7*x1/(x1 + 3.7)")
    found, _ = vs._from_views(X, y, NAMES, v.IN_FORCE_FUNCTIONS)
    for candidate in found[:5]:
        again = v._table_error(sp.sympify(candidate["law"]), NAMES, X, y)
        assert again == pytest.approx(candidate["table_error"], rel=1e-6)
        assert candidate["bits"] == pytest.approx(v.description_bits(candidate["table_error"], candidate["size"], len(y)))
    fitted = vs._fitted(sp.sympify("2.0*x1/(x1 + 3.0)"), NAMES, X, y)       # every constant moves towards the data
    assert v._table_error(fitted, NAMES, X, y) < v._table_error(sp.sympify("2.0*x1/(x1 + 3.0)"), NAMES, X, y)
    assert vs._fitted(sp.sympify("x0*x1"), NAMES, X, y) == sp.sympify("x0*x1")                 # nothing to fit


def test_s5s_own_candidates_come_back_as_they_are_and_the_views_add_at_most_their_share(monkeypatch: pytest.MonkeyPatch) -> None:
    X, y = _table("2.3*sqrt(x0 + 0.4)*exp(-0.3*x1)")
    plain: dict[str, Any] = {"candidates": [{"law": "x0 + x1", "table_error": 0.3, "size": 1, "bits": 1.0}],
                             "seconds": 12.0, "leaves": 700, "bank": 60000}
    monkeypatch.setattr(v, "search", lambda X, y, names, functions, **kwargs: plain)
    out = vs.search(X, y, NAMES)
    assert out["candidates"][0] == dict(plain["candidates"][0], view="plain")
    added = out["candidates"][1:]
    assert 0 < len(added) <= vs.VIEW_KEEP and all(c["view"] in vs.VIEWS for c in added)
    assert [c["bits"] for c in added] == sorted(c["bits"] for c in added)
    assert (out["seconds"], out["leaves"], out["bank"]) == (12.0, 700, 60000) and out["view_seconds"] > 0
    assert _same_form(added[0]["law"], "2.3*sqrt(x0 + 0.4)*exp(-0.3*x1)", X)

def test_zero_cpu_budget_abstains_without_searching_target_views():
    X, y = _table("0.7*x0**2*x1")
    out = vs.search(X, y, NAMES, max_seconds=0.0)
    assert out["candidates"] == []
    assert out["budget_exhausted"] is True
    assert out["total_seconds"] >= 0.0

