"""The value-once search of the search-recall ledger (idea S5): values kept once, laws found, cancellation refused."""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from apedp_dyn.recursion import value_once_search as v


def test_a_value_is_kept_once_up_to_scale_and_offset_and_the_shorter_formula_wins() -> None:
    x = np.linspace(1.0, 5.0, 50)
    bank = v._Bank(len(x))
    s = sp.Symbol("x0")
    bank.add(2 * s + 1, 2 * x + 1, 3)
    bank.add(s, x, 0)
    bank.add(-s, -x, 1)
    assert len(bank.exprs) == 1 and bank.exprs[0] == s


def test_a_product_is_built_only_when_a_model_uses_it() -> None:
    x = np.linspace(1.0, 5.0, 50)
    bank = v._Bank(len(x))
    s = sp.Symbol("x0")
    bank.add(s, x, 0)
    bank.add(sp.exp(-s), np.exp(-x), 2)
    bank.add((0, 1), x * np.exp(-x), 3)
    assert bank.exprs[2] == (0, 1) and bank.formula(2) == s * sp.exp(-s)


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"COMPOSED": 6, "TRIPLED": 3, "PAIRED": 80, "BEAM": 16, "REFINED": 5, "TERMS": 2}.items():
        monkeypatch.setattr(v, name, value)


def test_it_finds_a_two_piece_law_off_the_grid(small: None) -> None:
    rng = np.random.default_rng(3)
    X = rng.uniform(1.0, 5.0, (200, 1))
    y = 1.7 * np.exp(-0.63 * X[:, 0]) + 0.4 * np.sin(2.2 * X[:, 0])
    best = v.search(X, y, ["x0"])["candidates"][0]
    fresh = np.linspace(0.5, 7.0, 300)
    law = sp.lambdify([sp.Symbol("x0")], sp.sympify(best["law"]), "numpy")(fresh)
    truth = 1.7 * np.exp(-0.63 * fresh) + 0.4 * np.sin(2.2 * fresh)
    assert float(np.max(np.abs(law - truth))) < 1e-3 and best["size"] <= 16, best


def test_a_model_whose_terms_cancel_each_other_is_dropped() -> None:
    x = np.linspace(1.0, 5.0, 100)
    s = sp.Symbol("x0")
    assert v._refined([s, s + sp.Float(0.001) * s ** 2], ["x0"], x[:, None], x ** 2) is None


def test_a_shorter_formula_has_the_shorter_description_at_equal_error() -> None:
    assert v.description_bits(0.01, 5, 700) < v.description_bits(0.01, 9, 700)
    assert v.description_bits(0.0, 5, 700) == v.description_bits(v.ERROR_FLOOR, 5, 700)


def test_without_tanh_no_piece_uses_it() -> None:
    X = np.linspace(1.0, 5.0, 60)[:, None]
    bank = v._Bank(60)
    v._leaves(bank, X, ["x0"], v.IN_FORCE_FUNCTIONS)
    assert bank.exprs and not any(e.has(sp.tanh) for e in bank.exprs if not isinstance(e, tuple))

def test_zero_cpu_budget_returns_no_candidates_and_marks_exhaustion():
    X = np.linspace(-1.0, 1.0, 80)[:, None]
    result = v.search(X, X[:, 0] ** 2, ["x0"], max_seconds=0.0)
    assert result["candidates"] == []
    assert result["budget_exhausted"] is True
    assert result["seconds"] >= 0.0


def test_invalid_cpu_budget_is_rejected():
    X = np.linspace(-1.0, 1.0, 80)[:, None]
    with pytest.raises(ValueError, match="max_seconds"):
        v.search(X, X[:, 0] ** 2, ["x0"], max_seconds=-1.0)

