"""The deeper first pass with a time budget (experimental, not in force)."""
from __future__ import annotations

import pickle
from functools import partial

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.proposers import deep_pass_budgeted as budgeted
from apedp_dyn.proposers.deep_pass import DEPTHS, DeepPassProposer

RNG = np.random.default_rng(7)
A = RNG.uniform(0.5, 2.5, 200)
B = RNG.uniform(0.5, 2.5, 200)


def _same(formula: str, truth: sp.Expr, names: list[str]) -> bool:
    symbols = {n: sp.Symbol(n) for n in names}
    points = RNG.uniform(0.6, 2.4, (40, len(names)))
    found = np.asarray(sp.lambdify(list(symbols.values()), sp.sympify(formula, locals=symbols), "numpy")(*points.T), dtype=float)
    wanted = np.asarray(sp.lambdify(list(symbols.values()), truth, "numpy")(*points.T), dtype=float)
    return bool(np.allclose(found, wanted, rtol=1e-6, atol=1e-9))


def _same_shape(formula: str) -> bool:
    """The law's own form, whatever its two fitted constants."""
    points = RNG.uniform(0.6, 2.4, (40, 2))
    values = np.asarray(sp.lambdify(list(sp.symbols("a b")), sp.sympify(formula), "numpy")(*points.T), dtype=float)
    return bool(abs(np.corrcoef(values, np.sqrt(points[:, 0] ** 2 + points[:, 1]))[0, 1]) > 0.999999)


def test_the_first_pass_s_own_depth_is_the_route_s() -> None:
    assert budgeted.first_pass_depth(1) == budgeted.first_pass_depth(5) == 6 and budgeted.first_pass_depth(6) == 5
    assert (budgeted.PATIENCE, budgeted.FLOOR) == (3.0, 300)                    # confirmed_stop.search_confirmed's defaults


def test_within_its_budget_it_finds_what_the_unbudgeted_pass_finds(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the first pass taken to reach four nodes, a law of five is the deeper pass's to find, with a budget or without."""
    a, b = sp.symbols("a b")
    truth = 3.0 * sp.sqrt(a * a + b) + 1.0
    frame = pd.DataFrame({"a": A, "b": B, "target": 3.0 * np.sqrt(A * A + B) + 1.0})
    monkeypatch.setattr(budgeted, "first_pass_depth", lambda inputs: 4)
    proposer = budgeted.BudgetedDeepPass(seconds=60.0, depths={2: 5})
    found = proposer.fit_and_propose(frame)
    unbudgeted = DeepPassProposer(depths={2: 5}).fit_and_propose(frame)
    assert len(found) == 1 and _same(found[0].formula, truth, ["a", "b"]) and _same(unbudgeted[0].formula, truth, ["a", "b"])
    assert found[0].proposer_id == "deep_pass_budgeted"
    run = proposer.last_run
    assert run["ran"] and run["found"] and not run["out_of_time"] and run["depth"] == 5 and run["variables"] == 2
    assert 0 < run["fitted"] <= run["beyond_the_first_pass"] and run["budget_seconds"] == 60.0
    # without noise the residuals are rounding error, and whether the check passes them depends on the NumPy in use
    # (audit M-50): either way the law is found the first time round
    assert isinstance(run["clean_residuals"], bool)
    noisy = frame.assign(target=frame["target"] * (1 + 0.01 * RNG.standard_normal(200)))
    again = budgeted.BudgetedDeepPass(seconds=60.0, depths={2: 5})
    assert _same_shape(again.fit_and_propose(noisy)[0].formula) and again.last_run["clean_residuals"] is True


def test_it_passes_over_what_the_first_pass_already_fits() -> None:
    """A law the route's own first pass reaches is not this member's to propose: its seconds go to the deeper expressions."""
    frame = pd.DataFrame({"a": A, "b": B, "target": 3.0 * np.sqrt(A * A + B) + 1.0})       # five nodes: inside the first pass
    proposer = budgeted.BudgetedDeepPass(seconds=60.0, depths={2: 6})
    assert proposer.fit_and_propose(frame) == []                                 # depth 6 holds nothing beyond the first pass
    assert proposer.last_run["beyond_the_first_pass"] == 0 and proposer.last_run["fitted"] == 0 and not proposer.last_run["found"]


def test_when_its_seconds_are_spent_it_stops_and_says_how_far_it_got(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = pd.DataFrame({"a": A, "b": B, "target": np.sin(A * B) + np.cos(A) * B})          # nothing short fits this
    monkeypatch.setattr(budgeted, "first_pass_depth", lambda inputs: 3)
    monkeypatch.setattr(budgeted, "CLOCK_EVERY", 16)
    proposer = budgeted.BudgetedDeepPass(seconds=0.0, depths={2: 5})
    proposals = proposer.fit_and_propose(frame)
    run = proposer.last_run
    assert run["out_of_time"] is True and run["fitted"] < 16 < run["beyond_the_first_pass"]
    assert len(proposals) == (1 if run["found"] else 0)                   # the best of the few it reached, or nothing
    whole = budgeted.BudgetedDeepPass(seconds=600.0, depths={2: 5})
    whole.fit_and_propose(frame)
    assert whole.last_run["out_of_time"] is False and whole.last_run["fitted"] > run["fitted"]


def test_with_no_expression_of_clean_residuals_it_proposes_its_best_without_searching_a_second_time(
        monkeypatch: pytest.MonkeyPatch) -> None:
    curved = pd.DataFrame({"a": A, "b": B, "target": np.sin(A * B) + np.cos(A) * B})       # no expression of four nodes is this law
    monkeypatch.setattr(budgeted, "first_pass_depth", lambda inputs: 3)
    called: list[int] = []
    monkeypatch.setattr(budgeted.es, "search", lambda *a, **k: called.append(1))
    proposer = budgeted.BudgetedDeepPass(seconds=600.0, depths={2: 4})
    proposals = proposer.fit_and_propose(curved)
    run = proposer.last_run
    assert not called and run["fitted"] == run["beyond_the_first_pass"] > 0
    assert len(proposals) == 1 and run["found"] is True and run["clean_residuals"] is False


def test_no_depth_no_pass_and_it_can_be_a_member_of_the_four() -> None:
    frame = pd.DataFrame(dict.fromkeys("abcd", A) | {"target": A})
    proposer = budgeted.BudgetedDeepPass(seconds=1.0)
    assert proposer.fit_and_propose(frame) == [] and proposer.last_run["ran"] is False
    assert proposer._depths == dict(DEPTHS)
    member = partial(budgeted.BudgetedDeepPass, seconds=30.0)
    assert pickle.dumps(member) and member().proposer_id == "deep_pass_budgeted"       # the portfolio starts members in new processes
    named = budgeted.BudgetedDeepPass(seconds=5.0, depths={1: 2}, target_col="y").fit_and_propose(pd.DataFrame({"a": A, "y": 2 * A}))
    assert named == []                                                           # the caller's name for the target is read
