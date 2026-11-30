"""A proposal that would end the path's reading is dropped before the path sees it (experimental, not in force)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.discovery_l2 import contrast_resolution as cr
from apedp_dyn.discovery_l2 import main_search
from apedp_dyn.proposers import path_fit_screen as screen
from apedp_dyn.proposers.fit_guard import fit_problem
from apedp_dyn.proposers.portfolio import FixedFormulasProposer

RNG = np.random.default_rng(0)
NAMES = ["x0", "x1"]
X = RNG.uniform(1.0, 5.0, (300, 2))
Y = 3.0 * X[:, 0] * np.exp(-0.5 * X[:, 1]) * (1 + 0.01 * RNG.standard_normal(300))
FRAME = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "__target__": Y})


def test_only_what_the_path_would_not_survive_is_a_problem() -> None:
    problem = screen.path_problem
    assert problem("3.1*x0*exp(-0.48*x1)", NAMES, X, Y, "relative") == ""
    assert problem("log(x0 - 5.0)", NAMES, X, Y, "relative") == "its fit raises LinAlgError"       # not a number on any of these rows
    assert problem("sqrt(x0 - 6.0) + x1", NAMES, X, Y, "absolute") == "its fit raises LinAlgError"
    # what the path passes over by itself is left to the path: text it cannot parse, a constant, a formula in unknown names
    for text in ("x0 +", "7.0", "x0*zz"):
        assert problem(text, NAMES, X, Y, "relative") == ""
    # an error the path does not catch while it reads a proposal ends the reading as surely as a fit that raises
    assert problem("x0.foo", NAMES, X, Y, "relative") == "reading it raises AttributeError"


def test_each_problem_is_one_the_path_s_own_steps_have() -> None:
    """The screen says a fit raises exactly where the path's fitting function does, called as the path calls it."""
    for text in ("log(x0 - 5.0)", "sqrt(x0 - 6.0) + x1"):
        parsed = main_search.polish(sp.sympify(text, locals={n: sp.Symbol(n) for n in NAMES}), NAMES, X, Y)
        with pytest.raises(np.linalg.LinAlgError), np.errstate(all="ignore"):
            cr.fitted_candidate(parsed, NAMES, X, Y, "relative")
    with pytest.raises(AttributeError):                          # and main_search.discover catches three kinds of error, not this one
        sp.sympify("x0.foo", locals={n: sp.Symbol(n) for n in NAMES})
    assert not issubclass(AttributeError, screen.CAUGHT_BY_THE_PATH)


def test_the_constants_are_refitted_before_the_fit_as_in_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A proposal that can be fitted as proposed and not after its constants were refitted is the case the earlier guard missed."""
    assert fit_problem("2.0*x0 + x1", NAMES, X, Y) == ""                                 # as proposed it is fine
    undefined = sp.sympify("log(x0 - 5.0)", locals={n: sp.Symbol(n) for n in NAMES})
    monkeypatch.setattr(screen.main_search, "polish", lambda expr, names, X_, y: undefined if "2.0" in str(expr) else expr)
    assert screen.path_problem("2.0*x0 + x1", NAMES, X, Y, "relative") == "its fit raises LinAlgError"
    assert screen.path_problem("x0 + x1", NAMES, X, Y, "relative") == ""


def test_the_noise_model_is_the_route_s() -> None:
    """A term that vanishes on some rows of a large target overflows the weights of relative noise, and not of absolute."""
    grid = np.column_stack([RNG.integers(1, 6, 300).astype(float), RNG.uniform(1.0, 5.0, 300)])
    large = 1e9 * (grid[:, 1] * np.log(grid[:, 0]) + 0.5)
    assert screen.path_problem("x1*log(x0)", NAMES, grid, large, "relative") == "its fit raises LinAlgError"
    assert screen.path_problem("x1*log(x0)", NAMES, grid, large, "absolute") == ""
    assert screen.path_problem("x1*log(x0)", NAMES, grid, large / 1e9, "relative") == ""       # the same table in other units


def test_the_stage_s_other_proposals_pass_through_unchanged_and_in_order() -> None:
    texts = ["3.1*x0*exp(-0.48*x1)", "log(x0 - 5.0)", "7.0", "x0*x1", "sqrt(x0 - 6.0) + x1", "x0 + x1"]
    inner = FixedFormulasProposer(texts)
    guarded = screen.PathFitScreen(inner, noise="relative")
    kept = guarded.fit_and_propose(FRAME, target_col="__target__", guesses=["x0"])
    assert [p.formula for p in kept] == ["3.1*x0*exp(-0.48*x1)", "7.0", "x0*x1", "x0 + x1"]
    assert all(p.proposer_id == "fixed_formulas" for p in kept)
    assert guarded.dropped == [("log(x0 - 5.0)", "its fit raises LinAlgError"), ("sqrt(x0 - 6.0) + x1", "its fit raises LinAlgError")]
    report = guarded.report()
    assert report["proposed"] == 6 and [d["formula"] for d in report["dropped"]] == ["log(x0 - 5.0)", "sqrt(x0 - 6.0) + x1"]
    assert guarded.proposer_id == "fixed_formulas" and guarded.failures == []
    assert guarded.last_run["path_fit_screen"] == report
    again = guarded.fit_and_propose(FRAME, target_col="__target__")           # each call starts its own count
    assert len(again) == 4 and guarded.report()["proposed"] == 6 and len(guarded.dropped) == 2


def test_the_wrapped_stage_s_own_record_is_handed_on() -> None:
    stage = FixedFormulasProposer(["x0"])
    stage.failures = ["member 2: TimeoutError"]          # type: ignore[attr-defined]
    stage.last_run = {"seconds": 12.5}                   # type: ignore[attr-defined]
    guarded = screen.PathFitScreen(stage)
    guarded.fit_and_propose(FRAME, target_col="__target__")
    assert guarded.failures == ["member 2: TimeoutError"] and guarded.last_run["seconds"] == 12.5
    assert guarded.last_run["path_fit_screen"]["proposed"] == 1


def test_a_stage_that_fails_fails_as_it_did() -> None:
    """The screen catches nothing of the stage's own: the composed stage around it records a member's failure."""
    with pytest.raises(RuntimeError, match="no Julia"):
        screen.PathFitScreen(FixedFormulasProposer(["x0"], fail="no Julia")).fit_and_propose(FRAME, target_col="__target__")


def test_proposals_the_allowlist_parser_would_refuse_are_counted_and_kept() -> None:
    """The frozen path reads a proposal with sympify. How often the allowlist parser would refuse one is counted here, no more."""
    assert screen.refused_by_the_allowlist("x0*exp(-x1)", NAMES) is False
    assert screen.refused_by_the_allowlist("x0.real", NAMES) is True
    assert screen.refused_by_the_allowlist("Float(1, 500)*x0", NAMES) is True

    class Texts(FixedFormulasProposer):
        def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Any = None, **kwargs: Any) -> Any:
            return [type("P", (), {"formula": text, "proposer_id": "texts"})() for text in self._formulas]

    guarded = screen.PathFitScreen(Texts(["x0*exp(-x1)", "Float(1, 30)*x0", "x0 + x1"]))
    kept = guarded.fit_and_propose(FRAME, target_col="__target__")
    assert len(kept) == 3 and guarded.report()["outside_the_allowlist"] == 1 and guarded.dropped == []
