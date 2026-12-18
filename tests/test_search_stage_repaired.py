"""The four searches with three repairs to what they hand the path (experimental, not in force). No search runs here."""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.discovery_l2 import search_stage, search_stage_repaired, stage_in_force
from apedp_dyn.proposers import deep_pass, hard_exit
from apedp_dyn.proposers.deep_pass_budgeted import BudgetedDeepPass
from apedp_dyn.proposers.fit_guard import FitGuardProposer
from apedp_dyn.proposers.one_of_each_fit import OneOfEachFit
from apedp_dyn.proposers.portfolio import FixedFormulasProposer, PortfolioProposer
from apedp_dyn.proposers.pysr_across_sizes import PySRAcrossSizes


def test_the_first_and_third_searches_are_the_frozen_ones_and_the_other_two_are_repaired() -> None:
    repaired = search_stage_repaired.repaired_members(30.0, seed=5, hall_dir="halls")
    in_force = deep_pass.mixed_members(30.0, seed=5)
    assert len(repaired) == len(in_force) == 4
    for k in (0, 2):                         # so a law the fourth search rules out can still be found
        assert (repaired[k].func, repaired[k].args, repaired[k].keywords) == (in_force[k].func, in_force[k].args, in_force[k].keywords)
    assert repaired[1].func is BudgetedDeepPass and repaired[1].keywords == {"seconds": 30.0}        # the searches' own budget
    assert in_force[1].func is deep_pass.DeepPassProposer and not in_force[1].keywords
    assert repaired[3].func is PySRAcrossSizes
    assert repaired[3].keywords == {"budget_seconds": 30.0, "seed": 6, "hall_dir": "halls"}     # the next seed, as in force
    assert in_force[3].keywords == {"budget_seconds": 30.0, "seed": 6}
    assert pickle.dumps(repaired)                                                                    # members start in new processes


def test_the_four_are_asked_for_all_they_have_and_ten_are_handed_on_after_the_copies_are_out() -> None:
    stage, described = search_stage_repaired.repaired_search_stage(30.0, cores=4, seed=2, noise="absolute", with_memory=False)
    assert isinstance(stage, OneOfEachFit) and stage._keep == search_stage.MAX_PROPOSALS == 10 and stage._noise == "absolute"
    guard = stage._inner                     # the guard looks at all that was asked for, so what it drops costs no place
    assert isinstance(guard, FitGuardProposer)
    four = guard._inner
    assert type(four) is PortfolioProposer and four._max == search_stage_repaired.ASKED_OF_THE_SEARCHES >= 4 * 8
    assert four._timeout == 30.0 + search_stage.MEMBER_GRACE_S and four._parallel is True and len(four._members) == 4
    assert "deeper pass within the budget" in described and "copies taken out" in described and "remembered" not in described


def test_the_memory_stands_beside_the_searches_as_it_does_in_force(monkeypatch: Any) -> None:
    with_it, described = search_stage_repaired.repaired_search_stage(30.0, cores=4, with_memory=True)
    assert type(with_it).__name__ == "SideBySide" and "remembered motifs" in described
    assert isinstance(with_it._searches, OneOfEachFit) and isinstance(with_it._searches._inner, FitGuardProposer)
    assert with_it.dropped == [] and "one_of_each_fit" in with_it.last_run["searches"]     # what the memory's stage reads of it
    monkeypatch.setenv(stage_in_force.ENVIRONMENT_VARIABLE, stage_in_force.OFF)
    without, _ = search_stage_repaired.repaired_search_stage(30.0, cores=4)
    assert isinstance(without, OneOfEachFit)
    monkeypatch.delenv(stage_in_force.ENVIRONMENT_VARIABLE)
    assert type(search_stage_repaired.repaired_search_stage(30.0, cores=4)[0]).__name__ == "SideBySide"


def test_with_fewer_than_four_cores_it_is_the_stage_in_force_unchanged() -> None:
    stage, described = search_stage_repaired.repaired_search_stage(30.0, cores=2, seed=1)
    _reference, reference_described = stage_in_force.search_stage(30.0, cores=2, seed=1)
    assert described == reference_described and "PySR, 30 s" in described
    found: list[Any] = []

    def walk(node: Any) -> None:
        found.append(type(node).__name__)
        for name in ("_inner", "_searches", "_generator"):
            if hasattr(node, name):
                walk(getattr(node, name))

    walk(stage)
    assert "OneOfEachFit" not in found and "PySRAcrossSizes" not in found       # the new search is never the only one


def test_a_caller_may_hand_in_search_processes_that_cannot_hang() -> None:
    """The module makes no such choice itself; the product's reading makes it for the stage in force, and a run may make it here."""
    stage, _ = search_stage_repaired.repaired_search_stage(30.0, cores=4, with_memory=False, portfolio=hard_exit.BoundedPortfolio,
                                                           wrap_member=hard_exit.HardExit)
    four = stage._inner._inner
    assert isinstance(four, hard_exit.BoundedPortfolio) and all(isinstance(m, hard_exit.HardExit) for m in four._members)
    assert [m._factory.func for m in four._members] == [m.func for m in search_stage_repaired.repaired_members(30.0)]


def test_what_the_guard_drops_and_the_copies_cost_no_place_among_the_ten() -> None:
    """In force the ten are cut first and the guard drops from among them; here the cut comes last."""
    rng = np.random.default_rng(0)
    x0, x1 = rng.uniform(1.0, 5.0, 300), rng.uniform(1.0, 5.0, 300)
    frame = pd.DataFrame({"x0": x0, "x1": x1, "__target__": 2.0 * x0 * np.exp(-0.5 * x1) * (1 + 0.01 * rng.standard_normal(300))})
    distinct = ["x0", "x1", "x0*x1", "x0 + x1", "x0/x1", "x0**2", "x1**2", "exp(x0)", "exp(-x1)", "x0*exp(-0.5*x1)", "sqrt(x0)", "sqrt(x1)"]
    handed_in = ["log(x0 - 100.0)", distinct[0], "1.0001*x0", "log(x1 - 100.0)", *distinct[1:]]      # two unfittable, one copy
    asked: dict[str, Any] = {}

    def four(members: Any, **options: Any) -> FixedFormulasProposer:
        asked.update(options, members=len(members))
        return FixedFormulasProposer(handed_in)

    stage, _ = search_stage_repaired.repaired_search_stage(30.0, cores=4, with_memory=False, portfolio=four)
    got = [p.formula for p in stage.fit_and_propose(frame, target_col="__target__")]
    assert got == distinct[:10]                                                    # ten, though two were dropped and one was a copy
    assert asked == {"members": 4, "max_proposals": search_stage_repaired.ASKED_OF_THE_SEARCHES, "parallel": True,
                     "timeout": 30.0 + search_stage.MEMBER_GRACE_S}
    assert [formula for formula, _why in stage.dropped] == ["log(x0 - 100.0)", "log(x1 - 100.0)"]
    report = stage.last_run["one_of_each_fit"]
    assert report["proposed"] == len(handed_in) - 2 and report["handed_on"] == 10 and len(report["copies"]) == 1
    assert stage.last_run["fit_guard_dropped"] == 2
    # the stage in force, given the same sixteen, cuts to ten first: the guard then leaves eight
    in_force = FitGuardProposer(FixedFormulasProposer(handed_in[: search_stage.MAX_PROPOSALS]))
    assert len(in_force.fit_and_propose(frame, target_col="__target__")) == 8
