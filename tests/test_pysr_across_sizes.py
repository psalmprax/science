"""PySR as a proposer with nothing nested in its own kind and its equations handed over across sizes (experimental, not in force).

PySR itself does not run in these tests: a stand-in holds a table of equations. ``test_real_pysr_...`` runs the real
search where ``APEDP_RUN_PYSR=1`` (``.github/workflows/main-search-smoke.yml``).
"""
from __future__ import annotations

import json
import os
import sys
import types
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.proposers import pysr_across_sizes as across
from apedp_dyn.proposers import pysr_proposer as frozen

ROWS = 400
RNG = np.random.default_rng(3)
FRAME = pd.DataFrame({"a": RNG.uniform(1, 5, ROWS), "b": RNG.uniform(1, 5, ROWS)})
FRAME["target"] = FRAME["a"] * np.exp(-0.37 * FRAME["b"]) * (1 + 0.02 * RNG.standard_normal(ROWS))
#: one equation for each size, as PySR keeps them: the loss stops falling steeply at size 6, the law, and each
#: longer equation after it is closer to the rows by a fraction of a percent
HALL = [("x0", 1, 2.0), ("x0/x1", 3, 0.9), ("x0*exp(x1*-0.3)", 5, 0.02), ("x0*exp(x1*-0.37)", 6, 0.0004),
        ("x0*exp(x1*-0.37) + 0.001", 8, 0.000399), ("x0*exp(x1*-0.37) + 0.001*x1", 10, 0.000397),
        ("x0*exp(x1*-0.37) + 0.001*x1*x1", 12, 0.000396), ("x0*exp(x1*-0.37) + 0.001*sin(x1*x0)", 13, 0.000394)]


class StandIn:
    """What ``PySRRegressor`` gives the proposer: ``fit`` and a table of equations."""

    def __init__(self, hall: list[tuple[str, int, float]] = HALL, refuse_seeds: bool = False, **settings: Any) -> None:
        self.settings, self._hall, self._refuse = settings, hall, refuse_seeds
        self.fitted_with: dict[str, Any] = {}

    def fit(self, X: np.ndarray, y: np.ndarray, variable_names: list[str]) -> None:
        if self._refuse and self.settings.get("guesses"):
            raise ValueError("a seed that is not Julia")
        self.fitted_with = {"rows": len(y), "names": list(variable_names)}
        losses = [loss for _text, _size, loss in self._hall]
        sizes = [size for _text, size, _loss in self._hall]
        scores = [0.0] + [max(0.0, float(np.log(losses[i - 1] / losses[i]) / max(sizes[i] - sizes[i - 1], 1))) for i in range(1, len(losses))]
        self.equations_ = pd.DataFrame({"sympy_format": [text for text, _s, _l in self._hall], "complexity": sizes, "loss": losses,
                                        "score": scores})


def _proposer(made: list[StandIn], **options: Any) -> across.PySRAcrossSizes:
    def factory(**settings: Any) -> StandIn:
        made.append(StandIn(**{k: v for k, v in options.items() if k in ("hall", "refuse_seeds")}, **settings))
        return made[-1]

    kept = {k: v for k, v in options.items() if k not in ("hall", "refuse_seeds")}
    return across.PySRAcrossSizes(budget_seconds=5.0, regressor_factory=factory, **kept)


def test_no_function_inside_its_own_kind_and_only_for_the_operators_in_use() -> None:
    assert across.nesting_for(frozen.UNARY) == {"sin": {"sin": 0, "cos": 0}, "cos": {"sin": 0, "cos": 0}, "exp": {"exp": 0},
                                                "log": {"log": 0}}
    assert across.nesting_for(("sqrt", "square")) == {}                      # the algebraic search has nothing to rule out
    assert across.nesting_for(("sin", "exp")) == {"sin": {"sin": 0}, "exp": {"exp": 0}}     # PySR refuses a name it was not given
    made: list[StandIn] = []
    _proposer(made).fit_and_propose(FRAME)
    assert made[0].settings["nesting"] == dict(across.NESTING)


def test_the_search_is_the_frozen_proposer_s_with_the_nesting_ruled_out(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dict[str, Any]] = []
    fake = types.ModuleType("pysr")
    fake.PySRRegressor = lambda **settings: asked.append(settings) or object()       # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pysr", fake)
    frozen.default_regressor(budget_seconds=30.0, binary=frozen.BINARY, unary=frozen.UNARY, seed=4, guesses=["x0"])
    across.constrained_regressor(budget_seconds=30.0, binary=frozen.BINARY, unary=frozen.UNARY, seed=4, guesses=["x0"],
                                 nesting=across.NESTING)
    assert asked[1].pop("nested_constraints") == across.nesting_for(frozen.UNARY)
    assert asked[1] == asked[0]                                               # every other setting is the same
    across.constrained_regressor(budget_seconds=30.0, binary=frozen.BINARY, unary=("sqrt", "square"), seed=4, guesses=None,
                                 nesting=across.NESTING)
    assert "nested_constraints" not in asked[2] and "guesses" not in asked[2]


def test_without_pysr_it_says_so_and_substitutes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pysr", None)
    with pytest.raises(frozen.PySRUnavailableError, match="could not be loaded"):
        across.constrained_regressor(budget_seconds=1.0, binary=frozen.BINARY, unary=frozen.UNARY, seed=0, guesses=None,
                                     nesting=across.NESTING)


def test_after_pysr_s_own_pick_the_equations_are_handed_over_across_sizes() -> None:
    model = StandIn()
    model.fit(np.zeros((ROWS, 2)), np.zeros(ROWS), ["x0", "x1"])
    hall = across.equations(model)
    ordered = across.across_sizes(hall, ROWS)
    sizes = [row["complexity"] for row in ordered]
    assert sizes[0] == 6                                    # PySR's pick: the best score among losses within 1.5 of the lowest
    assert sizes[1:5] == [8, 10, 12, 13]                    # then the equations that follow the law, the shorter first
    assert sizes[-3:] == [5, 3, 1]                          # the short ones that leave most unexplained come last
    by_loss = [row["complexity"] for row in frozen.hall_of_fame(model)]
    assert by_loss[:5] == [6, 13, 12, 10, 8]                # the frozen order: after the pick, the longest first
    # a longer equation comes first only if it pays for its nodes: more than ln(rows)/rows a node, 1.5 % on these 400 rows
    shorter = across.description_length(0.5, 5, ROWS)
    assert across.description_length(0.5 / 1.04, 7, ROWS) < shorter < across.description_length(0.5 / 1.02, 7, ROWS)
    assert set(sizes) == set(by_loss) and across.across_sizes([], ROWS) == []
    lengths = [across.description_length(row["loss"], row["complexity"], ROWS) for row in ordered[1:]]
    assert lengths == sorted(lengths)
    assert across.description_length(0.0, 3, ROWS) < across.description_length(1e-200, 3, ROWS)      # an exact fit is no error


def test_proposals_are_in_the_table_s_names_in_that_order_and_decide_nothing() -> None:
    made: list[StandIn] = []
    proposer = _proposer(made, max_proposals=4, seed=7)
    proposals = proposer.fit_and_propose(FRAME, guesses=["a/b", "a**2"])
    assert made[0].settings["guesses"] == ["x0/x1", "x0^2"] and made[0].settings["seed"] == 7      # seeds as Julia writes a power
    assert made[0].fitted_with == {"rows": ROWS, "names": ["x0", "x1"]}
    assert len(proposals) == 4 and all(p.proposer_id == "pysr_across_sizes" for p in proposals)
    assert all(sp.sympify(p.formula).free_symbols <= {sp.Symbol("a"), sp.Symbol("b")} for p in proposals)
    assert [p.parameters["complexity"] for p in proposals] == [6, 8, 10, 12]
    assert [p.metadata["handed_over_rank"] for p in proposals] == [0, 1, 2, 3]
    assert np.allclose(proposals[0].compute_score(FRAME), FRAME["a"] * np.exp(-0.37 * FRAME["b"]))
    run = proposer.last_run
    assert run["equations"] == len(HALL) and run["rows"] == ROWS and [h["complexity"] for h in run["handed_over"]] == [6, 8, 10, 12]


def test_a_seed_pysr_cannot_use_does_not_cost_the_search() -> None:
    made: list[StandIn] = []
    proposals = _proposer(made, refuse_seeds=True).fit_and_propose(FRAME, guesses=["a/b"])
    assert len(made) == 2 and made[1].settings["guesses"] is None and proposals
    assert proposals[0].metadata["seeded_with"] == 0 and "ValueError" in proposals[0].metadata["seed_rejected"]
    with pytest.raises(ValueError, match="not Julia"):
        failing = across.PySRAcrossSizes(regressor_factory=lambda **s: StandIn(refuse_seeds=True, **{**s, "guesses": ["x"]}))
        failing.fit_and_propose(FRAME)                                        # with no seed of its own to drop, the error is the search's


def test_the_whole_table_can_be_written_down_for_a_development_run(tmp_path: Any) -> None:
    made: list[StandIn] = []
    _proposer(made, hall_dir=str(tmp_path), seed=2).fit_and_propose(FRAME)
    files = list(tmp_path.glob("hall_2_*.json"))
    assert len(files) == 1
    written = json.loads(files[0].read_text())
    assert written["rows"] == ROWS and written["features"] == ["a", "b"] and len(written["equations"]) == len(HALL)
    assert all({"formula", "complexity", "loss", "score", "description_length"} <= set(row) for row in written["equations"])
    assert "a" in written["equations"][3]["formula"] and "x0" not in written["equations"][3]["formula"]
    unwritable = _proposer(made, hall_dir=str(tmp_path / "f.txt" / "under_a_file"))
    (tmp_path / "f.txt").write_text("a file")
    assert unwritable.fit_and_propose(FRAME)                                  # a table that cannot be written costs nothing


@pytest.mark.skipif(os.environ.get("APEDP_RUN_PYSR") != "1", reason="needs PySR and Julia; set APEDP_RUN_PYSR=1")
def test_real_pysr_takes_the_nesting_and_proposes_nothing_nested_in_its_own_kind() -> None:
    budget = float(os.environ.get("APEDP_PYSR_BUDGET_SECONDS", "60"))
    proposer = across.PySRAcrossSizes(budget_seconds=budget)
    proposals = proposer.fit_and_propose(FRAME, guesses=["a/b"])
    assert proposals and all(p.proposer_id == "pysr_across_sizes" for p in proposals)
    kinds = {"trig": (sp.sin, sp.cos), "exp": (sp.exp,), "log": (sp.log,)}

    def nested(node: sp.Basic, above: tuple[str, ...] = ()) -> bool:
        mine = next((name for name, classes in kinds.items() if isinstance(node, classes)), None)
        if mine and mine in above:
            return True
        return any(nested(child, (*above, mine) if mine else above) for child in node.args)

    assert not any(nested(sp.sympify(p.formula)) for p in proposals)
    best = min(proposals, key=lambda p: p.parameters["dev_loss"])
    assert np.allclose(best.compute_score(FRAME), FRAME["target"], rtol=0.2)
    print("PYSR_ACROSS_SIZES", proposer.last_run["nesting"], [(p.formula, p.parameters["complexity"]) for p in proposals])
