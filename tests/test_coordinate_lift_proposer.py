"""Tests for the experimental pairwise coordinate-lift proposer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.proposers import coordinate_lift as cl


def test_profile_search_discovers_a_difference_coordinate() -> None:
    rng = np.random.default_rng(20261207)
    X = rng.uniform(-1.0, 1.0, size=(240, 2))
    difference = X[:, 0] - X[:, 1]
    y = difference**2 / (1.0 + 0.4 * difference**2)

    candidates = cl._pairwise_coordinates(X, ["x0", "x1"], y)

    assert candidates
    best = candidates[0]
    assert (best.left, best.right) == (0, 1)
    assert best.weights[0] * best.weights[1] < 0
    assert best.profile_score > 0.05
    function = sp.lambdify([sp.Symbol("x0"), sp.Symbol("x1")], best.expression, "numpy")
    np.testing.assert_allclose(function(*X.T), best.values, rtol=1e-10, atol=1e-10)


def test_profile_search_discovers_a_pairwise_product_coordinate() -> None:
    rng = np.random.default_rng(20261211)
    half = rng.uniform(-1.0, 1.0, size=(240, 2))
    X = np.vstack([half, -half])
    y = X[:, 0] * X[:, 1]

    candidates = cl._pairwise_coordinates(X, ["x0", "x1"], y, keep=8)

    assert candidates
    best = candidates[0]
    assert best.kind == "product"
    function = sp.lambdify([sp.Symbol("x0"), sp.Symbol("x1")], best.expression, "numpy")
    np.testing.assert_allclose(function(*X.T), best.values, rtol=1e-10, atol=1e-10)
    assert best.profile_score > 0.9


def test_context_selection_finds_a_multiplicative_input() -> None:
    rng = np.random.default_rng(20261208)
    X = rng.uniform(-1.0, 1.0, size=(300, 3))
    difference = X[:, 0] - X[:, 1]
    y = (0.2 + difference**2) * np.exp(-0.7 * X[:, 2])

    context = cl._context_indices(X, ["x0", "x1", "x2"], y, {0, 1}, limit=1)

    assert context == [2]


def test_proposer_maps_lifted_candidates_back_to_original_variables(monkeypatch) -> None:
    rng = np.random.default_rng(20261209)
    X = rng.uniform(-1.0, 1.0, size=(180, 2))
    y = (X[:, 0] - X[:, 1]) ** 2
    frame = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "target": y})
    observed: dict[str, object] = {}

    def fake_search(values, target, names, functions, *, max_seconds=None):
        observed["names"] = list(names)
        observed["shape"] = values.shape
        observed["functions"] = tuple(functions)
        observed["max_seconds"] = max_seconds
        return {
            "candidates": [{
                "law": f"{names[0]}**2",
                "table_error": 0.0,
                "size": 2,
                "bits": 0.0,
                "view": "plain",
            }],
            "seconds": 0.01,
            "view_seconds": 0.0,
        }

    monkeypatch.setattr(cl.view_search, "search", fake_search)
    proposer = cl.CoordinateLiftProposer(max_coordinates=1, max_context_variables=0)
    proposals = proposer.fit_and_propose(frame)

    assert proposals
    assert observed["names"] == ["__mosaic_coordinate_0", "__mosaic_coordinate_0_square"]
    assert observed["shape"] == (len(frame), 2)
    assert observed["max_seconds"] is not None and observed["max_seconds"] > 0
    assert "x0" in proposals[0].formula and "x1" in proposals[0].formula
    assert "__mosaic_coordinate" not in proposals[0].formula
    assert proposals[0].proposer_id == "coordinate_lift"
    assert proposals[0].strategy_archetype is None
    assert proposals[0].declared_nominal_dependencies == ("x0", "x1")
    assert proposals[0].metadata["search"] == "pairwise_coordinate_lift"
    assert proposals[0].metadata["coordinate_pair"] == ["x0", "x1"]
    prediction = proposals[0].compute_score(frame)
    assert prediction.shape == (len(frame),)
    assert np.all(np.isfinite(prediction))
    coordinate = sp.sympify(
        proposals[0].metadata["coordinate"],
        locals={"x0": sp.Symbol("x0"), "x1": sp.Symbol("x1")},
    )
    coordinate_fn = sp.lambdify([sp.Symbol("x0"), sp.Symbol("x1")], coordinate, "numpy")
    np.testing.assert_allclose(prediction, coordinate_fn(*X.T) ** 2, rtol=1e-12, atol=1e-12)
    assert proposer.last_run["status"] == "proposed"


def test_proposer_abstains_when_no_pairwise_coordinate_can_be_formed() -> None:
    frame = pd.DataFrame({
        "x0": np.ones(80),
        "x1": np.ones(80) * 2.0,
        "target": np.linspace(0.0, 1.0, 80),
    })
    proposer = cl.CoordinateLiftProposer()

    assert proposer.fit_and_propose(frame) == ()
    assert proposer.last_run["status"] == "no_coordinate_signal"


def test_robust_scaling_is_invariant_to_small_physical_units() -> None:
    values = np.linspace(-2.0, 3.0, 101)
    ordinary = cl._robust_center_scale(values)
    tiny = cl._robust_center_scale(values * 1e-20)

    assert ordinary is not None and tiny is not None
    assert tiny[0] == pytest.approx(ordinary[0] * 1e-20)
    assert tiny[1] == pytest.approx(ordinary[1] * 1e-20)


def test_profile_score_handles_missing_response_values_with_reused_coordinate_order() -> None:
    rng = np.random.default_rng(20261212)
    coordinate = rng.permutation(np.linspace(-2.0, 2.0, 120))
    response = coordinate**2
    response[::7] = np.nan
    order = np.argsort(coordinate, kind="stable")

    score = cl._profile_score(coordinate, response, order)

    assert 0.0 < score <= 1.0


def test_profile_score_is_invariant_to_input_and_response_units() -> None:
    coordinate = np.linspace(-2.0, 2.0, 160)
    response = coordinate**2 + 0.1 * coordinate
    ordinary = cl._profile_score(coordinate, response)
    tiny = cl._profile_score(coordinate * 1e-18, response * 1e-30)

    assert tiny == pytest.approx(ordinary, rel=1e-10, abs=1e-10)


def test_context_selection_remains_available_for_small_unit_variables() -> None:
    rng = np.random.default_rng(20261210)
    X = rng.uniform(-1.0, 1.0, size=(240, 3)) * 1e-20
    difference = X[:, 0] - X[:, 1]
    y = (2e-40 + difference**2) * np.exp(-0.7 * X[:, 2] / 1e-20)

    context = cl._context_indices(X, ["x0", "x1", "x2"], y, {0, 1}, limit=1)

    assert context == [2]

def test_zero_cpu_budget_abstains_before_running_the_inner_search(monkeypatch) -> None:
    frame = pd.DataFrame({
        "x0": np.linspace(-1.0, 1.0, 80),
        "x1": np.linspace(1.0, -1.0, 80),
        "target": np.linspace(0.0, 1.0, 80),
    })

    def should_not_run(*args, **kwargs):
        raise AssertionError("zero CPU budget must not enter the inner search")

    monkeypatch.setattr(cl.view_search, "search", should_not_run)
    proposer = cl.CoordinateLiftProposer(max_seconds=0.0)
    assert proposer.fit_and_propose(frame) == ()
    assert proposer.last_run["status"] == "budget_exhausted"
    assert proposer.last_run["budget_exhausted"] is True
    assert proposer.last_run["coordinates_attempted"] == 0


def test_coordinate_lift_runs_real_view_search_end_to_end() -> None:
    rng = np.random.default_rng(20261221)
    marginal = np.linspace(-1.0, 1.0, 180)
    X = np.column_stack([marginal, marginal[rng.permutation(len(marginal))]])
    difference = X[:, 0] - X[:, 1]
    y = difference ** 2
    frame = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "target": y})
    proposer = cl.CoordinateLiftProposer(
        max_coordinates=1, max_context_variables=0, max_proposals=8,
        functions=("inverse",), max_seconds=20.0,
    )
    proposals = proposer.fit_and_propose(frame)
    assert proposer.last_run["coordinates_attempted"] == 1
    assert proposer.last_run["cpu_seconds"] <= 20.25
    assert proposals
    correlations = []
    for proposal in proposals:
        prediction = proposal.compute_score(frame)
        assert prediction.shape == y.shape and np.all(np.isfinite(prediction))
        correlations.append(abs(float(np.corrcoef(prediction, y)[0, 1])))
    assert max(correlations) > 0.999

