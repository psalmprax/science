"""Audit-only tests with independent synthetic evaluation rows."""

import json

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.grammar.proposer_interface import CandidateProposal, StrategyArchetype
from apedp_dyn.proposers.composed import PolynomialLibraryProposer
from apedp_dyn.proposers.lab import (
    DistancePolynomialProposer,
    InterventionProposer,
    NumericProposer,
)

POINTS = tuple(tuple(f"p{i}{c}" for c in "xyz") for i in range(4))


def _frame(x):
    return pd.DataFrame(x.reshape(len(x), -1), columns=[c for p in POINTS for c in p])


def _proposal(stage, data, target_col="target"):
    (proposal,) = stage.fit_and_propose(data, target_col=target_col)
    assert isinstance(proposal, CandidateProposal)
    assert proposal.strategy_archetype is StrategyArchetype.PHYSICAL_INVARIANT
    assert proposal.metadata["selection_pool_size"] >= 1
    assert target_col not in proposal.formula
    json.dumps(proposal.metadata, allow_nan=False)
    return proposal


@pytest.mark.parametrize("law", ["squared_median", "length_mismatch_energy"])
def test_distance_rival_scores_unseen_configurations_in_original_coordinates(law):
    def values(x):
        a, b, c, d = x.transpose(1, 0, 2)
        if law == "squared_median":
            return np.linalg.norm(d - (a + b + c) / 3, axis=1) ** 2
        return (np.linalg.norm(b - a, axis=1) - np.linalg.norm(d - c, axis=1)) ** 2 / 2

    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 4, 3))
    stage = DistancePolynomialProposer(POINTS)
    p = _proposal(stage, _frame(x).assign(response=values(x)), "response")
    assert p.metadata["selection_pool_size"] == 84
    assert "d0_1" not in p.formula
    fresh = rng.normal(size=(50, 4, 3)) * 3 + np.array([3, 5, 7])
    np.testing.assert_allclose(
        p.compute_score(_frame(fresh).iloc[:, ::-1]), values(fresh), atol=1e-10
    )


def test_distance_rival_adapts_degree_to_sample_count():
    x = np.random.default_rng(53).normal(size=(45, 4, 3))
    y = np.linalg.norm(x[:, 0] - x[:, 3], axis=1)
    stage = DistancePolynomialProposer(POINTS)
    p = _proposal(stage, _frame(x).assign(target=y))
    assert p.metadata["degree"] == 2 and p.metadata["selection_pool_size"] == 28
    assert not stage.fit_and_propose(_frame(x[:6]).assign(target=y[:6]))


def test_distance_rival_rejects_nonpolynomial_search_output(monkeypatch):
    class Unexpected:
        formula = "unknown(d0_1)"

        def __init__(self):
            self.metadata = {}

    monkeypatch.setattr(
        PolynomialLibraryProposer, "fit_and_propose", lambda *a, **k: [Unexpected()]
    )
    x = np.random.default_rng(77).normal(size=(32, 4, 3))
    with pytest.raises(ValueError, match="unexpected term"):
        DistancePolynomialProposer(POINTS).fit_and_propose(_frame(x).assign(target=x[:, 1, 0]))


def test_numeric_fits_affine_law_despite_disparate_units():
    a, b = np.random.default_rng(99).normal(size=(2, 80))
    data = pd.DataFrame(
        {"a": a * 1e-9, "b": b * 1e9, "constant": 2, "__target__": 1.5 + 5 * a - 2 * b}
    )
    p = _proposal(NumericProposer(), data, "__target__")
    test = pd.DataFrame({"b": [-1e9, 1e9], "a": [2e-9, 3e-9]})
    np.testing.assert_allclose(p.compute_score(test), [13.5, 14.5])
    assert not NumericProposer().fit_and_propose(data.assign(target=1).drop(columns="__target__"))
    assert not NumericProposer().fit_and_propose(pd.DataFrame({"x": [1, 1], "target": [1, 2]}))


def test_randomized_estimate_uses_observed_arm_means_and_independent_standard_error():
    rng = np.random.default_rng(25)
    assignment = rng.permutation([0] * 31 + [1] * 47)
    y = -1 + 3.5 * assignment + rng.normal(size=len(assignment))
    data = pd.DataFrame({"dose": assignment, "noise": rng.normal(size=len(y)), "response": y})
    p = _proposal(InterventionProposer("dose"), data, "response")
    controls, treated = y[assignment == 0], y[assignment == 1]
    np.testing.assert_allclose(
        p.compute_score(pd.DataFrame({"dose": [0, 1]})), [controls.mean(), treated.mean()]
    )
    meta = p.metadata
    assert meta["design"] == "caller_declared_randomized"
    assert (meta["n_treated"], meta["n_control"]) == (47, 31)
    assert meta["average_treatment_effect"] == pytest.approx(treated.mean() - controls.mean())
    assert meta["standard_error"] ** 2 == pytest.approx(
        sum(a.var(ddof=1) / len(a) for a in (controls, treated))
    )


@pytest.mark.parametrize("assignment", [[0, 0, 1], [0, 1, 1, 2], [0, 0, 1, 1, np.nan]])
def test_invalid_experiment_is_refused(assignment):
    with pytest.raises(ValueError):
        InterventionProposer("t").fit_and_propose(
            pd.DataFrame({"t": assignment, "target": range(len(assignment))})
        )


@pytest.mark.parametrize(
    "bad", ["target", "import", "a+b", "x()", "_y", "1x", "x__1", "naïve", "numpy", "sin", "Abs"]
)
def test_ambiguous_feature_names_are_refused(bad):
    with pytest.raises(ValueError):
        DistancePolynomialProposer([("x", "y"), (bad, "z")])
    with pytest.raises(ValueError):
        InterventionProposer(bad)
    with pytest.raises(ValueError):
        NumericProposer().fit_and_propose(
            pd.DataFrame({bad: [1, 2], "response": [2, 1]}), target_col="response"
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, 2j])
def test_nonfinite_or_nonreal_responses_cannot_generate_proposals(bad):
    with pytest.raises(ValueError):
        NumericProposer().fit_and_propose(pd.DataFrame({"x": [1, 2], "target": [1, bad]}))
