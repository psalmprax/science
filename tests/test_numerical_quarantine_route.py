"""Candidate-local post-polish numerical failure and actual traced entry point."""

from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.discovery_l2 import numerical_quarantine_route as q
from apedp_dyn.discovery_l2 import traced_default_route
from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase, StrategyArchetype


class Fixed(ProposerBase):
    @property
    def proposer_id(self):
        return "r18-fixed"

    def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
        return [
            CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id="fixed:" + str(i),
                formula=f,
                strategy_archetype=StrategyArchetype.TACTICAL,
                declared_scale_invariant=False,
                compute_score=lambda df: np.zeros(len(df)),
            )
            for i, f in enumerate(("sqrt(x0-100)", "2*x0", "x0*x0"))
        ]


def test_nonfinite_post_polish_basis_screened_before_svd(monkeypatch):
    X = np.linspace(1.0, 5.0, 40)[:, None]
    y = 2 * X[:, 0]

    def forbidden(*args, **kwargs):
        raise AssertionError("SVD must not see nonfinite basis")

    monkeypatch.setattr(q.cr, "fitted_candidate", forbidden)
    assert (
        q.finite_path_problem("sqrt(x0-100)", ["x0"], X, y, "absolute")
        == "nonfinite post-polish basis"
    )


def test_actual_entrypoint_recovers_from_invalid_candidate_without_accepting_it():
    X = np.linspace(1.0, 5.0, 40)
    y = 2 * X
    pool = np.linspace(1.05, 4.95, 30)[:, None]
    kwargs = {
        "dataset_id": "synthetic-numeric-failure",
        "split_id": "r18-dev",
        "dataset_version": "fixture-v1",
        "source_revision": "a" * 40,
    }
    trace = SearchTrace(run_id="r18-unguarded")
    with pytest.raises(np.linalg.LinAlgError):
        traced_default_route.discover_law(
            {"x0": X},
            y,
            pool,
            lambda rows: 2 * pool[np.asarray(rows, dtype=int), 0],
            proposer=Fixed(),
            polynomial_library=True,
            noise="absolute",
            trace=trace,
            **kwargs,
        )
    failure = next(e for e in trace.events if e["event"] == "candidate_fit_failed")
    assert failure["error_type"] == "LinAlgError" and "sqrt" in failure["formula"]
    safe_trace = SearchTrace(run_id="r18-quarantined")
    out = q.discover_law(
        {"x0": X},
        y,
        pool,
        lambda rows: 2 * pool[np.asarray(rows, dtype=int), 0],
        proposer=Fixed(),
        noise="absolute",
        trace=safe_trace,
        **kwargs,
    )
    receipt = out["numerical_quarantine"]
    assert receipt["status"] == "completed"
    assert receipt["raw_proposed"] >= 3 and any("sqrt" in d["formula"] for d in receipt["dropped"])
    assert out["reported"] and out["law"] == "2.0*x0"
    assert audit_search_trace(safe_trace.events)["valid"]


def test_unexpected_error_not_silently_hidden(monkeypatch):
    X = np.linspace(1.0, 5.0, 40)[:, None]
    y = 2 * X[:, 0]

    def broken(*a, **k):
        raise RuntimeError("unexpected implementation break")

    monkeypatch.setattr(q.traced_main_search, "polish", broken)
    with pytest.raises(RuntimeError):
        q.finite_path_problem("2*x0", ["x0"], X, y, "absolute")


def test_numerical_failure_outside_candidate_scope_abstains(monkeypatch):
    X = np.linspace(1.0, 5.0, 40)
    pool = np.linspace(1, 5, 20)[:, None]

    def broken(*a, **k):
        raise np.linalg.LinAlgError("failed first-pass fit")

    monkeypatch.setattr(q.traced_default_route, "discover_law", broken)
    out = q.discover_law(
        {"x0": X},
        2 * X,
        pool,
        lambda rows: 2 * pool[np.asarray(rows, dtype=int), 0],
        proposer=Fixed(),
    )
    assert not out["reported"] and out["law"] is None and not out["complete"]
    assert out["numerical_quarantine"]["error_type"] == "LinAlgError"
