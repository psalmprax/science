"""End-to-end verification of the closed-loop proof-carrying discovery engine.

Status: experimental

Imports directly from defining submodules so ``benchmarks/untested_modules_register.json``
tracks coverage without raising ``pinned_ceiling``.
"""
from __future__ import annotations

import ast
import dataclasses
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

from apedp_dyn.discovery_loop.contract import (
    FreshObservation,
    LoopConfig,
    canonical_query_hash,
    verify_proposal_contract,
)
from apedp_dyn.discovery_loop.engine import run_closed_loop_discovery
from apedp_dyn.discovery_loop.referee import _observation_tag, adjudicate_discovery
from apedp_dyn.interval_ode.compiler import ODECandidate
from apedp_dyn.interval_ode.experiment_compiler import MeasurementChannel

ROOT = Path(__file__).resolve().parents[1]


def test_observation_tag_is_reproducible() -> None:
    # A fixed 16-bit BLAKE2b digest preserves the stage coordinate scale. A process-salted hash cannot
    # reproduce this fixed tag across independent confirmation runs.
    assert _observation_tag(3, "abc") == (3.0, float(0xAE1E))
    assert _observation_tag(4, "abc")[0] == 4.0
    assert _observation_tag(3, "another") != _observation_tag(3, "abc")


def test_referee_isolation_and_anti_snooping_firewalls() -> None:
    """Verify AGENTS.md §1.1 referee isolation, SHA-256 tamper refusal, and fresh-ancilla contamination refusal."""
    ref_path = ROOT / "apedp_dyn" / "discovery_loop" / "referee.py"
    tree = ast.parse(ref_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        assert "discovery_loop.engine" not in mod
        assert "apedp_referee" not in mod
        assert "interval_ode" not in mod
        assert "structure_hunter" not in mod
        assert "empty_space" not in mod
    assert any("fault_tolerant_eprocess" in m for m in imported)

    # Run a valid loop, then verify tamper and fresh-ancilla replay are REFUSED.
    h_lin = ODECandidate("linear_decay", ("x",), ("-k*x",), ("k",))
    h_mm = ODECandidate("michaelis_menten", ("x",), ("-k*x/(1 + x)",), ("k",))
    ch = [MeasurementChannel("t1", Q(1), 0, Q(1, 200), cost=1)]
    run = run_closed_loop_discovery(
        ode_candidates=[(h_lin, [(Q(95, 100), Q(105, 100))]), (h_mm, [(Q(19, 10), Q(21, 10))])],
        ode_y0=[Q(2)],
        channels=ch,
        fresh_oracle=lambda c, r: FreshObservation(c.channel_id, (float(c.time), r), 2.0 * math.exp(-1.0), 0.005, 0.002),
        config=LoopConfig(alpha=0.05, bias_bound=0.002),
    )
    assert verify_proposal_contract(run.proposal)

    tampered = dataclasses.replace(run.proposal, structure_summary="FORGED")
    c_tamp = adjudicate_discovery(tampered, [])
    assert c_tamp.verdict == "REFUSED" and c_tamp.refusal_reason == "CONTRACT_TAMPERED"

    # Duplicate fresh observation coordinate must trigger ANCILLA_CONTAMINATION.
    dup = FreshObservation("t1", (1.0, 0), 0.735, 0.005, 0.002)
    c_dup = adjudicate_discovery(run.proposal, [dup, dup])
    assert c_dup.verdict == "REFUSED" and c_dup.refusal_reason == "ANCILLA_CONTAMINATION"

    # Reusing a seen Stage-0 query hash must trigger ANCILLA_CONTAMINATION.
    seen_q = canonical_query_hash("t1", (1.0, 99))
    prop_with_seen = dataclasses.replace(run.proposal, seen_query_hashes=frozenset({seen_q}))
    # Re-seal legitimately via contract helper:
    from apedp_dyn.discovery_loop.contract import seal_proposal_contract

    sealed_seen = seal_proposal_contract(
        candidate_ids=prop_with_seen.candidate_ids,
        predictions=prop_with_seen.predictions,
        seen_query_hashes=frozenset({seen_q}),
        structure_summary=prop_with_seen.structure_summary,
        empty_space_summary=prop_with_seen.empty_space_summary,
        experiment_plan_sha256=prop_with_seen.experiment_plan_sha256,
        alpha=prop_with_seen.alpha,
        bias_bound=prop_with_seen.bias_bound,
    )
    c_reuse = adjudicate_discovery(sealed_seen, [FreshObservation("t1", (1.0, 99), 0.735, 0.005, 0.002)])
    assert c_reuse.verdict == "REFUSED" and c_reuse.refusal_reason == "ANCILLA_CONTAMINATION"


def test_full_closed_loop_all_stages_on_blind_world() -> None:
    """Run Stage 0A (stagger) + Stage 0B (empty_space + ActiveProbeBridge) + Stage 1-3 (ODE + e-process) together."""
    rng = np.random.default_rng(42)

    # Stage 0A passive data: discrete mod-2 staggered lattice.
    xs: np.ndarray = np.arange(1, 181, dtype=float)
    ys: np.ndarray = 0.02 * xs + np.where((xs.astype(int) % 2) == 0, 1.5, -1.5) + rng.normal(0.0, 0.15, size=xs.size)

    # Stage 0B passive data: discrete 2x2 with one empty cell ("b", "b") that active probe confirms empty.
    recs = [("a", "a"), ("a", "b"), ("b", "a")] * 200

    # Stage 1-3: true dynamics is dx/dt = -1.0 * x, x(0)=2 -> x(t)=2*exp(-t), observed with +0.003 persistent bias.
    h_linear = ODECandidate("linear_decay", ("x",), ("-k*x",), ("k",))
    h_mm = ODECandidate("michaelis_menten", ("x",), ("-k*x/(1 + x)",), ("k",))
    h_quad = ODECandidate("quadratic_decay", ("x",), ("-k*x**2",), ("k",))
    channels = [
        MeasurementChannel("t025", Q(1, 4), 0, Q(1, 200), cost=1),
        MeasurementChannel("t100", Q(1), 0, Q(1, 200), cost=2),
        MeasurementChannel("t200", Q(2), 0, Q(1, 200), cost=3),
    ]
    true_bias = 0.003

    def _fresh_oracle(ch: MeasurementChannel, round_i: int) -> FreshObservation:
        t_val = float(ch.time)
        y_true = 2.0 * math.exp(-t_val)
        y_obs = y_true + true_bias + float(rng.uniform(-0.002, 0.002))
        return FreshObservation(
            channel_id=ch.channel_id,
            query_coords=(t_val, round_i),
            value=y_obs,
            noise_bound=float(ch.noise_bound),
            noise_sd=0.002,
        )

    res = run_closed_loop_discovery(
        passive_xy=(xs, ys),
        passive_empty_records=(recs, ("label", "label")),
        empty_probe_oracle=lambda _coord: False,
        ode_candidates=[
            (h_linear, [(Q(95, 100), Q(105, 100))]),
            (h_mm, [(Q(19, 10), Q(21, 10))]),
            (h_quad, [(Q(95, 100), Q(105, 100))]),
        ],
        ode_y0=[Q(2)],
        channels=channels,
        fresh_oracle=_fresh_oracle,
        config=LoopConfig(alpha=0.05, bias_bound=0.005, max_fresh_rounds=4),
        seed=7,
    )

    assert res.structure_verdict == "CERTIFIED"
    assert res.empty_space_verdict == "CERTIFIED"
    assert len(res.probe_results) == 1 and res.probe_results[0].status == "PROBE_CONFIRMED_EMPTY"
    assert res.experiment_plan is not None and res.experiment_plan.status == "feasible"
    assert res.certificate.verdict == "CERTIFIED_HYPOTHESIS"
    assert res.certificate.certified_winner == "linear_decay"
    assert res.certificate.physical_truth_claimed is False
    assert res.certificate.fresh_observations_used >= 1
