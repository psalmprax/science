"""Closed-loop proof-carrying discovery engine unifying Stages 0 -> 1 -> 2 -> 3.

Status: experimental

Orchestrates:
- Stage 0A: ``structure_hunter`` (lattice staggers, slope kinks, level jumps)
- Stage 0B: ``empty_space`` (target-agnostic ``OBSERVATIONALLY_EMPTY`` atlas + ``ActiveProbeBridge``)
- Stage 1+2: ``interval_ode`` (rigorous ODE parameter-box enclosures + calibrated minimax experiment plan)
- Stage 3: seals immutable ``DiscoveryProposalContract`` and hands fresh-ancilla oracle
  measurements to isolated ``discovery_loop/referee.py`` (never adjudicates itself).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction as Q

import numpy as np

from apedp_dyn.discovery_loop.contract import (
    DiscoveryCertificate,
    DiscoveryProposalContract,
    FreshObservation,
    HypothesisPrediction,
    LoopConfig,
    canonical_query_hash,
    seal_proposal_contract,
)
from apedp_dyn.discovery_loop.referee import adjudicate_discovery
from apedp_dyn.empty_space.atlas import propose_negative_space
from apedp_dyn.empty_space.atlas import split_records as split_empty
from apedp_dyn.empty_space.atlas_referee import ActiveProbeBridge, audit_negative_space
from apedp_dyn.empty_space.contract import (
    AtlasConfig,
    ProbeConfig,
    ProbeRegionResult,
    SlotKind,
    SlotValue,
)
from apedp_dyn.interval_ode.compiler import ODECandidate, trajectory_hull_floats
from apedp_dyn.interval_ode.experiment_compiler import (
    ExperimentPlanCertificate,
    MeasurementChannel,
    compile_calibrated_experiment,
)
from apedp_dyn.structure_hunter.cliff_referee import audit_structure_contract
from apedp_dyn.structure_hunter.cliff_stagger import propose_structures
from apedp_dyn.structure_hunter.cliff_stagger import split_records as split_struct
from apedp_dyn.structure_hunter.contract import HunterConfig


@dataclass(frozen=True)
class ClosedLoopRun:
    """Complete auditable trace of a closed-loop discovery run."""

    proposal: DiscoveryProposalContract
    certificate: DiscoveryCertificate
    experiment_plan: ExperimentPlanCertificate | None
    probe_results: tuple[ProbeRegionResult, ...]
    structure_verdict: str
    empty_space_verdict: str


def run_closed_loop_discovery(
    *,
    passive_xy: tuple[np.ndarray, np.ndarray] | None = None,
    passive_empty_records: tuple[Sequence[Sequence[SlotValue]], tuple[SlotKind, ...]] | None = None,
    empty_probe_oracle: Callable[[tuple[SlotValue, ...]], bool] | None = None,
    ode_candidates: Sequence[tuple[ODECandidate, Sequence[tuple[Q | str | int | float, Q | str | int | float]]]] = (),
    ode_y0: Sequence[int | float | str | Q] = (),
    channels: Sequence[MeasurementChannel] = (),
    fresh_oracle: Callable[[MeasurementChannel, int], FreshObservation] | None = None,
    config: LoopConfig | None = None,
    seed: int = 0,
) -> ClosedLoopRun:
    """Run Stages 0 -> 1 -> 2 -> 3 end-to-end with strict proposer/referee separation."""
    cfg = config or LoopConfig()
    seen_hashes: set[str] = set()
    struct_summary = "NONE"
    empty_summary = "NONE"
    probe_results: list[ProbeRegionResult] = []

    # Stage 0A: distribution-free structure discovery before curve fitting.
    if passive_xy is not None:
        x_arr, y_arr = passive_xy
        h_cfg = HunterConfig(alpha=cfg.alpha, seed=seed)
        struct_records: list[tuple[float, ...]] = []
        for row_idx in range(len(x_arr)):
            coords = tuple(float(v) for v in np.atleast_1d(x_arr[row_idx]))
            struct_records.append((*coords, float(y_arr[row_idx])))
            seen_hashes.add(canonical_query_hash("passive_struct", coords))
        if struct_records:
            n_cols = len(struct_records[0])
            ord_axes = tuple(range(n_cols - 1))
            resp_axis = n_cols - 1
            sa_s, sb_s = split_struct(struct_records, ord_axes, seed=seed)
            s_contract = propose_structures(sa_s, ord_axes, resp_axis, h_cfg)
            s_audit = audit_structure_contract(s_contract, sb_s, h_cfg)
            struct_summary = s_audit.verdict

    # Stage 0B: target-agnostic OBSERVATIONALLY_EMPTY atlas + optional active probe bridge.
    if passive_empty_records is not None:
        recs, kinds = passive_empty_records
        a_cfg = AtlasConfig(alpha=cfg.alpha, seed=seed)
        sa, sb = split_empty(recs, kinds, seed=seed)
        e_contract = propose_negative_space(sa, kinds, a_cfg)
        e_audit = audit_negative_space(e_contract, sb, a_cfg)
        empty_summary = e_audit.verdict
        for row in recs:
            seen_hashes.add(canonical_query_hash("passive_empty", tuple(row)))
        if empty_probe_oracle is not None and e_audit.verdict == "CERTIFIED":
            p_cfg = ProbeConfig(alpha=cfg.alpha, budget_per_region=50, max_regions=2)
            bridge = ActiveProbeBridge(e_contract, e_audit, empty_probe_oracle, p_cfg)
            for ra in e_audit.region_audits:
                if ra.status == "OBSERVATIONALLY_EMPTY" and len(probe_results) < p_cfg.max_regions:
                    probe_results.append(bridge.disambiguate_region(ra.region_id, seed=seed))

    # Stage 1 + 2: rigorous interval ODE enclosure + exact minimax calibrated experiment design.
    plan_cert: ExperimentPlanCertificate | None = None
    predictions: list[HypothesisPrediction] = []
    candidate_ids: tuple[str, ...] = tuple(c.name for c, _ in ode_candidates)
    selected_channels: list[MeasurementChannel] = []

    if len(ode_candidates) >= 2 and channels:
        bias_q = Q(str(cfg.bias_bound))
        plan_cert, covers = compile_calibrated_experiment(
            ode_candidates,
            ode_y0,
            channels,
            bias=(-bias_q, bias_q),
            quantum=Q(1, 100),
            depth=min(4, cfg.max_fresh_rounds),
        )
        sample_times = sorted({ch.time for ch in channels})
        t_idx = {t: i for i, t in enumerate(sample_times)}
        for (cand, _), cov in zip(ode_candidates, covers, strict=True):
            hulls = trajectory_hull_floats(cov)
            for ch in channels:
                lo_f, hi_f = hulls[t_idx[ch.time]][ch.state_index]
                predictions.append(
                    HypothesisPrediction(
                        hypothesis_id=cand.name,
                        channel_id=ch.channel_id,
                        interval_lo=lo_f,
                        interval_hi=hi_f,
                        predicted_mean=0.5 * (lo_f + hi_f),
                    )
                )
        # Prioritize the optimal first channel from the calibrated experiment plan, then remaining channels.
        ch_by_id = {ch.channel_id: ch for ch in channels}
        if plan_cert.first_channel_id and plan_cert.first_channel_id in ch_by_id:
            selected_channels.append(ch_by_id[plan_cert.first_channel_id])
        for ch in channels:
            if ch not in selected_channels:
                selected_channels.append(ch)

    proposal = seal_proposal_contract(
        candidate_ids=candidate_ids,
        predictions=tuple(predictions),
        seen_query_hashes=frozenset(seen_hashes),
        structure_summary=struct_summary,
        empty_space_summary=empty_summary,
        experiment_plan_sha256=plan_cert.plan_sha256 if plan_cert is not None else None,
        alpha=cfg.alpha,
        bias_bound=cfg.bias_bound,
    )

    # Stage 3: gather fresh-ancilla observations strictly post-commitment and hand to isolated referee.
    fresh_obs: list[FreshObservation] = []
    if fresh_oracle is not None and selected_channels:
        for r_idx in range(min(cfg.max_fresh_rounds, len(selected_channels))):
            obs = fresh_oracle(selected_channels[r_idx], r_idx)
            fresh_obs.append(obs)
            # Stop early as soon as isolated referee certifies a unique survivor.
            interim = adjudicate_discovery(proposal, fresh_obs)
            if interim.verdict in ("CERTIFIED_HYPOTHESIS", "REFUSED"):
                return ClosedLoopRun(
                    proposal=proposal,
                    certificate=interim,
                    experiment_plan=plan_cert,
                    probe_results=tuple(probe_results),
                    structure_verdict=struct_summary,
                    empty_space_verdict=empty_summary,
                )

    final_cert = adjudicate_discovery(proposal, fresh_obs)
    return ClosedLoopRun(
        proposal=proposal,
        certificate=final_cert,
        experiment_plan=plan_cert,
        probe_results=tuple(probe_results),
        structure_verdict=struct_summary,
        empty_space_verdict=empty_summary,
    )
