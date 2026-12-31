"""Isolated fresh-ancilla referee for the closed-loop discovery engine.

Status: experimental

Strict ``AGENTS.md §1.1`` separation: imports ONLY ``contract.py`` and
``apedp_dyn.epistemic.fault_tolerant_eprocess.AdaptiveEProcess`` (+ stdlib).
Zero imports from ``engine.py``, ``structure_hunter``, ``empty_space``,
``interval_ode``, or ``apedp_referee``.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from apedp_dyn.discovery_loop.contract import (
    DiscoveryCertificate,
    DiscoveryProposalContract,
    FreshObservation,
    HypothesisAdjudication,
    LoopRefusal,
    LoopVerdict,
    canonical_query_hash,
    verify_proposal_contract,
)
from apedp_dyn.epistemic.fault_tolerant_eprocess import AdaptiveEProcess


def _seal_certificate(
    *,
    contract_sha256: str,
    verdict: LoopVerdict,
    refusal_reason: LoopRefusal | None,
    surviving_ids: tuple[str, ...],
    certified_winner: str | None,
    adjudications: tuple[HypothesisAdjudication, ...],
    fresh_observations_used: int,
    eprocess_rejected_rivals: bool,
    detail: str,
) -> DiscoveryCertificate:
    payload: dict[str, Any] = {
        "contract_sha256": contract_sha256,
        "verdict": verdict,
        "refusal_reason": refusal_reason,
        "surviving_ids": list(surviving_ids),
        "certified_winner": certified_winner,
        "adjudications": [
            {
                "hypothesis_id": a.hypothesis_id,
                "interval_consistent": a.interval_consistent,
                "falsified_channels": list(a.falsified_channels),
                "eprocess_log_wealth_vs_best": round(a.eprocess_log_wealth_vs_best, 10),
            }
            for a in adjudications
        ],
        "fresh_observations_used": fresh_observations_used,
        "eprocess_rejected_rivals": eprocess_rejected_rivals,
        "detail": detail,
        "physical_truth_claimed": False,
    }
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return DiscoveryCertificate(
        certificate_sha256=sha,
        contract_sha256=contract_sha256,
        verdict=verdict,
        refusal_reason=refusal_reason,
        surviving_ids=surviving_ids,
        certified_winner=certified_winner,
        adjudications=adjudications,
        fresh_observations_used=fresh_observations_used,
        eprocess_rejected_rivals=eprocess_rejected_rivals,
        detail=detail,
        physical_truth_claimed=False,
    )


def _observation_tag(step_i: int, channel_id: str) -> tuple[float, float]:
    """Stable numeric tag; 48 digest bits are exactly representable in float64."""
    digest = hashlib.sha256(channel_id.encode("utf-8")).digest()
    return float(step_i), float(int.from_bytes(digest[:6], "big"))


def adjudicate_discovery(
    contract: DiscoveryProposalContract,
    fresh_observations: Sequence[FreshObservation],
) -> DiscoveryCertificate:
    """Independently adjudicate a sealed discovery proposal using fresh-ancilla measurements."""
    if not verify_proposal_contract(contract):
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict="REFUSED",
            refusal_reason="CONTRACT_TAMPERED",
            surviving_ids=(),
            certified_winner=None,
            adjudications=(),
            fresh_observations_used=0,
            eprocess_rejected_rivals=False,
            detail="proposal contract SHA-256 mismatch",
        )
    if not (0.0 < contract.alpha < 1.0) or contract.bias_bound < 0.0:
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict="REFUSED",
            refusal_reason="INVALID_CONTRACT",
            surviving_ids=(),
            certified_winner=None,
            adjudications=(),
            fresh_observations_used=0,
            eprocess_rejected_rivals=False,
            detail="invalid alpha or bias_bound in contract",
        )

    # Hard fresh-ancilla firewall: refuse any coordinate seen during Stage 0/1/2 OR duplicated across fresh rounds.
    seen_fresh: set[str] = set()
    for obs in fresh_observations:
        qh = canonical_query_hash(obs.channel_id, obs.query_coords)
        if qh in contract.seen_query_hashes or qh in seen_fresh:
            return _seal_certificate(
                contract_sha256=contract.contract_sha256,
                verdict="REFUSED",
                refusal_reason="ANCILLA_CONTAMINATION",
                surviving_ids=(),
                certified_winner=None,
                adjudications=(),
                fresh_observations_used=0,
                eprocess_rejected_rivals=False,
                detail=f"fresh observation on {obs.channel_id!r} collides with prior or duplicate query",
            )
        seen_fresh.add(qh)

    if not contract.candidate_ids:
        verdict: LoopVerdict = (
            "STRUCTURE_AND_EMPTY_DISCOVERED"
            if (contract.structure_summary != "NONE" or contract.empty_space_summary != "NONE")
            else "UNRESOLVED"
        )
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict=verdict,
            refusal_reason=None,
            surviving_ids=(),
            certified_winner=None,
            adjudications=(),
            fresh_observations_used=len(fresh_observations),
            eprocess_rejected_rivals=False,
            detail="stage-0 structural / negative-space discovery only (no ODE candidates submitted)",
        )

    if not fresh_observations:
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict="UNRESOLVED",
            refusal_reason=None,
            surviving_ids=contract.candidate_ids,
            certified_winner=None,
            adjudications=(),
            fresh_observations_used=0,
            eprocess_rejected_rivals=False,
            detail="no fresh observations supplied to narrow candidate class",
        )

    pred_map = {(p.hypothesis_id, p.channel_id): p for p in contract.predictions}
    falsified: dict[str, list[str]] = {cid: [] for cid in contract.candidate_ids}
    sse: dict[str, float] = dict.fromkeys(contract.candidate_ids, 0.0)

    for obs in fresh_observations:
        margin = obs.noise_bound + contract.bias_bound
        for cid in contract.candidate_ids:
            pred = pred_map.get((cid, obs.channel_id))
            if pred is None:
                continue
            if obs.value < pred.interval_lo - margin or obs.value > pred.interval_hi + margin:
                falsified[cid].append(obs.channel_id)
            err = obs.value - pred.predicted_mean
            sse[cid] += err * err

    interval_survivors = tuple(cid for cid in contract.candidate_ids if not falsified[cid])
    best_id = min(interval_survivors or contract.candidate_ids, key=lambda cid: sse[cid])

    # Pairwise anytime-valid Gaussian LR e-process testing H0: rival vs H1: best_id across all fresh observations.
    n_rivals = max(1, len(contract.candidate_ids) - 1)
    log_w_by_id: dict[str, float] = {best_id: 0.0}
    all_rivals_e_rejected = len(contract.candidate_ids) > 1

    for cid in contract.candidate_ids:
        if cid == best_id:
            continue
        eproc = AdaptiveEProcess(alpha=contract.alpha, chain_depth=n_rivals)
        for step_i, obs in enumerate(fresh_observations):
            p_best = pred_map.get((best_id, obs.channel_id))
            p_riv = pred_map.get((cid, obs.channel_id))
            if p_best is None or p_riv is None:
                continue
            eff_sd = obs.noise_sd + contract.bias_bound
            x_tag = _observation_tag(step_i, obs.channel_id)
            eproc.update_gaussian(
                x_tag,
                obs.value,
                mu_null=p_riv.predicted_mean,
                mu_alt=p_best.predicted_mean,
                sigma=eff_sd,
                shrinkage=0.5,
            )
        log_w_by_id[cid] = float(eproc.log_wealth)
        if not eproc.rejected:
            all_rivals_e_rejected = False

    adjudications = tuple(
        HypothesisAdjudication(
            hypothesis_id=cid,
            interval_consistent=not falsified[cid],
            falsified_channels=tuple(falsified[cid]),
            eprocess_log_wealth_vs_best=log_w_by_id[cid],
        )
        for cid in contract.candidate_ids
    )

    if len(interval_survivors) == 1:
        winner = interval_survivors[0]
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict="CERTIFIED_HYPOTHESIS",
            refusal_reason=None,
            surviving_ids=interval_survivors,
            certified_winner=winner,
            adjudications=adjudications,
            fresh_observations_used=len(fresh_observations),
            eprocess_rejected_rivals=all_rivals_e_rejected,
            detail="unique interval-consistent survivor certified against fresh-ancilla measurements",
        )
    if len(interval_survivors) > 1 and all_rivals_e_rejected:
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict="CERTIFIED_HYPOTHESIS",
            refusal_reason=None,
            surviving_ids=(best_id,),
            certified_winner=best_id,
            adjudications=adjudications,
            fresh_observations_used=len(fresh_observations),
            eprocess_rejected_rivals=True,
            detail="unique survivor certified by anytime-valid Ville Gaussian LR e-process",
        )
    if 0 < len(interval_survivors) < len(contract.candidate_ids):
        return _seal_certificate(
            contract_sha256=contract.contract_sha256,
            verdict="HYPOTHESIS_CLASS_NARROWED",
            refusal_reason=None,
            surviving_ids=interval_survivors,
            certified_winner=None,
            adjudications=adjudications,
            fresh_observations_used=len(fresh_observations),
            eprocess_rejected_rivals=False,
            detail="interval falsification narrowed hypothesis class; further fresh experiments required",
        )
    return _seal_certificate(
        contract_sha256=contract.contract_sha256,
        verdict="UNRESOLVED",
        refusal_reason=None,
        surviving_ids=interval_survivors,
        certified_winner=None,
        adjudications=adjudications,
        fresh_observations_used=len(fresh_observations),
        eprocess_rejected_rivals=False,
        detail="fresh observations either falsified all candidates or failed to separate survivors",
    )
