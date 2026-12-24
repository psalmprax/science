"""Pure SHA-256-sealed contract types for the closed-loop discovery engine.

Status: experimental

Zero proposer logic, zero referee logic, zero domain vocabulary, and zero
imports from ``apedp_referee``, ``engine``, ``referee``, ``structure_hunter``,
``empty_space``, or ``interval_ode`` (``AGENTS.md §1.1``).
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

LoopVerdict = Literal[
    "CERTIFIED_HYPOTHESIS",
    "HYPOTHESIS_CLASS_NARROWED",
    "STRUCTURE_AND_EMPTY_DISCOVERED",
    "UNRESOLVED",
    "REFUSED",
]
LoopRefusal = Literal["CONTRACT_TAMPERED", "ANCILLA_CONTAMINATION", "INVALID_CONTRACT"]


def _canon_float(v: float) -> str:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError("non-finite float in discovery loop contract")
    if fv == 0.0:
        fv = 0.0
    return fv.hex()


def canonical_query_hash(channel_id: str, query_coords: Sequence[float | int | str]) -> str:
    """Deterministic SHA-256 hash of a query site for strict fresh-ancilla firewalling."""
    parts = [f"ch:{channel_id}"]
    for v in query_coords:
        if isinstance(v, bool):
            parts.append(f"b:{int(v)}")
        elif isinstance(v, int):
            parts.append(f"i:{v}")
        elif isinstance(v, float):
            parts.append(f"f:{_canon_float(v)}")
        else:
            parts.append(f"s:{v}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HypothesisPrediction:
    """Pre-committed interval prediction for one candidate hypothesis on one fresh channel."""

    hypothesis_id: str
    channel_id: str
    interval_lo: float
    interval_hi: float
    predicted_mean: float

    def __post_init__(self) -> None:
        if not self.hypothesis_id or not self.channel_id:
            raise ValueError("hypothesis_id and channel_id must be nonempty")
        if not all(math.isfinite(v) for v in (self.interval_lo, self.interval_hi, self.predicted_mean)):
            raise ValueError("predictions must be finite")
        if self.interval_lo > self.interval_hi:
            raise ValueError("reversed interval prediction")


@dataclass(frozen=True)
class FreshObservation:
    """One fresh-ancilla measurement obtained strictly after proposal commitment."""

    channel_id: str
    query_coords: tuple[float | int | str, ...]
    value: float
    noise_bound: float
    noise_sd: float

    def __post_init__(self) -> None:
        if not self.channel_id:
            raise ValueError("channel_id must be nonempty")
        if not all(math.isfinite(v) for v in (self.value, self.noise_bound, self.noise_sd)):
            raise ValueError("observation values must be finite")
        if self.noise_bound < 0.0 or self.noise_sd <= 0.0:
            raise ValueError("noise_bound >= 0 and noise_sd > 0 required")


@dataclass(frozen=True)
class LoopConfig:
    """Configuration for closed-loop proof-carrying discovery."""

    alpha: float = 0.05
    bias_bound: float = 0.0
    max_fresh_rounds: int = 8

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if not math.isfinite(self.bias_bound) or self.bias_bound < 0.0:
            raise ValueError("bias_bound must be finite and >= 0")
        if self.max_fresh_rounds < 1:
            raise ValueError("max_fresh_rounds must be >= 1")


@dataclass(frozen=True)
class DiscoveryProposalContract:
    """Immutable SHA-256-sealed proposal contract handed from engine to isolated referee."""

    contract_sha256: str
    candidate_ids: tuple[str, ...]
    predictions: tuple[HypothesisPrediction, ...]
    seen_query_hashes: frozenset[str]
    structure_summary: str
    empty_space_summary: str
    experiment_plan_sha256: str | None
    alpha: float
    bias_bound: float


@dataclass(frozen=True)
class HypothesisAdjudication:
    """Independent referee verdict on one candidate hypothesis."""

    hypothesis_id: str
    interval_consistent: bool
    falsified_channels: tuple[str, ...]
    eprocess_log_wealth_vs_best: float


@dataclass(frozen=True)
class DiscoveryCertificate:
    """Immutable SHA-256-sealed final referee certificate (never claims unproven physical truth)."""

    certificate_sha256: str
    contract_sha256: str
    verdict: LoopVerdict
    refusal_reason: LoopRefusal | None
    surviving_ids: tuple[str, ...]
    certified_winner: str | None
    adjudications: tuple[HypothesisAdjudication, ...]
    fresh_observations_used: int
    eprocess_rejected_rivals: bool
    detail: str
    physical_truth_claimed: bool = False


def _proposal_payload(
    *,
    candidate_ids: tuple[str, ...],
    predictions: tuple[HypothesisPrediction, ...],
    seen_query_hashes: frozenset[str],
    structure_summary: str,
    empty_space_summary: str,
    experiment_plan_sha256: str | None,
    alpha: float,
    bias_bound: float,
) -> dict[str, Any]:
    return {
        "candidate_ids": list(candidate_ids),
        "predictions": [
            {
                "hypothesis_id": p.hypothesis_id,
                "channel_id": p.channel_id,
                "interval_lo": _canon_float(p.interval_lo),
                "interval_hi": _canon_float(p.interval_hi),
                "predicted_mean": _canon_float(p.predicted_mean),
            }
            for p in predictions
        ],
        "seen_query_hashes": sorted(seen_query_hashes),
        "structure_summary": structure_summary,
        "empty_space_summary": empty_space_summary,
        "experiment_plan_sha256": experiment_plan_sha256,
        "alpha": _canon_float(alpha),
        "bias_bound": _canon_float(bias_bound),
    }


def seal_proposal_contract(
    *,
    candidate_ids: tuple[str, ...],
    predictions: tuple[HypothesisPrediction, ...],
    seen_query_hashes: frozenset[str],
    structure_summary: str,
    empty_space_summary: str,
    experiment_plan_sha256: str | None,
    alpha: float,
    bias_bound: float,
) -> DiscoveryProposalContract:
    payload = _proposal_payload(
        candidate_ids=candidate_ids,
        predictions=predictions,
        seen_query_hashes=seen_query_hashes,
        structure_summary=structure_summary,
        empty_space_summary=empty_space_summary,
        experiment_plan_sha256=experiment_plan_sha256,
        alpha=alpha,
        bias_bound=bias_bound,
    )
    sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return DiscoveryProposalContract(
        contract_sha256=sha,
        candidate_ids=candidate_ids,
        predictions=predictions,
        seen_query_hashes=seen_query_hashes,
        structure_summary=structure_summary,
        empty_space_summary=empty_space_summary,
        experiment_plan_sha256=experiment_plan_sha256,
        alpha=alpha,
        bias_bound=bias_bound,
    )


def verify_proposal_contract(contract: DiscoveryProposalContract) -> bool:
    recomputed = seal_proposal_contract(
        candidate_ids=contract.candidate_ids,
        predictions=contract.predictions,
        seen_query_hashes=contract.seen_query_hashes,
        structure_summary=contract.structure_summary,
        empty_space_summary=contract.empty_space_summary,
        experiment_plan_sha256=contract.experiment_plan_sha256,
        alpha=contract.alpha,
        bias_bound=contract.bias_bound,
    )
    return recomputed.contract_sha256 == contract.contract_sha256
