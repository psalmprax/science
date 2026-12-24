"""Closed-loop proof-carrying zero-prior scientific discovery engine.

Status: experimental
"""
from __future__ import annotations

from apedp_dyn.discovery_loop.contract import (
    DiscoveryCertificate,
    DiscoveryProposalContract,
    FreshObservation,
    HypothesisAdjudication,
    HypothesisPrediction,
    LoopConfig,
    LoopRefusal,
    LoopVerdict,
    canonical_query_hash,
    seal_proposal_contract,
    verify_proposal_contract,
)
from apedp_dyn.discovery_loop.engine import ClosedLoopRun, run_closed_loop_discovery
from apedp_dyn.discovery_loop.referee import adjudicate_discovery

__all__ = [
    "ClosedLoopRun",
    "DiscoveryCertificate",
    "DiscoveryProposalContract",
    "FreshObservation",
    "HypothesisAdjudication",
    "HypothesisPrediction",
    "LoopConfig",
    "LoopRefusal",
    "LoopVerdict",
    "adjudicate_discovery",
    "canonical_query_hash",
    "run_closed_loop_discovery",
    "seal_proposal_contract",
    "verify_proposal_contract",
]
