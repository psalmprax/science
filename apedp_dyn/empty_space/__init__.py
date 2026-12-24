"""Target-agnostic ``OBSERVATIONALLY_EMPTY`` negative-space atlas and active probing bridge.

Status: experimental

Provides strict proposer/referee separation (``AGENTS.md §1.1``):
- ``contract.py``: pure immutable SHA-256-sealed contract types (stdlib/NumPy only).
- ``atlas.py``: Split-A proposer (imports only ``contract.py``).
- ``atlas_referee.py``: isolated Split-B auditor & ``ActiveProbeBridge`` reusing
  ``report_share.upper_bound`` and ``AdaptiveEProcess``.
"""
from __future__ import annotations

from apedp_dyn.empty_space.atlas import propose_negative_space, query_region, split_records
from apedp_dyn.empty_space.atlas_referee import ActiveProbeBridge, audit_negative_space
from apedp_dyn.empty_space.contract import (
    AtlasConfig,
    AtlasVerdict,
    AuditCellStatus,
    DiscreteCellHypothesis,
    NegativeSpaceAuditResult,
    NegativeSpaceContract,
    OrdinalAxisKnots,
    OrdinalGeometry,
    OrdinalRegionHypothesis,
    PassiveVerdict,
    ProbeConfig,
    ProbeRegionResult,
    ProbeStatus,
    RefusalReason,
    RegionAudit,
    SlotKind,
    SlotValue,
    TailDiagnostic,
    build_ordinal_knots,
    canonical_coord_hash,
    canonical_row_hash,
    config_hash,
    invert_copula,
    map_to_copula,
    seal_contract,
    verify_contract_sha256,
)

__all__ = [
    "ActiveProbeBridge",
    "AtlasConfig",
    "AtlasVerdict",
    "AuditCellStatus",
    "DiscreteCellHypothesis",
    "NegativeSpaceAuditResult",
    "NegativeSpaceContract",
    "OrdinalAxisKnots",
    "OrdinalGeometry",
    "OrdinalRegionHypothesis",
    "PassiveVerdict",
    "ProbeConfig",
    "ProbeRegionResult",
    "ProbeStatus",
    "RefusalReason",
    "RegionAudit",
    "SlotKind",
    "SlotValue",
    "TailDiagnostic",
    "audit_negative_space",
    "build_ordinal_knots",
    "canonical_coord_hash",
    "canonical_row_hash",
    "config_hash",
    "invert_copula",
    "map_to_copula",
    "propose_negative_space",
    "query_region",
    "seal_contract",
    "split_records",
    "verify_contract_sha256",
]
