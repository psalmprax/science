"""Step-0 distribution-free residue-stagger and structural-cliff discovery.

Status: experimental

Provides strict proposer/referee separation (``AGENTS.md §1.1``):
- ``contract.py``: immutable SHA-256-sealed contract types (zero logic).
- ``cliff_stagger.py``: Split-A proposer (imports only ``contract.py``).
- ``cliff_referee.py``: isolated Split-B auditor (imports only ``contract.py``).
"""
from __future__ import annotations

from apedp_dyn.structure_hunter.cliff_referee import audit_structure_contract
from apedp_dyn.structure_hunter.cliff_stagger import propose_structures, split_records
from apedp_dyn.structure_hunter.contract import (
    CliffHypothesis,
    HunterConfig,
    HypothesisAudit,
    HypothesisKind,
    RefusalReason,
    StaggerHypothesis,
    StructureAuditResult,
    StructureContract,
    VerdictKind,
    canonical_coord_hash,
    canonical_row_hash,
    config_hash,
    seal_contract,
    verify_contract_sha256,
)

__all__ = [
    "CliffHypothesis",
    "HunterConfig",
    "HypothesisAudit",
    "HypothesisKind",
    "RefusalReason",
    "StaggerHypothesis",
    "StructureAuditResult",
    "StructureContract",
    "VerdictKind",
    "audit_structure_contract",
    "canonical_coord_hash",
    "canonical_row_hash",
    "config_hash",
    "propose_structures",
    "seal_contract",
    "split_records",
    "verify_contract_sha256",
]
