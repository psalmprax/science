"""Pure contract types and SHA-256 sealing for Step-0 structure hunting.

Status: experimental

Contains zero proposer logic, zero referee logic, and zero imports from
``apedp_referee`` or either side of the Split-A / Split-B firewall so that
``cliff_stagger.py`` and ``cliff_referee.py`` remain strictly isolated
(``AGENTS.md §1.1``).
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

HypothesisKind = Literal["LEVEL", "SLOPE_KINK", "DISPERSION_SHIFT"]
VerdictKind = Literal["CERTIFIED", "NO_STRUCTURE_FOUND", "INSUFFICIENT_POWER", "REFUSED"]
RefusalReason = Literal["CONTRACT_TAMPERED", "SPLIT_CONTAMINATION", "INVALID_CONTRACT"]


def _canon_float(value: float) -> str:
    """Canonical IEEE-754 hex string mapping ``-0.0`` to ``0.0``."""
    v = float(value)
    if v == 0.0:
        v = 0.0
    return v.hex()


def canonical_row_hash(row: Sequence[float]) -> str:
    """Deterministic SHA-256 digest of a numeric observation row."""
    payload = "|".join(_canon_float(x) for x in row)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_coord_hash(row: Sequence[float], ordinal_axes: tuple[int, ...]) -> str:
    """Deterministic SHA-256 digest of a row's coordinate tuple on ``ordinal_axes``."""
    payload = "|".join(_canon_float(row[ax]) for ax in ordinal_axes)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class HunterConfig:
    """Opaque configuration for distribution-free stagger and cliff discovery.

    Note: ``alpha`` stays caller-supplied while this module is ``experimental``;
    any promotion requires moving thresholds into
    ``specifications/discovery_checks_additions_v1.json`` (``AGENTS.md §1.3``).
    """

    alpha: float = 0.05
    m_max: int = 8
    min_side_n: int = 12
    max_cliffs: int = 8
    block_len: int = 4
    n_permutations: int = 3999
    seed: int = 0
    lattice_tol: float = 1e-6
    max_stagger_dim: int = 2
    max_pair_modulus: int = 4

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if self.m_max < 2:
            raise ValueError("m_max must be >= 2")
        if self.min_side_n < 4:
            raise ValueError("min_side_n must be >= 4")
        if self.max_cliffs < 1:
            raise ValueError("max_cliffs must be >= 1")
        if self.block_len < 1:
            raise ValueError("block_len must be >= 1")
        if self.n_permutations < 99:
            raise ValueError("n_permutations must be >= 99")
        if self.max_stagger_dim not in (1, 2):
            raise ValueError("max_stagger_dim must be 1 or 2")
        if self.max_pair_modulus < 2:
            raise ValueError("max_pair_modulus must be >= 2")
        if self.lattice_tol <= 0.0:
            raise ValueError("lattice_tol must be > 0")


@dataclass(frozen=True)
class StaggerHypothesis:
    """Proposed discrete lattice residue stratification over opaque axis indices."""

    axis_indices: tuple[int, ...]
    moduli: tuple[int, ...]
    lattice_steps: tuple[float, ...]
    anchor_values: tuple[float, ...]
    effect_size: float


@dataclass(frozen=True)
class CliffHypothesis:
    """Proposed structural break along one opaque ordinal axis."""

    axis_index: int
    split_value: float
    kind: HypothesisKind
    half_window: float
    strata_axes: tuple[int, ...] = ()
    strata_moduli: tuple[int, ...] = ()
    strata_steps: tuple[float, ...] = ()
    strata_anchors: tuple[float, ...] = ()
    score: float = 0.0


@dataclass(frozen=True)
class StructureContract:
    """Immutable SHA-256-sealed hypothesis contract emitted from Split A only."""

    contract_sha256: str
    ordinal_axes: tuple[int, ...]
    response_axis: int
    split_a_hashes: frozenset[str]
    split_a_coord_hashes: frozenset[str]
    staggers: tuple[StaggerHypothesis, ...]
    cliffs: tuple[CliffHypothesis, ...]
    abstention_reason: str | None
    config_digest: str
    split_a_count: int


@dataclass(frozen=True)
class HypothesisAudit:
    """Independent Split-B verification outcome for a single hypothesis."""

    category: Literal["STAGGER", "LEVEL", "SLOPE_KINK", "DISPERSION_SHIFT"]
    axis_indices: tuple[int, ...]
    location: float | None
    moduli: tuple[int, ...]
    n_effective: int
    statistic: float
    p_value: float
    e_value: float
    bonferroni_threshold: float
    certified: bool
    rank_invariant: bool | None = None
    walk_null_p_value: float | None = None
    note: str | None = None


@dataclass(frozen=True)
class StructureAuditResult:
    """Independent Split-B referee verdict for a ``StructureContract``."""

    verdict: VerdictKind
    refusal_reason: RefusalReason | None
    stagger_audits: tuple[HypothesisAudit, ...]
    cliff_audits: tuple[HypothesisAudit, ...]
    dispersion_only_flags: tuple[HypothesisAudit, ...]
    split_b_count: int
    detail: str


def _contract_payload(
    *,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    split_a_hashes: frozenset[str],
    split_a_coord_hashes: frozenset[str],
    staggers: tuple[StaggerHypothesis, ...],
    cliffs: tuple[CliffHypothesis, ...],
    abstention_reason: str | None,
    config_digest: str,
    split_a_count: int,
) -> dict[str, Any]:
    return {
        "ordinal_axes": list(ordinal_axes),
        "response_axis": response_axis,
        "split_a_count": split_a_count,
        "split_a_hashes": sorted(split_a_hashes),
        "split_a_coord_hashes": sorted(split_a_coord_hashes),
        "config_digest": config_digest,
        "abstention_reason": abstention_reason,
        "staggers": [
            {
                "axis_indices": list(s.axis_indices),
                "moduli": list(s.moduli),
                "lattice_steps": [_canon_float(v) for v in s.lattice_steps],
                "anchor_values": [_canon_float(v) for v in s.anchor_values],
                "effect_size": _canon_float(s.effect_size),
            }
            for s in staggers
        ],
        "cliffs": [
            {
                "axis_index": c.axis_index,
                "split_value": _canon_float(c.split_value),
                "kind": c.kind,
                "half_window": _canon_float(c.half_window),
                "strata_axes": list(c.strata_axes),
                "strata_moduli": list(c.strata_moduli),
                "strata_steps": [_canon_float(v) for v in c.strata_steps],
                "strata_anchors": [_canon_float(v) for v in c.strata_anchors],
                "score": _canon_float(c.score),
            }
            for c in cliffs
        ],
    }


def config_hash(config: HunterConfig) -> str:
    """Digest of the Split-A proposal parameters recorded in a contract."""
    payload = {
        "m_max": config.m_max,
        "min_side_n": config.min_side_n,
        "max_cliffs": config.max_cliffs,
        "seed": config.seed,
        "lattice_tol": _canon_float(config.lattice_tol),
        "max_stagger_dim": config.max_stagger_dim,
        "max_pair_modulus": config.max_pair_modulus,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def seal_contract(
    *,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    split_a_hashes: frozenset[str],
    split_a_coord_hashes: frozenset[str],
    staggers: tuple[StaggerHypothesis, ...],
    cliffs: tuple[CliffHypothesis, ...],
    abstention_reason: str | None,
    config_digest: str,
    split_a_count: int,
) -> StructureContract:
    """Construct an immutable SHA-256-sealed ``StructureContract``."""
    payload = _contract_payload(
        ordinal_axes=ordinal_axes,
        response_axis=response_axis,
        split_a_hashes=split_a_hashes,
        split_a_coord_hashes=split_a_coord_hashes,
        staggers=staggers,
        cliffs=cliffs,
        abstention_reason=abstention_reason,
        config_digest=config_digest,
        split_a_count=split_a_count,
    )
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return StructureContract(
        contract_sha256=digest,
        ordinal_axes=ordinal_axes,
        response_axis=response_axis,
        split_a_hashes=split_a_hashes,
        split_a_coord_hashes=split_a_coord_hashes,
        staggers=staggers,
        cliffs=cliffs,
        abstention_reason=abstention_reason,
        config_digest=config_digest,
        split_a_count=split_a_count,
    )


def verify_contract_sha256(contract: StructureContract) -> bool:
    """Return ``True`` iff ``contract.contract_sha256`` matches its canonical payload."""
    recomputed = seal_contract(
        ordinal_axes=contract.ordinal_axes,
        response_axis=contract.response_axis,
        split_a_hashes=contract.split_a_hashes,
        split_a_coord_hashes=contract.split_a_coord_hashes,
        staggers=contract.staggers,
        cliffs=contract.cliffs,
        abstention_reason=contract.abstention_reason,
        config_digest=contract.config_digest,
        split_a_count=contract.split_a_count,
    )
    return recomputed.contract_sha256 == contract.contract_sha256
