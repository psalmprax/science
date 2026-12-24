"""Pure contract types, tagged hashing, copula knot mapping, and SHA-256 sealing.

Status: experimental

Zero proposer logic, zero referee logic, zero physics/chemistry vocabulary,
and zero imports from ``apedp_referee``, ``atlas``, or ``atlas_referee``
(``AGENTS.md §1.1``).

Note: ``FORBIDDEN_HARD`` does NOT exist in the passive type system. Passive
observations can at most certify ``OBSERVATIONALLY_EMPTY`` or ``DEPLETED_SOFT``
(or abstain with ``UNCOVERED``). Upgrading an empty region to
``INTERVENTIONALLY_REFUTED`` or ``PROBE_CONFIRMED_EMPTY`` requires fresh active
probes through ``ActiveProbeBridge``.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

SlotValue = str | int | float
SlotKind = Literal["label", "ordinal"]
PassiveVerdict = Literal["ALLOWED", "OBSERVATIONALLY_EMPTY", "DEPLETED_SOFT", "UNCOVERED"]
AuditCellStatus = Literal["OBSERVATIONALLY_EMPTY", "DEPLETED_SOFT", "REJECTED", "UNCOVERED"]
OrdinalGeometry = Literal["INTERIOR_HOLE", "ISLAND_GAP", "EXTERIOR_COPULA_VOID"]
ProbeStatus = Literal["INTERVENTIONALLY_REFUTED", "PROBE_CONFIRMED_EMPTY", "UNRESOLVED"]
RefusalReason = Literal["CONTRACT_TAMPERED", "SPLIT_CONTAMINATION", "INVALID_CONTRACT"]
AtlasVerdict = Literal["CERTIFIED", "NO_EMPTY_SPACE_FOUND", "INSUFFICIENT_POWER", "REFUSED"]


def _canon_float(value: float) -> str:
    v = float(value)
    if v == 0.0:
        v = 0.0
    return v.hex()


def canonical_value_tag(value: SlotValue) -> str:
    """Collision-free typed tag so ``True``, ``1``, ``1.0``, and ``'1'`` never collide."""
    if isinstance(value, bool):
        return f"b:{int(value)}"
    if isinstance(value, int):
        return f"i:{value}"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("slot float value must be finite")
        return f"f:{_canon_float(value)}"
    return f"s:{value}"


def normalize_record(row: Sequence[SlotValue], slot_kinds: tuple[SlotKind, ...]) -> tuple[SlotValue, ...]:
    """Validate width/types and normalize ``ordinal`` slots to canonical finite ``float``."""
    if len(row) != len(slot_kinds):
        raise ValueError("every record must match len(slot_kinds)")
    out: list[SlotValue] = []
    for val, kind in zip(row, slot_kinds, strict=True):
        if kind == "ordinal":
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError("ordinal slot values must be numeric (non-bool)")
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError("ordinal slot values must be finite")
            out.append(0.0 if fv == 0.0 else fv)
        else:
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError("label float values must be finite")
            out.append(val)
    return tuple(out)


def canonical_row_hash(row: Sequence[SlotValue], row_index: int | None = None) -> str:
    """Deterministic SHA-256 digest of a typed record (optionally tagged with sample id)."""
    prefix = "" if row_index is None else f"idx:{row_index}|"
    payload = prefix + "|".join(canonical_value_tag(v) for v in row)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_coord_hash(row: Sequence[SlotValue], axes: tuple[int, ...]) -> str:
    """Deterministic SHA-256 digest of the typed values on ``axes``."""
    payload = "|".join(canonical_value_tag(row[ax]) for ax in axes)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash_discrete_value(value: SlotValue) -> float:
    """Deterministic numeric encoding of a discrete slot for e-process tagging."""
    digest = hashlib.sha256(canonical_value_tag(value).encode("utf-8")).digest()
    return float(int.from_bytes(digest[:8], "big") % (2**52))


@dataclass(frozen=True)
class AtlasConfig:
    """Configuration for target-agnostic negative-space discovery."""

    alpha: float = 0.05
    max_label_arity: int = 3
    max_label_card: int = 12
    max_triple_cells: int = 512
    ordinal_bins: int = 10
    min_cond_n: int = 12
    min_ordinal_n: int = 50
    min_expected: float = 10.0
    min_expected_propose: float = 5.0
    depletion_ratio: float = 0.50
    empty_rate_max: float = 0.10
    max_regions: int = 32
    seed: int = 0

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if self.max_label_arity not in (2, 3):
            raise ValueError("max_label_arity must be 2 or 3")
        if self.max_label_card < 2:
            raise ValueError("max_label_card must be >= 2")
        if self.max_triple_cells < 8:
            raise ValueError("max_triple_cells must be >= 8")
        if self.ordinal_bins < 4:
            raise ValueError("ordinal_bins must be >= 4")
        if self.min_cond_n < 4:
            raise ValueError("min_cond_n must be >= 4")
        if self.min_ordinal_n < 20:
            raise ValueError("min_ordinal_n must be >= 20")
        if self.min_expected <= 0.0 or self.min_expected_propose <= 0.0:
            raise ValueError("expected count thresholds must be > 0")
        if not (0.0 < self.depletion_ratio < 1.0):
            raise ValueError("depletion_ratio must lie in (0, 1)")
        if not (0.0 < self.empty_rate_max < 1.0):
            raise ValueError("empty_rate_max must lie in (0, 1)")
        if self.max_regions < 1:
            raise ValueError("max_regions must be >= 1")


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for active fresh-ancilla disambiguation probing."""

    alpha: float = 0.05
    null_rate: float = 0.05
    empty_rate_max: float = 0.10
    budget_per_region: int = 50
    max_regions: int = 4
    allow_repeat_coord: bool = True
    sampling_mode: Literal["random", "low_discrepancy"] = "random"

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if not (0.0 < self.null_rate < 1.0):
            raise ValueError("null_rate must lie in (0, 1)")
        if not (0.0 < self.empty_rate_max < 1.0):
            raise ValueError("empty_rate_max must lie in (0, 1)")
        if self.budget_per_region < 1 or self.max_regions < 1:
            raise ValueError("budget_per_region and max_regions must be >= 1")
        if self.sampling_mode not in ("random", "low_discrepancy"):
            raise ValueError("sampling_mode must be 'random' or 'low_discrepancy'")


@dataclass(frozen=True)
class OrdinalAxisKnots:
    """Frozen Split-A empirical CDF knots mapping an ordinal axis monotonically to ``[0, 1]``."""

    axis_index: int
    values: tuple[float, ...]
    probs: tuple[float, ...]


def build_ordinal_knots(axis_index: int, vals: np.ndarray) -> OrdinalAxisKnots:
    """Construct monotone mid-rank empirical CDF knots from Split-A values."""
    arr: np.ndarray = np.sort(np.asarray(vals, dtype=float))
    uniq, counts = np.unique(arr, return_counts=True)
    cum: np.ndarray = np.cumsum(counts, dtype=float)
    n = float(arr.size)
    mid_probs = (cum - 0.5 * counts) / max(n, 1.0)
    return OrdinalAxisKnots(
        axis_index=axis_index,
        values=tuple(float(v) for v in uniq),
        probs=tuple(float(p) for p in mid_probs),
    )


def map_to_copula(knots: OrdinalAxisKnots, values: np.ndarray) -> np.ndarray:
    """Map raw ordinal values monotonically into ``[0, 1]`` using frozen Split-A knots."""
    xs: np.ndarray = np.asarray(knots.values, dtype=float)
    ps: np.ndarray = np.asarray(knots.probs, dtype=float)
    out: np.ndarray = np.interp(np.asarray(values, dtype=float), xs, ps, left=0.0, right=1.0)
    return out


def invert_copula(knots: OrdinalAxisKnots, probs: np.ndarray) -> np.ndarray:
    """Invert copula probabilities back to raw ordinal coordinates using frozen Split-A knots."""
    xs: np.ndarray = np.asarray(knots.values, dtype=float)
    ps: np.ndarray = np.asarray(knots.probs, dtype=float)
    out: np.ndarray = np.interp(np.asarray(probs, dtype=float), ps, xs, left=float(xs[0]), right=float(xs[-1]))
    return out


@dataclass(frozen=True)
class DiscreteCellHypothesis:
    """Proposed discrete empty or depleted combination over nominal label slots."""

    region_id: str
    axes: tuple[int, ...]
    values: tuple[SlotValue, ...]
    cond_axes: tuple[int, ...]
    cond_values: tuple[SlotValue, ...]
    target_axis: int
    target_value: SlotValue
    split_a_count: int
    split_a_cond_n: int
    split_a_expected: float


@dataclass(frozen=True)
class OrdinalRegionHypothesis:
    """Proposed 2D ordinal empty or depleted rectangle in frozen copula coordinates."""

    region_id: str
    axes: tuple[int, int]
    u_bounds: tuple[float, float]
    v_bounds: tuple[float, float]
    geometry: OrdinalGeometry
    split_a_count: int
    split_a_copula_expected: float
    split_a_product_expected: float
    split_a_spearman: float


@dataclass(frozen=True)
class TailDiagnostic:
    """Off-diagonal correlated tail void reported strictly as ``UNCOVERED`` (outside Bonferroni)."""

    region_id: str
    axes: tuple[int, int]
    u_bounds: tuple[float, float]
    v_bounds: tuple[float, float]
    split_a_count: int
    split_b_count: int | None
    marginal_expected: float
    copula_expected_hi: float
    status: Literal["UNCOVERED"] = "UNCOVERED"
    reason: Literal["EXTERIOR_CORRELATED_TAIL"] = "EXTERIOR_CORRELATED_TAIL"


@dataclass(frozen=True)
class NegativeSpaceContract:
    """Immutable SHA-256-sealed Split-A hypothesis contract for negative-space discovery."""

    contract_sha256: str
    slot_kinds: tuple[SlotKind, ...]
    active_axes: tuple[int, ...]
    has_ordinal: bool
    split_a_count: int
    split_a_hashes: frozenset[str]
    split_a_coord_hashes: frozenset[str]
    ordinal_knots: tuple[OrdinalAxisKnots, ...]
    discrete_cells: tuple[DiscreteCellHypothesis, ...]
    ordinal_regions: tuple[OrdinalRegionHypothesis, ...]
    marginal_tail_candidates: tuple[TailDiagnostic, ...]
    abstention_reason: str | None
    config_digest: str


@dataclass(frozen=True)
class RegionAudit:
    """Independent Split-B certification record for one discrete cell or ordinal rectangle."""

    region_id: str
    kind: Literal["DISCRETE", "ORDINAL"]
    axes: tuple[int, ...]
    geometry: OrdinalGeometry | None
    status: AuditCellStatus
    split_a_count: int
    split_b_count: int
    n_denom: int
    observed_upper: float
    baseline_lower: float
    expected_lower: float
    bonferroni_alpha: float
    note: str | None = None


@dataclass(frozen=True)
class NegativeSpaceAuditResult:
    """Independent Split-B referee verdict (stores Split-B hashes only, zero raw values)."""

    verdict: AtlasVerdict
    refusal_reason: RefusalReason | None
    contract_sha256: str
    split_b_count: int
    split_b_hashes: frozenset[str]
    split_b_coord_hashes: frozenset[str]
    region_audits: tuple[RegionAudit, ...]
    tail_diagnostics: tuple[TailDiagnostic, ...]
    detail: str


@dataclass(frozen=True)
class ProbeRegionResult:
    """Result of active fresh-ancilla probing against one empty-space region."""

    region_id: str
    status: ProbeStatus
    probes_used: int
    hits: int
    upper_bound: float
    eprocess_log_wealth: float
    eprocess_rejected: bool
    note: str | None = None


def config_hash(config: AtlasConfig) -> str:
    """Digest of Split-A proposal and audit parameters sealed into a contract."""
    payload = {
        "alpha": _canon_float(config.alpha),
        "max_label_arity": config.max_label_arity,
        "max_label_card": config.max_label_card,
        "max_triple_cells": config.max_triple_cells,
        "ordinal_bins": config.ordinal_bins,
        "min_cond_n": config.min_cond_n,
        "min_ordinal_n": config.min_ordinal_n,
        "min_expected": _canon_float(config.min_expected),
        "min_expected_propose": _canon_float(config.min_expected_propose),
        "depletion_ratio": _canon_float(config.depletion_ratio),
        "empty_rate_max": _canon_float(config.empty_rate_max),
        "max_regions": config.max_regions,
        "seed": config.seed,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _contract_payload(
    *,
    slot_kinds: tuple[SlotKind, ...],
    active_axes: tuple[int, ...],
    has_ordinal: bool,
    split_a_count: int,
    split_a_hashes: frozenset[str],
    split_a_coord_hashes: frozenset[str],
    ordinal_knots: tuple[OrdinalAxisKnots, ...],
    discrete_cells: tuple[DiscreteCellHypothesis, ...],
    ordinal_regions: tuple[OrdinalRegionHypothesis, ...],
    marginal_tail_candidates: tuple[TailDiagnostic, ...],
    abstention_reason: str | None,
    config_digest: str,
) -> dict[str, Any]:
    return {
        "slot_kinds": list(slot_kinds),
        "active_axes": list(active_axes),
        "has_ordinal": has_ordinal,
        "split_a_count": split_a_count,
        "split_a_hashes": sorted(split_a_hashes),
        "split_a_coord_hashes": sorted(split_a_coord_hashes),
        "config_digest": config_digest,
        "abstention_reason": abstention_reason,
        "ordinal_knots": [
            {
                "axis_index": k.axis_index,
                "values": [_canon_float(v) for v in k.values],
                "probs": [_canon_float(p) for p in k.probs],
            }
            for k in ordinal_knots
        ],
        "discrete_cells": [
            {
                "region_id": c.region_id,
                "axes": list(c.axes),
                "values": [canonical_value_tag(v) for v in c.values],
                "cond_axes": list(c.cond_axes),
                "cond_values": [canonical_value_tag(v) for v in c.cond_values],
                "target_axis": c.target_axis,
                "target_value": canonical_value_tag(c.target_value),
                "split_a_count": c.split_a_count,
                "split_a_cond_n": c.split_a_cond_n,
                "split_a_expected": _canon_float(c.split_a_expected),
            }
            for c in discrete_cells
        ],
        "ordinal_regions": [
            {
                "region_id": r.region_id,
                "axes": list(r.axes),
                "u_bounds": [_canon_float(r.u_bounds[0]), _canon_float(r.u_bounds[1])],
                "v_bounds": [_canon_float(r.v_bounds[0]), _canon_float(r.v_bounds[1])],
                "geometry": r.geometry,
                "split_a_count": r.split_a_count,
                "split_a_copula_expected": _canon_float(r.split_a_copula_expected),
                "split_a_product_expected": _canon_float(r.split_a_product_expected),
                "split_a_spearman": _canon_float(r.split_a_spearman),
            }
            for r in ordinal_regions
        ],
        "marginal_tail_candidates": [
            {
                "region_id": t.region_id,
                "axes": list(t.axes),
                "u_bounds": [_canon_float(t.u_bounds[0]), _canon_float(t.u_bounds[1])],
                "v_bounds": [_canon_float(t.v_bounds[0]), _canon_float(t.v_bounds[1])],
                "split_a_count": t.split_a_count,
                "split_b_count": t.split_b_count,
                "marginal_expected": _canon_float(t.marginal_expected),
                "copula_expected_hi": _canon_float(t.copula_expected_hi),
                "status": t.status,
                "reason": t.reason,
            }
            for t in marginal_tail_candidates
        ],
    }


def seal_contract(
    *,
    slot_kinds: tuple[SlotKind, ...],
    active_axes: tuple[int, ...],
    has_ordinal: bool,
    split_a_count: int,
    split_a_hashes: frozenset[str],
    split_a_coord_hashes: frozenset[str],
    ordinal_knots: tuple[OrdinalAxisKnots, ...],
    discrete_cells: tuple[DiscreteCellHypothesis, ...],
    ordinal_regions: tuple[OrdinalRegionHypothesis, ...],
    marginal_tail_candidates: tuple[TailDiagnostic, ...],
    abstention_reason: str | None,
    config_digest: str,
) -> NegativeSpaceContract:
    """Create an immutable SHA-256-sealed ``NegativeSpaceContract``."""
    payload = _contract_payload(
        slot_kinds=slot_kinds,
        active_axes=active_axes,
        has_ordinal=has_ordinal,
        split_a_count=split_a_count,
        split_a_hashes=split_a_hashes,
        split_a_coord_hashes=split_a_coord_hashes,
        ordinal_knots=ordinal_knots,
        discrete_cells=discrete_cells,
        ordinal_regions=ordinal_regions,
        marginal_tail_candidates=marginal_tail_candidates,
        abstention_reason=abstention_reason,
        config_digest=config_digest,
    )
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return NegativeSpaceContract(
        contract_sha256=digest,
        slot_kinds=slot_kinds,
        active_axes=active_axes,
        has_ordinal=has_ordinal,
        split_a_count=split_a_count,
        split_a_hashes=split_a_hashes,
        split_a_coord_hashes=split_a_coord_hashes,
        ordinal_knots=ordinal_knots,
        discrete_cells=discrete_cells,
        ordinal_regions=ordinal_regions,
        marginal_tail_candidates=marginal_tail_candidates,
        abstention_reason=abstention_reason,
        config_digest=config_digest,
    )


def verify_contract_sha256(contract: NegativeSpaceContract) -> bool:
    """Return ``True`` iff ``contract.contract_sha256`` matches its canonical payload."""
    recomputed = seal_contract(
        slot_kinds=contract.slot_kinds,
        active_axes=contract.active_axes,
        has_ordinal=contract.has_ordinal,
        split_a_count=contract.split_a_count,
        split_a_hashes=contract.split_a_hashes,
        split_a_coord_hashes=contract.split_a_coord_hashes,
        ordinal_knots=contract.ordinal_knots,
        discrete_cells=contract.discrete_cells,
        ordinal_regions=contract.ordinal_regions,
        marginal_tail_candidates=contract.marginal_tail_candidates,
        abstention_reason=contract.abstention_reason,
        config_digest=contract.config_digest,
    )
    return recomputed.contract_sha256 == contract.contract_sha256


def numeric_coord_tag(coord: Sequence[SlotValue]) -> tuple[float, ...]:
    """Encode arbitrary typed coordinate tuple deterministically into floats."""
    out: list[float] = []
    for v in coord:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(float(v))
        else:
            out.append(_hash_discrete_value(v))
    return tuple(out)
