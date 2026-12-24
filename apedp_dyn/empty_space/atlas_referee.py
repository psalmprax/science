"""Isolated Split-B referee and active-probe bridge for ``empty_space``.

Status: experimental

Strict ``AGENTS.md §1.1`` separation: imports ONLY ``contract.py``,
``apedp_dyn.discovery_l2.report_share.upper_bound``, and
``apedp_dyn.epistemic.fault_tolerant_eprocess.AdaptiveEProcess`` (+ stdlib,
NumPy, SciPy). Zero imports from ``atlas.py`` or ``apedp_referee``.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from scipy.stats import multivariate_normal, norm, spearmanr

from apedp_dyn.discovery_l2.report_share import upper_bound as cp_upper_bound
from apedp_dyn.empty_space.contract import (
    AtlasConfig,
    AtlasVerdict,
    AuditCellStatus,
    DiscreteCellHypothesis,
    NegativeSpaceAuditResult,
    NegativeSpaceContract,
    OrdinalRegionHypothesis,
    ProbeConfig,
    ProbeRegionResult,
    ProbeStatus,
    RegionAudit,
    SlotValue,
    TailDiagnostic,
    canonical_coord_hash,
    canonical_row_hash,
    canonical_value_tag,
    config_hash,
    invert_copula,
    map_to_copula,
    normalize_record,
    numeric_coord_tag,
    verify_contract_sha256,
)
from apedp_dyn.epistemic.fault_tolerant_eprocess import AdaptiveEProcess


def _cp_lower_bound(k: int, n: int, confidence: float) -> float:
    """Exact one-sided Clopper-Pearson lower bound by symmetry on ``report_share.upper_bound``."""
    if k < 0 or n < 0 or k > n:
        raise ValueError(f"invalid binomial count k={k}, n={n}")
    if n == 0 or k == 0:
        return 0.0
    ub = cp_upper_bound(n - k, n, confidence)
    if ub is None:
        return 0.0
    return float(max(0.0, 1.0 - ub))


def _copula_rect_prob(u0: float, u1: float, v0: float, v1: float, rho: float) -> float:
    if u1 <= u0 or v1 <= v0:
        return 0.0
    eps = 1e-6
    r = max(min(float(rho), 0.995), -0.995)
    if abs(r) < 1e-6:
        return max(0.0, (u1 - u0) * (v1 - v0))
    cov: np.ndarray = np.array([[1.0, r], [r, 1.0]], dtype=float)
    z_u0 = float(norm.ppf(max(min(u0, 1.0 - eps), eps)))
    z_u1 = float(norm.ppf(max(min(u1, 1.0 - eps), eps)))
    z_v0 = float(norm.ppf(max(min(v0, 1.0 - eps), eps)))
    z_v1 = float(norm.ppf(max(min(v1, 1.0 - eps), eps)))

    def _cdf(zu: float, zv: float, pu: float, pv: float) -> float:
        if pu <= 0.0 or pv <= 0.0:
            return 0.0
        if pu >= 1.0:
            return pv
        if pv >= 1.0:
            return pu
        return float(multivariate_normal.cdf([zu, zv], mean=[0.0, 0.0], cov=cov))

    prob = _cdf(z_u1, z_v1, u1, v1) - _cdf(z_u0, z_v1, u0, v1) - _cdf(z_u1, z_v0, u1, v0) + _cdf(z_u0, z_v0, u0, v0)
    return max(0.0, min(1.0, prob))


def _spearman_ci(raw_u: np.ndarray, raw_v: np.ndarray, alpha_tail: float) -> tuple[float, float]:
    """Bonett-Wright Fisher-z CI on Split-B Spearman ``rho_S``, mapped to Gaussian copula ``rho_G``."""
    n = raw_u.size
    r_raw = float(spearmanr(raw_u, raw_v).statistic)
    r = 0.0 if not math.isfinite(r_raw) else max(min(r_raw, 0.995), -0.995)
    se_z = math.sqrt((1.0 + 0.5 * r * r) / max(n - 3, 1))
    z_crit = float(norm.ppf(1.0 - alpha_tail))
    z_mid = math.atanh(r)
    rs_lo = max(min(math.tanh(z_mid - z_crit * se_z), 1.0), -1.0)
    rs_hi = max(min(math.tanh(z_mid + z_crit * se_z), 1.0), -1.0)
    rg_lo = max(min(2.0 * math.sin(math.pi * rs_lo / 6.0), 0.995), -0.995)
    rg_hi = max(min(2.0 * math.sin(math.pi * rs_hi / 6.0), 0.995), -0.995)
    return rg_lo, rg_hi


def _audit_discrete_cell(
    hyp: DiscreteCellHypothesis,
    rows: list[tuple[SlotValue, ...]],
    cfg: AtlasConfig,
    alpha_h: float,
) -> RegionAudit:
    n_b = len(rows)
    cond_tags = tuple(canonical_value_tag(v) for v in hyp.cond_values)
    tgt_tag = canonical_value_tag(hyp.target_value)
    n_cond = sum(
        1
        for r in rows
        if all(canonical_value_tag(r[ax]) == tv for ax, tv in zip(hyp.cond_axes, cond_tags, strict=True))
    )
    k_b = sum(
        1
        for r in rows
        if all(canonical_value_tag(r[ax]) == tv for ax, tv in zip(hyp.cond_axes, cond_tags, strict=True))
        and canonical_value_tag(r[hyp.target_axis]) == tgt_tag
    )
    if n_cond < cfg.min_cond_n:
        return RegionAudit(
            region_id=hyp.region_id,
            kind="DISCRETE",
            axes=hyp.axes,
            geometry=None,
            status="UNCOVERED",
            split_a_count=hyp.split_a_count,
            split_b_count=k_b,
            n_denom=n_cond,
            observed_upper=1.0,
            baseline_lower=0.0,
            expected_lower=0.0,
            bonferroni_alpha=alpha_h,
            note="LOW_COND_SUPPORT",
        )

    u_cond_opt = cp_upper_bound(k_b, n_cond, 1.0 - alpha_h / 2.0)
    u_cond = 1.0 if u_cond_opt is None else u_cond_opt
    c_target = sum(1 for r in rows if canonical_value_tag(r[hyp.target_axis]) == tgt_tag)
    if len(hyp.axes) == 2:
        l_base = _cp_lower_bound(c_target, n_b, 1.0 - alpha_h / 2.0)
    else:
        # Factor out both 2-way faces touching target_axis so redundant 2D voids are never double-counted.
        c0, c1 = hyp.cond_axes
        t0, t1 = cond_tags
        n_c0 = sum(1 for r in rows if canonical_value_tag(r[c0]) == t0)
        n_c1 = sum(1 for r in rows if canonical_value_tag(r[c1]) == t1)
        k_c0t = sum(
            1 for r in rows if canonical_value_tag(r[c0]) == t0 and canonical_value_tag(r[hyp.target_axis]) == tgt_tag
        )
        k_c1t = sum(
            1 for r in rows if canonical_value_tag(r[c1]) == t1 and canonical_value_tag(r[hyp.target_axis]) == tgt_tag
        )
        conf_face = 1.0 - alpha_h / 6.0
        l_base = min(
            _cp_lower_bound(c_target, n_b, conf_face),
            _cp_lower_bound(k_c0t, n_c0, conf_face),
            _cp_lower_bound(k_c1t, n_c1, conf_face),
        )

    exp_lo = n_cond * l_base
    if exp_lo < cfg.min_expected:
        return RegionAudit(
            region_id=hyp.region_id,
            kind="DISCRETE",
            axes=hyp.axes,
            geometry=None,
            status="UNCOVERED",
            split_a_count=hyp.split_a_count,
            split_b_count=k_b,
            n_denom=n_cond,
            observed_upper=u_cond,
            baseline_lower=l_base,
            expected_lower=exp_lo,
            bonferroni_alpha=alpha_h,
            note="LOW_EXPECTED",
        )

    status: AuditCellStatus
    if k_b == 0 and hyp.split_a_count == 0 and u_cond <= cfg.depletion_ratio * l_base and u_cond <= cfg.empty_rate_max:
        status = "OBSERVATIONALLY_EMPTY"
    elif u_cond <= cfg.depletion_ratio * l_base:
        status = "DEPLETED_SOFT"
    elif (k_b / n_cond) >= cfg.depletion_ratio * l_base:
        status = "REJECTED"
    else:
        status = "UNCOVERED"

    return RegionAudit(
        region_id=hyp.region_id,
        kind="DISCRETE",
        axes=hyp.axes,
        geometry=None,
        status=status,
        split_a_count=hyp.split_a_count,
        split_b_count=k_b,
        n_denom=n_cond,
        observed_upper=float(u_cond),
        baseline_lower=float(l_base),
        expected_lower=float(exp_lo),
        bonferroni_alpha=float(alpha_h),
    )


def _in_rect(u: np.ndarray, v: np.ndarray, ub: tuple[float, float], vb: tuple[float, float]) -> np.ndarray:
    u_ok = (u >= ub[0]) & ((u < ub[1]) | ((ub[1] >= 1.0) & (u == 1.0)))
    v_ok = (v >= vb[0]) & ((v < vb[1]) | ((vb[1] >= 1.0) & (v == 1.0)))
    out: np.ndarray = u_ok & v_ok
    return out


def _audit_ordinal_region(
    hyp: OrdinalRegionHypothesis,
    raw_u: np.ndarray,
    raw_v: np.ndarray,
    u_cop: np.ndarray,
    v_cop: np.ndarray,
    cfg: AtlasConfig,
    alpha_h: float,
    r_lo: float,
    r_hi: float,
) -> RegionAudit:
    n_b = raw_u.size
    k_b = int(np.sum(_in_rect(u_cop, v_cop, hyp.u_bounds, hyp.v_bounds)))
    if n_b < cfg.min_ordinal_n:
        return RegionAudit(
            region_id=hyp.region_id,
            kind="ORDINAL",
            axes=hyp.axes,
            geometry=hyp.geometry,
            status="UNCOVERED",
            split_a_count=hyp.split_a_count,
            split_b_count=k_b,
            n_denom=int(n_b),
            observed_upper=1.0,
            baseline_lower=0.0,
            expected_lower=0.0,
            bonferroni_alpha=alpha_h,
            note="LOW_ORDINAL_SUPPORT",
        )

    u_obs_opt = cp_upper_bound(k_b, int(n_b), 1.0 - alpha_h / 2.0)
    u_obs = 1.0 if u_obs_opt is None else u_obs_opt

    grid_r: list[float] = [float(x) for x in np.linspace(r_lo, r_hi, 9)]
    if r_lo <= 0.0 <= r_hi:
        grid_r.append(0.0)
    p_cop_lo = min(
        _copula_rect_prob(hyp.u_bounds[0], hyp.u_bounds[1], hyp.v_bounds[0], hyp.v_bounds[1], float(r))
        for r in grid_r
    )
    p_prod = (hyp.u_bounds[1] - hyp.u_bounds[0]) * (hyp.v_bounds[1] - hyp.v_bounds[0])
    exp_lo = float(n_b) * p_cop_lo
    if exp_lo < cfg.min_expected:
        note = "CORRELATED_NULL_LOW_EXPECTED" if float(n_b) * p_prod >= cfg.min_expected else "LOW_SUPPORT"
        return RegionAudit(
            region_id=hyp.region_id,
            kind="ORDINAL",
            axes=hyp.axes,
            geometry=hyp.geometry,
            status="UNCOVERED",
            split_a_count=hyp.split_a_count,
            split_b_count=k_b,
            n_denom=int(n_b),
            observed_upper=u_obs,
            baseline_lower=p_cop_lo,
            expected_lower=exp_lo,
            bonferroni_alpha=alpha_h,
            note=note,
        )

    status: AuditCellStatus
    if k_b == 0 and hyp.split_a_count == 0 and u_obs <= cfg.depletion_ratio * p_cop_lo and u_obs <= cfg.empty_rate_max:
        status = "OBSERVATIONALLY_EMPTY"
    elif u_obs <= cfg.depletion_ratio * p_cop_lo:
        status = "DEPLETED_SOFT"
    elif (k_b / n_b) >= cfg.depletion_ratio * p_cop_lo:
        status = "REJECTED"
    else:
        status = "UNCOVERED"

    return RegionAudit(
        region_id=hyp.region_id,
        kind="ORDINAL",
        axes=hyp.axes,
        geometry=hyp.geometry,
        status=status,
        split_a_count=hyp.split_a_count,
        split_b_count=k_b,
        n_denom=int(n_b),
        observed_upper=float(u_obs),
        baseline_lower=float(p_cop_lo),
        expected_lower=float(exp_lo),
        bonferroni_alpha=float(alpha_h),
    )


def _evaluate_tail_diagnostics(
    candidates: tuple[TailDiagnostic, ...],
    n_b: int,
    u_cop: np.ndarray,
    v_cop: np.ndarray,
    r_lo: float,
    r_hi: float,
) -> list[TailDiagnostic]:
    grid_r: list[float] = [float(x) for x in np.linspace(r_lo, r_hi, 9)]
    if r_lo <= 0.0 <= r_hi:
        grid_r.append(0.0)
    out: list[TailDiagnostic] = []
    for t_cand in candidates:
        k_tb = int(np.sum(_in_rect(u_cop, v_cop, t_cand.u_bounds, t_cand.v_bounds)))
        p_cop_hi = max(
            _copula_rect_prob(t_cand.u_bounds[0], t_cand.u_bounds[1], t_cand.v_bounds[0], t_cand.v_bounds[1], r)
            for r in grid_r
        )
        p_prod = (t_cand.u_bounds[1] - t_cand.u_bounds[0]) * (t_cand.v_bounds[1] - t_cand.v_bounds[0])
        out.append(
            TailDiagnostic(
                region_id=t_cand.region_id,
                axes=t_cand.axes,
                u_bounds=t_cand.u_bounds,
                v_bounds=t_cand.v_bounds,
                split_a_count=t_cand.split_a_count,
                split_b_count=k_tb,
                marginal_expected=float(n_b) * p_prod,
                copula_expected_hi=float(n_b) * p_cop_hi,
            )
        )
    return out


def audit_negative_space(
    contract: NegativeSpaceContract,
    split_b_records: Sequence[Sequence[SlotValue]],
    config: AtlasConfig | None = None,
) -> NegativeSpaceAuditResult:
    """Independently certify Split-A negative-space hypotheses on disjoint Split-B data."""
    cfg = config or AtlasConfig()
    if not verify_contract_sha256(contract):
        return NegativeSpaceAuditResult(
            verdict="REFUSED",
            refusal_reason="CONTRACT_TAMPERED",
            contract_sha256=contract.contract_sha256,
            split_b_count=len(split_b_records),
            split_b_hashes=frozenset(),
            split_b_coord_hashes=frozenset(),
            region_audits=(),
            tail_diagnostics=(),
            detail="SHA-256 contract digest mismatch",
        )
    if contract.config_digest != config_hash(cfg):
        return NegativeSpaceAuditResult(
            verdict="REFUSED",
            refusal_reason="INVALID_CONTRACT",
            contract_sha256=contract.contract_sha256,
            split_b_count=len(split_b_records),
            split_b_hashes=frozenset(),
            split_b_coord_hashes=frozenset(),
            region_audits=(),
            tail_diagnostics=(),
            detail="audit AtlasConfig does not match contract config_digest",
        )
    if not split_b_records:
        return NegativeSpaceAuditResult(
            verdict="INSUFFICIENT_POWER",
            refusal_reason=None,
            contract_sha256=contract.contract_sha256,
            split_b_count=0,
            split_b_hashes=frozenset(),
            split_b_coord_hashes=frozenset(),
            region_audits=(),
            tail_diagnostics=(),
            detail="empty Split B",
        )

    ord_axes = tuple(i for i, k in enumerate(contract.slot_kinds) if k == "ordinal")
    rows: list[tuple[SlotValue, ...]] = []
    sb_row_hashes: set[str] = set()
    sb_coord_hashes: set[str] = set()

    for raw in split_b_records:
        try:
            tup = normalize_record(raw, contract.slot_kinds)
        except ValueError as exc:
            return NegativeSpaceAuditResult(
                verdict="REFUSED",
                refusal_reason="INVALID_CONTRACT",
                contract_sha256=contract.contract_sha256,
                split_b_count=len(split_b_records),
                split_b_hashes=frozenset(),
                split_b_coord_hashes=frozenset(),
                region_audits=(),
                tail_diagnostics=(),
                detail=f"Split B record invalid: {exc}",
            )
        rh = canonical_row_hash(tup)
        ch = canonical_coord_hash(tup, ord_axes if contract.has_ordinal else contract.active_axes)
        if contract.has_ordinal:
            if rh in contract.split_a_hashes or ch in contract.split_a_coord_hashes:
                return NegativeSpaceAuditResult(
                    verdict="REFUSED",
                    refusal_reason="SPLIT_CONTAMINATION",
                    contract_sha256=contract.contract_sha256,
                    split_b_count=len(split_b_records),
                    split_b_hashes=frozenset(),
                    split_b_coord_hashes=frozenset(),
                    region_audits=(),
                    tail_diagnostics=(),
                    detail="Split B overlaps Split A row or ordinal coordinate",
                )
        rows.append(tup)
        sb_row_hashes.add(rh)
        sb_coord_hashes.add(ch)

    total_hyps = len(contract.discrete_cells) + len(contract.ordinal_regions)
    knot_map = {k.axis_index: k for k in contract.ordinal_knots}
    tail_diags: list[TailDiagnostic] = []

    if total_hyps == 0:
        if len(ord_axes) == 2 and ord_axes[0] in knot_map and ord_axes[1] in knot_map and contract.marginal_tail_candidates:
            ax_u, ax_v = ord_axes[0], ord_axes[1]
            raw_u_t: np.ndarray = np.array([float(r[ax_u]) for r in rows], dtype=float)
            raw_v_t: np.ndarray = np.array([float(r[ax_v]) for r in rows], dtype=float)
            u_cop_t = map_to_copula(knot_map[ax_u], raw_u_t)
            v_cop_t = map_to_copula(knot_map[ax_v], raw_v_t)
            r_lo_t, r_hi_t = _spearman_ci(raw_u_t, raw_v_t, cfg.alpha / 4.0) if raw_u_t.size >= 10 else (-0.995, 0.995)
            tail_diags = _evaluate_tail_diagnostics(
                contract.marginal_tail_candidates, raw_u_t.size, u_cop_t, v_cop_t, r_lo_t, r_hi_t
            )
        else:
            tail_diags = list(contract.marginal_tail_candidates)
        verdict: AtlasVerdict = (
            "INSUFFICIENT_POWER" if contract.abstention_reason == "INSUFFICIENT_POWER" else "NO_EMPTY_SPACE_FOUND"
        )
        return NegativeSpaceAuditResult(
            verdict=verdict,
            refusal_reason=None,
            contract_sha256=contract.contract_sha256,
            split_b_count=len(rows),
            split_b_hashes=frozenset(sb_row_hashes),
            split_b_coord_hashes=frozenset(sb_coord_hashes),
            region_audits=(),
            tail_diagnostics=tuple(tail_diags),
            detail=contract.abstention_reason or "no negative-space regions proposed",
        )

    alpha_h = cfg.alpha / total_hyps
    audits: list[RegionAudit] = [
        _audit_discrete_cell(c, rows, cfg, alpha_h) for c in contract.discrete_cells
    ]

    if len(ord_axes) == 2 and ord_axes[0] in knot_map and ord_axes[1] in knot_map:
        ax_u, ax_v = ord_axes[0], ord_axes[1]
        raw_u: np.ndarray = np.array([float(r[ax_u]) for r in rows], dtype=float)
        raw_v: np.ndarray = np.array([float(r[ax_v]) for r in rows], dtype=float)
        u_cop = map_to_copula(knot_map[ax_u], raw_u)
        v_cop = map_to_copula(knot_map[ax_v], raw_v)
        r_lo, r_hi = _spearman_ci(raw_u, raw_v, alpha_h / 4.0) if raw_u.size >= 10 else (-0.995, 0.995)

        for reg in contract.ordinal_regions:
            audits.append(_audit_ordinal_region(reg, raw_u, raw_v, u_cop, v_cop, cfg, alpha_h, r_lo, r_hi))

        tail_diags = _evaluate_tail_diagnostics(
            contract.marginal_tail_candidates, raw_u.size, u_cop, v_cop, r_lo, r_hi
        )
    else:
        tail_diags = list(contract.marginal_tail_candidates)

    any_cert = any(a.status in ("OBSERVATIONALLY_EMPTY", "DEPLETED_SOFT") for a in audits)
    all_uncovered = all(a.status == "UNCOVERED" for a in audits)
    out_verdict: AtlasVerdict
    if any_cert:
        out_verdict = "CERTIFIED"
    elif all_uncovered:
        out_verdict = "INSUFFICIENT_POWER"
    else:
        out_verdict = "NO_EMPTY_SPACE_FOUND"
    return NegativeSpaceAuditResult(
        verdict=out_verdict,
        refusal_reason=None,
        contract_sha256=contract.contract_sha256,
        split_b_count=len(rows),
        split_b_hashes=frozenset(sb_row_hashes),
        split_b_coord_hashes=frozenset(sb_coord_hashes),
        region_audits=tuple(audits),
        tail_diagnostics=tuple(tail_diags),
        detail="Split-B Clopper-Pearson + Gaussian-copula audit complete",
    )


class ActiveProbeBridge:
    """Fresh-ancilla active probing bridge upgrading passive empty regions via ``AdaptiveEProcess``.

    Refuses any tampered contract or any coordinate seen in Split A or Split B
    **before** invoking ``probe(coord)``. Uses a dual union-bound FWER split:
    - ``alpha / 2`` sequential Ville e-process refutation (stops early on hits).
    - ``alpha / 2`` fixed-horizon Clopper-Pearson confirmation (no early peeking).
    """

    def __init__(
        self,
        contract: NegativeSpaceContract,
        audit: NegativeSpaceAuditResult,
        probe: Callable[[tuple[SlotValue, ...]], bool],
        config: ProbeConfig | None = None,
    ) -> None:
        if not verify_contract_sha256(contract):
            raise ValueError("CONTRACT_TAMPERED: SHA-256 contract digest mismatch")
        if audit.contract_sha256 != contract.contract_sha256:
            raise ValueError("CONTRACT_TAMPERED: audit does not match contract digest")
        if audit.verdict == "REFUSED":
            raise ValueError(f"cannot probe refused audit ({audit.refusal_reason})")
        self._contract = contract
        self._audit = audit
        self._probe = probe
        self._cfg = config or ProbeConfig()
        self._forbidden_coords = contract.split_a_coord_hashes | audit.split_b_coord_hashes
        self._used_coords: set[str] = set()
        self._disc_by_id = {c.region_id: c for c in contract.discrete_cells}
        self._ord_by_id = {r.region_id: r for r in contract.ordinal_regions}
        self._tail_by_id = {t.region_id: t for t in contract.marginal_tail_candidates}
        self._knot_map = {k.axis_index: k for k in contract.ordinal_knots}
        self._region_counter = 0

    def _require_known_region(self, region_id: str) -> None:
        if region_id not in self._disc_by_id and region_id not in self._ord_by_id and region_id not in self._tail_by_id:
            raise KeyError(f"unknown region_id {region_id!r}")

    def _check_region_membership(self, region_id: str, coord: tuple[SlotValue, ...]) -> None:
        self._require_known_region(region_id)
        if region_id in self._disc_by_id:
            cell = self._disc_by_id[region_id]
            if not all(
                canonical_value_tag(coord[ax]) == canonical_value_tag(val)
                for ax, val in zip(cell.axes, cell.values, strict=True)
            ):
                raise ValueError(f"coordinate {coord} lies outside discrete region {region_id}")
            return
        if region_id in self._ord_by_id:
            reg = self._ord_by_id[region_id]
            ax_u, ax_v = reg.axes
            u = float(map_to_copula(self._knot_map[ax_u], np.array([float(coord[ax_u])]))[0])
            v = float(map_to_copula(self._knot_map[ax_v], np.array([float(coord[ax_v])]))[0])
            in_u = (reg.u_bounds[0] <= u < reg.u_bounds[1]) or (reg.u_bounds[1] >= 1.0 and u == 1.0)
            in_v = (reg.v_bounds[0] <= v < reg.v_bounds[1]) or (reg.v_bounds[1] >= 1.0 and v == 1.0)
            if not (in_u and in_v):
                raise ValueError(f"coordinate {coord} lies outside ordinal region {region_id}")
            return
        tail = self._tail_by_id[region_id]
        ax_u, ax_v = tail.axes
        u = float(map_to_copula(self._knot_map[ax_u], np.array([float(coord[ax_u])]))[0])
        v = float(map_to_copula(self._knot_map[ax_v], np.array([float(coord[ax_v])]))[0])
        in_u = (tail.u_bounds[0] <= u < tail.u_bounds[1]) or (tail.u_bounds[1] >= 1.0 and u == 1.0)
        in_v = (tail.v_bounds[0] <= v < tail.v_bounds[1]) or (tail.v_bounds[1] >= 1.0 and v == 1.0)
        if not (in_u and in_v):
            raise ValueError(f"coordinate {coord} lies outside tail region {region_id}")

    def suggest_probe_coords(self, region_id: str, n: int, *, seed: int = 0) -> list[tuple[SlotValue, ...]]:
        """Sample candidate coordinates inside ``region_id`` excluding Split-A/B coordinates."""
        self._require_known_region(region_id)
        rng = np.random.default_rng(seed)
        if region_id in self._disc_by_id:
            cell = self._disc_by_id[region_id]
            base: list[SlotValue] = [0.0 if k == "ordinal" else 0 for k in self._contract.slot_kinds]
            for ax, val in zip(cell.axes, cell.values, strict=True):
                base[ax] = val
            tup = normalize_record(base, self._contract.slot_kinds)
            ch = canonical_coord_hash(
                tup,
                tuple(i for i, k in enumerate(self._contract.slot_kinds) if k == "ordinal")
                if self._contract.has_ordinal
                else self._contract.active_axes,
            )
            if ch in self._forbidden_coords or (not self._cfg.allow_repeat_coord and ch in self._used_coords):
                return []
            return [tup] if not self._cfg.allow_repeat_coord else [tup] * n

        target_ub: tuple[float, float]
        target_vb: tuple[float, float]
        ax_u: int
        ax_v: int
        if region_id in self._ord_by_id:
            reg = self._ord_by_id[region_id]
            ax_u, ax_v = reg.axes
            target_ub, target_vb = reg.u_bounds, reg.v_bounds
        else:
            tail = self._tail_by_id[region_id]
            ax_u, ax_v = tail.axes
            target_ub, target_vb = tail.u_bounds, tail.v_bounds

        ord_axes = tuple(i for i, k in enumerate(self._contract.slot_kinds) if k == "ordinal")
        out: list[tuple[SlotValue, ...]] = []
        seen_local: set[str] = set()
        tries = 0
        # Opt-in Kronecker R_2 Weyl sequence (plastic constant phi_2, x^3 = x + 1) when
        # sampling_mode == "low_discrepancy"; preserves default "random" behavior (AGENTS.md §1.5).
        ld_u0 = float(rng.uniform(0.0, 1.0)) if self._cfg.sampling_mode == "low_discrepancy" else 0.0
        ld_v0 = float(rng.uniform(0.0, 1.0)) if self._cfg.sampling_mode == "low_discrepancy" else 0.0
        phi2 = 1.324717957244746
        alpha_u = 1.0 / phi2
        alpha_v = 1.0 / (phi2 * phi2)
        while len(out) < n and tries < n * 20:
            tries += 1
            if self._cfg.sampling_mode == "low_discrepancy":
                qu = (ld_u0 + tries * alpha_u) % 1.0
                qv = (ld_v0 + tries * alpha_v) % 1.0
                pu = target_ub[0] + qu * (target_ub[1] - target_ub[0])
                pv = target_vb[0] + qv * (target_vb[1] - target_vb[0])
            else:
                pu = float(rng.uniform(target_ub[0], target_ub[1]))
                pv = float(rng.uniform(target_vb[0], target_vb[1]))
            raw_u = float(invert_copula(self._knot_map[ax_u], np.array([pu]))[0])
            raw_v = float(invert_copula(self._knot_map[ax_v], np.array([pv]))[0])
            coord_l: list[SlotValue] = [0.0 if k == "ordinal" else 0 for k in self._contract.slot_kinds]
            coord_l[ax_u] = raw_u
            coord_l[ax_v] = raw_v
            tup = normalize_record(coord_l, self._contract.slot_kinds)
            ch = canonical_coord_hash(tup, ord_axes)
            if ch in self._forbidden_coords:
                continue
            if not self._cfg.allow_repeat_coord and (ch in self._used_coords or ch in seen_local):
                continue
            u_chk = float(map_to_copula(self._knot_map[ax_u], np.array([raw_u]))[0])
            v_chk = float(map_to_copula(self._knot_map[ax_v], np.array([raw_v]))[0])
            if (target_ub[0] <= u_chk < target_ub[1] or (target_ub[1] >= 1.0 and u_chk == 1.0)) and (
                target_vb[0] <= v_chk < target_vb[1] or (target_vb[1] >= 1.0 and v_chk == 1.0)
            ):
                seen_local.add(ch)
                out.append(tup)
        return out

    def disambiguate_region(
        self,
        region_id: str,
        candidate_coords: Sequence[tuple[SlotValue, ...]] | None = None,
        *,
        seed: int = 0,
    ) -> ProbeRegionResult:
        """Probe a single empty-space region under dual FWER control (``AdaptiveEProcess`` + CP)."""
        self._require_known_region(region_id)
        if self._region_counter >= self._cfg.max_regions:
            raise RuntimeError("ActiveProbeBridge max_regions budget exhausted")
        coords = (
            list(candidate_coords)
            if candidate_coords is not None
            else self.suggest_probe_coords(region_id, self._cfg.budget_per_region, seed=seed)
        )
        if not coords:
            return ProbeRegionResult(
                region_id=region_id,
                status="UNRESOLVED",
                probes_used=0,
                hits=0,
                upper_bound=1.0,
                eprocess_log_wealth=0.0,
                eprocess_rejected=False,
                note="NO_FRESH_CANDIDATES",
            )

        fw_axes = (
            tuple(i for i, k in enumerate(self._contract.slot_kinds) if k == "ordinal")
            if self._contract.has_ordinal
            else self._contract.active_axes
        )
        # Validate and normalize EVERY coordinate against Split-A/B firewall and region membership BEFORE any probe call.
        norm_coords: list[tuple[SlotValue, ...]] = []
        batch_seen: set[str] = set()
        for raw_coord in coords[: self._cfg.budget_per_region]:
            coord = normalize_record(raw_coord, self._contract.slot_kinds)
            ch = canonical_coord_hash(coord, fw_axes)
            if ch in self._forbidden_coords:
                raise ValueError("SPLIT_CONTAMINATION: probe coordinate appeared in Split A or Split B")
            if not self._cfg.allow_repeat_coord and (ch in self._used_coords or ch in batch_seen):
                raise ValueError("SPLIT_CONTAMINATION: repeat probe coordinate disallowed")
            batch_seen.add(ch)
            self._check_region_membership(region_id, coord)
            norm_coords.append(coord)

        reg_idx = self._region_counter
        self._region_counter += 1
        eproc = AdaptiveEProcess(alpha=self._cfg.alpha / 2.0, chain_depth=self._cfg.max_regions)
        hits = 0
        trials = 0
        for t, coord in enumerate(norm_coords):
            ch = canonical_coord_hash(coord, fw_axes)
            self._used_coords.add(ch)
            # Predictable F_{t-1}-measurable bet strictly bounded in [0, 1].
            bet_t = max(0.0, min(1.0, (hits + 0.5) / (trials + 1.0) - self._cfg.null_rate))
            occ = bool(self._probe(coord))
            trials += 1
            if occ:
                hits += 1
            x_tagged = (*numeric_coord_tag(coord), float(reg_idx), float(t))
            eproc.update_bounded_loss(
                x_tagged,
                float(occ),
                loss_null=float(occ),
                loss_alt=self._cfg.null_rate,
                scale_bound=1.0,
                bet=bet_t,
            )
            if eproc.rejected:
                ub_r = cp_upper_bound(hits, trials, 1.0 - self._cfg.alpha / (2.0 * self._cfg.max_regions))
                return ProbeRegionResult(
                    region_id=region_id,
                    status="INTERVENTIONALLY_REFUTED",
                    probes_used=trials,
                    hits=hits,
                    upper_bound=1.0 if ub_r is None else float(ub_r),
                    eprocess_log_wealth=float(eproc.log_wealth),
                    eprocess_rejected=True,
                )

        # Fixed-horizon confirmation ONLY at full budget (no early stopping peek).
        ub_opt = cp_upper_bound(hits, trials, 1.0 - self._cfg.alpha / (2.0 * self._cfg.max_regions))
        ub = 1.0 if ub_opt is None else float(ub_opt)
        status: ProbeStatus
        if trials == self._cfg.budget_per_region and ub <= self._cfg.empty_rate_max:
            status = "PROBE_CONFIRMED_EMPTY"
        else:
            status = "UNRESOLVED"
        return ProbeRegionResult(
            region_id=region_id,
            status=status,
            probes_used=trials,
            hits=hits,
            upper_bound=ub,
            eprocess_log_wealth=float(eproc.log_wealth),
            eprocess_rejected=False,
        )
