"""Split-A proposer for target-agnostic ``OBSERVATIONALLY_EMPTY`` negative space.

Status: experimental

Imports ONLY ``contract.py`` (+ stdlib, NumPy, SciPy). Zero physics/chemistry
vocabulary, zero target column ``y``, zero hard-forbidden passive labels.

Handles two clean, non-explosive branches:
1. Minimal-arity factored discrete ``label`` exclusions (``d=2``, then ``d=3``
   only where all three 2D faces are absent from proposed ``d=2`` voids).
2. Monotone-invariant 2D ordinal copula regions (``max_ordinal_arity == 2``),
   fitting a 1-parameter Gaussian copula via Spearman ``rho`` and separating
   ``INTERIOR_HOLE``, ``ISLAND_GAP``, ``EXTERIOR_COPULA_VOID``, and off-diagonal
   ``EXTERIOR_CORRELATED_TAIL`` (strictly ``UNCOVERED``).
"""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict, deque
from collections.abc import Sequence

import numpy as np
from scipy.stats import multivariate_normal, norm, spearmanr

from apedp_dyn.empty_space.contract import (
    AtlasConfig,
    DiscreteCellHypothesis,
    NegativeSpaceAuditResult,
    NegativeSpaceContract,
    OrdinalAxisKnots,
    OrdinalGeometry,
    OrdinalRegionHypothesis,
    PassiveVerdict,
    SlotKind,
    SlotValue,
    TailDiagnostic,
    build_ordinal_knots,
    canonical_coord_hash,
    canonical_row_hash,
    canonical_value_tag,
    config_hash,
    map_to_copula,
    normalize_record,
    seal_contract,
    verify_contract_sha256,
)


def _normalize_records(
    records: Sequence[Sequence[SlotValue]],
    slot_kinds: tuple[SlotKind, ...],
) -> list[tuple[SlotValue, ...]]:
    if not records:
        raise ValueError("records must be nonempty")
    if not slot_kinds:
        raise ValueError("slot_kinds must be nonempty")
    return [normalize_record(row, slot_kinds) for row in records]


def split_records(
    records: Sequence[Sequence[SlotValue]],
    slot_kinds: tuple[SlotKind, ...],
    *,
    seed: int = 0,
) -> tuple[list[tuple[SlotValue, ...]], list[tuple[SlotValue, ...]]]:
    """Partition records 50/50 into disjoint Split A and Split B.

    - If any ``ordinal`` slot exists, groups duplicate ordinal coordinates so
      no continuous site leaks across splits.
    - If all slots are ``label`` (small finite alphabet), splits rows randomly
      50/50 so every discrete cell remains testable in both halves.
    """
    rows = _normalize_records(records, slot_kinds)
    rng = np.random.default_rng(seed)
    ord_axes = tuple(i for i, k in enumerate(slot_kinds) if k == "ordinal")
    if ord_axes:
        groups: dict[str, list[tuple[SlotValue, ...]]] = defaultdict(list)
        for tup in rows:
            groups[canonical_coord_hash(tup, ord_axes)].append(tup)
        keys = sorted(groups)
        perm = rng.permutation(len(keys))
        cut = len(keys) // 2
        split_a: list[tuple[SlotValue, ...]] = []
        split_b: list[tuple[SlotValue, ...]] = []
        for pos, idx in enumerate(perm):
            bucket = groups[keys[int(idx)]]
            if pos < cut:
                split_a.extend(bucket)
            else:
                split_b.extend(bucket)
        return split_a, split_b

    perm = rng.permutation(len(rows))
    cut = len(rows) // 2
    return (
        [rows[int(i)] for i in perm[:cut]],
        [rows[int(i)] for i in perm[cut:]],
    )


def _copula_rect_prob(u0: float, u1: float, v0: float, v1: float, rho: float) -> float:
    """Exact rectangle probability under bivariate Gaussian copula ``C_{rho}``."""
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


def _propose_discrete_cells(
    rows: list[tuple[SlotValue, ...]],
    label_axes: tuple[int, ...],
    config: AtlasConfig,
) -> tuple[DiscreteCellHypothesis, ...]:
    n_a = len(rows)
    if n_a == 0 or len(label_axes) < 2:
        return ()

    alphabets: dict[int, list[str]] = {}
    tag_to_val: dict[int, dict[str, SlotValue]] = {}
    marginals: dict[int, Counter[str]] = {}
    for ax in label_axes:
        cnt: Counter[str] = Counter()
        tmap: dict[str, SlotValue] = {}
        for r in rows:
            tag = canonical_value_tag(r[ax])
            cnt[tag] += 1
            if tag not in tmap:
                tmap[tag] = r[ax]
        if 2 <= len(cnt) <= config.max_label_card:
            alphabets[ax] = sorted(cnt)
            tag_to_val[ax] = tmap
            marginals[ax] = cnt
    usable_axes = tuple(sorted(alphabets))
    if len(usable_axes) < 2:
        return ()

    pair_voids: set[tuple[int, str, int, str]] = set()
    candidates: list[DiscreteCellHypothesis] = []
    min_prop_cond = max(4, config.min_cond_n // 2)

    # 1. Arity-2 factored scan.
    for ax_i, ax_j in itertools.combinations(usable_axes, 2):
        joint_cnt = Counter((canonical_value_tag(r[ax_i]), canonical_value_tag(r[ax_j])) for r in rows)
        cnt_i = marginals[ax_i]
        cnt_j = marginals[ax_j]
        for ti in alphabets[ax_i]:
            vi = tag_to_val[ax_i][ti]
            for tj in alphabets[ax_j]:
                vj = tag_to_val[ax_j][tj]
                k_a = joint_cnt[(ti, tj)]
                # Choose conditioning orientation with largest conditioning count.
                exp_ij = cnt_i[ti] * (cnt_j[tj] / n_a)
                if cnt_i[ti] >= cnt_j[tj]:
                    cond_axes: tuple[int, ...] = (ax_i,)
                    cond_vals: tuple[SlotValue, ...] = (vi,)
                    tgt_ax, tgt_tag, tgt_val = ax_j, tj, vj
                    cond_n = cnt_i[ti]
                else:
                    cond_axes = (ax_j,)
                    cond_vals = (vj,)
                    tgt_ax, tgt_tag, tgt_val = ax_i, ti, vi
                    cond_n = cnt_j[tj]
                if cond_n < min_prop_cond or exp_ij < config.min_expected_propose:
                    continue
                if k_a == 0 or (k_a / cond_n) <= 0.35 * (marginals[tgt_ax][tgt_tag] / n_a):
                    rid = f"d2:{ax_i}={ti}|{ax_j}={tj}"
                    candidates.append(
                        DiscreteCellHypothesis(
                            region_id=rid,
                            axes=(ax_i, ax_j),
                            values=(vi, vj),
                            cond_axes=cond_axes,
                            cond_values=cond_vals,
                            target_axis=tgt_ax,
                            target_value=tgt_val,
                            split_a_count=k_a,
                            split_a_cond_n=cond_n,
                            split_a_expected=float(exp_ij),
                        )
                    )
                    if k_a == 0:
                        pair_voids.add((ax_i, ti, ax_j, tj))

    # 2. Arity-3 factored scan ONLY where all three 2D faces are absent from proposed d=2 voids.
    if config.max_label_arity >= 3 and len(usable_axes) >= 3:
        for ax_i, ax_j, ax_k in itertools.combinations(usable_axes, 3):
            card_prod = len(alphabets[ax_i]) * len(alphabets[ax_j]) * len(alphabets[ax_k])
            if card_prod > config.max_triple_cells:
                continue
            cnt_ij = Counter((canonical_value_tag(r[ax_i]), canonical_value_tag(r[ax_j])) for r in rows)
            cnt_ik = Counter((canonical_value_tag(r[ax_i]), canonical_value_tag(r[ax_k])) for r in rows)
            cnt_jk = Counter((canonical_value_tag(r[ax_j]), canonical_value_tag(r[ax_k])) for r in rows)
            cnt_ijk = Counter(
                (canonical_value_tag(r[ax_i]), canonical_value_tag(r[ax_j]), canonical_value_tag(r[ax_k]))
                for r in rows
            )
            for ti in alphabets[ax_i]:
                vi = tag_to_val[ax_i][ti]
                for tj in alphabets[ax_j]:
                    vj = tag_to_val[ax_j][tj]
                    for tk in alphabets[ax_k]:
                        vk = tag_to_val[ax_k][tk]
                        if (
                            (ax_i, ti, ax_j, tj) in pair_voids
                            or (ax_i, ti, ax_k, tk) in pair_voids
                            or (ax_j, tj, ax_k, tk) in pair_voids
                        ):
                            continue
                        n_ij = cnt_ij[(ti, tj)]
                        n_ik = cnt_ik[(ti, tk)]
                        n_jk = cnt_jk[(tj, tk)]
                        # Require positive support on all three 2-way faces.
                        if min(n_ij, n_ik, n_jk) < min_prop_cond:
                            continue
                        # Condition on largest face; baseline is min of marginal and pairwise conditional rates.
                        cands_orient = [
                            ((ax_i, ax_j), (vi, vj), ax_k, vk, n_ij, min(marginals[ax_k][tk] / n_a, n_ik / marginals[ax_i][ti], n_jk / marginals[ax_j][tj])),
                            ((ax_i, ax_k), (vi, vk), ax_j, vj, n_ik, min(marginals[ax_j][tj] / n_a, n_ij / marginals[ax_i][ti], n_jk / marginals[ax_k][tk])),
                            ((ax_j, ax_k), (vj, vk), ax_i, vi, n_jk, min(marginals[ax_i][ti] / n_a, n_ij / marginals[ax_j][tj], n_ik / marginals[ax_k][tk])),
                        ]
                        cond_ax, cond_v, tgt_ax, tgt_v, cond_n, base_p = max(cands_orient, key=lambda t: t[4] * t[5])
                        exp_ijk = cond_n * base_p
                        if exp_ijk < config.min_expected_propose:
                            continue
                        k_a = cnt_ijk[(ti, tj, tk)]
                        if k_a == 0 or (k_a / cond_n) <= 0.35 * base_p:
                            rid = f"d3:{ax_i}={ti}|{ax_j}={tj}|{ax_k}={tk}"
                            candidates.append(
                                DiscreteCellHypothesis(
                                    region_id=rid,
                                    axes=(ax_i, ax_j, ax_k),
                                    values=(vi, vj, vk),
                                    cond_axes=cond_ax,
                                    cond_values=cond_v,
                                    target_axis=tgt_ax,
                                    target_value=tgt_v,
                                    split_a_count=k_a,
                                    split_a_cond_n=cond_n,
                                    split_a_expected=float(exp_ijk),
                                )
                            )

    # Minimal arity first, empty before depleted, descending expected count.
    candidates.sort(key=lambda c: (len(c.axes), 0 if c.split_a_count == 0 else 1, -c.split_a_expected, c.region_id))
    return tuple(candidates[: config.max_regions])


def _empty_border_components(occ: np.ndarray) -> tuple[list[set[tuple[int, int]]], set[tuple[int, int]]]:
    """Identify 4-connected empty components and mark interior ones touching zero grid borders."""
    g = occ.shape[0]
    visited: np.ndarray = np.zeros((g, g), dtype=bool)
    comps: list[set[tuple[int, int]]] = []
    interior_cells: set[tuple[int, int]] = set()
    for r in range(g):
        for c in range(g):
            if occ[r, c] > 0 or visited[r, c]:
                continue
            q: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            comp: set[tuple[int, int]] = set()
            touches_border = False
            while q:
                cr, cc = q.popleft()
                comp.add((cr, cc))
                if cr == 0 or cr == g - 1 or cc == 0 or cc == g - 1:
                    touches_border = True
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < g and 0 <= nc < g and occ[nr, nc] == 0 and not visited[nr, nc]:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            comps.append(comp)
            if not touches_border:
                interior_cells.update(comp)
    return comps, interior_cells


def _occupied_components(occ: np.ndarray) -> np.ndarray:
    """Label 8-connected occupied grid components (0 = empty)."""
    g = occ.shape[0]
    labels: np.ndarray = np.zeros((g, g), dtype=np.int64)
    cur = 0
    for r in range(g):
        for c in range(g):
            if occ[r, c] == 0 or labels[r, c] != 0:
                continue
            cur += 1
            q: deque[tuple[int, int]] = deque([(r, c)])
            labels[r, c] = cur
            while q:
                cr, cc = q.popleft()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < g and 0 <= nc < g and occ[nr, nc] > 0 and labels[nr, nc] == 0:
                            labels[nr, nc] = cur
                            q.append((nr, nc))
    return labels


def _classify_rectangle_geometry(
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    g: int,
    interior_cells: set[tuple[int, int]],
    occ_labels: np.ndarray,
    n_occ_comps: int,
) -> OrdinalGeometry:
    rect_cells = [(r, c) for r in range(r0, r1) for c in range(c0, c1)]
    if all(cell in interior_cells for cell in rect_cells):
        return "INTERIOR_HOLE"
    # Check whether this empty rectangle touches >= 2 distinct 8-connected occupied components
    # (or sits strictly between occupied mass on opposite sides).
    touched: set[int] = set()
    for r in range(max(0, r0 - 1), min(g, r1 + 1)):
        for c in range(max(0, c0 - 1), min(g, c1 + 1)):
            if r0 <= r < r1 and c0 <= c < c1:
                continue
            lbl = int(occ_labels[r, c])
            if lbl > 0:
                touched.add(lbl)
    if n_occ_comps >= 2 and len(touched) >= 2:
        return "ISLAND_GAP"
    has_left = bool(np.any(occ_labels[r0:r1, :c0] > 0)) if c0 > 0 else False
    has_right = bool(np.any(occ_labels[r0:r1, c1:] > 0)) if c1 < g else False
    has_below = bool(np.any(occ_labels[:r0, c0:c1] > 0)) if r0 > 0 else False
    has_above = bool(np.any(occ_labels[r1:, c0:c1] > 0)) if r1 < g else False
    if (has_left and has_right) and (has_below and has_above):
        return "INTERIOR_HOLE"
    if n_occ_comps >= 2 and ((has_left and has_right) or (has_below and has_above)):
        return "ISLAND_GAP"
    return "EXTERIOR_COPULA_VOID"


def _propose_ordinal_regions(
    rows: list[tuple[SlotValue, ...]],
    ord_axes: tuple[int, int],
    config: AtlasConfig,
) -> tuple[tuple[OrdinalAxisKnots, OrdinalAxisKnots], tuple[OrdinalRegionHypothesis, ...], tuple[TailDiagnostic, ...]]:
    ax_u, ax_v = ord_axes
    raw_u: np.ndarray = np.array([float(r[ax_u]) for r in rows], dtype=float)
    raw_v: np.ndarray = np.array([float(r[ax_v]) for r in rows], dtype=float)
    knots_u = build_ordinal_knots(ax_u, raw_u)
    knots_v = build_ordinal_knots(ax_v, raw_v)
    u = map_to_copula(knots_u, raw_u)
    v = map_to_copula(knots_v, raw_v)
    n_a = raw_u.size
    rho_raw = float(spearmanr(raw_u, raw_v).statistic)
    rho_s = 0.0 if not math.isfinite(rho_raw) else max(min(rho_raw, 1.0), -1.0)
    # Exact Pearson transform from Spearman rank correlation to Gaussian copula correlation.
    rho = max(min(2.0 * math.sin(math.pi * rho_s / 6.0), 0.995), -0.995)

    g = config.ordinal_bins
    edges = np.linspace(0.0, 1.0, g + 1)
    bu = np.clip(np.searchsorted(edges[1:], u, side="right"), 0, g - 1)
    bv = np.clip(np.searchsorted(edges[1:], v, side="right"), 0, g - 1)
    occ: np.ndarray = np.zeros((g, g), dtype=np.int64)
    for r_i, c_i in zip(bu, bv, strict=True):
        occ[int(r_i), int(c_i)] += 1

    # Precompute cell copula probabilities (100 calls max at G=10 -> <5ms).
    cell_p: np.ndarray = np.zeros((g, g), dtype=float)
    for r_i in range(g):
        for c_i in range(g):
            cell_p[r_i, c_i] = _copula_rect_prob(float(edges[r_i]), float(edges[r_i + 1]), float(edges[c_i]), float(edges[c_i + 1]), rho)

    prefix_occ: np.ndarray = np.zeros((g + 1, g + 1), dtype=np.int64)
    prefix_p: np.ndarray = np.zeros((g + 1, g + 1), dtype=float)
    prefix_occ[1:, 1:] = np.cumsum(np.cumsum(occ, axis=0), axis=1)
    prefix_p[1:, 1:] = np.cumsum(np.cumsum(cell_p, axis=0), axis=1)

    _, interior_cells = _empty_border_components(occ)
    occ_labels = _occupied_components(occ)
    n_occ_comps = int(np.max(occ_labels))

    # Gather all empty rectangles passing copula expected floor, plus marginal-only tail diagnostics.
    empty_rects: list[tuple[float, int, int, int, int, float, OrdinalGeometry]] = []
    tail_rects: list[tuple[float, int, int, int, int, float]] = []
    for r0 in range(g):
        for r1 in range(r0 + 1, g + 1):
            for c0 in range(g):
                for c1 in range(c0 + 1, g + 1):
                    cnt = int(
                        prefix_occ[r1, c1] - prefix_occ[r0, c1] - prefix_occ[r1, c0] + prefix_occ[r0, c0]
                    )
                    if cnt != 0:
                        continue
                    p_cop = float(prefix_p[r1, c1] - prefix_p[r0, c1] - prefix_p[r1, c0] + prefix_p[r0, c0])
                    p_prod = float((edges[r1] - edges[r0]) * (edges[c1] - edges[c0]))
                    exp_cop = n_a * p_cop
                    exp_prod = n_a * p_prod
                    geom = _classify_rectangle_geometry(r0, r1, c0, c1, g, interior_cells, occ_labels, n_occ_comps)
                    if exp_cop >= config.min_expected_propose:
                        empty_rects.append((exp_cop, r0, r1, c0, c1, exp_prod, geom))
                    elif exp_prod >= config.min_expected and geom == "EXTERIOR_COPULA_VOID":
                        tail_rects.append((exp_prod, r0, r1, c0, c1, exp_cop))

    # Prioritize topology-strong interior holes / island gaps, then largest expected count.
    geom_rank = {"INTERIOR_HOLE": 0, "ISLAND_GAP": 1, "EXTERIOR_COPULA_VOID": 2}
    empty_rects.sort(key=lambda t: (geom_rank[t[6]], -t[0], t[1], t[3]))

    claimed: np.ndarray = np.zeros((g, g), dtype=bool)
    regions: list[OrdinalRegionHypothesis] = []
    for exp_cop, r0, r1, c0, c1, exp_prod, geom in empty_rects:
        if np.any(claimed[r0:r1, c0:c1]):
            continue
        claimed[r0:r1, c0:c1] = True
        rid = f"o2:{geom.lower()}:{ax_u}[{edges[r0]:.2f},{edges[r1]:.2f}],{ax_v}[{edges[c0]:.2f},{edges[c1]:.2f}]"
        regions.append(
            OrdinalRegionHypothesis(
                region_id=rid,
                axes=(ax_u, ax_v),
                u_bounds=(float(edges[r0]), float(edges[r1])),
                v_bounds=(float(edges[c0]), float(edges[c1])),
                geometry=geom,
                split_a_count=0,
                split_a_copula_expected=exp_cop,
                split_a_product_expected=exp_prod,
                split_a_spearman=rho_s,
            )
        )
        if len(regions) >= config.max_regions:
            break

    # Record non-overlapping off-diagonal correlated tail voids strictly as UNCOVERED diagnostics.
    tail_rects.sort(key=lambda t: (-t[0], t[1], t[3]))
    tail_claimed = claimed.copy()
    tails: list[TailDiagnostic] = []
    for exp_prod, r0, r1, c0, c1, exp_cop in tail_rects:
        if np.any(tail_claimed[r0:r1, c0:c1]):
            continue
        tail_claimed[r0:r1, c0:c1] = True
        rid = f"tail:{ax_u}[{edges[r0]:.2f},{edges[r1]:.2f}],{ax_v}[{edges[c0]:.2f},{edges[c1]:.2f}]"
        tails.append(
            TailDiagnostic(
                region_id=rid,
                axes=(ax_u, ax_v),
                u_bounds=(float(edges[r0]), float(edges[r1])),
                v_bounds=(float(edges[c0]), float(edges[c1])),
                split_a_count=0,
                split_b_count=None,
                marginal_expected=exp_prod,
                copula_expected_hi=exp_cop,
            )
        )
        if len(tails) >= 12:
            break

    return (knots_u, knots_v), tuple(regions), tuple(tails)


def propose_negative_space(
    records: Sequence[Sequence[SlotValue]],
    slot_kinds: tuple[SlotKind, ...],
    config: AtlasConfig | None = None,
) -> NegativeSpaceContract:
    """Propose target-agnostic ``OBSERVATIONALLY_EMPTY`` candidates from Split A only."""
    cfg = config or AtlasConfig()
    rows = _normalize_records(records, slot_kinds)
    label_axes = tuple(i for i, k in enumerate(slot_kinds) if k == "label")
    ord_axes = tuple(i for i, k in enumerate(slot_kinds) if k == "ordinal")
    if len(ord_axes) > 2:
        raise ValueError("max_ordinal_arity == 2: at most 2 ordinal slots supported in Phase 2")
    active_axes = tuple(sorted((*label_axes, *ord_axes)))
    has_ord = bool(ord_axes)

    row_hashes = frozenset(canonical_row_hash(r) for r in rows)
    coord_hashes = frozenset(canonical_coord_hash(r, ord_axes if has_ord else active_axes) for r in rows)
    cfg_dig = config_hash(cfg)

    if len(ord_axes) == 2 and len(rows) < cfg.min_ordinal_n:
        return seal_contract(
            slot_kinds=slot_kinds,
            active_axes=active_axes,
            has_ordinal=has_ord,
            split_a_count=len(rows),
            split_a_hashes=row_hashes,
            split_a_coord_hashes=coord_hashes,
            ordinal_knots=(),
            discrete_cells=(),
            ordinal_regions=(),
            marginal_tail_candidates=(),
            abstention_reason="INSUFFICIENT_POWER",
            config_digest=cfg_dig,
        )
    if len(ord_axes) < 2 and len(rows) < 2 * cfg.min_cond_n:
        return seal_contract(
            slot_kinds=slot_kinds,
            active_axes=active_axes,
            has_ordinal=has_ord,
            split_a_count=len(rows),
            split_a_hashes=row_hashes,
            split_a_coord_hashes=coord_hashes,
            ordinal_knots=(),
            discrete_cells=(),
            ordinal_regions=(),
            marginal_tail_candidates=(),
            abstention_reason="INSUFFICIENT_POWER",
            config_digest=cfg_dig,
        )

    disc_cells = _propose_discrete_cells(rows, label_axes, cfg) if len(label_axes) >= 2 else ()
    ord_knots: tuple[OrdinalAxisKnots, ...] = ()
    ord_regions: tuple[OrdinalRegionHypothesis, ...] = ()
    tails: tuple[TailDiagnostic, ...] = ()
    if len(ord_axes) == 2:
        ord_knots, ord_regions, tails = _propose_ordinal_regions(rows, (ord_axes[0], ord_axes[1]), cfg)

    # Cap combined hypotheses at config.max_regions.
    rem = max(0, cfg.max_regions - len(disc_cells))
    ord_regions = ord_regions[:rem]
    return seal_contract(
        slot_kinds=slot_kinds,
        active_axes=active_axes,
        has_ordinal=has_ord,
        split_a_count=len(rows),
        split_a_hashes=row_hashes,
        split_a_coord_hashes=coord_hashes,
        ordinal_knots=ord_knots,
        discrete_cells=disc_cells,
        ordinal_regions=ord_regions,
        marginal_tail_candidates=tails,
        abstention_reason=None,
        config_digest=cfg_dig,
    )


def query_region(
    contract: NegativeSpaceContract,
    audit: NegativeSpaceAuditResult,
    row: Sequence[SlotValue],
) -> PassiveVerdict:
    """Classify a point strictly using the audited passive atlas (passive verdicts only)."""
    if not verify_contract_sha256(contract):
        raise ValueError("CONTRACT_TAMPERED: SHA-256 contract digest mismatch")
    if audit.contract_sha256 != contract.contract_sha256:
        raise ValueError("CONTRACT_TAMPERED: audit does not match contract digest")
    if audit.verdict == "REFUSED":
        raise ValueError(f"cannot query refused audit ({audit.refusal_reason})")
    norm_row = normalize_record(row, contract.slot_kinds)
    status_by_id = {a.region_id: a.status for a in audit.region_audits}
    severity: dict[PassiveVerdict, int] = {
        "ALLOWED": 0,
        "UNCOVERED": 1,
        "DEPLETED_SOFT": 2,
        "OBSERVATIONALLY_EMPTY": 3,
    }
    best: PassiveVerdict = "ALLOWED"

    def _upgrade(cand: PassiveVerdict) -> None:
        nonlocal best
        if severity[cand] > severity[best]:
            best = cand

    for cell in contract.discrete_cells:
        if all(
            canonical_value_tag(norm_row[ax]) == canonical_value_tag(val)
            for ax, val in zip(cell.axes, cell.values, strict=True)
        ):
            st = status_by_id.get(cell.region_id)
            if st == "OBSERVATIONALLY_EMPTY":
                _upgrade("OBSERVATIONALLY_EMPTY")
            elif st == "DEPLETED_SOFT":
                _upgrade("DEPLETED_SOFT")
            elif st == "UNCOVERED":
                _upgrade("UNCOVERED")

    knot_map = {k.axis_index: k for k in contract.ordinal_knots}
    for reg in contract.ordinal_regions:
        ax_u, ax_v = reg.axes
        if ax_u not in knot_map or ax_v not in knot_map:
            continue
        u = float(map_to_copula(knot_map[ax_u], np.array([float(norm_row[ax_u])]))[0])
        v = float(map_to_copula(knot_map[ax_v], np.array([float(norm_row[ax_v])]))[0])
        in_u = (reg.u_bounds[0] <= u < reg.u_bounds[1]) or (reg.u_bounds[1] >= 1.0 and u == 1.0)
        in_v = (reg.v_bounds[0] <= v < reg.v_bounds[1]) or (reg.v_bounds[1] >= 1.0 and v == 1.0)
        if in_u and in_v:
            st = status_by_id.get(reg.region_id)
            if st == "OBSERVATIONALLY_EMPTY":
                _upgrade("OBSERVATIONALLY_EMPTY")
            elif st == "DEPLETED_SOFT":
                _upgrade("DEPLETED_SOFT")
            elif st == "UNCOVERED":
                _upgrade("UNCOVERED")

    for tail in contract.marginal_tail_candidates:
        ax_u, ax_v = tail.axes
        if ax_u not in knot_map or ax_v not in knot_map:
            continue
        u = float(map_to_copula(knot_map[ax_u], np.array([float(norm_row[ax_u])]))[0])
        v = float(map_to_copula(knot_map[ax_v], np.array([float(norm_row[ax_v])]))[0])
        in_u = (tail.u_bounds[0] <= u < tail.u_bounds[1]) or (tail.u_bounds[1] >= 1.0 and u == 1.0)
        in_v = (tail.v_bounds[0] <= v < tail.v_bounds[1]) or (tail.v_bounds[1] >= 1.0 and v == 1.0)
        if in_u and in_v:
            _upgrade("UNCOVERED")

    return best
