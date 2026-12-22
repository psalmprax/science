"""Independent Split-B referee for Step-0 structure contracts.

Status: experimental

Strict ``AGENTS.md §1.1`` separation: imports ONLY ``contract.py`` (+ stdlib,
NumPy, SciPy). Zero imports from ``cliff_stagger.py`` or ``apedp_referee``.

Mandatory audit checks on Split B:
1. SHA-256 contract integrity (``CONTRACT_TAMPERED``) and strict row + coordinate
   disjointness firewall against Split A (``SPLIT_CONTAMINATION``).
2. Finite-sample exact power floor ``min_side_n`` per side (``INSUFFICIENT_POWER``).
3. Distribution-free Phipson-Smyth permutation ``p``-values using exact
   disjoint non-overlapping 3-point residuals (strictly independent across
   sites under i.i.d. white noise; zero double-counting across 2D axes).
   Certification uses exact Bonferroni FWER control (``p <= alpha / M``).
   The reported ``e_value = 0.25 * p^{-0.75}`` is an exact admissible Vovk-Wang
   calibrator (``int_0^1 e(u) du = 1``) provided for informational magnitude
   only — certification is gated strictly on Bonferroni ``p <= alpha / M``.
4. For ``LEVEL`` and ``SLOPE_KINK`` cliffs:
   - Robust ``soft_l1`` smooth continuous-quadratic/cubic baseline subtraction
     (kills steep smooth curves like ``tanh``, ``exp``, ``x^3`` and missing-``x`` gaps).
   - Monotone rank-normalized check recorded as ``rank_invariant``.
   - On 1D streams, a ``block_len`` block-permutation null on first differences
     (kills AR(1) and Brownian random-walk excursions).
5. ``DISPERSION_SHIFT`` certified strictly separately via local residual
   dispersion (median absolute deviation around a smooth robust quadratic) and
   never promoted as ``LEVEL`` or ``SLOPE_KINK``.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest, rankdata

from apedp_dyn.structure_hunter.contract import (
    CliffHypothesis,
    HunterConfig,
    HypothesisAudit,
    StaggerHypothesis,
    StructureAuditResult,
    StructureContract,
    VerdictKind,
    canonical_coord_hash,
    canonical_row_hash,
    config_hash,
    verify_contract_sha256,
)


def _vovk_wang_evalue(p_value: float) -> float:
    """Exact admissible p-to-e calibrator ``0.25 * p^{-0.75}`` (``int_0^1 e(u) du = 1``)."""
    p = max(min(float(p_value), 1.0), 1e-12)
    return float(0.25 * (p ** (-0.75)))


def _residue_codes(values: np.ndarray, step: float, anchor: float, modulus: int) -> np.ndarray:
    ticks = np.round((values - anchor) / step).astype(np.int64)
    out: np.ndarray = np.mod(ticks, modulus)
    return out


def _interp_residuals_by_slice(
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    primary_axis: int,
    *,
    disjoint_triples: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    other_axes = tuple(ax for ax in ordinal_axes if ax != primary_axis)
    groups: dict[tuple[float, ...], list[int]] = defaultdict(list)
    if other_axes:
        for i in range(data.shape[0]):
            groups[tuple(float(data[i, ax]) for ax in other_axes)].append(i)
    else:
        groups[()] = list(range(data.shape[0]))

    idxs: list[int] = []
    resids: list[float] = []
    for members in groups.values():
        if len(members) < 3:
            continue
        arr_idx: np.ndarray = np.asarray(members, dtype=np.int64)
        xs = data[arr_idx, primary_axis]
        ys = data[arr_idx, response_axis]
        order = np.argsort(xs, kind="mergesort")
        arr_idx = arr_idx[order]
        xs = xs[order]
        ys = ys[order]
        ux, inv = np.unique(xs, return_inverse=True)
        if ux.size < 3:
            continue
        if ux.size == xs.size:
            dx_tot = xs[2:] - xs[:-2]
            good = dx_tot > 0.0
            frac = np.where(good, (xs[1:-1] - xs[:-2]) / np.where(good, dx_tot, 1.0), 0.5)
            pred = ys[:-2] + frac * (ys[2:] - ys[:-2])
            r = ys[1:-1] - pred
            step_k = 3 if disjoint_triples else 1
            for k in range(0, r.size, step_k):
                if good[k]:
                    idxs.append(int(arr_idx[k + 1]))
                    resids.append(float(r[k]))
        else:
            med_y = np.array([float(np.median(ys[inv == g])) for g in range(ux.size)], dtype=float)
            dx_tot = ux[2:] - ux[:-2]
            frac = (ux[1:-1] - ux[:-2]) / dx_tot
            pred_u = med_y[:-2] + frac * (med_y[2:] - med_y[:-2])
            step_g = 3 if disjoint_triples else 1
            for g in range(1, ux.size - 1, step_g):
                match = np.where(inv == g)[0]
                if disjoint_triples:
                    m_i = int(match[0])
                    idxs.append(int(arr_idx[m_i]))
                    resids.append(float(med_y[g] - pred_u[g - 1]))
                else:
                    for m_i in match:
                        idxs.append(int(arr_idx[m_i]))
                        resids.append(float(ys[m_i] - pred_u[g - 1]))
    return np.asarray(idxs, dtype=np.int64), np.asarray(resids, dtype=float)


def _kw_stat(ranks: np.ndarray, labels: np.ndarray, n_groups: int, tie_factor: float) -> float:
    n = ranks.size
    if n <= n_groups or tie_factor <= 0.0:
        return 0.0
    counts: np.ndarray = np.bincount(labels, minlength=n_groups).astype(float)
    present = counts > 0
    if int(np.sum(present)) < 2:
        return 0.0
    sums = np.bincount(labels, weights=ranks, minlength=n_groups)
    h_raw = (12.0 / (n * (n + 1.0))) * float(np.sum((sums[present] ** 2) / counts[present])) - 3.0 * (n + 1.0)
    return h_raw / tie_factor


def _audit_stagger(
    hyp: StaggerHypothesis,
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    config: HunterConfig,
    bonf_alpha: float,
    rng: np.random.Generator,
) -> HypothesisAudit:
    # Disjoint stride-3 triples along the first lattice axis (no double-counting, zero shared endpoints).
    r_idx, r_val = _interp_residuals_by_slice(
        data, ordinal_axes, response_axis, hyp.axis_indices[0], disjoint_triples=True
    )

    if r_idx.size < 2 * config.min_side_n:
        return HypothesisAudit(
            category="STAGGER",
            axis_indices=hyp.axis_indices,
            location=None,
            moduli=hyp.moduli,
            n_effective=int(r_idx.size),
            statistic=0.0,
            p_value=1.0,
            e_value=0.25,
            bonferroni_threshold=bonf_alpha,
            certified=False,
            note="INSUFFICIENT_POWER",
        )

    codes_list = [
        _residue_codes(data[r_idx, ax], step, anchor, m)
        for ax, step, anchor, m in zip(hyp.axis_indices, hyp.lattice_steps, hyp.anchor_values, hyp.moduli, strict=True)
    ]
    n_groups = 1
    joint: np.ndarray = np.zeros(r_idx.size, dtype=np.int64)
    for col, m in zip(codes_list, hyp.moduli, strict=True):
        joint = joint * m + col
        n_groups *= m

    counts = np.bincount(joint, minlength=n_groups)
    if int(np.min(counts)) < max(4, config.min_side_n // 2):
        return HypothesisAudit(
            category="STAGGER",
            axis_indices=hyp.axis_indices,
            location=None,
            moduli=hyp.moduli,
            n_effective=int(r_idx.size),
            statistic=0.0,
            p_value=1.0,
            e_value=0.25,
            bonferroni_threshold=bonf_alpha,
            certified=False,
            note="INSUFFICIENT_POWER",
        )

    ranks: np.ndarray = np.asarray(rankdata(r_val), dtype=float)
    n = ranks.size
    _, tie_counts = np.unique(ranks, return_counts=True)
    tie_factor = 1.0 - float(np.sum(tie_counts**3 - tie_counts)) / max(float(n**3 - n), 1.0)
    if tie_factor <= 0.0:
        return HypothesisAudit(
            category="STAGGER",
            axis_indices=hyp.axis_indices,
            location=None,
            moduli=hyp.moduli,
            n_effective=int(n),
            statistic=0.0,
            p_value=1.0,
            e_value=0.25,
            bonferroni_threshold=bonf_alpha,
            certified=False,
            note="CONSTANT_RESIDUALS",
        )

    t_obs = _kw_stat(ranks, joint, n_groups, tie_factor)
    denom_vec: np.ndarray = counts.astype(float)
    n_perm = config.n_permutations
    ge_count = 0
    batch_sz = 200
    done = 0
    base_const = 12.0 / (n * (n + 1.0))
    shift_const = 3.0 * (n + 1.0)
    ind: np.ndarray = np.zeros((n, n_groups), dtype=float)
    ind[np.arange(n), joint] = 1.0
    while done < n_perm:
        cur = min(batch_sz, n_perm - done)
        perm_ranks: np.ndarray = np.empty((cur, n), dtype=float)
        for b in range(cur):
            perm_ranks[b] = ranks[rng.permutation(n)]
        sums = perm_ranks @ ind
        h_batch = (base_const * np.sum((sums * sums) / denom_vec[None, :], axis=1) - shift_const) / tie_factor
        ge_count += int(np.sum(h_batch >= t_obs - 1e-12))
        done += cur

    p_val = (1.0 + ge_count) / (1.0 + n_perm)
    e_val = _vovk_wang_evalue(p_val)
    return HypothesisAudit(
        category="STAGGER",
        axis_indices=hyp.axis_indices,
        location=None,
        moduli=hyp.moduli,
        n_effective=int(n),
        statistic=float(t_obs),
        p_value=float(p_val),
        e_value=float(e_val),
        bonferroni_threshold=float(bonf_alpha),
        certified=bool(p_val <= bonf_alpha),
    )


def _slice_robust_scale(slices: list[tuple[np.ndarray, np.ndarray]]) -> float:
    diffs: list[float] = []
    for xs, ys in slices:
        if xs.size < 3:
            continue
        dx = xs[2:] - xs[:-2]
        good = dx > 0.0
        frac = np.where(good, (xs[1:-1] - xs[:-2]) / np.where(good, dx, 1.0), 0.5)
        r = ys[1:-1] - (ys[:-2] + frac * (ys[2:] - ys[:-2]))
        diffs.extend(float(v) for v in r[good])
    if not diffs:
        return 1.0
    arr: np.ndarray = np.asarray(diffs, dtype=float)
    mad = float(np.median(np.abs(arr - np.median(arr))))
    return max(1.4826 * mad, 1e-6)


def _destagger_slice(xs: np.ndarray, ys: np.ndarray, codes: np.ndarray, modulus: int, f_scale: float = 1.0) -> np.ndarray:
    """Subtract unbiased within-slice residue offsets strictly within Split B via exact linear design."""
    if xs.size < max(6, modulus * 2):
        return ys
    dx_tot = xs[2:] - xs[:-2]
    good = dx_tot > 0.0
    if int(np.sum(good)) < max(4, modulus):
        return ys
    frac = (xs[1:-1][good] - xs[:-2][good]) / dx_tot[good]
    r = ys[1:-1][good] - ((1.0 - frac) * ys[:-2][good] + frac * ys[2:][good])
    c_l = codes[:-2][good]
    c_m = codes[1:-1][good]
    c_r = codes[2:][good]
    n_eq = r.size
    design: np.ndarray = np.zeros((n_eq, modulus), dtype=float)
    row_i = np.arange(n_eq)
    design[row_i, c_m] += 1.0
    design[row_i, c_l] -= 1.0 - frac
    design[row_i, c_r] -= frac
    mad = float(np.median(np.abs(r - np.median(r))))
    scale = max(1.4826 * mad, f_scale * 1e-3, 1e-6)
    inv_s2 = 1.0 / (scale * scale)
    beta: np.ndarray = np.zeros(modulus, dtype=float)
    for _ in range(8):
        resid = design @ beta - r
        w = 1.0 / np.sqrt(1.0 + resid * resid * inv_s2)
        wd = design * w[:, None]
        gram = wd.T @ design + 1e-6 * np.eye(modulus)
        rhs = wd.T @ r
        try:
            beta_new: np.ndarray = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            break
        beta_new -= float(np.mean(beta_new))
        if float(np.max(np.abs(beta_new - beta))) <= 1e-6 * (1.0 + float(np.max(np.abs(beta)))):
            beta = beta_new
            break
        beta = beta_new
    adj: np.ndarray = ys - beta[codes]
    return adj


def _group_slices_ref(
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    hyp: CliffHypothesis,
) -> list[tuple[np.ndarray, np.ndarray]]:
    other_axes = tuple(ax for ax in ordinal_axes if ax != hyp.axis_index)
    primary_mod: tuple[float, float, int] | None = None
    for ax, step, anchor, m in zip(
        hyp.strata_axes, hyp.strata_steps, hyp.strata_anchors, hyp.strata_moduli, strict=True
    ):
        if ax == hyp.axis_index:
            primary_mod = (step, anchor, m)
            break
    groups: dict[tuple[float, ...], list[int]] = defaultdict(list)
    for i in range(data.shape[0]):
        key = tuple(float(data[i, ax]) for ax in other_axes)
        groups[key].append(i)
    slices: list[tuple[np.ndarray, np.ndarray]] = []
    for idxs in groups.values():
        if len(idxs) < 6:
            continue
        arr_i: np.ndarray = np.asarray(idxs, dtype=np.int64)
        order = np.argsort(data[arr_i, hyp.axis_index], kind="mergesort")
        xs = data[arr_i[order], hyp.axis_index]
        ys = data[arr_i[order], response_axis]
        if primary_mod is not None:
            step, anchor, m = primary_mod
            codes = _residue_codes(xs, step, anchor, m)
            ys = _destagger_slice(xs, ys, codes, m)
        slices.append((xs, ys))
    return slices


def _robust_fit_residuals(design: np.ndarray, y: np.ndarray, f_scale: float, n_iter: int = 8) -> tuple[np.ndarray, float]:
    """Fast convex ``soft_l1`` IRLS solver resistant to heavy-tailed outliers."""
    y_c = y - float(np.median(y))
    inv_s2 = 1.0 / (f_scale * f_scale)
    try:
        beta: np.ndarray = np.linalg.lstsq(design, y_c, rcond=None)[0]
    except np.linalg.LinAlgError:
        beta = np.zeros(design.shape[1], dtype=float)
    for _ in range(n_iter):
        r = design @ beta - y_c
        w = 1.0 / np.sqrt(1.0 + r * r * inv_s2)
        wd = design * w[:, None]
        gram = wd.T @ design
        rhs = wd.T @ y_c
        try:
            beta_new: np.ndarray = np.linalg.solve(gram + 1e-12 * np.eye(design.shape[1]), rhs)
        except np.linalg.LinAlgError:
            break
        if float(np.max(np.abs(beta_new - beta))) <= 1e-6 * (1.0 + float(np.max(np.abs(beta)))):
            beta = beta_new
            break
        beta = beta_new
    fun: np.ndarray = design @ beta - y_c
    loss = float(np.sum(np.sqrt(1.0 + fun * fun * inv_s2) - 1.0))
    return fun, loss


def _paired_contrast_delta(t: np.ndarray, y: np.ndarray, kind: str, f_scale: float) -> tuple[float, np.ndarray, np.ndarray]:
    """Matched-dof robust contrast: smooth cubic null vs quad+hinge (``SLOPE_KINK``) or quad+step (``LEVEL``)."""
    t_scale = max(float(np.max(np.abs(t))), 1e-12)
    u = t / t_scale
    n = t.size
    if n >= 10:
        design_null = np.column_stack([np.ones(n), u, u * u, u * u * u])
        if kind == "SLOPE_KINK":
            design_alt = np.column_stack([np.ones(n), u, u * u, np.maximum(0.0, u)])
        else:
            design_alt = np.column_stack([np.ones(n), u, u * u, (t >= 0.0).astype(float)])
    else:
        design_null = np.column_stack([np.ones(n), u, u * u])
        if kind == "SLOPE_KINK":
            design_alt = np.column_stack([np.ones(n), u, np.maximum(0.0, u)])
        else:
            design_alt = np.column_stack([np.ones(n), u, (t >= 0.0).astype(float)])
    fun_n, loss_n = _robust_fit_residuals(design_null, y, f_scale)
    fun_a, loss_a = _robust_fit_residuals(design_alt, y, f_scale)
    return float(loss_n - loss_a), fun_n, fun_a


def _kink_sign_statistic(t: np.ndarray, resid_null: np.ndarray) -> float:
    """Measure V-shaped residual slope change after subtracting the smooth continuous null."""
    left = resid_null[t < 0.0]
    right = resid_null[t >= 0.0]
    if left.size < 3 or right.size < 3:
        return 0.0
    tl = t[t < 0.0]
    tr = t[t >= 0.0]
    hl = tl.size // 2
    hr = tr.size // 2
    sl = float(np.median(left[hl:]) - np.median(left[:hl])) / max(float(np.median(tl[hl:]) - np.median(tl[:hl])), 1e-12)
    sr = float(np.median(right[hr:]) - np.median(right[:hr])) / max(float(np.median(tr[hr:]) - np.median(tr[:hr])), 1e-12)
    return abs(sr - sl)


def _block_perm_1d_null_p(
    xs: np.ndarray,
    ys: np.ndarray,
    split_value: float,
    half_window: float,
    kind: str,
    f_scale: float,
    obs_delta: float,
    block_len: int,
    n_perm: int,
    rng: np.random.Generator,
) -> float:
    """First-difference block-permutation null defending 1D cliffs against AR(1) and random walks."""
    if xs.size < 12:
        return 1.0
    dx = np.diff(xs)
    dy = np.diff(ys)
    n_inc = dy.size
    if n_inc <= block_len:
        return 1.0
    blocks_dy = [dy[i : i + block_len] for i in range(0, n_inc, block_len)]
    blocks_dx = [dx[i : i + block_len] for i in range(0, n_inc, block_len)]
    n_blocks = len(blocks_dy)
    # Use exact local increment jump at split_value for LEVEL so shuffling a single deterministic
    # step block anywhere inside half_window does not inflate the null to ~0.5.
    if kind == "LEVEL":
        split_idx = int(np.searchsorted(xs, split_value))
        # Clamp strictly inside [0, n_inc - 1].
        split_idx = max(1, min(split_idx, n_inc))
        local_w = max(1, min(block_len, 3))
        lo_s = max(0, split_idx - local_w)
        hi_s = min(ys.size, split_idx + local_w)
        obs_jump = abs(float(np.median(ys[split_idx:hi_s])) - float(np.median(ys[lo_s:split_idx])))
        ge_j = 0
        eff_j = min(n_perm, 499)
        for _ in range(eff_j):
            order = rng.permutation(n_blocks)
            dy_p = np.concatenate([blocks_dy[int(k)] for k in order])
            y_p = ys[0] + np.concatenate([[0.0], np.cumsum(dy_p)])
            jump_p = abs(float(np.median(y_p[split_idx:hi_s])) - float(np.median(y_p[lo_s:split_idx])))
            if jump_p >= obs_jump - 1e-12:
                ge_j += 1
        return (1.0 + ge_j) / (1.0 + eff_j)
    ge = 0
    eff_perm = min(n_perm, 499)
    for _ in range(eff_perm):
        order = rng.permutation(n_blocks)
        dy_p = np.concatenate([blocks_dy[int(k)] for k in order])
        dx_p = np.concatenate([blocks_dx[int(k)] for k in order])
        x_p = xs[0] + np.concatenate([[0.0], np.cumsum(dx_p)])
        y_p = ys[0] + np.concatenate([[0.0], np.cumsum(dy_p)])
        mask = (x_p >= split_value - half_window) & (x_p <= split_value + half_window)
        tx = x_p[mask] - split_value
        ty = y_p[mask]
        if int(np.sum(tx < 0.0)) < 4 or int(np.sum(tx >= 0.0)) < 4:
            # Conservative: treat un-evaluable permutation as >= obs so p_walk stays super-uniform.
            ge += 1
            continue
        stat, _fn, _fa = _paired_contrast_delta(tx, ty, kind, f_scale)
        if stat >= obs_delta - 1e-12:
            ge += 1
    return (1.0 + ge) / (1.0 + eff_perm)


def _dispersion_perm_p(
    abs_r_left: np.ndarray,
    abs_r_right: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Two-sided rank-sum dispersion shift test on absolute smooth-null residuals."""
    pooled = np.concatenate([abs_r_left, abs_r_right])
    ranks: np.ndarray = np.asarray(rankdata(pooled), dtype=float)
    nl = abs_r_left.size
    n = pooled.size
    obs = abs(float(np.mean(ranks[nl:])) - float(np.mean(ranks[:nl])))
    eff = min(n_perm, 999)
    ge = 0
    for _ in range(eff):
        pr = ranks[rng.permutation(n)]
        stat = abs(float(np.mean(pr[nl:])) - float(np.mean(pr[:nl])))
        if stat >= obs - 1e-12:
            ge += 1
    return obs, (1.0 + ge) / (1.0 + eff)


def _audit_cliff(
    hyp: CliffHypothesis,
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    config: HunterConfig,
    bonf_alpha: float,
    rng: np.random.Generator,
) -> HypothesisAudit:
    slices = _group_slices_ref(data, ordinal_axes, response_axis, hyp)
    if len(ordinal_axes) >= 2:
        if len(slices) < max(6, config.min_side_n // 2):
            return HypothesisAudit(
                category=hyp.kind,
                axis_indices=(hyp.axis_index,),
                location=hyp.split_value,
                moduli=hyp.strata_moduli,
                n_effective=len(slices),
                statistic=0.0,
                p_value=1.0,
                e_value=0.25,
                bonferroni_threshold=bonf_alpha,
                certified=False,
                note="INSUFFICIENT_POWER",
            )
        is_multi = True
    else:
        is_multi = False
    f_scale = _slice_robust_scale(slices) if slices else 1.0

    if is_multi:
        deltas: list[float] = []
        rank_deltas: list[float] = []
        disp_obs_list: list[float] = []
        for xs, ys in slices:
            mask = (xs >= hyp.split_value - hyp.half_window) & (xs <= hyp.split_value + hyp.half_window)
            tx = xs[mask] - hyp.split_value
            ty = ys[mask]
            if int(np.sum(tx < 0.0)) < 3 or int(np.sum(tx >= 0.0)) < 3:
                continue
            if hyp.kind == "DISPERSION_SHIFT":
                t_sc = max(float(np.max(np.abs(tx))), 1e-12)
                u = tx / t_sc
                design_q = np.column_stack([np.ones(tx.size), u, u * u])
                fun_q, _ = _robust_fit_residuals(design_q, ty, f_scale)
                ar = np.abs(fun_q)
                ml = max(float(np.median(ar[tx < 0.0])), 1e-12)
                mr = max(float(np.median(ar[tx >= 0.0])), 1e-12)
                disp_obs_list.append(math.log(mr / ml))
            else:
                delta, _fn, _fa = _paired_contrast_delta(tx, ty, hyp.kind, f_scale)
                deltas.append(delta)
                tx_rank: np.ndarray = np.asarray(rankdata(xs[mask]), dtype=float)
                split_r = (float(np.median(tx_rank[tx >= 0.0])) + float(np.median(tx_rank[tx < 0.0]))) * 0.5
                r_delta, _, _ = _paired_contrast_delta(tx_rank - split_r, ty, hyp.kind, f_scale)
                rank_deltas.append(r_delta)

        if hyp.kind == "DISPERSION_SHIFT":
            n_eff = len(disp_obs_list)
            if n_eff < config.min_side_n:
                return HypothesisAudit(
                    category="DISPERSION_SHIFT",
                    axis_indices=(hyp.axis_index,),
                    location=hyp.split_value,
                    moduli=hyp.strata_moduli,
                    n_effective=n_eff,
                    statistic=0.0,
                    p_value=1.0,
                    e_value=0.25,
                    bonferroni_threshold=bonf_alpha,
                    certified=False,
                    note="INSUFFICIENT_POWER",
                )
            arr_d: np.ndarray = np.asarray(disp_obs_list, dtype=float)
            pos_d = int(np.sum(arr_d > 0.0))
            p_val = float(binomtest(pos_d, n_eff, 0.5, alternative="two-sided").pvalue)
            return HypothesisAudit(
                category="DISPERSION_SHIFT",
                axis_indices=(hyp.axis_index,),
                location=hyp.split_value,
                moduli=hyp.strata_moduli,
                n_effective=n_eff,
                statistic=float(np.median(arr_d)),
                p_value=p_val,
                e_value=_vovk_wang_evalue(p_val),
                bonferroni_threshold=bonf_alpha,
                certified=bool(p_val <= bonf_alpha),
            )

        nz = [d for d in deltas if abs(d) > 1e-9]
        if len(nz) < config.min_side_n:
            return HypothesisAudit(
                category=hyp.kind,
                axis_indices=(hyp.axis_index,),
                location=hyp.split_value,
                moduli=hyp.strata_moduli,
                n_effective=len(nz),
                statistic=0.0,
                p_value=1.0,
                e_value=0.25,
                bonferroni_threshold=bonf_alpha,
                certified=False,
                note="INSUFFICIENT_POWER" if len(deltas) < config.min_side_n else "NO_CONTRAST_OVER_SMOOTH_NULL",
            )
        n_pos = sum(1 for d in nz if d > 0.0)
        p_val = float(binomtest(n_pos, len(nz), 0.5, alternative="greater").pvalue)
        nz_r = [d for d in rank_deltas if abs(d) > 1e-9]
        p_rank = (
            float(binomtest(sum(1 for d in nz_r if d > 0.0), len(nz_r), 0.5, alternative="greater").pvalue)
            if len(nz_r) >= 6
            else 1.0
        )
        return HypothesisAudit(
            category=hyp.kind,
            axis_indices=(hyp.axis_index,),
            location=hyp.split_value,
            moduli=hyp.strata_moduli,
            n_effective=len(nz),
            statistic=float(np.median(deltas)),
            p_value=p_val,
            e_value=_vovk_wang_evalue(p_val),
            bonferroni_threshold=bonf_alpha,
            certified=bool(p_val <= bonf_alpha),
            rank_invariant=bool(p_rank <= bonf_alpha),
        )

    # Single 1D stream case.
    xs = data[:, hyp.axis_index]
    ys = data[:, response_axis]
    order = np.argsort(xs, kind="mergesort")
    xs, ys = xs[order], ys[order]
    mask = (xs >= hyp.split_value - hyp.half_window) & (xs <= hyp.split_value + hyp.half_window)
    tx = xs[mask] - hyp.split_value
    ty = ys[mask]
    n_lo = int(np.sum(tx < 0.0))
    n_hi = int(np.sum(tx >= 0.0))
    if n_lo < config.min_side_n or n_hi < config.min_side_n:
        return HypothesisAudit(
            category=hyp.kind,
            axis_indices=(hyp.axis_index,),
            location=hyp.split_value,
            moduli=hyp.strata_moduli,
            n_effective=min(n_lo, n_hi),
            statistic=0.0,
            p_value=1.0,
            e_value=0.25,
            bonferroni_threshold=bonf_alpha,
            certified=False,
            note="INSUFFICIENT_POWER",
        )

    f_1d = _slice_robust_scale([(xs, ys)])
    if hyp.kind == "DISPERSION_SHIFT":
        t_sc = max(float(np.max(np.abs(tx))), 1e-12)
        u = tx / t_sc
        design_q = np.column_stack([np.ones(tx.size), u, u * u])
        fun_q, _ = _robust_fit_residuals(design_q, ty, f_1d)
        ar = np.abs(fun_q)
        obs_stat, p_val = _dispersion_perm_p(ar[tx < 0.0], ar[tx >= 0.0], config.n_permutations, rng)
        return HypothesisAudit(
            category="DISPERSION_SHIFT",
            axis_indices=(hyp.axis_index,),
            location=hyp.split_value,
            moduli=hyp.strata_moduli,
            n_effective=int(tx.size),
            statistic=obs_stat,
            p_value=p_val,
            e_value=_vovk_wang_evalue(p_val),
            bonferroni_threshold=bonf_alpha,
            certified=bool(p_val <= bonf_alpha),
        )

    delta_obs, fun_n, _fun_a = _paired_contrast_delta(tx, ty, hyp.kind, f_1d)
    if delta_obs <= 1e-9:
        return HypothesisAudit(
            category=hyp.kind,
            axis_indices=(hyp.axis_index,),
            location=hyp.split_value,
            moduli=hyp.strata_moduli,
            n_effective=int(tx.size),
            statistic=delta_obs,
            p_value=1.0,
            e_value=0.25,
            bonferroni_threshold=bonf_alpha,
            certified=False,
            note="NO_CONTRAST_OVER_SMOOTH_NULL",
        )

    if hyp.kind == "LEVEL":
        left_r = fun_n[tx < 0.0]
        right_r = fun_n[tx >= 0.0]
        obs_r = abs(float(np.median(right_r)) - float(np.median(left_r)))
        pooled = np.concatenate([left_r, right_r])
        n_tot = pooled.size
        nl = left_r.size
        ge_r = 0
        eff_r = min(config.n_permutations, 499)
        for _ in range(eff_r):
            p_arr = pooled[rng.permutation(n_tot)]
            if abs(float(np.median(p_arr[nl:])) - float(np.median(p_arr[:nl]))) >= obs_r - 1e-12:
                ge_r += 1
        p_resid = (1.0 + ge_r) / (1.0 + eff_r)
    else:
        obs_k = _kink_sign_statistic(tx, fun_n)
        ge_k = 0
        eff_k = min(config.n_permutations, 499)
        for _ in range(eff_k):
            signs = rng.choice([-1.0, 1.0], size=fun_n.size)
            if _kink_sign_statistic(tx, fun_n * signs) >= obs_k - 1e-12:
                ge_k += 1
        p_resid = (1.0 + ge_k) / (1.0 + eff_k)

    p_walk = _block_perm_1d_null_p(
        xs,
        ys,
        hyp.split_value,
        hyp.half_window,
        hyp.kind,
        f_1d,
        delta_obs,
        config.block_len,
        config.n_permutations,
        rng,
    )
    p_combined = max(p_resid, p_walk)
    tx_rank = np.asarray(rankdata(xs[mask]), dtype=float)
    split_r = (float(np.median(tx_rank[tx >= 0.0])) + float(np.median(tx_rank[tx < 0.0]))) * 0.5
    r_delta, _, _ = _paired_contrast_delta(tx_rank - split_r, ty, hyp.kind, f_1d)
    return HypothesisAudit(
        category=hyp.kind,
        axis_indices=(hyp.axis_index,),
        location=hyp.split_value,
        moduli=hyp.strata_moduli,
        n_effective=int(tx.size),
        statistic=float(delta_obs),
        p_value=float(p_combined),
        e_value=_vovk_wang_evalue(p_combined),
        bonferroni_threshold=float(bonf_alpha),
        certified=bool(p_combined <= bonf_alpha),
        rank_invariant=bool(r_delta > 0.0),
        walk_null_p_value=float(p_walk),
    )


def audit_structure_contract(
    contract: StructureContract,
    split_b_records: Sequence[Sequence[float]],
    config: HunterConfig | None = None,
) -> StructureAuditResult:
    """Independently verify a sealed ``StructureContract`` on disjoint Split-B data."""
    cfg = config or HunterConfig()
    if not verify_contract_sha256(contract):
        return StructureAuditResult(
            verdict="REFUSED",
            refusal_reason="CONTRACT_TAMPERED",
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=len(split_b_records),
            detail="SHA-256 contract digest mismatch",
        )
    if (
        not contract.ordinal_axes
        or len(set(contract.ordinal_axes)) != len(contract.ordinal_axes)
        or contract.response_axis in contract.ordinal_axes
    ):
        return StructureAuditResult(
            verdict="REFUSED",
            refusal_reason="INVALID_CONTRACT",
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=len(split_b_records),
            detail="contract axis indices invalid or overlapping",
        )
    if contract.config_digest != config_hash(cfg):
        return StructureAuditResult(
            verdict="REFUSED",
            refusal_reason="INVALID_CONTRACT",
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=len(split_b_records),
            detail="audit HunterConfig does not match sealed contract config_digest",
        )
    if not split_b_records:
        return StructureAuditResult(
            verdict="INSUFFICIENT_POWER",
            refusal_reason=None,
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=0,
            detail="empty Split B",
        )
    width = len(split_b_records[0])
    if any(len(r) != width for r in split_b_records) or any(
        ax < 0 or ax >= width for ax in (*contract.ordinal_axes, contract.response_axis)
    ):
        return StructureAuditResult(
            verdict="REFUSED",
            refusal_reason="INVALID_CONTRACT",
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=len(split_b_records),
            detail="Split B shape incompatible with contract axes",
        )

    for row in split_b_records:
        tup = tuple(float(v) for v in row)
        if canonical_row_hash(tup) in contract.split_a_hashes:
            return StructureAuditResult(
                verdict="REFUSED",
                refusal_reason="SPLIT_CONTAMINATION",
                stagger_audits=(),
                cliff_audits=(),
                dispersion_only_flags=(),
                split_b_count=len(split_b_records),
                detail="Split B contains a row hash already present in Split A",
            )
        if canonical_coord_hash(tup, contract.ordinal_axes) in contract.split_a_coord_hashes:
            return StructureAuditResult(
                verdict="REFUSED",
                refusal_reason="SPLIT_CONTAMINATION",
                stagger_audits=(),
                cliff_audits=(),
                dispersion_only_flags=(),
                split_b_count=len(split_b_records),
                detail="Split B contains an ordinal coordinate already present in Split A",
            )

    data: np.ndarray = np.asarray(split_b_records, dtype=float)
    if not np.all(np.isfinite(data)):
        return StructureAuditResult(
            verdict="REFUSED",
            refusal_reason="INVALID_CONTRACT",
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=len(split_b_records),
            detail="Split B contains non-finite values",
        )

    if data.shape[0] < 2 * cfg.min_side_n:
        return StructureAuditResult(
            verdict="INSUFFICIENT_POWER",
            refusal_reason=None,
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=int(data.shape[0]),
            detail="Split B below 2 * min_side_n power floor",
        )

    total_hyps = len(contract.staggers) + len(contract.cliffs)
    if total_hyps == 0:
        verdict: VerdictKind = (
            "INSUFFICIENT_POWER" if contract.abstention_reason == "INSUFFICIENT_POWER" else "NO_STRUCTURE_FOUND"
        )
        return StructureAuditResult(
            verdict=verdict,
            refusal_reason=None,
            stagger_audits=(),
            cliff_audits=(),
            dispersion_only_flags=(),
            split_b_count=int(data.shape[0]),
            detail=contract.abstention_reason or "no hypotheses proposed on Split A",
        )

    bonf_alpha = cfg.alpha / total_hyps
    rng = np.random.default_rng(cfg.seed + 10_007)

    stagger_audits = tuple(
        _audit_stagger(s, data, contract.ordinal_axes, contract.response_axis, cfg, bonf_alpha, rng)
        for s in contract.staggers
    )
    all_cliff_audits = [
        _audit_cliff(c, data, contract.ordinal_axes, contract.response_axis, cfg, bonf_alpha, rng)
        for c in contract.cliffs
    ]
    structural_audits = tuple(a for a in all_cliff_audits if a.category in ("LEVEL", "SLOPE_KINK"))
    dispersion_audits = tuple(a for a in all_cliff_audits if a.category == "DISPERSION_SHIFT")

    any_cert = any(a.certified for a in (*stagger_audits, *structural_audits, *dispersion_audits))
    all_low_power = all(a.note == "INSUFFICIENT_POWER" for a in (*stagger_audits, *structural_audits, *dispersion_audits))
    if any_cert:
        return StructureAuditResult(
            verdict="CERTIFIED",
            refusal_reason=None,
            stagger_audits=stagger_audits,
            cliff_audits=structural_audits,
            dispersion_only_flags=dispersion_audits,
            split_b_count=int(data.shape[0]),
            detail="one or more hypotheses cleared Split-B Bonferroni certification",
        )
    if all_low_power or contract.abstention_reason == "INSUFFICIENT_POWER":
        return StructureAuditResult(
            verdict="INSUFFICIENT_POWER",
            refusal_reason=None,
            stagger_audits=stagger_audits,
            cliff_audits=structural_audits,
            dispersion_only_flags=dispersion_audits,
            split_b_count=int(data.shape[0]),
            detail="all candidate hypotheses lacked Split-B power",
        )
    return StructureAuditResult(
        verdict="NO_STRUCTURE_FOUND",
        refusal_reason=None,
        stagger_audits=stagger_audits,
        cliff_audits=structural_audits,
        dispersion_only_flags=dispersion_audits,
        split_b_count=int(data.shape[0]),
        detail="no candidate hypothesis cleared Split-B Bonferroni certification",
    )
