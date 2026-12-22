"""Step-0 distribution-free residue-stagger and structural-cliff proposer.

Status: experimental

Operates solely on opaque ordinal axis indices and a scalar response slot, with
zero formula grammars, zero caller ``sigma``, and zero imports from
``cliff_referee`` or ``apedp_referee`` (``AGENTS.md §1.1``).

Workflow (Split A only):
1. Partition unique coordinate tuples via a seeded randomized 50/50 split so
   periodic residue classes survive in BOTH halves (never an odd/even split).
2. Detect integer-stepped lattice axes purely from sorted unique spacing ratios.
3. Score 1D and 2D lattice residue staggering on linearly-interpolated local
   residuals (rank Kruskal-Wallis ``eta^2``), removing smooth affine trends
   and resisting heavy-tailed outliers.
4. Condition on the leading proposed residue stratification (if any) and scan
   each ordinal axis for ``LEVEL``, ``SLOPE_KINK``, and ``DISPERSION_SHIFT``
   breaks using robust ``soft_l1`` continuous-quadratic vs break contrasts.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata

from apedp_dyn.structure_hunter.contract import (
    CliffHypothesis,
    HunterConfig,
    StaggerHypothesis,
    StructureContract,
    canonical_coord_hash,
    canonical_row_hash,
    config_hash,
    seal_contract,
)


def _validate_records(
    records: Sequence[Sequence[float]],
    ordinal_axes: tuple[int, ...],
    response_axis: int,
) -> np.ndarray:
    if not ordinal_axes:
        raise ValueError("ordinal_axes must be nonempty")
    if len(set(ordinal_axes)) != len(ordinal_axes):
        raise ValueError("ordinal_axes must be distinct")
    if response_axis in ordinal_axes:
        raise ValueError("response_axis must be distinct from ordinal_axes")
    if not records:
        raise ValueError("records must be nonempty")
    width = len(records[0])
    if any(len(r) != width for r in records):
        raise ValueError("all records must have equal width")
    if any(ax < 0 or ax >= width for ax in (*ordinal_axes, response_axis)):
        raise ValueError("axis index out of bounds")
    arr: np.ndarray = np.asarray(records, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("all record values must be finite")
    return arr


def split_records(
    records: Sequence[Sequence[float]],
    ordinal_axes: tuple[int, ...],
    seed: int = 0,
) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Randomly partition unique coordinate tuples 50/50 into disjoint Split A and Split B.

    Duplicate coordinates always travel together so no site can appear in both
    splits, while randomized assignment keeps every discrete residue class
    populated in both halves.
    """
    if not records:
        return [], []
    groups: dict[str, list[tuple[float, ...]]] = defaultdict(list)
    for row in records:
        tup = tuple(float(v) for v in row)
        groups[canonical_coord_hash(tup, ordinal_axes)].append(tup)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(keys))
    cut = len(keys) // 2
    split_a: list[tuple[float, ...]] = []
    split_b: list[tuple[float, ...]] = []
    for pos, idx in enumerate(perm):
        bucket = groups[keys[int(idx)]]
        if pos < cut:
            split_a.extend(bucket)
        else:
            split_b.extend(bucket)
    return split_a, split_b


def _detect_lattice(values: np.ndarray, tol: float) -> tuple[float, float] | None:
    """Return ``(lattice_step, anchor)`` iff sorted unique values lie on a uniform grid."""
    uniq = np.unique(values)
    if uniq.size < 6:
        return None
    diffs = np.diff(uniq)
    pos = diffs[diffs > 0.0]
    if pos.size < 5:
        return None
    span = float(uniq[-1] - uniq[0])
    step = float(np.min(pos))
    if step <= max(span * 1e-9, 1e-12):
        return None
    # Verify every spacing is an integer multiple of the candidate step (allowing missing sites).
    ratios = pos / step
    rounded = np.round(ratios)
    if np.any(rounded < 1.0):
        return None
    max_err = float(np.max(np.abs(ratios - rounded) / np.maximum(rounded, 1.0)))
    if max_err > tol:
        return None
    # Ensure grid isn't trivially sparse noise (median spacing <= 5 steps).
    if float(np.median(rounded)) > 5.0:
        return None
    return step, float(uniq[0])


def _residue_codes(values: np.ndarray, step: float, anchor: float, modulus: int) -> np.ndarray:
    """Map lattice values to canonical integer residue classes ``0..modulus-1``."""
    ticks = np.round((values - anchor) / step).astype(np.int64)
    out: np.ndarray = np.mod(ticks, modulus)
    return out


def _interp_residuals_by_slice(
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    primary_axis: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute linearly-interpolated interior residuals along ``primary_axis`` within each slice.

    Returns ``(row_indices, residuals)``. Exact zero for any affine trend in
    each slice regardless of uneven spacing or missing sites.
    """
    other_axes = tuple(ax for ax in ordinal_axes if ax != primary_axis)
    groups: dict[tuple[float, ...], list[int]] = defaultdict(list)
    if other_axes:
        for i in range(data.shape[0]):
            key = tuple(float(data[i, ax]) for ax in other_axes)
            groups[key].append(i)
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
        # Aggregate duplicate coordinates within slice via median.
        ux, inv = np.unique(xs, return_inverse=True)
        if ux.size < 3:
            continue
        if ux.size == xs.size:
            dx_tot = xs[2:] - xs[:-2]
            good = dx_tot > 0.0
            frac = np.where(good, (xs[1:-1] - xs[:-2]) / np.where(good, dx_tot, 1.0), 0.5)
            pred = ys[:-2] + frac * (ys[2:] - ys[:-2])
            r = ys[1:-1] - pred
            for k in range(r.size):
                if good[k]:
                    idxs.append(int(arr_idx[k + 1]))
                    resids.append(float(r[k]))
        else:
            med_y = np.array([float(np.median(ys[inv == g])) for g in range(ux.size)], dtype=float)
            dx_tot = ux[2:] - ux[:-2]
            frac = (ux[1:-1] - ux[:-2]) / dx_tot
            pred_u = med_y[:-2] + frac * (med_y[2:] - med_y[:-2])
            for g in range(1, ux.size - 1):
                match = np.where(inv == g)[0]
                for m_i in match:
                    idxs.append(int(arr_idx[m_i]))
                    resids.append(float(ys[m_i] - pred_u[g - 1]))
    return np.asarray(idxs, dtype=np.int64), np.asarray(resids, dtype=float)


def _kw_eta_squared(ranks: np.ndarray, labels: np.ndarray, n_groups: int) -> float:
    """Compute Kruskal-Wallis effect size ``eta^2_H = (H - k + 1) / (n - k)`` clipped at 0."""
    n = ranks.size
    if n <= n_groups + 2 or n_groups < 2:
        return 0.0
    counts: np.ndarray = np.bincount(labels, minlength=n_groups).astype(float)
    present = counts > 0
    k_eff = int(np.sum(present))
    if k_eff < 2 or n <= k_eff:
        return 0.0
    sums = np.bincount(labels, weights=ranks, minlength=n_groups)
    h_raw = (12.0 / (n * (n + 1.0))) * float(np.sum((sums[present] ** 2) / counts[present])) - 3.0 * (n + 1.0)
    # Tie correction.
    _, tie_counts = np.unique(ranks, return_counts=True)
    tie_term = float(np.sum(tie_counts**3 - tie_counts))
    denom = float(n**3 - n)
    if denom > 0.0 and tie_term < denom:
        h_val = h_raw / (1.0 - tie_term / denom)
    else:
        return 0.0
    return max(0.0, (h_val - k_eff + 1.0) / (n - k_eff))


def _propose_staggers(
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    config: HunterConfig,
) -> tuple[StaggerHypothesis, ...]:
    """Propose strongest 1D and 2D lattice residue staggerings from Split A."""
    lattices: dict[int, tuple[float, float]] = {}
    for ax in ordinal_axes:
        det = _detect_lattice(data[:, ax], config.lattice_tol)
        if det is not None:
            lattices[ax] = det
    if not lattices:
        return ()

    # Pool linearly-interpolated residuals across all lattice axes (keeps every direction's signal).
    pooled_idx: list[np.ndarray] = []
    pooled_res: list[np.ndarray] = []
    for ax in sorted(lattices):
        r_idx, r_val = _interp_residuals_by_slice(data, ordinal_axes, response_axis, ax)
        if r_idx.size >= 2 * config.min_side_n:
            pooled_idx.append(r_idx)
            pooled_res.append(r_val)
    if not pooled_idx:
        return ()

    all_idx = np.concatenate(pooled_idx)
    all_res = np.concatenate(pooled_res)
    ranks: np.ndarray = np.asarray(rankdata(all_res), dtype=float)
    mad = float(np.median(np.abs(all_res - np.median(all_res))))
    if mad <= 0.0 and float(np.max(np.abs(all_res))) <= 1e-15:
        return ()

    best_1d: dict[int, StaggerHypothesis] = {}
    for ax, (step, anchor) in sorted(lattices.items()):
        # Also evaluate residuals taken specifically along ax when multi-axis.
        ax_idx, ax_res = _interp_residuals_by_slice(data, ordinal_axes, response_axis, ax)
        use_idx = ax_idx if ax_idx.size >= 2 * config.min_side_n else all_idx
        use_ranks = np.asarray(rankdata(ax_res), dtype=float) if ax_idx.size >= 2 * config.min_side_n else ranks
        vals = data[use_idx, ax]
        best_h: StaggerHypothesis | None = None
        best_adj = -1.0
        for m in range(2, config.m_max + 1):
            codes = _residue_codes(vals, step, anchor, m)
            counts = np.bincount(codes, minlength=m)
            if int(np.min(counts)) < max(4, config.min_side_n // 2):
                continue
            eta = _kw_eta_squared(use_ranks, codes, m)
            adj = eta - 0.015 * (m - 2)
            if adj > 0.05 and adj > best_adj:
                best_adj = adj
                best_h = StaggerHypothesis(
                    axis_indices=(ax,),
                    moduli=(m,),
                    lattice_steps=(step,),
                    anchor_values=(anchor,),
                    effect_size=float(eta),
                )
        if best_h is not None:
            best_1d[ax] = best_h

    proposals: list[StaggerHypothesis] = []
    best_2d: StaggerHypothesis | None = None
    if config.max_stagger_dim == 2 and len(lattices) >= 2:
        lat_axes = sorted(lattices)
        for i in range(len(lat_axes)):
            for j in range(i + 1, len(lat_axes)):
                ax1, ax2 = lat_axes[i], lat_axes[j]
                s1, a1 = lattices[ax1]
                s2, a2 = lattices[ax2]
                v1 = data[all_idx, ax1]
                v2 = data[all_idx, ax2]
                for m1 in range(2, min(config.m_max, config.max_pair_modulus) + 1):
                    c1 = _residue_codes(v1, s1, a1, m1)
                    for m2 in range(2, min(config.m_max, config.max_pair_modulus) + 1):
                        c2 = _residue_codes(v2, s2, a2, m2)
                        joint = c1 * m2 + c2
                        counts = np.bincount(joint, minlength=m1 * m2)
                        if int(np.min(counts)) < max(4, config.min_side_n // 2):
                            continue
                        eta = _kw_eta_squared(ranks, joint, m1 * m2)
                        # Require nontrivial gain over simple harmonic dilution.
                        if eta > 0.08:
                            adj = eta - 0.02 * (m1 * m2 - 4)
                            if best_2d is None or adj > best_2d.effect_size - 0.02 * (
                                best_2d.moduli[0] * best_2d.moduli[1] - 4
                            ):
                                best_2d = StaggerHypothesis(
                                    axis_indices=(ax1, ax2),
                                    moduli=(m1, m2),
                                    lattice_steps=(s1, s2),
                                    anchor_values=(a1, a2),
                                    effect_size=float(eta),
                                )

    if best_2d is not None:
        proposals.append(best_2d)
    for ax in sorted(best_1d):
        proposals.append(best_1d[ax])
    return tuple(proposals)


def _irls_soft_l1(design: np.ndarray, y_c: np.ndarray, f_scale: float, n_iter: int = 8) -> tuple[np.ndarray, float]:
    """Fast convex ``soft_l1`` (pseudo-Huber) IRLS solver — Cauchy-resistant and ~20x faster than generic NLS."""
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


def _robust_quad_vs_hinge(t: np.ndarray, y: np.ndarray, f_scale: float) -> float:
    """Return ``loss(smooth_cubic) - loss(quad_plus_hinge)`` (matched 4 vs 4 params, ``soft_l1`` loss)."""
    n = t.size
    if n < 6:
        return 0.0
    t_scale = max(float(np.max(np.abs(t))), 1e-12)
    u = t / t_scale
    y_c = y - float(np.median(y))
    if n >= 10:
        design_null = np.column_stack([np.ones(n), u, u * u, u * u * u])
        design_alt = np.column_stack([np.ones(n), u, u * u, np.maximum(0.0, u)])
    else:
        design_null = np.column_stack([np.ones(n), u, u * u])
        design_alt = np.column_stack([np.ones(n), u, np.maximum(0.0, u)])
    _, loss_n = _irls_soft_l1(design_null, y_c, f_scale)
    _, loss_a = _irls_soft_l1(design_alt, y_c, f_scale)
    return loss_n - loss_a


def _robust_quad_vs_step(t: np.ndarray, y: np.ndarray, f_scale: float) -> float:
    """Return ``loss(smooth_cubic) - loss(quad_plus_step)`` (matched 4 vs 4 params, ``soft_l1`` loss)."""
    n = t.size
    if n < 6:
        return 0.0
    t_scale = max(float(np.max(np.abs(t))), 1e-12)
    u = t / t_scale
    y_c = y - float(np.median(y))
    step = (t >= 0.0).astype(float)
    if n >= 10:
        design_null = np.column_stack([np.ones(n), u, u * u, u * u * u])
        design_alt = np.column_stack([np.ones(n), u, u * u, step])
    else:
        design_null = np.column_stack([np.ones(n), u, u * u])
        design_alt = np.column_stack([np.ones(n), u, step])
    _, loss_n = _irls_soft_l1(design_null, y_c, f_scale)
    _, loss_a = _irls_soft_l1(design_alt, y_c, f_scale)
    return loss_n - loss_a


def _dispersion_shift_score(t: np.ndarray, y: np.ndarray, f_scale: float) -> float:
    """Log ratio of right/left local MAD residuals around a robust quadratic fit."""
    n = t.size
    if n < 10:
        return 0.0
    t_scale = max(float(np.max(np.abs(t))), 1e-12)
    u = t / t_scale
    y_c = y - float(np.median(y))
    design_q = np.column_stack([np.ones(n), u, u * u])
    fun, _ = _irls_soft_l1(design_q, y_c, f_scale)
    abs_r = np.abs(fun)
    left = abs_r[t < 0.0]
    right = abs_r[t >= 0.0]
    if left.size < 3 or right.size < 3:
        return 0.0
    ml = max(float(np.median(left)), 1e-12)
    mr = max(float(np.median(right)), 1e-12)
    return abs(math.log(mr / ml))


def _fast_slice_kink_score(xs: np.ndarray, ys: np.ndarray, split_val: float, half_win: float) -> float | None:
    """Fast Theil-Sen/median-slope change proxy at ``split_val`` inside one slice."""
    lo_mask = (xs >= split_val - half_win) & (xs < split_val)
    hi_mask = (xs >= split_val) & (xs <= split_val + half_win)
    if int(np.sum(lo_mask)) < 3 or int(np.sum(hi_mask)) < 3:
        return None
    xl, yl = xs[lo_mask], ys[lo_mask]
    xr, yr = xs[hi_mask], ys[hi_mask]
    ml = int(xl.size // 2)
    mr = int(xr.size // 2)
    dxl = float(np.median(xl[ml:]) - np.median(xl[:ml])) if xl.size >= 4 else float(xl[-1] - xl[0])
    dxr = float(np.median(xr[mr:]) - np.median(xr[:mr])) if xr.size >= 4 else float(xr[-1] - xr[0])
    if dxl <= 0.0 or dxr <= 0.0:
        return None
    sl = (float(np.median(yl[ml:])) - float(np.median(yl[:ml]))) / dxl if xl.size >= 4 else float((yl[-1] - yl[0]) / dxl)
    sr = (float(np.median(yr[mr:])) - float(np.median(yr[:mr]))) / dxr if xr.size >= 4 else float((yr[-1] - yr[0]) / dxr)
    return abs(sr - sl)


def _destagger_slice(xs: np.ndarray, ys: np.ndarray, codes: np.ndarray, modulus: int, f_scale: float = 1.0) -> np.ndarray:
    """Subtract unbiased within-slice residue offsets via exact linear residual design.

    On any gap-free or randomly thinned lattice, ``r_j = y_j - (1 - f_j)*y_{j-1} - f_j*y_{j+1}``
    satisfies ``E[r_j] = sum_g C[j, g] * offset_g`` where
    ``C[j, g] = 1_{code_j=g} - (1 - f_j)*1_{code_{j-1}=g} - f_j*1_{code_{j+1}=g}``.
    Solving ``C @ offset ≈ r`` with robust ``soft_l1`` IRLS adapts automatically
    to arbitrary missing sites, modulus ``m``, and slice-varying amplitudes.
    """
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
        # Tiny ridge fixes sum(offsets)=0 gauge invariance cleanly.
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


def _group_slices_with_response(
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    primary_axis: int,
    stagger: StaggerHypothesis | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    other_axes = tuple(ax for ax in ordinal_axes if ax != primary_axis)
    primary_mod: tuple[float, float, int] | None = None
    if stagger is not None:
        for ax, step, anchor, m in zip(
            stagger.axis_indices, stagger.lattice_steps, stagger.anchor_values, stagger.moduli, strict=True
        ):
            if ax == primary_axis:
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
        order = np.argsort(data[arr_i, primary_axis], kind="mergesort")
        xs = data[arr_i[order], primary_axis]
        ys = data[arr_i[order], response_axis]
        if primary_mod is not None:
            step, anchor, m = primary_mod
            codes = _residue_codes(xs, step, anchor, m)
            ys = _destagger_slice(xs, ys, codes, m)
        slices.append((xs, ys))
    return slices


def _global_robust_scale(slices: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Compute a heavy-tail-resistant residual scale from slice second differences."""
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


def _propose_cliffs_for_axis(
    data: np.ndarray,
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    primary_axis: int,
    stagger: StaggerHypothesis | None,
    config: HunterConfig,
    budget: int,
) -> list[CliffHypothesis]:
    """Scan one ordinal axis on Split A for ``SLOPE_KINK``, ``LEVEL``, and ``DISPERSION_SHIFT``."""
    if budget <= 0:
        return []
    slices = _group_slices_with_response(data, ordinal_axes, response_axis, primary_axis, stagger)
    if not slices:
        return []

    x_vals = data[:, primary_axis]
    uniq_x = np.unique(x_vals)
    span = float(uniq_x[-1] - uniq_x[0]) if uniq_x.size >= 2 else 0.0
    if span <= 0.0 or uniq_x.size < 6:
        return []

    is_multi_axis = len(ordinal_axes) >= 2
    if is_multi_axis and len(slices) < max(6, config.min_side_n // 2):
        return []
    is_multi_slice = is_multi_axis
    f_scale = _global_robust_scale(slices)
    half_win = max(span * 0.12, float(np.median(np.diff(uniq_x))) * 5.0) if is_multi_slice else span * 0.25
    # Restrict half_win so local windows remain genuinely local on wide axes.
    half_win = min(half_win, span * 0.35)
    min_sep = max(half_win * 0.45, span * 0.05)

    # Candidate split points: unique coordinates (subsampled uniformly if dense).
    if uniq_x.size > 160:
        c_idx: np.ndarray = np.linspace(4, uniq_x.size - 5, 120, dtype=int)
        cand_x = uniq_x[c_idx]
    else:
        cand_x = uniq_x

    s_axes = stagger.axis_indices if stagger is not None else ()
    s_mods = stagger.moduli if stagger is not None else ()
    s_steps = stagger.lattice_steps if stagger is not None else ()
    s_anch = stagger.anchor_values if stagger is not None else ()

    # Stage 1: fast screening of candidate locations.
    screen_scores: list[tuple[float, float]] = []
    if is_multi_slice:
        for c in cand_x:
            cf = float(c)
            if cf <= float(uniq_x[0]) + 1e-12 or cf >= float(uniq_x[-1]) - 1e-12:
                continue
            vals: list[float] = []
            for xs, ys in slices:
                sc = _fast_slice_kink_score(xs, ys, cf, half_win)
                if sc is not None:
                    vals.append(sc)
            if len(vals) >= max(4, config.min_side_n // 2):
                # Aggregate robust magnitude across independent slices sharing coordinate c.
                screen_scores.append((float(np.median(vals)) * math.sqrt(len(vals)), cf))
        screen_scores.sort(reverse=True)
        # Keep top diverse locations for exact robust quadratic-vs-hinge scoring.
        chosen_x: list[float] = []
        for _sc, cf in screen_scores:
            if all(abs(cf - prev) >= min_sep for prev in chosen_x):
                chosen_x.append(cf)
            if len(chosen_x) >= max(16, budget * 4):
                break
        cand_eval = chosen_x
    else:
        # 1D series: evaluate interior candidate grid directly with min_side_n enforced.
        xs_all = data[:, primary_axis]
        valid: list[float] = []
        for c in cand_x:
            cf = float(c)
            n_lo = int(np.sum((xs_all >= cf - half_win) & (xs_all < cf)))
            n_hi = int(np.sum((xs_all >= cf) & (xs_all <= cf + half_win)))
            if n_lo >= max(6, config.min_side_n // 2) and n_hi >= max(6, config.min_side_n // 2):
                valid.append(cf)
        if len(valid) > 40:
            pick: np.ndarray = np.linspace(0, len(valid) - 1, 40, dtype=int)
            valid = [valid[int(k)] for k in pick]
        cand_eval = valid

    if not cand_eval:
        return []

    kink_cands: list[CliffHypothesis] = []
    level_cands: list[CliffHypothesis] = []
    disp_cands: list[CliffHypothesis] = []

    for cf in cand_eval:
        k_vals: list[float] = []
        l_vals: list[float] = []
        d_vals: list[float] = []
        for xs, ys in slices:
            mask = (xs >= cf - half_win) & (xs <= cf + half_win)
            tx = xs[mask] - cf
            ty = ys[mask]
            if int(np.sum(tx < 0.0)) < 3 or int(np.sum(tx >= 0.0)) < 3:
                continue
            k_vals.append(_robust_quad_vs_hinge(tx, ty, f_scale))
            l_vals.append(_robust_quad_vs_step(tx, ty, f_scale))
            d_vals.append(_dispersion_shift_score(tx, ty, f_scale))

        if is_multi_slice:
            min_slices = max(4, config.min_side_n // 2)
            if len(k_vals) >= min_slices:
                med_k = float(np.median(k_vals))
                if med_k > 0.0:
                    kink_cands.append(
                        CliffHypothesis(
                            axis_index=primary_axis,
                            split_value=cf,
                            kind="SLOPE_KINK",
                            half_window=half_win,
                            strata_axes=s_axes,
                            strata_moduli=s_mods,
                            strata_steps=s_steps,
                            strata_anchors=s_anch,
                            score=med_k * math.sqrt(len(k_vals)),
                        )
                    )
            if len(l_vals) >= min_slices:
                med_l = float(np.median(l_vals))
                if med_l > 0.0:
                    level_cands.append(
                        CliffHypothesis(
                            axis_index=primary_axis,
                            split_value=cf,
                            kind="LEVEL",
                            half_window=half_win,
                            strata_axes=s_axes,
                            strata_moduli=s_mods,
                            strata_steps=s_steps,
                            strata_anchors=s_anch,
                            score=med_l * math.sqrt(len(l_vals)),
                        )
                    )
            if len(d_vals) >= min_slices:
                med_d = float(np.median(d_vals))
                if med_d > 0.15:
                    disp_cands.append(
                        CliffHypothesis(
                            axis_index=primary_axis,
                            split_value=cf,
                            kind="DISPERSION_SHIFT",
                            half_window=half_win,
                            strata_axes=s_axes,
                            strata_moduli=s_mods,
                            strata_steps=s_steps,
                            strata_anchors=s_anch,
                            score=med_d * math.sqrt(len(d_vals)),
                        )
                    )
        else:
            if k_vals and k_vals[0] > 0.0:
                kink_cands.append(
                    CliffHypothesis(
                        axis_index=primary_axis,
                        split_value=cf,
                        kind="SLOPE_KINK",
                        half_window=half_win,
                        strata_axes=s_axes,
                        strata_moduli=s_mods,
                        strata_steps=s_steps,
                        strata_anchors=s_anch,
                        score=float(k_vals[0]),
                    )
                )
            if l_vals and l_vals[0] > 0.0:
                level_cands.append(
                    CliffHypothesis(
                        axis_index=primary_axis,
                        split_value=cf,
                        kind="LEVEL",
                        half_window=half_win,
                        strata_axes=s_axes,
                        strata_moduli=s_mods,
                        strata_steps=s_steps,
                        strata_anchors=s_anch,
                        score=float(l_vals[0]),
                    )
                )
            if d_vals and d_vals[0] > 0.2:
                disp_cands.append(
                    CliffHypothesis(
                        axis_index=primary_axis,
                        split_value=cf,
                        kind="DISPERSION_SHIFT",
                        half_window=half_win,
                        strata_axes=s_axes,
                        strata_moduli=s_mods,
                        strata_steps=s_steps,
                        strata_anchors=s_anch,
                        score=float(d_vals[0]),
                    )
                )

    def _nms(items: list[CliffHypothesis], limit: int) -> list[CliffHypothesis]:
        ordered = sorted(items, key=lambda h: h.score, reverse=True)
        out: list[CliffHypothesis] = []
        for item in ordered:
            if all(abs(item.split_value - prev.split_value) >= min_sep for prev in out):
                out.append(item)
            if len(out) >= limit:
                break
        return out

    if is_multi_slice:
        # Allocate primary budget to slope kinks, with room for level/dispersion checks.
        return _nms(kink_cands, budget) + _nms(level_cands, max(1, budget // 3)) + _nms(disp_cands, max(1, budget // 3))
    # On 1D streams keep the sharpest candidate per distinct break kind.
    return _nms(kink_cands, 2) + _nms(level_cands, 2) + _nms(disp_cands, 2)


def propose_structures(
    records: Sequence[Sequence[float]],
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    config: HunterConfig | None = None,
) -> StructureContract:
    """Discover candidate discrete staggerings and structural cliffs from Split A only."""
    cfg = config or HunterConfig()
    data = _validate_records(records, ordinal_axes, response_axis)
    row_hashes = frozenset(canonical_row_hash(tuple(float(v) for v in data[i])) for i in range(data.shape[0]))
    coord_hashes = frozenset(
        canonical_coord_hash(tuple(float(v) for v in data[i]), ordinal_axes) for i in range(data.shape[0])
    )
    cfg_dig = config_hash(cfg)

    # Hard sample-floor guard: never mine splits with fewer than 2 * min_side_n observations.
    if data.shape[0] < 2 * cfg.min_side_n:
        return seal_contract(
            ordinal_axes=ordinal_axes,
            response_axis=response_axis,
            split_a_hashes=row_hashes,
            split_a_coord_hashes=coord_hashes,
            staggers=(),
            cliffs=(),
            abstention_reason="INSUFFICIENT_POWER",
            config_digest=cfg_dig,
            split_a_count=int(data.shape[0]),
        )

    staggers = _propose_staggers(data, ordinal_axes, response_axis, cfg)
    top_stagger = staggers[0] if staggers else None
    if top_stagger is not None and len(ordinal_axes) == 1:
        n_strata = math.prod(top_stagger.moduli)
        if data.shape[0] < 2 * cfg.min_side_n * n_strata:
            return seal_contract(
                ordinal_axes=ordinal_axes,
                response_axis=response_axis,
                split_a_hashes=row_hashes,
                split_a_coord_hashes=coord_hashes,
                staggers=staggers,
                cliffs=(),
                abstention_reason="INSUFFICIENT_POWER",
                config_digest=cfg_dig,
                split_a_count=int(data.shape[0]),
            )

    per_axis_budget = max(2, math.ceil(cfg.max_cliffs / len(ordinal_axes)))
    cliffs: list[CliffHypothesis] = []
    for ax in ordinal_axes:
        cliffs.extend(_propose_cliffs_for_axis(data, ordinal_axes, response_axis, ax, top_stagger, cfg, per_axis_budget))

    # Keep global top-ranked cliffs per kind while retaining diversity across axes.
    cliffs_sorted = sorted(cliffs, key=lambda h: h.score, reverse=True)
    # Cap total hypotheses for crisp Bonferroni power.
    cap_kinks = max(cfg.max_cliffs, 2 * len(ordinal_axes))
    kept_kinks = [c for c in cliffs_sorted if c.kind == "SLOPE_KINK"][:cap_kinks]
    kept_levels = [c for c in cliffs_sorted if c.kind == "LEVEL"][: max(2, cfg.max_cliffs // 2)]
    kept_disps = [c for c in cliffs_sorted if c.kind == "DISPERSION_SHIFT"][: max(2, cfg.max_cliffs // 2)]
    final_cliffs = tuple(kept_kinks + kept_levels + kept_disps)

    return seal_contract(
        ordinal_axes=ordinal_axes,
        response_axis=response_axis,
        split_a_hashes=row_hashes,
        split_a_coord_hashes=coord_hashes,
        staggers=staggers,
        cliffs=final_cliffs,
        abstention_reason=None,
        config_digest=cfg_dig,
        split_a_count=int(data.shape[0]),
    )
