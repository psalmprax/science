"""Wick-renormalized nonlinear differential stabilizers for noise-unbiased discovery.

Status: experimental

Not in force: no default discovery route, threshold, or referee gate is altered.

Mathematical summary
--------------------
Standard weak-form discovery (e.g. weak SINDy, linear holonomic differential forms)
avoids numerical differentiation by integrating derivatives onto compactly supported
test functions ``phi_w(x)``. However, for *nonlinear* differential equations of
divergence form

    sum_j c_j x^{a_j} y^{k_j} + sum_m d_m x^{a_m} (d^r / dx^r)(y^{k_m}) = 0

(which capture out-of-vocabulary laws such as ``tanh(b*x + c)``, logistic/Fermi-Dirac
curves, Langmuir/Michaelis-Menten saturation, relativistic Bertozzi velocity, and
``sech`` / ``sech^2`` solitons without requiring those functions in any operator
vocabulary), substituting noisy observations ``Y_i = f(x_i) + eps_i`` directly into
``Y_i^k`` introduces a systematic ``O(sigma^2)`` bias (``E[Y^2] = f^2 + sigma^2``,
``E[Y^3] = f^3 + 3*sigma^2*f``) that corrupts the weak-form nullspace even as
``n -> inf``.

This module implements two mathematically paired corrections (whose core algebraic
identities are kernel-checked without custom axioms in
``lean_checked/ApedpChecked/WickStabilizerThreshold.lean``):

1. **Pointwise Wick-Hermite / Appell renormalization:**
   ``W_0(Y) = 1``, ``W_1(Y) = Y``, ``W_2(Y) = Y^2 - sigma^2``,
   ``W_3(Y) = Y^3 - 3*sigma^2*Y - kappa_3``,
   ``W_4(Y) = Y^4 - 6*sigma^2*Y^2 - 4*kappa_3*Y + 6*sigma^4 - m_4``.
   Under independent zero-mean noise, ``E[W_k(Y_i)] = f(x_i)^k`` identically for
   every noise level ``sigma``, so linear quadrature against smooth compactly
   supported test functions yields an unbiased weak-form matrix ``E[M_wick] = M_true``.
   An independent distribution-free cross-split U-statistic ``Y_{i-1} * Y_{i+1}``
   estimator is also provided as a zero-sigma-knowledge check for ``k = 2``.

2. **Analytical Wick-covariance whitening (Generalized Eigenvalue / Whitened TLS):**
   Because higher-degree Wick monomials have strictly larger variance than linear
   terms (``Var(W_2) = 4*f^2*sigma^2 + 2*sigma^4`` vs ``Var(W_1) = sigma^2``),
   ordinary SVD on ``M_wick`` remains heteroscedastically biased toward low-variance
   columns. Integrating the exact PSD rank-3 outer-product decomposition of the
   pointwise Wick covariance ``Cov(W_a(Y_i), W_b(Y_i))`` gives the analytical noise
   Gram matrix ``Sigma_M``. Solving ``(M^T M) c = lam * Sigma_M c`` cancels
   heteroscedastic bias and yields a dimensionless noise-calibrated Rayleigh quotient
   ``lam_min`` (expected value ~1 on the true stabilizer, >>1 on mismatched laws),
   plus localized per-window standardized defect syndromes ``z_w`` for detecting
   structural obstructions (e.g., phase transitions or nuclear shell closures).
"""
from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.linalg
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase, StrategyArchetype

MAX_ROWS = 2000
MIN_ROWS = 8
BUMP_POWER = 4
DEFAULT_WINDOWS = 16
DEFAULT_MAX_TERMS = 4


@dataclass(frozen=True)
class DivergenceTerm:
    """One exact-divergence differential term ``x^x_pow * d^{deriv}/dx^{deriv} (y^y_pow)``.

    Note: ``y * y' = (1/2) (y^2)'`` is represented with ``deriv=1, y_pow=2, factor=0.5``.
    """

    name: str
    x_pow: int
    y_pow: int
    deriv: int
    factor: float = 1.0


#: Exact-divergence library (zero numerical differentiation of Y).
DIVERGENCE_LIBRARY: tuple[DivergenceTerm, ...] = (
    DivergenceTerm("1", x_pow=0, y_pow=0, deriv=0),
    DivergenceTerm("x", x_pow=1, y_pow=0, deriv=0),
    DivergenceTerm("y", x_pow=0, y_pow=1, deriv=0),
    DivergenceTerm("x*y", x_pow=1, y_pow=1, deriv=0),
    DivergenceTerm("y^2", x_pow=0, y_pow=2, deriv=0),
    DivergenceTerm("x*y^2", x_pow=1, y_pow=2, deriv=0),
    DivergenceTerm("y^3", x_pow=0, y_pow=3, deriv=0),
    DivergenceTerm("y'", x_pow=0, y_pow=1, deriv=1),
    DivergenceTerm("x*y'", x_pow=1, y_pow=1, deriv=1),
    DivergenceTerm("y*y'", x_pow=0, y_pow=2, deriv=1, factor=0.5),
    DivergenceTerm("x*y*y'", x_pow=1, y_pow=2, deriv=1, factor=0.5),
    DivergenceTerm("y''", x_pow=0, y_pow=1, deriv=2),
    DivergenceTerm("x*y''", x_pow=1, y_pow=1, deriv=2),
)


@dataclass(frozen=True)
class StabilizerFit:
    """One candidate nonlinear differential stabilizer and its syndrome diagnostics."""

    term_indices: tuple[int, ...]
    term_names: tuple[str, ...]
    coefficients: tuple[float, ...]
    whitened_eigenvalue: float | None
    second_eigenvalue: float | None
    gap_ratio: float | None
    rg_scale_drift: float
    raw_residual_norm: float
    bic_score: float
    window_centers: tuple[float, ...]
    window_z_scores: tuple[float, ...] | None
    max_abs_z: float | None
    equation_str: str
    mode: str
    closed_form_family: str | None = None
    closed_form_expr: str | None = None
    closed_form_rmse: float | None = None
    covariance_diagnostics_valid: bool = True


@dataclass(frozen=True)
class WickWeakForm:
    """Assembled weak-form feature matrix and exact analytical Wick noise covariance."""

    u: np.ndarray
    y_scaled: np.ndarray
    x_shift: float
    x_scale: float
    y_scale: float
    sigma_scaled: np.ndarray
    terms: tuple[DivergenceTerm, ...]
    matrix: np.ndarray
    noise_gram: np.ndarray
    per_window_noise_gram: np.ndarray
    window_centers_orig: np.ndarray
    mode: str
    covariance_valid: bool = True


def estimate_noise_variance(
    x: np.ndarray,
    y: np.ndarray,
    *,
    robust: bool = False,
) -> float:
    """Model-free uneven-grid 2nd-order difference variance estimator (GSJS 1986).

    For sorted ``x_0 < ... < x_{n-1}`` and smooth ``f``, the linear-trend-annihilating
    combination ``r_i = (a_i * y_{i-1} + b_i * y_{i+1} - y_i) / sqrt(a_i^2 + b_i^2 + 1)``
    with ``a_i = h_+ / (h_- + h_+)``, ``b_i = h_- / (h_- + h_+)`` annihilates every
    local affine trend exactly and satisfies ``Var(r_i) = sigma^2`` for independent
    homoscedastic noise ``eps_i ~ (0, sigma^2)``.
    """
    xs = np.asarray(x, dtype=float).ravel()
    ys = np.asarray(y, dtype=float).ravel()
    if xs.size != ys.size or xs.size < 4:
        raise ValueError("need at least 4 paired observations to estimate noise variance")
    order = np.argsort(xs, kind="mergesort")
    xs = xs[order]
    ys = ys[order]
    # Coalesce exact duplicate x-values; if enough replicates exist, use replicate variance directly.
    uniq, inv, counts = np.unique(xs, return_inverse=True, return_counts=True)
    if uniq.size < 4:
        raise ValueError("need at least 4 distinct x locations to estimate noise variance")
    if np.any(counts > 1):
        y_means = np.bincount(inv, weights=ys) / counts
        rep_ss = float(np.sum((ys - y_means[inv]) ** 2))
        rep_dof = int(np.sum(counts - 1))
        if rep_dof >= 4:
            return max(rep_ss / rep_dof, 0.0)
        xs = uniq
        ys = y_means

    h_minus = xs[1:-1] - xs[:-2]
    h_plus = xs[2:] - xs[1:-1]
    denom = h_minus + h_plus
    valid = denom > 0
    if not np.any(valid):
        return 0.0
    a = h_plus[valid] / denom[valid]
    b = h_minus[valid] / denom[valid]
    norm = np.sqrt(a * a + b * b + 1.0)
    r = (a * ys[:-2][valid] + b * ys[2:][valid] - ys[1:-1][valid]) / norm
    if robust:
        # Median absolute deviation scaled for Gaussian consistency.
        mad = float(np.median(np.abs(r)))
        return float((mad / 0.6744897501960817) ** 2)
    return float(max(np.mean(r * r), 0.0))


def wick_monomials(
    y: np.ndarray,
    variance: float | np.ndarray,
    *,
    kappa3: float = 0.0,
    m4_excess: float = 0.0,
    max_power: int = 3,
) -> dict[int, np.ndarray]:
    """Evaluate exact Wick-Hermite / Appell renormalized monomials ``W_k(Y)``.

    Under ``Y = f + eps`` with ``E[eps]=0``, ``E[eps^2]=v``, ``E[eps^3]=kappa3``,
    and ``E[eps^4]=3*v^2 + m4_excess`` (Gaussian: ``kappa3=0, m4_excess=0``),
    every returned array satisfies ``E[W_k(Y)] = f^k`` identically.
    """
    arr = np.asarray(y, dtype=float)
    v = np.asarray(variance, dtype=float)
    if np.any(v < 0.0) or not np.all(np.isfinite(v)):
        raise ValueError("variance must be finite and nonnegative")
    out: dict[int, np.ndarray] = {0: np.ones_like(arr)}
    if max_power >= 1:
        out[1] = arr.copy()
    if max_power >= 2:
        out[2] = arr * arr - v
    if max_power >= 3:
        out[3] = arr * arr * arr - 3.0 * v * arr - kappa3
    if max_power >= 4:
        m4 = 3.0 * v * v + m4_excess
        out[4] = arr**4 - 6.0 * v * arr * arr - 4.0 * kappa3 * arr + (6.0 * v * v - m4)
    return out


def cross_split_square(y: np.ndarray) -> np.ndarray:
    """Distribution-free off-diagonal U-statistic estimator of ``f(x_i)^2``.

    For sorted observations with independent noise ``eps_i``, interior points use
    ``Y_{i-1} * Y_{i+1}`` (zero noise bias for *any* unknown variance ``sigma^2``,
    with ``O(h_+ - h_-)`` first-derivative bias on uneven grids and ``O(h^2)``
    signal curvature remainder on uniform grids); endpoints use adjacent products
    ``Y_0 * Y_1`` and ``Y_{n-2} * Y_{n-1}``.
    """
    arr = np.asarray(y, dtype=float).ravel()
    if arr.size < 3:
        raise ValueError("need at least 3 samples for cross_split_square")
    out: np.ndarray = np.empty_like(arr, dtype=float)
    out[0] = arr[0] * arr[1]
    out[1:-1] = arr[:-2] * arr[2:]
    out[-1] = arr[-2] * arr[-1]
    return out


def _smooth_signal_for_covariance(u: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gaussian-kernel (Nadaraya-Watson) local constant smoother used solely to plug ``f_hat`` into PSD Wick covariance."""
    n = u.size
    if n <= 5:
        return y.copy()
    # Local weighted average with bandwidth ~ 5% of domain (at least 5 neighbors).
    span = max(float(u[-1] - u[0]), 1e-12)
    bw = max(0.06 * span, float(np.median(np.diff(u))) * 2.5)
    diff = (u[:, None] - u[None, :]) / bw
    w = np.exp(-0.5 * diff * diff)
    w_sum = np.sum(w, axis=1)
    result: np.ndarray = np.asarray((w @ y) / np.maximum(w_sum, 1e-300), dtype=float)
    return result


def wick_pointwise_covariance(f_hat: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """Exact PSD ``(n, 4, 4)`` pointwise covariance tensor ``Cov(W_a(Y_i), W_b(Y_i))`` for ``a,b in 0..3``.

    Under Gaussian noise (``kappa3=0, m4_excess=0``), constructed as a sum of three
    nonnegative rank-1 outer products so every slice ``C[i]`` is analytically symmetric
    positive semidefinite.
    """
    f = np.asarray(f_hat, dtype=float).ravel()
    v = np.asarray(variance, dtype=float).ravel()
    if v.size == 1:
        v = np.full_like(f, float(v[0]))
    n = f.size
    cov: np.ndarray = np.zeros((n, 4, 4), dtype=float)
    # Order-1 term: v * g1 g1^T with g1 = [0, 1, 2f, 3f^2]
    g1 = np.stack([np.zeros(n), np.ones(n), 2.0 * f, 3.0 * f * f], axis=1)
    # Order-2 term: 2*v^2 * g2 g2^T with g2 = [0, 0, 1, 3f]
    g2 = np.stack([np.zeros(n), np.zeros(n), np.ones(n), 3.0 * f], axis=1)
    # Order-3 term: 6*v^3 * g3 g3^T with g3 = [0, 0, 0, 1]
    g3 = np.stack([np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)], axis=1)
    cov += v[:, None, None] * (g1[:, :, None] * g1[:, None, :])
    cov += (2.0 * v * v)[:, None, None] * (g2[:, :, None] * g2[:, None, :])
    cov += (6.0 * v * v * v)[:, None, None] * (g3[:, :, None] * g3[:, None, :])
    return cov


def _bump_and_derivs(s: np.ndarray, poly_order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compactly supported ``C^2``-vanishing bump ``phi(s) = (1 - s^2)^4 * P_q(s)`` on ``[-1, 1]``."""
    inside = np.abs(s) < 1.0
    s_in = np.where(inside, s, 0.0)
    t = 1.0 - s_in * s_in
    b = t**BUMP_POWER
    # d/ds (1 - s^2)^4 = -8 s (1 - s^2)^3
    bp = -8.0 * s_in * (t**3)
    # d^2/ds^2 (1 - s^2)^4 = -8 (1 - s^2)^3 + 48 s^2 (1 - s^2)^2
    bpp = -8.0 * (t**3) + 48.0 * (s_in * s_in) * (t * t)
    if poly_order == 0:
        phi, phip, phipp = b, bp, bpp
    elif poly_order == 1:
        # P_1(s) = s
        phi = b * s_in
        phip = bp * s_in + b
        phipp = bpp * s_in + 2.0 * bp
    else:
        # P_2(s) = 0.5 * (3 s^2 - 1)
        p2 = 0.5 * (3.0 * s_in * s_in - 1.0)
        p2p = 3.0 * s_in
        p2pp = 3.0
        phi = b * p2
        phip = bp * p2 + b * p2p
        phipp = bpp * p2 + 2.0 * bp * p2p + b * p2pp
    zero = np.zeros_like(s)
    return (
        np.where(inside, phi, zero),
        np.where(inside, phip, zero),
        np.where(inside, phipp, zero),
    )


_GL6_NODES, _GL6_WEIGHTS = np.polynomial.legendre.leggauss(6)


def _gl_quadrature_nodes_and_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 6-point Gauss-Legendre subinterval nodes/weights and a linear interpolation operator ``B``.

    For any pointwise Wick array ``g`` of length ``n``, ``g_quad = B @ g`` evaluates the
    interpolant at all ``(n - 1) * 6`` quadrature nodes linearly in ``g``. Consequently,
    ``alpha = (psi(x_quad) * w_quad) @ B`` gives exact linear sample weights satisfying
    ``int psi(u) * interp(g)(u) du = alpha @ g`` while strictly preserving pointwise Wick
    unbiasedness and exact diagonal-sample PSD Wick covariance.

    Uses exact not-a-knot cubic-spline interpolation for sparse grids (``4 <= n <= 80``,
    natural for ``n < 4``; giving ``O(h^4)`` accuracy on sparse unevenly spaced real
    datasets such as 8-planet Kepler or 10-point Langmuir)
    and exact piecewise-linear hat interpolation for dense grids (``n > 80``, exact for all
    affine trends and ``O(n)`` fast).
    """
    n = u.size
    a = u[:-1]
    b = u[1:]
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    # Shape (n-1, 6) -> flattened (M,)
    x_q = (mid[:, None] + half[:, None] * _GL6_NODES[None, :]).ravel()
    w_q = (half[:, None] * _GL6_WEIGHTS[None, :]).ravel()
    m = x_q.size

    if n <= 80:
        # Exact linear cubic-spline operator B[q, i] = S(e_i)(x_q)
        eye: np.ndarray = np.eye(n, dtype=float)
        cs = CubicSpline(u, eye, axis=0, bc_type="not-a-knot" if n >= 4 else "natural")
        basis: np.ndarray = np.asarray(cs(x_q), dtype=float)  # shape (M, n)
        return x_q, w_q, basis

    # Piecewise-linear hat basis B[q, i]: exact for all affine functions, O(M) construction
    basis = np.zeros((m, n), dtype=float)
    seg_idx: np.ndarray = np.repeat(np.arange(n - 1), 6)
    t_local = np.tile(0.5 * (_GL6_NODES + 1.0), n - 1)
    q_idx = np.arange(m)
    basis[q_idx, seg_idx] = 1.0 - t_local
    basis[q_idx, seg_idx + 1] = t_local
    return x_q, w_q, basis


def _prepare_1d(
    x: np.ndarray,
    y: np.ndarray,
    sigma: float | np.ndarray | None = None,
    *,
    robust_noise: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, float, float, np.ndarray]:
    """Validate, sort, coalesce duplicate x-values, scale, and estimate noise."""
    xs = np.asarray(x, dtype=float).ravel()
    ys = np.asarray(y, dtype=float).ravel()
    if xs.size != ys.size:
        raise ValueError("x and y must have equal length")
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[mask]
    ys = ys[mask]
    if xs.size < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} finite rows, got {xs.size}")
    idx: np.ndarray | None = None
    if xs.size > MAX_ROWS:
        idx = np.linspace(0, xs.size - 1, MAX_ROWS, dtype=int)
        xs = xs[idx]
        ys = ys[idx]
    order = np.argsort(xs, kind="mergesort")
    xs = xs[order]
    ys = ys[order]

    sigma_arr: np.ndarray | None = None
    if sigma is not None:
        raw_sig = np.asarray(sigma, dtype=float)
        if raw_sig.ndim == 0:
            val = float(raw_sig)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("sigma must be finite and nonnegative")
            sigma_arr = np.full_like(ys, val)
        else:
            raw_sig_flat = raw_sig.ravel()
            if raw_sig_flat.size != mask.size:
                raise ValueError("per-point sigma must align with x/y and be finite nonnegative")
            raw_sig_sub = raw_sig_flat[mask]
            if idx is not None:
                raw_sig_sub = raw_sig_sub[idx]
            raw_sig_sub = raw_sig_sub[order]
            if np.any(raw_sig_sub < 0.0) or not np.all(np.isfinite(raw_sig_sub)):
                raise ValueError("per-point sigma must align with x/y and be finite nonnegative")
            sigma_arr = raw_sig_sub

    # Coalesce exact duplicate x-values (propagating variance reduction 1/count).
    uniq, inv, counts = np.unique(xs, return_inverse=True, return_counts=True)
    if uniq.size < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} distinct x values, got {uniq.size}")
    if np.any(counts > 1):
        y_means = np.bincount(inv, weights=ys) / counts
        if sigma_arr is not None:
            sig_var = np.bincount(inv, weights=sigma_arr**2) / (counts**2)
            sigma_arr = np.sqrt(sig_var)
        else:
            rep_dof = int(np.sum(counts - 1))
            if rep_dof >= 4:
                rep_var = float(np.sum((ys - y_means[inv]) ** 2)) / rep_dof
                sigma_arr = np.sqrt(rep_var / counts)
        xs = uniq
        ys = y_means

    # Keep x in natural affine-free scale (u = x / x_scale) so x^0, x^1 terms map cleanly.
    x_scale = float(np.max(np.abs(xs)))
    if x_scale <= 0.0:
        raise ValueError("x cannot be identically zero")
    x_shift = 0.0
    u = xs / x_scale
    y_scale = float(np.sqrt(np.mean(ys * ys)))
    if y_scale <= 0.0:
        y_scale = 1.0
    y_scaled = ys / y_scale

    if sigma_arr is None:
        var_est = estimate_noise_variance(u, y_scaled, robust=robust_noise)
        sigma_scaled = np.full_like(y_scaled, math.sqrt(max(var_est, 0.0)))
    else:
        sigma_scaled = sigma_arr / y_scale
    return u, y_scaled, x_shift, x_scale, y_scale, sigma_scaled


def build_wick_weak_form(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sigma: float | np.ndarray | None = None,
    mode: str = "wick_tls",
    terms: Sequence[DivergenceTerm] = DIVERGENCE_LIBRARY,
    n_windows: int = DEFAULT_WINDOWS,
    disjoint: bool = False,
    robust_noise: bool = False,
) -> WickWeakForm:
    """Assemble the weak-form matrix and exact analytical Wick noise covariance.

    Modes:
    - ``"naive"``: raw ``Y^k`` monomials without Wick renormalization (baseline).
    - ``"wick_svd"``: Wick-renormalized ``W_k(Y)`` monomials, unwhitened SVD.
    - ``"wick_tls"``: Wick-renormalized ``W_k(Y)`` + exact PSD Wick-covariance whitening.
    - ``"cross_split"``: distribution-free U-statistic ``Y_{i-1}*Y_{i+1}`` for ``k=2``
      (no noise-variance estimate needed for quadratic terms; ``O(h_+ - h_-)`` bias on
      uneven grids) + Wick for ``k=3``. Pointwise diagonal covariance diagnostics are
      marked invalid (``covariance_valid=False``) in this mode because ``Y_{i-1}*Y_{i+1}``
      introduces cross-sample correlations.

    Note: ``point_cov`` is exact for Gaussian-noise ``W_k(Y)`` (``wick_tls``, ``wick_svd``)
    and approximate for ``naive`` at ``k=3``.
    """
    if mode not in ("naive", "wick_svd", "wick_tls", "cross_split"):
        raise ValueError(f"unknown mode {mode!r}")
    u, y_scaled, x_shift, x_scale, y_scale, sigma_scaled = _prepare_1d(
        x, y, sigma=sigma, robust_noise=robust_noise
    )
    term_tuple = tuple(terms)
    n = u.size
    var_scaled = sigma_scaled * sigma_scaled

    if mode == "naive":
        monos = {
            0: np.ones(n, dtype=float),
            1: y_scaled,
            2: y_scaled * y_scaled,
            3: y_scaled**3,
        }
    elif mode == "cross_split":
        monos = wick_monomials(y_scaled, var_scaled, max_power=3)
        monos[2] = cross_split_square(y_scaled)
    else:
        monos = wick_monomials(y_scaled, var_scaled, max_power=3)

    cov_valid = mode != "cross_split"
    point_cov: np.ndarray | None = None
    if cov_valid:
        f_hat = _smooth_signal_for_covariance(u, y_scaled)
        # Floor tiny variance so whitened generalized eigenvalue stays well-conditioned on noise-free data.
        var_for_cov = np.maximum(var_scaled, 1e-18)
        point_cov = wick_pointwise_covariance(f_hat, var_for_cov)

    u_min, u_max = float(u[0]), float(u[-1])
    span = u_max - u_min
    if span <= 0.0:
        raise ValueError("x has zero span")

    # Build windows: overlapping (default) or disjoint (transversal syndrome mode).
    # On heavily skewed / logarithmically spaced grids (e.g., planetary orbits or isotherms),
    # quantile-placed windows ensure every test function covers real observations instead of empty gaps.
    effective_windows = max(2, min(n_windows, max(2, n // 4)))
    du = np.diff(u)
    skewed_grid = bool(du.size > 0 and float(np.max(du)) > 3.0 * max(float(np.median(du)), 1e-12))
    window_bounds: list[tuple[float, float]] = []
    if disjoint:
        edges = np.quantile(u, np.linspace(0.0, 1.0, effective_windows + 1)) if skewed_grid else np.linspace(u_min, u_max, effective_windows + 1)
        for idx in range(effective_windows):
            window_bounds.append((float(edges[idx]), float(edges[idx + 1])))
    elif skewed_grid:
        # Overlapping quantile windows, each spanning >= 45% of sample ranks on tiny datasets.
        q_half = max(0.28, 1.8 / max(effective_windows, 2))
        if n <= 16:
            q_half = 0.42
        q_centers = np.linspace(q_half, 1.0 - q_half, max(effective_windows, 3))
        for qc in q_centers:
            lo = float(np.quantile(u, max(0.0, qc - q_half)))
            hi = float(np.quantile(u, min(1.0, qc + q_half)))
            if hi > lo:
                window_bounds.append((lo, hi))
    else:
        half_w = max(span / max(effective_windows * 0.45, 2.0), span * 0.14)
        centers = np.linspace(u_min + half_w, u_max - half_w, effective_windows)
        if u_min + half_w >= u_max - half_w:
            centers = np.array([0.5 * (u_min + u_max)])
            half_w = 0.5 * span
        for c in centers:
            window_bounds.append((float(max(u_min, c - half_w)), float(min(u_max, c + half_w))))

    poly_orders = (0, 1, 2) if n <= 20 else (0, 1)
    x_q, w_q, interp_basis = _gl_quadrature_nodes_and_basis(u)

    rows_m: list[np.ndarray] = []
    win_covs: list[np.ndarray] = []
    win_centers: list[float] = []
    n_terms = len(term_tuple)

    for lo, hi in window_bounds:
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        if half <= 0.0:
            continue
        in_win_pts = (u >= lo) & (u <= hi)
        if int(np.sum(in_win_pts)) < 4:
            continue
        s_q = (x_q - mid) / half
        for q in poly_orders:
            phi, phip_s, phipp_s = _bump_and_derivs(s_q, q)
            # Chain rule: d/du = (1/half) d/ds, d^2/du^2 = (1/half^2) d^2/ds^2.
            phip = phip_s / half
            phipp = phipp_s / (half * half)
            # Normalize test function so window L2 energy is comparable across window widths.
            phi_norm = math.sqrt(float(np.sum(w_q * phi * phi)))
            if phi_norm <= 1e-300:
                continue
            phi = phi / phi_norm
            phip = phip / phi_norm
            phipp = phipp / phi_norm

            # Linear weight matrix A[p, i] such that M[w, p] = sum_i A[p, i] * W_{k_p}(Y_i).
            weights_pi: np.ndarray = np.zeros((n_terms, n), dtype=float)
            row_val: np.ndarray = np.zeros(n_terms, dtype=float)
            for p_idx, term in enumerate(term_tuple):
                if term.x_pow == 0:
                    g = phi
                    gp = phip
                    gpp = phipp
                elif term.x_pow == 1:
                    # g(u) = u * phi(u)
                    g = x_q * phi
                    gp = phi + x_q * phip
                    gpp = 2.0 * phip + x_q * phipp
                else:
                    # General u^m * phi(u)
                    m_pow = term.x_pow
                    um: np.ndarray = x_q**m_pow
                    um1: np.ndarray = x_q ** (m_pow - 1)
                    um2: np.ndarray = x_q ** (m_pow - 2)
                    g = um * phi
                    gp = m_pow * um1 * phi + um * phip
                    gpp = m_pow * (m_pow - 1) * um2 * phi + 2.0 * m_pow * um1 * phip + um * phipp

                if term.deriv == 0:
                    psi = term.factor * g
                elif term.deriv == 1:
                    # int g * (y^k)' du = - int g' * y^k du
                    psi = -term.factor * gp
                elif term.deriv == 2:
                    # int g * (y^k)'' du = + int g'' * y^k du
                    psi = term.factor * gpp
                else:
                    raise ValueError(f"unsupported derivative order {term.deriv}")

                # Exact linear projection of quadrature integral back onto sample weights alpha_i.
                alpha_i = (w_q * psi) @ interp_basis
                weights_pi[p_idx] = alpha_i
                row_val[p_idx] = float(np.dot(alpha_i, monos[term.y_pow]))

            if point_cov is not None:
                # Exact window noise covariance: Cov_w[p, q] = sum_i alpha_{p,i} * alpha_{q,i} * C_i[k_p, k_q].
                # Vectorize via 4-power aggregation: for each sample i, accumulate into power slots 0..3.
                slot_weights: np.ndarray = np.zeros((n_terms, n, 4), dtype=float)
                for p_idx, term in enumerate(term_tuple):
                    slot_weights[p_idx, :, term.y_pow] = weights_pi[p_idx]
                # (P, N, 4) @ (N, 4, 4) -> (P, N, 4), then contract with (Q, N, 4) -> (P, Q).
                weighted_cov = np.einsum("pna,nab->pnb", slot_weights, point_cov)
                cov_w = np.einsum("pnb,qnb->pq", weighted_cov, slot_weights)
                cov_w = 0.5 * (cov_w + cov_w.T)
            else:
                cov_w = np.full((n_terms, n_terms), np.nan, dtype=float)

            rows_m.append(row_val)
            win_covs.append(cov_w)
            win_centers.append(mid * x_scale + x_shift)

    if not rows_m:
        raise ValueError("insufficient data density to populate any weak-form test window")

    matrix = np.vstack(rows_m)
    per_win = np.stack(win_covs, axis=0)
    noise_gram = np.sum(per_win, axis=0) if cov_valid else np.full((n_terms, n_terms), np.nan, dtype=float)
    if cov_valid:
        noise_gram = 0.5 * (noise_gram + noise_gram.T)
    return WickWeakForm(
        u=u,
        y_scaled=y_scaled,
        x_shift=x_shift,
        x_scale=x_scale,
        y_scale=y_scale,
        sigma_scaled=sigma_scaled,
        terms=term_tuple,
        matrix=matrix,
        noise_gram=noise_gram,
        per_window_noise_gram=per_win,
        window_centers_orig=np.asarray(win_centers, dtype=float),
        mode=mode,
        covariance_valid=cov_valid,
    )


def _solve_subset(
    wf: WickWeakForm,
    subset: tuple[int, ...],
) -> tuple[np.ndarray, float | None, float | None, float]:
    """Solve one term subset via whitened generalized eigenvalue (``wick_tls``) or SVD.

    Because both ``gram = M^T M = sum_w M_w^T M_w`` and ``noise_gram = sum_w Sigma_w``
    sum over the same ``W`` windows, the generalized eigenvalue ``lam = (c^T G c)/(c^T Sigma c)``
    is already dimensionless with exact expectation ``E[lam] = 1.0`` on the true stabilizer
    (when ``sigma > 0``) and ``>> 1`` on mismatched laws.
    """
    sub_m = wf.matrix[:, subset]
    gram = sub_m.T @ sub_m
    gram = 0.5 * (gram + gram.T)
    k = len(subset)

    # Column scaling for unwhitened SVD modes (naive / wick_svd / cross_split).
    col_norms = np.linalg.norm(sub_m, axis=0)
    col_norms = np.where(col_norms > 1e-300, col_norms, 1.0)

    if wf.mode == "wick_tls":
        sub_cov = wf.noise_gram[np.ix_(subset, subset)]
        sub_cov = 0.5 * (sub_cov + sub_cov.T)
        # Add tiny diagonal ridge proportional to noise scale for constant-term (zero noise) stability.
        trace_cov = float(np.trace(sub_cov))
        ridge = max(trace_cov * 1e-10, 1e-24)
        sub_cov_reg = sub_cov + ridge * np.eye(k)
        # Generalized eigenvalue: gram @ c = lam * sub_cov_reg @ c.
        eigvals, eigvecs = scipy.linalg.eigh(gram, sub_cov_reg)
        eigvals = np.maximum(np.real(eigvals), 0.0)
        c = np.real(eigvecs[:, 0])
        c_norm = float(np.linalg.norm(c))
        if c_norm > 0.0:
            c = c / c_norm
        lam_min = float(eigvals[0])
        lam_2 = float(eigvals[1]) if k > 1 else float("inf")
        raw_res = float(np.linalg.norm(sub_m @ c)) / max(float(np.linalg.norm(sub_m)), 1e-300)
        return c, lam_min, lam_2, raw_res

    # Plain SVD on column-normalized matrix.
    scaled_m = sub_m / col_norms[None, :]
    _u_svd, s_vals, vt = np.linalg.svd(scaled_m, full_matrices=False)
    c_scaled = vt[-1]
    c = c_scaled / col_norms
    c_norm = float(np.linalg.norm(c))
    if c_norm > 0.0:
        c = c / c_norm
    raw_res = float(s_vals[-1]) / max(float(s_vals[0]), 1e-300) if s_vals.size > 0 else 1.0
    if not wf.covariance_valid:
        return c, None, None, raw_res
    sub_cov = wf.noise_gram[np.ix_(subset, subset)]
    sub_cov = 0.5 * (sub_cov + sub_cov.T)
    trace_cov = float(np.trace(sub_cov))
    ridge = max(trace_cov * 1e-10, 1e-24)
    sub_cov_reg = sub_cov + ridge * np.eye(k)
    denom_cov = float(c @ sub_cov_reg @ c)
    lam_min = float((c @ gram @ c) / max(denom_cov, 1e-300))
    if k > 1:
        c2 = vt[-2] / col_norms
        c2 /= max(float(np.linalg.norm(c2)), 1e-300)
        lam_2 = float((c2 @ gram @ c2) / max(float(c2 @ sub_cov_reg @ c2), 1e-300))
    else:
        lam_2 = float("inf")
    return c, lam_min, lam_2, raw_res


def _unscale_coefficients(wf: WickWeakForm, subset: tuple[int, ...], c: np.ndarray) -> np.ndarray:
    """Convert coefficients from scaled ``(u, y_scaled)`` coordinates back to original ``(x, y)``."""
    out: np.ndarray = np.empty_like(c, dtype=float)
    for idx, term_idx in enumerate(subset):
        term = wf.terms[term_idx]
        # Original term = x^x_pow * d^deriv/dx^deriv (y^y_pow)
        # = (x_scale^x_pow * y_scale^y_pow / x_scale^deriv) * u^x_pow * d^deriv/du^deriv (y_s^y_pow)
        scale = (wf.x_scale ** (term.x_pow - term.deriv)) * (wf.y_scale ** term.y_pow)
        out[idx] = c[idx] / max(scale, 1e-300)
    # Normalize so the highest-order derivative coefficient is +1 (canonical form).
    lead_pos = max(range(len(subset)), key=lambda j: (wf.terms[subset[j]].deriv, abs(out[j])))
    lead = out[lead_pos]
    if abs(lead) > 1e-300:
        out = out / lead
    return out


def _format_equation(term_names: tuple[str, ...], coeffs: Sequence[float]) -> str:
    parts: list[str] = []
    for name, coef in zip(term_names, coeffs, strict=True):
        if abs(coef) < 1e-12:
            continue
        if not parts:
            parts.append(f"{coef:.4g}*{name}" if name != "1" else f"{coef:.4g}")
        else:
            sign = "+" if coef >= 0 else "-"
            mag = abs(coef)
            parts.append(f" {sign} {mag:.4g}*{name}" if name != "1" else f" {sign} {mag:.4g}")
    return "".join(parts) + " = 0" if parts else "0 = 0"


def _try_solve_closed_form(
    term_names: tuple[str, ...],
    coeffs: np.ndarray,
    x_orig: np.ndarray,
    y_orig: np.ndarray,
) -> tuple[str | None, str | None, float | None]:
    """Map canonical nonlinear/linear stabilizer ideals to closed-form laws and refit constants."""
    names_set = set(term_names)
    coef_map = dict(zip(term_names, coeffs, strict=True))
    xs = np.asarray(x_orig, dtype=float)
    ys = np.asarray(y_orig, dtype=float)
    y_scale = max(float(np.sqrt(np.mean(ys * ys))), 1e-12)

    def _fit_family(
        family: str,
        fn: Any,
        p0: list[float],
        fmt: Any,
        bounds: tuple[Any, Any] = (-np.inf, np.inf),
    ) -> tuple[str | None, str | None, float | None]:
        try:
            res = least_squares(
                lambda p: fn(xs, p) - ys,
                x0=np.asarray(p0, dtype=float),
                bounds=bounds,
                max_nfev=300,
            )
            pred = fn(xs, res.x)
            if not np.all(np.isfinite(pred)):
                return None, None, None
            rmse = float(np.sqrt(np.mean((pred - ys) ** 2)))
            return family, str(fmt(res.x)), rmse
        except (ValueError, FloatingPointError, RuntimeError):
            return None, None, None

    # 1. Tanh / Riccati: y' + c2*y^2 + c0 = 0 -> y = a * tanh(b*x + d)
    if names_set == {"y'", "y^2", "1"}:
        c2 = coef_map["y^2"]
        c0 = coef_map["1"]
        if c2 * c0 < 0:
            amp = math.sqrt(abs(c0 / c2))
            rate = math.sqrt(abs(c0 * c2))
            return _fit_family(
                "tanh_riccati",
                lambda t, p: p[0] * np.tanh(p[1] * t + p[2]),
                [amp, rate, 0.0],
                lambda p: f"{p[0]:.6g}*tanh({p[1]:.6g}*x + {p[2]:.6g})",
            )

    # 1b. Symmetry-reduced 2-term Tanh stabilizer: y'' + c*y*y' = 0 (eliminates constant term 1)
    if names_set == {"y''", "y*y'"}:
        c_yy = coef_map["y*y'"]
        if c_yy > 0:
            amp = float(np.max(np.abs(ys)))
            rate = max(c_yy * amp / 2.0, 0.2)
            return _fit_family(
                "tanh_riccati",
                lambda t, p: p[0] * np.tanh(p[1] * t + p[2]),
                [amp, rate, 0.0],
                lambda p: f"{p[0]:.6g}*tanh({p[1]:.6g}*x + {p[2]:.6g})",
            )

    # 2. Logistic / Fermi-Dirac: y' + c1*y + c2*y^2 = 0 -> y = L / (1 + exp(-b*(x - x0)))
    if names_set == {"y'", "y", "y^2"}:
        c1 = coef_map["y"]
        c2 = coef_map["y^2"]
        if abs(c2) > 1e-12:
            cap = -c1 / c2
            rate = -c1
            return _fit_family(
                "logistic",
                lambda t, p: p[0] / (1.0 + np.exp(-np.clip(p[1] * (t - p[2]), -40.0, 40.0))),
                [cap if math.isfinite(cap) and abs(cap) < 1e4 * y_scale else float(np.max(ys)), rate, float(np.median(xs))],
                lambda p: f"{p[0]:.6g}/(1 + exp(-{p[1]:.6g}*(x - {p[2]:.6g})))",
            )

    # 3. Langmuir / Michaelis-Menten: x*y' + c1*y + c2*y^2 = 0 -> y = a*x / (b + x)
    if names_set == {"x*y'", "y", "y^2"}:
        c2 = coef_map["y^2"]
        a0 = 1.0 / c2 if abs(c2) > 1e-12 else float(np.max(ys))
        b0 = max(float(np.median(np.abs(xs))), 1e-3)
        return _fit_family(
            "langmuir_rational",
            lambda t, p: (p[0] * t) / (p[1] + t),
            [a0 if abs(a0) < 1e4 * y_scale else float(np.max(ys)), b0],
            lambda p: f"({p[0]:.6g}*x)/({p[1]:.6g} + x)",
        )

    # 4. Relativistic Bertozzi: x*y*y' + m0*y*y' + c2*y^2 + c0 = 0 -> y = c*sqrt(1 - (1 + x/m0)^(-2))
    if names_set == {"x*y*y'", "y*y'", "y^2", "1"}:
        m0 = max(abs(coef_map["y*y'"]), 1e-3)
        return _fit_family(
            "relativistic_velocity",
            lambda t, p: p[0] * np.sqrt(np.maximum(1.0 - (1.0 + np.maximum(t, 0.0) / p[1]) ** (-2.0), 0.0)),
            [1.0, m0],
            lambda p: f"{p[0]:.6g}*sqrt(1 - (1 + x/{p[1]:.6g})**(-2))",
            bounds=([1e-6, 1e-6], [np.inf, np.inf]),
        )

    # 5. KdV Soliton: y'' + c1*y + c2*y^2 = 0 -> y = a * sech(b*(x - x0))^2
    if names_set == {"y''", "y", "y^2"}:
        c1 = coef_map["y"]
        b0 = math.sqrt(max(-c1, 1e-4) / 4.0)
        x0 = float(xs[int(np.argmax(np.abs(ys)))])
        a0 = float(ys[int(np.argmax(np.abs(ys)))])
        return _fit_family(
            "sech2_soliton",
            lambda t, p: p[0] / (np.cosh(np.clip(p[1] * (t - p[2]), -30.0, 30.0)) ** 2),
            [a0, b0, x0],
            lambda p: f"{p[0]:.6g}/cosh({p[1]:.6g}*(x - {p[2]:.6g}))**2",
        )

    # 6. Sech / Duffing: y'' + c1*y + c3*y^3 = 0 -> y = a / cosh(b*(x - x0))
    if names_set == {"y''", "y", "y^3"}:
        c1 = coef_map["y"]
        b0 = math.sqrt(max(-c1, 1e-4))
        x0 = float(xs[int(np.argmax(np.abs(ys)))])
        a0 = float(ys[int(np.argmax(np.abs(ys)))])
        return _fit_family(
            "sech_soliton",
            lambda t, p: p[0] / np.cosh(np.clip(p[1] * (t - p[2]), -30.0, 30.0)),
            [a0, b0, x0],
            lambda p: f"{p[0]:.6g}/cosh({p[1]:.6g}*(x - {p[2]:.6g}))",
        )

    # 7. Power law: x*y' + c1*y = 0 -> y = a * x^b
    if names_set == {"x*y'", "y"} and np.all(xs > 0):
        b0 = -coef_map["y"]
        a0 = float(np.median(ys / np.maximum(xs ** np.clip(b0, -5, 5), 1e-12)))
        return _fit_family(
            "power_law",
            lambda t, p: p[0] * (t ** p[1]),
            [a0, float(np.clip(b0, -5, 5))],
            lambda p: f"{p[0]:.6g}*x**({p[1]:.6g})",
        )

    # 8. Exponential: y' + c1*y = 0 -> y = a * exp(b*x)
    if names_set == {"y'", "y"}:
        b0 = -coef_map["y"]
        return _fit_family(
            "exponential",
            lambda t, p: p[0] * np.exp(np.clip(p[1] * t, -40.0, 40.0)),
            [float(ys[0]), float(np.clip(b0, -10, 10))],
            lambda p: f"{p[0]:.6g}*exp({p[1]:.6g}*x)",
        )

    # 9. Logarithm (Temkin / Weber-Fechner): x*y'' + y' = 0 or x*y' + c = 0 -> y = a + b*log(x)
    if names_set in ({"x*y''", "y'"}, {"x*y'", "1"}) and np.all(xs > 0):
        b0 = -coef_map["1"] if "1" in coef_map else 1.0
        return _fit_family(
            "logarithm",
            lambda t, p: p[0] + p[1] * np.log(t),
            [float(np.mean(ys)), b0],
            lambda p: f"{p[0]:.6g} + {p[1]:.6g}*log(x)",
        )

    # 10. Harmonic / Exponential 2nd order: y'' + c1*y = 0
    if names_set == {"y''", "y"}:
        c1 = coef_map["y"]
        if c1 > 0:
            w0 = math.sqrt(c1)
            return _fit_family(
                "harmonic",
                lambda t, p: p[0] * np.sin(p[1] * t + p[2]),
                [float(np.max(np.abs(ys))), w0, 0.0],
                lambda p: f"{p[0]:.6g}*sin({p[1]:.6g}*x + {p[2]:.6g})",
            )

    # 11. Affine: y'' = 0 -> a*x + b
    if names_set == {"y''"}:
        slope, intercept = np.polyfit(xs, ys, 1)
        pred = slope * xs + intercept
        rmse = float(np.sqrt(np.mean((pred - ys) ** 2)))
        return "affine", f"{slope:.6g}*x + {intercept:.6g}", rmse

    return None, None, None


def discover_wick_stabilizers(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sigma: float | np.ndarray | None = None,
    mode: str = "wick_tls",
    terms: Sequence[DivergenceTerm] = DIVERGENCE_LIBRARY,
    max_terms: int = DEFAULT_MAX_TERMS,
    n_windows: int = DEFAULT_WINDOWS,
    disjoint: bool = False,
    top_k: int = 8,
    solve_closed_form: bool = True,
    robust_noise: bool = False,
    complexity_penalty: float = 1.5,
) -> tuple[WickWeakForm, list[StabilizerFit]]:
    """Search sparse nonlinear differential stabilizers and rank by noise-calibrated BIC.

    Every candidate subset must contain at least one derivative term (``deriv >= 1``)
    so trivial algebraic identities are excluded.
    """
    wf = build_wick_weak_form(
        x,
        y,
        sigma=sigma,
        mode=mode,
        terms=terms,
        n_windows=n_windows,
        disjoint=disjoint,
        robust_noise=robust_noise,
    )
    # Build a 2x coarse-grained weak form for Renormalization-Group (RG) fixed-point stability:
    # true physical laws have scale-invariant stabilizer vectors (rg_drift ~ 0), while noise/overfits drift.
    wf_coarse: WickWeakForm | None = None
    coarse_windows = max(2, n_windows // 2)
    if coarse_windows != n_windows and wf.u.size >= 12:
        try:
            wf_coarse = build_wick_weak_form(
                x,
                y,
                sigma=sigma,
                mode=mode,
                terms=terms,
                n_windows=coarse_windows,
                disjoint=disjoint,
                robust_noise=robust_noise,
            )
        except ValueError:
            wf_coarse = None

    n_terms = len(wf.terms)
    n_win = wf.matrix.shape[0]
    has_noise = bool(float(np.max(wf.sigma_scaled)) > 1e-6)
    deriv_indices = {i for i, t in enumerate(wf.terms) if t.deriv >= 1}
    x_orig = wf.u * wf.x_scale + wf.x_shift
    y_orig = wf.y_scaled * wf.y_scale

    candidates: list[StabilizerFit] = []
    for size in range(1, min(max_terms, n_terms) + 1):
        for subset in itertools.combinations(range(n_terms), size):
            if not (set(subset) & deriv_indices):
                continue
            # Exclude trivial algebraic mean-offset cancellations like a*y' + b*y*y' = (a + b*y)*y' = 0
            # (same derivative order >= 1 and same x_pow, but differing y_pow), which trivially cancel
            # both signal and 1st-order noise whenever y fluctuates around a nonzero mean y_0 = -a/b.
            deriv_sigs = [
                (wf.terms[i].deriv, wf.terms[i].x_pow) for i in subset if wf.terms[i].deriv >= 1
            ]
            if len(deriv_sigs) != len(set(deriv_sigs)):
                continue
            c, lam_min, lam_2, raw_res = _solve_subset(wf, subset)
            if wf.covariance_valid and (lam_min is None or not math.isfinite(lam_min)):
                continue
            # Effective spectral gap above the noise floor; None when unavailable or non-finite (JSON-safe).
            gap: float | None = None
            if wf.covariance_valid and lam_min is not None and lam_2 is not None and math.isfinite(lam_2):
                denom_gap = max(lam_min, 1.0) if has_noise else max(lam_min, 1e-12)
                raw_gap = lam_2 / denom_gap
                if math.isfinite(raw_gap):
                    gap = raw_gap

            # Multi-scale RG fixed-point drift between fine and 2x-coarse weak forms.
            rg_drift = 0.0
            if wf_coarse is not None:
                c_coarse, _lam_c, _lam2_c, _raw_c = _solve_subset(wf_coarse, subset)
                cos_sim = abs(float(np.dot(c, c_coarse)))
                rg_drift = float(max(0.0, 1.0 - min(cos_sim, 1.0)))

            # Per-window standardized defect syndrome z_w = (M_w c) / sqrt(c^T Sigma_w c).
            win_z_scores: tuple[float, ...] | None = None
            max_z: float | None = None
            if wf.covariance_valid:
                sub_m = wf.matrix[:, subset]
                res_w = sub_m @ c
                sub_cov_w = wf.per_window_noise_gram[:, subset, :][:, :, subset]
                var_w = np.einsum("i,wij,j->w", c, sub_cov_w, c)
                var_w = np.maximum(var_w, 1e-24)
                z_w = res_w / np.sqrt(var_w)
                win_z_scores = tuple(float(v) for v in z_w)
                max_z = float(np.max(np.abs(z_w)))

            # Noise-floor-clamped, RG-regularized selection score (forbidden to reward overfitting below lam=1):
            # When sigma > 0, E[lam] = 1 on the true law; values < 1 are finite-sample noise fluctuations
            # and must NOT outrank simpler true laws.
            if mode == "wick_tls" and has_noise and lam_min is not None:
                eff_lam = max(lam_min, 1.0)
                bic = float(
                    n_win * math.log(eff_lam)
                    + 0.5 * n_win * rg_drift
                    + complexity_penalty * size * math.log(max(n_win, 2))
                )
            else:
                bic = float(
                    n_win * math.log(max(raw_res * raw_res, 1e-24))
                    + complexity_penalty * size * math.log(max(n_win, 2))
                )

            c_orig = _unscale_coefficients(wf, subset, c)
            t_names = tuple(wf.terms[i].name for i in subset)
            eq_str = _format_equation(t_names, [float(v) for v in c_orig])

            candidates.append(
                StabilizerFit(
                    term_indices=subset,
                    term_names=t_names,
                    coefficients=tuple(float(v) for v in c_orig),
                    whitened_eigenvalue=lam_min,
                    second_eigenvalue=lam_2,
                    gap_ratio=gap,
                    rg_scale_drift=rg_drift,
                    raw_residual_norm=raw_res,
                    bic_score=bic,
                    window_centers=tuple(float(v) for v in wf.window_centers_orig),
                    window_z_scores=win_z_scores,
                    max_abs_z=max_z,
                    equation_str=eq_str,
                    mode=mode,
                    covariance_diagnostics_valid=wf.covariance_valid,
                )
            )

    candidates.sort(key=lambda item: (item.bic_score, len(item.term_indices)))
    top = candidates[:top_k]

    if solve_closed_form:
        enriched: list[StabilizerFit] = []
        for item in top:
            fam, expr_str, rmse = _try_solve_closed_form(
                item.term_names,
                np.asarray(item.coefficients, dtype=float),
                x_orig,
                y_orig,
            )
            enriched.append(
                StabilizerFit(
                    term_indices=item.term_indices,
                    term_names=item.term_names,
                    coefficients=item.coefficients,
                    whitened_eigenvalue=item.whitened_eigenvalue,
                    second_eigenvalue=item.second_eigenvalue,
                    gap_ratio=item.gap_ratio,
                    rg_scale_drift=item.rg_scale_drift,
                    raw_residual_norm=item.raw_residual_norm,
                    bic_score=item.bic_score,
                    window_centers=item.window_centers,
                    window_z_scores=item.window_z_scores,
                    max_abs_z=item.max_abs_z,
                    equation_str=item.equation_str,
                    mode=item.mode,
                    closed_form_family=fam,
                    closed_form_expr=expr_str,
                    closed_form_rmse=rmse,
                    covariance_diagnostics_valid=item.covariance_diagnostics_valid,
                )
            )
        top = enriched

    return wf, top


class WickStabilizerProposer(ProposerBase):  # type: ignore[misc]
    """Experimental ``ProposerBase`` emitting closed-form solutions of Wick nonlinear stabilizers."""

    def __init__(
        self,
        *,
        max_terms: int = DEFAULT_MAX_TERMS,
        n_windows: int = DEFAULT_WINDOWS,
        top_k: int = 8,
        mode: str = "wick_tls",
    ) -> None:
        self._max_terms = max_terms
        self._n_windows = n_windows
        self._top_k = top_k
        self._mode = mode

    @property
    def proposer_id(self) -> str:
        return f"wick_stabilizer_{self._mode}"

    def fit_and_propose(
        self,
        train_data: Any,
        target_col: str | None = None,
        guesses: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> list[CandidateProposal]:
        _ = guesses, kwargs
        if isinstance(train_data, Mapping):
            cols = [k for k in train_data if k != target_col]
            if len(cols) != 1 or target_col is None or target_col not in train_data:
                return []
            x_name = str(cols[0])
            xs: np.ndarray = np.asarray(train_data[x_name], dtype=float)
            ys: np.ndarray = np.asarray(train_data[target_col], dtype=float)
        else:
            return []

        try:
            _wf, fits = discover_wick_stabilizers(
                xs,
                ys,
                mode=self._mode,
                max_terms=self._max_terms,
                n_windows=self._n_windows,
                top_k=self._top_k,
                solve_closed_form=True,
            )
        except ValueError:
            return []

        proposals: list[CandidateProposal] = []
        seen: set[str] = set()
        for rank, fit in enumerate(fits):
            if not fit.closed_form_expr:
                continue
            expr_text = re.sub(r"\bx\b", lambda _m: x_name, fit.closed_form_expr)
            try:
                sym = sp.sympify(expr_text)
                canonical = str(sym)
            except (sp.SympifyError, TypeError, ValueError):
                continue
            if canonical in seen:
                continue
            seen.add(canonical)
            proposals.append(
                CandidateProposal(
                    proposer_id=self.proposer_id,
                    candidate_id=f"{self.proposer_id}_{rank}_{fit.closed_form_family}",
                    formula=canonical,
                    strategy_archetype=StrategyArchetype.DYNAMICAL_SYSTEM,
                    declared_scale_invariant=False,
                    metadata={
                        "stabilizer_equation": fit.equation_str,
                        "whitened_eigenvalue": fit.whitened_eigenvalue,
                        "gap_ratio": fit.gap_ratio,
                        "rg_scale_drift": fit.rg_scale_drift,
                        "max_abs_z": fit.max_abs_z,
                        "family": fit.closed_form_family,
                        "closed_form_rmse": fit.closed_form_rmse,
                    },
                )
            )
        return proposals
