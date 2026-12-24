"""Exact LLL lattice basis reduction and high-precision integer relation detection.

Status: experimental

Uses exact arbitrary-precision ``Fraction`` Gram-Schmidt orthogonalization inside
LLL (zero floating-point drift) and connects directly to ``apedp_dyn.interval_ode``
30-digit fixed-point trajectories (``S = 10**30``) to recover exact integer
conservation laws, stoichiometric invariants, and transcendental constant
relations that floating-point least-squares + naive snapping miss.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction as Q
from math import gcd

from apedp_dyn.interval_ode.compiler import CompiledODE, integrate_ode
from apedp_dyn.interval_ode.interval_math import Interval, S, add, mul, to_float_bounds


def _dot_q(u: Sequence[Q], v: Sequence[Q]) -> Q:
    s = Q(0)
    for a, b in zip(u, v, strict=True):
        s += a * b
    return s


def _dot_int(u: Sequence[int], v: Sequence[int]) -> int:
    return sum(a * b for a, b in zip(u, v, strict=True))


def _round_q(val: Q) -> int:
    """Round exact ``Fraction`` to nearest integer (ties away from zero)."""
    num = val.numerator
    den = val.denominator
    if num >= 0:
        return (2 * num + den) // (2 * den)
    return -((2 * (-num) + den) // (2 * den))


def _gram_schmidt(basis: list[list[int]]) -> tuple[list[list[Q]], list[list[Q]], list[Q]]:
    n = len(basis)
    d = len(basis[0])
    b_star: list[list[Q]] = []
    mu: list[list[Q]] = [[Q(0)] * n for _ in range(n)]
    b_norm: list[Q] = [Q(0)] * n
    for i in range(n):
        vec = [Q(x) for x in basis[i]]
        for j in range(i):
            if b_norm[j] == 0:
                mu[i][j] = Q(0)
            else:
                mu_ij = _dot_q(vec, b_star[j]) / b_norm[j]
                mu[i][j] = mu_ij
                for c in range(d):
                    vec[c] -= mu_ij * b_star[j][c]
        b_star.append(vec)
        b_norm[i] = _dot_q(vec, vec)
    return b_star, mu, b_norm


def lll_reduce(
    basis: Sequence[Sequence[int]],
    *,
    delta: Q = Q(3, 4),
) -> tuple[tuple[int, ...], ...]:
    """Exact rational-Gram-Schmidt Lenstra-Lenstra-Lovasz (LLL) lattice reduction."""
    if not basis or not basis[0]:
        raise ValueError("basis must be nonempty")
    if not (Q(1, 4) < delta < Q(1)):
        raise ValueError("Lovasz parameter delta must lie in (1/4, 1)")
    d = len(basis[0])
    if any(len(row) != d for row in basis):
        raise ValueError("ragged lattice basis")
    b = [[int(x) for x in row] for row in basis]
    n = len(b)
    _, mu, b_norm = _gram_schmidt(b)
    k = 1
    while k < n:
        # Size-reduce b[k] against b[k-1], ..., b[0].
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Q(1, 2):
                q = _round_q(mu[k][j])
                for c in range(d):
                    b[k][c] -= q * b[j][c]
                _, mu, b_norm = _gram_schmidt(b)
        # Lovasz condition.
        if b_norm[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * b_norm[k - 1]:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            _, mu, b_norm = _gram_schmidt(b)
            k = max(k - 1, 1)
    return tuple(tuple(row) for row in b)


def _normalize_primitive(vec: Sequence[int]) -> tuple[int, ...]:
    g = 0
    for x in vec:
        g = gcd(g, abs(x))
    if g == 0:
        return tuple(0 for _ in vec)
    out = [x // g for x in vec]
    for x in out:
        if x != 0:
            if x < 0:
                out = [-v for v in out]
            break
    return tuple(out)


def _to_exact_q(val: int | float | str | Decimal | Q) -> Q:
    if isinstance(val, bool):
        raise TypeError("bool not supported as real value")
    if isinstance(val, Q):
        return val
    if isinstance(val, int):
        return Q(val)
    if isinstance(val, Decimal):
        return Q(val)
    if isinstance(val, str):
        return Q(val)
    return Q(str(val))


@dataclass(frozen=True)
class IntegerRelationResult:
    """Result of high-precision LLL/HJLS integer relation detection."""

    found: bool
    coefficients: tuple[int, ...] | None
    residual_abs: float
    scale_digits: int


def find_integer_relation(
    values: Sequence[int | float | str | Decimal | Q],
    *,
    scale_digits: int = 24,
    max_coeff: int = 10_000,
    tol: float | None = None,
    delta: Q = Q(99, 100),
) -> IntegerRelationResult:
    """Detect a small primitive integer relation ``sum(c_i * x_i) == 0`` via exact LLL.

    Uses the Lagarias-Odlyzko / HJLS lattice ``[I_n | round(10^scale_digits * x_i)]``
    with exact rational Gram-Schmidt LLL reduction (zero float drift).
    """
    n = len(values)
    if n < 2:
        raise ValueError("at least 2 values required")
    if not 6 <= scale_digits <= 60:
        raise ValueError("scale_digits must lie in [6, 60]")
    q_vals = [_to_exact_q(v) for v in values]
    scale = 10**scale_digits
    tol_eff = 10.0 ** (-(scale_digits - 6)) if tol is None else float(tol)

    # Build n x (n + 1) lattice basis: rows are [e_i, round(scale * x_i)].
    basis: list[list[int]] = []
    for i in range(n):
        row = [0] * (n + 1)
        row[i] = 1
        row[n] = _round_q(q_vals[i] * scale)
        basis.append(row)

    reduced = lll_reduce(basis, delta=delta)
    best_coeffs: tuple[int, ...] | None = None
    best_res = float("inf")
    best_norm = 10**30

    for r_vec in reduced:
        cand = _normalize_primitive(r_vec[:n])
        if all(c == 0 for c in cand):
            continue
        if max(abs(c) for c in cand) > max_coeff:
            continue
        res_q = Q(0)
        for c_i, x_i in zip(cand, q_vals, strict=True):
            res_q += c_i * x_i
        res_f = abs(float(res_q))
        c_norm = _dot_int(cand, cand)
        if res_f <= tol_eff and (c_norm < best_norm or (c_norm == best_norm and res_f < best_res)):
            best_coeffs = cand
            best_res = res_f
            best_norm = c_norm

    return IntegerRelationResult(
        found=best_coeffs is not None,
        coefficients=best_coeffs,
        residual_abs=best_res if best_coeffs is not None else float("inf"),
        scale_digits=scale_digits,
    )


def _high_prec_constants(digits: int = 45) -> dict[str, Q]:
    """Compute exact 45-digit rational approximations of ``{1, pi, sqrt(2), sqrt(3), e, ln(2)}``."""
    prev = getcontext().prec
    try:
        getcontext().prec = digits + 12
        # Machin's exact formula for pi: pi = 16*atan(1/5) - 4*atan(1/239).
        def _atan_inv(m: int) -> Decimal:
            inv_m = Decimal(1) / Decimal(m)
            inv_m2 = inv_m * inv_m
            term = inv_m
            total = term
            k = 1
            while True:
                term = -term * inv_m2
                add_t = term / Decimal(2 * k + 1)
                if add_t == 0:
                    break
                total += add_t
                k += 1
            return total

        pi_d = Decimal(16) * _atan_inv(5) - Decimal(4) * _atan_inv(239)
        sqrt2_d = Decimal(2).sqrt()
        sqrt3_d = Decimal(3).sqrt()
        e_d = Decimal(1).exp()
        ln2_d = Decimal(2).ln()
        quant = Decimal(10) ** (-digits)
        return {
            "1": Q(1),
            "pi": Q(pi_d.quantize(quant)),
            "sqrt2": Q(sqrt2_d.quantize(quant)),
            "sqrt3": Q(sqrt3_d.quantize(quant)),
            "e": Q(e_d.quantize(quant)),
            "ln2": Q(ln2_d.quantize(quant)),
        }
    finally:
        getcontext().prec = prev


def identify_transcendental_constant(
    value: int | float | str | Decimal | Q,
    *,
    basis_names: Sequence[str] = ("1", "pi", "sqrt2", "sqrt3", "e", "ln2"),
    scale_digits: int = 24,
    max_coeff: int = 500,
) -> tuple[dict[str, Q] | None, IntegerRelationResult]:
    """Identify ``value`` as a rational linear combination of named constants via LLL."""
    consts = _high_prec_constants(max(45, scale_digits + 12))
    vals: list[Q] = [_to_exact_q(value)]
    for name in basis_names:
        if name not in consts:
            raise ValueError(f"unknown constant {name!r}")
        vals.append(consts[name])
    res = find_integer_relation(vals, scale_digits=scale_digits, max_coeff=max_coeff)
    if not res.found or res.coefficients is None or res.coefficients[0] == 0:
        return None, res
    denom = res.coefficients[0]
    weights = {
        name: Q(-c, denom)
        for name, c in zip(basis_names, res.coefficients[1:], strict=True)
        if c != 0
    }
    return weights, res


@dataclass(frozen=True)
class ODEConservationResult:
    """Exact integer conservation law discovered from 30-digit ``interval_ode`` flows."""

    found: bool
    feature_names: tuple[str, ...]
    coefficients: tuple[int, ...] | None
    interval_consistent: bool
    max_drift_abs: float
    enclosure_steps: int


def discover_ode_conservation_law(
    compiled: CompiledODE,
    y0: Sequence[Interval | int | float | str | Q],
    params: Sequence[Interval | int | float | str | Q],
    sample_times: Sequence[Q | str | int | float],
    feature_names: Sequence[str],
    feature_eval: Callable[[tuple[Interval, ...]], list[Interval]],
    *,
    h: Q = Q(1, 20),
    order: int = 12,
    scale_digits: int = 20,
    max_coeff: int = 500,
) -> ODEConservationResult:
    """Discover an exact integer conservation law ``sum c_j * phi_j(y(t)) = const`` from 30-digit ODE flows.

    Integrates ``compiled`` using rigorous ``interval_ode``, forms multi-time
    increments ``Delta_k = phi(y(t_k)) - phi(y(t_0))``, runs exact multi-row LLL
    integer relation detection, and rigorously verifies that ``0`` lies inside
    the interval enclosure of ``sum c_j * Delta_k`` at every sample time.
    """
    if len(sample_times) < 2:
        raise ValueError("at least 2 sample times required to detect a conservation law")
    if len(feature_names) < 2:
        raise ValueError("at least 2 candidate features required")

    enc = integrate_ode(compiled, y0, params, sample_times, h=h, order=order, centered=True)
    feat_ivs = [feature_eval(st) for st in enc.states]
    n_feat = len(feature_names)
    if any(len(fv) != n_feat for fv in feat_ivs):
        raise ValueError("feature_eval output length mismatch")

    # Compute exact midpoint increments relative to t_0 in Q (precision S = 10**30).
    base_mid = [Q(iv[0] + iv[1], 2 * S) for iv in feat_ivs[0]]
    deltas_q: list[list[Q]] = []
    deltas_iv: list[list[Interval]] = []
    for t_i in range(1, len(feat_ivs)):
        row_q: list[Q] = []
        row_iv: list[Interval] = []
        for j in range(n_feat):
            iv_t = feat_ivs[t_i][j]
            iv_0 = feat_ivs[0][j]
            # Exact interval difference: iv_t - iv_0 = (lo_t - hi_0, hi_t - lo_0).
            row_iv.append((iv_t[0] - iv_0[1], iv_t[1] - iv_0[0]))
            row_q.append(Q(iv_t[0] + iv_t[1], 2 * S) - base_mid[j])
        deltas_q.append(row_q)
        deltas_iv.append(row_iv)

    # Multi-time HJLS lattice: [I_{n_feat} | round(10^scale_digits * Delta_k(j)) for k=1..K].
    scale = 10**scale_digits
    n_times = len(deltas_q)
    basis: list[list[int]] = []
    for j in range(n_feat):
        row = [0] * (n_feat + n_times)
        row[j] = 1
        for k in range(n_times):
            row[n_feat + k] = _round_q(deltas_q[k][j] * scale)
        basis.append(row)

    reduced = lll_reduce(basis, delta=Q(99, 100))
    tol_eff = 10.0 ** (-(scale_digits - 6))
    best_coeffs: tuple[int, ...] | None = None
    best_norm = 10**30
    best_drift = float("inf")
    best_iv_ok = False

    for r_vec in reduced:
        cand = _normalize_primitive(r_vec[:n_feat])
        if all(c == 0 for c in cand) or max(abs(c) for c in cand) > max_coeff:
            continue
        max_drift = 0.0
        iv_ok = True
        for k in range(n_times):
            drift_q = Q(0)
            iv_acc: Interval = (0, 0)
            for c_j, dq_j, div_j in zip(cand, deltas_q[k], deltas_iv[k], strict=True):
                if c_j == 0:
                    continue
                drift_q += c_j * dq_j
                iv_acc = add(iv_acc, mul((c_j * S, c_j * S), div_j))
            max_drift = max(max_drift, abs(float(drift_q)))
            lo_f, hi_f = to_float_bounds(iv_acc)
            if not (lo_f <= 0.0 <= hi_f):
                iv_ok = False
        c_norm = _dot_int(cand, cand)
        if iv_ok and max_drift <= tol_eff and c_norm < best_norm:
            best_coeffs = cand
            best_norm = c_norm
            best_drift = max_drift
            best_iv_ok = True

    return ODEConservationResult(
        found=best_coeffs is not None,
        feature_names=tuple(feature_names),
        coefficients=best_coeffs,
        interval_consistent=best_iv_ok,
        max_drift_abs=best_drift if best_coeffs is not None else float("inf"),
        enclosure_steps=enc.steps,
    )
