"""Exact directed-rounding fixed-point interval arithmetic and Taylor series ops.

Status: experimental

Uses arbitrary-precision Python integers scaled by ``S = 10**30`` so every
arithmetic operation rounds strictly outwards (lower down, upper up) with zero
floating-point rounding leaks.
"""
from __future__ import annotations

from fractions import Fraction as Q
from math import inf, isqrt, nextafter

S: int = 10**30
ZERO: tuple[int, int] = (0, 0)
ONE: tuple[int, int] = (S, S)

Interval = tuple[int, int]


def interval(a: int | float | str | Q, b: int | float | str | Q | None = None) -> Interval:
    """Construct an outwardly rounded fixed-point enclosure of ``[a, b]``."""
    qa = Q(a) if not isinstance(a, float) else Q(str(a))
    qb = qa if b is None else (Q(b) if not isinstance(b, float) else Q(str(b)))
    if qa > qb:
        raise ValueError(f"reversed interval [{qa}, {qb}]")
    lo = (qa * S) // 1
    hi = -((-qb * S) // 1)
    return (int(lo), int(hi))


def to_float_bounds(iv: Interval) -> tuple[float, float]:
    """Convert a fixed-point interval to strictly outward-rounded IEEE-754 float64 endpoints."""
    q_lo = Q(iv[0], S)
    q_hi = Q(iv[1], S)
    f_lo = float(q_lo)
    f_hi = float(q_hi)
    if Q(f_lo) > q_lo:
        f_lo = nextafter(f_lo, -inf)
    if Q(f_hi) < q_hi:
        f_hi = nextafter(f_hi, inf)
    return (f_lo, f_hi)


def midpoint_iv(iv: Interval) -> Interval:
    """Return the exact point interval at the integer midpoint of ``iv``."""
    m = (iv[0] + iv[1]) // 2
    return (m, m)


def width(iv: Interval) -> int:
    return iv[1] - iv[0]


def contains(outer: Interval, inner: Interval) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def hull(a: Interval, b: Interval) -> Interval:
    return (min(a[0], b[0]), max(a[1], b[1]))


def overlaps(a: Interval, b: Interval) -> bool:
    return max(a[0], b[0]) <= min(a[1], b[1])


def add(a: Interval, b: Interval) -> Interval:
    return (a[0] + b[0], a[1] + b[1])


def neg(a: Interval) -> Interval:
    return (-a[1], -a[0])


def sub(a: Interval, b: Interval) -> Interval:
    return (a[0] - b[1], a[1] - b[0])


def mul(a: Interval, b: Interval) -> Interval:
    a0, a1 = a
    b0, b1 = b
    p0 = a0 * b0
    p1 = a0 * b1
    p2 = a1 * b0
    p3 = a1 * b1
    lo = min(p0, p1, p2, p3)
    hi = max(p0, p1, p2, p3)
    return (lo // S, -((-hi) // S))


def div_int(a: Interval, n: int) -> Interval:
    if n <= 0:
        raise ValueError("positive integer divisor required")
    return (a[0] // n, -((-a[1]) // n))


def inv(a: Interval) -> Interval:
    """Rigorous reciprocal ``1 / a``; fails closed if ``0 in a``."""
    a0, a1 = a
    if a0 <= 0 <= a1:
        raise ArithmeticError("interval division by zero-straddling enclosure")
    # 1 / [a0/S, a1/S] = [S/a1, S/a0] scaled by S -> [S^2 / a1, S^2 / a0].
    s2 = S * S
    if a0 > 0:
        lo = s2 // a1
        hi = -((-s2) // a0)
    else:
        # Both negative: a0 <= a1 < 0, so 1/a1 <= 1/a0 < 0.
        # Carefully compute floor(s2 / a1) and ceil(s2 / a0) using exact integer division.
        lo = s2 // a1
        hi = -((-s2) // a0)
    return (lo, hi)


def square(a: Interval) -> Interval:
    x, y = a
    lo = 0 if x <= 0 <= y else min(x * x, y * y)
    hi = max(x * x, y * y)
    return (lo // S, -((-hi) // S))


def sum_i(seq: list[Interval]) -> Interval:
    lo = 0
    hi = 0
    for a, b in seq:
        lo += a
        hi += b
    return (lo, hi)


def sqrt_iv(a: Interval) -> Interval:
    """Rigorous square root of a nonnegative interval."""
    if a[0] < 0:
        raise ArithmeticError("sqrt of negative interval")
    lo = isqrt(a[0] * S)
    hi = isqrt(a[1] * S)
    if hi * hi < a[1] * S:
        hi += 1
    return (lo, hi)


def _exp_point(x_scaled: int) -> Interval:
    """Directed-rounding enclosure of ``exp(x_scaled / S)`` via argument reduction + Taylor tail."""
    # Reduce x = m * (x / m) with |x / m| <= 1/4 so Taylor series of degree 24 has remainder < 1e-34.
    m = 1
    while abs(x_scaled) * 4 > m * S:
        m *= 2
    r = Q(x_scaled, m * S)
    total = Q(1)
    term = Q(1)
    deg = 24
    for k in range(1, deg + 1):
        term = term * r / k
        total += term
    # Lagrange remainder bound: |r|^{deg+1} / (deg+1)! * exp(|r|), with exp(1/4) < 2.
    rem = abs(term) * abs(r) * 2 / (deg + 1)
    base = interval(total - rem, total + rem)
    cur = base
    steps = m
    while steps > 1:
        cur = square(cur)
        steps //= 2
    return cur


def exp_iv(a: Interval) -> Interval:
    """Monotone directed-rounding enclosure of ``exp([a0, a1])``."""
    if abs(a[0]) > 40 * S or abs(a[1]) > 40 * S:
        raise ArithmeticError("exp argument exceeds safe enclosure range [-40, 40]")
    lo_iv = _exp_point(a[0])
    hi_iv = _exp_point(a[1])
    return (lo_iv[0], hi_iv[1])


def _sin_cos_point(x_scaled: int) -> tuple[Interval, Interval]:
    """Directed-rounding enclosure of ``(sin(x), cos(x))`` via halving + angle-doubling."""
    m = 1
    while abs(x_scaled) * 4 > m * S:
        m *= 2
    r = Q(x_scaled, m * S)
    r2 = r * r
    s_tot = r
    s_term = r
    c_tot = Q(1)
    c_term = Q(1)
    for k in range(1, 14):
        c_term = -c_term * r2 / ((2 * k - 1) * (2 * k))
        c_tot += c_term
        s_term = -s_term * r2 / ((2 * k) * (2 * k + 1))
        s_tot += s_term
    s_rem = abs(s_term) * r2 / (28 * 29)
    c_rem = abs(c_term) * r2 / (27 * 28)
    sv = interval(s_tot - s_rem, s_tot + s_rem)
    cv = interval(c_tot - c_rem, c_tot + c_rem)
    steps = m
    while steps > 1:
        # sin(2t) = 2 sin(t) cos(t), cos(2t) = cos(t)^2 - sin(t)^2
        s2 = mul(sv, cv)
        sv_new = (2 * s2[0], 2 * s2[1])
        cv_new = sub(square(cv), square(sv))
        sv = (max(-S, sv_new[0]), min(S, sv_new[1]))
        cv = (max(-S, cv_new[0]), min(S, cv_new[1]))
        steps //= 2
    return sv, cv


def sin_cos_iv(a: Interval) -> tuple[Interval, Interval]:
    """Conservative directed-rounding enclosure of ``(sin(a), cos(a))`` for any interval ``a``."""
    if abs(a[0]) > 1000 * S or abs(a[1]) > 1000 * S:
        raise ArithmeticError("trig argument exceeds safe range")
    if width(a) >= 7 * S:
        return ((-S, S), (-S, S))
    s_lo, c_lo = _sin_cos_point(a[0])
    s_hi, c_hi = _sin_cos_point(a[1])
    # First-order Lipschitz inflation using exact |sin'|<=1, |cos'|<=1 around midpoint for tight small boxes,
    # intersected with [-1, 1] and endpoint hull for guaranteed soundness even across extrema.
    mid = (a[0] + a[1]) // 2
    rad = (a[1] - a[0] + 1) // 2 + 1
    sm, cm = _sin_cos_point(mid)
    sv = (max(-S, sm[0] - rad), min(S, sm[1] + rad))
    cv = (max(-S, cm[0] - rad), min(S, cm[1] + rad))
    # Ensure endpoints are strictly contained.
    sv = hull(sv, hull(s_lo, s_hi))
    cv = hull(cv, hull(c_lo, c_hi))
    return (max(-S, sv[0]), min(S, sv[1])), (max(-S, cv[0]), min(S, cv[1]))


def _log_point(x_scaled: int) -> Interval:
    """Directed-rounding enclosure of ``ln(x_scaled / S)`` for ``x_scaled > 0``."""
    if x_scaled <= 0:
        raise ArithmeticError("log of non-positive interval")
    q = Q(x_scaled, S)
    k = 0
    while q > 2:
        q /= 2
        k += 1
    while q < Q(1, 2):
        q *= 2
        k -= 1

    def _atanh_series(u: Q, terms: int = 36) -> Interval:
        u2 = u * u
        p = u
        tot = Q(0)
        for j in range(terms):
            tot += p / (2 * j + 1)
            p *= u2
        # Exact geometric remainder bound: 2 * |p| / ((2*terms + 1) * (1 - u^2)).
        rem = 2 * abs(p) / ((2 * terms + 1) * (1 - u2))
        return interval(2 * tot - rem, 2 * tot + rem)

    ln_m = _atanh_series((q - 1) / (q + 1))
    if k == 0:
        return ln_m
    ln2 = _atanh_series(Q(1, 3))
    return add(ln_m, mul((k * S, k * S), ln2))


def log_iv(a: Interval) -> Interval:
    """Monotone directed-rounding enclosure of ``ln([a0, a1])`` for ``a0 > 0``."""
    if a[0] <= 0:
        raise ArithmeticError("log of non-positive interval")
    lo_iv = _log_point(a[0])
    hi_iv = _log_point(a[1])
    return (lo_iv[0], hi_iv[1])
