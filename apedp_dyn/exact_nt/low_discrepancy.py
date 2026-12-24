"""Number-theoretic low-discrepancy lattices and quasi-Monte Carlo sequences.

Status: experimental

Provides Korobov rank-1 lattice rules, Kronecker / Weyl irrational-rotation
sequences (generalized golden ratio ``R_d``), and prime-base Halton sequences,
plus an exact 2D anchored-box star discrepancy calculator ``star_discrepancy_2d``.
Designed for opt-in space-filling active probing (``ActiveProbeBridge``) and
continuous parameter-space coverage without replacing default random samplers.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

_SMALL_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
    59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
)


def _generalized_golden_ratio(dim: int) -> float:
    """Unique positive root ``phi_d`` of ``x^(d + 1) = x + 1`` (Newton's method)."""
    x = 1.5
    for _ in range(40):
        xp = x**dim
        f = x * xp - x - 1.0
        df = (dim + 1) * xp - 1.0
        x -= f / df
    return x


def kronecker_sequence(
    n: int,
    dim: int,
    *,
    shift: float | Sequence[float] = 0.5,
    offset: int = 1,
) -> list[tuple[float, ...]]:
    """Generate ``n`` points in ``[0, 1)^dim`` via the Roberts ``R_d`` Kronecker Weyl sequence.

    Uses irrational step vector ``alpha_j = 1 / phi_d^(j + 1)`` where ``phi_d``
    is the generalized golden ratio (``phi_1 = 1.618...``, ``phi_2 = 1.3247...``).
    Extensible to any ``n`` with near-optimal ``O(N^-1 (log N)^d)`` discrepancy.
    """
    if n < 0 or dim < 1:
        raise ValueError("n must be >= 0 and dim >= 1")
    if isinstance(shift, (int, float)):
        shifts = [float(shift) % 1.0] * dim
    else:
        if len(shift) != dim:
            raise ValueError("shift length must match dim")
        shifts = [float(s) % 1.0 for s in shift]
    phi = _generalized_golden_ratio(dim)
    alphas = [1.0 / (phi ** (j + 1)) for j in range(dim)]
    pts: list[tuple[float, ...]] = []
    for k in range(offset, offset + n):
        pts.append(tuple((shifts[j] + k * alphas[j]) % 1.0 for j in range(dim)))
    return pts


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _korobov_p2_criterion(n: int, dim: int, a: int) -> float:
    """Exact spectral P_2 discrepancy criterion for rank-1 Korobov lattice ``g = (1, a, a^2, ...)``."""
    g = [pow(a, j, n) for j in range(dim)]
    total = 0.0
    for k in range(n):
        prod = 1.0
        for j in range(dim):
            u = ((k * g[j]) % n) / float(n)
            # Second Bernoulli polynomial B_2(u) = u^2 - u + 1/6.
            b2 = u * u - u + (1.0 / 6.0)
            prod *= 1.0 + (2.0 * math.pi * math.pi) * b2
        total += prod
    return total / float(n) - 1.0


def korobov_lattice(
    n: int,
    dim: int,
    *,
    generator: int | None = None,
    shift: Sequence[float] | None = None,
) -> tuple[list[tuple[float, ...]], int]:
    """Construct a rank-1 Korobov lattice rule of ``n`` points in ``[0, 1)^dim``.

    If ``generator`` is omitted, searches coprime multipliers ``a`` (capped for
    large ``n``) minimizing the exact spectral ``P_2`` criterion, returning
    ``(points, chosen_generator)``.
    """
    if n < 2 or dim < 1:
        raise ValueError("n must be >= 2 and dim >= 1")
    if shift is not None and len(shift) != dim:
        raise ValueError("shift length must match dim")
    shifts = [0.5 / n] * dim if shift is None else [float(s) % 1.0 for s in shift]

    if generator is None:
        cands = [a for a in range(1, n) if math.gcd(a, n) == 1]
        if len(cands) > 96:
            # Deterministic evenly-spaced scan over coprime generators.
            step = max(1, len(cands) // 96)
            cands = cands[::step][:96]
        best_a = min(cands, key=lambda a: _korobov_p2_criterion(n, dim, a))
    else:
        if math.gcd(generator, n) != 1:
            raise ValueError("Korobov generator must be coprime to n")
        best_a = generator % n

    g = [pow(best_a, j, n) for j in range(dim)]
    pts: list[tuple[float, ...]] = []
    for k in range(n):
        pts.append(tuple((((k * g[j]) % n) / float(n) + shifts[j]) % 1.0 for j in range(dim)))
    return pts, best_a


def halton_sequence(n: int, dim: int, *, offset: int = 1) -> list[tuple[float, ...]]:
    """Generate ``n`` points in ``[0, 1)^dim`` via prime-base van der Corput radical inverse."""
    if n < 0 or dim < 1 or dim > len(_SMALL_PRIMES):
        raise ValueError(f"dim must be in [1, {len(_SMALL_PRIMES)}], n >= 0")

    def _vdc(index: int, base: int) -> float:
        f = 1.0
        r = 0.0
        i = index
        while i > 0:
            f /= float(base)
            r += f * (i % base)
            i //= base
        return r

    return [tuple(_vdc(k, _SMALL_PRIMES[j]) for j in range(dim)) for k in range(offset, offset + n)]


def star_discrepancy_2d(points: Sequence[Sequence[float]]) -> float:
    """Compute exact 2D anchored-box star discrepancy ``D_N^*`` in ``O(N^2)``."""
    n = len(points)
    if n == 0:
        return 1.0
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in zip(xs, ys, strict=True)):
        raise ValueError("points must lie in [0, 1]^2")

    u_grid = sorted({*xs, 1.0})
    v_grid = sorted({*ys, 1.0})
    inv_n = 1.0 / float(n)
    worst = 0.0
    for u in u_grid:
        for v in v_grid:
            closed = 0
            open_cnt = 0
            for x, y in zip(xs, ys, strict=True):
                if x <= u and y <= v:
                    closed += 1
                    if x < u and y < v:
                        open_cnt += 1
            vol = u * v
            d_hi = abs(closed * inv_n - vol)
            d_lo = abs(open_cnt * inv_n - vol)
            if d_hi > worst:
                worst = d_hi
            if d_lo > worst:
                worst = d_lo
    return worst
