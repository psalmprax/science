"""Independent QEC duel evaluator.

This module imports neither APEDP nor the Constructive QEC Universe. It
reconstructs the CSS contract from candidate parity-check masks, verifies
commutation/rank/logical dimension and distances, then computes exact
maximum-likelihood code-capacity logical failure by enumerating every error
pattern in each CSS sector.

The evaluator is intentionally independent of the two proposal engines.
Its model is independent site-dependent X and Z errors with perfect
syndrome information. It does not certify circuit-level fault tolerance.
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def gf2_rank(rows: Sequence[int], n: int) -> int:
    basis: dict[int, int] = {}
    limit = (1 << n) - 1
    for raw in rows:
        value = int(raw)
        if value <= 0 or value & ~limit:
            raise ValueError("invalid parity-check mask")
        while value:
            pivot = value.bit_length() - 1
            existing = basis.get(pivot)
            if existing is None:
                basis[pivot] = value
                break
            value ^= existing
    return len(basis)


def gf2_span(rows: Sequence[int]) -> set[int]:
    members = {0}
    for row in rows:
        members |= {word ^ int(row) for word in tuple(members)}
    return members


def _syndrome(error: int, checks: Sequence[int]) -> int:
    value = 0
    for index, check in enumerate(checks):
        value |= ((error & int(check)).bit_count() & 1) << index
    return value


def _distance(n: int, checks: Sequence[int], stabilizers: Sequence[int]) -> int:
    stabilizer_space = gf2_span(stabilizers)
    best = n + 1
    for error in range(1, 1 << n):
        if error.bit_count() >= best or error in stabilizer_space:
            continue
        if all((_syndrome(error, (check,)) & 1) == 0 for check in checks):
            best = error.bit_count()
    if best == n + 1:
        raise ValueError("logical operator not found; malformed CSS quotient")
    return best


def _sector_failure(
    n: int,
    checks: Sequence[int],
    stabilizers: Sequence[int],
    rates: Sequence[float],
) -> float:
    if len(rates) != n:
        raise ValueError("sector probability vector has the wrong length")
    if any(not math.isfinite(float(p)) or p < 0.0 or p >= 0.5 for p in rates):
        raise ValueError("error probabilities must be finite and in [0, 0.5)")
    stabilizer_space = gf2_span(stabilizers)
    representatives: dict[int, int] = {}
    probability_by_syndrome: dict[int, list[float]] = {}
    for error in range(1 << n):
        syndrome = _syndrome(error, checks)
        representative = representatives.get(syndrome)
        if representative is None:
            representatives[syndrome] = error
            logical_class = 0
        else:
            logical_class = 0 if (error ^ representative) in stabilizer_space else 1

        probability = 1.0
        for qubit, rate in enumerate(rates):
            probability *= float(rate) if ((error >> qubit) & 1) else (1.0 - float(rate))
        bucket = probability_by_syndrome.setdefault(syndrome, [0.0, 0.0])
        bucket[logical_class] += probability

    return sum(min(values[0], values[1]) for values in probability_by_syndrome.values())


def evaluate_candidate(
    candidate: dict,
    p_x_by_site: Sequence[float],
    p_z_by_site: Sequence[float],
) -> dict[str, float | int | bool]:
    """Independently verify and score a serialized CSS candidate."""
    n = int(candidate["n"])
    hx = tuple(int(row) for row in candidate["hx"])
    hz = tuple(int(row) for row in candidate["hz"])
    permutation = tuple(int(site) for site in candidate["code_to_site"])
    if n < 1 or n > 18:
        raise ValueError("independent exhaustive evaluator supports n <= 18")
    if len(permutation) != n or sorted(permutation) != list(range(n)):
        raise ValueError("code_to_site must be a complete permutation")
    if len(p_x_by_site) != n or len(p_z_by_site) != n:
        raise ValueError("noise profiles must match physical-qubit count")
    for x_check in hx:
        for z_check in hz:
            if (x_check & z_check).bit_count() & 1:
                raise ValueError("X and Z checks anticommute")
    rank_x = gf2_rank(hx, n)
    rank_z = gf2_rank(hz, n)
    k = n - rank_x - rank_z
    if k != 1:
        raise ValueError(f"expected k=1, got k={k}")

    x_stabilizers = gf2_span(hx)
    z_stabilizers = gf2_span(hz)
    dx = _distance(n, hz, x_stabilizers)
    dz = _distance(n, hx, z_stabilizers)
    px = [float(p_x_by_site[permutation[i]]) for i in range(n)]
    pz = [float(p_z_by_site[permutation[i]]) for i in range(n)]
    logical_x = _sector_failure(n, hz, hx, px)
    logical_z = _sector_failure(n, hx, hz, pz)
    total = logical_x + logical_z - logical_x * logical_z
    return {
        "valid_css": True,
        "n": n,
        "k": k,
        "distance_x": dx,
        "distance_z": dz,
        "logical_x_failure": logical_x,
        "logical_z_failure": logical_z,
        "logical_failure": total,
    }
