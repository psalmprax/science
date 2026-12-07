"""APEDP native code-capacity reference for blind QEC discovery tournaments.

This module wraps the repository's existing Steane CSS code and computes exact
maximum-likelihood code-capacity failure for independent X/Z component noise.
It is an A/B reference implementation, not a new code or a circuit-level
threshold result. Syndrome extraction is ideal.
"""
from __future__ import annotations

from itertools import combinations
from typing import Sequence

from apedp_dyn.vqc.fault_tolerant_prep import steane


def _rref(rows: Sequence[int], n: int) -> tuple[int, ...]:
    work = [int(x) for x in rows if int(x)]
    rank = 0
    for col in range(n - 1, -1, -1):
        pivot = next((i for i in range(rank, len(work)) if (work[i] >> col) & 1), None)
        if pivot is None:
            continue
        work[rank], work[pivot] = work[pivot], work[rank]
        row = work[rank]
        for i in range(len(work)):
            if i != rank and ((work[i] >> col) & 1):
                work[i] ^= row
        rank += 1
        if rank == len(work):
            break
    return tuple(work[:rank])


def _reduce(value: int, basis: Sequence[int]) -> int:
    out = int(value)
    for row in basis:
        pivot = row.bit_length() - 1
        if (out >> pivot) & 1:
            out ^= row
    return out


def _parity(value: int) -> int:
    return value.bit_count() & 1


def _distance(n: int, stabilizers: Sequence[int], opposite_checks: Sequence[int]) -> int:
    for weight in range(1, n + 1):
        for support in combinations(range(n), weight):
            error = sum(1 << q for q in support)
            if _reduce(error, stabilizers) == 0:
                continue
            if all(_parity(error & check) == 0 for check in opposite_checks):
                return weight
    raise ArithmeticError("no nontrivial logical operator found")


def _exact_css_axis_failure(n: int, stabilizers: Sequence[int],
                            syndrome_checks: Sequence[int], p: float) -> float:
    # Each syndrome is partitioned into stabilizer cosets. Sum the full
    # probability mass of each coset, then take the MAP coset independently.
    grouped: dict[tuple[int, int], float] = {}
    for error in range(1 << n):
        syndrome = sum(_parity(error & check) << i for i, check in enumerate(syndrome_checks))
        logical_class = _reduce(error, stabilizers)
        weight = error.bit_count()
        probability = (p ** weight) * ((1.0 - p) ** (n - weight))
        key = (syndrome, logical_class)
        grouped[key] = grouped.get(key, 0.0) + probability
    totals: dict[int, float] = {}
    maxima: dict[int, float] = {}
    for (syndrome, _logical_class), probability in grouped.items():
        totals[syndrome] = totals.get(syndrome, 0.0) + probability
        maxima[syndrome] = max(maxima.get(syndrome, 0.0), probability)
    return sum(totals[s] - maxima[s] for s in totals)


def steane_code_capacity(p_x: float, p_z: float, *, logical_blocks: int = 1) -> dict:
    """Exact ML code-capacity rate for one or more independent Steane blocks."""
    for name, value in (("p_x", p_x), ("p_z", p_z)):
        if not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 0.5:
            raise ValueError(f"{name} must be in [0, 0.5]")
    if isinstance(logical_blocks, bool) or not isinstance(logical_blocks, int) or logical_blocks < 1:
        raise ValueError("logical_blocks must be a positive integer")

    code = steane()
    hx, hz = tuple(code.hx), tuple(code.hz)
    n = int(code.n)
    rank_x, rank_z = len(_rref(hx, n)), len(_rref(hz, n))
    k = n - rank_x - rank_z
    if k != 1 or any(_parity(x & z) for x in hx for z in hz):
        raise ArithmeticError("the APEDP Steane reference failed its CSS invariants")

    p_lx = _exact_css_axis_failure(n, _rref(hx, n), hz, float(p_x))
    p_lz = _exact_css_axis_failure(n, _rref(hz, n), hx, float(p_z))
    p_one = 1.0 - (1.0 - p_lx) * (1.0 - p_lz)
    p_total = 1.0 - (1.0 - p_one) ** logical_blocks
    return {
        "system": "APEDP",
        "code": "Steane CSS [[7,1,3]]",
        "n_physical": n * logical_blocks,
        "k_logical": k * logical_blocks,
        "d_x": _distance(n, _rref(hx, n), hz),
        "d_z": _distance(n, _rref(hz, n), hx),
        "logical_blocks": logical_blocks,
        "p_x": float(p_x),
        "p_z": float(p_z),
        "p_logical_x_per_block": p_lx,
        "p_logical_z_per_block": p_lz,
        "p_logical_per_block": p_one,
        "p_logical_total": p_total,
        "decoder": "exact_maximum_likelihood_code_capacity",
        "measurement_noise": "none_perfect_syndrome",
        "scope": "APEDP native Steane reference; data-only independent X/Z components; perfect syndrome",
    }


__all__ = ["steane_code_capacity"]
