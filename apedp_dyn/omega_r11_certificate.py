"""Audit-only, independent of SCIENTIA-X/GTC proposers."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence

from .omega_discovery_roadmap_certificate import verify_css


def verify_chain(exponent: int, steps: Sequence[Sequence[int]]) -> dict[str, object]:
    if type(exponent) is not int or not 1 <= exponent <= 65535 or len(steps) > 64:
        raise ValueError("chain limits")
    values = [1]
    for pair in steps:
        if (
            not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(type(i) is not int or not 0 <= i < len(values) for i in pair)
        ):
            raise ValueError("invalid edge")
        v = values[pair[0]] + values[pair[1]]
        if not values[-1] < v <= exponent:
            raise ValueError("invalid exponent")
        values.append(v)
    if values[-1] != exponent:
        raise ValueError("wrong target")
    return {
        "status": "EXACT_ADDITION_CHAIN",
        "exponent": exponent,
        "multiplications": len(steps),
        "powers": values,
    }


def css_failure_polynomial(n: int, x: Sequence[int], z: Sequence[int]) -> dict[str, object]:
    """Exact minimum-weight iid X/Z decoding counts, not circuit-level noise."""
    info = verify_css(n, x, z)

    def span(rows: Iterable[int]) -> set[int]:
        out = {0}
        for v in rows:
            out |= {v ^ a for a in tuple(out)}
        return out

    def axis(checks: Sequence[int], stabilizers: Iterable[int]) -> list[int]:
        stab = span(stabilizers)
        leaders: dict[int, int] = {}
        syndromes = {}
        for error in range(1 << n):
            syn = sum(((error & c).bit_count() % 2) << j for j, c in enumerate(checks))
            syndromes[error] = syn
            leader = leaders.get(syn)
            if leader is None or (error.bit_count(), error) < (leader.bit_count(), leader):
                leaders[syn] = error
        failure: Counter[int] = Counter()
        for error, syn in syndromes.items():
            if (error ^ leaders[syn]) not in stab:
                failure[error.bit_count()] += 1
        return [failure[i] for i in range(n + 1)]

    return {
        **info,
        "x_failure_counts": axis(z, x),
        "z_failure_counts": axis(x, z),
        "patterns_per_axis": 1 << n,
    }


def failure_probability(counts: Sequence[int], p: float) -> float:
    n = len(counts) - 1
    if (
        n < 0
        or not 0 <= p <= 1
        or any(type(v) is not int or not 0 <= v <= math.comb(n, i) for i, v in enumerate(counts))
    ):
        raise ValueError("distribution")
    return sum(v * p**i * (1 - p) ** (n - i) for i, v in enumerate(counts))


def independent_loss(y: Sequence[float], pred: Sequence[float]) -> float:
    if len(y) != len(pred) or not len(y):
        raise ValueError("evaluation size")
    dif = [float(a) - float(b) for a, b in zip(y, pred, strict=False)]
    if not all(math.isfinite(x) for x in dif):
        raise ValueError("nonfinite prediction")
    loss = math.sqrt(math.fsum(x * x for x in dif) / len(dif))
    if not math.isfinite(loss):
        raise ValueError("nonfinite loss")
    return loss
