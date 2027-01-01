"""Independent finite Vandermonde and pattern-index checks.
No discovery-code imports. For general n, the determinant of [x_j^(i+1)]
is product(x_j)*product_{i<j}(x_j-x_i), nonzero at distinct nonzero x_j.
Thus <=2k error differences cannot have all first 2k syndromes zero.
"""

from collections.abc import Callable
from itertools import combinations, product
from math import comb


def multiplicative(a: int, b: int, p: int) -> int:
    z = 0
    for j in range(b.bit_length()):
        if b >> j & 1:
            z ^= a << j
    while z.bit_length() >= p.bit_length():
        z ^= p << (z.bit_length() - p.bit_length())
    return z


def small_syndromes() -> dict[str, str | int]:
    # GF(8), primitive x, 7 points, 4 consecutive syndromes, <=2 errors.
    p = 0b1011
    q = 8
    m = 7
    k = 2
    xs = [1]
    for _ in range(m - 1):
        xs.append(multiplicative(xs[-1], 2, p))
    if len(set(xs)) != m:
        raise ValueError("not primitive")
    seen = set()
    for w in range(k + 1):
        for positions in combinations(range(m), w):
            for values in product(range(1, q), repeat=w):
                result = [0] * 4
                for pos, value in zip(positions, values, strict=False):
                    z = value
                    for i in range(4):
                        z = multiplicative(z, xs[pos], p)
                        result[i] ^= z
                t = tuple(result)
                if t in seen:
                    raise ValueError("syndrome collision")
                seen.add(t)
    count = sum(comb(m, w) * (q - 1) ** w for w in range(k + 1))
    if len(seen) != count:
        raise ValueError("cardinality")
    return {
        "status": "EXHAUSTIVE_SMALL_FIELD_INJECTIVITY",
        "syndromes": count,
        "degree": 3,
        "max_weight": 2,
    }


def verify_index(
    m: int,
    q: int,
    k: int,
    encoder: Callable[[int, int, int, tuple[int, ...], tuple[int, ...]], int],
    decoder: Callable[[int, int, int, int], tuple[tuple[int, ...], tuple[int, ...]]],
) -> dict[str, str | int]:
    # Independent exhaustive enumeration; no dependence on combinadic formula.
    seen = set()
    for w in range(k + 1):
        for p in combinations(range(m), w):
            for v in product(range(1, q), repeat=w):
                x = encoder(m, q, k, p, v)
                if x in seen or decoder(m, q, k, x) != (p, v):
                    raise ValueError("not bijective")
                seen.add(x)
    if seen != set(range(len(seen))):
        raise ValueError("not contiguous")
    return {"status": "EXACT_SMALL_INDEX_BIJECTION", "patterns": len(seen)}
