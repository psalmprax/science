"""Exact algebraic certificates for support-subspace phase synthesis.

For n>=2t, the Vandermonde syndrome map is injective on weight <=t
(nonzero distinct evaluation points). On legal syndromes, membership in
a support subspace A_J is equivalent to support(e) subset J.
Summing phase parities over support sizes with coefficients c[k] works
iff sum_{k=w}^t c[k] binom(m-w,k-w) = 1 mod 2 for each 1<=w<=t.
The empty error has zero phase. This checker verifies the exact integer
combinatorial identity and elementary binary matrix elimination certificates.
The general Vandermonde lemma is documented mathematically, not asserted
as a machine-proved theorem over all fields.
"""

from collections.abc import Iterable, Sequence
from math import comb


def support_coefficients(m: int, t: int) -> list[int]:
    if not 1 <= t <= m:
        raise ValueError("bad support contract")
    c = [0] * (t + 1)
    for w in range(t, 0, -1):
        c[w] = 1 ^ (sum(c[k] * comb(m - w, k - w) for k in range(w + 1, t + 1)) & 1)
    return c


def verify_multiplicity(m: int, t: int, c: Sequence[int]) -> list[int]:
    if len(c) != t + 1 or c[0] != 0 or any(v not in (0, 1) for v in c):
        raise ValueError("bad coefficient certificate")
    rows = [sum(c[k] * comb(m - w, k - w) for k in range(w, t + 1)) for w in range(1, t + 1)]
    if not all(v & 1 for v in rows):
        raise ValueError("invalid phase multiplicity")
    return rows


def verify_elimination(columns: Iterable[int], width: int, ops: Iterable[tuple[str, int, int]]) -> bool:
    """Checker applies emitted row operations to supplied columns (bit vectors)."""
    vals = list(columns)
    for op, a, b in ops:
        if not (0 <= a < width and 0 <= b < width and a != b):
            raise ValueError("invalid row operation")
        if op == "CX":
            vals = [v ^ (((v >> a) & 1) << b) for v in vals]
        elif op == "SWAP":
            vals = [v ^ (((v >> a ^ v >> b) & 1) * ((1 << a) | (1 << b))) for v in vals]
        else:
            raise ValueError("invalid operation")
    if vals != [1 << i for i in range(len(vals))]:
        raise ValueError("matrix certificate failure")
    return True
