"""Audit-only combinatorial lower bound for binary nonsingular 6x6x6 tensors.

Proof: a rank-r decomposition induces the linear binary code of the r left
linear-form evaluations. Nonsingularity makes its dimension 6 and minimum
distance >=6, since any nonzero left input must yield a rank-6 right map.
If r<=14, pad with zero coordinates to length 14. Distance >=7 is impossible
by disjoint radius-3 balls: 64*(1+14+91+364)>2**14. So a word of weight 6
exists. Puncture the six positions of that word. The only possible nonzero
kernel word is the weight-6 word itself, so the residual code has dimension 5.
For any nonzero residual y, the two preimages u,u+c are nonzero and their
weights sum to 6+2*wt(y). Hence wt(y)>=3. Its radius-1 balls would require
32*(1+8)>2**8, contradiction. Thus r>=15.
No implication that the full GF(2^24) tensor has optimal rank 99.
"""

from collections.abc import Iterable, Sequence
from functools import reduce
from math import comb
from operator import xor


def _rank(columns: Iterable[int]) -> int:
    pivots: dict[int, int] = {}
    for v in columns:
        while v:
            k = v.bit_length() - 1
            if k in pivots:
                v ^= pivots[k]
            else:
                pivots[k] = v
                break
    return len(pivots)


def verify_nonsingular_six(tensor: Sequence[Sequence[int]]) -> dict[str, str | int]:
    if (
        not isinstance(tensor, (list, tuple))
        or len(tensor) != 6
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != 6
            or any(type(v) is not int or not 0 <= v < 64 for v in row)
            for row in tensor
        )
    ):
        raise ValueError("invalid binary 6x6x6 tensor")
    for a in range(1, 64):
        columns = [reduce(xor, (tensor[i][j] for i in range(6) if a >> i & 1), 0) for j in range(6)]
        if _rank(columns) != 6:
            raise ValueError("tensor is not left-nonsingular")
    initial = 64 * sum(comb(14, i) for i in range(4))
    residual = 32 * sum(comb(8, i) for i in range(2))
    if not initial > 2**14 or not residual > 2**8:
        raise ArithmeticError("packing contradiction not established")
    return {
        "status": "NONSINGULAR_BINARY_TENSOR_RANK_LOWER_BOUND",
        "dimension": 6,
        "nonzero_left_maps_verified": 63,
        "rank_lower_bound": 15,
        "length_14_radius_3_required": initial,
        "length_14_capacity": 2**14,
        "residual_length_8_radius_1_required": residual,
        "residual_capacity": 2**8,
        "scope": "binary bilinear terms, not full GF24 rank or nonlinear Toffoli lower bound",
    }
