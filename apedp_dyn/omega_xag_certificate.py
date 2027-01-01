"""Independent truth-table network validation and nonlinear span bound."""

from collections.abc import Sequence
from typing import TypedDict


class XagCandidate(TypedDict):
    nodes: Sequence[Sequence[str | int]]
    outputs: Sequence[int]
    and_count: int


def affine_basis(n: int) -> list[int]:
    N = 1 << n
    return [(1 << N) - 1] + [sum(((x >> q) & 1) << x for x in range(N)) for q in range(n)]


def nonlinear_rank(n: int, tables: Sequence[int]) -> int:
    basis = affine_basis(n)
    rows: dict[int, int] = {}
    for t in tables:
        t0 = t & 1
        v = t ^ (basis[0] if t0 else 0)
        for i in range(n):
            if ((t >> (1 << i)) & 1) ^ t0:
                v ^= basis[i + 1]
        while v:
            h = v.bit_length() - 1
            if h in rows:
                v ^= rows[h]
            else:
                rows[h] = v
                break
    return len(rows)


def verify(n: int, tables: Sequence[int], c: XagCandidate) -> dict[str, int | str]:
    B = affine_basis(n)
    vals: list[int] = []
    for i, x in enumerate(c["nodes"]):
        op, *raw = x
        if not isinstance(op, str) or any(type(v) is not int for v in raw):
            raise ValueError("network gate")
        a = [v for v in raw if isinstance(v, int)]
        if op == "CONST" and len(a) == 1 and a[0] in (0, 1):
            v = B[0] if a[0] else 0
        elif op == "INPUT" and len(a) == 1 and 0 <= a[0] < n:
            v = B[a[0] + 1]
        elif op in ("XOR", "AND") and len(a) == 2 and all(0 <= j < i for j in a):
            v = vals[a[0]] ^ vals[a[1]] if op == "XOR" else vals[a[0]] & vals[a[1]]
        else:
            raise ValueError("network gate")
        vals.append(v)
    if [vals[i] for i in c["outputs"]] != list(tables):
        raise ValueError("lookup mismatch")
    k = sum(x[0] == "AND" for x in c["nodes"])
    lo = nonlinear_rank(n, tables)
    if k != c["and_count"] or k < lo:
        raise ValueError("AND budget")
    return {
        "status": "EXACT_VALUE_TABLE_NOT_PHASE_OR_REVERSIBLE_COST",
        "all_inputs": 1 << n,
        "and_count": k,
        "nonlinear_dimension_lower_bound": lo,
    }
