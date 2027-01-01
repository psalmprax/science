"""Independent finite linear and CSS factorization checks."""

from collections.abc import Sequence
from typing import TypedDict


class FactorStep(TypedDict, total=False):
    kind: str
    axis: int
    n: int
    mask: int


class Factors(TypedDict):
    n: int
    sx: list[int]
    sz: list[int]
    factors: list[FactorStep]


def verify_block(
    n: int,
    expected: Sequence[tuple[int, int]],
    actual: Sequence[tuple[int, int]],
    edges: Sequence[tuple[int, int]],
) -> bool:
    if not isinstance(n, int) or n < 1:
        raise ValueError("width")
    native = {tuple(sorted(e)) for e in edges}
    for a, b in expected:
        if a == b or min(a, b) < 0 or max(a, b) >= n:
            raise ValueError("invalid expected CNOT")
    for a, b in actual:
        if a == b or min(a, b) < 0 or max(a, b) >= n or tuple(sorted((a, b))) not in native:
            raise ValueError("non-native CNOT")

    def replay(ops: Sequence[tuple[int, int]], i: int) -> int:
        state = 1 << i
        for a, b in ops:
            if state >> a & 1:
                state ^= 1 << b
        return state

    for i in range(n):
        if replay(expected, i) != replay(actual, i):
            raise ValueError("linear equivalence")
    return True


def verify_factors(n: int, sx: Sequence[int], sz: Sequence[int], result: Factors) -> bool:
    def span(rows: Sequence[int]) -> set[int]:
        s = {0}
        for r in rows:
            s |= {a ^ r for a in s}
        return s

    if (
        type(n) is not int
        or n < 1
        or any(type(v) is not int or not 0 < v < 1 << n for v in (*sx, *sz))
        or any((a & b).bit_count() % 2 for a in sx for b in sz)
    ):
        raise ValueError("invalid CSS input")

    def drop(rows: set[int], n: int, idx: set[int], v: int) -> set[int]:
        return {
            sum((w >> i & 1) << j for j, i in enumerate(i for i in range(n) if i not in idx))
            for w in rows
            if not w & v
        }

    x, z = span(sx), span(sz)
    for step in result["factors"]:
        v = step["mask"]
        if type(v) is not int or not 0 < v < 1 << n or step["n"] != n:
            raise ValueError("factor width")
        idx = {i for i in range(n) if v >> i & 1}
        if step["kind"] == "single":
            if len(idx) != 1 or step["axis"] not in (0, 1) or v not in (x, z)[step["axis"]]:
                raise ValueError("single factor")
        elif step["kind"] == "bell":
            if len(idx) != 2 or v not in x or v not in z:
                raise ValueError("Bell factor")
        else:
            raise ValueError("factor kind")

        x, z = drop(x, n, idx, v), drop(z, n, idx, v)
        n -= len(idx)
    if (n, x, z) != (result["n"], span(result["sx"]), span(result["sz"])):
        raise ValueError("factor complement mismatch")
    return True
