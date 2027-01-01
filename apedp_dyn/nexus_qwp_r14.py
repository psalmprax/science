"""Audit-only exact replay for QWP classical deltas, XOR programs and probabilities."""

import hashlib
import json
from collections.abc import Sequence
from fractions import Fraction
from typing import TypeAlias, TypedDict


class JournalRecord(TypedDict):
    version: int
    previous: str
    changes: list[tuple[int, int, int, int]]
    head: str


class XorProgram(TypedDict):
    width: int
    ops: list[tuple[int, int]]
    outputs: list[int]


Ring: TypeAlias = tuple[int, ...]
Gate: TypeAlias = tuple[str, int] | tuple[str, int, int]


def verify_journal(
    registers: int, width: int, records: Sequence[JournalRecord], head: str
) -> list[int]:
    if (
        type(registers) is not int
        or type(width) is not int
        or not 1 <= registers <= 65536
        or not 1 <= width <= 8192
    ):
        raise ValueError("domain")

    def h(v: object) -> str:
        return hashlib.sha256(
            json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()

    state = [0] * registers
    previous = h(["qwp-delta-v1", registers, width])
    for version, r in enumerate(records, 1):
        if (
            set(r) != {"version", "previous", "changes", "head"}
            or r["version"] != version
            or r["previous"] != previous
        ):
            raise ValueError("lineage")
        if h({k: v for k, v in r.items() if k != "head"}) != r["head"]:
            raise ValueError("digest")
        seen: set[int] = set()
        for i, a, b, delta in r["changes"]:
            if (
                any(type(x) is not int for x in (i, a, b, delta))
                or not 0 <= i < registers
                or i in seen
                or state[i] != a
                or not 0 <= b < 1 << width
                or (a ^ delta) != b
            ):
                raise ValueError("invalid delta")
            state[i] = b
            seen.add(i)
        if not seen:
            raise ValueError("empty commit")
        previous = r["head"]
    if previous != head:
        raise ValueError("trusted head")
    return state


def verify_program(rows: Sequence[int], program: XorProgram) -> bool:
    width = program["width"]
    if (
        type(width) is not int
        or not 1 <= width <= 16384
        or any(type(r) is not int or not 0 <= r < 1 << width for r in rows)
    ):
        raise ValueError("matrix")
    regs = [1 << i for i in range(width)]
    for a, b in program["ops"]:
        if any(type(x) is not int or not 0 <= x < len(regs) for x in (a, b)):
            raise ValueError("address")
        regs.append(regs[a] ^ regs[b])
    outputs = program["outputs"]
    if any(type(v) is not int or not -1 <= v < len(regs) for v in outputs) or [
        regs[v] if v >= 0 else 0 for v in outputs
    ] != list(rows):
        raise ValueError("wrong linear map")
    return True


def exact_signed(locations: Sequence[Sequence[tuple[int, Fraction]]], n: int) -> list[Fraction]:
    """Independent Fraction convolution; deliberately bounded reference."""
    if type(n) is not int or not 0 <= n <= 10:
        raise ValueError("dimension")
    size = 1 << (n + 1)
    mass = [Fraction(0)] * size
    mass[0] = Fraction(1)
    for loc in locations:
        a = [(m, Fraction(p)) for m, p in loc]
        if (
            any(type(m) is not int or not 0 <= m < size or p < 0 for m, p in a)
            or sum(p for _, p in a) > 1
        ):
            raise ValueError("fault")
        a.append((0, Fraction(1) - sum((p for _, p in a), Fraction(0))))
        nxt = [Fraction(0)] * size
        for s, v in enumerate(mass):
            if v:
                for m, p in a:
                    nxt[s ^ m] += v * p
        mass = nxt
    if sum(mass) != 1:
        raise ValueError("mass")
    return [mass[i] - mass[i + (1 << n)] for i in range(1 << n)]


def exact_basis_probabilities(n: int, gates: Sequence[Gate]) -> list[tuple[Ring, int]]:
    """Small independent direct polynomial-ring amplitude reference.
    ω^4=-1, shared denominator 2**h. Return canonical probability pairs.
    """
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("dense reference budget")
    zero = (0, 0, 0, 0)
    a: list[Ring] = [zero] * (1 << n)
    a[0] = (1, 0, 0, 0)
    h = 0

    def mul(x: Sequence[int], y: Sequence[int]) -> Ring:
        out = [0] * 4
        for i, u in enumerate(x):
            for j, v in enumerate(y):
                out[(i + j) % 4] += (-1 if i + j >= 4 else 1) * u * v
        return tuple(out)

    def phase(v: Ring, k: int) -> Ring:
        p = [0] * 4
        p[k % 4] = (-1) ** (k // 4)
        return mul(v, p)

    for op, *qs in gates:
        if (
            op not in ("H", "T", "TDG", "S", "SDG", "X", "Z", "CX", "CZ")
            or len(qs) != (2 if op in ("CX", "CZ") else 1)
            or len(set(qs)) != len(qs)
            or any(type(q) is not int or not 0 <= q < n for q in qs)
        ):
            raise ValueError("gate")
        m = 1 << qs[0]
        if op == "H":
            h += 1
            for i in range(len(a)):
                if i & m:
                    continue
                u, v = a[i], a[i | m]
                a[i] = mul(tuple(x + y for x, y in zip(u, v, strict=True)), (0, 1, 0, -1))
                a[i | m] = mul(tuple(x - y for x, y in zip(u, v, strict=True)), (0, 1, 0, -1))
        elif op == "X":
            a = [a[i ^ m] for i in range(len(a))]
        elif op == "CX":
            a = [a[i ^ (1 << qs[1]) if i & m else i] for i in range(len(a))]
        elif op == "CZ":
            a = [phase(v, 4) if (i & m and i & (1 << qs[1])) else v for i, v in enumerate(a)]
        else:
            k = {"T": 1, "TDG": 7, "S": 2, "SDG": 6, "Z": 4}[op]
            a = [phase(v, k) if i & m else v for i, v in enumerate(a)]
    result = []
    for v in a:
        z = mul(v, (v[0], -v[3], -v[2], -v[1]))
        e = 2 * h
        while e and all(x % 2 == 0 for x in z):
            e -= 1
            z = tuple(x // 2 for x in z)
        result.append((z, e))
    return result
