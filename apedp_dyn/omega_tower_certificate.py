"""Independent finite-field tensor and inverse circuit proofs.
All 2^d inputs represented as bitsets. HMR outcome symbols remain independent
and phase is an exact GF(2)-linear combination of them. No compiler import.
"""

from collections.abc import Sequence
from typing import TypedDict

from .omega_virtual_certificate import RawGate


class _InverseRecipe(TypedDict):
    degree: int
    width: int
    classical_bits: int
    compute: Sequence[RawGate]
    uncompute: Sequence[RawGate]
    costed: int


class InverseRecipe(_InverseRecipe, total=False):
    kind: str


MOD = {2: 7, 3: 11, 6: 67, 12: 4179}


def product(a: int, b: int, d: int) -> int:
    z = 0
    for i in range(d):
        if (b >> i) & 1:
            z ^= a << i
    while z.bit_length() > d:
        z ^= MOD[d] << (z.bit_length() - d - 1)
    return z


def inverse(a: int, d: int) -> int:
    if not a:
        return 0
    u, v = a, MOD[d]
    g, h = 1, 0
    while u != 1:
        if not u:
            raise ValueError("reducible")
        j = u.bit_length() - v.bit_length()
        if j < 0:
            u, v = v, u
            g, h = h, g
            j = -j
        u ^= v << j
        g ^= h << j
    while g.bit_length() > d:
        g ^= MOD[d] << (g.bit_length() - d - 1)
    return g


def verify_tensor(d: int, terms: Sequence[Sequence[int]]) -> dict[str, str | int]:
    if d not in MOD or any(not 0 < x < 1 << d for t in terms for x in t):
        raise ValueError("tensor bounds")
    for i in range(d):
        for j in range(d):
            z = 0
            for a, b, c in terms:
                if a >> i & 1 and b >> j & 1:
                    z ^= c
            if z != product(1 << i, 1 << j, d):
                raise ValueError("basis pair mismatch")
    # Nonzero left multiplication has full linear rank, so left-factor
    # evaluations form a binary linear code of dimension d and distance >=d.
    # Griesmer bound for this code is a lower bound, not an optimality claim.
    lo = sum((d + (1 << i) - 1) // (1 << i) for i in range(d))
    return {
        "status": "EXACT_BILINEAR_TENSOR",
        "basis_pairs": d * d,
        "rank_upper": len(terms),
        "rank_lower_griesmer": lo,
    }


def verify_inverse(recipe: InverseRecipe) -> dict[str, str | int]:
    d = recipe["degree"]
    w = recipe["width"]
    division = recipe.get("kind") == "division"
    ni = d * (2 if division else 1)
    N = 1 << ni
    if d not in (3, 6, 12) or w < ni + d:
        raise ValueError("dimensions")

    def column(j: int, k: int) -> int:
        # Exact byte pattern avoids building large integers bit by bit.
        n = 1 << k
        if n < 8:
            return sum(((a >> j) & 1) << a for a in range(n))
        if j < 3:
            return int.from_bytes(bytes((0xAA, 0xCC, 0xF0)[j : j + 1]) * (n // 8), "little")
        block = 1 << (j - 3)
        return int.from_bytes((b"\0" * block + b"\xff" * block) * (n // (16 * block)), "little")

    x = [column(j, ni) for j in range(ni)]
    invs = [inverse(a, d) for a in range(1 << d)]
    if not division:
        target = [sum(((a >> j) & 1) << i for i, a in enumerate(invs)) for j in range(d)]
    else:
        # For each denominator, quotient is linear in numerator; build the
        # truth-table rows independently from polynomial-basis products.
        cols = [column(j, d) for j in range(d)]
        blocks = [bytearray() for _ in range(d)]
        for invd in invs:
            v = [0] * d
            for i, c in enumerate(cols):
                a = product(invd, 1 << i, d)
                for j in range(d):
                    if a >> j & 1:
                        v[j] ^= c
            for j in range(d):
                blocks[j].extend(v[j].to_bytes((1 << d) // 8, "little"))
        target = [int.from_bytes(b, "little") for b in blocks]
    q = x + [0] * (w - ni)
    bits: dict[int, frozenset[int]] = {}
    coeff: dict[int, int] = {}
    outcomes: set[int] = set()
    cost = 0

    def run(ops: Sequence[RawGate]) -> None:
        nonlocal cost
        for o, qq, b, h in ops:
            if len(set(qq)) != len(qq) or any(type(i) is not int or not 0 <= i < w for i in qq):
                raise ValueError("operand bounds")
            if o == "CX" and len(qq) == 2 and b is None and h is None:
                q[qq[1]] ^= q[qq[0]]
            elif o == "CCX" and len(qq) == 3 and b is None and h is None:
                q[qq[2]] ^= q[qq[0]] & q[qq[1]]
                cost += 1
            elif o == "SWAP" and len(qq) == 2 and b is None and h is None:
                q[qq[0]], q[qq[1]] = q[qq[1]], q[qq[0]]
            elif (
                o == "HMR"
                and len(qq) == 1
                and h is None
                and type(b) is int
                and 0 <= b < recipe["classical_bits"]
            ):
                r = len(outcomes)
                outcomes.add(r)
                bits[b] = frozenset((r,))
                coeff[r] = q[qq[0]]
                q[qq[0]] = 0
            elif (
                o == "BIT_STORE0"
                and not qq
                and h is None
                and type(b) is int
                and 0 <= b < recipe["classical_bits"]
            ):
                bits[b] = frozenset()
            elif (
                o == "BIT_INVERT"
                and not qq
                and b is not None
                and h is not None
                and b in bits
                and h in bits
            ):
                bits[b] ^= bits[h]
            elif (
                o in ("Z", "CZ")
                and len(qq) == (1 if o == "Z" else 2)
                and b is None
                and h is not None
                and h in bits
            ):
                val = q[qq[0]] if o == "Z" else q[qq[0]] & q[qq[1]]
                for r in bits[h]:
                    coeff[r] ^= val
            else:
                raise ValueError("unsupported gate or unsourced measurement correction")

    run(recipe["compute"])
    if q[:ni] != x or q[ni : ni + d] != target or outcomes:
        raise ValueError("incorrect inverse computation")
    prefix_cost = cost
    run(recipe["uncompute"])
    if q != x + [0] * (w - ni) or any(coeff.values()):
        raise ValueError("restoration or HMR phase mismatch")
    if cost != recipe["costed"]:
        raise ValueError("cost mismatch")
    return {
        "status": "EXACT_ALL_INPUTS_AND_ALL_HMR_OUTCOMES",
        "degree": d,
        "kind": "division" if division else "inverse",
        "inputs": N,
        "width": w,
        "compute_costed": prefix_cost,
        "cleanup_costed": cost - prefix_cost,
        "hmr_outcomes": len(outcomes),
        "zero_inverse": 0,
        "ops": len(recipe["compute"]) + len(recipe["uncompute"]),
    }
