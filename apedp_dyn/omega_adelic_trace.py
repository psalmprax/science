"""Audit-only exact low-width tensor contraction over cyclotomic residue rings.
A numerator counts signed eighth roots over closed computational paths.
Each of 2**(n+h) paths contributes at most one unit to any coefficient.
No floating point, probabilistic admission, or assumed prime roots.
"""

from collections.abc import Callable, Iterable, Sequence
from math import gcd
from typing import TypeAlias

from .omega_qdc_certificate import digest
from .omega_qdc_scalable import inverse, validate

Cyclotomic: TypeAlias = tuple[int, int, int, int]
Factor: TypeAlias = tuple[tuple[int, ...], tuple[Cyclotomic, ...]]

ONE: Cyclotomic = (1, 0, 0, 0)
ZERO: Cyclotomic = (0, 0, 0, 0)


def root(k: int) -> Cyclotomic:
    z = [0] * 4
    k %= 8
    z[k % 4] = 1 if k < 4 else -1
    return (z[0], z[1], z[2], z[3])


def mul(a: Cyclotomic, b: Cyclotomic, m: int) -> Cyclotomic:
    z = [0] * 4
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                k = i + j
                z[k % 4] += x * y if k < 4 else -x * y
    return (z[0] % m, z[1] % m, z[2] % m, z[3] % m)


def network(n: int, g: object) -> tuple[int, int, list[Factor]]:
    """Independent local tensor construction; supports native and CCX/CCZ."""
    g = validate(n, g)
    current = list(range(n))
    nextv = n
    f: list[Factor] = []
    gp = 0
    h = 0

    def factor(v: Iterable[int], fn: Callable[[list[int]], Cyclotomic]) -> None:
        scope = tuple(v)
        if len(set(scope)) != len(scope):
            raise ValueError("duplicate index")
        f.append((scope, tuple(fn([(j >> i) & 1 for i in range(len(scope))]) for j in range(1 << len(scope)))))

    for op, *q in g:
        if op.startswith("G"):
            gp += int(op[1])
            continue
        vs = [current[x] for x in q]
        if op == "SWAP":
            a, b = q
            current[a], current[b] = current[b], current[a]
            continue
        if op in ("H", "X", "Y", "CX", "CCX"):
            z = nextv
            nextv += 1
            if op == "H":
                h += 1
                factor([*vs, z], lambda a: root(4 * a[0] * a[1]))
            elif op == "Y":
                factor([*vs, z], lambda a: root(2 + 4 * a[0]) if a[0] != a[1] else ZERO)
            else:
                factor([*vs, z], lambda a: ONE if a[-1] == (a[-2] ^ (int(all(a[:-2])))) else ZERO)
            current[q[-1]] = z
        elif op in ("CZ", "CCZ"):
            factor(vs, lambda a: root(4 * int(all(a))))
        else:
            k = {"T": 1, "TDG": 7, "S": 2, "SDG": 6, "Z": 4}.get(op)
            if k is None and op.startswith("P"):
                k = int(op[1])
            if k is None:
                raise ValueError("unsupported gate")
            def phase(bits: list[int], exponent: int = k) -> Cyclotomic:
                return root(exponent * bits[0])

            factor(vs, phase)
    for i, v in enumerate(current):
        if i != v:
            factor([i, v], lambda a: ONE if a[0] == a[1] else ZERO)
    f.append(((), (root(gp),)))
    return nextv, h, f


def residues(bound: int) -> tuple[list[int], int]:
    # Pairwise coprime odd integers suffice even when composite: CRT uniqueness
    # applies in the free rank-four Z-module underlying the cyclotomic ring.
    p = (1 << 31) - 1
    prod = 1
    out: list[int] = []
    while prod <= bound:
        while any(gcd(p, q) != 1 for q in out):
            p -= 2
        out.append(p)
        prod *= p
        p -= 2
    return out, prod


def contract(count: int, factors: Sequence[Factor], order: Sequence[int], m: int, cap: int = 14, work_cap: int = 5_000_000) -> tuple[Cyclotomic, int, int]:
    if (
        len(order) != count
        or set(order) != set(range(count))
        or any(type(v) is not int for v in order)
    ):
        raise ValueError("elimination permutation")
    def reduce_value(value: Cyclotomic) -> Cyclotomic:
        return (value[0] % m, value[1] % m, value[2] % m, value[3] % m)

    f: list[Factor] = [(s, tuple(reduce_value(v) for v in tab)) for s, tab in factors]
    width = 0
    work = 0
    for v in order:
        touched = [(s, t) for s, t in f if v in s]
        f = [(s, t) for s, t in f if v not in s]
        union = sorted({v} | {x for s, t in touched for x in s})
        width = max(width, len(union))
        if len(union) > cap:
            raise ValueError("contraction width")
        work += (1 << len(union)) * max(1, len(touched))
        if work > work_cap:
            raise ValueError("contraction work")
        u = [x for x in union if x != v]
        ix = {x: i for i, x in enumerate(u)}
        t: list[Cyclotomic] = []
        maps = [(s, tab, [ix.get(x, -1) for x in s]) for s, tab in touched]
        for j in range(1 << len(u)):
            vals: list[Cyclotomic] = []
            for b in (0, 1):
                a = ONE
                for _s, tab, js in maps:
                    k = sum((b if x < 0 else (j >> x) & 1) << i for i, x in enumerate(js))
                    a = mul(a, tab[k], m)
                    if a == ZERO:
                        break
                vals.append(a)
            # There are exactly two Boolean branch values, each rank four.
            left, right = vals
            t.append(((left[0] + right[0]) % m, (left[1] + right[1]) % m, (left[2] + right[2]) % m, (left[3] + right[3]) % m))
        f.append((tuple(u), tuple(t)))
    a = ONE
    for s, tab in f:
        if s:
            raise ValueError("uncontracted")
        a = mul(a, tab[0], m)
    return a, width, work


def verify(n: int, a: object, b: object, order: Sequence[int], *, cap: int = 14, work_cap: int = 5_000_000) -> dict[str, object]:
    a = validate(n, a)
    b = validate(n, b)
    c, h, f = network(n, a + inverse(b))
    if (
        c > 4096
        or h > 1024
        or len(f) > 12000
        or type(cap) is not int
        or not 1 <= cap <= 16
        or type(work_cap) is not int
        or not 1 <= work_cap <= 20_000_000
    ):
        raise ValueError("certificate bounds")
    scale = 1 << (n + h // 2)
    want = (scale, 0, 0, 0) if h % 2 == 0 else (0, scale, 0, -scale)
    bound = (1 << (n + h)) + scale
    ms, prod = residues(bound)
    proof = []
    work = 0
    peak = 0
    for m in ms:
        z, w, k = contract(c, f, order, m, cap, work_cap - work)
        work += k
        peak = max(peak, w)
        if z != tuple(x % m for x in want):
            raise ValueError("mixed circuit residue mismatch")
        proof.append([m, list(z)])
    return {
        "method": "EXACT_CYCLOTOMIC_CRT_TRACE",
        "source_sha256": digest([n, a]),
        "candidate_sha256": digest([n, b]),
        "qubits": n,
        "variables": c,
        "hadamards": h,
        "difference_bound": bound,
        "modulus_product": prod,
        "residues": proof,
        "peak_factor_variables": peak,
        "work": work,
        "order": list(order),
    }
