"""Independent symbolic certificate for sparse virtual-coordinate modules.
Use sets of frozenset variable labels, not the compiler's integer masks.
Check every source gate on the exact represented subspace, including phase
and the post-state virtual equation; guard and measurement semantics retained.
"""

from collections.abc import Mapping, Sequence
from itertools import product
from typing import TypeAlias, TypedDict

Monomial: TypeAlias = frozenset[int]
Polynomial: TypeAlias = frozenset[Monomial]
State: TypeAlias = dict[int, Polynomial]
RawGate: TypeAlias = tuple[str, Sequence[int], int | None, int | None]
Gate: TypeAlias = tuple[str, tuple[int, ...], int | None, int | None]


class VirtualCandidate(TypedDict):
    omitted: int
    width: int
    physical_to_original: Sequence[int]
    initial: Sequence[int]
    operations: Sequence[RawGate]
    trace: Sequence[tuple[int, Sequence[int] | None]]
    final: Sequence[int]


def xor(a: Polynomial, b: Polynomial) -> Polynomial:
    return a ^ b


ONE: Polynomial = frozenset((frozenset(),))
ZERO: Polynomial = frozenset()


def var(q: int) -> Polynomial:
    return frozenset((frozenset((q,)),))


def mul(a: Polynomial, b: Polynomial) -> Polynomial:
    if len(a) * len(b) > 16384:
        raise ValueError("verification work cap")
    r: set[Monomial] = set()
    for x, y in product(a, b):
        m = x | y
        if m in r:
            r.remove(m)
        else:
            r.add(m)
    return frozenset(r)


def poly(mask: Sequence[int]) -> Polynomial:
    return frozenset(frozenset(i for i in range(m.bit_length()) if m >> i & 1) for m in mask)


def evaluate(p: Polynomial, state: Mapping[int, Polynomial]) -> Polynomial:
    out = ZERO
    for m in p:
        v = ONE
        for q in m:
            v = mul(v, state.get(q, var(q)))
        out ^= v
    return out


def apply(g: RawGate, state: State, phase: Polynomial) -> Polynomial:
    op, qs, _, _ = g
    xs = [state.get(q, var(q)) for q in qs]
    if op in ("X", "CX", "CCX"):
        d = ONE
        for x in xs[:-1]:
            d = mul(d, x)
        state[qs[-1]] = xs[-1] ^ d
    elif op == "SWAP":
        state[qs[0]], state[qs[1]] = xs[1], xs[0]
    elif op == "CSWAP":
        d = mul(xs[0], xs[1] ^ xs[2])
        state[qs[1]] = xs[1] ^ d
        state[qs[2]] = xs[2] ^ d
    elif op in ("NEG", "Z", "CZ", "CCZ"):
        d = ONE
        for x in xs:
            d = mul(d, x)
        phase ^= d
    else:
        raise ValueError("nonmonomial gate")
    return phase


def verify_virtual(
    n: int, entry: Sequence[int], source: Sequence[RawGate], candidate: VirtualCandidate
) -> dict[str, int | str]:
    u = candidate["omitted"]
    if type(n) is not int or type(u) is not int or not 0 <= u < n:
        raise ValueError("width/omitted")
    phys = tuple(q for q in range(n) if q != u)
    if (
        candidate["width"] != n - 1
        or tuple(candidate["physical_to_original"]) != phys
        or sorted(entry) != candidate["initial"]
        or len(source) != len(candidate["trace"])
    ):
        raise ValueError("interface mismatch")

    def checked_poly(raw: Sequence[int]) -> Polynomial:
        if (
            len(raw) > 4096
            or len(set(raw)) != len(raw)
            or any(type(m) is not int or m < 0 or m.bit_length() > n or m.bit_count() > 6 for m in raw)
        ):
            raise ValueError("invalid polynomial")
        return poly(raw)

    arity = {
        "X": 1,
        "CX": 2,
        "CCX": 3,
        "SWAP": 2,
        "CSWAP": 3,
        "NEG": 0,
        "Z": 1,
        "CZ": 2,
        "CCZ": 3,
        "HMR": 1,
        "BIT_STORE0": 0,
        "BIT_STORE1": 0,
        "BIT_INVERT": 0,
        "PUSH_CONDITION": 0,
        "POP_CONDITION": 0,
    }

    def checked_gate(g: RawGate, width: int) -> Gate:
        o, qs, b, h = g
        if (
            o not in arity
            or len(qs) != arity[o]
            or len(set(qs)) != len(qs)
            or any(type(q) is not int or not 0 <= q < width for q in qs)
        ):
            raise ValueError("invalid gate")
        if (b is not None) != (o in ("HMR", "BIT_STORE0", "BIT_STORE1", "BIT_INVERT")) or any(
            type(v) is not int or v < 0 for v in (b, h) if v is not None
        ):
            raise ValueError("invalid classical operand")
        if (o == "PUSH_CONDITION" and h is None) or (o == "POP_CONDITION" and h is not None):
            raise ValueError("invalid condition")
        return (o, tuple(qs), b, h)

    p = checked_poly(entry)
    pos = depth = checks = 0
    ops = candidate["operations"]
    nonlinear_steps = 0

    def support(f: Polynomial) -> set[int]:
        return {q for m in f for q in m}

    if u in support(p):
        raise ValueError("cyclic relation")
    for g, record in zip(source, candidate["trace"], strict=False):
        g = checked_gate(g, n)
        op, qs, _bit, guard = g
        end, new = record
        if type(end) is not int or not pos <= end <= len(ops):
            raise ValueError("bad trace")
        pp = p if new is None else checked_poly(new)
        if u in support(pp):
            raise ValueError("cyclic exit")
        chunk = [
            (o, tuple(phys[x] for x in q), b, h)
            for o, q, b, h in (checked_gate(z, n - 1) for z in ops[pos:end])
        ]
        if op in (
            "HMR",
            "BIT_STORE0",
            "BIT_STORE1",
            "BIT_INVERT",
            "PUSH_CONDITION",
            "POP_CONDITION",
        ):
            if chunk != [g] or pp != p or (op == "HMR" and (u in qs or support(p) & set(qs))):
                raise ValueError("measurement/guard mismatch")
            depth += (op == "PUSH_CONDITION") - (op == "POP_CONDITION")
            if depth < 0:
                raise ValueError("guard underflow")
        else:
            if any(h != guard or b is not None for o, q, b, h in chunk):
                raise ValueError("rewritten guard")
            if (depth or guard is not None) and pp != p:
                raise ValueError("inactive branch mismatch")
            src = {u: p}
            dst: State = {}
            ps = apply(g, src, ZERO)
            pd = ZERO
            for z in chunk:
                pd = apply(z, dst, pd)
            if ps != pd:
                raise ValueError("phase mismatch")
            for q in (set(src) | set(dst)) - {u}:
                if src.get(q, var(q)) != dst.get(q, var(q)):
                    raise ValueError("value mismatch")
            if evaluate(pp, dst) != src.get(u, p):
                raise ValueError("virtual relation mismatch")
            if any(len(m) > 1 for m in pp):
                nonlinear_steps += 1
            checks += 1
        p = pp
        pos = end
    if depth or pos != len(ops) or checked_poly(candidate["final"]) != p:
        raise ValueError("incomplete certificate")
    return {
        "status": "EXACT_ON_ENTRY_RELATION",
        "source_steps": len(source),
        "symbolic_steps": checks,
        "nonlinear_relation_steps": nonlinear_steps,
        "physical_width": n - 1,
    }
