"""Independent checker for dynamic multi-coordinate Boolean charts.

Uses set-valued polynomials and the independent signed-gate semantics, not
the compiler's masks, pivot solver, gate emitter or substitution routine.
A chart transition must preserve the complete logical state in both
representations, including phase. No trust in compiler cost claims.
"""

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import TypeAlias, TypedDict

from .omega_virtual_certificate import ZERO, Gate, Polynomial, RawGate, State, apply, evaluate, var

ARITY = {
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
COSTED = {"CCX", "CCZ", "CSWAP"}
CLASSICAL = {"BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "PUSH_CONDITION", "POP_CONDITION"}


Chart: TypeAlias = tuple[tuple[int, ...], dict[int, Polynomial], dict[int, int]]
RawRelation: TypeAlias = tuple[int, Sequence[int]]


class RawChart(TypedDict):
    slots: Sequence[int]
    relations: Sequence[RawRelation]


class _ChartCounts(TypedDict):
    source_costed: int
    emitted_costed: int
    entry_decode_costed: int | None
    exit_decode_costed: int | None
    pivots: int
    nonlinear_steps: int


class _ChartRequired(_ChartCounts):
    width: int
    source_steps: int
    complete: bool
    initial: RawChart
    final: RawChart
    operations: Sequence[RawGate]
    trace: Sequence[tuple[str, int, int, RawChart | None]]
    cuts: Sequence[tuple[int, int, RawChart]]


class ChartCandidate(_ChartRequired, total=False):
    random_base: int | None
    reservoir: Sequence[Sequence[int | None]]


def gate(g: RawGate, n: int) -> Gate:
    o, q, b, h = g
    if (
        o not in ARITY
        or len(q) != ARITY[o]
        or len(set(q)) != len(q)
        or any(type(v) is not int or not 0 <= v < n for v in q)
    ):
        raise ValueError("gate")
    if (b is not None) != (o in {"HMR", "BIT_STORE0", "BIT_STORE1", "BIT_INVERT"}) or any(
        type(v) is not int or v < 0 for v in (b, h) if v is not None
    ):
        raise ValueError("classical operand")
    if (o == "PUSH_CONDITION" and h is None) or (o == "POP_CONDITION" and h is not None):
        raise ValueError("condition")
    return o, tuple(q), b, h


def poly(raw: Sequence[int], n: int) -> Polynomial:
    if (
        len(raw) > 1024
        or len(set(raw)) != len(raw)
        or any(type(m) is not int or m < 0 or m.bit_length() > n or m.bit_count() > 6 for m in raw)
    ):
        raise ValueError("polynomial")

    # Convert integer masks into independent sets without iterating all n.
    def terms(m: int) -> frozenset[int]:
        out: set[int] = set()
        while m:
            low = m & -m
            out.add(low.bit_length() - 1)
            m -= low
        return frozenset(out)

    return frozenset(terms(m) for m in raw)


def chart(raw: RawChart, n: int, width: int) -> Chart:
    slots = tuple(raw["slots"])
    rr = raw["relations"]
    if len(slots) != width or len(set(slots)) != len(slots) or len(rr) != n - width:
        raise ValueError("slot count")
    if any(type(q) is not int or not 0 <= q < n for q in chain(slots, (q for q, _ in rr))):
        raise ValueError("logical label")
    p = {q: poly(a, n) for q, a in rr}
    if len(p) != len(rr) or set(slots) & set(p) or set(slots) | set(p) != set(range(n)):
        raise ValueError("chart partition")
    if any(set(m) & set(p) for f in p.values() for m in f):
        raise ValueError("cyclic relation")
    return slots, p, {q: i for i, q in enumerate(slots)}


def decode_cost(c: Chart) -> int | None:
    p = c[1]
    if any(len(m) > 2 for f in p.values() for m in f):
        return None
    return sum(len(m) == 2 for f in p.values() for m in f)


def check_affine_entry(n: int, rows: Sequence[int], entry: Mapping[int, Sequence[int]]) -> int:
    """Independently prove graph equations belong to supplied affine span.
    This checks the implication from the supplied source equations, not the
    reachability proof for those equations (external to this certificate).
    """
    basis: dict[int, set[int]] = {}
    for raw in rows:
        if type(raw) is not int or raw < 0 or raw.bit_length() > n + 1:
            raise ValueError("row")
        row = {i for i in range(n + 1) if raw >> i & 1}
        while row:
            p = max(row)
            if p not in basis:
                basis[p] = row
                break
            row ^= basis[p]
    # Contradiction 1=0 must not turn certificates into vacuous passes.
    if n in basis:
        rest = set(basis[n]) ^ {n}
        while rest and max(rest) in basis:
            rest ^= basis[max(rest)]
        if not rest:
            raise ValueError("inconsistent equations")
    for q, masks in entry.items():
        row = {q}
        for m in masks:
            if m == 0:
                v = n
            elif m > 0 and m.bit_count() == 1:
                v = m.bit_length() - 1
            else:
                raise ValueError("nonaffine entry")
            row.symmetric_difference_update((v,))
        while row and max(row) in basis:
            row ^= basis[max(row)]
        if row:
            raise ValueError("entry not implied")
    return len(entry)


def verify_chart(
    n: int,
    initial: Mapping[int, Sequence[int]],
    source: Sequence[RawGate],
    candidate: ChartCandidate,
    *,
    slots: Sequence[int] | None = None,
    boundaries: Sequence[int] = (),
) -> dict[str, int | str | bool | None]:
    width = candidate["width"]
    k = candidate["source_steps"]
    if (
        type(n) is not int
        or type(width) is not int
        or not 0 < width < n
        or type(k) is not int
        or not 0 <= k <= len(source)
    ):
        raise ValueError("dimensions")
    if type(candidate["complete"]) is not bool or (candidate["complete"] and k != len(source)):
        raise ValueError("completeness")
    start = chart(candidate["initial"], n, width)
    expected = chart(
        {
            "slots": list(slots)
            if slots is not None
            else [q for q in range(n) if q not in initial],
            "relations": [(q, p) for q, p in initial.items()],
        },
        n,
        width,
    )
    if start != expected:
        raise ValueError("entry mismatch")
    random_base = candidate.get("random_base")
    if random_base is not None:
        if (
            type(random_base) is not int
            or random_base < 0
            or any(v is not None and v >= random_base for g in source for v in g[2:])
        ):
            raise ValueError("random reservoir collision")
    c = start
    pos = idx = depth = pivots = nonlinear = 0
    ops = candidate["operations"]
    cuts: list[tuple[int, int, Chart]] = []
    reservoir: list[list[int | None]] = []
    wanted = set(boundaries)
    if 0 in wanted:
        cuts.append((0, 0, start))

    def expr(c: Chart, q: int) -> Polynomial:
        _s, p, loc = c
        if q in loc:
            return var(loc[q])
        return evaluate(p[q], {v: var(loc[v]) for m in p[q] for v in m})

    for kind, i, end, new in candidate["trace"]:
        if type(i) is not int or i != idx or type(end) is not int or not pos <= end <= len(ops) or idx >= k:
            raise ValueError("trace boundary")
        nc = c if new is None else chart(new, n, width)
        chunk = [gate(g, width) for g in ops[pos:end]]
        g: Gate | None
        if kind == "pivot":
            if (
                depth
                or new is None
                or any(
                    o in CLASSICAL or o == "HMR" or b is not None or h is not None
                    for o, q, b, h in chunk
                )
            ):
                raise ValueError("unsafe pivot")
            g = None
            pivots += 1
        elif kind == "gate":
            g = gate(source[idx], n)
        else:
            raise ValueError("trace kind")
        if g is not None and g[0] in CLASSICAL | {"HMR"}:
            o, q, b, h = g
            if o == "HMR" and q[0] in c[1]:
                if random_base is None or depth or h is not None:
                    raise ValueError("virtual measurement without independent randomness")
                u = q[0]
                rb = random_base + idx
                if nc[0] != c[0] or nc[1] != {v: (ZERO if v == u else p) for v, p in c[1].items()}:
                    raise ValueError("virtual measurement reset")
                if chunk[:2] != [("BIT_STORE0", (), b, None), ("BIT_INVERT", (), b, rb)]:
                    raise ValueError("measurement outcome copy")
                phase = ZERO
                for z in chunk[2:]:
                    if z[0] not in ("NEG", "Z", "CZ", "CCZ") or z[2] is not None or z[3] != b:
                        raise ValueError("measurement phase gate")
                    phase = apply(z, {}, phase)
                if phase != expr(c, u):
                    raise ValueError("virtual measurement phase mismatch")
                reservoir.append([idx, rb, b])
            else:
                if c != nc or (
                    o == "HMR"
                    and (q[0] not in c[2] or any(q[0] in m for p in c[1].values() for m in p))
                ):
                    raise ValueError("unsafe measurement or classical transition")
                want = (o, tuple(c[2][v] for v in q), b, h)
                if chunk != [want]:
                    raise ValueError("classical/measurement mismatch")
                depth += (o == "PUSH_CONDITION") - (o == "POP_CONDITION")
                if depth < 0:
                    raise ValueError("condition underflow")
        else:
            ss: State = {}
            ds: State = {}
            ps = pd = ZERO
            if g is not None:
                o, q, b, h = g
                if (depth or h is not None) and nc != c:
                    raise ValueError("inactive branch mismatch")
                if any(z[2] is not None or z[3] != h for z in chunk):
                    raise ValueError("guard mismatch")
                ss = {v: expr(c, v) for v in q}
                ps = apply(g, ss, ZERO)
            for z in chunk:
                pd = apply(z, ds, pd)
            if ps != pd:
                raise ValueError("phase mismatch")
            # Compare only changed physical slots; all others are identically
            # named, unmodified variables in both representations.
            changed = set(ds)
            if c[0] != nc[0]:
                changed.update(
                    j for j, (a, b) in enumerate(zip(c[0], nc[0], strict=False)) if a != b
                )
            changed.update(nc[2][q] for q in ss if q in nc[2])
            for j in changed:
                logical = nc[0][j]
                if ds.get(j, var(j)) != ss.get(logical, expr(c, logical)):
                    raise ValueError("materialized value mismatch")
            for logical, p in nc[1].items():
                env = {v: ds.get(nc[2][v], var(nc[2][v])) for m in p for v in m}
                if evaluate(p, env) != ss.get(logical, expr(c, logical)):
                    raise ValueError("virtual value mismatch")
        c = nc
        pos = end
        if kind == "gate":
            idx += 1
            nonlinear += int(any(len(m) > 1 for p in c[1].values() for m in p))
            if idx in wanted and not depth:
                cuts.append((idx, pos, c))
    if idx != k or depth or pos != len(ops) or c != chart(candidate["final"], n, width):
        raise ValueError("incomplete proof")
    actual_cuts = [(i, j, chart(z, n, width)) for i, j, z in candidate["cuts"]]
    if actual_cuts != cuts:
        raise ValueError("checkpoint mismatch")
    if candidate.get("reservoir", []) != reservoir:
        raise ValueError("random reservoir manifest mismatch")
    counts: dict[str, int | None] = {
        "source_costed": sum(g[0] in COSTED for g in source[:k]),
        "emitted_costed": sum(g[0] in COSTED for g in ops),
        "entry_decode_costed": decode_cost(start),
        "exit_decode_costed": decode_cost(c),
        "pivots": pivots,
        "nonlinear_steps": nonlinear,
    }
    if any(key not in candidate or candidate.get(key) != v for key, v in counts.items()):
        raise ValueError("cost/accounting mismatch")
    return {
        "status": "EXACT_ON_ENTRY_CHART",
        "source_steps": k,
        "complete": candidate["complete"],
        "width": width,
        "checked_events": len(candidate["trace"]),
        "independent_random_outcomes": len(reservoir),
        **counts,
    }


def verify_chart_chain(
    n: int,
    initial: Mapping[int, Sequence[int]],
    regions: Sequence[Sequence[RawGate]],
    compiled: ChartCandidate,
    *,
    slots: Sequence[int] | None = None,
) -> dict[str, int | str | bool | None]:
    """Verify contiguous source regions without a boundary decode."""
    cuts = []
    src: list[RawGate] = []
    for r in regions:
        src.extend(r)
        cuts.append(len(src))
    return verify_chart(n, initial, src, compiled, slots=slots, boundaries=cuts)


def verify_decoder(
    n: int, relations: Mapping[int, Sequence[int]], ops: Sequence[RawGate]
) -> dict[str, int | str]:
    """Exact full-width reconstruction with omitted targets initially zero.
    All materialized values and signed phase must be preserved. The check
    uses independent set polynomials, with no reliance on chosen factors.
    """
    state = dict.fromkeys(relations, ZERO)
    phase = ZERO
    for raw in ops:
        g = gate(raw, n)
        if g[0] not in ("X", "CX", "CCX", "SWAP") or g[2] is not None or g[3] is not None:
            raise ValueError("decoder gate")
        phase = apply(g, state, phase)
    if phase:
        raise ValueError("decoder phase")
    for q in set(state) | set(relations):
        expected = poly(relations[q], n) if q in relations else var(q)
        if state.get(q, var(q)) != expected:
            raise ValueError("decoder value mismatch")
    cov = sum(g[0] in COSTED for g in ops)
    return {
        "status": "EXACT_ZERO_TARGET_RECONSTRUCTION",
        "width": n,
        "costed": cov,
        "gate_count": len(ops),
    }


def verify_monomial(
    n: int, source: Sequence[RawGate], candidate: Sequence[RawGate]
) -> dict[str, int | str]:
    """Exact signed polynomial equivalence on *arbitrary* input values.
    Only the declared unguarded monomial gate set is accepted. No sampled
    syndrome assumption or constraint is used; supports large shear blocks.
    """
    if not 1 <= n <= 1024 or len(source) + len(candidate) > 200000:
        raise ValueError("independent proof bound")

    def run(ops: Sequence[RawGate]) -> tuple[State, Polynomial]:
        s: State = {}
        p = ZERO
        for raw in ops:
            z = gate(raw, n)
            if z[0] in CLASSICAL | {"HMR"} or z[2] is not None or z[3] is not None:
                raise ValueError("not an unconditional monomial block")
            p = apply(z, s, p)
            if len(p) > 4096 or any(len(s[q]) > 4096 for q in z[1] if q in s):
                raise ValueError("independent polynomial cap")
        return s, p

    a, ap = run(source)
    b, bp = run(candidate)
    if ap != bp or any(a.get(q, var(q)) != b.get(q, var(q)) for q in set(a) | set(b)):
        raise ValueError("independent value/phase mismatch")
    return {
        "status": "EXACT_ARBITRARY_INPUT",
        "source_costed": sum(g[0] in COSTED for g in source),
        "candidate_costed": sum(g[0] in COSTED for g in candidate),
        "width": n,
        "gate_count": len(candidate),
    }
