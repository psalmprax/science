"""Audit-only exact local simulation relation for algebraically virtualized KMB wires.
Each step compares Boolean output expressions and signed phase over arbitrary
physical basis values; inverse candidate substitutions yield the next relation.
Clean starts are explicit premises (the trace scanner must establish them).
No proposer imports, numerical testing or private evidence.
"""

from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import TypeAlias, TypedDict

from .omega_qdc_certificate import digest
from .omega_qdc_measurement import Event, _validate_events

Polynomial: TypeAlias = set[int]
NormalizedEvent: TypeAlias = tuple[int, tuple[int, ...], int | None, int | None]


class VirtualStep(TypedDict):
    open: Sequence[int]
    close: Sequence[int]
    pre: Sequence[Event]
    body: Sequence[Event]


class VirtualProposal(TypedDict):
    steps: Sequence[VirtualStep]
    tail: Sequence[Event]
    ranges: Sequence[Sequence[int]]


class VirtualCertificate(TypedDict):
    status: str
    events: int
    candidate_events: int
    ranges: list[list[int]]
    source_sha256: str
    candidate_sha256: str
    clean_start_premises: int
    phase_preserved: bool
    output: list[NormalizedEvent]


def V(q: int) -> Polynomial:
    return {1 << q}


def product(a: AbstractSet[int], b: AbstractSet[int]) -> Polynomial:
    if len(a) * len(b) > 131072:
        raise ValueError("relation product bound")
    r: Polynomial = set()
    for x in a:
        for y in b:
            z = x | y
            if z in r:
                r.remove(z)
            else:
                r.add(z)
    if len(r) > 4096:
        raise ValueError("relation polynomial bound")
    return r


def prod(seq: Iterable[AbstractSet[int]]) -> Polynomial:
    p = {0}
    for x in seq:
        p = product(p, x)
    return p


def subst(p: AbstractSet[int], mapping: Mapping[int, Polynomial]) -> Polynomial:
    r: Polynomial = set()
    for m in p:
        z = {0}
        while m:
            bit = m & -m
            m ^= bit
            q = bit.bit_length() - 1
            z = product(z, mapping.get(q, {bit}))
        r ^= z
        if len(r) > 4096:
            raise ValueError("relation substitution bound")
    return r


def event(ev: Event) -> NormalizedEvent:
    return (ev[0], tuple(ev[1]), ev[2], ev[3])


def simulate(
    g: Iterable[Event],
    initial: Mapping[int, AbstractSet[int]],
    allowed: AbstractSet[int] | None = None,
) -> tuple[dict[int, Polynomial], Polynomial]:
    vals = {q: set(p) for q, p in initial.items()}
    phase: Polynomial = set()
    for o, qs, b, c in g:
        if b is not None or c is not None or o not in (16, 17, 32, 33, 48, 49):
            raise ValueError("not signed monomial relation gate")
        if allowed is not None and not set(qs) <= allowed:
            raise ValueError("relation scope")
        if o in (17, 33, 49):
            vals[qs[-1]] = vals.get(qs[-1], V(qs[-1])) ^ prod(vals.get(q, V(q)) for q in qs[:-1])
        else:
            phase ^= prod(vals.get(q, V(q)) for q in qs)
    return vals, phase


def verify_virtual(
    events: Sequence[Event],
    starts: Mapping[int, Sequence[int]],
    proposal: VirtualProposal,
    *,
    initial_depth: int = 0,
) -> VirtualCertificate:
    _validate_events(events)
    if type(initial_depth) is not int or not 0 <= initial_depth <= 64:
        raise ValueError("initial depth")
    if set(proposal) != {"steps", "tail", "ranges"} or len(proposal["steps"]) != len(events):
        raise ValueError("step coverage")
    active: dict[int, Polynomial] = {}
    opened: dict[int, int] = {}
    ranges: list[list[int]] = []
    out: list[NormalizedEvent] = []
    depth = initial_depth

    def close(qs: Sequence[int], pre: Sequence[Event], i: int) -> None:
        _validate_events(pre)
        normalized = [event(x) for x in pre]
        qs = list(qs)
        if len(set(qs)) != len(qs) or not set(qs) <= set(active):
            raise ValueError("close identity")
        if depth and (qs or normalized):
            raise ValueError("materialization under a guard")
        # Starting physical bits of active virtual wires are zero.
        ini: dict[int, Polynomial] = {q: set() for q in active}
        v, ph = simulate(normalized, ini)
        if ph or any(
            v.get(q, V(q)) != (active[q] if q in qs else set() if q in active else V(q))
            for q in v.keys() | set(qs)
        ):
            raise ValueError("materialization value/phase mismatch")
        # No writes to physical controls even if a cancellation would conceal them.
        if any(
            o not in (17, 33, 49) or wires[-1] not in qs or any(q in active for q in wires[:-1])
            for o, wires, _, _ in normalized
        ):
            raise ValueError("materialization support")
        for q in qs:
            ranges.append([q, opened.pop(q), i])
            del active[q]
        out.extend(normalized)

    for i, (src, row) in enumerate(zip(events, proposal["steps"], strict=False)):
        src = event(src)
        if set(row) != {"open", "close", "pre", "body"}:
            raise ValueError("row schema")
        op, qs, b, c = src
        for q in row["open"]:
            if depth or q in active or q not in starts.get(i, ()) or q not in qs:
                raise ValueError("unproved clean start")
            active = {v: {m for m in expr if not m >> q & 1} for v, expr in active.items()}
            active[q] = set()
            opened[q] = i
        close(row["close"], row["pre"], i)
        body = [event(x) for x in row["body"]]
        _validate_events(body)
        if not active:
            if body != [src]:
                raise ValueError("unguarded source mismatch")
        elif op not in (16, 17, 32, 33, 48, 49) or depth or b is not None or c is not None:
            # HMR, SWAP, Fredkin, guard and bit operations: require exact
            # untouched operands and preserve source event verbatim.
            if (
                body != [src]
                or op in (1, 129)
                or c is not None
                or any(
                    q in active or any(m >> q & 1 for p in active.values() for m in p) for q in qs
                )
            ):
                raise ValueError("nonunitary/guard dependency")
        else:
            if any(set(g[1]) & active.keys() for g in body):
                raise ValueError("physical access to virtual wire")
            logical, ph = simulate([src], active)
            phys, cp = simulate(body, {})
            real = (logical.keys() | phys.keys()) - active.keys()
            if ph != cp or any(logical.get(q, V(q)) != phys.get(q, V(q)) for q in real):
                raise ValueError("signed logical transition mismatch")
            # All toggles/phase operations are self-inverse for binary phase.
            inv, _ = simulate(reversed(body), {})
            active = {q: subst(logical[q], inv) for q in active}
            if any(
                len(p) > 512 or any(m.bit_count() > 2 or any(m >> v & 1 for v in active) for m in p)
                for p in active.values()
            ):
                raise ValueError("virtual relation bound")
        out.extend(body)
        depth += int(op == 129) - int(op == 1)
        if depth < 0:
            raise ValueError("guard underflow")
    close(sorted(active, key=lambda q: list(active).index(q)), proposal["tail"], len(events))
    if active or sorted(ranges) != sorted(map(list, proposal["ranges"])):
        raise ValueError("range mismatch")
    return {
        "status": "EXACT_LOCAL_KMB_SIMULATION_RELATION",
        "events": len(events),
        "candidate_events": len(out),
        "ranges": ranges,
        "source_sha256": digest(events),
        "candidate_sha256": digest(out),
        "clean_start_premises": len(ranges),
        "phase_preserved": True,
        "output": out,
    }
