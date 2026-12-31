"""Exact bounded Boolean invariant discovery for reversible monomial circuits.

New APEDP quantum-domain entry point. No sampling assumptions. Polynomial
sets contain bit masks of square-free monomials (0 is constant one).
Inputs are opaque wire identifiers mapped to dense variable indices.
"""

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

Wire: TypeAlias = Hashable
Polynomial: TypeAlias = frozenset[int]
WirePolynomials: TypeAlias = tuple[tuple[Wire, Polynomial], ...]


class Unsupported(ValueError):
    """The bounded discovery domain cannot certify this candidate."""


@dataclass(frozen=True)
class Invariants:
    outputs: WirePolynomials
    deltas: WirePolynomials
    phase: Polynomial
    zero_wires: tuple[Wire, ...]
    logical: tuple[Wire, ...]
    peak_terms: int


def discover(
    wires: Iterable[Wire],
    clean: Iterable[Wire],
    gates: Iterable[Sequence[Hashable]],
    *,
    max_inputs: int = 14,
    max_terms: int = 16384,
    max_product_work: int = 1_000_000,
    max_gates: int = 100_000,
) -> Invariants:
    wires, clean, gates = tuple(wires), tuple(clean), tuple(gates)
    logical = tuple(w for w in wires if w not in clean)
    if len(logical) > max_inputs or len(gates) > max_gates:
        raise Unsupported("domain bound")
    initial = {w: frozenset({1 << i}) for i, w in enumerate(logical)}
    state = {w: initial.get(w, frozenset()) for w in wires}
    phase: Polynomial = frozenset()
    peak = 1
    work = 0

    def add(a: Polynomial, b: Polynomial) -> Polynomial:
        nonlocal peak
        c = a ^ b
        peak = max(peak, len(c))
        if len(c) > max_terms:
            raise Unsupported("ANF size bound")
        return c

    def mul(a: Polynomial, b: Polynomial) -> Polynomial:
        nonlocal work, peak
        work += len(a) * len(b)
        if work > max_product_work:
            raise Unsupported("ANF work bound")
        c: set[int] = set()
        for x in a:
            for y in b:
                z = x | y
                if z in c:
                    c.remove(z)
                else:
                    c.add(z)
        peak = max(peak, len(c))
        if len(c) > max_terms:
            raise Unsupported("ANF size bound")
        return frozenset(c)

    for gate in gates:
        op, *q = gate
        if op == "X":
            state[q[0]] = add(state[q[0]], frozenset({0}))
        elif op == "CX":
            state[q[1]] = add(state[q[1]], state[q[0]])
        elif op == "CCX":
            state[q[2]] = add(state[q[2]], mul(state[q[0]], state[q[1]]))
        elif op == "SWAP":
            state[q[0]], state[q[1]] = state[q[1]], state[q[0]]
        elif op in ("Z", "CZ", "CCZ"):
            z = frozenset({0})
            for w in q:
                z = mul(z, state[w])
            phase = add(phase, z)
        elif op == "NEG":
            phase = add(phase, frozenset({0}))
        else:
            raise Unsupported("not a supported monomial gate")
    return Invariants(
        tuple((w, state[w]) for w in wires),
        tuple((w, state[w] ^ initial[w]) for w in logical),
        phase,
        tuple(w for w in clean if not state[w]),
        logical,
        peak,
    )
