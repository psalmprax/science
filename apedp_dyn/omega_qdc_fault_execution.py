"""Audit-only scalar Pauli propagation and exact single-fault ambiguity check.
Model: faults after non-measurement locations on one participating wire;
observed ancilla bits + optionally ideal terminal syndrome. Not a threshold.
"""

from collections import defaultdict
from collections.abc import Sequence

from .omega_qdc_qec import symplectic


def scalar(
    n: int, g: Sequence[tuple[str, int] | tuple[str, int, int]], loc: int, wire: int, axis: int
) -> tuple[int, int, int]:
    x = [0] * (n + 1)
    z = x.copy()
    bits = []
    for j, (op, *q) in enumerate(g):
        a = q[0]
        if op == "RESET":
            x[a] = z[a] = 0
        elif op == "H":
            x[a], z[a] = z[a], x[a]
        elif op in ("S", "SDG"):
            z[a] ^= x[a]
        elif op == "CX":
            b = q[1]
            x[b] ^= x[a]
            z[a] ^= z[b]
        elif op == "CZ":
            b = q[1]
            z[b] ^= x[a]
            z[a] ^= x[b]
        elif op == "MEASURE":
            bits.append(x[a])
        else:
            raise ValueError("unknown gate")
        if j == loc:
            x[wire] ^= axis & 1
            z[wire] ^= axis >> 1
    return (
        sum(v << i for i, v in enumerate(x[:n])),
        sum(v << i for i, v in enumerate(z[:n])),
        sum(v << i for i, v in enumerate(bits)),
    )


def fault_ambiguity(
    n: int,
    checks: Sequence[int],
    lx: int,
    lz: int,
    rows: Sequence[tuple[int, int, int]],
    terminal: bool = True,
) -> dict[str, int]:
    groups: defaultdict[int | tuple[int, int], set[int]] = defaultdict(set)
    # Include no-fault record to detect undetectable single faults.
    groups[(0, 0) if terminal else 0].add(0)
    for x, z, b in rows:
        e = x | (z << n)
        s = sum(symplectic(n, e, r) << j for j, r in enumerate(checks))
        logical = symplectic(n, e, lx) + 2 * symplectic(n, e, lz)
        key = (b, s) if terminal else b
        groups[key].add(logical)
    return {
        "distinct_observations": len(groups),
        "ambiguous_observations": sum(len(v) > 1 for v in groups.values()),
        "max_logical_classes": max(map(len, groups.values())),
    }
