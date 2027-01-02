"""Audit-only exact nonlinear signed XOR/phase oracle specification checker.
All input and target bits independently symbolic. No exhaustive basis enumeration.
ANF masks encode products of distinct inputs; repeated terms cancel.
"""

from collections import Counter
from typing import TypedDict, cast

from .omega_qdc_certificate import digest
from .omega_qdc_virtual import product


class SymbolicProblem(TypedDict):
    schema: str
    inputs: int
    outputs: list[list[int]]
    phase: list[int]


def normalize(p: object) -> SymbolicProblem:
    if (
        not isinstance(p, dict)
        or set(p) != {"schema", "inputs", "outputs", "phase"}
        or p["schema"] != "axiom.qdc.symbolic/v1"
    ):
        raise ValueError("symbolic schema")
    n = p["inputs"]
    o = p["outputs"]
    if type(n) is not int or not 1 <= n <= 128 or not isinstance(o, list) or not 1 <= len(o) <= 64:
        raise ValueError("symbolic dimensions")

    def poly(t: object) -> list[int]:
        if (
            not isinstance(t, list)
            or len(t) > 8192
            or any(type(m) is not int or not 0 <= m < 1 << n or m.bit_count() > 12 for m in t)
        ):
            raise ValueError("ANF terms")
        # Every ANF monomial passed the integer/range checks above.
        return sorted(m for m, c in Counter(cast(list[int], t)).items() if c % 2)

    return {
        "schema": "axiom.qdc.symbolic/v1",
        "inputs": n,
        "outputs": [poly(x) for x in o],
        "phase": poly(p["phase"]),
    }


def verify_symbolic(p: object, width: int, g: object) -> dict[str, object]:
    problem = normalize(p)
    n = problem["inputs"]
    k = len(problem["outputs"])
    data = n + k
    if (
        type(width) is not int
        or not data <= width <= 256
        or not isinstance(g, (tuple, list))
        or len(g) > 50000
    ):
        raise ValueError("symbolic circuit bounds")
    vals: list[set[int]] = [{1 << i} for i in range(data)] + [set() for _ in range(width - data)]
    phase: set[int] = set()
    for gate in g:
        if not isinstance(gate, (list, tuple)) or not gate:
            raise ValueError("gate")
        op, *q = gate
        ar = {"X": 1, "CX": 2, "CCX": 3, "Z": 1, "CZ": 2, "CCZ": 3, "G4": 0}
        if (
            op not in ar
            or len(q) != ar[op]
            or any(type(i) is not int or not 0 <= i < width for i in q)
            or len(set(q)) != len(q)
        ):
            raise ValueError("symbolic gate")
        t = {0}
        for i in q[:-1] if op in ("X", "CX", "CCX") else q:
            t = product(t, vals[i])
        if op in ("X", "CX", "CCX"):
            vals[q[-1]] ^= t
            if len(vals[q[-1]]) > 8192:
                raise ValueError("value term bound")
        else:
            phase ^= t
            if len(phase) > 8192:
                raise ValueError("phase term bound")
    want = (
        [{1 << i} for i in range(n)]
        + [{1 << (n + i)} ^ set(t) for i, t in enumerate(problem["outputs"])]
        + [set() for _ in range(width - data)]
    )
    if vals != want or phase != set(problem["phase"]):
        raise ValueError("nonlinear arbitrary-target value/phase/restoration mismatch")
    c = Counter(x[0] for x in g)
    return {
        "method": "EXACT_SYMBOLIC_NONLINEAR_ORACLE",
        "inputs": n,
        "targets": k,
        "width": width,
        "gates": len(g),
        "ccx": c["CCX"],
        "ccz": c["CCZ"],
        "cx": c["CX"],
        "phase_terms": len(phase),
        "problem_sha256": digest(problem),
        "circuit_sha256": digest([width, g]),
    }
