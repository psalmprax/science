"""Audit-only exact certificates for QDC logical and graph-routed circuits.
No proposer imports. The Boolean verifier bit-packs every input and tracks
arbitrary target bits symbolically as independent affine coefficients.
Nonlinear arbitrary-target dependence triggers exhaustive input/target replay
within a strict data-width bound; wider cases fail closed.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from typing import TypeAlias, TypedDict, cast

Gate: TypeAlias = tuple[str] | tuple[str, int] | tuple[str, int, int] | tuple[str, int, int, int]
RawCircuit: TypeAlias = Sequence[Sequence[object]]
Tensor: TypeAlias = Sequence[Sequence[int]]


class Resources(TypedDict):
    width: int
    gates: int
    toffoli_like: int
    depth: int
    toffoli_depth: int
    two_wire: int
    swap: int
    counts: dict[str, int]


class Problem(TypedDict, total=False):
    schema: str
    mode: str
    inputs: int
    tables: list[int]
    tensor: list[list[int]]
    rows: list[int]


class Selected(TypedDict):
    width: int
    gates: RawCircuit
    layout: list[int]
    circuit_sha256: str
    graph_edges: list[list[int]]
    resources: Resources
    certificate: dict[str, object]


class Receipt(TypedDict):
    schema: str
    status: str
    problem: Problem
    selected: Selected
    problem_sha256: str
    topology: str | None
    bounds: dict[str, int]


ARITY = {"NEG": 0, "X": 1, "Z": 1, "CX": 2, "CZ": 2, "SWAP": 2, "CCX": 3, "CCZ": 3}


def digest(obj: object) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validate_gates(width: int, gates: object) -> tuple[Gate, ...]:
    if (
        type(width) is not int
        or not 1 <= width <= 128
        or not isinstance(gates, (tuple, list))
        or len(gates) > 200000
    ):
        raise ValueError("circuit bounds")
    for g in gates:
        if not isinstance(g, (tuple, list)) or not g or type(g[0]) is not str or g[0] not in ARITY:
            raise ValueError("gate")
        q = g[1:]
        if (
            len(q) != ARITY[g[0]]
            or any(type(i) is not int or not 0 <= i < width for i in q)
            or len(set(q)) != len(q)
        ):
            raise ValueError("operand")
    return cast(tuple[Gate, ...], tuple(tuple(g) for g in gates))


def resources(width: int, raw_gates: RawCircuit) -> Resources:
    gates = validate_gates(width, raw_gates)
    last = [0] * width
    last_cost = [0] * width
    counts: Counter[str] = Counter()
    for op, *q in gates:
        counts[op] += 1
        if not q:
            continue
        d = max(last[i] for i in q) + 1
        c = max(last_cost[i] for i in q) + int(op in ("CCX", "CCZ"))
        for i in q:
            last[i] = d
            last_cost[i] = c
    return {
        "width": width,
        "gates": len(gates),
        "toffoli_like": counts["CCX"] + counts["CCZ"],
        "depth": max(last),
        "toffoli_depth": max(last_cost),
        "two_wire": counts["CX"] + counts["CZ"] + counts["SWAP"],
        "swap": counts["SWAP"],
        "counts": dict(sorted(counts.items())),
    }


def _repeat(pattern: int, bits: int, exponent: int) -> int:
    for _ in range(exponent):
        pattern |= pattern << bits
        bits *= 2
    return pattern


def _basis_masks(d: int) -> list[int]:
    return [_repeat(((1 << (1 << i)) - 1) << (1 << i), 1 << (i + 1), d - i - 1) for i in range(d)]


def _exhaustive_targets(
    n: int, tables: Sequence[int], phase: bool, width: int, gates: Sequence[Gate]
) -> dict[str, object]:
    k = 0 if phase else len(tables)
    d = n + k
    if d > 16:
        raise ValueError("arbitrary-target exhaustive width bound")
    N = 1 << d
    ones = (1 << N) - 1
    initial = _basis_masks(d)
    v = initial + [0] * (width - d)
    phi = 0
    for op, *q in gates:
        if op == "NEG":
            phi ^= ones
        elif op == "X":
            v[q[0]] ^= ones
        elif op == "SWAP":
            a, b = q
            v[a], v[b] = v[b], v[a]
        elif op == "CX":
            v[q[1]] ^= v[q[0]]
        else:
            c = q[:-1] if op == "CCX" else q
            p = ones
            for i in c:
                p &= v[i]
            if op == "CCX":
                v[q[-1]] ^= p
            else:
                phi ^= p
    expect = (
        initial[:n]
        + [initial[n + i] ^ _repeat(t, 1 << n, k) for i, t in enumerate(tables) if not phase]
        + [0] * (width - d)
    )
    if v != expect or phi != (tables[0] if phase else 0):
        raise ValueError("exhaustive value, target, scratch or phase mismatch")
    return {
        "status": "EXACT_BOOLEAN_SIGNED_UNITARY_ON_DECLARED_SUBSPACE",
        "input_assignments": 1 << n,
        "arbitrary_target_assignments": 1 << k,
        "clean_scratch": width - d,
        "method": "exhaustive-input-and-target-bitsets",
        "resources": resources(width, gates),
        "circuit_sha256": digest([width, gates]),
    }


def verify_boolean(
    n: int, tables: Sequence[int], phase: bool, width: int, gates: RawCircuit
) -> dict[str, object]:
    if (
        type(n) is not int
        or not 1 <= n <= 12
        or type(phase) is not bool
        or not isinstance(tables, (tuple, list))
        or not 1 <= len(tables) <= 16
        or (phase and len(tables) != 1)
    ):
        raise ValueError("oracle domain")
    N = 1 << n
    ones = (1 << N) - 1
    k = 0 if phase else len(tables)
    if (
        any(type(t) is not int or not 0 <= t <= ones for t in tables)
        or type(width) is not int
        or width < n + k
    ):
        raise ValueError("oracle shape")
    canonical = validate_gates(width, gates)
    inputs = _basis_masks(n)
    v = inputs + [0] * (width - n)
    sym = [0] * n + [1 << i for i in range(k)] + [0] * (width - n - k)
    phi = 0
    for op, *q in canonical:
        if op == "NEG":
            phi ^= ones
        elif op == "X":
            v[q[0]] ^= ones
        elif op == "SWAP":
            a, b = q
            v[a], v[b] = v[b], v[a]
            sym[a], sym[b] = sym[b], sym[a]
        elif op == "CX":
            a, b = q
            v[b] ^= v[a]
            sym[b] ^= sym[a]
        else:
            c = q[:-1] if op == "CCX" else q
            if any(sym[i] for i in c):
                return _exhaustive_targets(n, tables, phase, width, canonical)
            p = ones
            for i in c:
                p &= v[i]
            if op == "CCX":
                v[q[-1]] ^= p
            else:
                phi ^= p
    expect = inputs + ([] if phase else list(tables)) + [0] * (width - n - k)
    target = [0] * n + [1 << i for i in range(k)] + [0] * (width - n - k)
    if v != expect or sym != target or phi != (tables[0] if phase else 0):
        raise ValueError("value, arbitrary-target, clean-scratch or phase mismatch")
    return {
        "status": "EXACT_BOOLEAN_SIGNED_UNITARY_ON_DECLARED_SUBSPACE",
        "input_assignments": N,
        "arbitrary_target_assignments": 1 << k,
        "clean_scratch": width - n - k,
        "method": "exhaustive-input-affine-arbitrary-target",
        "resources": resources(width, gates),
        "circuit_sha256": digest([width, gates]),
    }


def verify_topology(
    width: int, gates: RawCircuit, edges: Sequence[Sequence[int]], layout: Sequence[int]
) -> tuple[Gate, ...]:
    canonical = validate_gates(width, gates)
    if (
        not isinstance(layout, (list, tuple))
        or any(type(i) is not int for i in layout)
        or sorted(layout) != list(range(width))
    ):
        raise ValueError("layout")
    graph: list[set[int]] = [set() for _ in range(width)]
    for e in edges:
        if (
            not isinstance(e, (list, tuple))
            or len(e) != 2
            or any(type(i) is not int or not 0 <= i < width for i in e)
            or e[0] == e[1]
        ):
            raise ValueError("edge")
        a, b = e
        graph[a].add(b)
        graph[b].add(a)
    for _op, *q in canonical:
        if len(q) <= 1:
            continue
        seen = {q[0]}
        remain = set(q)
        while True:
            new = seen | set().union(*(graph[i] & remain for i in seen))
            if new == seen:
                break
            seen = new
        if seen != remain:
            raise ValueError("nonlocal physical gate")
    inverse = {p: i for i, p in enumerate(layout)}
    return cast(tuple[Gate, ...], tuple((op, *(inverse[i] for i in q)) for op, *q in canonical))


def verify_bilinear(
    T: Tensor, rows: Sequence[int], phase: bool, width: int, gates: RawCircuit
) -> dict[str, object]:
    from .omega_trace_certificate import verify_compiled

    n = len(T)
    if (
        type(n) is not int
        or not 1 <= n <= 24
        or any(
            not isinstance(r, (list, tuple))
            or len(r) != n
            or any(type(v) is not int or not 0 <= v < 1 << n for v in r)
            for r in T
        )
    ):
        raise ValueError("tensor")
    if (
        type(phase) is not bool
        or not isinstance(rows, (list, tuple))
        or not 1 <= len(rows) <= n
        or any(type(i) is not int or not 0 < i < 1 << n for i in rows)
        or (phase and len(rows) != 1)
    ):
        raise ValueError("rows")
    if width != 2 * n + (0 if phase else len(rows)):
        raise ValueError("bilinear width")
    canonical = validate_gates(width, gates)
    # SWAP is exactly three CXs; preserve a separate physical-cost receipt.
    gg: Sequence[Gate]
    if any(g[0] == "SWAP" for g in canonical):
        expanded: list[Gate] = []
        for gate in canonical:
            op, *q = gate
            expanded.extend(
                [("CX", q[0], q[1]), ("CX", q[1], q[0]), ("CX", q[0], q[1])]
                if op == "SWAP"
                else [gate]
            )
        gg = expanded
    else:
        gg = canonical
    v = verify_compiled(T, rows, gg, phase=phase)
    return {**v, "resources": resources(width, gates), "circuit_sha256": digest([width, gates])}


def extract_boolean(n: int, k: int, phase: bool, width: int, gates: RawCircuit) -> list[int]:
    """Recover a declared XOR / phase oracle from a source gate IR.
    Probe all zero-target input basis states, then verify arbitrary-target,
    scratch and phase semantics separately. Unsupported permutations reject.
    """
    if (
        type(n) is not int
        or not 1 <= n <= 12
        or type(k) is not int
        or not 1 <= k <= 16
        or type(phase) is not bool
        or (phase and k != 1)
    ):
        raise ValueError("extract dimensions")
    if width < n + (0 if phase else k):
        raise ValueError("width")
    canonical = validate_gates(width, gates)
    N = 1 << n
    ones = (1 << N) - 1
    v = [sum(((x >> i) & 1) << x for x in range(N)) for i in range(n)] + [0] * (width - n)
    phi = 0
    for op, *q in canonical:
        if op == "NEG":
            phi ^= ones
        elif op == "X":
            v[q[0]] ^= ones
        elif op == "SWAP":
            a, b = q
            v[a], v[b] = v[b], v[a]
        elif op == "CX":
            v[q[1]] ^= v[q[0]]
        else:
            c = q[:-1] if op == "CCX" else q
            p = ones
            for i in c:
                p &= v[i]
            if op == "CCX":
                v[q[-1]] ^= p
            else:
                phi ^= p
    ts = [phi] if phase else v[n : n + k]
    verify_boolean(n, ts, phase, width, gates)
    return ts


def verify_receipt(receipt: Receipt) -> dict[str, object]:
    """Replay selected signed unitary, graph and resource caps, not search optimality."""
    if receipt.get("schema") != "axiom.qdc.receipt/v1" or receipt.get("status") != "CERTIFIED":
        raise ValueError("receipt status")
    p = receipt["problem"]
    s = receipt["selected"]
    w = s["width"]
    g = s["gates"]
    layout = s["layout"]
    if digest(p) != receipt["problem_sha256"] or digest([w, layout, g]) != s["circuit_sha256"]:
        raise ValueError("digest")
    if p.get("schema") != "axiom.qdc.problem/v1":
        raise ValueError("problem schema")
    if receipt["topology"] is None:
        if list(layout) != list(range(w)):
            raise ValueError("unrouted layout")
        ops = g
    else:
        kind = receipt["topology"]
        edges = {(i, i + 1) for i in range(w - 1)}
        if kind == "ring" and w > 2:
            edges.add((0, w - 1))
        elif kind == "grid":
            cols = max(1, int(w**0.5))
            edges = {(i, i + 1) for i in range(w - 1) if i // cols == (i + 1) // cols}
            edges |= {(i, i + cols) for i in range(w - cols)}
        elif kind not in ("line", "ring"):
            raise ValueError("topology")
        if set(map(tuple, s["graph_edges"])) != edges:
            raise ValueError("graph identity")
        ops = verify_topology(w, g, sorted(edges), layout)
    mode = p["mode"]
    if mode in ("xor", "phase"):
        proof = verify_boolean(p["inputs"], p["tables"], mode == "phase", w, ops)
    elif mode in ("bilinear", "bilinear_phase"):
        proof = verify_bilinear(p["tensor"], p["rows"], mode == "bilinear_phase", w, ops)
    else:
        raise ValueError("problem mode")
    res = resources(w, g)
    if res != s["resources"] or proof != s["certificate"]:
        raise ValueError("resource or certificate mismatch")
    if any(
        (
            res["width"] > receipt["bounds"]["width"],
            res["toffoli_like"] > receipt["bounds"]["toffoli_like"],
            res["depth"] > receipt["bounds"]["depth"],
        )
    ):
        raise ValueError("bound mismatch")
    return {
        "status": "REPLAYED_EXACT_SELECTED_CIRCUIT",
        "resources": res,
        "problem_sha256": receipt["problem_sha256"],
        "circuit_sha256": s["circuit_sha256"],
    }
