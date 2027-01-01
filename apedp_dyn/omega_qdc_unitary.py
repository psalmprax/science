"""Experimental exact Clifford+T subspace checker; no proposer imports.
Amplitudes are Z[w]/(w^4+1) divided by 2**e, w=exp(i*pi/4).
Full column comparison preserves global phase and every clean ancillary wire.
"""

from collections import Counter
from collections.abc import Iterable
from typing import Literal, TypeAlias, TypedDict, cast

from .omega_qdc_certificate import digest

ARITY = {
    **dict.fromkeys(
        (
            "H",
            "S",
            "SDG",
            "T",
            "TDG",
            "X",
            "Y",
            "Z",
            "P0",
            "P1",
            "P2",
            "P3",
            "P4",
            "P5",
            "P6",
            "P7",
        ),
        1,
    ),
    **dict.fromkeys(("CX", "CZ", "SWAP"), 2),
    **dict.fromkeys(("CCX", "CCZ"), 3),
    **dict.fromkeys(tuple("G" + str(i) for i in range(8)), 0),
}
NATIVE = frozenset(("H", "S", "SDG", "T", "TDG", "X", "Z", "CX", *("G" + str(i) for i in range(8))))
ZERO = (0, 0, 0, 0)
ONE = (1, 0, 0, 0)
MAX_WIDTH = 7
MAX_DATA = 6
MAX_GATES = 2048
MAX_PHASES = 96

Gate: TypeAlias = tuple[str] | tuple[str, int] | tuple[str, int, int] | tuple[str, int, int, int]
Circuit: TypeAlias = tuple[Gate, ...]
Coefficients: TypeAlias = tuple[int, ...]
Amplitudes: TypeAlias = dict[int, Coefficients]
State: TypeAlias = tuple[Amplitudes, int]


class QftProblem(TypedDict):
    schema: str
    mode: Literal["qft"]
    qubits: int


class PauliProblem(TypedDict):
    schema: str
    mode: Literal["pauli"]
    qubits: int
    rotations: list[list[str | int]]


class SourceProblem(TypedDict):
    schema: str
    mode: Literal["source"]
    qubits: int
    width: int
    gates: list[list[str | int]]


Problem: TypeAlias = QftProblem | PauliProblem | SourceProblem
ResourceValues: TypeAlias = dict[str, int | dict[str, int]]


class UnitaryCertificate(TypedDict):
    status: str
    columns: int
    clean_ancillas: int
    resources: ResourceValues
    problem_sha256: str
    circuit_sha256: str


def require(v: object, a: int, b: int, name: str) -> int:
    if type(v) is not int or not a <= v <= b:
        raise ValueError(name)
    return v


def gates_for(w: object, g: object) -> Circuit:
    w = require(w, 1, MAX_WIDTH, "width")
    if not isinstance(g, (tuple, list)) or len(g) > MAX_GATES:
        raise ValueError("gate budget")
    out: list[Gate] = []
    for x in g:
        if not isinstance(x, (tuple, list)) or not x or type(x[0]) is not str or x[0] not in ARITY:
            raise ValueError("gate")
        if (
            len(x) != 1 + ARITY[x[0]]
            or any(type(i) is not int or not 0 <= i < w for i in x[1:])
            or len(set(x[1:])) != len(x[1:])
        ):
            raise ValueError("operands")
        # Every operand and the gate arity have been validated above.
        out.append(cast(Gate, tuple(x)))
    return tuple(out)


def normalize(p: object) -> Problem:
    if not isinstance(p, dict) or p.get("schema") != "axiom.qdc.unitary/v1":
        raise ValueError("schema")
    n = require(p.get("qubits"), 1, MAX_DATA, "data qubits")
    m = p.get("mode")
    keys = {"schema", "mode", "qubits"}
    if m == "pauli":
        if (
            set(p) != keys | {"rotations"}
            or not isinstance(p["rotations"], (tuple, list))
            or len(p["rotations"]) > MAX_PHASES
        ):
            raise ValueError("rotations")
        r: list[list[str | int]] = []
        for rot in p["rotations"]:
            if not isinstance(rot, (tuple, list)) or len(rot) != 2:
                raise ValueError("rotation")
            s, k = rot
            if type(s) is not str or len(s) != n or any(c not in "IXYZ" for c in s):
                raise ValueError("Pauli word")
            r.append([s, require(k, 0, 7, "eigenphase")])
        return {"schema": "axiom.qdc.unitary/v1", "mode": "pauli", "qubits": n, "rotations": r}
    if m == "qft":
        if set(p) != keys or n > 3:
            raise ValueError("exact QFT supported for 1..3 qubits")
        return {"schema": "axiom.qdc.unitary/v1", "mode": "qft", "qubits": n}
    if m == "source":
        if (
            set(p) != keys | {"width", "gates"}
            or require(p["width"], n, MAX_WIDTH, "source width") < n
        ):
            raise ValueError("source shape")
        width = require(p["width"], n, MAX_WIDTH, "source width")
        return {
            "schema": "axiom.qdc.unitary/v1",
            "mode": "source",
            "qubits": n,
            "width": width,
            "gates": [list(g) for g in gates_for(width, p["gates"])],
        }
    raise ValueError("mode")


def add(a: Coefficients, b: Coefficients) -> Coefficients:
    return tuple(x + y for x, y in zip(a, b, strict=False))


def sub(a: Coefficients, b: Coefficients) -> Coefficients:
    return tuple(x - y for x, y in zip(a, b, strict=False))


def shift(a: Coefficients, k: int) -> Coefficients:
    out = [0] * 4
    for i, x in enumerate(a):
        j = (i + k) % 8
        out[j % 4] += x if j < 4 else -x
    return tuple(out)


def sqrt2(a: Coefficients) -> Coefficients:
    return sub(shift(a, 1), shift(a, 3))


def accumulate(d: Amplitudes, i: int, v: Coefficients) -> None:
    d[i] = add(d.get(i, ZERO), v)
    if d[i] == ZERO:
        del d[i]


def reduce(d: Amplitudes, e: int) -> State:
    while e and all(not (x & 1) for a in d.values() for x in a):
        d = {i: tuple(x // 2 for x in a) for i, a in d.items()}
        e -= 1
    return d, e


def evolve(w: int, g: Iterable[Gate], column: int) -> State:
    d: Amplitudes = {column: ONE}
    e = 0
    for op, *q in g:
        if op == "H":
            out: Amplitudes = {}
            b = 1 << q[0]
            for i, a in d.items():
                v = sqrt2(a)
                accumulate(out, i & ~b, v)
                accumulate(out, i | b, sub(ZERO, v) if i & b else v)
            d, e = reduce(out, e + 1)
            continue
        out = {}
        for i, a in d.items():
            bits = [(i >> j) & 1 for j in q]
            j = i
            k = 0
            if op[0] == "G":
                k = int(op[1])
            elif op in ("X", "Y"):
                j = i ^ (1 << q[0])
                k = (2 + 4 * bits[0]) if op == "Y" else 0
            elif op == "SWAP":
                if bits[0] != bits[1]:
                    j = i ^ (1 << q[0]) ^ (1 << q[1])
            elif op in ("CX", "CCX"):
                if all(bits[:-1]):
                    j = i ^ (1 << q[-1])
            elif op in ("CZ", "CCZ"):
                k = 4 * int(all(bits))
            else:
                k = (
                    {"S": 2, "SDG": 6, "T": 1, "TDG": 7, "Z": 4}.get(
                        op, int(op[1]) if op[0] == "P" else 0
                    )
                ) * bits[0]
            out[j] = shift(a, k) if k else a
        d = out
    return reduce(d, e)


def target(p: Problem, column: int) -> State:
    n = p["qubits"]
    if p["mode"] == "source":
        # The normalized source retains JSON-list shape. Recover typed gates.
        d, e = evolve(p["width"], gates_for(p["width"], p["gates"]), column)
        if any(i >= 1 << n for i in d):
            raise ValueError("source does not restore clean ancillas")
        return d, e
    if p["mode"] == "qft":
        fac: Coefficients = ONE
        e = n // 2
        if n % 2:
            fac = sqrt2(fac)
            e += 1
        return reduce({i: shift(fac, (i * column * (8 >> n)) % 8) for i in range(1 << n)}, e)
    d = {column: ONE}
    e = 0
    for s, k in p["rotations"]:
        if not isinstance(s, str) or type(k) is not int:
            raise ValueError("normalized rotation")
        if not k:
            continue
        out: Amplitudes = {}
        for i, a in d.items():
            j = i
            phase = 0
            for b, c in enumerate(s):
                if c in "XY":
                    j ^= 1 << b
                if c == "Y":
                    phase += 2 + 4 * ((i >> b) & 1)
                if c == "Z":
                    phase += 4 * ((i >> b) & 1)
            # (I+P)/2 + w^k (I-P)/2
            accumulate(out, i, add(a, shift(a, k)))
            v = shift(a, phase)
            accumulate(out, j, sub(v, shift(v, k)))
        d, e = reduce(out, e + 1)
    return d, e


def equal(a: State, b: State) -> bool:
    x, e = a
    y, f = b
    if e < f:
        x = {i: tuple(v << (f - e) for v in z) for i, z in x.items()}
    elif f < e:
        y = {i: tuple(v << (e - f) for v in z) for i, z in y.items()}
    return x == y


def resources(w: int, g: object) -> ResourceValues:
    circuit = gates_for(w, g)
    c = Counter(x[0] for x in circuit)
    last = [0] * w
    td = [0] * w
    for op, *q in circuit:
        if not q:
            continue
        level = max(last[i] for i in q) + 1
        tlevel = max(td[i] for i in q) + int(op in ("T", "TDG"))
        for i in q:
            last[i] = level
            td[i] = tlevel
    return {
        "width": w,
        "gates": len(circuit),
        "cx": c["CX"],
        "t": c["T"] + c["TDG"],
        "depth": max(last),
        "t_depth": max(td),
        "counts": dict(sorted(c.items())),
    }


def graph(kind: object, w: int) -> set[tuple[int, int]] | None:
    if kind not in (None, "line", "ring", "grid"):
        raise ValueError("topology")
    if kind is None:
        return None
    if kind == "grid":
        cols = int(w**0.5)
        return {(i, i + 1) for i in range(w - 1) if i // cols == (i + 1) // cols} | {
            (i, i + cols) for i in range(w - cols)
        }
    return {(i, i + 1) for i in range(w - 1)} | (
        {(0, w - 1)} if kind == "ring" and w > 2 else set()
    )


def verify(
    p: object, w: int, g: object, layout: object = None, topology: object = None
) -> UnitaryCertificate:
    problem = normalize(p)
    require(w, problem["qubits"], MAX_WIDTH, "candidate width")
    circuit = gates_for(w, g)
    if any(op not in NATIVE for op, *_ in circuit):
        raise ValueError("not native")
    if layout is None:
        layout = list(range(w))
    if (
        not isinstance(layout, (list, tuple))
        or any(type(x) is not int for x in layout)
        or sorted(layout) != list(range(w))
    ):
        raise ValueError("layout")
    # The permutation validation establishes that all layout entries are ints.
    layout = cast(list[int] | tuple[int, ...], layout)
    edges = graph(topology, w)
    if edges is None and list(layout) != list(range(w)):
        raise ValueError("unrouted layout")
    inverse = {i: j for j, i in enumerate(layout)}
    if edges is not None and any(
        len(q) == 2 and tuple(sorted(q)) not in edges for _, *q in circuit
    ):
        raise ValueError("nonlocal CX")
    logical = [cast(Gate, (op, *(inverse[i] for i in q))) for op, *q in circuit]
    for col in range(1 << problem["qubits"]):
        if not equal(evolve(w, logical, col), target(problem, col)):
            raise ValueError(f"exact unitary/scratch/phase mismatch at column {col}")
    return {
        "status": "EXACT_CLIFFORD_T_SUBSPACE",
        "columns": 1 << problem["qubits"],
        "clean_ancillas": w - problem["qubits"],
        "resources": resources(w, circuit),
        "problem_sha256": digest(problem),
        "circuit_sha256": digest([w, list(layout), circuit, topology]),
    }


METRICS = ("t", "cx", "width", "gates", "depth", "t_depth")


def replay(r: object) -> UnitaryCertificate:
    if (
        not isinstance(r, dict)
        or r.get("schema") != "axiom.qdc.unitary-receipt/v1"
        or r.get("status") != "CERTIFIED"
    ):
        raise ValueError("receipt")
    try:
        p = normalize(r["problem"])
        s = r["selected"]
        bounds = r["bounds"]
        objective = r["objective"]
        if (
            not isinstance(objective, list)
            or not objective
            or any(x not in METRICS for x in objective)
            or len(set(objective)) != len(objective)
        ):
            raise ValueError("objective")
        if set(bounds) != set(METRICS) or any(type(v) is not int or v < 0 for v in bounds.values()):
            raise ValueError("bounds")
        proof = verify(p, s["width"], s["gates"], s["layout"], r["topology"])
        if digest(proof) != digest(s["certificate"]):
            raise ValueError("proof/bounds")
        for k, v in bounds.items():
            resource = proof["resources"][k]
            if not isinstance(resource, int) or resource > v:
                raise ValueError("proof/bounds")
        return proof
    except (KeyError, TypeError) as e:
        raise ValueError("malformed receipt") from e
