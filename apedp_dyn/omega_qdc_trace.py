"""Audit-only exact normalized trace of mixed Clifford+T relative circuits.
Sum over affine input/Hadamard path variables after output=input constraints.
Factor disconnected parity-phase supports and enumerate only small components.
Unitary trace equals dimension iff identity. No random or floating admission.
"""

from collections.abc import Sequence
from typing import TypeAlias, TypedDict

from .omega_qdc_certificate import digest
from .omega_qdc_scalable import _clifford_native, indices, inverse, validate

Ring: TypeAlias = tuple[int, ...]
Terms: TypeAlias = dict[int, int]


class TraceResult(TypedDict):
    ring: list[int]
    hadamards: int
    components: list[int]
    work: int


def add(p: Terms, m: int, k: int) -> None:
    v = (p.get(m, 0) + k) % 8
    if v:
        p[m] = v
    else:
        p.pop(m, None)


def ringmul(a: Ring, b: Ring) -> Ring:
    c = [0] * 4
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            k = i + j
            c[k % 4] += x * y * (1 if k < 4 else -1)
    return tuple(c)


def root(k: int) -> Ring:
    a = [0] * 4
    a[k % 4] = 1 if k % 8 < 4 else -1
    return tuple(a)


def component_sum(
    vars: Sequence[int], terms: Sequence[tuple[int, int]], max_work: int
) -> tuple[Ring, int]:
    # Gray enumeration: parity phase updates only affected terms.
    inc: dict[int, list[int]] = {v: [] for v in vars}
    p: list[int] = []
    state: list[int] = []
    for m, k in terms:
        j = len(p)
        p.append(k)
        state.append(int(bool(m & 1)))
        for v in indices(m & ~1):
            inc[v].append(j)
    work = sum(len(inc[v]) * (1 << (len(vars) - j - 1)) for j, v in enumerate(vars))
    if work > max_work:
        raise ValueError("trace enumeration budget")
    e = sum(k * v for k, v in zip(p, state, strict=False)) % 8
    hist = [0] * 8
    hist[e] += 1
    for i in range(1, 1 << len(vars)):
        q = vars[(i & -i).bit_length() - 1]
        for j in inc[q]:
            e = (e + (p[j] if not state[j] else -p[j])) % 8
            state[j] ^= 1
        hist[e] += 1
    return tuple(hist[i] - hist[i + 4] for i in range(4)), work


def exact_trace(
    n: int, g: object, component_cap: int = 18, work_cap: int = 12000000
) -> TraceResult:
    circuit = validate(n, g)
    if (
        type(component_cap) is not int
        or not 1 <= component_cap <= 22
        or type(work_cap) is not int
        or not 1 <= work_cap <= 50000000
    ):
        raise ValueError("trace bounds")
    vals = [1 << (i + 1) for i in range(n)]
    start = vals.copy()
    phase: Terms = {}
    h = 0
    gp = 0
    for op, *q in _clifford_native(circuit):
        if op.startswith("G"):
            gp += int(op[1])
            continue
        a = q[0]
        v = vals[a]
        if op == "H":
            h += 1
            if h > 4096:
                raise ValueError("trace H budget")
            z = 1 << (n + h)
            add(phase, v, 2)
            add(phase, z, 2)
            add(phase, v ^ z, -2)
            vals[a] = z
        elif op == "CX":
            vals[q[1]] ^= v
        elif op in ("X", "Y"):
            if op == "Y":
                add(phase, v, 4)
                gp += 2
            vals[a] ^= 1
        else:
            add(phase, v, {"T": 1, "TDG": 7, "S": 2, "SDG": 6, "Z": 4}[op])
    active = set(range(1, n + h + 1))
    eq = [a ^ b for a, b in zip(start, vals, strict=False)]
    while eq:
        e = eq.pop()
        m = e & ~1
        if not m:
            if e & 1:
                return {"ring": [0, 0, 0, 0], "hadamards": h, "components": [], "work": 0}
            continue
        pivot = m & -m
        active.remove(pivot.bit_length() - 1)
        p: Terms = {}
        for mask, k in phase.items():
            add(p, mask ^ e if mask & pivot else mask, k)
        phase = p
        eq = [q ^ e if q & pivot else q for q in eq]
    phase.pop(0, None)
    gp += phase.pop(1, 0)
    parent = {v: v for v in active}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for m in phase:
        vs = list(indices(m & ~1))
        a = find(vs[0])
        for v in vs[1:]:
            parent[find(v)] = a
    groups: dict[int, list[int]] = {}
    for v in active:
        groups.setdefault(find(v), []).append(v)
    terms: dict[int, list[tuple[int, int]]] = {k: [] for k in groups}
    for m, k in phase.items():
        terms[find(next(indices(m & ~1)))].append((m, k))
    r = root(gp)
    work = 0
    sizes = []
    for key, vs in groups.items():
        sizes.append(len(vs))
        if not terms[key]:
            r = tuple(x << len(vs) for x in r)
            continue
        if len(vs) > component_cap:
            raise ValueError("trace component exceeds bound")
        # Frequent variable in slower Gray coordinate.
        vs.sort(key=lambda v: sum(bool(m >> v & 1) for m, _ in terms[key]))
        component, cost = component_sum(vs, terms[key], work_cap - work)
        work += cost
        r = ringmul(r, component)
    return {
        "ring": list(r),
        "hadamards": h,
        "components": sorted(sizes, reverse=True),
        "work": work,
    }


def mixed_trace_equal(
    n: int, a: object, b: object, *, component_cap: int = 18, work_cap: int = 12000000
) -> dict[str, object]:
    source = validate(n, a)
    candidate = validate(n, b)
    p = exact_trace(n, source + inverse(candidate), component_cap, work_cap)
    h = p["hadamards"]
    scale = 1 << (n + h // 2)
    want = (scale, 0, 0, 0) if h % 2 == 0 else (0, scale, 0, -scale)
    if tuple(p["ring"]) != want:
        raise ValueError("mixed normalized trace not identity")
    return {
        "method": "EXACT_FACTORED_RELATIVE_TRACE",
        "qubits": n,
        "trace": p,
        "component_cap": component_cap,
        "work_cap": work_cap,
        "source_sha256": digest([n, source]),
        "candidate_sha256": digest([n, candidate]),
    }
