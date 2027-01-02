"""Audit-only exact scalable circuit certificates (no proposer imports).
Clifford equivalence: signed Pauli conjugation plus exact quadratic path sum
for global phase. Monomial Clifford+T: affine map and mod-8 phase polynomial.
Mixed circuits: exact segmented proof in the caller, never numerical matching.
"""

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from itertools import combinations
from typing import TypeAlias, TypedDict, cast

from .omega_qdc_certificate import digest

ARITY = {
    **dict.fromkeys(("H", "S", "SDG", "T", "TDG", "X", "Y", "Z"), 1),
    **dict.fromkeys(("CX", "CZ", "SWAP"), 2),
    **dict.fromkeys(("G" + str(k) for k in range(8)), 0),
}
CLIFFORD = set(ARITY) - {"T", "TDG"}
MONOMIAL = set(ARITY) - {"H"}
MAX_WIDTH = 256
MAX_GATES = 50000
MAX_PATHS = 4096
MAX_PHASE_WORK = 3000000

Gate: TypeAlias = tuple[str] | tuple[str, int] | tuple[str, int, int]
Circuit: TypeAlias = tuple[Gate, ...]
Terms: TypeAlias = dict[int, int]
Pauli: TypeAlias = tuple[int, int, int]


class LinearSpec(TypedDict):
    schema: str
    mode: str
    qubits: int
    rows: list[int]
    offset: int
    phases: list[list[int]]
    global_phase: int


def indices(mask: int) -> Iterator[int]:
    while mask:
        part = mask & -mask
        yield part.bit_length() - 1
        mask ^= part


def validate(n: int, gates: object) -> Circuit:
    if (
        type(n) is not int
        or not 1 <= n <= MAX_WIDTH
        or not isinstance(gates, (list, tuple))
        or len(gates) > MAX_GATES
    ):
        raise ValueError("circuit bounds")
    out: list[Gate] = []
    for g in gates:
        if (
            not isinstance(g, (tuple, list))
            or not g
            or type(g[0]) is not str
            or g[0] not in ARITY
            or len(g) != ARITY[g[0]] + 1
        ):
            raise ValueError("gate")
        if any(type(q) is not int or not 0 <= q < n for q in g[1:]) or len(set(g[1:])) != len(
            g[1:]
        ):
            raise ValueError("operands")
        # Gate arity and every operand have been checked above.
        out.append(cast(Gate, tuple(g)))
    return tuple(out)


def inverse(g: Sequence[Gate]) -> Circuit:
    inv = {"S": "SDG", "SDG": "S", "T": "TDG", "TDG": "T"}
    return tuple(
        cast(Gate, (("G" + str(-int(op[1]) % 8)) if op.startswith("G") else inv.get(op, op), *q))
        for op, *q in reversed(g)
    )


def _clifford_native(g: Iterable[Gate]) -> Iterator[Gate]:
    for op, *q in g:
        if op == "CZ":
            a, b = q
            yield ("H", b)
            yield ("CX", a, b)
            yield ("H", b)
        elif op == "SWAP":
            a, b = q
            yield ("CX", a, b)
            yield ("CX", b, a)
            yield ("CX", a, b)
        else:
            yield cast(Gate, (op, *q))


def tableau(n: int, g: object) -> tuple[Pauli, ...]:
    g = validate(n, g)
    if any(op not in CLIFFORD for op, *_ in g):
        raise ValueError("non-Clifford tableau")
    # Each row is (-1)^s times the tensor product of Hermitian I/X/Y/Z.
    rows = [(1 << i, 0, 0) for i in range(n)] + [(0, 1 << i, 0) for i in range(n)]
    for op, *q in _clifford_native(g):
        if op.startswith("G"):
            continue
        a = q[0]
        A = 1 << a
        B = (1 << q[1]) if len(q) == 2 else 0
        new = []
        for x, z, s in rows:
            xa = int(bool(x & A))
            za = int(bool(z & A))
            if op == "H":
                s ^= xa & za
                x ^= A * (xa ^ za)
                z ^= A * (xa ^ za)
            elif op == "S":
                s ^= xa & za
                z ^= A * xa
            elif op == "SDG":
                s ^= xa & (za ^ 1)
                z ^= A * xa
            elif op == "X":
                s ^= za
            elif op == "Z":
                s ^= xa
            elif op == "Y":
                s ^= xa ^ za
            elif op == "CX":
                xb = int(bool(x & B))
                zb = int(bool(z & B))
                s ^= xa & zb & (xb ^ za ^ 1)
                x ^= B * xa
                z ^= A * zb
            new.append((x, z, s))
        rows = new
    return tuple(rows)


def _add(terms: Terms, mask: int, k: int, mod: int) -> None:
    v = (terms.get(mask, 0) + k) % mod
    if v:
        terms[mask] = v
    elif mask in terms:
        del terms[mask]


def _substitute(terms: Terms, pivot: int, expr: int, mod: int) -> Terms:
    out: Terms = {}
    for mask, k in terms.items():
        _add(out, (mask ^ pivot ^ expr) if mask & pivot else mask, k, mod)
    return out


def _parity_constraints(terms: Terms, active: int, eqs: Iterable[int]) -> tuple[Terms | None, int]:
    # mask bit 0 is affine constant; each equation parity(mask)=0.
    equations = list(eqs)
    while equations:
        m = equations.pop()
        v = m & ~1
        if not v:
            if m & 1:
                return None, 0
            continue
        pivot = v & -v
        expr = m ^ pivot
        active ^= pivot
        terms = _substitute(terms, pivot, expr, 4)
        equations = [(x ^ m) if x & pivot else x for x in equations]
    return terms, active


def clifford_zero_amplitude(n: int, g: object) -> tuple[int, int] | None:
    """Return <0|U|0> = sqrt(2)^power * exp(i*pi*phase/4), or zero.
    H creates a Boolean path variable. All exponents are sum of affine parities
    modulo four; H's cross term 2xy = x+y-(x xor y). Gaussian elimination
    exactly sums the quadratic phase, including affine output constraints.
    """
    g = validate(n, g)
    if any(op not in CLIFFORD for op, *_ in g):
        raise ValueError("non-Clifford sum")
    v = [0] * n
    terms: Terms = {}
    h = 0
    global_phase = 0
    for op, *q in _clifford_native(g):
        if op.startswith("G"):
            global_phase += int(op[1])
            continue
        a = q[0]
        if op == "H":
            h += 1
            if h > MAX_PATHS:
                raise ValueError("Hadamard path budget")
            b = 1 << h
            _add(terms, v[a], 1, 4)
            _add(terms, b, 1, 4)
            _add(terms, v[a] ^ b, -1, 4)
            v[a] = b
        elif op == "CX":
            v[q[1]] ^= v[a]
        elif op == "X":
            v[a] ^= 1
        elif op == "Y":
            _add(terms, v[a], 2, 4)
            v[a] ^= 1
            global_phase += 2
        else:
            _add(terms, v[a], {"S": 1, "SDG": 3, "Z": 2}[op], 4)
    terms.pop(0, None)
    constrained, active = _parity_constraints(terms, (1 << (h + 1)) - 2, v)
    if constrained is None:
        return None
    terms = constrained
    power = -h
    phase = global_phase
    while active:
        # Prefer sparsest incident variable (including free variables).
        counts = Counter(i for m in terms for i in indices(m & active))
        i = min(indices(active), key=lambda j: (counts[j], j))
        pivot = 1 << i
        active ^= pivot
        c = 0
        L = 0
        rest: Terms = {}
        for m, k in terms.items():
            if m & pivot:
                m ^= pivot
                c = (c + k) % 4
                if k & 1:
                    L ^= m
            _add(rest, m, k, 4)
        rest.pop(0, None)
        if c & 1:
            # sum_x i^(c*x+2*x*L)=(1+i^c)*i^(-c*L)
            power += 1
            phase += 1 if c == 1 else -1
            _add(rest, L, -c, 4)
            rest.pop(0, None)
        else:
            # sum_x = 2 if L=c/2, else 0
            power += 2
            eq = L ^ (c // 2)
            m = eq & ~1
            if m:
                p = m & -m
                if not p & active:
                    raise ArithmeticError("path variable invariant")
                active ^= p
                rest = _substitute(rest, p, eq ^ p, 4)
                rest.pop(0, None)
            elif eq:
                return None
        terms = rest
    if any(m & ~1 for m in terms):
        raise ArithmeticError("unsummed path")
    return (power, (phase + 2 * terms.get(1, 0)) % 8)


def clifford_equal(n: int, source: object, candidate: object) -> dict[str, object]:
    a = validate(n, source)
    b = validate(n, candidate)
    if tableau(n, a) != tableau(n, b):
        raise ValueError("signed Pauli action mismatch")
    # B^dag A has identity conjugation, hence scalar by the Pauli basis.
    delta = a + inverse(b)
    if len(delta) > MAX_GATES:
        raise ValueError("comparison gate budget")
    amplitude = clifford_zero_amplitude(n, delta)
    if amplitude != (0, 0):
        raise ValueError("exact global phase mismatch")
    return {
        "method": "CLIFFORD_SIGNED_TABLEAU_AND_QUADRATIC_SUM",
        "pauli_generators": 2 * n,
        "global_phase_exponent": 0,
        "path_variables": sum(op == "H" or 2 * (op == "CZ") for op, *_ in delta),
        "source_sha256": digest([n, a]),
        "candidate_sha256": digest([n, b]),
    }


def monomial_signature(n: int, g: object) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
    g = validate(n, g)
    if any(op not in MONOMIAL for op, *_ in g):
        raise ValueError("nonmonomial gate")
    v = [1 << (i + 1) for i in range(n)]
    terms: Terms = {}
    work = 0

    def phase(mask: int, k: int) -> None:
        nonlocal work
        if mask & 1:
            _add(terms, 0, k, 8)
            k = -k
        bits = list(indices(mask & ~1))
        part = len(bits)
        work += part + part * (part - 1) // 2 + part * (part - 1) * (part - 2) // 6
        if work > MAX_PHASE_WORK:
            raise ValueError("phase expansion budget")
        for j in (1, 2, 3):
            c = (k * (-2) ** (j - 1)) % 8
            if c:
                for tt in combinations(bits, j):
                    _add(terms, sum(1 << b for b in tt), c, 8)

    for op, *q in g:
        if op.startswith("G"):
            _add(terms, 0, int(op[1]), 8)
            continue
        a = q[0]
        if op == "X":
            v[a] ^= 1
        elif op == "Y":
            phase(v[a], 4)
            v[a] ^= 1
            _add(terms, 0, 2, 8)
        elif op == "CX":
            v[q[1]] ^= v[a]
        elif op == "SWAP":
            b = q[1]
            v[a], v[b] = v[b], v[a]
        elif op == "CZ":
            b = q[1]
            phase(v[a], 2)
            phase(v[b], 2)
            phase(v[a] ^ v[b], -2)
        else:
            phase(v[a], {"T": 1, "TDG": 7, "S": 2, "SDG": 6, "Z": 4}[op])
    return tuple(v), tuple(sorted(terms.items()))


def monomial_equal(n: int, source: object, candidate: object) -> dict[str, object]:
    a = validate(n, source)
    b = validate(n, candidate)
    sig = monomial_signature(n, a)
    if sig != monomial_signature(n, b):
        raise ValueError("affine or exact phase polynomial mismatch")
    return {
        "method": "EXACT_AFFINE_MOD8_PHASE_POLYNOMIAL",
        "affine_rows": n,
        "phase_monomials": len(sig[1]),
        "source_sha256": digest([n, a]),
        "candidate_sha256": digest([n, b]),
    }


def verify_segments(n: int, source: object, candidate: object, segments: object) -> dict[str, object]:
    """Check complete ordered coverage, not cherry-picked equivalent windows."""
    a = validate(n, source)
    b = validate(n, candidate)
    i = j = 0
    proofs: list[dict[str, object]] = []
    if not isinstance(segments, (tuple, list)) or len(segments) > MAX_GATES:
        raise ValueError("segment bounds")
    for segment in segments:
        if (
            not isinstance(segment, (list, tuple))
            or len(segment) != 2
            or any(type(v) is not int for v in segment)
        ):
            raise ValueError("segment")
        x, y = segment
        if not i <= x <= len(a) or not j <= y <= len(b) or (x, y) == (i, j):
            raise ValueError("segment coverage")
        s = a[i:x]
        t = b[j:y]
        if s == t:
            method: dict[str, object] = {"method": "IDENTICAL_BYTES"}
        elif all(op in CLIFFORD for op, *_ in s + t):
            method = clifford_equal(n, s, t)
        elif all(op in MONOMIAL for op, *_ in s + t):
            method = monomial_equal(n, s, t)
        else:
            raise ValueError("unsupported exact segment")
        proofs.append(method)
        i = x
        j = y
    if i != len(a) or j != len(b):
        raise ValueError("incomplete coverage")
    return {
        "status": "EXACT_SEGMENTED_UNITARY_INCLUDING_GLOBAL_PHASE",
        "width": n,
        "segments": proofs,
        "source_sha256": digest([n, a]),
        "candidate_sha256": digest([n, b]),
    }


def resources(n: int, g: object) -> dict[str, object]:
    g = validate(n, g)
    last = [0] * n
    c = Counter(x[0] for x in g)
    for _op, *q in g:
        if q:
            d = max(last[i] for i in q) + 1
            for i in q:
                last[i] = d
    return {
        "width": n,
        "gates": len(g),
        "cx": c["CX"],
        "t": c["T"] + c["TDG"],
        "two_qubit": sum(c[k] for k in ("CX", "CZ", "SWAP")),
        "depth": max(last),
        "counts": dict(sorted(c.items())),
    }


def normalize_linear(spec: object) -> LinearSpec:
    if (
        not isinstance(spec, dict)
        or set(spec) != {"schema", "mode", "qubits", "rows", "offset", "phases", "global_phase"}
        or spec["schema"] != "axiom.qdc.scalable/v1"
        or spec["mode"] != "affine_phase"
    ):
        raise ValueError("linear specification")
    n = spec["qubits"]
    rows = spec["rows"]
    off = spec["offset"]
    ph = spec["phases"]
    gp = spec["global_phase"]
    if (
        type(n) is not int
        or not 1 <= n <= MAX_WIDTH
        or not isinstance(rows, (list, tuple))
        or len(rows) != n
        or any(type(r) is not int or not 0 < r < 1 << n for r in rows)
        or type(off) is not int
        or not 0 <= off < 1 << n
        or type(gp) is not int
        or not 0 <= gp <= 7
        or not isinstance(ph, (list, tuple))
        or len(ph) > 4096
    ):
        raise ValueError("linear specification shape")
    piv: dict[int, int] = {}
    for r in rows:
        while r:
            j = r.bit_length() - 1
            if j in piv:
                r ^= piv[j]
            else:
                piv[j] = r
                break
        if not r:
            raise ValueError("noninvertible target")
    for p in ph:
        if (
            not isinstance(p, (tuple, list))
            or len(p) != 2
            or type(p[0]) is not int
            or not 0 < p[0] < 1 << n
            or type(p[1]) is not int
            or not 0 <= p[1] <= 7
        ):
            raise ValueError("phase specification")
    # The complete schema and all numeric field shapes were validated above.
    return cast(LinearSpec, {**spec, "rows": list(rows), "phases": [list(p) for p in ph]})


def verify_linear(spec: object, g: object) -> dict[str, object]:
    p = normalize_linear(spec)
    n = p["qubits"]
    terms: Terms = {}
    work = 0
    _add(terms, 0, p["global_phase"], 8)
    for mask, k in p["phases"]:
        bits = list(indices(mask))
        part = len(bits)
        work += part + part * (part - 1) // 2 + part * (part - 1) * (part - 2) // 6
        if work > MAX_PHASE_WORK:
            raise ValueError("phase expansion budget")
        for a in (1, 2, 3):
            coeff = k * (-2) ** (a - 1)
            if coeff % 8:
                for subset in combinations(bits, a):
                    _add(terms, sum(1 << (j + 1) for j in subset), coeff, 8)
    expect = (
        tuple((r << 1) | ((p["offset"] >> i) & 1) for i, r in enumerate(p["rows"])),
        tuple(sorted(terms.items())),
    )
    if monomial_signature(n, g) != expect:
        raise ValueError("mathematical target mismatch")
    return {
        "status": "EXACT_AFFINE_PHASE_TARGET",
        "qubits": n,
        "problem_sha256": digest(p),
        "circuit_sha256": digest([n, g]),
        "phase_monomials": len(terms),
    }


def _pullback_z(q: int, frame: Sequence[Gate]) -> Pauli:
    """Signed C^dag Z_q C by conjugating a single Pauli, not a dense matrix."""
    x = 0
    z = 1 << q
    s = 0
    for op, *qs in _clifford_native(inverse(frame)):
        if op.startswith("G"):
            continue
        a = qs[0]
        A = 1 << a
        xa = int(bool(x & A))
        za = int(bool(z & A))
        if op == "H":
            s ^= xa & za
            x ^= A * (xa ^ za)
            z ^= A * (xa ^ za)
        elif op == "S":
            s ^= xa & za
            z ^= A * xa
        elif op == "SDG":
            s ^= xa & (za ^ 1)
            z ^= A * xa
        elif op == "X":
            s ^= za
        elif op == "Z":
            s ^= xa
        elif op == "Y":
            s ^= xa ^ za
        elif op == "CX":
            B = 1 << qs[1]
            xb = int(bool(x & B))
            zb = int(bool(z & B))
            s ^= xa & zb & (xb ^ za ^ 1)
            x ^= B * xa
            z ^= A * zb
    return x, z, s


def mixed_equal(n: int, source: object, candidate: object) -> dict[str, object]:
    """Sufficient scalable exact Clifford+T equality test.
    Pull all T rotations of B^dag A to its input, preserving signed global
    phase. Cancel equal rotations across commuting Paulis. If residuals are
    diagonal and their mod-8 polynomial is Clifford, the trailing Clifford
    must equal their exact inverse (including scalar). Other mixed cases
    are unsupported, never certified merely by numerical similarity.
    """
    a = validate(n, source)
    b = validate(n, candidate)
    delta = a + inverse(b)
    if len(delta) > MAX_GATES:
        raise ValueError("comparison gate budget")
    frame: list[Gate] = []
    rot: list[Pauli] = []
    gp = 0
    work = 0
    scans = 0
    for op, *q in delta:
        if op not in ("T", "TDG"):
            frame.append(cast(Gate, (op, *q)))
            continue
        work += len(frame)
        if work > 2000000 or len(rot) > 4096:
            raise ValueError("mixed pullback budget")
        x, z, s = _pullback_z(q[0], frame)
        k = 1 if op == "T" else 7
        if s:
            gp = (gp + k) % 8
            k = (-k) % 8
        for i in range(len(rot) - 1, -1, -1):
            u, v, part = rot[i]
            scans += 1
            if scans > 2000000:
                raise ValueError("commutation scan budget")
            if (u, v) == (x, z):
                k = (k + part) % 8
                if k:
                    rot[i] = (x, z, k)
                else:
                    rot.pop(i)
                break
            if ((x & v).bit_count() + (z & u).bit_count()) & 1:
                rot.append((x, z, k))
                break
        else:
            rot.append((x, z, k))
    if any(x for x, z, k in rot):
        raise ValueError("non-diagonal residual Pauli rotations")
    terms: Terms = {}
    _add(terms, 0, gp, 8)
    work = 0
    for _x, z, k in rot:
        bits = list(indices(z))
        part = len(bits)
        work += part + part * (part - 1) // 2 + part * (part - 1) * (part - 2) // 6
        if work > MAX_PHASE_WORK:
            raise ValueError("mixed phase expansion budget")
        for d in (1, 2, 3):
            c = k * (-2) ** (d - 1)
            if c % 8:
                for tt in combinations(bits, d):
                    _add(terms, sum(1 << j for j in tt), c, 8)
    invdiag: list[Gate] = []
    for mask, k in terms.items():
        qs = list(indices(mask))
        k = (-k) % 8
        if not qs:
            invdiag.append(("G" + str(k),))
        elif len(qs) == 1 and k in (2, 4, 6):
            invdiag.append(({2: "S", 4: "Z", 6: "SDG"}[k], qs[0]))
        elif len(qs) == 2 and k == 4:
            invdiag.append(("CZ", qs[0], qs[1]))
        else:
            raise ValueError("non-Clifford residual phase polynomial")
    p = clifford_equal(n, frame, invdiag)
    return {
        "method": "EXACT_MIXED_PAULI_PULLBACK_AND_CLIFFORD_RESIDUAL",
        "width": n,
        "residual_rotations": len(rot),
        "residual_monomials": len(terms),
        "global_phase_exponent": 0,
        "source_sha256": digest([n, a]),
        "candidate_sha256": digest([n, b]),
        "clifford_residual": p,
    }
