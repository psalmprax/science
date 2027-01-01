"""Audit-only stabilizer distance and Clifford encoder subspace checks."""

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations, product
from typing import TypedDict

from .omega_qdc_certificate import digest
from .omega_qdc_scalable import CLIFFORD, Pauli, tableau, validate


class CodeCertificate(TypedDict):
    status: str
    n: int
    k: int
    distance: int | None
    lower_bound: int
    logical_witness: int | None
    errors_examined: int
    check_weight: int
    code_sha256: str


def basis(rows: Iterable[int]) -> dict[int, int]:
    p: dict[int, int] = {}
    for r in rows:
        while r:
            j = r.bit_length() - 1
            if j in p:
                r ^= p[j]
            else:
                p[j] = r
                break
    return p


def contained(v: int, p: Mapping[int, int]) -> bool:
    while v:
        j = v.bit_length() - 1
        if j not in p:
            return False
        v ^= p[j]
    return True


def symplectic(n: int, a: int, b: int) -> int:
    mask = (1 << n) - 1
    return (((a & mask) & (b >> n)).bit_count() + ((a >> n) & (b & mask)).bit_count()) & 1


def verify_code(n: int, checks: Sequence[int], max_distance: int = 4) -> CodeCertificate:
    if (
        type(n) is not int
        or not 3 <= n <= 16
        or not isinstance(checks, (list, tuple))
        or not 1 <= len(checks) < n
        or any(type(r) is not int or not 0 < r < 1 << (2 * n) for r in checks)
        or type(max_distance) is not int
        or not 1 <= max_distance <= 4
    ):
        raise ValueError("stabilizer bounds")
    p = basis(checks)
    if len(p) != len(checks) or any(symplectic(n, a, b) for a, b in combinations(checks, 2)):
        raise ValueError("dependent or anticommuting stabilizers")
    tested = 0
    distance = None
    witness = None
    for w in range(1, max_distance + 1):
        for support in combinations(range(n), w):
            for axes in product((1, 2, 3), repeat=w):
                e = sum(
                    ((a & 1) << i) | ((a >> 1) << (n + i))
                    for i, a in zip(support, axes, strict=False)
                )
                tested += 1
                if not any(symplectic(n, e, r) for r in checks) and not contained(e, p):
                    distance = w
                    witness = e
                    break
            if witness is not None:
                break
        if witness is not None:
            break
    mask = (1 << n) - 1
    return {
        "status": "EXACT_DISTANCE" if distance is not None else "EXACT_DISTANCE_LOWER_BOUND",
        "n": n,
        "k": n - len(checks),
        "distance": distance,
        "lower_bound": distance if distance is not None else max_distance + 1,
        "logical_witness": witness,
        "errors_examined": tested,
        "check_weight": sum(((r & mask) | (r >> n)).bit_count() for r in checks),
        "code_sha256": digest([n, checks]),
    }


def _pmul(n: int, a: Pauli, b: Pauli) -> Pauli:
    # Signed tensor product I,X,Y,Z represented x,z and exponent of i.
    x, z, e = a
    y, w, f = b
    # P(x,z)=i^popcount(x&z) X^x Z^z, then Z^z X^y sign.
    v = (
        e
        + f
        + (x & z).bit_count()
        + (y & w).bit_count()
        + 2 * (z & y).bit_count()
        - ((x ^ y) & (z ^ w)).bit_count()
    ) % 4
    return x ^ y, z ^ w, v


def verify_graph_encoder(
    n: int,
    edges: Sequence[Sequence[int]],
    word: int,
    checks: Sequence[int],
    logical_wire: int,
    g: object,
) -> dict[str, object]:
    if (
        type(n) is not int
        or not 3 <= n <= 16
        or type(word) is not int
        or not 0 < word < 1 << n
        or type(logical_wire) is not int
        or not 0 <= logical_wire < n
        or not word >> logical_wire & 1
        or len(checks) != n - 1
    ):
        raise ValueError("graph specification")
    if (
        not isinstance(edges, (tuple, list))
        or any(
            not isinstance(e, (list, tuple))
            or len(e) != 2
            or any(type(i) is not int or not 0 <= i < n for i in e)
            or e[0] >= e[1]
            for e in edges
        )
        or len({tuple(e) for e in edges}) != len(edges)
    ):
        raise ValueError("graph edges")
    q = verify_code(n, checks)
    circuit = validate(n, g)
    if any(op not in CLIFFORD for op, *_ in circuit):
        raise ValueError("non-Clifford encoder")
    rows = tableau(n, circuit)
    adj = [0] * n
    for a, b in edges:
        adj[a] |= 1 << b
        adj[b] |= 1 << a
    # Independent reference graph stabilizers K_i = X_i Z_neighbors, +1.
    graph_generators = [(1 << i, adj[i], 0) for i in range(n)]

    # For graph codes, stabilizer products have x mask orthogonal to word.
    def graph_member(x: int, z: int, s: int) -> bool:
        if (x & word).bit_count() & 1:
            return False
        expect = (0, 0, 0)
        for i in range(n):
            if x >> i & 1:
                expect = _pmul(n, expect, graph_generators[i])
        return expect == (x, z, 2 * s)

    encoded = [rows[n + i] for i in range(n) if i != logical_wire]
    unsigned = [x | (z << n) for x, z, _ in encoded]
    p = basis(checks)
    if (
        len(basis(unsigned)) != n - 1
        or not all(contained(v, p) for v in unsigned)
        or not all(graph_member(*r) for r in encoded)
    ):
        raise ValueError("wrong signed encoding subspace")
    # Expected logical basis: |G> and Z^word |G>. Logical Z=K_p; X=Z^word.
    # Verify exact Pauli images up to stabilizer products, including + sign.
    lx = rows[logical_wire]
    lz = rows[n + logical_wire]
    for actual, desired in ((lx, (0, word, 0)), (lz, graph_generators[logical_wire])):
        diff = _pmul(n, (actual[0], actual[1], 2 * actual[2]), desired)
        if diff[2] & 1 or not graph_member(diff[0], diff[1], diff[2] // 2):
            raise ValueError("logical Pauli sign or image")
    return {
        **q,
        "encoder_status": "EXACT_SIGNED_STABILIZER_SUBSPACE_AND_LOGICAL_PAULIS",
        "encoder_sha256": digest([n, circuit]),
        "logical_wire": logical_wire,
        "checks": list(checks),
        "edges": [list(e) for e in edges],
        "word": word,
    }
