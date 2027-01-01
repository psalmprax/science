"""Independent exact certificate for projected accumulator and phase contracts."""

from collections.abc import Sequence
from typing import TypeAlias, TypedDict

from apedp_dyn.omega_field_isotopy_certificate import rank

Tensor: TypeAlias = Sequence[Sequence[int]]
Gate: TypeAlias = tuple[str] | tuple[str, int] | tuple[str, int, int] | tuple[str, int, int, int]


class CollisionReceipt(TypedDict):
    status: str
    left_basis: int
    right_mask: int
    full_difference: int
    cost: int


def verify_projection(
    T: Tensor, rows: Sequence[int], terms: Sequence[tuple[int, int, int]]
) -> dict[str, str | int]:
    n = len(T)
    k = len(rows)
    if any(len(r) != n or any(not 0 <= z < 1 << n for z in r) for r in T):
        raise ValueError("tensor")
    if not rows or any(not 0 < x < 1 << n for x in rows) or rank(rows) != k:
        raise ValueError("projection rows")
    if any(
        len(t) != 3 or not 0 < t[0] < 1 << n or not 0 < t[1] < 1 << n or not 0 < t[2] < 1 << k
        for t in terms
    ):
        raise ValueError("term")
    for i in range(n):
        for j in range(n):
            expected = sum(((r & T[i][j]).bit_count() & 1) << k0 for k0, r in enumerate(rows))
            actual = 0
            for a, b, o in terms:
                if a >> i & 1 and b >> j & 1:
                    actual ^= o
            if expected != actual:
                raise ValueError("projected tensor mismatch")
    return {
        "status": "EXACT_PROJECTED_BILINEAR_MAP",
        "basis_pairs": n * n,
        "width": 2 * n + k,
        "ccx": len(terms),
        "projection_rank": k,
    }


def phase_matrix(T: Tensor, row: int) -> tuple[tuple[int, int], ...]:
    """Independent target-free phase representation using physical-basis CZs."""
    n = len(T)
    if not 0 < row < 1 << n:
        raise ValueError("row")
    return tuple((i, j) for i in range(n) for j in range(n) if (row & T[i][j]).bit_count() & 1)


def verify_phase(T: Tensor, row: int, cz: Sequence[tuple[int, int]]) -> dict[str, str | int]:
    if len(set(cz)) != len(cz) or set(cz) != set(phase_matrix(T, row)):
        raise ValueError("phase mismatch")
    return {
        "status": "EXACT_BASIS_PHASE_POLYNOMIAL",
        "basis_pairs": len(T) ** 2,
        "width": 2 * len(T),
        "ccx": 0,
        "cz": len(cz),
    }


def verify_compiled(
    T: Tensor, rows: Sequence[int], gates: Sequence[Gate], phase: bool = False
) -> dict[str, object]:
    """Independent ANF of every wire and relative phase, all arbitrary inputs."""
    n = len(T)
    k = len(rows)
    width = 2 * n + (0 if phase else k)
    if phase and k != 1:
        raise ValueError("scalar phase only")
    v = [{1 << j} for j in range(width)]
    phi: set[int] = set()

    def product(a: set[int], b: set[int]) -> set[int]:
        z: set[int] = set()
        for x in a:
            for y in b:
                m = x | y
                if m in z:
                    z.remove(m)
                else:
                    z.add(m)
        return z

    counts = {"CX": 0, "CCX": 0, "CZ": 0}
    for op, *q in gates:
        if (
            op not in counts
            or len(q) != (3 if op == "CCX" else 2)
            or len(set(q)) != len(q)
            or any(not 0 <= j < width for j in q)
        ):
            raise ValueError("gate")
        counts[op] += 1
        if op == "CX":
            v[q[1]] ^= v[q[0]]
        elif op == "CCX":
            v[q[2]] ^= product(v[q[0]], v[q[1]])
        else:
            phi ^= product(v[q[0]], v[q[1]])
    expected = [{1 << j} for j in range(width)]
    ep: set[int] = set()
    for r, row in enumerate(rows):
        for i in range(n):
            for j in range(n):
                if (row & T[i][j]).bit_count() & 1:
                    m = (1 << i) | (1 << (n + j))
                    if phase:
                        ep.add(m)
                    else:
                        expected[2 * n + r].add(m)
    if v != expected or phi != ep:
        raise ValueError("compiled arbitrary-input or phase mismatch")
    return {
        "status": "EXACT_COMPILED_ANF_AND_PHASE",
        "width": width,
        "counts": counts,
        "basis_pairs": n * n,
    }


def verify_measurement_uncompute(
    T: Tensor, rows: Sequence[int], gates: Sequence[Gate]
) -> dict[str, object]:
    """Branchwise exact phase cancellation on the clean-product subspace.

    Arbitrary input superpositions, symbolic independent measurement outcomes.
    Never treats a general dirty target as a product register.
    """
    n = len(T)
    k = len(rows)
    width = 2 * n + k
    if not rows or any(not 0 < x < 1 << n for x in rows) or rank(rows) != k:
        raise ValueError("projection rows")
    v = [{1 << j} for j in range(2 * n)] + [set() for _ in rows]
    for i in range(n):
        for j in range(n):
            for r, row in enumerate(rows):
                if (T[i][j] & row).bit_count() & 1:
                    v[2 * n + r].add((1 << i) | (1 << (n + j)))
    phi: set[int] = set()
    observed: set[int] = set()
    counts = {"CX": 0, "HMR": 0, "IF_CZ": 0}

    def prod(a: set[int], b: set[int]) -> set[int]:
        z: set[int] = set()
        for x in a:
            for y in b:
                m = x | y
                if m in z:
                    z.remove(m)
                else:
                    z.add(m)
        return z

    for op, *q in gates:
        if op not in counts:
            raise ValueError("gate")
        counts[op] += 1
        if op == "HMR":
            if len(q) != 2 or not 2 * n <= q[0] < width or q[1] != q[0] - 2 * n or q[1] in observed:
                raise ValueError("measurement")
            observed.add(q[1])
            phi ^= prod(v[q[0]], {1 << (width + q[1])})
            v[q[0]] = set()
        elif op == "CX":
            if len(q) != 2 or len(set(q)) != 2 or any(not 0 <= b < 2 * n for b in q):
                raise ValueError("CX")
            v[q[1]] ^= v[q[0]]
        else:
            if (
                len(q) != 3
                or q[0] == q[1]
                or any(not 0 <= b < 2 * n for b in q[:2])
                or q[2] not in observed
            ):
                raise ValueError("phase correction")
            phi ^= prod(prod(v[q[0]], v[q[1]]), {1 << (width + q[2])})
    if (
        observed != set(range(k))
        or phi
        or v != [{1 << j} for j in range(2 * n)] + [set() for _ in rows]
    ):
        raise ValueError("restoration or branch phase mismatch")
    return {
        "status": "EXACT_BRANCHWISE_CLEAN_PRODUCT_UNCOMPUTE",
        "width": width,
        "counts": counts,
        "ccx": 0,
        "precondition": "target equals projected product",
        "symbolic_measurement_bits": k,
        "basis_pairs": n * n,
    }


def verify_collision(
    T: Tensor, rows: Sequence[int], receipt: CollisionReceipt
) -> dict[str, str | int]:
    """Check a concrete omitted-information witness independently."""
    n = len(T)
    if receipt["status"] != "MINIMUM_WITHIN_PROBE_FAMILY":
        raise ValueError("no witness")
    i, b = receipt["left_basis"], receipt["right_mask"]
    if not 0 <= i < n or not 0 < b < 1 << n:
        raise ValueError("witness domain")
    z = 0
    for j in range(n):
        if b >> j & 1:
            z ^= T[i][j]
    if (
        not z
        or z != receipt["full_difference"]
        or any((r & z).bit_count() & 1 for r in rows)
        or b.bit_count() != receipt["cost"]
    ):
        raise ValueError("witness mismatch")
    return {
        "status": "EXACT_COUNTEREXAMPLE_TO_FULL_PRODUCT_EQUIVALENCE",
        "cost": b.bit_count(),
        "difference": z,
    }
