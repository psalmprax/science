"""Audit-only finite models: rational product formula, lattice flags,
determinantal-divisibility rank bounds, truncated Witt ghost identities and GF
coordinate maps. These are classical finite analogues, NOT an absolute shtuka.
"""

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations
from math import isqrt, prod
from typing import TypedDict

from .omega_field_isotopy_certificate import gcd, product, rank
from .omega_qdc_certificate import digest

Matrix = list[list[int]]
GateSequence = Sequence[Sequence[int]]
TensorTerms = Sequence[Sequence[int]]


class NormalBasis(TypedDict):
    columns: list[int]
    generator: int
    from_normal: GateSequence
    to_normal: GateSequence


class SquareChain(TypedDict):
    polynomial: int
    normal: NormalBasis
    exponents: list[int]
    cycle_shift: int
    poly_stages: GateSequence
    poly_fused: GateSequence


class SupportCertificate(TypedDict):
    support: list[list[int]]
    locator: list[int]


class FrobeniusMultiplyCertificate(TypedDict):
    polynomial: int
    power: int
    squaring: SquareChain
    baseline_terms: TensorTerms
    fused_terms: TensorTerms
    ccx: int
    fused_cnot: int
    baseline_cnot: int
    normal_explicit_cnot: int


class DynamicsCertificate(TypedDict):
    matrix: Matrix
    gauge: Matrix
    transformed: Matrix
    inverse: Matrix
    original_path: Matrix
    transformed_path: Matrix


class ShortBasisCertificate(TypedDict):
    basis: Matrix
    transform: Matrix


def prime(p: object) -> bool:
    return type(p) is int and 2 <= p <= 10**7 and all(p % d for d in range(2, isqrt(p) + 1))


def rank_q(A: Sequence[Sequence[int | Fraction]]) -> int:
    a = [[Fraction(x) for x in r] for r in A]
    n = len(a)
    k = 0
    for j in range(len(a[0])):
        i = next((i for i in range(k, n) if a[i][j]), None)
        if i is None:
            continue
        a[k], a[i] = a[i], a[k]
        p = a[k][j]
        a[k] = [x / p for x in a[k]]
        for i in range(k + 1, n):
            v = a[i][j]
            a[i] = [x - v * y for x, y in zip(a[i], a[k], strict=False)]
        k += 1
    return k


def determinant(A: Matrix) -> int:
    a = [[Fraction(x) for x in r] for r in A]
    d = Fraction(1)
    for k in range(len(a)):
        i = next((i for i in range(k, len(a)) if a[i][k]), None)
        if i is None:
            return 0
        if i != k:
            a[i], a[k] = a[k], a[i]
            d = -d
        p = a[k][k]
        d *= p
        for i in range(k + 1, len(a)):
            q = a[i][k] / p
            a[i] = [x - q * y for x, y in zip(a[i], a[k], strict=False)]
    if d.denominator != 1:
        raise ValueError("integer determinant")
    return int(d)


def check_places(a: int, b: int, places: dict[int, int]) -> dict[str, object]:
    if (
        type(a) is not int
        or type(b) is not int
        or not a
        or not b
        or not isinstance(places, dict)
        or any(not prime(p) or type(e) is not int or not -64 <= e <= 64 for p, e in places.items())
    ):
        raise ValueError("place data")
    q = Fraction(a, b)
    z = prod((Fraction(p) ** e for p, e in places.items()), start=Fraction(1))
    if z != abs(q):
        raise ValueError("product formula mismatch")
    return {
        "abs_rational": [abs(q.numerator), q.denominator],
        "multiplicative_height": max(abs(q.numerator), q.denominator),
        "places": sorted(places.items()),
    }


def lattice_flag(A: Matrix, places: Sequence[int]) -> dict[str, object]:
    """Nested span of the first j columns. Index of saturated sublattice =
    gcd of maximal minors at each j, independently computed exactly."""
    if (
        not isinstance(A, list)
        or not 1 <= len(A) <= 7
        or any(
            not isinstance(r, list)
            or len(r) != len(A)
            or any(type(x) is not int or abs(x) > 10**6 for x in r)
            for r in A
        )
    ):
        raise ValueError("lattice matrix")
    if not determinant(A) or any(not prime(p) for p in places) or len(set(places)) != len(places):
        raise ValueError("flag dimensions or places")
    ds = []
    local = []
    for j in range(1, len(A) + 1):
        d = 0
        for rows in combinations(A, j):
            d = __import__("math").gcd(d, determinant([r[:j] for r in rows]))
        ds.append(abs(d))
        vs = []
        for p in places:
            v = 0
            while d % p == 0:
                d //= p
                v += 1
            vs.append(v)
        local.append(vs)
    return {
        "dimension": len(A),
        "determinantal_indices": ds,
        "primes": list(places),
        "local_indices": local,
        "determinant": determinant(A),
        "matrix_sha256": digest(A),
    }


def rank_obstruction(T: Matrix, A: Matrix, p: int, k: int) -> dict[str, object]:
    if (
        not prime(p)
        or type(k) is not int
        or not 1 <= k <= 64
        or not isinstance(T, list)
        or not 1 <= len(T) <= 32
        or not isinstance(A, list)
        or len(T) != len(A)
    ):
        raise ValueError("matrix dimensions")
    n = len(T[0])
    if not 1 <= n <= 32 or any(
        len(r) != n or any(type(x) is not int or abs(x).bit_length() > 512 for x in r)
        for r in T + A
    ):
        raise ValueError("matrix entries")
    q = p**k
    if any((x - y) % q for r, s in zip(T, A, strict=False) for x, y in zip(r, s, strict=False)):
        raise ValueError("not congruent")
    r = rank_q(A)
    B = max(sum(abs(x) for x in row) for row in T)
    # Any R-minor is divisible by q**max(0,R-r); absolute value <= B**R.
    # Monotonicity not needed: exclude every possible rank individually.
    valid = [R for R in range(min(len(T), n) + 1) if q ** max(0, R - r) <= B**R]
    return {
        "method": "DETERMINANT_DIVISIBILITY_ROW_L1",
        "reference_rank": r,
        "row_norm_bound": B,
        "modulus": q,
        "rank_upper": max(valid),
        "matrix_sha256": digest([T, A]),
    }


def verify_witt(
    a: Sequence[int], b: Sequence[int], p: int, op: str, c: Sequence[int]
) -> dict[str, object]:
    if (
        p not in (2, 3, 5)
        or op not in ("add", "mul")
        or not 1 <= len(a) == len(b) == len(c) <= 4
        or any(type(x) is not int or abs(x).bit_length() > 1024 for x in (*a, *b, *c))
    ):
        raise ValueError("Witt bounds")
    for j in range(len(a)):

        def w(v: Sequence[int], j: int = j) -> int:
            return sum(p**i * v[i] ** (p ** (j - i)) for i in range(j + 1))

        if w(c) != (w(a) + w(b) if op == "add" else w(a) * w(b)):
            raise ValueError("Witt ghost mismatch")
    return {
        "method": "EXACT_INTEGER_WITT_GHOST",
        "p": p,
        "coordinates": len(a),
        "sha256": digest([a, b, p, op, c]),
    }


def verify_square_chain(r: SquareChain) -> dict[str, object]:
    p = r["polynomial"]
    n = p.bit_length() - 1
    if not 2 <= n <= 16 or p & 1 != 1:
        raise ValueError("polynomial")
    v = 2
    for j in range(1, n + 1):
        v = product(v, v, p)
        if j <= n // 2 and n % j == 0 and gcd(v ^ 2, p) != 1:
            raise ValueError("not field")
    if v != 2:
        raise ValueError("not field")
    c = r["normal"]["columns"]
    a = r["normal"]["generator"]
    if (
        len(c) != n
        or c[0] != a
        or any(type(x) is not int or not 0 < x < 1 << n for x in c)
        or rank(c) != n
        or any(product(x, x, p) != c[(i + 1) % n] for i, x in enumerate(c))
    ):
        raise ValueError("normal basis")
    es = r["exponents"]
    if not 1 <= len(es) <= 64 or any(type(k) is not int or not 0 <= k <= 512 for k in es):
        raise ValueError("powers")
    shift = sum(es) % n
    if shift != r["cycle_shift"]:
        raise ValueError("rotation")

    def gates(x: int, g: GateSequence) -> int:
        if len(g) > 100000:
            raise ValueError("cnot cap")
        for u, v in g:
            if (
                type(u) is not int
                or type(v) is not int
                or not 0 <= u < n
                or not 0 <= v < n
                or u == v
            ):
                raise ValueError("cnot")
            x ^= ((x >> u) & 1) << v
        return x

    for i in range(n):
        x = 1 << i
        if (
            gates(x, r["normal"]["from_normal"]) != c[i]
            or gates(c[i], r["normal"]["to_normal"]) != x
        ):
            raise ValueError("basis transition")
        y = x
        for _ in range(shift):
            y = product(y, y, p)
        z = gates(x, r["normal"]["to_normal"])
        z = ((z << shift) | (z >> (n - shift))) & ((1 << n) - 1)
        if gates(z, r["normal"]["from_normal"]) != y or any(
            gates(x, stage) != y for stage in (r["poly_stages"], r["poly_fused"])
        ):
            raise ValueError("round trip or Frobenius mismatch")
    return {
        "method": "EXACT_GF2_BASIS_TRANSITION",
        "basis_vectors": n,
        "roundtrip": True,
        "fused_cnot": len(r["poly_fused"]),
        "staged_cnot": len(r["poly_stages"]),
        "normal_cnot": len(r["normal"]["from_normal"]) + len(r["normal"]["to_normal"]),
        "permutation_shift": shift,
        "sha256": digest(r),
    }


def verify_support(p: int, s: list[int], t: int, r: SupportCertificate) -> dict[str, object]:
    n = p.bit_length() - 1
    if (
        type(t) is not int
        or not 1 <= t <= 64
        or len(s) != 2 * t
        or not 2 <= n <= 12
        or any(type(x) is not int or not 0 <= x < 1 << n for x in s)
    ):
        raise ValueError("support domain")
    if not p & 1:
        raise ValueError("not field")
    v = 2
    for j in range(1, n + 1):
        v = product(v, v, p)
        if j <= n // 2 and n % j == 0 and gcd(v ^ 2, p) != 1:
            raise ValueError("not field")
    if v != 2:
        raise ValueError("not field")
    q = r["support"]
    C = r["locator"]
    if (
        not isinstance(q, list)
        or len(q) > t
        or len(C) != len(q) + 1
        or C[0] != 1
        or any(type(x) is not int or not 0 <= x < 1 << n for x in C)
    ):
        raise ValueError("locator shape")
    if any(
        len(z) != 2 or any(type(x) is not int or not 0 < x < 1 << n for x in z) for z in q
    ) or len({x for x, y in q}) != len(q):
        raise ValueError("support values")
    # Prove supplied C is product of (1+x Z); separately recompute every syndrome.
    L = [1]
    syndromes = [0] * len(s)
    for x, y in q:
        M = [*L, 0]
        for j, a in enumerate(L):
            M[j + 1] ^= product(a, x, p)
        L = M
        z = y
        for j in range(len(s)):
            z = product(z, x, p)
            syndromes[j] ^= z
    if L != C or syndromes != s:
        raise ValueError("support or locator mismatch")
    return {
        "method": "EXACT_LEGAL_SYNDROME_SUPPORT",
        "weight": len(q),
        "syndromes": len(s),
        "uniqueness": "Vandermonde injectivity for weight <= t and 2t moments",
        "sha256": digest([p, s, t, r]),
    }


def verify_definition(
    n: int, source_terms: Sequence[int], proposed: Sequence[int]
) -> dict[str, object]:
    if not 1 <= n <= 128 or any(
        type(x) is not int or not 0 <= x < 1 << n for x in [*source_terms, *proposed]
    ):
        raise ValueError("terms")
    from collections import Counter

    def norm(z: Sequence[int]) -> list[int]:
        return sorted(x for x, c in Counter(z).items() if c % 2)

    if norm(source_terms) != norm(proposed):
        raise ValueError("symbolic definition mismatch")
    return {
        "method": "EXACT_ANF_COEFFICIENTS",
        "terms": norm(proposed),
        "sha256": digest([n, source_terms, proposed]),
    }


def verify_frobenius_multiply(r: FrobeniusMultiplyCertificate) -> dict[str, object]:
    p = r["polynomial"]
    k = r["power"]
    n = p.bit_length() - 1
    if (
        n != 12
        or type(k) is not int
        or not 0 <= k < n
        or r["squaring"]["polynomial"] != p
        or r["squaring"]["exponents"] != [k]
    ):
        raise ValueError("GF12 parameters")
    verify_square_chain(r["squaring"])
    terms = r["baseline_terms"]
    fused = r["fused_terms"]
    if any(
        not 1 <= len(ts) <= 144
        or any(len(z) != 3 or any(type(x) is not int or not 0 < x < 1 << n for x in z) for z in ts)
        for ts in (terms, fused)
    ):
        raise ValueError("tensor terms")

    def eval_terms(ts: TensorTerms, i: int, j: int) -> int:
        z = 0
        for a, b, c in ts:
            if a >> i & 1 and b >> j & 1:
                z ^= c
        return z

    for i in range(n):
        x = 1 << i
        for _ in range(k):
            x = product(x, x, p)
        for j in range(n):
            if eval_terms(terms, i, j) != product(1 << i, 1 << j, p) or eval_terms(
                fused, i, j
            ) != product(x, 1 << j, p):
                raise ValueError("basis product mismatch")

    def cost(ts: TensorTerms) -> int:
        return sum(2 * (a.bit_count() + b.bit_count() + c.bit_count() - 3) for a, b, c in ts)

    if (
        r["ccx"] != len(terms)
        or len(terms) != len(fused)
        or r["fused_cnot"] != cost(fused)
        or r["baseline_cnot"] != cost(terms) + 2 * len(r["squaring"]["poly_fused"])
        or r["normal_explicit_cnot"]
        != cost(terms) + 4 * len(r["squaring"]["normal"]["from_normal"])
    ):
        raise ValueError("resource mismatch")
    return {
        "method": "EXACT_FROBENIUS_FUSED_BASIS_PRODUCTS",
        "basis_products": 2 * n * n,
        "sha256": digest(r),
    }


def verify_dynamics(r: DynamicsCertificate, primes: Sequence[int]) -> dict[str, object]:
    a, b, c, d = r["matrix"], r["gauge"], r["transformed"], r["inverse"]
    n = len(a)
    if (
        not 1 <= n <= 8
        or any(
            len(m) != n or any(len(row) != n or any(type(x) is not int for x in row) for row in m)
            for m in (a, b, c, d)
        )
        or any(not prime(p) for p in primes)
    ):
        raise ValueError("dynamics dimensions")

    def mm(A: Matrix, B: Matrix) -> Matrix:
        return [
            [sum(x * y for x, y in zip(row, col, strict=False)) for col in zip(*B, strict=False)]
            for row in A
        ]

    ident = [[int(i == j) for j in range(n)] for i in range(n)]
    if mm(b, d) != ident or mm(d, b) != ident or mm(b, a) != mm(c, b):
        raise ValueError("gauge conjugation mismatch")
    x = r["original_path"]
    y = r["transformed_path"]
    if not 2 <= len(x) == len(y) <= 129 or any(
        len(v) != n or any(type(z) is not int for z in v) for v in x + y
    ):
        raise ValueError("path shape")

    def mv(A: Matrix, x: list[int]) -> list[int]:
        return [sum(u * v for u, v in zip(row, x, strict=False)) for row in A]

    for i, (u, v) in enumerate(zip(x, y, strict=False)):
        if mv(b, u) != v or (i and (mv(a, x[i - 1]) != u or mv(c, y[i - 1]) != v)):
            raise ValueError("trajectory mismatch")
        for p in primes:
            if [z % p for z in mv(b, [z % p for z in u])] != [z % p for z in v]:
                raise ValueError("local trajectory mismatch")
    return {
        "method": "EXACT_INTEGER_CONJUGACY_AND_LOCAL_TRAJECTORY",
        "steps": len(x) - 1,
        "primes": list(primes),
        "sha256": digest(r),
    }


def verify_short_basis(old: Matrix, r: ShortBasisCertificate) -> dict[str, object]:
    a, b = r["basis"]
    u, v = r["transform"]
    if (
        len(old) != 2
        or not 2 <= len(old[0]) == len(old[1]) == len(a) == len(b) <= 8
        or len(u) != len(v) != 2
        or any(type(x) is not int for row in [*old, a, b, u, v] for x in row)
    ):
        raise ValueError("lattice basis")
    if abs(u[0] * v[1] - u[1] * v[0]) != 1 or rank_q(old) != 2:
        raise ValueError("unimodular or rank")
    for row, t in zip((a, b), (u, v), strict=False):
        if row != [t[0] * x + t[1] * y for x, y in zip(*old, strict=False)]:
            raise ValueError("basis transform")
    aa = sum(x * x for x in a)
    bb = sum(x * x for x in b)
    ab = sum(x * y for x, y in zip(a, b, strict=False))
    if aa > bb or 2 * abs(ab) > aa:
        raise ValueError("not Gauss reduced")
    return {
        "method": "EXACT_RANK_TWO_GAUSS_REDUCTION",
        "before_squared_norms": [sum(x * x for x in row) for row in old],
        "after_squared_norms": [aa, bb],
        "sha256": digest([old, r]),
    }
