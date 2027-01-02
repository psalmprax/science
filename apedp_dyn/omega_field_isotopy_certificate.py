"""Independent basis-pair and irreducibility proof. No search-engine import."""

from collections.abc import Iterable, Sequence
from typing import TypedDict

Tensor = Sequence[Sequence[int]]


class FieldIsotopy(TypedDict):
    degree: int
    polynomial: int
    left_to_poly: Sequence[int]
    right_to_poly: Sequence[int]
    poly_to_out: Sequence[int]


class IsotopyReceipt(TypedDict):
    status: str
    degree: int
    basis_pairs: int
    irreducible_polynomial: int


class TermsReceipt(TypedDict):
    status: str
    basis_pairs: int
    rank: int


def rem(a: int, b: int) -> int:
    if not b:
        raise ValueError("zero polynomial")
    while a.bit_length() >= b.bit_length():
        a ^= b << (a.bit_length() - b.bit_length())
    return a


def gcd(a: int, b: int) -> int:
    while b:
        a, b = b, rem(a, b)
    return a


def product(a: int, b: int, p: int) -> int:
    z = 0
    for i in range(b.bit_length()):
        if b >> i & 1:
            z ^= a << i
    return rem(z, p)


def apply(cols: Iterable[int], x: int) -> int:
    z = 0
    for i, c in enumerate(cols):
        if x >> i & 1:
            z ^= c
    return z


def rank(cols: Iterable[int]) -> int:
    b: dict[int, int] = {}
    for x in cols:
        while x:
            k = x.bit_length() - 1
            if k in b:
                x ^= b[k]
            else:
                b[k] = x
                break
    return len(b)


def verify(T: Tensor, c: FieldIsotopy) -> IsotopyReceipt:
    n = len(T)
    p = c["polynomial"]
    if c["degree"] != n or p.bit_length() != n + 1 or not p & 1:
        raise ValueError("degree")
    x = 2
    for i in range(1, n + 1):
        x = product(x, x, p)
        if i <= n // 2 and n % i == 0 and gcd(x ^ 2, p) != 1:
            raise ValueError("reducible")
    if x != 2:
        raise ValueError("Frobenius")
    a, b, o = c["left_to_poly"], c["right_to_poly"], c["poly_to_out"]
    if any(len(v) != n or any(not 0 <= x < 1 << n for x in v) or rank(v) != n for v in (a, b, o)):
        raise ValueError("basis")
    for i in range(n):
        for j in range(n):
            if apply(o, product(a[i], b[j], p)) != T[i][j]:
                raise ValueError("tensor mismatch")
    return {
        "status": "EXACT_FIELD_ISOTOPY",
        "degree": n,
        "basis_pairs": n * n,
        "irreducible_polynomial": p,
    }


def verify_terms(T: Tensor, terms: Sequence[Sequence[int]]) -> TermsReceipt:
    n = len(T)
    if any(len(t) != 3 or any(not 0 < x < 1 << n for x in t) for t in terms):
        raise ValueError("term")
    for i in range(n):
        for j in range(n):
            z = 0
            for a, b, c in terms:
                if a >> i & 1 and b >> j & 1:
                    z ^= c
            if z != T[i][j]:
                raise ValueError("decomposition mismatch")
    return {"status": "EXACT_ACTUAL_BILINEAR_TENSOR", "basis_pairs": n * n, "rank": len(terms)}
