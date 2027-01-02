"""Audit-only independent polynomial and small CSS certificates.

No proposer import. Bounded exact arithmetic; no change to the production referee.
"""

from collections.abc import Iterable, Sequence
from fractions import Fraction
from typing import TypeAlias

Polynomial: TypeAlias = dict[tuple[int, ...], Fraction]
RawPolynomial: TypeAlias = Sequence[tuple[Sequence[int], object]]


def _q(x: object) -> Fraction:
    if type(x) is int or isinstance(x, Fraction):
        y = Fraction(x)
        if max(y.numerator.bit_length(), y.denominator.bit_length()) <= 256:
            return y
    raise ValueError("bounded exact rational")


def verify_program(poly: RawPolynomial, tree: object, n: int) -> dict[str, str | int]:
    if type(n) is not int or not 1 <= n <= 4:
        raise ValueError("variables")
    zero = (0,) * n
    count = 0

    def expand(t: object, depth: int = 0) -> Polynomial:
        nonlocal count
        count += 1
        if depth > 64 or count > 100000 or not isinstance(t, (list, tuple)) or not t:
            raise ValueError("expression bound")
        op = t[0]
        if op == "c" and len(t) == 2:
            c = _q(t[1])
            return {zero: c} if c else {}
        if op == "x" and len(t) == 2 and type(t[1]) is int and 0 <= t[1] < n:
            powers = list(zero)
            powers[t[1]] = 1
            return {tuple(powers): Fraction(1)}
        if op not in ("+", "*") or len(t) != 3:
            raise ValueError("operator")
        a, b = expand(t[1], depth + 1), expand(t[2], depth + 1)
        out: Polynomial = {}
        if op == "+":
            out = dict(a)
            for e, c in b.items():
                out[e] = out.get(e, Fraction(0)) + c
        else:
            for e, c in a.items():
                for f, d in b.items():
                    k = tuple(x + y for x, y in zip(e, f, strict=False))
                    if sum(k) > 4:
                        raise ValueError("degree")
                    out[k] = out.get(k, Fraction(0)) + c * d
        return {k: v for k, v in out.items() if v}

    target: Polynomial = {}
    if len(poly) > 70:
        raise ValueError("polynomial size")
    for raw_e, c in poly:
        e = tuple(raw_e)
        if len(e) != n or any(type(x) is not int or x < 0 for x in e) or sum(e) > 4:
            raise ValueError("monomial")
        target[e] = target.get(e, Fraction(0)) + _q(c)
    target = {k: v for k, v in target.items() if v}
    if expand(tree) != target:
        raise ValueError("polynomial mismatch")
    return {"status": "EXACT_POLYNOMIAL_NORMAL_FORM", "terms": len(target), "variables": n}


def verify_observations(poly: RawPolynomial, points: Sequence[Sequence[object]], targets: Sequence[object]) -> dict[str, str | int]:
    if not points or len(points) != len(targets) or len(points) > 256:
        raise ValueError("observations")
    n = len(points[0])
    if not 1 <= n <= 4 or len(poly) > 70:
        raise ValueError("shape")
    for e, c in poly:
        if len(e) != n or any(type(x) is not int or x < 0 for x in e) or sum(e) > 4:
            raise ValueError("monomial")
        _q(c)
    errors = []
    for p, y in zip(points, targets, strict=False):
        if len(p) != n:
            raise ValueError("shape")
        q = tuple(map(_q, p))
        actual = sum(
            (_q(c) * _product(v**k for v, k in zip(q, e, strict=False)) for e, c in poly),
            Fraction(0),
        )
        errors.append(actual - _q(y))
    return {
        "status": "EXACT_REPLAY" if not any(errors) else "FALSIFIED",
        "samples": len(errors),
        "errors": sum(x != 0 for x in errors),
    }


def _product(v: Iterable[Fraction]) -> Fraction:
    r = Fraction(1)
    for x in v:
        r *= x
    return r


def _span(rows: Iterable[int]) -> set[int]:
    s = {0}
    for r in rows:
        s |= {x ^ r for x in tuple(s)}
    return s


def verify_css(n: int, x: Sequence[int], z: Sequence[int]) -> dict[str, str | int]:
    """Exhaustive syndrome-zero logical weights of a small CSS code."""
    if type(n) is not int or not 3 <= n <= 10 or not x or not z or len(x) + len(z) >= n:
        raise ValueError("dimensions")
    if any(type(r) is not int or not 0 < r < 1 << n for r in (*x, *z)):
        raise ValueError("checks")
    sx, sz = _span(x), _span(z)
    if len(sx) != 1 << len(x) or len(sz) != 1 << len(z):
        raise ValueError("dependent check")
    if any((a & b).bit_count() % 2 for a in x for b in z):
        raise ValueError("anticommuting check")
    lx = [
        v for v in range(1, 1 << n) if v not in sx and all(not (v & r).bit_count() % 2 for r in z)
    ]
    lz = [
        v for v in range(1, 1 << n) if v not in sz and all(not (v & r).bit_count() % 2 for r in x)
    ]
    dx = min(v.bit_count() for v in lx)
    dz = min(v.bit_count() for v in lz)
    return {
        "status": "EXACT_CSS_DISTANCE",
        "n": n,
        "k": n - len(x) - len(z),
        "dx": dx,
        "dz": dz,
        "distance": min(dx, dz),
        "check_weight": sum(v.bit_count() for v in (*x, *z)),
        "logical_x_witness": min(v for v in lx if v.bit_count() == dx),
        "logical_z_witness": min(v for v in lz if v.bit_count() == dz),
        "enumerated_words_per_axis": (1 << n) - 1,
    }
