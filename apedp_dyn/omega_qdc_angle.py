"""Audit-only exact rational upper bounds on single-qubit Rz approximation.
Target angle is pi * numerator/denominator, in [-pi,pi]. Exact cyclotomic
candidate amplitudes from R2. Pi is enclosed by Machin's identity alternating
arctan sums; sin/cos by Taylor with rigorous remainder. Frobenius norm is an
upper bound on the operator norm. Global phase is NOT quotiented out.
"""

from collections.abc import Sequence
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, isqrt
from typing import TypeAlias, TypedDict

from .omega_qdc_certificate import digest
from .omega_qdc_scalable import Gate
from .omega_qdc_unitary import NATIVE, Circuit, evolve, gates_for

Interval: TypeAlias = tuple[F, F]
ComplexInterval: TypeAlias = tuple[Interval, Interval]


class RzCertificate(TypedDict):
    status: str
    angle_pi: list[int]
    error_upper_ppb: int
    gate_count: int
    t_count: int
    circuit_sha256: str
    requested_epsilon_ppb: int | None


def add(a: Interval, b: Interval) -> Interval:
    return a[0] + b[0], a[1] + b[1]


def mul(a: Interval, b: Interval) -> Interval:
    z = [x * y for x in a for y in b]
    return min(z), max(z)


def scale(a: Interval, k: F | int) -> Interval:
    return mul(a, (F(k), F(k)))


def sub(a: Interval, b: Interval) -> Interval:
    return add(a, scale(b, -1))


def powi(a: Interval, k: int) -> Interval:
    b = (F(1), F(1))
    for _ in range(k):
        b = mul(a, b)
    return b


def atan_inv(n: int, terms: int) -> Interval:
    s = sum((F((-1) ** k, (2 * k + 1) * n ** (2 * k + 1)) for k in range(terms)), F(0))
    e = F((-1) ** terms, (2 * terms + 1) * n ** (2 * terms + 1))
    return min(s, s + e), max(s, s + e)


@lru_cache(maxsize=1)
def pi_interval() -> Interval:
    return sub(scale(atan_inv(5, 48), 16), scale(atan_inv(239, 16), 4))


def trig(a: Interval, sine: bool) -> Interval:
    # Taylor to degree 25 (sin) or 24 (cos), Lagrange remainder <= |x|^(degree+1)/(degree+1)!
    r = (F(0), F(0))
    start = int(sine)
    degree = 24 + start
    for k in range(start, degree + 1, 2):
        r = add(r, scale(powi(a, k), F((-1) ** ((k - start) // 2), factorial(k))))
    e = max(map(abs, a)) ** (degree + 1) / factorial(degree + 1)
    return r[0] - e, r[1] + e


def candidate_intervals(g: Circuit) -> list[list[ComplexInterval]]:
    # omega=(1+i)/sqrt(2). sqrt(2) enclosure via integer square root.
    D = 10**36
    b = isqrt(2 * D * D)
    root = (F(b, D), F(b + 1, D))
    h = scale(root, F(1, 2))
    v: list[list[ComplexInterval]] = []
    for col in (0, 1):
        d, e = evolve(1, g, col)
        row: list[ComplexInterval] = []
        for r in (0, 1):
            a, b, c, f = d.get(r, (0, 0, 0, 0))
            row.append(
                (
                    scale(add((F(a), F(a)), scale(h, b - f)), F(1, 2**e)),
                    scale(add((F(c), F(c)), scale(h, b + f)), F(1, 2**e)),
                )
            )
        v.append(row)
    return v


@lru_cache(maxsize=64)
def _target(num: int, den: int) -> tuple[Interval, Interval]:
    a = scale(pi_interval(), F(num, 2 * den))
    return trig(a, False), trig(a, True)


def verify_rz(num: int, den: int, g: object, epsilon_ppb: int | None = None) -> RzCertificate:
    if (
        type(num) is not int
        or type(den) is not int
        or not 1 <= den <= 1000000
        or not -den <= num <= den
    ):
        raise ValueError("rational angle")
    if epsilon_ppb is not None and (
        type(epsilon_ppb) is not int or not 0 <= epsilon_ppb <= 2000000000
    ):
        raise ValueError("epsilon")
    circuit = gates_for(1, g)
    if len(circuit) > 2048 or any(op not in NATIVE for op, *_ in circuit):
        raise ValueError("native one-qubit bounds")
    c, s = _target(num, den)
    zero = (F(0), F(0))
    v = candidate_intervals(circuit)
    sq = F(0)
    for col in (0, 1):
        for row in (0, 1):
            a, b = v[col][row]
            e, f = (c, scale(s, 1 if col else -1)) if col == row else (zero, zero)
            sq += max(map(abs, sub(a, e))) ** 2 + max(map(abs, sub(b, f))) ** 2
    # integer ceil(sqrt(sq)*1e9) without float conversion.
    scaled = sq * 10**18
    upper = isqrt(scaled.numerator // scaled.denominator)
    if upper * upper < scaled:
        upper += 1
    if epsilon_ppb is not None and upper > epsilon_ppb:
        raise ValueError("certified error exceeds requested tolerance")
    return {
        "status": "RATIONAL_OPERATOR_NORM_UPPER_BOUND",
        "angle_pi": [num, den],
        "error_upper_ppb": upper,
        "gate_count": len(circuit),
        "t_count": sum(op in ("T", "TDG") for op, *_ in circuit),
        "circuit_sha256": digest([1, circuit]),
        "requested_epsilon_ppb": epsilon_ppb,
    }


def verify_pauli_rotations(
    n: int, rotations: object, blocks: Sequence[object], epsilon_ppb: int | None = None
) -> dict[str, object]:
    """Compositional operator-norm certificate for exp(-i*pi*a*P/(2*b)).
    Reconstruct exact Clifford conjugation; verify each Rz and telescope.
    """
    from .omega_qdc_scalable import inverse, resources, validate

    if (
        type(n) is not int
        or not 1 <= n <= 128
        or not isinstance(rotations, (list, tuple))
        or not 1 <= len(rotations) <= 128
        or len(blocks) != len(rotations)
    ):
        raise ValueError("Pauli angle specification")
    if epsilon_ppb is not None and (
        type(epsilon_ppb) is not int or not 0 <= epsilon_ppb <= 2000000000
    ):
        raise ValueError("epsilon")
    total = 0
    g: list[Gate] = []
    certs: list[RzCertificate] = []
    for rot, block in zip(rotations, blocks, strict=False):
        if not isinstance(rot, (list, tuple)) or len(rot) != 3:
            raise ValueError("Pauli rotation")
        word, num, den = rot
        if (
            type(word) is not str
            or len(word) != n
            or any(c not in "IXYZ" for c in word)
            or set(word) == {"I"}
        ):
            raise ValueError("Pauli word")
        active = [i for i, c in enumerate(word) if c != "I"]
        t = active[-1]
        pre: list[Gate] = []
        for i in active:
            if word[i] == "X":
                pre.append(("H", i))
            elif word[i] == "Y":
                pre.extend((("SDG", i), ("H", i)))
        pre.extend(("CX", i, t) for i in active[:-1])
        cert = verify_rz(num, den, block)
        certs.append(cert)
        total += cert["error_upper_ppb"]
        # The single-qubit verifier has checked each block. Reconstruct the
        # typed native gate sequence without widening its arity.
        mapped: list[Gate] = [(op, t) if qq else (op,) for op, *qq in gates_for(1, block)]
        g += pre + mapped + list(inverse(pre))
    if epsilon_ppb is not None and total > epsilon_ppb:
        raise ValueError("telescoping bound exceeds tolerance")
    validate(n, g)
    return {
        "method": "RIGOROUS_PAULI_ROTATION_TELESCOPING",
        "error_upper_ppb": min(total, 2000000000),
        "sum_error_upper_ppb": total,
        "rotation_certificates": certs,
        "circuit_sha256": digest([n, g]),
        "resources": resources(n, g),
        "gates": g,
    }
