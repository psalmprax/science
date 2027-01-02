"""Audit-only exact maximum-likelihood decoding under independent Pauli noise.
Syndrome/logical class convolution uses integers; a separate exhaustive error
enumerator can cross-check selected small codes. No circuit-noise claim.
"""

from collections.abc import Sequence
from fractions import Fraction
from itertools import product

from .omega_qdc_certificate import digest
from .omega_qdc_qec import CodeCertificate, symplectic, verify_code


def validate(
    n: int, checks: Sequence[int], lx: int, lz: int, channel: Sequence[int]
) -> CodeCertificate:
    d = verify_code(n, checks)
    if (
        d["k"] != 1
        or type(lx) is not int
        or type(lz) is not int
        or any(not 0 < x < 1 << (2 * n) for x in (lx, lz))
        or not symplectic(n, lx, lz)
        or any(symplectic(n, x, r) for x in (lx, lz) for r in checks)
    ):
        raise ValueError("logical pair")
    if (
        not isinstance(channel, (list, tuple))
        or len(channel) != 4
        or any(type(x) is not int or x < 0 for x in channel)
        or not 1 <= sum(channel) <= 1000000
    ):
        raise ValueError("Pauli channel counts")
    return d


def syndrome_columns(
    n: int, checks: Sequence[int], lx: int, lz: int
) -> list[tuple[int, int, int, int]]:
    r = [*list(checks), lx, lz]
    cols = []
    for i in range(n):
        xx = sum(symplectic(n, 1 << i, c) << j for j, c in enumerate(r))
        zz = sum(symplectic(n, 1 << (n + i), c) << j for j, c in enumerate(r))
        cols.append((0, xx, zz, xx ^ zz))  # I X Z Y
    return cols


def verify_decoder(
    n: int,
    checks: Sequence[int],
    lx: int,
    lz: int,
    channel: Sequence[int],
    *,
    exhaustive: bool = False,
) -> dict[str, object]:
    d = validate(n, checks, lx, lz, channel)
    cols = syndrome_columns(n, checks, lx, lz)
    count = 1 << (len(checks) + 2)
    if count > 262144:
        raise ValueError("decoder state cap")
    if exhaustive:
        if n > 9:
            raise ValueError("exhaustive decoder cap")
        weights = [0] * count
        for seq in product(range(4), repeat=n):
            j = 0
            w = 1
            for i, a in enumerate(seq):
                j ^= cols[i][a]
                w *= channel[a]
            weights[j] += w
    else:
        weights = [0] * count
        weights[0] = 1
        for col in cols:
            nxt = [0] * count
            for i, w in enumerate(weights):
                if w:
                    for move, p in zip(col, channel, strict=False):
                        nxt[i ^ move] += w * p
            weights = nxt
    den = sum(channel) ** n
    if sum(weights) != den:
        raise ValueError("probability mass")
    stride = 1 << len(checks)
    table = []
    success = 0
    for s in range(stride):
        j = max(range(4), key=lambda j: (weights[s + j * stride], -j))
        table.append(j)
        success += weights[s + j * stride]
    f = Fraction(den - success, den)
    return {
        "method": "EXACT_IID_PAULI_ML_LOGICAL_FAILURE",
        "distance": d["distance"],
        "n": n,
        "k": 1,
        "channel_IXZY": list(channel),
        "failure_numerator": f.numerator,
        "failure_denominator": f.denominator,
        "failure": float(f),
        "recovery_sha256": digest(table),
        "distribution_sha256": digest(weights),
        "code_sha256": digest([n, checks, lx, lz]),
    }
