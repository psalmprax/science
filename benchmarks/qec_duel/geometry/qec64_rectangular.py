"""64-data-qubit asymmetric concatenated repetition search and actual MPS validation.

Research only: same 64 data / 1 logical budget, ideal syndrome and independent
physical X/Z components. Search exact ML failure in a restricted generalized
Shor-type family; no physical extraction overhead or threshold claim.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import json
import math
import platform
import random
import time
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from axiom_gtc.mps import MatrixProductState

N = 64
PX = Fraction(1, 1000)
PZ = Fraction(1, 10000)
GTC_HEAD = "a52430383baaf447fddb3c5de8d7a8bf6d11657c"
H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
T = np.diag([1, np.exp(1j * math.pi / 4)]).astype(complex)
CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], complex)
ATOL = 2e-9


def partitions(total=N, rmin=3, rmax=15, spread=4):
    """Nondecreasing block lengths >=3, max difference <=spread."""

    def rows(rem, count, lo, hi, prefix):
        if not count:
            if rem == 0:
                yield tuple(prefix)
            return
        for m in range(lo, min(hi, rem // count) + 1):
            if rem - m > (count - 1) * hi:
                continue
            yield from rows(rem - m, count - 1, m, hi, [*prefix, m])

    for r in range(rmin, rmax + 1):
        for first in range(3, total // r + 1):
            yield from rows(total - first, r - 1, first, first + spread, [first])


def repetition_failure(n, p):
    return sum(math.comb(n, w) * p**w * (1 - p) ** (n - w) for w in range(n // 2 + 1, n + 1)) + (
        math.comb(n, n // 2) * p ** (n // 2) * (1 - p) ** (n // 2) / 2 if n % 2 == 0 else 0
    )


def block_parity_rate(n, p):
    return (1 - (1 - 2 * p) ** n) / 2


@lru_cache(maxsize=24)
def mask_panel(r):
    # one representative of each complementary parity pair: final bit fixed 0
    return (
        (
            np.arange(1 << (r - 1), dtype=np.uint32)[:, None]
            >> np.arange(r, dtype=np.uint32)[None, :]
        )
        & 1
    ).astype(bool)


def screen_score(lengths, px, pz):
    inner = [repetition_failure(m, px) for m in lengths]
    fz = -math.expm1(sum(math.log1p(-2 * q) for q in inner)) / 2
    q = np.array([block_parity_rate(m, pz) for m in lengths])
    bits = mask_panel(len(lengths))
    fx = float(
        np.minimum(
            np.prod(np.where(bits, q, 1 - q), axis=1), np.prod(np.where(bits, 1 - q, q), axis=1)
        ).sum()
    )
    return fx + fz - fx * fz


def exact_score(lengths, px, pz):
    """Independent Fraction evaluation: aggregate outer coset pairs by multiplicities."""
    groups = Counter(lengths)
    fz = (1 - math.prod(1 - 2 * repetition_failure(m, px) for m in lengths)) / 2
    # Outer parity probabilities share the denominator pz.denominator ** sum(lengths).
    # Aggregate exact integer mass over group weight bins; complementary pairs
    # are counted twice. This avoids numerical cancellation and repeated Fraction work.
    denominator = pz.denominator
    options = []
    for m, c in groups.items():
        den = denominator**m
        num = (den - (denominator - 2 * pz.numerator) ** m) // 2
        options.append(
            [
                (
                    num**w * (den - num) ** (c - w),
                    (den - num) ** w * num ** (c - w),
                    math.comb(c, w),
                )
                for w in range(c + 1)
            ]
        )
    total_minimum = 0
    for terms in itertools.product(*options):
        a, b, multiplicity = (math.prod(t[k] for t in terms) for k in range(3))
        total_minimum += multiplicity * min(a, b)
    fx = Fraction(total_minimum, 2 * denominator ** sum(lengths))
    total = fx + fz - fx * fz
    return {
        "logical_x_failure": float(fx),
        "logical_z_failure": float(fz),
        "any_logical_failure": float(total),
        "exact_numerator": str(total.numerator),
        "exact_denominator": str(total.denominator),
    }


def search():
    pool = sorted(set(partitions()))
    assert (8,) * 8 in pool
    scored = []
    for flip in (False, True):
        px, pz = (float(PZ), float(PX)) if flip else (float(PX), float(PZ))
        for lengths in pool:
            scored.append((screen_score(lengths, px, pz), lengths, flip))
    scored.sort()
    ranked = []
    for _, lengths, flip in scored:
        px, pz = (PZ, PX) if flip else (PX, PZ)
        s = exact_score(lengths, px, pz)
        ranked.append(
            {
                "block_lengths": list(lengths),
                "global_hadamard": flip,
                "distance_x": len(lengths) if flip else min(lengths),
                "distance_z": min(lengths) if flip else len(lengths),
                **s,
            }
        )
    ranked.sort(key=lambda x: Fraction(int(x["exact_numerator"]), int(x["exact_denominator"])))
    base = next(x for x in ranked if x["block_lengths"] == [8] * 8 and not x["global_hadamard"])
    # Full result list is replayable; freeze a canonical checksum and retain top 24 + reference.
    digest = hashlib.sha256(
        json.dumps(ranked, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "partitions": len(pool),
        "orientations_screened": len(scored),
        "orientations_exactly_scored": len(ranked),
        "exact_score_ranking_sha256": digest,
        "exact_finalists": ranked[:24] + ([base] if base not in ranked[:24] else []),
        "selected": ranked[0],
        "baseline": base,
    }


def block_ranges(lengths):
    ends = np.cumsum([0, *lengths])
    return [list(range(int(a), int(b))) for a, b in itertools.pairwise(ends)]


def checks(lengths):
    blocks = block_ranges(lengths)
    zs = []
    xs = []
    for block in blocks:
        for i, j in itertools.pairwise(block):
            zs.append((1 << i) | (1 << j))
    for a, b in itertools.pairwise(blocks):
        xs.append(sum(1 << i for i in a + b))
    return zs, xs


def rank_gf2(rows):
    basis = {}
    for v in rows:
        while v:
            j = v.bit_length() - 1
            if j in basis:
                v ^= basis[j]
            else:
                basis[j] = v
                break
    return len(basis)


def algebra_certificate(lengths):
    z, x = checks(lengths)
    assert len(z) + len(x) == 63
    assert rank_gf2(z) == len(z) and rank_gf2(x) == len(x)
    assert all((a & b).bit_count() % 2 == 0 for a in z for b in x)
    blocks = block_ranges(lengths)
    lx = sum(1 << i for i in min(blocks, key=len))
    lz = sum(1 << b[0] for b in blocks)
    assert (
        (lx & lz).bit_count() % 2 == 1
        and all((lx & a).bit_count() % 2 == 0 for a in z)
        and all((lz & a).bit_count() % 2 == 0 for a in x)
    )
    assert rank_gf2([*x, lx]) == len(x) + 1 and rank_gf2([*z, lz]) == len(z) + 1
    # In the X centralizer, each block is either all zero or all one; X stabilizers
    # span even block selections, so min logical X is shortest block. In Z centralizer,
    # parity of each block must coincide; stabilizers span even parity within each block.
    return {
        "data_qubits": N,
        "logical_qubits": 1,
        "stabilizer_rank": 63,
        "commuting": True,
        "distance_physical_X": min(lengths),
        "distance_physical_Z": len(lengths),
        "physical_X_logical_witness": str(lx),
        "physical_Z_logical_witness": str(lz),
    }


def encode(lengths, flip=False):
    """Actual 64-qubit GTC MPS encoder from |psi>|0..0>, arbitrary phase-bearing input."""
    m = MatrixProductState(N, max_bond=4, max_steps=4096)
    blocks = block_ranges(lengths)
    roots = [b[0] for b in blocks]
    theta = 0.9
    ry = np.array(
        [[math.cos(theta / 2), -math.sin(theta / 2)], [math.sin(theta / 2), math.cos(theta / 2)]],
        complex,
    )
    m.one(0, ry).one(0, T)
    for i in roots[1:]:
        m.distant_two(0, i, CX)
    for b in blocks:
        m.one(b[0], H)
        for i, j in itertools.pairwise(b):
            assert j == i + 1
            m.two(i, CX)
    if flip:
        for q in range(N):
            m.one(q, H)
    return m


def mps_overlap(a, b):
    # Direct independent contraction of two actual backend MPS core lists.
    e = np.ones((1, 1), complex)
    for x, y in zip(a._cores, b._cores, strict=False):
        e = np.einsum("ab,asr,bst->rt", e, x.conj(), y, optimize=True)
    return complex(e[0, 0])


def mask_operator(mask, gate):
    return {i: gate for i in range(N) if mask >> i & 1}


def measured_syndrome(m, lengths, flip):
    zs, xs = checks(lengths)
    z = [m.expectation_product(mask_operator(v, X if flip else Z)) for v in zs]
    x = [m.expectation_product(mask_operator(v, Z if flip else X)) for v in xs]
    assert all(abs(abs(y.real) - 1) < ATOL and abs(y.imag) < ATOL for y in z + x)
    return [int(y.real < 0) for y in z], [int(y.real < 0) for y in x]


def expected_syndrome(lengths, x, z, flip):
    if flip:
        x, z = z, x
    zs, xs = checks(lengths)
    return [(v & x).bit_count() % 2 for v in zs], [(v & z).bit_count() % 2 for v in xs]


def recover(lengths, syndrome, flip):
    """Exact ideal syndrome maximum-likelihood correction, using representative Pauli masks."""
    zsyn, xsyn = syndrome
    blocks = block_ranges(lengths)
    ix = 0
    x = z = 0
    for b in blocks:
        values = [0]
        for _ in b[1:]:
            values.append(values[-1] ^ zsyn[ix])
            ix += 1
        if sum(values) > len(b) / 2:
            values = [1 - v for v in values]
        x |= sum(v << q for v, q in zip(values, b, strict=False))
    parity = [0]
    for v in xsyn:
        parity.append(parity[-1] ^ v)
    p = PX if flip else PZ
    odds = [block_parity_rate(m, p) for m in lengths]
    mass = lambda v: math.prod(q if bit else 1 - q for bit, q in zip(v, odds, strict=False))
    other = [1 - v for v in parity]
    if mass(other) > mass(parity):
        parity = other
    z = sum(v << b[0] for v, b in zip(parity, blocks, strict=False))
    return (z, x) if flip else (x, z)


def apply_pauli(m, x, z):
    for i in range(N):
        if x >> i & 1:
            m.one(i, X)
        if z >> i & 1:
            m.one(i, Z)


def virtual_validation(lengths, flip):
    start = time.monotonic()
    cert = algebra_certificate(lengths)
    m = encode(lengths, flip)
    assert abs(m.norm_squared() - 1) < ATOL and m.discarded_norm_sum < ATOL
    assert measured_syndrome(m, lengths, flip) == expected_syndrome(lengths, 0, 0, flip)
    # Independent logical-observable check of the actual phase-bearing input.
    # In the chosen cat convention physical-Z witness implements logical X;
    # physical-X witness implements logical Z. X_L Z_L = -i Y_L.
    wx = int(cert["physical_Z_logical_witness"])
    wz = int(cert["physical_X_logical_witness"])
    lx = mask_operator(wx, X if flip else Z)
    lz = mask_operator(wz, Z if flip else X)
    ly = {i: lx.get(i, np.eye(2)) @ lz.get(i, np.eye(2)) for i in set(lx) | set(lz)}
    observed = [
        m.expectation_product(lx).real,
        (1j * m.expectation_product(ly)).real,
        m.expectation_product(lz).real,
    ]
    expected = [math.sin(0.9) / math.sqrt(2), math.sin(0.9) / math.sqrt(2), math.cos(0.9)]
    assert max(abs(a - b) for a, b in zip(observed, expected, strict=False)) < ATOL
    # Codeword and arbitrary logical superposition are compressed MPS states;
    # MPS verification includes a non-Clifford T input.
    # Sample seeded low-weight physical Pauli cases; exact algebra covers the rest.
    rng = random.Random(261226)
    small = []
    lower = min(min(lengths), len(lengths))
    t = (lower - 1) // 2
    for i in range(16):
        w = i % (t + 1)
        pos = rng.sample(range(N), w)
        x = z = 0
        for q in pos:
            e = rng.randrange(1, 4)
            x |= (e & 1) << q
            z |= ((e >> 1) & 1) << q
        small.append((x, z))
    fid_errors = []
    matches = 0
    for x, z in small:
        u = copy.deepcopy(m)
        apply_pauli(u, x, z)
        actual = measured_syndrome(u, lengths, flip)
        assert actual == expected_syndrome(lengths, x, z, flip)
        matches += 1
        cx, cz = recover(lengths, actual, flip)
        apply_pauli(u, cx, cz)
        f = abs(mps_overlap(m, u)) ** 2 / (m.norm_squared() * u.norm_squared())
        fid_errors.append(abs(1 - f))
        assert fid_errors[-1] < ATOL
    # Actual syndrome-invisible logical witnesses must disrupt the non-eigenstate.
    negative = []
    for x, z in [
        (int(cert["physical_X_logical_witness"]), 0),
        (0, int(cert["physical_Z_logical_witness"])),
    ]:
        if flip:
            x, z = z, x
        u = copy.deepcopy(m)
        apply_pauli(u, x, z)
        assert measured_syndrome(u, lengths, flip) == expected_syndrome(lengths, 0, 0, flip)
        f = abs(mps_overlap(m, u)) ** 2 / (m.norm_squared() * u.norm_squared())
        assert f < 0.99
        negative.append(float(f))
    return {
        "algebra": cert,
        "actual_simulator": "AXIOM-GTC MatrixProductState",
        "global_hadamard": flip,
        "complex_coefficients": m.stored_amplitudes,
        "coefficient_bytes": 16 * m.stored_amplitudes,
        "max_bond": m.max_actual_bond,
        "encoded_state_norm_squared": m.norm_squared(),
        "discarded_norm_estimate": m.discarded_norm_sum,
        "actual_encoding_steps_including_routing": m.steps,
        "ideal_syndrome_checks": 63,
        "logical_bloch_observed": observed,
        "logical_bloch_expected": expected,
        "seeded_state_error_cases": len(small),
        "syndromes_matched": matches,
        "max_recovery_infidelity_absolute": float(max(fid_errors)),
        "undetectable_logical_negative_fidelities": negative,
        "seconds": time.monotonic() - start,
    }


def run():
    result = search()
    best = result["selected"]
    base = result["baseline"]
    print(
        "search",
        result["partitions"],
        result["orientations_screened"],
        "best",
        best["block_lengths"],
        best["global_hadamard"],
        best["any_logical_failure"],
        "baseline",
        base["any_logical_failure"],
        flush=True,
    )
    panel = []
    for p, q in [
        (PX, PZ),
        (Fraction(1, 2000), Fraction(1, 20000)),
        (Fraction(1, 500), Fraction(1, 5000)),
        (Fraction(1, 1000), Fraction(1, 1000)),
        (PZ, PX),
    ]:
        a = exact_score(base["block_lengths"], p, q)
        b = exact_score(best["block_lengths"], *((q, p) if best["global_hadamard"] else (p, q)))
        panel.append(
            {
                "px": float(p),
                "pz": float(q),
                "baseline": a,
                "selected": b,
                "ratio_baseline_over_selected": a["any_logical_failure"] / b["any_logical_failure"],
            }
        )
    result.update(
        source_gtc_commit=GTC_HEAD,
        source_mps_sha256=hashlib.sha256(
            Path(inspect.getsourcefile(MatrixProductState)).read_bytes()
        ).hexdigest(),
        python=platform.python_version(),
        numpy=np.__version__,
        noise_panel=panel,
        virtual={
            "baseline": virtual_validation(base["block_lengths"], False),
            "selected": virtual_validation(best["block_lengths"], best["global_hadamard"]),
        },
        scope="64 data qubits, one logical qubit, generalized Shor-type unequal repetition blocks, no ancilla allocation or hardware extraction noise; exact independent data X/Z components and ideal syndrome ML decoding; actual MPS numerical validation on selected states only.",
    )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).with_name("qec64-rectangular.json")
    )
    a = parser.parse_args()
    a.out.write_text(json.dumps(run(), indent=2) + "\n")
