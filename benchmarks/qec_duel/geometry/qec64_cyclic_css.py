"""63+1 cyclic CSS quotient search under the frozen 64-data/one-logical data-noise budget.

Use arithmetic over GF(64), consecutive-root distance certs, and exhaustive
low-weight Z syndrome/quotient masses with exact omitted probability. A fixed
spectator is protected by Z check + ideal X correction. No hardware claim.
"""

from __future__ import annotations

import json
import math
import platform
import random
import time
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from axiom_gtc.qec_code_sector import WINNER_BLOCKS, CodeSector
from axiom_gtc.sparse_quantum import SparseQuantum
from qec64_rectangular import exact_score

N = 63
PX = Fraction(1, 1000)
PZ = Fraction(1, 10000)
GTC_HEAD = "8dcb69a1fd7c0d35864100a0e993a2fcbd786802"
BASE = "c81af34a702ba97c4336537f7873c98cae6c11cc"


def mul(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a <<= 1
        if a & 64:
            a ^= 0x43
    return v


POW = [1]
for _ in range(63):
    POW.append(mul(POW[-1], 2))
assert POW[-1] == 1 and len(set(POW[:-1])) == 63


def generator(start, length):
    roots = set()
    for i in range(start, start + length):
        j = i % 63
        while j not in roots:
            roots.add(j)
            j = 2 * j % 63
    poly = [1]
    for e in sorted(roots):
        p = [0] * (len(poly) + 1)
        for i, v in enumerate(poly):
            p[i] ^= mul(v, POW[e])
            p[i + 1] ^= v
        poly = p
    assert all(x in (0, 1) for x in poly)
    # Independent Horner check on all declared consecutive roots.
    for e in range(start, start + length):
        v = 0
        for c in reversed(poly):
            v = mul(v, POW[e % 63]) ^ c
        assert v == 0
    return sum(x << i for i, x in enumerate(poly)), sorted(roots)


def basis(rows):
    b = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in b:
                v ^= b[h]
            else:
                b[h] = v
                break
    return list(b.values())


def orth(a, b):
    return (a & b).bit_count() % 2


def dual(rows):
    a = list(rows)
    j = 0
    piv = []
    for col in range(N):
        i = next((i for i in range(j, len(a)) if a[i] >> col & 1), None)
        if i is None:
            continue
        a[i], a[j] = a[j], a[i]
        for k in range(len(a)):
            if k != j and a[k] >> col & 1:
                a[k] ^= a[j]
        piv.append(col)
        j += 1
    out = []
    for q in sorted(set(range(N)) - set(piv)):
        v = (1 << q) | sum(((a[i] >> q) & 1) << p for i, p in enumerate(piv))
        assert not any(orth(v, x) for x in rows)
        out.append(v)
    return out


def code(startx, lenx, startz, lenz):
    # 63 active coordinates, one fixed |0> coordinate; two consecutive-root pairs.
    gx, rx = generator(startx, lenx)
    gz, rz = generator(startz, lenz)
    cx = [gx << i for i in range(N - (gx.bit_length() - 1))]
    cz = [gz << i for i in range(N - (gz.bit_length() - 1))]
    sz = dual(cx)
    sx = dual(cz)
    assert not any(orth(x, z) for x in sx for z in sz)
    assert len(cx) + len(cz) - N == 5
    base = list(sx)
    lx = []
    for v in cx:
        if len(basis([*base, v])) > len(base):
            base.append(v)
            lx.append(v)
    assert len(lx) == 5
    return (
        sx,
        sz,
        lx,
        cx,
        cz,
        {
            "gx": hex(gx),
            "gz": hex(gz),
            "x_roots": rx,
            "z_roots": rz,
            "distance_x_lower": lenx + 1,
            "distance_z_lower": lenz + 1,
            "consecutive_X_roots": [startx, lenx],
            "consecutive_Z_roots": [startz, lenz],
        },
    )


def choose_counts(sx, lx):
    # XOR linear signatures; lower len(sx) syndrome bits and upper five quotient characters.
    sig = np.array(
        [sum(((g >> q) & 1) << i for i, g in enumerate(sx + lx)) for q in range(N)], dtype=np.uint32
    )
    rows = []
    for w in range(5):
        indices = (
            np.array(list(combinations(range(N), w)), dtype=np.int16).reshape((-1, w))
            if w
            else np.zeros((1, 0), np.int16)
        )
        k = np.zeros(len(indices), np.uint32)
        for j in range(w):
            k ^= sig[indices[:, j]]
        key, count = np.unique(k, return_counts=True)
        rows.append((key, count.astype(np.int64)))
    counts = [int(c.sum()) for _, c in rows]
    assert counts == [math.comb(N, w) for w in range(5)]
    return rows, counts


def bound(rows, p, selector, r):
    # Factor out common mass of non-fault sites. Integers remain <= denominator**4 <=1e16.
    a, b = p.numerator, p.denominator
    acc = np.zeros((2, 1 << r), dtype=np.int64)
    parity = np.array([((i & selector).bit_count() & 1) for i in range(32)])
    for w, (keys, counts) in enumerate(rows):
        np.add.at(
            acc, (parity[keys >> r], keys & ((1 << r) - 1)), counts * (a**w * (b - a) ** (4 - w))
        )
    low = int(np.minimum(acc[0], acc[1]).sum()) * Fraction((b - a) ** (N - 4), b**N)
    tail = 1 - sum(Fraction(math.comb(N, w)) * p**w * (1 - p) ** (N - w) for w in range(5))
    assert tail >= 0
    return low, low + tail


def x_tail(p, distance):
    # Distance lower bound guarantees correction of all weight <=floor((d-1)/2).
    return 1 - sum(
        Fraction(math.comb(N, w)) * p**w * (1 - p) ** (N - w)
        for w in range((distance - 1) // 2 + 1)
    )


def z_basis_for_selector(sz, cz, xlogical):
    # Add 4 commuting Z logical checks from ker pairing with chosen X logical.
    base = list(sz)
    zl = None
    for v in cz:
        if orth(xlogical, v):
            zl = v
            break
    assert zl is not None
    for v in cz:
        u = v ^ (zl if orth(v, xlogical) else 0)
        if len(basis([*base, u])) > len(base):
            base.append(u)
    assert len(base) == len(sz) + 4
    assert not any(orth(xlogical, r) for r in base)
    return base, zl


class CyclicCodeSector:
    """The optimized virtual-code sector idea generalized to a CSS affine subspace.
    Two complex amplitudes, exact Pauli frame, arbitrary abstract logical 2x2 gates.
    """

    def __init__(self, sx, sz, lx, lz, state):
        self.sx = tuple(sx)
        self.sz = (*tuple(sz), 1 << 63)
        self.lx = lx
        self.lz = lz
        self.state = np.array(state, complex)
        assert self.state.shape == (2,) and abs(np.vdot(self.state, self.state).real - 1) < 1e-12
        self.x = self.z = 0
        self.sign = 1

    def pauli(self, x, z):
        if type(x) is not int or type(z) is not int or not (0 <= x < 1 << 64 and 0 <= z < 1 << 64):
            raise ValueError("frame range")
        self.sign *= -1 if orth(z, self.x) else 1
        self.x ^= x
        self.z ^= z

    def syndrome(self):
        return (
            sum(orth(self.x, g) << i for i, g in enumerate(self.sz)),
            sum(orth(self.z, g) << i for i, g in enumerate(self.sx)),
        )

    def canonicalize(self):
        if self.syndrome() != (0, 0):
            raise ValueError("nonzero syndrome")
        if orth(self.z, self.lx):
            self.state[1] *= -1
        if orth(self.x, self.lz):
            self.state = self.state[::-1].copy()
        self.state *= self.sign
        self.x = self.z = 0
        self.sign = 1

    def logical(self, u):
        u = np.asarray(u, dtype=complex)
        if (
            u.shape != (2, 2)
            or not np.isfinite(u).all()
            or not np.allclose(u.conj().T @ u, np.eye(2), rtol=0, atol=1e-12)
        ):
            raise ValueError("logical unitary required")
        self.canonicalize()
        self.state = u @ self.state


def recovery_table(checks, n):
    table = {}
    sig = [sum(((g >> q) & 1) << i for i, g in enumerate(checks)) for q in range(n)]
    for w in range(4):
        for pos in combinations(range(n), w):
            syn = 0
            v = 0
            for q in pos:
                syn ^= sig[q]
                v |= 1 << q
            if syn in table and table[syn] != v:
                raise AssertionError("unique <=3 correction failed")
            table[syn] = v
    return table


def sparse_virtual(sx, sz, lx, lz):
    """Generalize code-sector representation: one logical pair + Pauli frame.
    Exact GTC sparse physical output of each Clifford basis branch, independent
    support checks and compact non-Clifford logical evolution. No whole-state
    materialization above the existing backend's 1,000,000 support cap.
    """
    s = SparseQuantum(64, max_support=1000000, max_steps=4096)
    support = [0]
    for g in sx:
        support += [v ^ g for v in support]
    assert len(support) == 1 << len(sx) and len(set(support)) == len(support)
    assert all(not orth(r, g) for r in sz for g in sx)
    s._state = dict.fromkeys(support, (1, 0))
    s.h = len(sx)
    mass = sum(s.probabilities().values())
    assert mass == 1
    for q in range(64):
        if lx >> q & 1:
            s.gate("X", q)
    amps, h = s.amplitudes()
    assert h == len(sx)
    assert all(v ^ lx in amps and amps[v ^ lx] == (1, 0) for v in support)
    for q in range(64):
        if lz >> q & 1:
            s.gate("Z", q)
    assert all(v == (-1, 0) for v in s.amplitudes()[0].values())
    # Physical |1_L> logical phase is negative; return to |0_L> up to global sign.
    for q in range(64):
        if lx >> q & 1:
            s.gate("X", q)
    assert all(v == (-1, 0) for v in s.amplitudes()[0].values())
    support_set = set(support)
    state = np.array([0.6, 0.8j])
    q = CyclicCodeSector(sx, sz, lx, lz, state)
    rng = random.Random(261226)
    samples = 0
    xt = recovery_table(q.sz, 64)
    zt = recovery_table(q.sx, 63)
    max_recovery_error = 0.0

    # Compact Pauli frames are the same representation strategy as GTC CodeSector;
    # reconstruct independent physical support amplitudes for each sampled syndrome.
    def amp(i):
        if i in support_set:
            return state[0]
        if i ^ lx in support_set:
            return state[1]
        return 0j

    for j in range(40):
        ex = ez = 0
        for site in rng.sample(range(64), j % 4):
            p = rng.randrange(1, 4)
            ex |= (p & 1) << site
            ez |= (p >> 1 & 1) << site
        q.pauli(ex, ez)
        term = lambda i: (-1 if orth(i ^ ex, ez) else 1) * amp(i ^ ex)
        for x in rng.sample(support, 8):
            i = (x ^ (lx if j % 2 else 0)) ^ ex
            for zcheck in q.sz:
                assert (
                    abs(
                        term(i) * (-1 if orth(i, zcheck) else 1)
                        - term(i) * (-1 if orth(ex, zcheck) else 1)
                    )
                    < 1e-12
                )
            for xcheck in sx:
                assert abs(term(i ^ xcheck) - term(i) * (-1 if orth(ez, xcheck) else 1)) < 1e-12
        a, b = q.syndrome()
        q.pauli(xt[a], zt[b])
        q.canonicalize()
        err = abs(1 - abs(np.vdot(state, q.state)) ** 2)
        assert err < 1e-12
        max_recovery_error = max(max_recovery_error, float(err))
        samples += 1
        q = CyclicCodeSector(sx, sz, lx, lz, state)
    # Logical witnesses must not be erased, even though measured syndrome is zero.
    q.pauli(lx, 0)
    assert q.syndrome() == (0, 0)
    q.canonicalize()
    assert np.allclose(q.state, state[::-1])
    q = CyclicCodeSector(sx, sz, lx, lz, state)
    q.pauli(0, lz)
    q.canonicalize()
    assert np.allclose(q.state, state * np.array([1, -1]))
    q = CyclicCodeSector(sx, sz, lx, lz, state)
    v = state.copy()
    H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
    T = np.diag([1, np.exp(1j * math.pi / 4)])
    for i in range(256):
        u = H if i % 2 else T
        q.logical(u)
        v = u @ v
    assert np.linalg.norm(q.state - v) < 1e-12
    return {
        "actual_backend": "AXIOM-GTC SparseQuantum",
        "physical_qubits": 64,
        "fixed_spectator": 63,
        "logical_qubits": 1,
        "exact_sparse_basis_branch_support": len(support),
        "exact_gaussian_denominator_exponent": len(sx),
        "probability_mass": str(mass),
        "logical_x_and_z_witnesses_verified": True,
        "combined_superposition_support": 2 * len(support),
        "combined_superposition_exceeds_existing_sparse_cap": 2 * len(support) > s.max_support,
        "sampled_pauli_frame_cases": samples,
        "max_compact_recovery_infidelity": max_recovery_error,
        "abstract_logical_steps": 256,
        "abstract_logical_amplitude_error": float(np.linalg.norm(q.state - v)),
        "compact_logical_amplitudes": 2,
        "scope": "Code-sector adaptation: binary support and two logical amplitudes, actual exact SparseQuantum materialization of each Clifford basis branch with logical X/Z witness gates. 40 ideal correctable frame samples, no full combined 64-wire MPS or sparse superposition above existing budget, no noisy gates.",
    }


def ratio(a, b):
    return float(a / b)


def run():
    t = time.monotonic()
    family = []
    win = None
    for params in [(0, 15, 1, 6), (1, 14, 0, 7)]:
        sx, sz, lx, _cx, cz, cert = code(*params)
        rows, counts = choose_counts(sx, lx)
        candidates = []
        for i in range(1, 32):
            low, up = bound(rows, PZ, i, len(sx))
            candidates.append((up, low, i))
        candidates.sort()
        up, low, chosen = candidates[0]
        xt = x_tail(PX, cert["distance_x_lower"])
        total_upper = up + xt - up * xt
        f = {
            "certificate": cert,
            "x_stabilizer_rank": len(sx),
            "best_selector": chosen,
            "total_upper": float(total_upper),
            "total_lower": float(low),
            "selector_panel": [
                {"selector": i, "z_lower": float(l), "z_upper": float(u)} for u, l, i in candidates
            ],
        }
        family.append(f)
        print("family", params, "selector", chosen, "upper", float(total_upper), flush=True)
        if win is None or total_upper < win[0]:
            win = (total_upper, low, up, xt, chosen, sx, sz, lx, cz, cert, rows, counts, candidates)
    total_upper, low, up, xt, chosen, sx, sz, lx, cz, cert, rows, counts, candidates = win
    xlogical = 0
    for j, g in enumerate(lx):
        if chosen >> j & 1:
            xlogical ^= g
    zz, zlogical = z_basis_for_selector(sz, cz, xlogical)
    assert len(sx) + len(zz) == 62 and not any(orth(x, z) for x in sx for z in zz)
    incumbent = json.loads((Path(__file__).parent / "qec64-rectangular.json").read_text())[
        "selected"
    ]
    prior = Fraction(int(incumbent["exact_numerator"]), int(incumbent["exact_denominator"]))
    assert total_upper < prior
    print(
        "candidate",
        chosen,
        "lo",
        float(low),
        "up",
        float(total_upper),
        "guarantee",
        ratio(prior, total_upper),
        flush=True,
    )
    panel = []
    for p, q in [
        (PX, PZ),
        (Fraction(1, 2000), Fraction(1, 20000)),
        (Fraction(1, 500), Fraction(1, 5000)),
        (PX, PX),
        (PZ, PX),
    ]:
        l, u = bound(rows, q, chosen, len(sx))
        f = x_tail(p, cert["distance_x_lower"])
        upper = u + f - u * f
        ref = exact_score(WINNER_BLOCKS, p, q)
        reference = Fraction(int(ref["exact_numerator"]), int(ref["exact_denominator"]))
        panel.append(
            {
                "px": float(p),
                "pz": float(q),
                "candidate_failure_lower": float(l),
                "candidate_failure_upper": float(upper),
                "x_tail_upper": float(f),
                "z_failure_lower": float(l),
                "z_failure_upper": float(u),
                "incumbent_failure": float(reference),
                "guaranteed_ratio": ratio(reference, upper),
            }
        )
    original = CodeSector(np.array([1, 1j], complex) / math.sqrt(2))
    assert original.n == 64 and original.syndrome() == ((0,) * 57, (0,) * 6)
    virtual = sparse_virtual(sx, zz, xlogical, zlogical)
    return {
        "source_APEDP_head": BASE,
        "source_GTC_head": GTC_HEAD,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "active_data_qubits": 63,
        "allocated_data_qubits": 64,
        "logical_qubits": 1,
        "spectator": "one fixed |0> stabilizer; detect/correct its X component ideally; Z harmless",
        "certificate": cert,
        "x_stabilizer_rank": len(sx),
        "z_stabilizer_rank": len(zz) + 1,
        "x_stabilizers": [str(x) for x in sx],
        "z_stabilizers": [str(z) for z in zz] + [str(1 << 63)],
        "logical_x_witness": str(xlogical),
        "logical_z_witness": str(zlogical),
        "five_logical_quotient_masks": [str(x) for x in lx],
        "selectors_tested": 62,
        "winner_selector": chosen,
        "patterns_by_weight": counts,
        "exact_z_failure_lower": str(low),
        "exact_z_failure_upper": str(up),
        "exact_x_tail_upper": str(xt),
        "total_failure_lower": float(low),
        "total_failure_upper": float(total_upper),
        "incumbent_failure": float(prior),
        "guaranteed_ratio": ratio(prior, total_upper),
        "families": family,
        "noise_panel": panel,
        "virtual": virtual,
        "seconds": time.monotonic() - t,
        "scope": "64 allocated data qubits, 63 active + 1 fixed spectator, one logical, perfect syndrome and independent X/Z channel; consecutive-root proof, exact low-weight Z ML mass/truncated tails, no hardware/noisy extraction or universal superiority claim",
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("qec64-cyclic-css.json"))
    a = p.parse_args()
    a.out.write_text(json.dumps(run(), indent=2) + "\n")
