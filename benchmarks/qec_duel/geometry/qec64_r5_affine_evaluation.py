"""First-principles affine evaluation CSS construction, no external sources.

Construct binary parity checks by evaluating F_64 trace polynomials at all
64 field elements (including zero). Add constant row; choose a codimension-one
constraint subspace on the Z side to preserve k=12. Use exact quotient masses
and a monotonic coarsening lower bound over *all* omitted directions.
"""

import argparse
import hashlib
import itertools
import json
import math
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

D = Path(__file__).parent
N = 64
PX = Fraction(1, 1000)
PZ = Fraction(1, 10000)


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


def power(a, k):
    v = 1
    while k:
        if k & 1:
            v = mul(v, a)
        a = mul(a, a)
        k >>= 1
    return v


def trace(a):
    s = 0
    for _ in range(6):
        s ^= a
        a = mul(a, a)
    assert s in (0, 1)
    return s


def rows(exponents):
    return [
        sum(trace(mul(1 << j, power(a, e))) << a for a in range(N))
        for e in exponents
        for j in range(6)
    ]


def parity(a, b):
    return (a & b).bit_count() & 1


def independent(seq):
    b = {}
    out = []
    for a in seq:
        v = a
        while v:
            p = v.bit_length() - 1
            if p in b:
                v ^= b[p]
            else:
                b[p] = v
                out.append(a)
                break
    return out


def nullspace(seq, n=N):
    a = independent(seq)
    r = 0
    piv = []
    for q in range(n):
        j = next((i for i in range(r, len(a)) if a[i] >> q & 1), None)
        if j is None:
            continue
        a[r], a[j] = a[j], a[r]
        for i in range(len(a)):
            if i != r and a[i] >> q & 1:
                a[i] ^= a[r]
        piv.append(q)
        r += 1
    out = []
    for q in range(n):
        if q in piv:
            continue
        v = (1 << q) | sum((a[i] >> q & 1) << j for i, j in enumerate(piv))
        assert not any(parity(v, u) for u in seq)
        out.append(v)
    return out


def logicals(sx, sz):
    assert not any(parity(a, b) for a in sx for b in sz)
    lx = independent(sx + nullspace(sz))[len(sx) :]
    raw = independent(sz + nullspace(sx))[len(sz) :]
    k = N - len(sx) - len(sz)
    assert len(lx) == len(raw) == k
    piv = {}
    for z in raw:
        v = sum(parity(x, z) << i for i, x in enumerate(lx))
        while v:
            p = v.bit_length() - 1
            if p in piv:
                u, w = piv[p]
                v ^= u
                z ^= w
            else:
                piv[p] = (v, z)
                break
    lz = []
    for i in range(k):
        v = 1 << i
        z = 0
        while v:
            u, w = piv[v.bit_length() - 1]
            v ^= u
            z ^= w
        lz.append(z)
    assert all(parity(x, z) == int(i == j) for i, x in enumerate(lx) for j, z in enumerate(lz))
    return sx, sz, lx, lz


def code_parent():
    assert len({power(2, k) for k in range(63)}) == 63 and power(2, 63) == 1
    sx = independent([(1 << 64) - 1, *rows((1, 3, 5))])
    sz = independent([(1 << 64) - 1, *rows((1, 3, 5, 7, 9, 11))])
    assert (len(sx), len(sz)) == (19, 34)
    assert not any(parity(a, b) for a in sx for b in sz)
    return sx, sz


def z_units(code, patterns):
    sx, _sz, lx, _lz = code
    k = len(lx)
    cols = np.array(
        [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(64)], np.uint64
    )
    keys = []
    weights = []
    for w, a in enumerate(patterns):
        v = np.zeros(len(a), np.uint64)
        for j in range(w):
            v ^= cols[a[:, j]]
        keys.append(v)
        weights.append(np.full(len(a), 9999 ** (4 - w), np.uint64))
    v = np.concatenate(keys)
    u = np.concatenate(weights)
    order = np.argsort(v)
    v = v[order]
    u = u[order]
    at = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    mass = np.add.reduceat(u, at)
    syn = v[at] >> np.uint64(k)
    group = np.r_[0, np.flatnonzero(syn[1:] != syn[:-1]) + 1]
    return int(u.sum()) - int(np.maximum.reduceat(mass, group).sum()), len(group), len(at)


def z_independent(code):
    sx, _sz, lx, _lz = code
    k = len(lx)
    cols = [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(64)]
    t = defaultdict(Counter)
    for w in range(5):
        for pos in itertools.combinations(range(64), w):
            v = 0
            for q in pos:
                v ^= cols[q]
            t[v >> k][v & ((1 << k) - 1)] += 9999 ** (4 - w)
    return sum(sum(c.values()) - max(c.values()) for c in t.values())


def run():
    sx, sz = code_parent()
    parent = logicals(sx, sz)
    patterns = [
        np.array(list(itertools.combinations(range(64), w)), np.int16).reshape((-1, w))
        if w
        else np.zeros((1, 0), np.int16)
        for w in range(5)
    ]
    u, sy, c = z_units(parent, patterns)
    assert u == z_independent(parent)
    old = json.loads((D / "qec64-parity-next1112.json").read_text())["selected"]
    ui = Fraction(old["exact_upper"])
    lower = Fraction(u * 9999**60, 10000**64)
    print("parent bound", u, float(lower), "inc upper", float(ui), flush=True)
    return {
        "parent": parent,
        "patterns": patterns,
        "units": u,
        "lower": lower,
        "incumbent_upper": ui,
        "syndromes": sy,
        "classes": c,
    }


def mono(mask):
    return sum(int(a & mask == mask) << a for a in range(64))


def gauss(n, k):
    return math.prod((1 << (n - i)) - 1 for i in range(k)) // math.prod(
        (1 << (k - i)) - 1 for i in range(k)
    )


def grassmannian():
    # Enumerate all binary rank-three row spaces, keeping lexicographically
    # first basis; wedge coordinates come from six permutations (det mod2).
    spaces = {}
    for a in range(1, 64):
        for b in range(a + 1, 64):
            ab = a ^ b
            for c in range(b + 1, 64):
                if c == ab:
                    continue
                key = tuple(sorted((a, b, c, ab, a ^ c, b ^ c, ab ^ c)))
                spaces.setdefault(key, (a, b, c))
    triples = [m for m in range(64) if m.bit_count() == 3]
    Dirs = {}
    flats = {}
    for a, b, c in spaces.values():
        u = 0
        for j, m in enumerate(triples):
            t = [i for i in range(6) if m >> i & 1]
            det = (
                sum(
                    ((a >> i) & 1) * ((b >> k) & 1) * ((c >> l) & 1)
                    for i, k, l in itertools.permutations(t)
                )
                & 1
            )
            u |= det << j
        assert u and u not in Dirs
        Dirs[u] = (a, b, c)
        # Each affine fiber contains 8 points. Its indicator has the same
        # cubic leading coefficients regardless of the constant right-hand side.
        for rhs in range(8):
            w = sum(
                1 << x
                for x in range(64)
                if (parity(a, x) | parity(b, x) << 1 | parity(c, x) << 2) == rhs
            )
            assert w.bit_count() == 8 and w not in flats
            flats[w] = u
    assert len(Dirs) == gauss(6, 3) == 1395 and len(flats) == 11160
    # Complement-index (Hodge star) implements cubic pairing; it permutes
    # decomposable directions, checked exhaustively on the 1,395 elements.
    idx = {m: j for j, m in enumerate(triples)}
    star = lambda x: sum(((x >> j) & 1) << idx[63 ^ m] for j, m in enumerate(triples))
    assert {star(x) for x in Dirs} == set(Dirs)
    return triples, Dirs, flats


def collision_panel(sx, patterns, triples, dirs, flats):
    rm2 = [mono(m) for m in range(64) if m.bit_count() <= 2]
    rm3 = [mono(m) for m in range(64) if m.bit_count() <= 3]
    assert len(independent(rm2)) == 22 and len(independent(rm3)) == 42
    assert not any(parity(a, b) for a in rm2 for b in rm3)
    comp = independent(sx + rm2)[len(sx) :]
    assert len(comp) == 3 and len(independent(sx + comp)) == 22
    # ANF coefficient at a given degree-three monomial uses exact
    # Boolean Mobius inversion on the eight submasks.
    coefm = []
    for m in triples:
        sub = m
        v = 0
        while True:
            v |= 1 << sub
            if not sub:
                break
            sub = (sub - 1) & m
        coefm.append(v)
    # Verify both independently generated geometric and truth-value cubic
    # labels on every affine 3-flat.
    for v, u in flats.items():
        assert sum(parity(v, m) << i for i, m in enumerate(coefm)) == u
        assert not any(parity(v, r) for r in rm2)
    cols = np.array(
        [sum(((x >> q) & 1) << i for i, x in enumerate(sx)) for q in range(64)], np.uint64
    )
    keys = []
    masks = []
    weights = []
    for w, a in enumerate(patterns):
        v = np.zeros(len(a), np.uint64)
        m = v.copy()
        for j in range(w):
            v ^= cols[a[:, j]]
            m |= np.uint64(1) << a[:, j].astype(np.uint64)
        keys.append(v)
        masks.append(m)
        weights.append(np.full(len(a), 9999 ** (4 - w), np.uint64))
    v = np.concatenate(keys)
    m = np.concatenate(masks)
    u = np.concatenate(weights)
    order = np.argsort(v)
    v = v[order]
    m = m[order]
    u = u[order]
    at = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)]
    undeg = int(u.sum()) - int(np.maximum.reduceat(u, at[:-1]).sum())
    d = Counter()
    cached = {}
    total_pairs = 0
    for a, b in itertools.pairwise(at):
        if b - a <= 1:
            continue
        total_pairs += math.comb(int(b - a), 2)
        for i, j in itertools.combinations(range(a, b), 2):
            x = int(m[i] ^ m[j])
            if any(parity(x, r) for r in comp):
                continue
            # x already commutes with Sx; comp completes RM2, so x is
            # exactly in RM3 by rank+orthogonality. Every potential merge
            # is equal-mass, weight-four-to-four, with an affine 3-flat
            # difference. This check is exhaustive on the actual panel.
            assert x.bit_count() == 8 and int(u[i]) == int(u[j]) == 1
            if x not in cached:
                cached[x] = sum(parity(x, r) << k for k, r in enumerate(coefm))
            z = cached[x]
            assert z in dirs
            d[z] += 1
    assert cached == flats and set(d) == set(dirs) and set(d.values()) == {280}
    assert len(m) == 679121
    return {
        "error_patterns": len(m),
        "syndrome_groups": len(at) - 1,
        "largest_group": int(max(np.diff(at))),
        "undegenerate_risk_units": undeg,
        "all_unordered_pairs": total_pairs,
        "potential_rm3_merge_pairs": sum(d.values()),
        "unique_affine_3flat_differences": len(cached),
        "decomposable_directions": len(d),
        "merge_pairs_per_direction": 280,
    }


def walsh_spectrum(dirs):
    a = np.zeros(1 << 20, np.int32)
    a[list(dirs)] = 1
    h = 1
    while h < len(a):
        b = a.reshape(-1, 2 * h)
        u = b[:, :h].copy()
        v = b[:, h:].copy()
        b[:, :h] = u + v
        b[:, h:] = u - v
        h *= 2
    # Independently sample direct dot products with exact integer parity.
    r = random.Random(20270105)
    for x in [0, *list(dirs)[:16], *[r.randrange(1 << 20) for _ in range(64)]]:
        assert int(a[x]) == sum(1 - 2 * parity(x, z) for z in dirs)
    mask = np.ones(len(a), dtype=bool)
    mask[0] = False
    mask[list(dirs)] = False
    max_nondec = int(a[mask].max())
    values, counts = np.unique(a, return_counts=True)
    assert max_nondec == 115
    return a, max_nondec, {int(x): int(y) for x, y in zip(values, counts, strict=False)}


def complete():
    t = time.monotonic()
    r = run()
    sx, sz, lx, _lz = r["parent"]
    triples, dirs, flats = grassmannian()
    p = collision_panel(sx, r["patterns"], triples, dirs, flats)
    a, max_nondec, spectrum = walsh_spectrum(dirs)
    # All rank-33 candidates here contain RM2 plus an 11-dimensional
    # cubic space W. X-centralizer cubic space V is Hodge(W^perp).
    # If V contains a decomposable direction, its affine 3-flat
    # truth table is a nontrivial weight-eight logical X. The 35
    # complementary error pairs, each weight four, are mutually disjoint.
    x_lower = Fraction(math.comb(8, 4) // 2) * PX**4 * (1 - PX) ** 60
    # Otherwise W^perp contains no decomposable direction because Hodge
    # preserves the Grassmannian. Use exact character orthogonality:
    # |W cap D| = |W^perp|^-1 sum_{u in W^perp} Fourier(1_D)(u).
    # Bound every nonzero dual direction by max_nondec.
    max_grass = (len(dirs) + ((1 << 9) - 1) * max_nondec) // (1 << 9)
    z_units_lower = p["undegenerate_risk_units"] - max_grass * p["merge_pairs_per_direction"]
    # A merged logical class raises success by at most one mass unit
    # per pair; counting all pairs is conservative even with >2 classes.
    z_lower = Fraction(z_units_lower * 9999**60, 10000**64)
    assert (
        r["lower"] > r["incumbent_upper"]
        and x_lower > r["incumbent_upper"]
        and z_lower > r["incumbent_upper"]
    )
    return {
        "schema": "apedp.qec64-r5-affine-exterior-obstruction/v1",
        "source_sha256": {
            f: hashlib.sha256((D / f).read_bytes()).hexdigest()
            for f in ("qec64_r5_affine_evaluation.py", "qec64-parity-next1112.json")
        },
        "physical_data": 64,
        "logical": 12,
        "channel": {
            "pX": str(PX),
            "pZ": str(PZ),
            "independent_components": True,
            "ideal_syndrome": True,
        },
        "incumbent_exact_upper": str(r["incumbent_upper"]),
        "incumbent_upper": float(r["incumbent_upper"]),
        "trace_parent": {
            "field_polynomial": "x^6+x+1",
            "sx": [str(v) for v in sx],
            "sz_parent": [str(v) for v in sz],
            "parent_logicals": len(lx),
            "parent_Z_units": r["units"],
            "parent_Z_lower_exact": str(r["lower"]),
            "parent_Z_lower": float(r["lower"]),
            "full_parent_quotient_classes": r["classes"],
            "full_parent_syndromes": r["syndromes"],
            "all_constant_containing_rank33_hyperplanes_excluded": (1 << 33) - 1,
            "scope": "coarsening quotient by parent Sz can only decrease syndrome sum-minus-max, so full-parent lower applies to each smaller Sz rank33",
        },
        "cubic_family": {
            "rank_sx": 19,
            "rank_rm2": 22,
            "rank_rm3": 42,
            "cubic_W_dimension": 11,
            "cubic_dual_dimension": 9,
            "number_of_distinct_W": str(gauss(20, 11)),
            "all_cubic_subspaces_excluded": True,
            "collision_panel": p,
            "walsh_spectrum": spectrum,
            "max_nonzero_nondecomposable_coefficient": max_nondec,
            "walsh_sha256": hashlib.sha256(a.astype("<i4").tobytes()).hexdigest(),
            "max_decomposables_in_W_if_dual_decomposable_free": max_grass,
            "X_weight8_branch_disjoint_pairs": math.comb(8, 4) // 2,
            "X_weight8_branch_lower_exact": str(x_lower),
            "X_weight8_branch_lower": float(x_lower),
            "no_X_weight8_branch_Z_units_lower": z_units_lower,
            "no_X_weight8_branch_Z_lower_exact": str(z_lower),
            "no_X_weight8_branch_Z_lower": float(z_lower),
            "scope": "two exhaustive algebraic alternatives for W; no generated code can improve incumbent within these fixed Sx/polynomial-form restrictions",
        },
        "elapsed_seconds": time.monotonic() - t,
        "incumbent_promoted": False,
        "no_global_optimality_or_hardware_claim": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(complete(), indent=2) + "\n")
