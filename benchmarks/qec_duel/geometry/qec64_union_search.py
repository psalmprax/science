"""Exact bounded extension from consecutive cyclic roots to coset unions."""

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from qec64_cyclic_css import POW, PX, PZ, basis, dual, mul, orth
from qec64_highrate import as_json, independent_z, pattern_panel, tail

N = 63
D = Path(__file__).parent
SOURCE = "b583f2f185be2263a0e0551b43d1a02588eeceb3"


def cosets():
    out = []
    seen = set()
    for i in range(N):
        if i in seen:
            continue
        c = []
        j = i
        while j not in c:
            c.append(j)
            j = 2 * j % N
        out.append(c)
        seen.update(c)
    return out


def enumerate_unions():
    co = cosets()
    C = len(co)
    full = (1 << C) - 1
    site = {i: j for j, c in enumerate(co) for i in c}
    unit = [x for x in range(N) if math.gcd(x, N) == 1]
    perms = {tuple(site[u * c[0] % N] for c in co) for u in unit}
    deg = [sum(len(c) for i, c in enumerate(co) if m >> i & 1) for m in range(1 << C)]

    def perm(m, a):
        return sum(1 << a[i] for i in range(C) if m >> i & 1)

    neg = tuple(site[-c[0] % N] for c in co)
    bound = [1] * (1 << C)
    cert = [None] * (1 << C)
    for u in unit:
        for start in range(N):
            m = 0
            for length in range(1, N):
                m |= 1 << site[(start + (length - 1) * u) % N]
                if m == full:
                    break
                if length + 1 > bound[m]:
                    bound[m] = length + 1
                    cert[m] = (start, u, length)
    for i in range(C):
        for m in range(1 << C):
            if m >> i & 1 and bound[m ^ (1 << i)] > bound[m]:
                bound[m] = bound[m ^ (1 << i)]
                cert[m] = cert[m ^ (1 << i)]
    rows = []
    for a in range(1 << C):
        if bound[a] < 13:
            continue
        rem = full ^ perm(a, neg)
        b = rem
        while True:
            k = N - deg[a] - deg[b]
            if k >= 12 and bound[b] >= 3 and (a, b) == min((perm(a, u), perm(b, u)) for u in perms):
                rows.append((a, b, k, bound[a], bound[b], deg[a], deg[b], cert[a], cert[b]))
            if not b:
                break
            b = (b - 1) & rem
    return sorted(rows), co


def generator_union(m, co):
    roots = sorted(v for i, c in enumerate(co) if m >> i & 1 for v in c)
    poly = [1]
    for e in roots:
        p = [0] * (len(poly) + 1)
        for i, v in enumerate(poly):
            p[i] ^= mul(v, POW[e])
            p[i + 1] ^= v
        poly = p
    assert all(v in (0, 1) for v in poly)
    # Verify exactly the declared roots, not merely a subset.
    found = []
    for e in range(N):
        v = 0
        for c in reversed(poly):
            v = mul(v, POW[e]) ^ c
        if not v:
            found.append(e)
    assert found == roots
    return sum(v << i for i, v in enumerate(poly))


def make_code(row, co):
    a, b, k, _dx, _dz, da, db, _ca, _cb = row
    gx = generator_union(a, co)
    gz = generator_union(b, co)
    cx = [gx << q for q in range(N - da)]
    cz = [gz << q for q in range(N - db)]
    sx = dual(cz)
    sz = dual(cx)
    assert len(sx) + len(sz) == N - k and all(not orth(x, z) for x in sx for z in sz)
    base = list(sx)
    lx = []
    for v in cx:
        if len(basis([*base, v])) > len(base):
            base.append(v)
            lx.append(v)
    base = list(sz)
    raw = []
    for v in cz:
        if len(basis([*base, v])) > len(base):
            base.append(v)
            raw.append(v)
    piv = {}
    for z in raw:
        v = sum(orth(x, z) << i for i, x in enumerate(lx))
        while v:
            h = v.bit_length() - 1
            if h in piv:
                u, w = piv[h]
                v ^= u
                z ^= w
            else:
                piv[h] = (v, z)
                break
    assert len(lx) == len(piv) == k
    lz = []
    for i in range(k):
        v = 1 << i
        z = 0
        while v:
            u, w = piv[v.bit_length() - 1]
            v ^= u
            z ^= w
        lz.append(z)
    sz += [1 << 63]
    assert all(orth(x, z) == int(i == j) for i, x in enumerate(lx) for j, z in enumerate(lz))
    assert len(basis(sx + lx)) == len(sx) + k and len(basis(sz + lz)) == len(sz) + k
    assert all(not orth(x, z) for x in sx for z in sz + lz) and all(
        not orth(x, z) for x in lx for z in sz
    )
    return sx, sz, lx, lz


def z_units(code, panel, maxw):
    sx, _sz, lx, _lz = code
    k = len(lx)
    cols = np.array(
        [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(N)], np.uint64
    )
    keys = []
    weights = []
    for w, a in enumerate(panel[: maxw + 1]):
        v = np.zeros(len(a), np.uint64)
        for i in range(w):
            v ^= cols[a[:, i]]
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
    return int(u.sum()) - int(np.maximum.reduceat(mass, group).sum())


def lower(units):
    return Fraction(units * 9999**59, 10000**63)


def bound(units, dx):
    lo = lower(units)
    z = lo + tail(PZ, 4)
    x = tail(PX, (dx - 1) // 2)
    return lo, z + x - z * x


def row_result(par, units):
    a, b, k, dx, dz, da, db, ca, cb = par
    lo, hi = bound(units, dx)
    return {
        "unions": [a, b],
        "logical_qubits": k,
        "distance_x_lower": dx,
        "distance_z_lower": dz,
        "degree_xz": [da, db],
        "BCH_cert_xz": [ca, cb],
        "z_units": units,
        "failure_lower": float(lo),
        "failure_upper": float(hi),
        "exact_lower": str(lo),
        "exact_upper": str(hi),
    }


def main():
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = Fraction(old["exact_lower"])
    panel = pattern_panel()
    rows, co = enumerate_unions()
    full = []
    pruned = []
    for _i, par in enumerate(rows):
        code = make_code(par, co)
        u = z_units(code, panel, 3)
        if lower(u) >= prior:
            pruned.append(
                {"unions": list(par[:2]), "logical_qubits": par[2], "weight_le3_units": u}
            )
        else:
            u4 = z_units(code, panel, 4)
            full.append(row_result(par, u4))
            print("survivor", par[:5], u, u4, float(bound(u4, par[3])[1]), flush=True)
    full.sort(key=lambda r: (Fraction(r["exact_upper"]), -r["logical_qubits"], r["unions"]))
    best = min(
        (r for r in full if r["logical_qubits"] == 12), key=lambda r: Fraction(r["exact_upper"])
    )
    par = next(p for p in rows if list(p[:2]) == best["unions"])
    code = make_code(par, co)
    assert independent_z(code) == best["z_units"]
    out = {
        "source_APEDP_head": SOURCE,
        "root_unions_modulo_unit_coordinate_permutations": len(rows),
        "same_k12": sum(r[2] == 12 for r in rows),
        "pruned_le3": pruned,
        "fully_scored_le4": full,
        "best_k12": {**best, **as_json(code)},
        "prior_exact_lower": str(prior),
        "strict_win": Fraction(best["exact_upper"]) < prior,
        "scope": "All unions of binary cyclotomic cosets with certified X BCH bound>=13 under unit-step progression and Z bound>=3, k>=12; unit coordinate permutation equivalence and exact low-weight cutoff. Ideal iid code-capacity only.",
    }
    (D / "qec64-union-search.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
