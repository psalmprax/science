"""Finite-geometry CSS construction search; exploratory, data-only code capacity.
No promotion or canonical gate change. Selection: pX=.001 pZ=.0001;
other rates predeclared as sensitivity (not independent hardware evidence).
"""

import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import permutations, product

import numpy as np
from scientia_x.omega_field_isotopy import tmul

from apedp_dyn.vqc.five_qubit import FIVE_QUBIT_STABILIZERS
from apedp_dyn.vqc.qec_code_capacity import (
    _distance,
    _exact_css_axis_failure,
    _rref,
    five_qubit_code_capacity,
)

N = 15


def poly_product(a, b):
    z = 0
    while b:
        if b & 1:
            z ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 0x13  # x^4+x+1, GF16
    return z


def geometry_spaces():
    # Use SCIENTIA-X tensor contraction engine for the field powers.
    t = [[poly_product(1 << i, 1 << j) for j in range(4)] for i in range(4)]
    powers = [1]
    for _ in range(14):
        powers.append(tmul(t, powers[-1], 2))
    assert len(set(powers)) == 15 and tmul(t, powers[-1], 2) == 1
    assert all(tmul(t, a, b) == poly_product(a, b) for a, b in product(range(16), repeat=2))
    cosets = []
    seen = set()
    for i in range(15):
        if i in seen:
            continue
        c = []
        j = i
        while j not in c:
            c.append(j)
            j = (2 * j) % 15
        seen.update(c)
        cosets.append(c)
    blocks = []
    for c in cosets:
        r = [sum(((powers[(c[0] * q) % 15] >> j) & 1) << q for q in range(N)) for j in range(4)]
        rows = _rref(r, N)
        assert len(rows) == len(c)
        blocks.append(rows)
    spaces = []
    for mask in range(1 << len(cosets)):
        rows = _rref(tuple(r for i, b in enumerate(blocks) if (mask >> i) & 1 for r in b), N)
        if len(rows) not in range(3, 10):
            continue
        assert len(rows) == sum(len(b) for i, b in enumerate(blocks) if (mask >> i) & 1)
        spaces.append((tuple(c[0] for i, c in enumerate(cosets) if mask >> i & 1), rows))
    return spaces


def group(rows):
    g = [0]
    for r in rows:
        g += [x ^ r for x in g]
    return set(g)


def exact_axis_hist(n, stabilizers, checks):
    """Independent exact translate partition; no RREF/coset-reduction routine."""
    if any(type(r) is not int or r <= 0 or r >= 1 << n for r in (*stabilizers, *checks)):
        raise ValueError("invalid check row")
    if len(group(stabilizers)) != 1 << len(stabilizers) or len(group(checks)) != 1 << len(checks):
        raise ValueError("rank-deficient checks")
    if any((x & z).bit_count() & 1 for x, z in product(stabilizers, checks)):
        raise ValueError("noncommuting checks")
    span = group(stabilizers)
    remaining = set(range(1 << n))
    syndromes = defaultdict(list)
    distance = n + 1
    while remaining:
        e = min(remaining)
        coset = {e ^ s for s in span}
        assert coset <= remaining
        remaining -= coset
        syndrome = tuple((e & r).bit_count() % 2 for r in checks)
        assert all(tuple((v & r).bit_count() % 2 for r in checks) == syndrome for v in coset)
        h = Counter(v.bit_count() for v in coset)
        syndromes[syndrome].append(h)
        if not any(syndrome) and e != 0:
            distance = min(distance, min(h))
    return syndromes, distance


def exact_failure(hist, n, p):
    if not isinstance(p, Fraction) or not 0 <= p <= Fraction(1, 2):
        raise ValueError("invalid probability")
    a, b = p.numerator, p.denominator
    w = [a**i * (b - a) ** (n - i) for i in range(n + 1)]
    failure = 0
    total = 0
    for classes in hist.values():
        mass = [sum(c * w[i] for i, c in h.items()) for h in classes]
        total += sum(mass)
        failure += sum(mass) - max(mass)
    assert total == b**n
    return Fraction(failure, b**n)


def candidate_failure(hx, hz, px, pz):
    ax, dx = exact_axis_hist(N, hx, hz)
    az, dz = exact_axis_hist(N, hz, hx)
    fx, fz = exact_failure(ax, N, px), exact_failure(az, N, pz)
    for a, b, p, f in [(hx, hz, px, fx), (hz, hx, pz, fz)]:
        native = _exact_css_axis_failure(N, _rref(a, N), b, float(p))
        assert math.isclose(native, float(f), abs_tol=1e-13, rel_tol=1e-8), (native, float(f))
    assert dx == _distance(N, _rref(hx, N), hz) and dz == _distance(N, _rref(hz, N), hx)
    return fx + fz - fx * fz, dx, dz, fx, fz


def mask(p):
    return sum((c in "XY") << i for i, c in enumerate(p)) | sum(
        (c in "ZY") << (i + 5) for i, c in enumerate(p)
    )


def sym(a, b):
    return (((a & 31) & (b >> 5)).bit_count() + ((a >> 5) & (b & 31)).bit_count()) & 1


def five_classes():
    gs = tuple(mask(x) for x in FIVE_QUBIT_STABILIZERS)
    span = group(gs)
    rem = set(range(1 << 10))
    rows = []
    while rem:
        e = min(rem)
        c = sorted(e ^ s for s in span)
        rem -= set(c)
        syn = sum(sym(e, g) << i for i, g in enumerate(gs))
        rows.append((syn, c))
    rows.sort()
    assert len(rows) == 64 and all(len(c) == 16 for _, c in rows)
    assert [s for s, c in rows] == [i for i in range(16) for _ in range(4)]
    arr = np.array([e for _, c in rows for e in c], dtype=np.int64)
    labels = np.array([((arr >> i) & 1) | (((arr >> (i + 5)) & 1) << 1) for i in range(5)])
    return labels


def five_best_channel(probs):
    """All 6^5 local Clifford-axis choices scored by exact integer ML cosets."""
    from math import lcm

    if len(probs) != 4 or any(p < 0 for p in probs) or sum(probs) != 1:
        raise ValueError("bad channel")
    labels = five_classes()
    perms = np.array([(0, *s) for s in permutations((1, 2, 3))])
    best = None
    ties = 0
    worst = None
    den = lcm(*(p.denominator for p in probs))
    w = np.array([int(p * den) for p in probs], dtype=object)
    D = den**5
    for ids in product(range(6), repeat=5):
        mapped = perms[np.array(ids)[:, None], labels]
        mass = w[mapped].prod(axis=0).reshape(16, 4, 16).sum(2)
        assert mass.sum() == D
        fail = sum(sum(s) - max(s) for s in mass)
        if best is None or fail < best:
            best = fail
            ties = 1
            sel = ids
        elif fail == best:
            ties += 1
        if worst is None or fail > worst:
            worst = fail
    f = Fraction(best, D)
    return f, ties, sel, Fraction(worst, D)


def best_five(px, pz):
    """Exact enumeration all 7776 orientations at independent X/Z noise."""
    probs = ((1 - px) * (1 - pz), px * (1 - pz), (1 - px) * pz, px * pz)
    f, ties, sel, worst = five_best_channel(probs)
    native = five_qubit_code_capacity(float(px), float(pz), logical_blocks=3)["p_logical_total"]
    return {
        "tested_orientations": 7776,
        "best_per_block": float(f),
        "best_total": float(1 - (1 - f) ** 3),
        "identity_total": native,
        "orientation": sel,
        "exact_best_total": str(1 - (1 - f) ** 3),
        "ties": ties,
        "worst_per_block": float(worst),
    }


def main():
    px, pz = Fraction(1, 1000), Fraction(1, 10000)
    spaces = geometry_spaces()
    all_valid = []
    rank_pairs = 0
    for (xids, hx), (zids, hz) in product(spaces, repeat=2):
        if len(hx) + len(hz) != 12 or any((x & z).bit_count() & 1 for x, z in product(hx, hz)):
            continue
        rank_pairs += 1
        dx = _distance(N, hx, hz)
        dz = _distance(N, hz, hx)
        if min(dx, dz) < 3:
            continue
        failure, dx, dz, fx, fz = candidate_failure(hx, hz, px, pz)
        all_valid.append((failure, xids, zids, hx, hz, dx, dz, fx, fz))
    assert all_valid
    all_valid.sort()
    failure, xids, zids, hx, hz, dx, dz, fx, fz = all_valid[0]
    base = best_five(px, pz)
    grid = []
    for p, q in [
        (1e-4, 1e-5),
        (1e-3, 1e-4),
        (1e-2, 1e-3),
        (1e-3, 1e-3),
        (1e-4, 1e-3),
        (1e-3, 1e-5),
    ]:
        a, b = Fraction(str(p)), Fraction(str(q))
        f, _v, _w, _fxi, _fzi = candidate_failure(hx, hz, a, b)
        bb = best_five(a, b)
        grid.append(
            {
                "px": p,
                "pz": q,
                "css_failure": float(f),
                "five_best": bb["best_total"],
                "five_identity": bb["identity_total"],
                "ratio": bb["best_total"] / float(f),
            }
        )
    result = {
        "scope": "code-capacity, independent X/Z, ideal syndrome, all logical payloads, exploratory known family; no repeated-round/hardware/novelty claim",
        "prediction": "n=15 and k=3 fixed; biased CSS will permit lower failure than exact five-qubit block baseline; also report reverse bias and equal bias counterexamples",
        "spaces": len(spaces),
        "commuting_rank_pairs": rank_pairs,
        "distance_admitted_pairs": len(all_valid),
        "best": {
            "hx_cosets": xids,
            "hz_cosets": zids,
            "hx": hx,
            "hz": hz,
            "dx": dx,
            "dz": dz,
            "failure": float(failure),
            "exact_failure": str(failure),
            "x_failure": float(fx),
            "z_failure": float(fz),
            "vs_optimized_five_ratio": base["best_total"] / float(failure),
            "check_weights_x": [x.bit_count() for x in hx],
            "check_weights_z": [x.bit_count() for x in hz],
        },
        "five_baseline": base,
        "grid": grid,
        "all_valid": [
            {"x": x, "z": z, "dx": d, "dz": e, "failure": float(f)}
            for f, x, z, _, _, d, e, _, _ in all_valid
        ],
    }
    print(json.dumps(result, indent=2))
    open("qec_receipt.json", "w").write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
