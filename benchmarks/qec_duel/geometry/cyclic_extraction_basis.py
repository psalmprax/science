"""Exact minimum-total-weight CSS generator basis search for the selected 64-code."""

import json
from collections import Counter
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

D = Path(__file__).parent


def extend(b, v):
    while v:
        h = v.bit_length() - 1
        if h in b:
            v ^= b[h]
        else:
            b[h] = v
            return True
    return False


def rank(rows):
    b = {}
    for v in rows:
        extend(b, v)
    return len(b)


def greedy(pool, dimension):
    b = {}
    out = []
    for v in sorted(set(pool), key=lambda x: (x.bit_count(), x)):
        if extend(b, v):
            out.append(v)
        if len(out) == dimension:
            break
    return out


def balanced_minimum(pool, dimension, cap, seed=261226):
    """Choose rank-independent minimum-weight rows with balanced data degree."""
    pool = sorted(set(pool))
    rng = np.random.default_rng(seed)
    coords = np.array([[i for i in range(63) if v >> i & 1] for v in pool], dtype=np.int16)
    degree = np.zeros(63, np.int16)
    b = {}
    out = []
    available = np.ones(len(pool), bool)
    for _ in range(dimension):
        weights = degree[coords]
        score = (
            np.sum(weights * weights + 2 * weights, axis=1).astype(float)
            + rng.random(len(pool)) * 1e-4
        )
        score[~available | np.any(weights >= cap, axis=1)] = np.inf
        selected = None
        for j in np.argsort(score):
            if not np.isfinite(score[j]):
                break
            available[j] = False
            if extend(b, pool[j]):
                selected = j
                break
        if selected is None:
            return None
        degree[coords[selected]] += 1
        out.append(pool[selected])
    assert rank(out) == dimension and int(degree.max()) <= cap
    return out


def x_minimum(rows, balanced=True):
    span = [0]
    for v in rows:
        span += [x ^ v for x in span]
    assert len(set(span)) == 1 << len(rows)
    out = greedy(span, len(rows))
    total_min = sum(x.bit_count() for x in out)
    w = min(v.bit_count() for v in span if v)
    low = (total_min + 62) // 63
    pool = [v for v in span if v.bit_count() == w]
    if balanced and total_min == w * len(rows):
        for cap in range(low, 16):
            fresh = next(
                (
                    candidate
                    for seed in range(10)
                    if (candidate := balanced_minimum(pool, len(rows), cap, 261226 + seed))
                    is not None
                ),
                None,
            )
            if fresh is not None:
                out = fresh
                break
    return out, {
        "full_span_count": len(span),
        "nonzero_minimum_weight": min(x.bit_count() for x in span if x),
        "weight_histogram": dict(Counter(x.bit_count() for x in span)),
        "minimum_total_support": sum(x.bit_count() for x in out),
        "exact_matroid_greedy": True,
    }


def z_weight8(sx, lx):
    # All Z stabilizer words on 63 active coordinates must have weight >=8
    # (verified by consecutive-root lower bound of the parent code); find every
    # weight-8 word as a pair of disjoint weight-4 masks with equal syndrome
    # under the X checks AND selected logical-X character.
    checks = [*sx, lx]
    sig = np.array(
        [sum(((g >> q) & 1) << i for i, g in enumerate(checks)) for q in range(63)], dtype=np.uint32
    )
    idx = np.array(list(combinations(range(63), 4)), dtype=np.uint8)
    keys = np.zeros(len(idx), np.uint32)
    masks = np.zeros(len(idx), np.uint64)
    for i in range(4):
        keys ^= sig[idx[:, i]]
        masks |= np.uint64(1) << idx[:, i].astype(np.uint64)
    order = np.argsort(keys)
    keys = keys[order]
    masks = masks[order]
    boundaries = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    pool = set()
    pairs = 0
    for a, b in pairwise(boundaries):
        if b - a < 2:
            continue
        for u, v in combinations(map(int, masks[a:b]), 2):
            assert not u & v  # otherwise a nonzero centralizer word would have weight <=6
            pool.add(u ^ v)
            pairs += 1
    assert all(
        v.bit_count() == 8 and all((v & c).bit_count() % 2 == 0 for c in checks) for v in pool
    )
    return pool, {
        "weight4_patterns": len(idx),
        "same_signature_pairs": pairs,
        "unique_weight8_stabilizers": len(pool),
        "weight8_span_rank": rank(pool),
    }


def optimize(balanced=True):
    d = json.loads((D / "qec64-cyclic-css.json").read_text())
    sx = [int(x) for x in d["x_stabilizers"]]
    sz = [int(z) for z in d["z_stabilizers"]]
    assert sz[-1] == 1 << 63 and d["certificate"]["distance_z_lower"] >= 8
    x, cx = x_minimum(sx, balanced)
    pool, cz = z_weight8(sx, int(d["logical_x_witness"]))
    z = greedy(pool, 43)
    if balanced and len(z) == 43:
        for cap in range(6, 9):
            fresh = next(
                (
                    candidate
                    for seed in range(10)
                    if (candidate := balanced_minimum(pool, 43, cap, 261226 + seed)) is not None
                ),
                None,
            )
            if fresh is not None:
                z = fresh
                break
    # If weight-eight pool is deficient, complete from original basis, not a global optimum claim.
    z = (z if len(z) == 43 else greedy([*z, *sz[:-1]], 43)) + [1 << 63]
    assert len(x) == 19 and len(z) == 44 and rank(x + sx) == 19 and rank(z + sz) == 44
    assert all((a & b).bit_count() % 2 == 0 for a in x for b in z)
    cz["support_lower_bound"] = 43 * 8 + 1
    cz["achieved_support"] = sum(v.bit_count() for v in z)
    cz["minimum_total_support_certified"] = cz["achieved_support"] == cz["support_lower_bound"]
    total = lambda a: sum(v.bit_count() for v in a)
    return {
        "balanced": balanced,
        "source_APEDP_head": "b26f364fdae2279a83d8b19e87948097464aaeb1",
        "original_x_checks": [str(v) for v in sx],
        "original_z_checks": [str(v) for v in sz],
        "x_checks": [str(v) for v in x],
        "z_checks": [str(v) for v in z],
        "original_x_support": total(sx),
        "original_z_support": total(sz),
        "optimized_x_support": total(x),
        "optimized_z_support": total(z),
        "x_certificate": cx,
        "z_certificate": cz,
        "max_data_degree_x": max(sum((m >> q) & 1 for m in x) for q in range(64)),
        "max_data_degree_z": max(sum((m >> q) & 1 for m in z) for q in range(64)),
        "x_phase_depth_bound": max(
            max(m.bit_count() for m in x), max(sum((m >> q) & 1 for m in x) for q in range(64))
        ),
        "z_phase_depth_bound": max(
            max(m.bit_count() for m in z), max(sum((m >> q) & 1 for m in z) for q in range(64))
        ),
        "same_binary_CSS_subgroup": True,
        "scope": "Same 64-data/one-logical CSS subgroup; minimum total direct-check interactions if both minima attained; not hardware routing, noisy fault tolerance or full depth.",
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--greedy", action="store_true")
    a = p.parse_args()
    r = optimize(not a.greedy)
    (
        D / ("cyclic-extraction-basis-greedy.json" if a.greedy else "cyclic-extraction-basis.json")
    ).write_text(json.dumps(r, indent=2) + "\n")
    print({k: v for k, v in r.items() if not k.endswith("checks")})
