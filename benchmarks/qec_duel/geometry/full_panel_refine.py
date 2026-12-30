"""Refine selected orientation using all weight<=4 probabilities, then exact integers."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
from css_subspace_search import basis, red
from grassl_compare import compare, sym
from orient_search import P, orient, perms

OLD = json.load(open("orient-receipt.json"))["selected"]
start = time.monotonic()
rng = np.random.default_rng(2026122657)
# Candidate already oriented, so identity represents it.
base = json.load(open("neighbor-orients.json"))["selected"]
g = base["stabilizers"]
B = basis(g, 30)
pos = []
labels = []
keys = []
for w in range(5):
    for sites in itertools.combinations(range(15), w):
        for ls in itertools.product((1, 2, 3), repeat=w):
            e = sum(
                ((l & 1) << i) | ((l >> 1) << (15 + i)) for i, l in zip(sites, ls, strict=False)
            )
            pos.append(sites + (15,) * (4 - w))
            labels.append(ls + (0,) * (4 - w))
            keys.append((sum(sym(e, r) << i for i, r in enumerate(B)), red(e, B)))
pos = np.array(pos, dtype=np.int8)
labels = np.array(labels, dtype=np.int8)
total = P[0] ** 15
d = {x: i for i, x in enumerate(sorted(set(keys)))}
grp = np.array([d[x] for x in keys], dtype=np.int32)
gsy = np.array([r[0] for r in sorted(d)], dtype=np.int32)
cache = {}


def score(v):
    k = tuple(map(int, v))
    z = cache.get(k)
    if z is None:
        lookup = np.concatenate((P[perms[v]] / P[0], np.ones((1, 4))), axis=0)
        vals = total * np.prod(lookup[pos, labels], axis=1)
        m = np.bincount(grp, weights=vals, minlength=len(gsy))
        maxs = np.zeros(4096)
        np.maximum.at(maxs, gsy, m)
        z = float(m.sum() - maxs.sum())
        cache[k] = z
    return z


def local(v):
    s = score(v)
    for _ in range(10):
        changed = False
        for i in rng.permutation(15):
            o = v[i]
            best = o
            z = s
            for k in range(6):
                if k == o:
                    continue
                v[i] = k
                t = score(v)
                if t < z - 1e-15:
                    best = k
                    z = t
            v[i] = best
            if best != o:
                changed = True
                s = z
        if not changed:
            break
    return s


def main():
    pool = []
    for k in range(8):
        v = np.zeros(15, dtype=np.int8)
        if k:
            v[rng.choice(15, size=3, replace=False)] = rng.integers(0, 6, 3)
        s = local(v)
        pool.append((s, tuple(map(int, v))))
        print(k, s, len(cache), round(time.monotonic() - start, 1), flush=True)
    # Exhaust pair neighborhood of best finalist on the full weight<=4 training objective.
    s, o = min(pool)
    v = np.array(o, dtype=np.int8)
    best = s
    key = None
    for i, j in itertools.combinations(range(15), 2):
        a, b = v[i], v[j]
        for k, l in itertools.product(range(6), repeat=2):
            if a == k or b == l:
                continue
            v[i], v[j] = k, l
            z = score(v)
            if z < best - 1e-15:
                best = z
                key = (i, j, k, l)
        v[i], v[j] = a, b
    if key is not None:
        i, j, k, l = key
        v[i], v[j] = k, l
        s = local(v)
        pool.append((s, tuple(map(int, v))))
    rr = []
    for s, o in sorted(set(pool))[:5]:
        r = compare(orient(g, o), "full-panel refinement", wmax=4)
        r.update(
            orientation=list(o),
            training=s,
            guaranteed_prior_over_new=OLD["failure_lower"] / r["failure_upper"],
        )
        rr.append(r)
    result = {
        "base": base,
        "evaluations": len(cache),
        "finalists": rr,
        "selected": min(rr, key=lambda r: r["failure_upper"]),
        "elapsed": time.monotonic() - start,
    }
    Path("full-panel-refinement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["selected"]["failure_upper"], flush=True)


if __name__ == "__main__":
    main()
