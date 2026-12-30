"""Local Clifford orientation search on published Grassl stabilizer; frozen channel.
Selection uses low-weight exact-pattern floating mass; promoted candidates use
independent integer mass bounds up to weight four. This is equivalent-code noise tailoring.
"""

import itertools
import json
import time
from pathlib import Path

import numpy as np
from css_subspace_search import basis, red
from grassl_compare import compare as compare
from grassl_compare import mask, rows, sym

P = np.array([0.999 * 0.9999, 0.001 * 0.9999, 0.999 * 0.0001, 0.001 * 0.0001], dtype=np.float64)
perms = np.array([(0, *x) for x in itertools.permutations((1, 2, 3))], dtype=np.int8)
G = [mask(x) | (mask(z) << 15) for x, z in rows]
B = basis(G, 30)
assert len(B) == 12 and all(sym(x, y) == 0 for x in B for y in B)


def make_panel(maxw=3):
    p = []
    l = []
    sy = []
    key = []
    for w in range(maxw + 1):
        for pos in itertools.combinations(range(15), w):
            for labels in itertools.product((1, 2, 3), repeat=w):
                e = sum(
                    (int(x & 1) << i) + (int(x >> 1) << (15 + i))
                    for i, x in zip(pos, labels, strict=False)
                )
                s = sum(sym(e, r) << i for i, r in enumerate(B))
                k = (s, red(e, B))
                p.append(pos + (15,) * (maxw - w))
                l.append(labels + (0,) * (maxw - w))
                sy.append(s)
                key.append(k)
    groups = {v: i for i, v in enumerate(sorted(set(key)))}
    g = np.array([groups[k] for k in key], dtype=np.int32)
    gsy = np.array([k[0] for k in sorted(groups)], dtype=np.int32)
    return np.array(p, dtype=np.int8), np.array(l, dtype=np.int8), g, gsy


pos, labels, groups, gsy = make_panel()
total = P[0] ** 15


def evaluate(code):
    lookup = np.concatenate((P[perms[code]] / P[0], np.ones((1, 4))), axis=0)
    vals = total * np.prod(lookup[pos, labels], axis=1)
    m = np.bincount(groups, weights=vals, minlength=len(gsy))
    maxs = np.zeros(4096)
    np.maximum.at(maxs, gsy, m)
    return float(m.sum() - maxs.sum())


def orient(stabilizers, code):
    out = []
    for e in stabilizers:
        y = 0
        for i, k in enumerate(code):
            v = ((e >> i) & 1) | (((e >> (15 + i)) & 1) << 1)
            n = int(perms[k, v])
            y |= (n & 1) << i | (n >> 1) << (15 + i)
        out.append(y)
    return out


def main():
    start = time.monotonic()
    rng = np.random.default_rng(20261226)
    cache = {}
    runs = []

    def score(code):
        k = tuple(map(int, code))
        v = cache.get(k)
        if v is None:
            v = evaluate(code)
            cache[k] = v
        return v

    for seed in range(24):
        v = np.zeros(15, dtype=np.int8) if seed == 0 else rng.integers(0, 6, 15, dtype=np.int8)
        s = score(v)
        for _step in range(15):
            changed = False
            for i in rng.permutation(15):
                original = v[i]
                best = original
                local = s
                for k in range(6):
                    if k == original:
                        continue
                    v[i] = k
                    z = score(v)
                    if z < local - 1e-15:
                        best = k
                        local = z
                v[i] = best
                if best != original:
                    s = local
                    changed = True
            if not changed:
                break
        runs.append((s, tuple(map(int, v))))
        print(
            "run",
            seed,
            "score",
            s,
            "evals",
            len(cache),
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    candidates = sorted(set(runs))[:6]
    results = []
    original = compare(G, "published Grassl", wmax=4)
    for s, k in candidates:
        r = compare(orient(G, k), "local-Clifford oriented Grassl", wmax=4)
        r.update(
            orientation=list(k),
            training_weight3_score=s,
            guaranteed_improvement_vs_published=original["failure_lower"] / r["failure_upper"],
        )
        results.append(r)
    best = min(results, key=lambda r: r["failure_upper"])
    out = {
        "scope": "code-capacity only; known stabilizer local Clifford equivalent, bounded coordinate search not global optimality",
        "seed": 20261226,
        "restarts": 24,
        "evaluations": len(cache),
        "train_patterns": len(pos),
        "baseline": original,
        "finalists": results,
        "selected": best,
        "elapsed_s": time.monotonic() - start,
    }
    Path("orient-receipt.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        "best",
        best["failure_lower"],
        best["failure_upper"],
        best["guaranteed_improvement_vs_published"],
        best["orientation"],
        flush=True,
    )


if __name__ == "__main__":
    main()
