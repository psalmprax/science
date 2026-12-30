import itertools
import json
import time
from pathlib import Path

import numpy as np
from orient_search import G, compare, evaluate, orient

old = json.load(open("orient-receipt.json"))
baseline = np.array(old["selected"]["orientation"], dtype=np.int8)
rng = np.random.default_rng(2026122655)
cache = {}
started = time.monotonic()


def score(v):
    k = tuple(map(int, v))
    z = cache.get(k)
    if z is None:
        z = evaluate(v)
        cache[k] = z
    return z


def local(v):
    s = score(v)
    for _ in range(10):
        changed = False
        for i in rng.permutation(15):
            orig = v[i]
            best = orig
            z = s
            for k in range(6):
                if k == orig:
                    continue
                v[i] = k
                t = score(v)
                if t < z - 1e-15:
                    best = k
                    z = t
            v[i] = best
            if best != orig:
                changed = True
                s = z
        if not changed:
            break
    return s


def pair(v):
    s = local(v)
    moves = 0
    for _ in range(7):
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
        if key is None:
            break
        i, j, k, l = key
        v[i], v[j] = k, l
        s = local(v)
        moves += 1
    return s, moves


def main():
    best = score(baseline)
    pool = []
    for run in range(32):
        if run == 0:
            v = baseline.copy()
        elif run < 6:
            v = np.array(old["finalists"][run - 1]["orientation"], dtype=np.int8)
        else:
            v = baseline.copy() if run % 2 else rng.integers(0, 6, 15, dtype=np.int8)
            for i in rng.choice(15, size=4, replace=False):
                v[i] = rng.integers(0, 6)
        s, m = pair(v)
        pool.append((s, tuple(map(int, v))))
        best = min(best, s)
        print(
            run,
            s,
            m,
            "best",
            best,
            "evals",
            len(cache),
            "sec",
            round(time.monotonic() - started, 1),
            flush=True,
        )
        if time.monotonic() - started > 100:
            break
    ranked = sorted(set(pool))
    results = []
    for s, k in ranked[:8]:
        r = compare(orient(G, k), "pair-search [[15,3,5]]", wmax=4)
        r.update(
            orientation=list(k),
            training_weight3_score=s,
            guaranteed_prior_over_new=old["selected"]["failure_lower"] / r["failure_upper"],
        )
        results.append(r)
    selected = min(results, key=lambda r: r["failure_upper"])
    res = {
        "previous": old["selected"],
        "seed": 2026122655,
        "runs_completed": len(pool),
        "evaluations": len(cache),
        "finalists": results,
        "selected": selected,
        "elapsed": time.monotonic() - started,
    }
    Path("pair-receipt.json").write_text(json.dumps(res, indent=2) + "\n")
    print(
        "selected",
        selected["failure_upper"],
        selected["guaranteed_prior_over_new"],
        selected["orientation"],
        flush=True,
    )


if __name__ == "__main__":
    main()
