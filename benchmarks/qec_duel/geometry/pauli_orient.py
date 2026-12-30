import itertools
import json
import time
from pathlib import Path

import numpy as np
from css_subspace_search import basis, red
from grassl_compare import compare, sym
from orient_search import P, orient, perms

OLD = json.loads(Path(__file__).with_name("orient-receipt.json").read_text())["selected"]
rng = np.random.default_rng(2026122656)
start = time.monotonic()
# Precompute weight<=3 Pauli panel once; only code coset partition changes.
pos = []
labels = []
errs = []
for w in range(4):
    for sites in itertools.combinations(range(15), w):
        for ls in itertools.product((1, 2, 3), repeat=w):
            errs.append(
                sum(
                    ((l & 1) << i) | ((l >> 1) << (15 + i)) for i, l in zip(sites, ls, strict=False)
                )
            )
            pos.append(sites + (15,) * (3 - w))
            labels.append(ls + (0,) * (3 - w))
pos = np.array(pos, dtype=np.int8)
labels = np.array(labels, dtype=np.int8)
total = P[0] ** 15


def search(g, restarts=32, pair_rounds=2):
    B = basis(g, 30)
    assert len(B) == 12
    keys = [(sum(sym(e, r) << i for i, r in enumerate(B)), red(e, B)) for e in errs]
    d = {x: i for i, x in enumerate(sorted(set(keys)))}
    grp = np.array([d[x] for x in keys], dtype=np.int32)
    gsy = np.array([r[0] for r in sorted(d)], dtype=np.int32)
    cache = {}

    def score(code):
        k = tuple(map(int, code))
        v = cache.get(k)
        if v is None:
            lookup = np.concatenate((P[perms[code]] / P[0], np.ones((1, 4))), axis=0)
            vals = total * np.prod(lookup[pos, labels], axis=1)
            m = np.bincount(grp, weights=vals, minlength=len(gsy))
            maxs = np.zeros(4096)
            np.maximum.at(maxs, gsy, m)
            v = float(m.sum() - maxs.sum())
            cache[k] = v
        return v

    def local(v):
        s = score(v)
        for _ in range(15):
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

    pool = []
    for j in range(restarts):
        v = np.zeros(15, dtype=np.int8) if j == 0 else rng.integers(0, 6, 15, dtype=np.int8)
        s = local(v)
        pool.append((s, tuple(map(int, v))))
    for _ in range(pair_rounds):
        s, k = min(pool)
        v = np.array(k, dtype=np.int8)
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
        pool.append((s, tuple(map(int, v))))
    return sorted(set(pool)), len(cache)


def main():
    alln = json.load(open("all-pauli-neighbors.json"))
    screen = []
    for i, r in enumerate(alln):
        pool, ev = search(r["stabilizers"], restarts=8, pair_rounds=0)
        score, k = pool[0]
        screen.append((score, i, k, ev))
        print(
            "screen",
            i,
            score,
            ev,
            "best",
            min(x[0] for x in screen),
            "sec",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    results = []
    for score, i, k, ev in sorted(screen)[:8]:
        rec = alln[i]
        g = rec["stabilizers"]
        pool, ev2 = search(g, restarts=48, pair_rounds=2)
        pool = sorted({*pool, (score, k)})
        rr = []
        for s, o in pool[:3]:
            v = compare(orient(g, o), "noise-tailored two-Pauli-transvection neighbor", wmax=4)
            v.update(
                orientation=list(o),
                training_score=s,
                guaranteed_prior_over_new=OLD["failure_lower"] / v["failure_upper"],
            )
            rr.append(v)
        results.append(
            {
                "index": i,
                "move1": rec["move1"],
                "move2": rec["move2"],
                "evaluations": ev + ev2,
                "finalists": rr,
            }
        )
        print(
            "finalist",
            i,
            min(z["failure_upper"] for z in rr),
            "sec",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    selected = min((x for r in results for x in r["finalists"]), key=lambda x: x["failure_upper"])
    out = {
        "screened_codes": len(screen),
        "screened": screen,
        "results": results,
        "selected": selected,
        "elapsed": time.monotonic() - start,
    }
    Path("pauli-orients.json").write_text(json.dumps(out, indent=2) + "\n")
    print("best", selected["failure_upper"], selected["guaranteed_prior_over_new"], flush=True)


if __name__ == "__main__":
    main()
