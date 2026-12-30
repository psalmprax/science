"""First-principles exact CSS Z-burst layout search (conditional synthetic channel)."""

from __future__ import annotations

import argparse
import hashlib as hashlib
import json as json
import time as time
from collections import Counter as Counter
from collections import defaultdict as defaultdict
from pathlib import Path as Path

import numpy as np


def gf2rank(rows):
    b = {}
    for x in rows:
        while x:
            t = x.bit_length() - 1
            if t in b:
                x ^= b[t]
            else:
                b[t] = x
                break
    return len(b)


def load_code(path):
    d = json.loads(Path(path).read_text())
    sx, sz, lx, lz = (list(map(int, d[k])) for k in ("sx", "sz", "lx", "lz"))
    assert len(lx) == len(lz) == 12 and len(sx) + len(sz) == 52
    assert gf2rank(sx + lx) == len(sx) + 12 and gf2rank(sz + lz) == len(sz) + 12
    assert all((a & b).bit_count() % 2 == 0 for a in sx for b in sz + lz)
    assert all((a & b).bit_count() % 2 == 0 for a in lx for b in sz)
    assert all(
        (a & b).bit_count() % 2 == (i == j) for i, a in enumerate(lx) for j, b in enumerate(lz)
    )
    labels = np.array(
        [sum(((a >> q) & 1) << i for i, a in enumerate(lx + sx)) for q in range(64)], np.uint32
    )
    return labels, (sx, sz, lx, lz)


def shift_shapes(shapes):
    out = []
    for shape in shapes:
        height = max(r for r, c in shape) + 1
        width = max(c for r, c in shape) + 1
        for r in range(9 - height):
            for c in range(9 - width):
                out.append(tuple((r + a) * 8 + c + b for a, b in shape))
    return np.array(sorted(set(out)), np.int16)


def rect(h, w):
    return [(r, c) for r in range(h) for c in range(w)]


def panels():
    # uniform choice of translated region, then fair independent bit on each region site.
    train = shift_shapes([rect(3, 4), rect(4, 3)])
    # same size, different geometry; freeze before search.
    arm = sorted({*rect(2, 5), (2, 0), (2, 4)})
    holdout = shift_shapes([arm, [(c, r) for r, c in arm]])
    stress = shift_shapes(
        [
            [
                (r, c)
                for r in range(4)
                for c in range(4)
                if (r, c) not in [(0, 0), (0, 3), (3, 0), (3, 3)]
            ]
        ]
    )
    assert train.shape[1] == holdout.shape[1] == stress.shape[1] == 12
    return train, holdout, stress


def syndromic_score(cols, regions):
    a = cols[regions]
    v = np.zeros((len(a), 1), np.uint32)
    for i in range(a.shape[1]):
        v = np.concatenate((v, v ^ a[:, i : i + 1]), axis=1)
    v = np.sort(v.ravel())
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    mass = np.diff(np.r_[starts, len(v)])
    synd = v[starts] >> 12
    grouped = np.r_[0, np.flatnonzero(synd[1:] != synd[:-1]) + 1]
    return int(len(v) - np.maximum.reduceat(mass, grouped).sum()), len(v)


def independent(cols, regions):
    # independent Gray-code walk and dictionary grouped by syndrome, exact counts.
    m = defaultdict(Counter)
    for r in regions:
        v = 0
        last = 0
        m[0][0] += 1
        for i in range(1, 1 << len(r)):
            g = i ^ (i >> 1)
            j = (g ^ last).bit_length() - 1
            last = g
            v ^= int(cols[r[j]])
            m[v >> 12][v & 4095] += 1
    return sum(sum(c.values()) - max(c.values()) for c in m.values()), len(regions) * (
        1 << len(regions[0])
    )


def search(labels, train, seed, candidates=64, steps=192):
    rng = np.random.default_rng(seed)
    baseline = np.arange(64)
    score = lambda p: syndromic_score(labels[p], train)[0]
    best = baseline.copy()
    bs = score(best)
    initial = bs
    random_scores = []
    for _i in range(candidates):
        p = rng.permutation(64)
        s = score(p)
        random_scores.append(s)
        if s < bs:
            best, bs = p, s
    random_best = bs
    for _i in range(steps):
        p = best.copy()
        a, b = rng.choice(64, 2, replace=False)
        p[a], p[b] = p[b], p[a]
        s = score(p)
        if s < bs:
            best, bs = p, s
    return best, {
        "baseline": initial,
        "random_best": random_best,
        "random_scores": random_scores,
        "optimized": bs,
        "candidates": candidates,
        "steps": steps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("code")
    parser.add_argument("--seed", type=int, default=801362)
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    path = Path(args.code)
    labels, _code = load_code(path)
    training, holdout, stress = panels()
    t = time.perf_counter()
    p, stats = search(labels, training, args.seed)
    assert sorted(p.tolist()) == list(range(64))
    rows = []
    for name, panel in zip(
        ("selection", "heldout_notched", "heldout_cross"), (training, holdout, stress), strict=False
    ):
        base = syndromic_score(labels, panel)
        opt = syndromic_score(labels[p], panel)
        assert base == independent(labels, panel) and opt == independent(labels[p], panel)
        rows.append(
            {
                "panel": name,
                "regions": len(panel),
                "source": base[0],
                "proposed": opt[0],
                "total": base[1],
                "relative_reduction": 1 - opt[0] / base[0] if base[0] else None,
                "independent": True,
            }
        )
    result = {
        "seed": args.seed,
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "geometry_fingerprint": hashlib.sha256(
            b"".join(a.tobytes() for a in (training, holdout, stress))
        ).hexdigest(),
        "site_to_code": p.tolist(),
        "search": stats,
        "panels": rows,
        "elapsed_s": time.perf_counter() - t,
        "scope": "Conditional modeled Z-only bursts: uniform region, uniform subset of 12 region sites. Ideal syndrome, exact optimal logical-class MAP over COMPLETE channel. Physical relabeling preserves iid code capacity exactly. This is placement optimization not a new stabilizer code or hardware claim. No ordinary iid/correlated mixture decoder claim.",
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
