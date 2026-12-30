"""Exhaustive search of fixed [[15,7,3]] simplex CSS subcodes over all 3D logical quotient subspaces."""

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np


def basis(rows, n=15):
    out = {}
    for r in rows:
        x = int(r)
        while x:
            h = x.bit_length() - 1
            if h in out:
                x ^= out[h]
            else:
                out[h] = x
                break
    for h in sorted(out):
        for k in sorted(out):
            if k > h and (out[k] >> h) & 1:
                out[k] ^= out[h]
    return [out[k] for k in sorted(out, reverse=True)]


def red(x, b):
    for r in b:
        if x & (1 << (r.bit_length() - 1)):
            x ^= r
    return x


H = basis([sum(1 << j for j in range(15) if (j + 1) >> k & 1) for k in range(4)])
assert len(H) == 4 and all((a & b).bit_count() % 2 == 0 for a in H for b in H)
all_e = np.arange(1 << 15, dtype=np.uint16)
reprs = np.array([red(int(e), H) for e in all_e], dtype=np.uint16)
C = np.array(
    sorted({r for r in map(int, reprs) if all((r & h).bit_count() % 2 == 0 for h in H)}),
    dtype=np.uint16,
)
assert len(C) == 128
Q = np.unique(reprs)
assert len(Q) == 2048
nonzero = list(map(int, C[1:]))
subspaces = set()
for a, b, c in combinations(nonzero, 3):
    if c == a ^ b:
        continue
    subspaces.add(tuple(sorted((a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c))))
assert len(subspaces) == 11811


def masses(p):
    w = np.bitwise_count(all_e)
    m = np.bincount(reprs, weights=p**w * (1 - p) ** (15 - w), minlength=1 << 15)
    return m


def eval_sub(S, px, pz):
    S = (0, *S)
    groups = Q.copy()
    for r in S[1:]:
        groups = np.minimum(groups, Q ^ r)
    x = np.zeros(1 << 15)
    np.maximum.at(x, groups, px[Q])
    fx = max(0.0, float(px.sum() - x.sum()))
    B = basis(S)
    syndrome = np.zeros(len(Q), dtype=np.uint8)
    for i, r in enumerate(H + B):
        syndrome |= ((np.bitwise_count(Q & r) & 1) << i).astype(np.uint8)
    z = np.bincount(syndrome, weights=pz[Q], minlength=128).reshape(8, 16)
    fz = max(0.0, float(pz.sum() - z.max(axis=0).sum()))
    return fx + fz - fx * fz, fx, fz


def distances(S):
    # X logical representatives are nonzero elements of S modulo H. Z logical
    # operators lie in normalizer of H and have nonzero pairing with S.
    bx = basis(S)
    dx = min(int(w) for w, r in zip(np.bitwise_count(all_e), reprs, strict=False) if int(r) in S)
    dz = next(
        w
        for w in range(1, 16)
        if any(
            all((e & h).bit_count() % 2 == 0 for h in H)
            and any((e & x).bit_count() % 2 for x in bx)
            for e in (sum(1 << i for i in t) for t in combinations(range(15), w))
        )
    )
    hz = basis([e for e in range(1 << 15) if all((e & h).bit_count() % 2 == 0 for h in H + bx)])
    assert len(hz) == 8
    return dx, dz, hz


def main():
    start = time.monotonic()
    px = masses(0.001)
    pz = masses(0.0001)
    ranked = sorted((eval_sub(s, px, pz), s) for s in subspaces)
    best, ss = ranked[0]
    dx, dz, hz = distances(ss)
    print(
        "best",
        best,
        "hx",
        H,
        "hz",
        hz,
        "dx,dz",
        dx,
        dz,
        "elapsed",
        time.monotonic() - start,
        flush=True,
    )
    from apedp_dyn.vqc.qec_code_capacity import (
        _distance,
        _exact_css_axis_failure,
        five_qubit_code_capacity,
    )

    base = five_qubit_code_capacity(0.001, 0.0001, logical_blocks=3)["p_logical_total"]
    xx = _exact_css_axis_failure(15, H, hz, 0.001)
    zz = _exact_css_axis_failure(15, hz, H, 0.0001)
    ind = xx + zz - xx * zz
    assert abs(ind - best[0]) < 1e-12 and _distance(15, H, hz) == dx and _distance(15, hz, H) == dz
    print("ind", ind, "base", base, "improvement", base / ind, flush=True)
    tied = sum(abs(v[0] - best[0]) < 1e-15 for v, _ in ranked)
    report = {
        "subspaces": len(ranked),
        "best": best[0],
        "independent_apedp": ind,
        "baseline": base,
        "improvement": base / ind,
        "hx": H,
        "hz": hz,
        "dx": dx,
        "dz": dz,
        "ties_at_1e-15": tied,
        "top5": [{"failure": v[0], "space": list(s)} for v, s in ranked[:5]],
        "elapsed_s": time.monotonic() - start,
        "scope": "perfect syndrome, independent X/Z code capacity, fixed simplex CSS subspace family, no general global optimality",
    }
    Path("subspace-receipt.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
