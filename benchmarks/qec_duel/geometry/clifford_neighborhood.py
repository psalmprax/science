"""Bounded nonlocal Clifford neighborhood of the selected distance-5 stabilizer.
Every candidate must preserve distance at least five by exhaustively screening all weight<=4 Pauli errors.
"""

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
from css_subspace_search import basis, red
from grassl_compare import compare

OLD = json.loads(
    Path(
        os.environ.get("QEC_BASELINE_FILE", Path(__file__).with_name("orient-receipt.json"))
    ).read_text()
)["selected"]
G = OLD["stabilizers"]
B = basis(G, 30)
M = (1 << 15) - 1
P = np.array([0.999 * 0.9999, 0.001 * 0.9999, 0.999 * 0.0001, 0.001 * 0.0001])
E = []
mass = []
weights = []
for w in range(5):
    for sites in itertools.combinations(range(15), w):
        for labels in itertools.product((1, 2, 3), repeat=w):
            E.append(
                sum(
                    ((l & 1) << i) | ((l >> 1) << (15 + i))
                    for i, l in zip(sites, labels, strict=False)
                )
            )
            mass.append(float(P[0] ** (15 - w) * np.prod(P[list(labels)])))
            weights.append(w)
E = np.array(E, dtype=np.uint32)
mass = np.array(mass)
weights = np.array(weights)
N3 = int(np.count_nonzero(weights <= 3))
assert len(E) == 123841
A = np.arange(1 << 15, dtype=np.uint32)
sx = np.zeros(len(A), dtype=np.uint16)
sz = sx.copy()
for i, r in enumerate(B):
    sx |= (np.bitwise_count(A & (r >> 15)) & 1).astype(np.uint16) << i
    sz |= (np.bitwise_count(A & (r & M)) & 1).astype(np.uint16) << i
rx = np.array([red(int(e), B) for e in A], dtype=np.uint32)
rz = np.array([red(int(e) << 15, B) for e in A], dtype=np.uint32)


def trans(e, op, i, j):
    if op == "CX":
        return e ^ (((e >> i) & 1) << j) ^ (((e >> (15 + j)) & 1) << (15 + i))
    if op == "CZ":
        return e ^ (((e >> i) & 1) << (15 + j)) ^ (((e >> j) & 1) << (15 + i))
    raise ValueError(op)


def inspect(e, limit3=False):
    x = e & M
    z = e >> 15
    sy = sx[x] ^ sz[z]
    cls = rx[x] ^ rz[z]
    if np.any((sy == 0) & (cls != 0)):
        return None
    key = (sy[:N3].astype(np.uint64) << 30) | cls[:N3]
    keys, inv = np.unique(key, return_inverse=True)
    m = np.bincount(inv, weights=mass[:N3])
    hi = np.zeros(4096)
    np.maximum.at(hi, (keys >> 30).astype(int), m)
    return float(m.sum() - hi.sum())


def main():
    t = time.monotonic()
    base = inspect(E)
    assert base is not None
    valid = []
    attempt = 0
    for op, i, j in itertools.chain(
        (("CX", i, j) for i in range(15) for j in range(15) if i != j),
        (("CZ", i, j) for i in range(15) for j in range(i + 1, 15)),
    ):
        attempt += 1
        s = inspect(trans(E, op, i, j))
        if s is not None:
            valid.append((s, op, i, j))
    print(
        "attempts",
        attempt,
        "distance preserved",
        len(valid),
        "baseline",
        base,
        "top",
        sorted(valid)[:6],
        flush=True,
    )
    finalists = []
    for s, op, i, j in sorted(valid)[:8]:
        Z = [int(trans(e, op, i, j)) for e in G]
        out = compare(Z, "distance-preserving nonlocal Clifford neighbor", wmax=4)
        out.update(
            move=[op, i, j],
            training_score=s,
            guaranteed_prior_over_new=OLD["failure_lower"] / out["failure_upper"],
        )
        finalists.append(out)
    out = {
        "attempted": attempt,
        "admitted_distance_at_least_5": len(valid),
        "baseline_training": base,
        "finalists": finalists,
        "elapsed": time.monotonic() - t,
    }
    Path("neighborhood.json").write_text(json.dumps(out, indent=2) + "\n")
    print("done", time.monotonic() - t)


if __name__ == "__main__":
    main()
