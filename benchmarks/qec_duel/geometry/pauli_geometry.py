"""Exhaustive two-entangler geometry screen: all 945 two-site Pauli transvections.
A transvection is an involutory symplectic map induced (up to phase) by a Clifford rotation.
The necessary witness filter cannot reject a distance>=5 candidate.
"""

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
from clifford_neighborhood import OLD, E, G, M, inspect, rx, rz, sx, sz
from css_subspace_search import basis
from grassl_compare import compare

moves = []
for i, j in itertools.combinations(range(15), 2):
    for a, b in itertools.product((1, 2, 3), repeat=2):
        p = ((a & 1) << i) | ((a >> 1) << (15 + i)) | ((b & 1) << j) | ((b >> 1) << (15 + j))
        moves.append((i, j, a, b, p))
P = np.array([p for i, j, a, b, p in moves], dtype=np.uint32)
assert len(P) == 945


def trans(e, p):
    t = (np.bitwise_count((e & M) & (p >> 15)) + np.bitwise_count((e >> 15) & (p & M))) & 1
    return e ^ (t.astype(np.uint32) * p)


def bad(e):
    x = e & M
    z = e >> 15
    return (sx[x] ^ sz[z] == 0) & (rx[x] ^ rz[z] != 0)


def wt(e):
    return np.bitwise_count((e & M) | (e >> 15))


def main():
    t = time.monotonic()
    attempted = 0
    surv = 0
    trivial = 0
    valid = []
    seen = set()
    original = tuple(basis(G, 30))
    base = inspect(E)
    single = []
    for index, p in enumerate(P):
        w = E[bad(trans(E, p))]
        attempted += len(P)
        if len(w) == 0:
            single.append(index)
            eligible = np.arange(len(P))
        else:
            # For a low-weight logical witness of the first code, its image under the second
            # transvection must exceed weight four. Check necessary condition on all witnesses.
            eligible = np.arange(len(P))
            for e in w:
                eligible = eligible[wt(trans(e, P[eligible])) > 4]
                if len(eligible) == 0:
                    break
        surv += len(eligible)
        for j in eligible:
            q = P[j]
            g = [int(trans(trans(np.uint32(r), p), q)) for r in G]
            can = tuple(basis(g, 30))
            if can == original:
                trivial += 1
                continue
            if can in seen:
                continue
            seen.add(can)
            s = inspect(trans(trans(E, q), p))
            if s is not None:
                valid.append((s, index, int(j), g))
    print(
        "screen",
        attempted,
        "single valid",
        len(single),
        "necessary survivors",
        surv,
        "trivial",
        trivial,
        "unique",
        len(seen),
        "valid",
        len(valid),
        "sec",
        time.monotonic() - t,
        flush=True,
    )
    Path(os.environ.get("QEC_ALL_NEIGHBORS", "all-pauli-neighbors.json")).write_text(
        json.dumps(
            [
                {"training": s, "move1": moves[i], "move2": moves[j], "stabilizers": g}
                for s, i, j, g in sorted(valid)
            ],
            indent=2,
        )
        + "\n"
    )
    results = []
    for s, i, j, g in sorted(valid)[: int(os.environ.get("QEC_EXACT_FINALISTS", "12"))]:
        r = compare(g, "two Pauli-transvection neighbor", wmax=4)
        r.update(
            move1=moves[i],
            move2=moves[j],
            training=s,
            guaranteed_prior_over_new=OLD["failure_lower"] / r["failure_upper"],
        )
        results.append(r)
    out = {
        "single_distance_preserved": len(single),
        "ordered_pairs": attempted,
        "necessary_survivors": surv,
        "trivial": trivial,
        "unique_nontrivial": len(seen),
        "valid": len(valid),
        "baseline_training": base,
        "finalists": results,
        "elapsed": time.monotonic() - t,
    }
    Path(os.environ.get("QEC_SCREEN_OUT", "pauli-geometry.json")).write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print("best", min((x["failure_upper"] for x in results), default=None), flush=True)


if __name__ == "__main__":
    main()
