import itertools
import json
import time
from pathlib import Path

import numpy as np
from clifford_neighborhood import OLD, E, G, M, inspect, rx, rz, sx, sz, trans
from css_subspace_search import basis
from grassl_compare import compare

moves = list(
    itertools.chain(
        (("CX", i, j) for i in range(15) for j in range(15) if i != j),
        (("CZ", i, j) for i in range(15) for j in range(i + 1, 15)),
    )
)


def bad(e):
    x = e & M
    z = e >> 15
    return (sx[x] ^ sz[z] == 0) & (rx[x] ^ rz[z] != 0)


def wt(e):
    return np.bitwise_count((e & M) | (e >> 15))


def main():
    t = time.monotonic()
    attempt = 0
    survivors = 0
    valid = []
    trivial = 0
    seen = set()
    baseline = inspect(E)
    original = tuple(basis(G, 30))
    bad_counts = []
    for m1 in moves:
        # First-operation source-to-new is involutive. Find every low-weight logical witness in its coordinates.
        x = trans(E, *m1)
        w = E[bad(x)]
        bad_counts.append(len(w))
        assert len(w) > 0
        for m2 in moves:
            attempt += 1
            if np.any(wt(trans(w, *m2)) <= 4):
                continue
            survivors += 1
            GG = [int(trans(trans(g, *m1), *m2)) for g in G]
            canonical = tuple(basis(GG, 30))
            if canonical == original:
                trivial += 1
                continue
            if canonical in seen:
                continue
            seen.add(canonical)
            z = trans(trans(E, *m2), *m1)
            s = inspect(z)
            if s is not None:
                valid.append((s, m1, m2, GG))
    print(
        "screen",
        attempt,
        "survived necessary",
        survivors,
        "trivial",
        trivial,
        "unique candidates",
        len(seen),
        "valid",
        len(valid),
        "baseline",
        baseline,
        "elapsed",
        time.monotonic() - t,
        flush=True,
    )
    finalists = []
    for s, m1, m2, g in sorted(valid)[:12]:
        out = compare(g, "distance-preserving two-Clifford neighbor", wmax=4)
        out.update(
            move1=m1,
            move2=m2,
            training_score=s,
            guaranteed_prior_over_new=OLD["failure_lower"] / out["failure_upper"],
        )
        finalists.append(out)
    report = {
        "attempted_ordered_pairs": attempt,
        "necessary_witness_filter_survivors": survivors,
        "trivial_original_codes": trivial,
        "unique_nontrivial_codes_distance_checked": len(seen),
        "admitted": len(valid),
        "prior_training_score": baseline,
        "first_move_logical_witness_count_range": [min(bad_counts), max(bad_counts)],
        "finalists": finalists,
        "elapsed": time.monotonic() - t,
    }
    Path("two-moves.json").write_text(json.dumps(report, indent=2) + "\n")
    print("final best", min((x["failure_upper"] for x in finalists), default=None), flush=True)


if __name__ == "__main__":
    main()
