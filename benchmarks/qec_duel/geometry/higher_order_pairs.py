"""Distance-five search over ordered transvection moves with supports of two and three sites.
Necessary witness filtering avoids screening candidates that provably introduce a weight<=4 logical error.
"""

import itertools
import json
import time
from pathlib import Path

import numpy as np
from clifford_neighborhood import E, G, inspect
from css_subspace_search import basis
from grassl_compare import compare
from pauli_geometry import bad, trans, wt
from three_pauli import min_support


def main():
    t = time.monotonic()
    base = inspect(E)
    assert base is not None
    orig = tuple(basis(G, 30))
    seen = set()
    valid = []
    attempt = trivial = survivors = 0
    singlevalid = 0
    P = []
    for w in (2, 3):
        for sites in itertools.combinations(range(15), w):
            for labels in itertools.product((1, 2, 3), repeat=w):
                P.append(
                    sum(
                        ((l & 1) << i) | ((l >> 1) << (15 + i))
                        for i, l in zip(sites, labels, strict=False)
                    )
                )
    P = np.array(P, dtype=np.uint32)
    assert len(P) == 13230
    # first move weight 3, second weight 2 or 3 (bounded asymmetric order).
    for p in P[945:]:
        w = E[bad(trans(E, p))]
        attempt += len(P)
        if len(w) == 0:
            singlevalid += 1
            eligible = np.arange(len(P))
        else:
            eligible = np.arange(len(P))
            for e in w:
                eligible = eligible[wt(trans(e, P[eligible])) > 4]
                if not len(eligible):
                    break
        survivors += len(eligible)
        for j in eligible:
            q = P[j]
            g = [int(trans(trans(np.uint32(r), p), q)) for r in G]
            can = tuple(basis(g, 30))
            if can == orig:
                trivial += 1
                continue
            if can in seen:
                continue
            seen.add(can)
            score = inspect(trans(trans(E, q), p))
            if score is not None:
                support, checks = min_support(g)
                valid.append(
                    {
                        "move1": int(p),
                        "move2": int(q),
                        "training_score": score,
                        "stabilizers": g,
                        "support": support,
                        "minimal_basis": checks,
                    }
                )
    print(
        "screen",
        attempt,
        "survivors",
        survivors,
        "unique",
        len(seen),
        "trivial",
        trivial,
        "valid",
        len(valid),
        "baseline",
        base,
        "elapsed",
        time.monotonic() - t,
        flush=True,
    )
    Path("higher-order-neighbors.json").write_text(
        json.dumps(sorted(valid, key=lambda x: (x["training_score"], x["support"])), indent=2)
        + "\n"
    )
    finalists = []
    for x in sorted(valid, key=lambda x: (x["training_score"], x["support"]))[:8]:
        z = compare(x["stabilizers"], "higher-order Pauli transvections", wmax=4)
        z.update(move1=x["move1"], move2=x["move2"], support=x["support"])
        finalists.append(z)
    Path("higher-order-receipt.json").write_text(
        json.dumps(
            {
                "attempted": attempt,
                "necessary_survivors": survivors,
                "unique": len(seen),
                "trivial": trivial,
                "valid": len(valid),
                "single_valid": singlevalid,
                "baseline_training": base,
                "finalists": finalists,
                "elapsed": time.monotonic() - t,
            },
            indent=2,
        )
        + "\n"
    )
    print("best", min((x["failure_upper"] for x in finalists), default=None), flush=True)


if __name__ == "__main__":
    main()
