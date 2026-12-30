"""Exhaustive single weight-3 Pauli transvection neighborhood of the last distance-five code."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
from clifford_neighborhood import E, G, inspect
from css_subspace_search import basis
from grassl_compare import compare
from pauli_geometry import trans


def min_support(g):
    span = [0]
    for r in g:
        span += [x ^ r for x in span]
    wt = lambda e: ((e & 32767) | (e >> 15)).bit_count()
    chosen = []
    for r in sorted(span[1:], key=lambda r: (wt(r), r)):
        if len(basis([*chosen, r], 30)) > len(chosen):
            chosen.append(r)
        if len(chosen) == 12:
            break
    return sum(map(wt, chosen)), chosen


def main():
    t = time.monotonic()
    base = inspect(E)
    assert base is not None
    orig = tuple(basis(G, 30))
    seen = set()
    valid = []
    attempt = trivial = 0
    for sites in itertools.combinations(range(15), 3):
        for labels in itertools.product((1, 2, 3), repeat=3):
            p = np.uint32(
                sum(
                    ((l & 1) << i) | ((l >> 1) << (15 + i))
                    for i, l in zip(sites, labels, strict=False)
                )
            )
            attempt += 1
            g = [int(trans(np.uint32(r), p)) for r in G]
            can = tuple(basis(g, 30))
            if can == orig:
                trivial += 1
                continue
            if can in seen:
                continue
            seen.add(can)
            score = inspect(trans(E, p))
            if score is not None:
                support, checks = min_support(g)
                valid.append(
                    {
                        "move": int(p),
                        "training_score": score,
                        "stabilizers": g,
                        "support": support,
                        "minimal_basis": checks,
                    }
                )
    print(
        "screen",
        attempt,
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
    Path("three-pauli-neighbors.json").write_text(
        json.dumps(sorted(valid, key=lambda x: (x["training_score"], x["support"])), indent=2)
        + "\n"
    )
    finalists = []
    for x in sorted(valid, key=lambda x: (x["training_score"], x["support"]))[:8]:
        z = compare(x["stabilizers"], "weight-three Pauli transvection", wmax=4)
        z.update(move=x["move"], support=x["support"])
        finalists.append(z)
    Path("three-pauli-receipt.json").write_text(
        json.dumps(
            {
                "attempted": attempt,
                "unique": len(seen),
                "trivial": trivial,
                "valid": len(valid),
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
