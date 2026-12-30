"""All 7776 local Clifford-axis orientations evaluated with exact integer mass.
Uses independent exact coset partition in qec_study; integer-only acceptance.
"""

import json
import time
from fractions import Fraction
from itertools import permutations, product

import numpy as np
from qec_study import five_classes


def exact_best(px, pz):
    labels = five_classes()
    perms = np.array([(0, *s) for s in permutations((1, 2, 3))])
    best = None
    ties = 0
    worst = None
    a, b = px.numerator, px.denominator
    c, d = pz.numerator, pz.denominator
    w = [
        [a**i * (b - a) ** (5 - i) * c**j * (d - c) ** (5 - j) for j in range(6)] for i in range(6)
    ]
    den = (b * d) ** 5
    ww = np.array(w, dtype=object)
    # Each candidate sums all 1024 exact masses in each of 64 classes.
    for ids in product(range(6), repeat=5):
        mapped = perms[np.array(ids)[:, None], labels]
        cx = (mapped & 1).sum(axis=0)
        cz = ((mapped >> 1) & 1).sum(axis=0)
        mass = ww[cx, cz].reshape(16, 4, 16).sum(axis=2)
        assert mass.sum() == den
        fail = sum(sum(s) - max(s) for s in mass)
        if best is None or fail < best:
            best = fail
            best_ids = ids
            ties = 1
        elif fail == best:
            ties += 1
        if worst is None or fail > worst:
            worst = fail
    f = Fraction(best, den)
    return {
        "exact_orientations": 7776,
        "best_ids": best_ids,
        "ties": ties,
        "best_block_failure": float(f),
        "best_total": float(1 - (1 - f) ** 3),
        "exact_total": str(1 - (1 - f) ** 3),
        "worst_block_failure": float(Fraction(worst, den)),
    }


if __name__ == "__main__":
    t = time.monotonic()
    r = exact_best(Fraction(1, 1000), Fraction(1, 10000))
    r["seconds"] = time.monotonic() - t
    print(json.dumps(r, indent=2))
    open("exact_five_axis.json", "w").write(json.dumps(r, indent=2) + "\n")
