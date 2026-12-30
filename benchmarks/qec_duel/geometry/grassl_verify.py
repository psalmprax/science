"""Independent exact check of the published Grassl [[15,3,5]] stabilizer.
Source: https://www.codetables.de/QECC/QECC.php?k=3&n=15&q=4
No claims of new code. Integer probability lower/upper bound by omitted tails.
"""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, lcm

N = 15
M = (1 << N) - 1
GEN = (
    666905089,
    851496832,
    803219330,
    1008820160,
    1067465860,
    568491840,
    522193544,
    442777152,
    1044387088,
    885554304,
    484465056,
    808466880,
)


def anti(a, b):
    return (((a & M) & (b >> N)).bit_count() + ((a >> N) & (b & M)).bit_count()) & 1


def verify_structure(rows):
    subgroup = {0}
    for g in rows:
        assert 0 < g < 1 << (2 * N) and not any(anti(g, h) for h in rows)
        subgroup |= {s ^ g for s in subgroup}
    assert len(subgroup) == 4096  # n-k=12, independently computed exactly
    return subgroup


def quotient(rows):
    # Alternate least-significant-pivot elimination, independent from APEDP _rref.
    pivots = {}
    for e in rows:
        while e:
            k = (e & -e).bit_length() - 1
            if k not in pivots:
                pivots[k] = e
                break
            e ^= pivots[k]
    assert len(pivots) == 12
    ordered = sorted(pivots.items())

    def cls(e):
        for k, r in ordered:
            if e >> k & 1:
                e ^= r
        return e

    return cls


def exact_tail(probs, rows=GEN):
    if len(probs) != 4 or any(p < 0 for p in probs) or sum(probs) != 1:
        raise ValueError("bad channel")
    subgroup = verify_structure(rows)
    cls = quotient(rows)
    assert all(cls(s) == 0 for s in subgroup)
    den = lcm(*(x.denominator for x in probs))
    w = [int(x * den) for x in probs]
    D = den**N
    singles = []
    for q in range(N):
        ss = []
        for label in (1, 2, 3):
            e = ((label & 1) << q) | ((label >> 1) << (q + N))
            ss.append((e, sum(anti(e, g) << i for i, g in enumerate(rows)), cls(e), w[label]))
        singles.append(ss)
    groups = defaultdict(lambda: defaultdict(int))
    total = 0
    distance_witness = None
    counts = {}
    for k in range(6):
        checked = 0
        for pos in combinations(range(N), k):
            for ls in product(*(singles[q] for q in pos)):
                e = s = c = 0
                mass = w[0] ** (N - k)
                for a, b, h, p in ls:
                    e ^= a
                    s ^= b
                    c ^= h
                    mass *= p
                checked += 1
                if not s and e not in subgroup:
                    distance_witness = e
                    if k < 5:
                        raise ValueError(f"logical error at weight {k}")
                    break
                if k <= 4:
                    groups[s][c] += mass
                    total += mass
            if distance_witness is not None:
                break
        counts[k] = checked
    assert (
        distance_witness is not None
        and ((distance_witness & M) | (distance_witness >> N)).bit_count() == 5
    )
    assert all(not anti(distance_witness, g) for g in rows) and distance_witness not in subgroup
    assert total == sum(comb(N, k) * w[0] ** (N - k) * (den - w[0]) ** k for k in range(5))
    fail = sum(sum(s.values()) - max(s.values()) for s in groups.values())
    return {
        "stabilizer_order": len(subgroup),
        "n": 15,
        "k": 3,
        "distance": 5,
        "verified_counts_by_weight": counts,
        "weight5_logical_witness": distance_witness,
        "weight5_logical_pauli": "".join(
            "IXZY"[((distance_witness >> i) & 1) | (((distance_witness >> (i + N)) & 1) << 1)]
            for i in range(N)
        ),
        "failure_lower": float(Fraction(fail, D)),
        "failure_upper": float(Fraction(fail + D - total, D)),
        "tail": float(Fraction(D - total, D)),
        "lower_exact": str(Fraction(fail, D)),
        "upper_exact": str(Fraction(fail + D - total, D)),
    }


SELECTED = (
    364964993,
    570486656,
    520185280,
    786463554,
    532831812,
    861960644,
    222571584,
    442769096,
    247494032,
    914905216,
    739260896,
    283138400,
)


def main():
    p, q = Fraction(1, 1000), Fraction(1, 10000)
    correlated = []
    for y in (p * q, Fraction(5, 100000), q, Fraction(0)):
        r = exact_tail((1 - p - q + y, p - y, q - y, y))
        r["p_y"] = float(y)
        correlated.append(r)
    rows = []
    for p, q in (
        (Fraction(1, 1000), Fraction(1, 10000)),
        (Fraction(1, 1000), Fraction(1, 1000)),
        (Fraction(1, 10000), Fraction(1, 1000)),
        (Fraction(1, 10000), Fraction(1, 100000)),
        (Fraction(1, 100), Fraction(1, 1000)),
    ):
        probs = ((1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q)
        a = exact_tail(probs)
        b = exact_tail(probs, SELECTED)
        rows.append(
            {
                "px": float(p),
                "pz": float(q),
                "original": a,
                "selected": b,
                "guaranteed_original_over_selected": a["failure_lower"] / b["failure_upper"],
                "ratio_midpoint": (a["failure_lower"] + a["failure_upper"])
                / (b["failure_lower"] + b["failure_upper"]),
            }
        )
    result = {
        "source": "https://www.codetables.de/QECC/QECC.php?k=3&n=15&q=4",
        "published_stabilizer_masks": GEN,
        "selected_stabilizer_masks": SELECTED,
        "independent_correlated_validation": correlated,
        "independent_orientation_validation": rows,
    }
    print(json.dumps(result, indent=2))
    open("grassl_verify.json", "w").write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
