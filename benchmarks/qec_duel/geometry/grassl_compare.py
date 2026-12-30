"""Published Grassl [[15,3,5]] stabilizer comparator; exact integer low-weight mass bounds."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from css_subspace_search import basis, red

# Markus Grassl, code tables, qubit [[15,3]], explicit stored stabilizer matrix.
# https://www.codetables.de/QECC/QECC.php?k=3&n=15&q=4 (retrieved 2026-12-26).
rows = [
    ("100000000101010", "000000011111001"),
    ("000000011111001", "100000011010011"),
    ("010000011110010", "000000111111101"),
    ("000000111111101", "010000100001111"),
    ("001000010011110", "000000101111111"),
    ("000000101111111", "001000111100001"),
    ("000100010101000", "000000100111110"),
    ("000000100111110", "000100110010110"),
    ("000010001010100", "000000010011111"),
    ("000000010011111", "000010011001011"),
    ("000001011001101", "000000111001110"),
    ("000000111001110", "000001100000011"),
]


# Convert visible left-to-right register labels to bit indices.
def mask(s):
    return sum(int(c) << i for i, c in enumerate(s))


def sym(a, b, n=15):
    return (
        ((a & ((1 << n) - 1)) & (b >> n)).bit_count()
        + ((b & ((1 << n) - 1)) & (a >> n)).bit_count()
    ) & 1


def compare(stab, name, px_num=1, px_den=1000, pz_num=1, pz_den=10000, wmax=4):
    n = 15
    B = basis(stab, 2 * n)
    assert len(B) == 12 and all(sym(a, b) == 0 for a in B for b in B), (name, "stabilizer invalid")
    P = [
        (px_den - px_num) * (pz_den - pz_num),
        px_num * (pz_den - pz_num),
        (px_den - px_num) * pz_num,
        px_num * pz_num,
    ]
    den = (px_den * pz_den) ** n
    mass = defaultdict(int)
    seen = 0
    distance = None
    counts = {}
    for w in range(wmax + 1):
        num = 0
        for support in combinations(range(n), w):
            for labels in product((1, 2, 3), repeat=w):
                e = 0
                value = P[0] ** (n - w)
                for i, l in zip(support, labels, strict=False):
                    if l & 1:
                        e |= 1 << i
                    if l & 2:
                        e |= 1 << (n + i)
                    value *= P[l]
                sy = sum(sym(e, r) << i for i, r in enumerate(B))
                rep = red(e, B)
                mass[sy, rep] += value
                seen += value
                num += 1
                if sy == 0 and rep != 0 and distance is None:
                    distance = w
        counts[w] = num
    maxima = defaultdict(int)
    for (sy, _), p in mass.items():
        maxima[sy] = max(maxima[sy], p)
    lo = seen - sum(maxima.values())
    tail = den - seen
    hi = lo + tail
    assert lo >= 0 and tail >= 0
    return {
        "name": name,
        "stabilizers": stab,
        "enumerated_patterns": sum(counts.values()),
        "weight_limit": wmax,
        "prior_distance_lower_bound": distance or wmax + 1,
        "failure_lower": float(Fraction(lo, den)),
        "failure_upper": float(Fraction(hi, den)),
        "omitted_mass": float(Fraction(tail, den)),
        "exact_integer_lower_numerator": str(lo),
        "exact_integer_upper_numerator": str(hi),
        "denominator": str(den),
    }


if __name__ == "__main__":
    g = [mask(x) | (mask(z) << 15) for x, z in rows]
    a = [18348, 9174, 4587, 3929] + [
        z << 15 for z in [16453, 8295, 4214, 2107, 1112, 556, 278, 139]
    ]
    result = {
        "primary_source": "https://www.codetables.de/QECC/QECC.php?k=3&n=15&q=4",
        "channel": {"p_x": 0.001, "p_z": 0.0001, "perfect_syndrome": True},
        "grassl": compare(g, "Grassl symmetric [[15,3,5]]"),
        "candidate": compare(a, "asymmetric BCH [[15,3,5/3]]"),
    }
    print(json.dumps(result, indent=2))
    Path("grassl-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
