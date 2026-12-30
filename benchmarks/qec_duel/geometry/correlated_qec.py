"""Independent per-site Pauli channel, including Y correlation.
A truncated enumeration has a rigorous additive omitted-tail interval, not a MC estimate.
"""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, lcm

from qec_study import candidate_failure, five_best_channel, geometry_spaces, group

from apedp_dyn.vqc.qec_code_capacity import _reduce, _rref


def minimum_weight_basis(rows, n):
    chosen = []
    weights = []
    # Greedy on vector matroid gives minimum sum of generator Hamming weights.
    for r in sorted(group(rows) - {0}, key=lambda r: (r.bit_count(), r)):
        if len(_rref([*chosen, r], n)) > len(chosen):
            chosen.append(r)
            weights.append(r.bit_count())
    assert group(chosen) == group(rows)
    return chosen, weights


def correlated_interval(n, hx, hz, probs, maxweight=4):
    if len(probs) != 4 or any(p < 0 for p in probs) or sum(probs) != 1:
        raise ValueError("bad channel")
    den = lcm(*(p.denominator for p in probs))
    w = [int(p * den) for p in probs]
    generators = [*hx, *(r << n for r in hz)]
    basis = _rref(generators, 2 * n)
    if len(basis) != len(generators) or any((x & z).bit_count() & 1 for x, z in product(hx, hz)):
        raise ValueError("invalid CSS")

    def sym(a, b):
        mask = (1 << n) - 1
        return (((a & mask) & (b >> n)).bit_count() + ((a >> n) & (b & mask)).bit_count()) & 1

    bucket = defaultdict(lambda: defaultdict(int))
    local = []
    for q in range(n):
        choices = []
        for k in (1, 2, 3):
            e = ((k & 1) << q) | ((k >> 1) << (q + n))
            s = sum(sym(e, g) << i for i, g in enumerate(generators))
            cls = _reduce(e, basis)
            choices.append((e, s, cls, w[k]))
        local.append(choices)
    nt = 0
    total = 0
    for k in range(maxweight + 1):
        init = w[0] ** (n - k)
        for pos in combinations(range(n), k):
            for pat in product(*(local[q] for q in pos)):
                s = cls = 0
                mass = init
                for e, b, c, v in pat:
                    s ^= b
                    cls ^= c
                    mass *= v
                bucket[s][cls] += mass
                nt += 1
                total += mass
    expected = sum(comb(n, k) * w[0] ** (n - k) * (den - w[0]) ** k for k in range(maxweight + 1))
    assert total == expected
    low = sum(sum(x.values()) - max(x.values()) for x in bucket.values())
    D = den**n
    return Fraction(low, D), Fraction(low + D - total, D), nt, Fraction(D - total, D)


def best_five_correlated(probs):
    f, ties, sel, _ = five_best_channel(probs)
    return 1 - (1 - f) ** 3, ties, sel


def main():
    spaces = dict(geometry_spaces())
    hx, hz = spaces[(1,)], spaces[(1, 3)]
    mx, wx = minimum_weight_basis(hx, 15)
    mz, wz = minimum_weight_basis(hz, 15)
    px, pz = Fraction(1, 1000), Fraction(1, 10000)
    rows = []
    for p_y in (px * pz, Fraction(5, 100000), pz, Fraction(0)):
        probs = (1 - px - pz + p_y, px - p_y, pz - p_y, p_y)
        lo, hi, cnt, tail = correlated_interval(15, mx, mz, probs)
        f, ties, ori = best_five_correlated(probs)
        if p_y == px * pz:
            assert lo <= candidate_failure(hx, hz, px, pz)[0] <= hi
        rows.append(
            {
                "p_y": float(p_y),
                "p_x_marginal": float(px),
                "p_z_marginal": float(pz),
                "css_failure_lower": float(lo),
                "css_failure_upper": float(hi),
                "tail_bound": float(tail),
                "enumerated_patterns": cnt,
                "five_exact_best": float(f),
                "guaranteed_ratio_at_least": float(f / hi),
                "local_clifford_ties": ties,
                "orientation": ori,
            }
        )
    result = {
        "minimum_weight_basis": {
            "hx": mx,
            "hz": mz,
            "hx_weights": wx,
            "hz_weights": wz,
            "total": sum(wx) + sum(wz),
            "five_total": 48,
        },
        "channels": rows,
        "scope": "perfect syndrome, independent per-qubit Pauli channel; same pX/pZ marginals; Y correlations per site; truncated candidate failure rigorous additive bound, five-qubit baseline exact; not circuit-level",
    }
    print(json.dumps(result, indent=2))
    open("correlated_qec.json", "w").write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
