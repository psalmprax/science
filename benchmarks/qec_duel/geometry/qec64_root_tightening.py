"""Tighten selected root-family code: exact X logical distance/weight-7 and Z weight-5 risk."""

import json
import math
import time
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from qec64_root_family_search import PX, PZ, N, orth

D = Path(__file__).parent


def tail(p, w):
    return 1 - sum(Fraction(math.comb(N, i)) * p**i * (1 - p) ** (N - i) for i in range(w + 1))


def xtight(sx, sz, lx, lz):
    # All X logical coset words (spectator fixed inactive). Minimum exact.
    a = np.array([lx], np.uint64)
    for x in sx:
        a = np.concatenate((a, a ^ np.uint64(x)))
    w = np.bitwise_count(a)
    d = int(w.min())
    assert d == 14
    words = a[w == d]
    # Any opposing logical class pair of weight<=7 must have both weight=7
    # and disjoint supports whose XOR is a weight-14 logical word.
    errors = set()
    for word in map(int, words):
        pos = [1 << q for q in range(N) if word >> q & 1]
        errors.update(sum(bits) for bits in combinations(pos, 7))
    sig = defaultdict(Counter)
    cols = [sum(((g >> q) & 1) << i for i, g in enumerate(sz)) for q in range(N)]
    for e in errors:
        s = 0
        z = e
        while z:
            bit = z & -z
            s ^= cols[bit.bit_length() - 1]
            z ^= bit
        sig[s][orth(e, lz)] += 1
    assert all(len(v) == 2 for v in sig.values())
    count = sum(min(v.values()) for v in sig.values())
    low = count * PX**7 * (1 - PX) ** (N - 7)
    return {
        "exact_logical_X_distance": d,
        "logical_coset_size": len(a),
        "minimum_weight_logical_words": len(words),
        "weight14_witness": str(int(words[0])),
        "ambiguous_weight7_error_masks": len(errors),
        "ambiguous_syndromes": len(sig),
        "exact_weight7_failure_count": count,
        "failure_lower": str(low),
        "failure_upper": str(low + tail(PX, 7)),
        "tail_ge8": float(tail(PX, 7)),
    }


def ztight(sx, lx):
    n = len(sx)
    size = 1 << (n + 1)
    mask = (1 << n) - 1
    cols = np.array(
        [sum(((g >> q) & 1) << i for i, g in enumerate([*sx, lx])) for q in range(N)], np.uint32
    )
    # Store class membership of all <=4 errors, and count of each weight-five class.
    seen = np.zeros(size, np.bool_)
    counts = np.zeros(size, np.int32)
    seen[0] = True
    for w in range(1, 6):
        total = 0
        # Chunk by smallest coordinate, avoiding a massive tuple list.
        for first in range(N - w + 1):
            if w == 1:
                keys = np.array([cols[first]], np.uint32)
            else:
                rem = np.array(list(combinations(range(first + 1, N), w - 1)), np.int16)
                keys = np.full(len(rem), cols[first], np.uint32)
                for j in range(w - 1):
                    keys ^= cols[rem[:, j]]
            total += len(keys)
            if w <= 4:
                seen[keys] = True
            else:
                np.add.at(counts, keys, 1)
        assert total == math.comb(N, w)
    a = seen[: mask + 1]
    b = seen[mask + 1 :]
    assert not np.any(a & b)
    c = counts[: mask + 1]
    d = counts[mask + 1 :]
    # A single weight<=4 event outweighs every weight-5 event in any same
    # syndrome at pZ=.0001, proven by the observed maximum group size.
    assert int(np.max(c + d)) < 9999
    # Thus if a low-weight class exists, its complement's weight-5 mass loses.
    failed = int(d[a].sum() + c[b].sum() + np.minimum(c[~(a | b)], d[~(a | b)]).sum())
    low = failed * PZ**5 * (1 - PZ) ** (N - 5)
    return {
        "distance_Z_lower": 9,
        "weight_le4_logical_ambiguity": 0,
        "weight5_patterns": math.comb(N, 5),
        "max_weight5_patterns_per_syndrome": int(np.max(c + d)),
        "weight5_failure_count": failed,
        "failure_lower": str(low),
        "failure_upper": str(low + tail(PZ, 5)),
        "tail_ge6": float(tail(PZ, 5)),
    }


def sensitivity(x_count, z_count, old):
    # Prior dZ>=8 implies all weight<=3 classes unambiguous. Recover the exact
    # weight-four truncated failure count from its certified rational lower endpoint.
    scale = PZ**4 * (1 - PZ) ** (N - 4)
    count = Fraction(old["exact_z_failure_lower"]) / scale
    assert count.denominator == 1
    panel = []
    for row in old["noise_panel"]:
        p = Fraction(str(row["px"]))
        q = Fraction(str(row["pz"]))
        xl = x_count * p**7 * (1 - p) ** (N - 7)
        zl = z_count * q**5 * (1 - q) ** (N - 5)
        xu = xl + tail(p, 7)
        zu = zl + tail(q, 5)
        upper = xu + zu - xu * zu
        lower = xl + zl - xl * zl
        reference = count * q**4 * (1 - q) ** (N - 4)
        panel.append(
            {
                "px": float(p),
                "pz": float(q),
                "candidate_failure_lower": float(lower),
                "candidate_failure_upper": float(upper),
                "prior_failure_lower": float(reference),
                "guaranteed_ratio": float(reference / upper),
            }
        )
    return panel


def run():
    t = time.monotonic()
    r = json.loads((D / "qec64-root-family-search.json").read_text())
    sx = list(map(int, r["x_stabilizers"]))
    sz = list(map(int, r["z_stabilizers"]))
    lx = int(r["logical_x_witness"])
    lz = int(r["logical_z_witness"])
    x = xtight(sx, sz, lx, lz)
    print(
        "X",
        x["minimum_weight_logical_words"],
        x["exact_weight7_failure_count"],
        float(Fraction(x["failure_upper"])),
        flush=True,
    )
    z = ztight(sx, lx)
    print("Z", z["weight5_failure_count"], float(Fraction(z["failure_upper"])), flush=True)
    xl, xu = Fraction(x["failure_lower"]), Fraction(x["failure_upper"])
    zl, zu = Fraction(z["failure_lower"]), Fraction(z["failure_upper"])
    low = xl + zl - xl * zl
    upper = xu + zu - xu * zu
    old = json.loads((D / "qec64-cyclic-css.json").read_text())
    prior = Fraction(old["exact_z_failure_lower"])
    return {
        "source_APEDP_head": "aab065c2b8dfabc96e9dd1ca5919216f588310af",
        "selected_root_intervals": r["selected_root_intervals"],
        "x": x,
        "z": z,
        "total_failure_lower_exact": str(low),
        "total_failure_upper_exact": str(upper),
        "total_failure_lower": float(low),
        "total_failure_upper": float(upper),
        "prior_lower": float(prior),
        "guaranteed_ratio": float(prior / upper),
        "noise_panel": sensitivity(
            x["exact_weight7_failure_count"], z["weight5_failure_count"], old
        ),
        "elapsed_seconds": time.monotonic() - t,
        "scope": "Exact X coset distance and all ambiguous weight-seven X patterns; exact Z weight-zero-through-five syndrome classes; exact binomial omitted tails, independent components. No noisy syndrome or hardware claim. Same previously selected virtual code.",
    }


if __name__ == "__main__":
    r = run()
    (D / "qec64-root-tightening.json").write_text(json.dumps(r, indent=2) + "\n")
