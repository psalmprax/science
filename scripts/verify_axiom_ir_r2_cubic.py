"""Finite witness certificate for fixed degree<=3 carry constraints.

Uses only previously verified actual legal-prefix receipt. Elimination uses
an independent lexicographic monomial basis and GF(2) integer row pivots.
No fresh simulation or reachability completeness assumption.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def lift(values, bits, degree=3):
    masks = [
        sum(1 << j for j in c)
        for d in range(1, degree + 1)
        for c in itertools.combinations(range(bits), d)
    ]
    if len(masks) != sum(math.comb(bits, d) for d in range(1, degree + 1)):
        raise ArithmeticError("monomial enumeration")
    rows = [sum(1 << i for i, m in enumerate(masks) if v & m == m) for v in values]
    return masks, rows


def rank_witness(rows):
    if not rows:
        return []
    basis = {}
    chosen = []
    for i, r in enumerate(rows):
        v = r ^ rows[0]
        while v:
            k = v.bit_length() - 1
            if k in basis:
                v ^= basis[k]
            else:
                basis[k] = v
                chosen.append(i)
                break
    return chosen


def run(receipt):
    p = Path(receipt)
    data = p.read_bytes()
    r = json.loads(data)
    if (
        r["artifact_sha256"] != "3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3"
        or r["shot_count"] != 512
        or not all(b["native_equals_runtime"] for b in r["batch_controls"])
    ):
        raise ValueError("pinned legal panel")
    ordinary = [(i, x, y) for i, (x, y, g) in enumerate(r["rows"]) if x and not g]
    if len(ordinary) != 511:
        raise ValueError("ordinary case count")
    result = {}
    for name, bits, values in (
        ("low", 12, [x for i, x, y in ordinary]),
        ("high", 12, [y for i, x, y in ordinary]),
        ("pair", 24, [(x << 12) | y for i, x, y in ordinary]),
    ):
        m, rows = lift(values, bits)
        w = rank_witness(rows)
        rank = len(w)
        result[name] = {
            "monomials": len(m),
            "affine_rank": rank,
            "rank_witness_source_row_indexes": [ordinary[i][0] for i in [0, *w]],
            "full_nonconstant_feature_rank": rank == len(m),
            "remaining_kernel_dimension": len(m) - rank,
        }
    if (
        result["high"]["affine_rank"] != 298
        or result["low"]["affine_rank"] != 298
        or result["pair"]["affine_rank"] != 510
    ):
        raise ValueError("rank mismatch")
    # Negative control: constant/repeated rows cannot fake full affine rank.
    _, repeat = lift([ordinary[0][2]] * 511, 12)
    if rank_witness(repeat):
        raise ValueError("constant rows gained rank")
    return {
        "status": "ACTUAL_FINITE_LEGAL_PREFIX_CUBIC_RANK",
        "input_receipt_sha256": hashlib.sha256(data).hexdigest(),
        "ordinary_count": len(ordinary),
        "nonconstant_degree_max": 3,
        "ranks": result,
        "constant_rows_negative_rank": 0,
        "source_legal_domain_complete": False,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt")
    a = p.parse_args()
    print(json.dumps(run(a.receipt), indent=2, sort_keys=True))
