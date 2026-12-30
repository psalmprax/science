"""Independent exact distance, integer probability tails and minimal-support basis."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from css_subspace_search import basis
from grassl_verify import SELECTED, exact_tail, verify_structure


def verify_candidate(n):
    g = n["stabilizers"]
    out = []
    for p, q in [
        (Fraction(1, 1000), Fraction(1, 10000)),
        (Fraction(1, 10000), Fraction(1, 100000)),
        (Fraction(1, 100), Fraction(1, 1000)),
        (Fraction(1, 1000), Fraction(1, 1000)),
        (Fraction(1, 10000), Fraction(1, 1000)),
    ]:
        prob = ((1 - p) * (1 - q), p * (1 - q), (1 - p) * q, p * q)
        a = exact_tail(prob, SELECTED)
        b = exact_tail(prob, g)
        out.append(
            {
                "px": float(p),
                "pz": float(q),
                "prior": a,
                "new": b,
                "guaranteed_prior_over_new": a["failure_lower"] / b["failure_upper"],
            }
        )
        print(p, q, a["failure_lower"] / b["failure_upper"], b["failure_upper"], flush=True)
    span = verify_structure(g)
    wt = lambda a: ((a & 32767) | (a >> 15)).bit_count()
    chosen = []
    for r in sorted(span - {0}, key=lambda r: (wt(r), r)):
        if len(basis([*chosen, r], 30)) > len(chosen):
            chosen.append(r)
        if len(chosen) == 12:
            break
    assert verify_structure(chosen) == span
    return {
        "selected": n,
        "minimum_support_basis": chosen,
        "weights": [wt(r) for r in chosen],
        "total": sum(map(wt, chosen)),
        "independent": out,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    r = verify_candidate(json.loads(a.input.read_text())["selected"])
    a.output.write_text(json.dumps(r, indent=2) + "\n")
    print("support", r["total"])
