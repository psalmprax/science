"""Rigorous lower risk from distinct low-weight physical error conflicts.

Enumerate nontrivial logical X words through weight 10 on the admitted
candidate. Generate all bipartitions into error masks of weight≤5. For each
observed syndrome, aggregate exact likelihood by full logical class and
subtract the largest class, a lower bound on even optimal decoder failure.
No double counting: physical masks are deduplicated globally.
"""

import argparse
import hashlib
import itertools
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_parity_extension import D, extension, orth


def run(search):
    s = json.loads(search.read_text())
    prior = json.loads((D / "qec64-parity-next1112.json").read_text())["selected"]
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    row = s["best"]
    T = int(row["mask"])
    code = extension(base, T)
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "low"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-std=c++17",
                str(D / "qec64_r4_low_x_witness.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        words = [
            tuple(map(int, l.split()))
            for l in subprocess.check_output(
                [str(exe)], input=" ".join(map(str, code[0] + code[2])) + "\n", text=True
            ).splitlines()
        ]
    assert len({v for _, v, _ in words}) == len(words)
    counts = Counter(w for w, _, _ in words)
    assert all(counts[w] == row["X_logical_counts_0_14"][w] for w in range(11))
    masks = set()
    for w, v, c in words:
        assert v.bit_count() == w and not any(orth(v, a) for a in code[1])
        assert sum(orth(v, a) << i for i, a in enumerate(code[3])) == c
        sites = [q for q in range(64) if v >> q & 1]
        for j in range(max(0, w - 5), min(5, w) + 1):
            for co in itertools.combinations(sites, j):
                a = sum(1 << q for q in co)
                masks.add(a)
                masks.add(v ^ a)
    # Exact mass weights with common factor 999^59 / 1000^64.
    table = defaultdict(Counter)
    for m in masks:
        syn = sum(orth(m, z) << i for i, z in enumerate(code[1]))
        char = sum(orth(m, z) << i for i, z in enumerate(code[3]))
        table[syn][char] += 999 ** (5 - m.bit_count())
    units = sum(sum(c.values()) - max(c.values()) for c in table.values())
    x = Fraction(units * 999**59, 1000**64)
    z = Fraction(row["exact_lower"])
    joint = z + x - z * x
    oldup = Fraction(prior["exact_upper"])
    return {
        "schema": "apedp.qec64-r4-witness-lower/v1",
        "source_sha256": {
            f: hashlib.sha256((D / f).read_bytes()).hexdigest()
            for f in (
                "qec64_r4_low_x_witness.cpp",
                "qec64_r4_witness_lower.py",
                "qec64-highrate.json",
                "qec64-parity-next1112.json",
            )
        },
        "search_receipt_sha256": hashlib.sha256(search.read_bytes()).hexdigest(),
        "mask": str(T),
        "logical_word_counts": dict(counts),
        "all_words": words,
        "distinct_physical_errors": len(masks),
        "syndrome_classes": len(table),
        "ambiguous_syndromes": sum(len(c) > 1 for c in table.values()),
        "X_failure_lower_units": units,
        "X_failure_lower": float(x),
        "combined_failure_lower": float(joint),
        "combined_exact_lower": str(joint),
        "incumbent_failure_upper": float(oldup),
        "strictly_worse_than_incumbent_even_optimal_decoder": joint > oldup,
        "scope": "Same 64/12 ideal independent iid X/Z component channel. X lower from restricted deduplicated exact class mass; Z lower from complete weight<=4 class mass; combined lower valid without assuming minimumweight for full decoder. Not universal noise or circuit claims.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("search", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.search), indent=2) + "\n")
