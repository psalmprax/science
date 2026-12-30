"""Exact minimum direct-check support basis on unchanged 64/12 CSS stabilizers."""

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

from qec64_r5_affine_evaluation import D, independent, parity


def span_coeff(rows, v):
    x = 0
    # only used as standalone membership proof; track coefficients.
    piv = {}
    for i, a in enumerate(rows):
        c = 1 << i
        while a:
            p = a.bit_length() - 1
            if p in piv:
                b, d = piv[p]
                a ^= b
                c ^= d
            else:
                piv[p] = (a, c)
                break
    while v:
        p = v.bit_length() - 1
        if p not in piv:
            raise ValueError("outside span")
        a, c = piv[p]
        v ^= a
        x ^= c
    return x


def word(rows, c):
    out = 0
    while c:
        p = (c & -c).bit_length() - 1
        out ^= rows[p]
        c &= c - 1
    return out


def greedy(rows, rr):
    seen = {}
    out = []
    ranks = []
    for w, _count, n, *cs in rr:
        assert len(cs) == n and all(word(rows, c).bit_count() == w for c in cs)
        assert len(independent(cs)) == len(cs)
        for c in cs:
            a = c
            while a:
                p = a.bit_length() - 1
                if p in seen:
                    a ^= seen[p]
                else:
                    seen[p] = a
                    out.append(word(rows, c))
                    break
        ranks.append(len(seen))
    assert len(out) == len(rows)
    assert all(word(rows, span_coeff(rows, v)) == v for v in out)
    assert all(word(out, span_coeff(out, v)) == v for v in rows)
    # Minimum sum of weights = sum of weight times rank increments.
    exact = sum(w * (ranks[w] - (ranks[w - 1] if w else 0)) for w in range(65))
    assert exact == sum(v.bit_count() for v in out)
    return out, ranks


def stats(sx, sz):
    data = [sum(v >> q & 1 for v in sx + sz) for q in range(64)]
    return {
        "direct_CNOTs": sum(v.bit_count() for v in sx + sz),
        "X_CNOTs": sum(v.bit_count() for v in sx),
        "Z_CNOTs": sum(v.bit_count() for v in sz),
        "largest_check_weight": max(v.bit_count() for v in sx + sz),
        "maximum_data_degree": max(data),
        "bipartite_edge_chromatic_lower_bound": max(max(data), max(v.bit_count() for v in sx + sz)),
    }


def run(work):
    t = time.monotonic()
    d = json.loads((D / "qec64-parity-next1112.json").read_text())
    sx, sz, lx, lz = [list(map(int, d[k])) for k in ("sx", "sz", "lx", "lz")]
    exe = work / "basis"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-std=c++17",
            str(D / "qec64_r5_exact_check_basis.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    records = {}
    out = []
    for name, rows in [("X", sx), ("Z", sz)]:
        cap = max(x.bit_count() for x in rows)
        txt = subprocess.check_output(
            [str(exe)], input=f"{len(rows)} {cap}\n" + " ".join(map(str, rows)) + "\n", text=True
        )
        rr = [tuple(map(int, l.split())) for l in txt.splitlines()]
        assert len(rr) == 65 and sum(x[1] for x in rr) == (1 << len(rows)) - 1
        b, ranks = greedy(rows, rr)
        out.append(b)
        print(
            name,
            len(rows),
            "old",
            sum(v.bit_count() for v in rows),
            "new",
            sum(v.bit_count() for v in b),
            flush=True,
        )
        records[name] = {
            "all_nonzero_stabilizers": (1 << len(rows)) - 1,
            "enumerated_weight_histogram": [r[1] for r in rr],
            "span_witnesses": [list(r) for r in rr],
            "cumulative_weight_span_rank": ranks,
            "old_basis": [str(v) for v in rows],
            "new_basis": [str(v) for v in b],
            "new_rows_in_old_basis": [str(span_coeff(rows, v)) for v in b],
            "old_rows_in_new_basis": [str(span_coeff(b, v)) for v in rows],
            "minimum_support_sum": sum(v.bit_count() for v in b),
        }
    x, z = out
    assert all(not parity(a, b) for a in x for b in z + lz) and all(
        not parity(a, b) for a in lx for b in z
    )
    assert all(parity(a, b) == int(i == j) for i, a in enumerate(lx) for j, b in enumerate(lz))
    before = stats(sx, sz)
    after = stats(x, z)
    return {
        "schema": "apedp.qec64-r5-min-support-check-basis/v1",
        "source_sha256": {
            f: hashlib.sha256((D / f).read_bytes()).hexdigest()
            for f in (
                "qec64_r5_exact_check_basis.cpp",
                "qec64_r5_basis_optimization.py",
                "qec64-parity-next1112.json",
            )
        },
        "physical_data": 64,
        "logical": 12,
        "incumbent_mask": d["selected"]["mask"],
        "unchanged_exact_lower": d["selected"]["exact_lower"],
        "unchanged_exact_upper": d["selected"]["exact_upper"],
        "before": before,
        "after": after,
        "direct_CNOT_reduction": 1 - after["direct_CNOTs"] / before["direct_CNOTs"],
        "proof": records,
        "logical_masks_unchanged": True,
        "exact_basis_spans_equal": True,
        "elapsed_seconds": time.monotonic() - t,
        "scope": "Exact minimum sum of check weights for each unchanged pure CSS stabilizer space by exhaustive word weight bucket spans and greedy matroid rank. Same code capacity and ideal syndrome reliability. Data degrees are interaction graph metrics only: no combined schedule fault-order or physical noisy extraction performance claim.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        r = run(Path(td))
    a.output.write_text(json.dumps(r, indent=2) + "\n")
