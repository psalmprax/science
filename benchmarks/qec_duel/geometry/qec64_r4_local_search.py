"""Small bounded neighborhood search under the frozen 64/12 ideal channel.

Uses existing exact Z4 compressed scorer and exact all physical nontrivial
X-centralizer enumeration for a predeclared small finalist budget. No code
promotion if intervals overlap. All previous receipts are read-only.
"""

import argparse
import concurrent.futures
import hashlib
import itertools
import json
import os
import subprocess
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from qec64_parity_extension import (
    PX,
    PZ,
    ZTAIL,
    D,
    extension,
    independent_z,
    orth,
    score_extension,
    screen_panel,
)
from qec64_parity_next910 import TAIL8, coeff
from qec64_parity_optimized import verify_auto
from qec64_parity_wide import compress, compressed_score, group_text


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(work):
    files = [
        "qec64-highrate.json",
        "qec64-parity-next1112.json",
        "qec64_parity_extension.py",
        "qec64_parity_wide.py",
        "qec64_parity_next910.py",
        "qec64_x_direct14.cpp",
        "qec64_r4_local_screen.cpp",
        "qec64_r4_local_search.py",
    ]
    pins = {f: sha(D / f) for f in files}
    old = json.loads((D / files[0]).read_text())["selected_k12"]
    prior = json.loads((D / files[1]).read_text())
    inc = prior["selected"]
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    pl, pu = Fraction(inc["exact_lower"]), Fraction(inc["exact_upper"])
    mask = int(inc["mask"])
    verify_auto(base)
    t = time.monotonic()
    panel = screen_panel(base)
    fixed, g, _stats = compress(panel)
    assert compressed_score(mask, fixed, g) == inc["z_units"] == score_extension(panel, mask)
    # One-site additions/removals/swaps around best six prior exact
    # candidates; double additions only for incumbent. All uncanonicalized
    # physical masks evaluated; scope is this finite neighbor list.
    parents = [int(r["mask"]) for r in prior["direct_finalist_results"][:6]]
    assert parents[0] == mask
    masks = set(parents)
    for T in parents:
        yes = [q for q in range(63) if T >> q & 1]
        no = [q for q in range(63) if not T >> q & 1]
        masks.update(T | (1 << q) for q in no)
        masks.update(T ^ (1 << q) for q in yes)
        masks.update(T ^ (1 << q) ^ (1 << r) for q in yes for r in no)
    no = [q for q in range(63) if not mask >> q & 1]
    masks.update(mask | (1 << q) | (1 << r) for q, r in itertools.combinations(no, 2))
    args = ["g++", "-O3", "-march=native", "-std=c++17"]
    subprocess.run(
        [*args, "-fopenmp", str(D / "qec64_r4_local_screen.cpp"), "-o", str(work / "screen")],
        check=True,
    )
    subprocess.run([*args, str(D / "qec64_x_direct14.cpp"), "-o", str(work / "direct")], check=True)
    text = group_text(fixed, g) + "\n".join(map(str, sorted(masks))) + "\n"
    env = {**os.environ, "OMP_NUM_THREADS": "4"}
    scored = sorted(
        tuple(map(int, l.split()))
        for l in subprocess.check_output(
            [str(work / "screen")], input=text, text=True, env=env
        ).splitlines()
    )
    assert len(scored) == len(masks) and {T for _, T in scored} == masks
    # Check best and worst with independent complete weights≤4 vector oracle.
    for u, T in scored[:4] + scored[-2:]:
        assert score_extension(panel, T) == u
    print("screen", len(scored), "top", scored[:10], flush=True)
    # Predeclared quota: up to four lowest-Z non-incumbent masks at EACH size
    # only if the existing certificate could strictly win given minimal X tail.
    jobs = []
    excluded = 0
    for u, T in scored:
        z = Fraction(u * 9999**60, 10000**64) + ZTAIL
        if z + TAIL8 - z * TAIL8 >= pl:
            excluded += 1
            continue
        if T == mask:
            continue
        if sum(a.bit_count() == T.bit_count() for _, a in jobs) < 4:
            jobs.append((u, T))
    print("direct jobs", jobs, flush=True)

    def direct(job):
        u, T = job
        code = extension(base, T)
        txt = subprocess.check_output(
            [str(work / "direct")], input=" ".join(map(str, code[0] + code[2])) + "\n", text=True
        )
        rr = [tuple(map(int, l.split())) for l in txt.splitlines()]
        assert len(rr) == 15
        c = [r[1] for r in rr]
        f = [sum(c[d] * coeff(d, w) for d in range(2, 2 * w + 1)) for w in range(1, 8)]
        x = TAIL8 + sum(k * PX**w * (1 - PX) ** (64 - w) for w, k in enumerate(f, 1))
        lo = Fraction(u * 9999**60, 10000**64)
        z = lo + ZTAIL
        h = z + x - z * x
        wt, _, v, ch = next(r for r in rr if r[1])
        assert v.bit_count() == wt and not any(orth(v, a) for a in code[1])
        assert sum(orth(v, a) << i for i, a in enumerate(code[3])) == ch
        print("exact", T, u, float(h), wt, flush=True)
        return (h, T, u, lo, x, c, f, wt, v, ch)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        full = sorted(pool.map(direct, jobs))
    if full:
        assert independent_z(extension(base, full[0][1])) == full[0][2]

    def row(r):
        h, T, u, lo, x, c, f, wt, v, ch = r
        return {
            "mask": str(T),
            "sites": [q for q in range(63) if T >> q & 1],
            "z_units": u,
            "failure_lower": float(lo),
            "failure_upper": float(h),
            "exact_lower": str(lo),
            "exact_upper": str(h),
            "X_upper": float(x),
            "X_logical_counts_0_14": c,
            "X_failure_upper_counts_1_7": f,
            "minimum_logical_witness": {"weight": wt, "mask": str(v), "character": ch},
            "direct_nontrivial_X_words": (1 << 31) - (1 << 19),
            "strict_win": h < pl,
        }

    assert pins == {f: sha(D / f) for f in files}
    return {
        "schema": "apedp.qec64-r4-local-search/v1",
        "source_sha256": pins,
        "physical_data": 64,
        "logical": 12,
        "channel": {
            "pX": str(PX),
            "pZ": str(PZ),
            "independent_components": True,
            "ideal_syndrome": True,
        },
        "incumbent_mask": str(mask),
        "incumbent_exact_lower": str(pl),
        "incumbent_exact_upper": str(pu),
        "parents": list(map(str, parents)),
        "unique_screened": len(scored),
        "screen_rank_digest": hashlib.sha256(json.dumps(scored).encode()).hexdigest(),
        "min_Z_by_size": {
            str(w): next({"units": u, "mask": str(T)} for u, T in scored if T.bit_count() == w)
            for w in sorted({T.bit_count() for T in masks})
        },
        "excluded_by_Z_plus_minimum_X_tail_for_certificate": excluded,
        "direct_jobs": len(full),
        "direct_results": [row(r) for r in full],
        "best": row(full[0]) if full else None,
        "strict_improvement": bool(full and full[0][0] < pl),
        "elapsed_seconds": time.monotonic() - t,
        "scope": "Bounded local geometry only; exact Z4 and rigorous X7 certificate, not full exact ML risk. Top four possible per size exact direct X enumeration; unselected candidates not ruled out; no physical noisy extraction/hardware improvement.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        r = run(Path(d))
    a.output.write_text(json.dumps(r, indent=2) + "\n")
