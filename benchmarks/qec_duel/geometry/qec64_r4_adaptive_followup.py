"""One bounded follow-up around fresh low-Z local minima; incumbent frozen."""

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
    ZTAIL,
    D,
    extension,
    independent_z,
    orth,
    score_extension,
    screen_panel,
)
from qec64_parity_next910 import TAIL8, coeff
from qec64_parity_wide import compress, group_text


def run(work, previous):
    p = json.loads(previous.read_text())
    prior = json.loads((D / "qec64-parity-next1112.json").read_text())["selected"]
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    pl, _pu = Fraction(prior["exact_lower"]), Fraction(prior["exact_upper"])
    # Predeclared: all add/delete/swap neighbors of lowest exact-Z geometries
    # at sizes 12,13,14 from first search, plus two additions to T13/T14.
    parents = [int(p["min_Z_by_size"][str(w)]["mask"]) for w in (12, 13, 14)]
    masks = set(parents)
    for T in parents:
        yes = [q for q in range(63) if T >> q & 1]
        no = [q for q in range(63) if not T >> q & 1]
        masks.update(T | (1 << q) for q in no)
        masks.update(T ^ (1 << q) for q in yes)
        masks.update(T ^ (1 << q) ^ (1 << r) for q in yes for r in no)
        if T.bit_count() >= 13:
            masks.update(T | (1 << q) | (1 << r) for q, r in itertools.combinations(no, 2))
    t = time.monotonic()
    panel = screen_panel(base)
    fixed, g, _stats = compress(panel)
    cmd = ["g++", "-O3", "-march=native", "-std=c++17"]
    subprocess.run(
        [*cmd, "-fopenmp", str(D / "qec64_r4_local_screen.cpp"), "-o", str(work / "screen")],
        check=True,
    )
    subprocess.run([*cmd, str(D / "qec64_x_direct14.cpp"), "-o", str(work / "direct")], check=True)
    ranked = sorted(
        tuple(map(int, l.split()))
        for l in subprocess.check_output(
            [str(work / "screen")],
            input=group_text(fixed, g) + "\n".join(map(str, sorted(masks))) + "\n",
            text=True,
            env={**os.environ, "OMP_NUM_THREADS": "4"},
        ).splitlines()
    )
    assert len(ranked) == len(masks)
    for u, T in ranked[:4] + ranked[-2:]:
        assert score_extension(panel, T) == u
    print("adaptive screen", len(ranked), "top", ranked[:10], flush=True)
    jobs = []
    excluded = 0
    eligible = 0
    for u, T in ranked:
        z = Fraction(u * 9999**60, 10000**64) + ZTAIL
        if z + TAIL8 - z * TAIL8 >= pl:
            excluded += 1
            continue
        eligible += 1
        if T == int(p["best"]["mask"]):
            continue
        # Max 4 per size, max 16 total for this bounded followup.
        if len(jobs) < 16 and sum(T.bit_count() == m.bit_count() for _, m in jobs) < 4:
            jobs.append((u, T))
    print("eligible", eligible, "jobs", jobs, flush=True)

    def direct(j):
        u, T = j
        code = extension(base, T)
        out = subprocess.check_output(
            [str(work / "direct")], input=" ".join(map(str, code[0] + code[2])) + "\n", text=True
        )
        rr = [tuple(map(int, l.split())) for l in out.splitlines()]
        c = [r[1] for r in rr]
        assert len(c) == 15 and c[0] == 0
        # Include d=1, because higher-cardinality attachment can lower distance.
        f = [sum(c[d] * coeff(d, w) for d in range(1, 2 * w + 1)) for w in range(1, 8)]
        x = TAIL8 + sum(k * PX**w * (1 - PX) ** (64 - w) for w, k in enumerate(f, 1))
        lo = Fraction(u * 9999**60, 10000**64)
        z = lo + ZTAIL
        h = z + x - z * x
        wt, _, v, ch = next(r for r in rr if r[1])
        assert v.bit_count() == wt and not any(orth(v, a) for a in code[1])
        assert sum(orth(v, a) << i for i, a in enumerate(code[3])) == ch
        print("adaptive exact", T, u, float(h), wt, flush=True)
        return (h, T, u, lo, x, c, f, wt, v, ch)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        full = sorted(pool.map(direct, jobs))
    if full:
        assert independent_z(extension(base, full[0][1])) == full[0][2]

    def row(q):
        h, T, u, lo, x, c, f, wt, v, ch = q
        return {
            "mask": str(T),
            "size": T.bit_count(),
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

    return {
        "schema": "apedp.qec64-r4-adaptive-local/v1",
        "source_sha256": {
            f: hashlib.sha256((D / f).read_bytes()).hexdigest()
            for f in (
                "qec64_r4_adaptive_followup.py",
                "qec64_r4_local_screen.cpp",
                "qec64_x_direct14.cpp",
                "qec64-parity-next1112.json",
                "qec64-highrate.json",
            )
        },
        "previous_receipt_sha256": hashlib.sha256(previous.read_bytes()).hexdigest(),
        "parents": list(map(str, parents)),
        "unique_screened": len(ranked),
        "min_Z_by_size": {
            str(w): next({"units": u, "mask": str(T)} for u, T in ranked if T.bit_count() == w)
            for w in sorted({T.bit_count() for T in masks})
        },
        "screen_rank_digest": hashlib.sha256(json.dumps(ranked).encode()).hexdigest(),
        "excluded_by_Z_plus_minimum_X_tail_for_certificate": excluded,
        "eligible_before_cap": eligible,
        "direct_jobs": len(full),
        "direct_results": [row(r) for r in full],
        "best": row(full[0]) if full else None,
        "strict_improvement": bool(full and full[0][0] < pl),
        "elapsed_seconds": time.monotonic() - t,
        "scope": "Bounded second local neighborhood under same 64/12 ideal independent iid channel. Existing X7/Z4 certificate only; top four candidates per size, max16 direct checks. No global optimum or physical noisy extraction claim.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        r = run(Path(td), a.previous)
    a.output.write_text(json.dumps(r, indent=2) + "\n")
