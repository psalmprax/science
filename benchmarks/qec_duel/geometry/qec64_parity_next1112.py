"""Bounded T11/T12 parity discovery with existing X7/Z4 decoder certificate."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import tempfile

from qec64_parity_extension import PX as PX
from qec64_parity_extension import ZTAIL as ZTAIL
from qec64_parity_extension import Counter as Counter
from qec64_parity_extension import D as D
from qec64_parity_extension import Fraction as Fraction
from qec64_parity_extension import Path as Path
from qec64_parity_extension import extension as extension
from qec64_parity_extension import independent_z as independent_z
from qec64_parity_extension import itertools as itertools
from qec64_parity_extension import json as json
from qec64_parity_extension import math as math
from qec64_parity_extension import orth as orth
from qec64_parity_extension import random as random
from qec64_parity_extension import score_extension as score_extension
from qec64_parity_extension import screen_panel as screen_panel
from qec64_parity_next910 import TAIL8 as TAIL8
from qec64_parity_next910 import coeff as coeff
from qec64_parity_optimized import verify_auto, virtual
from qec64_parity_wide import compress as compress
from qec64_parity_wide import compressed_score as compressed_score
from qec64_parity_wide import group_text

SOURCE = "eabaf32a98c85c5f9e5e54e4965c31555ff3278a"
SOURCES = {
    "xlow": "qec64_x_low_wordlist21.cpp",
    "adapt": "qec64_parity_adaptive1112.cpp",
    "xprune": "qec64_x_partial_prune1112.cpp",
    "xdirect": "qec64_x_direct14.cpp",
}
SEED = D / "qec64-parity-seed10.txt"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(p):
    return [tuple(map(int, l.split())) for l in p.read_text().splitlines()]


def partial(u, units):
    z = Fraction(u * 9999**60, 10000**64) + ZTAIL
    x = TAIL8 + Fraction(units * 999**57, 1000**64)
    return z + x - z * x


def partial_units(counts):
    return sum(
        count * sum(coeff(d, w) * 999 ** (7 - w) for w in range(1, 8))
        for d, count in enumerate(counts, 2)
    )


def run(work, prior_artifacts=None, existing=False):
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = json.loads((D / "qec64-parity-next910.json").read_text())["selected"]
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    pl = Fraction(prior["exact_lower"])
    verify_auto(base)
    panel = screen_panel(base)
    fixed, g, _stats = compress(panel)
    seeds = parse(SEED)
    assert len(seeds) == 2048 and all(T.bit_count() == 10 for _, T in seeds)
    rng = random.Random(44)
    for u, T in seeds[:12] + rng.sample(seeds, 12):
        assert compressed_score(T, fixed, g) == u
    groupfile = work / "groups.txt"
    if existing:
        assert prior_artifacts is not None
        groupfile = prior_artifacts / "groups.txt"
        assert groupfile.read_text() == group_text(fixed, g)
        words = prior_artifacts / "xwords.txt"
        wordcounts = prior_artifacts / "xword-counts.txt"
    else:
        groupfile.write_text(group_text(fixed, g))
        words = work / "xwords.txt"
        wordcounts = work / "xword-counts.txt"
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")}
    if not existing:
        for name, src in SOURCES.items():
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-march=native",
                    "-fopenmp",
                    "-std=c++17",
                    str(D / src),
                    "-o",
                    str(work / name),
                ],
                check=True,
            )
        with words.open("w") as f, wordcounts.open("w") as err:
            subprocess.run(
                [str(work / "xlow")],
                input=" ".join(map(str, base[0] + base[2])) + "\n",
                text=True,
                stdout=f,
                stderr=err,
                check=True,
            )
        for w in (11, 12):
            with groupfile.open() as inp:
                subprocess.run(
                    [
                        str(work / "adapt"),
                        str(w),
                        str(SEED if w == 11 else work / "screen11.txt"),
                        str(work / f"screen{w}.txt"),
                    ],
                    stdin=inp,
                    check=True,
                    env=env,
                )
    count_lines = wordcounts.read_text().splitlines()
    lc = list(map(int, count_lines[0].split()[1:]))
    assert lc[13:22] == [1764, 6300, 7707, 22932, 177660, 454020, 352800, 776160, 4820112]
    ranked = {w: parse(work / f"screen{w}.txt") for w in (11, 12)}
    assert len(ranked[11]) == 334985 and len(ranked[12]) == 342075
    candidates = []
    for w in (11, 12):
        for u, T in ranked[w][:2000]:
            z = Fraction(u * 9999**60, 10000**64) + ZTAIL
            a = (pl - z) / (1 - z) - TAIL8
            if a <= 0:
                break
            candidates.append((u, T, int(a * 1000**64 / 999**57)))
    if existing:
        assert parse(work / "x-candidates.txt") == candidates
    else:
        text = "".join(f"{u} {T} {m}\n" for u, T, m in candidates)
        (work / "x-candidates.txt").write_text(text)
        with (work / "xcounts.txt").open("w") as f:
            subprocess.run(
                [str(work / "xprune"), str(words)],
                input=text,
                text=True,
                stdout=f,
                check=True,
                env=env,
            )
    results = parse(work / "xcounts.txt")
    assert [(u, T) for u, T, *_ in results] == [(u, T) for u, T, _ in candidates]
    for (u, T, limit), (uu, TT, rejected, units, _witness, _d, *counts) in zip(
        candidates, results, strict=False
    ):
        assert (u, T) == (uu, TT) and units == partial_units(counts)
        if rejected:
            assert units > limit
        else:
            assert units <= limit
    survivors = sorted(
        (partial(u, units), T, u, units, counts)
        for u, T, rejected, units, witness, d, *counts in results
        if not rejected
    )
    assert len(survivors) == 29
    jobs = []
    for i, (h, T, u, units, c) in enumerate(survivors):
        code = extension(base, T)
        stem = work / f"direct-{i:02d}"
        inp = " ".join(map(str, code[0] + code[2])) + "\n"
        if existing:
            assert stem.with_suffix(".in").read_text() == inp and parse(
                stem.with_suffix(".meta")
            ) == [(u, T, units)]
        else:
            stem.with_suffix(".in").write_text(inp)
            stem.with_suffix(".meta").write_text(f"{u} {T} {units}\n")
        jobs.append((stem, T, u, units, c))

    def direct(job):
        stem, T, u, _units, pc = job
        if not existing:
            with stem.with_suffix(".in").open() as f, stem.with_suffix(".out").open("w") as out:
                subprocess.run([str(work / "xdirect")], stdin=f, stdout=out, check=True)
        r = parse(stem.with_suffix(".out"))
        assert len(r) == 15
        c = [x[1] for x in r]
        assert all(a <= b for a, b in zip(pc, c[2:15], strict=False))
        f = [sum(c[d] * coeff(d, w) for d in range(2, 2 * w + 1)) for w in range(1, 8)]
        x = TAIL8 + sum(n * PX**w * (1 - PX) ** (64 - w) for w, n in enumerate(f, 1))
        lo = Fraction(u * 9999**60, 10000**64)
        zu = lo + ZTAIL
        h = zu + x - zu * x
        return h, T, u, c, f, x, lo, r

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        full = sorted(pool.map(direct, jobs))
    best = full[0]
    h, T, u, c, f, _x, _lo, _r = best
    selected = extension(base, T)
    assert independent_z(selected) == u

    def row(q):
        h, T, u, c, f, x, lo, r = q
        return {
            "sites": [i for i in range(63) if T >> i & 1],
            "mask": str(T),
            "z_units": u,
            "failure_lower": float(lo),
            "failure_upper": float(h),
            "exact_lower": str(lo),
            "exact_upper": str(h),
            "X_logical_weights_2_through_14": c[2:15],
            "X_failure_count_upper_weights_1_through_7": f,
            "X_tail_upper": float(x),
            "direct_X_words_checked": (1 << 31) - (1 << 19),
            "minimum_weight_witness": next(
                {"weight": w, "mask": str(v), "logical_character": a} for w, n, v, a in r if n
            ),
        }

    wit = row(best)["minimum_weight_witness"]
    v = int(wit["mask"])
    assert v.bit_count() == wit["weight"] and not any(orth(v, a) for a in selected[1])
    assert sum(orth(v, a) << i for i, a in enumerate(selected[3])) == wit["logical_character"]
    return {
        "source_APEDP_head": SOURCE,
        "previous_exact_lower": prior["exact_lower"],
        "previous_exact_upper": prior["exact_upper"],
        "physical_allocated": 64,
        "logical_qubits": 12,
        "patterns_64_through_weight4": sum(math.comb(64, w) for w in range(5)),
        "seed10_sha256": sha(SEED),
        "adaptive_parameters": {
            "seed_count": len(seeds),
            "random_draws_per_size": 100000,
            "Z_swap_seed_limit": 256,
            "Z_swap_rounds": 2,
            "extension_parent_limit": 2048,
            "partial_X_top_per_size": 2000,
            "direct_all_survivors": True,
        },
        "bounded_exact_Z_screen": {str(w): len(ranked[w]) for w in (11, 12)},
        "T11_minimum_Z_units": ranked[11][0][0],
        "T12_minimum_Z_units": ranked[12][0][0],
        "partial_X_counted": len(results),
        "partial_X_monotone_pruned": sum(v[2] for v in results),
        "partial_X_survivors": len(survivors),
        "partial_X_survivors_by_size": dict(Counter(T.bit_count() for _, T, *_ in survivors)),
        "direct_finalists": len(full),
        "active_X_logical_weights_13_through_21": lc[13:22],
        "digests": {
            p.name: sha(p)
            for p in (
                groupfile,
                words,
                wordcounts,
                work / "screen11.txt",
                work / "screen12.txt",
                work / "x-candidates.txt",
                work / "xcounts.txt",
            )
        },
        "selected": row(best),
        "direct_finalist_results": [row(q) for q in full],
        "strict_win_vs_prior": h < pl,
        "guaranteed_reduction_vs_prior_lower": float(1 - h / pl),
        **{
            k: [str(v) for v in rows]
            for k, rows in zip(("sx", "sz", "lx", "lz"), selected, strict=False)
        },
        "virtual": virtual(selected),
        "scope": "Bounded deterministic T11/T12 adaptive exact Z screen and top2000/size partial-X monotone pruning from active wt13..21 list; incomplete counts never used as exact upper. All 29 survivors fully direct wt14 physical X enumerated. Existing ideal minweight<=7 X, Z4 certificate. Not exhaustive high-T or true ML optimum.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-artifacts", type=Path)
    parser.add_argument("--prior-artifacts", type=Path)
    args = parser.parse_args()
    if args.reuse_artifacts:
        r = run(args.reuse_artifacts, args.prior_artifacts, True)
    else:
        with tempfile.TemporaryDirectory() as td:
            r = run(Path(td))
    (D / "qec64-parity-next1112.json").write_text(json.dumps(r, indent=2) + "\n")
