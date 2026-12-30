"""Bounded T9/T10 adaptive parity discovery with physical X wt7 certificate."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import tempfile

from qec64_parity_extension import PX as PX
from qec64_parity_extension import ZTAIL as ZTAIL
from qec64_parity_extension import D as D
from qec64_parity_extension import Fraction as Fraction
from qec64_parity_extension import Path as Path
from qec64_parity_extension import extension as extension
from qec64_parity_extension import independent_z as independent_z
from qec64_parity_extension import itertools as itertools
from qec64_parity_extension import json as json
from qec64_parity_extension import math as math
from qec64_parity_extension import orth as orth
from qec64_parity_extension import score_extension as score_extension
from qec64_parity_extension import screen_panel as screen_panel
from qec64_parity_optimized import verify_auto, virtual
from qec64_parity_wide import compress as compress
from qec64_parity_wide import compressed_score as compressed_score
from qec64_parity_wide import group_text

SOURCE = "b4b99799807ca950e9ec8c6dc0346f1228f1fecb"
SEEDS = [
    (334540, 137441055771),
    (334540, 618626326593),
    (334540, 8869115871749),
    (334521, 70900670977),
    (334521, 120796086801),
    (334576, 137429777),
    (334576, 51556532489),
    (334576, 2611474465297),
    (334552, 137443189905),
    (334552, 1374525853707),
    (334418, 68720560773),
    (334418, 68728209457),
    (334418, 68753822723),
    (334418, 68855943177),
    (334418, 68993942529),
    (334418, 69266049027),
    (334418, 69660051585),
    (334418, 71005511689),
    (334418, 71471072001),
    (334418, 75166131713),
    (334621, 17718845593),
    (334648, 567204381569),
]
DXDEN = 1000**64
DZDEN = 10000**64
DEN = DXDEN * DZDEN
TAIL8 = 1 - sum(math.comb(64, j) * PX**j * (1 - PX) ** (64 - j) for j in range(8))


def coeff(d, w, n=64):
    if d > 2 * w:
        return 0
    v = 0
    for j in range((d + 1) // 2, min(w, d) + 1):
        if w - j > n - d:
            continue
        z = math.comb(d, j) * math.comb(n - d, w - j)
        if 2 * j == d:
            z //= 2
        v += z
    return v


def x_bound(counts, maxw=7):
    f = [sum(counts[d] * coeff(d, w) for d in range(4, 2 * w + 1)) for w in range(2, maxw + 1)]
    tail = 1 - sum(math.comb(64, j) * PX**j * (1 - PX) ** (64 - j) for j in range(maxw + 1))
    return tail + sum(
        n * PX**w * (1 - PX) ** (64 - w) for w, n in zip(range(2, maxw + 1), f, strict=False)
    ), f


def partial(u, units):
    lo = Fraction(u * 9999**60, DZDEN)
    zu = lo + ZTAIL
    x = TAIL8 + Fraction(units * 999**58, DXDEN)
    return zu + x - zu * x


def bound(u, counts):
    lo = Fraction(u * 9999**60, DZDEN)
    zu = lo + ZTAIL
    x, f = x_bound(counts)
    return lo, zu + x - zu * x, x, f


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(p):
    return [tuple(map(int, l.split())) for l in p.read_text().splitlines()]


def run(work, existing=False):
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = json.loads((D / "qec64-parity-next.json").read_text())["selected"]
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    pl = Fraction(prior["exact_lower"])
    verify_auto(base)
    panel = screen_panel(base)
    fixed, g, _stats = compress(panel)
    groupfile = work / "groups.txt"
    assert all(compressed_score(T, fixed, g) == u and T.bit_count() == 8 for u, T in SEEDS)
    for T in (137441055771, 8865237303809, 83757114369):
        assert compressed_score(T, fixed, g) == score_extension(panel, T)
    grouptext = group_text(fixed, g)
    seedtext = "".join(f"{u} {T}\n" for u, T in SEEDS)
    if existing:
        assert groupfile.read_text() == grouptext and (work / "seed8.txt").read_text() == seedtext
    else:
        groupfile.write_text(grouptext)
        (work / "seed8.txt").write_text(seedtext)
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")}
    words = work / "xwords.txt"
    wordcounts = work / "xword-counts.txt"
    if not existing:
        for name, src in (
            ("xlow", "qec64_x_low_wordlist21.cpp"),
            ("adapt", "qec64_parity_adaptive910.cpp"),
            ("xprune", "qec64_x_candidate_prune21.cpp"),
            ("xdirect", "qec64_x_direct14.cpp"),
        ):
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
        for w in (9, 10):
            with groupfile.open() as inp:
                subprocess.run(
                    [
                        str(work / "adapt"),
                        str(w),
                        str(work / "seed8.txt" if w == 9 else work / "screen9.txt"),
                        str(work / f"screen{w}.txt"),
                    ],
                    stdin=inp,
                    check=True,
                    env=env,
                )
    lc = list(map(int, wordcounts.read_text().splitlines()[0].split()[1:]))
    assert lc[13:22] == [1764, 6300, 7707, 22932, 177660, 454020, 352800, 776160, 4820112]
    ranked = {w: parse(work / f"screen{w}.txt") for w in (9, 10)}
    candidates = []
    for w in (9, 10):
        for u, T in ranked[w][:1000]:
            z = Fraction(u * 9999**60, DZDEN) + ZTAIL
            a = (pl - z) / (1 - z) - TAIL8
            if a <= 0:
                break
            candidates.append((u, T, int(a * DXDEN / 999**58)))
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
    survivors = sorted(
        (partial(u, units), T, u, units, counts)
        for u, T, rejected, units, witness, d, *counts in results
        if not rejected
    )
    # Verify partial exact count or monotone early rejection threshold.
    for (u, T, limit), (uu, TT, rejected, units, _witness, _d, *_counts) in zip(
        candidates, results, strict=False
    ):
        assert (u, T) == (uu, TT)
        if rejected:
            assert units > limit
        else:
            assert units <= limit
    jobs = []
    for w in (9, 10):
        for i, (h, T, u, units, c) in enumerate(q for q in survivors if q[1].bit_count() == w):
            if i >= 24:
                break
            code = extension(base, T)
            stem = work / f"direct-{w}-{i:02d}"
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
        stem, T, u, units, partial_counts = job
        if not existing:
            with stem.with_suffix(".in").open() as f, stem.with_suffix(".out").open("w") as out:
                subprocess.run([str(work / "xdirect")], stdin=f, stdout=out, check=True)
        r = parse(stem.with_suffix(".out"))
        assert len(r) == 15
        c = [x[1] for x in r]
        assert c[4:13] == list(partial_counts)
        lo, h, x, f = bound(u, c)
        # Exact agreement with prior partial certificate through weight6.
        _, partial_f = x_bound(c, 6)
        assert units == sum(
            n * 999 ** (6 - w) for n, w in zip(partial_f, range(2, 7), strict=False)
        )
        return h, T, u, c, f, x, lo, r

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        full = sorted(pool.map(direct, jobs))
    assert len(full) == 48
    best = full[0]
    h, T, u, c, f, _x, _lo, _r = best
    selected = extension(base, T)
    assert independent_z(selected) == u
    best9 = next(v for v in full if v[1].bit_count() == 9)
    best10 = next(v for v in full if v[1].bit_count() == 10)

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
            "X_logical_weights_4_through_14": c[4:15],
            "X_failure_count_upper_weights_2_through_7": f,
            "X_tail_upper": float(x),
            "direct_X_words_checked": (1 << 31) - (1 << 19),
            "minimum_weight_witness": next(
                {"weight": w, "mask": str(v), "logical_character": a} for w, n, v, a in r if n
            ),
        }

    # Independently validate direct logical witness against actual transformed rows.
    w = row(best)["minimum_weight_witness"]
    v = int(w["mask"])
    assert v.bit_count() == w["weight"] and not any(orth(v, a) for a in selected[1])
    assert sum(orth(v, a) << i for i, a in enumerate(selected[3])) == w["logical_character"]
    q = virtual(selected)
    return {
        "source_APEDP_head": SOURCE,
        "previous_exact_lower": prior["exact_lower"],
        "previous_exact_upper": prior["exact_upper"],
        "physical_allocated": 64,
        "logical_qubits": 12,
        "patterns_64_through_weight4": sum(math.comb(64, w) for w in range(5)),
        "compressed_Z_span_groups": len(g),
        "seed8_masks": SEEDS,
        "adaptive_parameters": {
            "random_draws_per_size": 100000,
            "Z_swap_seed_limit": 256,
            "Z_swap_rounds": 2,
            "extension_parent_limit": 2048,
            "X_screen_top_per_size": 1000,
            "direct_wt14_top_survivors_per_size": 24,
        },
        "bounded_exact_Z_screen": {str(w): len(ranked[w]) for w in (9, 10)},
        "T9_minimum_Z_units": ranked[9][0][0],
        "T10_minimum_Z_units": ranked[10][0][0],
        "X_partial_counted": len(results),
        "X_monotone_pruned": sum(v[2] for v in results),
        "X_partial_survivors": len(survivors),
        "direct_finalists": len(full),
        "active_X_logical_weights_13_through_21": lc[13:22],
        "digests": {
            p.name: sha(p)
            for p in (
                groupfile,
                words,
                wordcounts,
                work / "screen9.txt",
                work / "screen10.txt",
                work / "x-candidates.txt",
                work / "xcounts.txt",
            )
        },
        "best_T9": row(best9),
        "best_T10": row(best10),
        "selected": row(best),
        "strict_win_vs_prior": h < pl,
        "guaranteed_reduction_vs_prior_lower": float(1 - h / pl),
        "strict_T10_over_T9": best10[0] < best9[6],
        **{
            k: [str(v) for v in rows]
            for k, rows in zip(("sx", "sz", "lx", "lz"), selected, strict=False)
        },
        "virtual": q,
        "scope": "Bounded deterministic T9/T10 adaptive exact Z screen and top1000/size partial-X monotone certificate pruning; 24 direct wt14 finalists/size. Ideal independent biased data channel, exact minweight<=7 union bound plus omitted >=8 tail. Not exhaustive high-T or true ML optimum.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-artifacts", type=Path)
    args = parser.parse_args()
    if args.reuse_artifacts:
        r = run(args.reuse_artifacts, True)
    else:
        with tempfile.TemporaryDirectory() as td:
            r = run(Path(td))
    (D / "qec64-parity-next910.json").write_text(json.dumps(r, indent=2) + "\n")
