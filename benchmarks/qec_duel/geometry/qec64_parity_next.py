"""Bounded deterministic T7/T8 attachment discovery and exact certificate."""

import argparse
import hashlib
import os
import subprocess
import tempfile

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
from qec64_parity_optimized import direct_x, verify_auto, virtual
from qec64_parity_wide import compress as compress
from qec64_parity_wide import compressed_score as compressed_score
from qec64_parity_wide import group_text

SOURCE = "dfe0132724b260a8ea4865e426750bdf512443d8"
DXDEN = 1000**64
DZDEN = 10000**64
JOINTDEN = DXDEN * DZDEN
XTAILNUM = DXDEN - sum(math.comb(64, j) * 999 ** (64 - j) for j in range(7))
ZTAILNUM = DZDEN - sum(math.comb(64, j) * 9999 ** (64 - j) for j in range(5))
SOURCES = {
    "xlow": "qec64_x_low_wordlist19.cpp",
    "adaptive": "qec64_parity_adaptive.cpp",
    "xcounts": "qec64_x_candidate_counts19.cpp",
    "joint": "qec64_parity_joint_refine.cpp",
    "seed6": "qec64_parity_wide_screen.cpp",
}


def coefficients(d, w, n=64):
    if d > 2 * w:
        return 0
    count = 0
    for j in range((d + 1) // 2, min(w, d) + 1):
        if w - j > n - d:
            continue
        z = math.comb(d, j) * math.comb(n - d, w - j)
        if 2 * j == d:
            z //= 2
        count += z
    return count


COEFF = {d: [coefficients(d, w) for w in (3, 4, 5, 6)] for d in range(6, 13)}


def exact_row(u, T, c):
    f = [sum(n * COEFF[d][i] for d, n in enumerate(c, 6)) for i in range(4)]
    x = XTAILNUM + sum(n * 999 ** (64 - w) for n, w in zip(f, (3, 4, 5, 6), strict=False))
    z = u * 9999**60 + ZTAILNUM
    h = z * DXDEN + x * DZDEN - z * x
    return h, T, u, tuple(c), tuple(f), x


def lower_cert(u):
    z = u * 9999**60 + ZTAILNUM
    return Fraction(z * DXDEN + XTAILNUM * DZDEN - z * XTAILNUM, JOINTDEN)


def row(v):
    h, T, u, c, f, x = v
    lo = Fraction(u * 9999**60, DZDEN)
    return {
        "sites": [i for i in range(63) if T >> i & 1],
        "mask": str(T),
        "z_units": u,
        "failure_lower": float(lo),
        "failure_upper": float(Fraction(h, JOINTDEN)),
        "exact_lower": str(lo),
        "exact_upper": str(Fraction(h, JOINTDEN)),
        "X_logical_weights_6_through_12": list(c),
        "X_failure_count_upper_weights_3_4_5_6": list(f),
        "X_tail_upper": float(Fraction(x, DXDEN)),
    }


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_rank(p):
    return [tuple(map(int, l.split())) for l in p.read_text().splitlines()]


def parse_counts(p):
    return [tuple(map(int, l.split())) for l in p.read_text().splitlines()]


def run(work, prior_artifacts=None, existing=False):
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = json.loads((D / "qec64-parity-wide.json").read_text())["selected"]
    prior_lower = Fraction(prior["exact_lower"])
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    verify_auto(base)
    panel = screen_panel(base)
    fixed, groups, stats = compress(panel)
    groupfile = work / "groups.txt"
    if existing:
        assert prior_artifacts is not None
        groupfile = prior_artifacts / "groups.txt"
        assert groupfile.read_text() == group_text(fixed, groups)
        seed = prior_artifacts / "screen6.txt"
    else:
        groupfile.write_text(group_text(fixed, groups))
        seed = work / "screen6.txt"
    rng = random.Random(44)
    for T in (
        528411,
        137441055771,
        *tuple(sum(1 << q for q in rng.sample(range(63), w)) for w in (7, 8) for _ in range(12)),
    ):
        assert compressed_score(T, fixed, groups) == score_extension(panel, T)
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")}
    words = work / "xwords.txt"
    wordcounts = work / "xword-counts.txt"

    def counted(rows, path):
        if not existing:
            with path.open("w") as f:
                subprocess.run(
                    [str(work / "xcounts"), str(words)],
                    input="".join(f"{u} {T}\n" for u, T in rows),
                    text=True,
                    stdout=f,
                    check=True,
                    env=env,
                )
        data = parse_counts(path)
        assert [(u, T) for u, T, *c in data] == rows
        return sorted(exact_row(u, T, c) for u, T, *c in data)

    if not existing:
        for name, src in SOURCES.items():
            cmd = [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                str(D / src),
                "-o",
                str(work / name),
            ]
            subprocess.run(cmd, check=True)
        with words.open("w") as f, wordcounts.open("w") as err:
            subprocess.run(
                [str(work / "xlow")],
                input=" ".join(map(str, base[0] + base[2])) + "\n",
                text=True,
                stdout=f,
                stderr=err,
                check=True,
            )
        with groupfile.open() as inp, seed.open("w") as out:
            subprocess.run([str(work / "seed6"), "6"], stdin=inp, stdout=out, check=True, env=env)
        for w in (7, 8):
            with groupfile.open() as inp:
                subprocess.run(
                    [
                        str(work / "adaptive"),
                        str(w),
                        str(seed if w == 7 else work / "screen7.txt"),
                        str(work / f"screen{w}.txt"),
                    ],
                    stdin=inp,
                    check=True,
                    env=env,
                )
    count_lines = wordcounts.read_text().splitlines()
    lc = list(map(int, count_lines[0].split()[1:]))
    sc = list(map(int, count_lines[1].split()[1:]))
    assert lc[13:20] == [1764, 6300, 7707, 22932, 177660, 454020, 352800] and not any(lc[:13])
    ranked = {w: parse_rank(work / f"screen{w}.txt") for w in (7, 8)}
    assert len(ranked[7]) == 185737 and len(ranked[8]) == 184113
    keep = [(u, T) for w in (7, 8) for u, T in ranked[w] if lower_cert(u) < prior_lower]
    primary = counted(keep, work / "x-candidate-counts.txt")
    assert len(primary) == 121340
    best = primary[0]
    seedtext = "".join(f"{u} {T}\n" for h, T, u, *_ in primary[:128])
    if existing:
        assert (work / "joint-seeds.txt").read_text() == seedtext
    else:
        (work / "joint-seeds.txt").write_text(seedtext)
        with groupfile.open() as inp:
            subprocess.run(
                [
                    str(work / "joint"),
                    str(work / "screen8.txt"),
                    str(work / "joint-seeds.txt"),
                    str(work / "joint-screen.txt"),
                ],
                stdin=inp,
                check=True,
                env=env,
            )
    jr = parse_rank(work / "joint-screen.txt")
    assert len(jr) == 38387
    assert not {T for _, T in jr}.intersection(T for _, T in ranked[8])
    jkeep = [(u, T) for u, T in jr if lower_cert(u) <= Fraction(best[0], JOINTDEN)]
    joint = counted(jkeep, work / "joint-counts.txt")
    assert len(joint) == 988
    best = min(best, joint[0])
    h, T, u, c, f, _x = best
    selected = extension(base, T)
    assert independent_z(selected) == u
    direct = direct_x(selected)
    assert direct["weights_0_to_12"][6:13] == list(c)
    v = virtual(selected)
    return {
        "source_APEDP_head": SOURCE,
        "previous_exact_lower": prior["exact_lower"],
        "previous_exact_upper": prior["exact_upper"],
        "physical_allocated": 64,
        "logical_qubits": 12,
        "patterns_64_through_weight4": sum(math.comb(64, w) for w in range(5)),
        "compressed_Z_fixed_units": fixed,
        "compressed_Z_span_groups": len(groups),
        "compressed_Z_group_statistics": dict(stats),
        "adaptive_search_parameters": {
            "seed_parent_limit": 2048,
            "random_draws_per_size": 50000,
            "local_Z_swap_rounds": 2,
            "local_Z_seed_limit": 128,
            "joint_certificate_seed_limit": 128,
            "joint_swap_rounds": 1,
        },
        "bounded_exact_Z_screen": {
            "T7": len(ranked[7]),
            "T8_initial": len(ranked[8]),
            "T8_joint_new": len(jr),
            "T8_total": len(ranked[8]) + len(jr),
        },
        "T7_minimum_Z_units": ranked[7][0][0],
        "T7_minimum_possible_certificate": float(lower_cert(ranked[7][0][0])),
        "exact_X_counted_primary_finalists": len(primary),
        "exact_X_counted_joint_finalists": len(joint),
        "active_X_logical_weights_13_through_19": lc[13:20],
        "active_X_stabilizer_weights_13_through_19": sc[13:20],
        "digests": {
            p.name: sha(p)
            for p in (
                groupfile,
                seed,
                words,
                wordcounts,
                work / "screen7.txt",
                work / "screen8.txt",
                work / "x-candidate-counts.txt",
                work / "joint-seeds.txt",
                work / "joint-screen.txt",
                work / "joint-counts.txt",
            )
        },
        "best_primary": row(primary[0]),
        "best_joint_new": row(joint[0]),
        "selected": row(best),
        "strict_win_vs_prior": Fraction(h, JOINTDEN) < prior_lower,
        "guaranteed_reduction_vs_prior_lower": float(1 - Fraction(h, JOINTDEN) / prior_lower),
        **{
            k: [str(v) for v in rows]
            for k, rows in zip(("sx", "sz", "lx", "lz"), selected, strict=False)
        },
        "independent_physical_X_enumeration": direct,
        "virtual": v,
        "scope": "Bounded deterministic T7/T8 adaptive exact Z screen and exact X-bound count for every admitted finalist. Selected minimum certified upper in screened panel only, not exhaustive subset or true ML optimum. Independent biased ideal code-capacity channel.",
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
    (D / "qec64-parity-next.json").write_text(json.dumps(r, indent=2) + "\n")
