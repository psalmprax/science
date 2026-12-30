"""Exact wide spectator parity search (T5/T6) and physical X certificate."""

import argparse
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
from qec64_parity_extension import np as np
from qec64_parity_extension import orth as orth
from qec64_parity_extension import random as random
from qec64_parity_extension import score_extension as score_extension
from qec64_parity_extension import screen_panel as screen_panel
from qec64_parity_optimized import direct_x, verify_auto, virtual

SOURCE = "9c9d1c766b3fd3f33cb4c4292604e89020b5ca86"
TAILX = 1 - sum(math.comb(64, j) * PX**j * (1 - PX) ** (64 - j) for j in range(7))


def canonical(rows):
    piv = {}
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h]
            else:
                piv[h] = v
                break
    for h in sorted(piv):
        for j in sorted(piv):
            if j > h and (piv[j] >> h) & 1:
                piv[j] ^= piv[h]
    return tuple(piv[h] for h in sorted(piv))


def compress(panel):
    u, m, at, mass, grp, _total = panel
    at2 = np.r_[at, len(u)]
    grp2 = np.r_[grp, len(at)]
    fixed = 0
    compressed = Counter()
    stats = Counter()
    for a, b in zip(grp2[:-1], grp2[1:], strict=False):
        n = b - a
        if n == 1:
            continue
        start, end = at2[a], at2[b]
        w = u[start:end]
        v = m[start:end]
        if np.all(w == 1) and len(w) == n:
            assert not np.any(v >> np.uint64(63))
            fixed += n - 2
            rows = canonical([int(x) ^ int(v[0]) for x in v[1:]])
            compressed[rows] += 1
            stats["all_weight4"] += 1
        else:
            assert len(w) == n + 1 and sorted(map(int, w)) == [1] * n + [9999]
            j = int(np.argmax(mass[a:b])) + a
            assert mass[j] == 10000 and at2[j + 1] - at2[j] == 2
            vv = m[at2[j] : at2[j + 1]]
            assert (int(vv[0]) ^ int(vv[1])) == 1 << 63
            fixed += n - 1
            stats["weight3_dominant"] += 1
    return int(fixed), compressed, stats


def compressed_score(T, fixed, groups):
    return fixed + sum(
        c for rows, c in groups.items() if not any((T & v).bit_count() % 2 for v in rows)
    )


def group_text(fixed, groups):
    return f"{fixed} {len(groups)}\n" + "".join(
        " ".join(map(str, (c, len(rows), *rows))) + "\n" for rows, c in sorted(groups.items())
    )


def xbound(counts):
    fail = []
    for w in (4, 5, 6):
        n = 0
        for d in range(8, 2 * w + 1):
            for j in range((d + 1) // 2, min(w, d) + 1):
                k = math.comb(d, j) * math.comb(64 - d, w - j)
                if 2 * j == d:
                    k //= 2
                n += counts[d - 8] * k
        fail.append(n)
    return TAILX + sum(
        n * PX**w * (1 - PX) ** (64 - w) for n, w in zip(fail, (4, 5, 6), strict=False)
    ), fail


def score_row(units, T, counts):
    x, fail = xbound(counts)
    lo = Fraction(units * 9999**60, 10000**64)
    z = lo + ZTAIL
    h = z + x - z * x
    return h, T, units, counts, fail, x, lo


def row(r):
    h, T, u, c, f, x, lo = r
    return {
        "sites": [i for i in range(63) if T >> i & 1],
        "mask": str(T),
        "z_units": u,
        "failure_lower": float(lo),
        "failure_upper": float(h),
        "exact_lower": str(lo),
        "exact_upper": str(h),
        "X_logical_weights_8_through_12": list(c),
        "X_failure_count_upper_weights_4_5_6": f,
        "X_tail_upper": float(x),
    }


def run(work, existing=False):
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = json.loads((D / "qec64-parity-optimized.json").read_text())
    base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
    verify_auto(base)
    panel = screen_panel(base)
    fixed, groups, stats = compress(panel)
    rng = random.Random(44)
    for T in (
        1,
        3,
        5123,
        *tuple(sum(1 << q for q in rng.sample(range(63), w)) for w in (5, 6) for _ in range(12)),
    ):
        assert compressed_score(T, fixed, groups) == score_extension(panel, T)
    groupfile = work / "groups.txt"
    txt = group_text(fixed, groups)
    if existing:
        assert groupfile.read_text() == txt
    else:
        groupfile.write_text(txt)
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")}
    words = work / "xwords.txt"
    wordcounts = work / "xword-counts.txt"
    if not existing:
        for name, src, omp in [
            ("xlow", "qec64_x_low_wordlist.cpp", False),
            ("widescreen", "qec64_parity_wide_screen.cpp", True),
            ("xcounts", "qec64_x_candidate_counts.cpp", True),
        ]:
            cmd = ["g++", "-O3", "-march=native", "-std=c++17"]
            if omp:
                cmd += ["-fopenmp"]
            subprocess.run([*cmd, str(D / src), "-o", str(work / name)], check=True)
        with words.open("w") as f, wordcounts.open("w") as err:
            subprocess.run(
                [str(work / "xlow")],
                input=" ".join(map(str, base[0] + base[2])) + "\n",
                text=True,
                stdout=f,
                stderr=err,
                check=True,
            )
        for w in (5, 6):
            with groupfile.open() as inp, (work / f"screen{w}.txt").open("w") as out:
                subprocess.run(
                    [str(work / "widescreen"), str(w)], stdin=inp, stdout=out, check=True, env=env
                )
    count_lines = wordcounts.read_text().splitlines()
    lc = list(map(int, count_lines[0].split()[1:]))
    sc = list(map(int, count_lines[1].split()[1:]))
    assert lc[13:18] == [1764, 6300, 7707, 22932, 177660] and not any(lc[:13])
    # Determine bound cutoffs exactly from provisional top-100 candidates.
    # All later candidates with Zupper + TAILX cross the resulting upper are
    # safely excluded for THIS certificate (not general true ML ranking).
    ranked = {
        w: [tuple(map(int, l.split())) for l in (work / f"screen{w}.txt").read_text().splitlines()]
        for w in (5, 6)
    }
    assert len(ranked[5]) == 18689 and len(ranked[6]) == 180069

    def output_counts(rows, dest):
        with dest.open("w") as f:
            subprocess.run(
                [str(work / "xcounts"), str(words)],
                input="".join(f"{u} {T}\n" for u, T in rows),
                text=True,
                stdout=f,
                check=True,
                env=env,
            )

    if existing:
        # Cached component runs already completed exactly; verify top100 counts
        # are among the complete retained finalist counts (true for this panel).
        allcounts = {
            int(T): (int(u), tuple(map(int, c)))
            for u, T, *c in (
                l.split() for l in (work / "x-candidate-counts.txt").read_text().splitlines()
            )
        }
        preliminary = {
            w: min(score_row(u, T, allcounts[T][1]) for u, T in ranked[w][:100]) for w in (5, 6)
        }
    else:
        tmp = work / "preliminary.txt"
        output_counts(ranked[5][:100] + ranked[6][:100], tmp)
        rr = [
            score_row(u, T, c)
            for u, T, *c in (map(int, l.split()) for l in tmp.read_text().splitlines())
        ]
        preliminary = {w: min(r for r in rr if r[1].bit_count() == w) for w in (5, 6)}
    keep = []
    for w in (5, 6):
        limit = preliminary[w][0]
        for u, T in ranked[w]:
            z = Fraction(u * 9999**60, 10000**64) + ZTAIL
            if z + TAILX - z * TAILX > limit:
                break
            keep.append((u, T))
    cf = work / "x-candidate-counts.txt"
    if not existing:
        output_counts(keep, cf)
    data = [tuple(map(int, l.split())) for l in cf.read_text().splitlines()]
    assert [(u, T) for u, T, *c in data] == keep
    results = sorted(score_row(u, T, c) for u, T, *c in data)
    b5 = next(q for q in results if q[1].bit_count() == 5)
    b6 = next(q for q in results if q[1].bit_count() == 6)
    best = min(b5, b6)
    h, T, u, counts, _fail, _x, _lo = best
    c = extension(base, T)
    assert independent_z(c) == u
    c5 = extension(base, b5[1])
    assert independent_z(c5) == b5[2]
    direct = direct_x(c)
    assert direct["weights_0_to_12"][8:13] == list(counts)
    q = virtual(c)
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
        "compressed_Z_rank_histogram": dict(Counter(map(len, groups))),
        "full_Z_screen_orbit_representatives": {str(w): len(ranked[w]) for w in (5, 6)},
        "all_subsets_represented": {str(w): math.comb(63, w) for w in (5, 6)},
        "exact_X_counted_finalists": dict(Counter(T.bit_count() for _, T in keep)),
        "active_X_logical_weights_13_through_17": lc[13:18],
        "active_X_stabilizer_weights_13_through_17": sc[13:18],
        "digests": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (groupfile, words, wordcounts, work / "screen5.txt", work / "screen6.txt", cf)
        },
        "best_T5": row(b5),
        "best_T6": row(b6),
        "selected": row(best),
        "strict_win_vs_prior": h < Fraction(prior["exact_lower"]),
        "guaranteed_reduction_vs_prior_lower": float(1 - h / Fraction(prior["exact_lower"])),
        "strict_T6_over_T5": b6[0] < b5[6],
        **{k: [str(v) for v in r] for k, r in zip(("sx", "sz", "lx", "lz"), c, strict=False)},
        "independent_physical_X_enumeration": direct,
        "virtual": q,
        "scope": "Exact all T5/T6 subset orbits for Z; exhaustive low-weight active X enumeration and all X-bound finalists surviving mathematical lower bound on this certificate. Selected min certified upper, not proof true ML optimality. Independent iid biased ideal code-capacity only.",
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
    (D / "qec64-parity-wide.json").write_text(json.dumps(r, indent=2) + "\n")
