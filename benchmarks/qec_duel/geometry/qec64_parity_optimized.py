"""Parity extension optimization with exact low-weight logical incidence."""

import hashlib
import subprocess
import tempfile

from qec64_cyclic_css import basis
from qec64_parity_extension import PX as PX
from qec64_parity_extension import SOURCE as SOURCE
from qec64_parity_extension import ZTAIL as ZTAIL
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
from qec64_parity_extension import x_tail as x_tail


def colex(pos):
    return sum(math.comb(q, i + 1) for i, q in enumerate(pos))


def permutation(v, u, shift):
    return sum(1 << ((u * q + shift) % 63) for q in range(63) if v >> q & 1) | (v & (1 << 63))


def verify_auto(code):
    for rows in code[:2]:
        for u, s in ((1, 1), (2, 0)):
            assert len(basis(rows + [permutation(v, u, s) for v in rows])) == len(rows)


def reps(w):
    # Translate one member to zero; then canonical under powers of 2 and
    # translations. Invariance verified on actual stabilizer spaces.
    out = []
    for rest in itertools.combinations(range(1, 63), w - 1):
        a = (0, *rest)
        if a == min(
            tuple(sorted((u * (q - t)) % 63 for q in a)) for u in (1, 2, 4, 8, 16, 32) for t in a
        ):
            out.append(a)
    return out


def incidence(code):
    sx, _sz, lx, _lz = code
    assert len(sx) == 18 and len(lx) == 12
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "xlow"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-std=c++17",
                str(D / "qec64_x_low_weights.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        p = subprocess.run(
            [str(exe)],
            input=" ".join(map(str, sx + lx)) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
    lines = p.stdout.splitlines()
    count = list(map(int, lines[0].split()[1:]))
    assert len(count) == 6
    arrays = []
    for line in lines[1:]:
        a = list(map(int, line.split()))
        assert len(a) == a[0] + 1
        arrays.append(a[1:])
    for arr, w, t in zip(arrays, (13, 13, 14, 13, 14, 15), (2, 3, 3, 4, 4, 4), strict=False):
        assert len(arr) == math.comb(63, t) and sum(arr) == count[w - 13] * math.comb(w, t)
    return count, arrays, hashlib.sha256(p.stdout.encode()).hexdigest()


def x_opt_bound(pos, arrays):
    w = len(pos)
    pair13, tri13, tri14, quad13, quad14, quad15 = arrays
    a10 = a11 = a12 = 0
    if w == 2:
        a12 = pair13[colex(pos)]
    if w == 3:
        a11 = tri13[colex(pos)]
        a12 = tri14[colex(pos)]
    if w == 4:
        a10 = quad13[colex(pos)]
        a11 = quad14[colex(pos)]
        a12 = (
            sum(tri13[colex(t)] for t in itertools.combinations(pos, 3))
            - 4 * a10
            + quad15[colex(pos)]
        )
    assert min(a10, a11, a12) >= 0
    # Minimum-weight decoder: failure wt<=4 impossible; wt5 only disjoint
    # equal-weight pair with weight10 logical; wt6 possible d=10,11,12.
    # Equal weight pairs count once, because fix one selected representative
    # per syndrome, mapping each failed event injectively to a pair with it.
    f5 = a10 * (math.comb(10, 5) // 2)
    f6 = a10 * (math.comb(10, 5) * 54 // 2 + math.comb(10, 6)) + (a11 + a12) * math.comb(12, 6) // 2
    tail64 = 1 - sum(math.comb(64, j) * PX**j * (1 - PX) ** (64 - j) for j in range(7))
    upper = tail64 + f5 * PX**5 * (1 - PX) ** 59 + f6 * PX**6 * (1 - PX) ** 58
    return min(upper, x_tail(w)), [a10, a11, a12], f5, f6


def direct_x(code):
    sx, sz, lx, lz = code
    assert len(sx) == 19 and len(lx) == 12
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "xdirect"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-std=c++17",
                str(D / "qec64_x_direct.cpp"),
                "-o",
                str(exe),
            ],
            check=True,
        )
        p = subprocess.run(
            [str(exe)],
            input=" ".join(map(str, sx + lx)) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
    rows = [list(map(int, l.split())) for l in p.stdout.splitlines()]
    assert len(rows) == 13
    for w, n, v, char in rows:
        if n:
            assert v.bit_count() == w and not any(orth(v, x) for x in sz)
            assert sum(orth(v, x) << i for i, x in enumerate(lz)) == char and char
    return {
        "physical_nontrivial_X_words_checked": (1 << 31) - (1 << 19),
        "weights_0_to_12": [r[1] for r in rows],
        "minimum_witness": next(
            {"weight": w, "mask": str(v), "logical_character": char} for w, n, v, char in rows if n
        ),
        "independent_direct_digest": hashlib.sha256(p.stdout.encode()).hexdigest(),
    }


def virtual(code):
    from axiom_gtc import multi_css_sector
    from axiom_gtc.multi_css_sector import MultiCSSCode, MultiCSSDecoder, MultiCSSSector

    sx, sz, lx, lz = code
    c = MultiCSSCode(64, tuple(sx), tuple(sz), tuple(lx), tuple(lz))
    d = MultiCSSDecoder(c, 3, 3)
    rng = random.Random(261229)
    v = np.array([complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(1 << 12)])
    v /= np.linalg.norm(v)
    cases = []
    for q in range(64):
        for p in (1, 2, 3):
            cases.append(((1 << q) if p & 1 else 0, (1 << q) if p & 2 else 0))
    for w in (2, 3):
        for _ in range(80):
            x = z = 0
            for q in rng.sample(range(64), w):
                p = rng.randrange(1, 4)
                x |= (p & 1) << q
                z |= (p >> 1) << q
            cases.append((x, z))
    err = 0.0
    samples = 0
    for x, z in cases:
        q = MultiCSSSector(c, v).pauli(x, z)
        ref = (
            sum(orth(x, a) << i for i, a in enumerate(sz)),
            sum(orth(z, a) << i for i, a in enumerate(sx)),
        )
        assert q.syndrome() == ref
        rep = q.correct(d)
        assert rep == ref
        err = max(err, abs(1 - float(abs(np.vdot(v, q.state)) ** 2)))
        assert err < 1e-12
    q = MultiCSSSector(c, v)
    for _ in range(512):
        logical = rng.randrange(1 << 12)
        word = 0
        for i, x in enumerate(lx):
            if logical >> i & 1:
                word ^= x
        for x in sx:
            if rng.randrange(2):
                word ^= x
        assert abs(q.amplitude(word) - v[logical] / math.sqrt(c.basis_support)) < 1e-12
        samples += 1
    # True logical word has zero syndrome but changes a generic encoded state.
    q = MultiCSSSector(c, v).pauli(lx[0], 0)
    assert q.syndrome() == (0, 0)
    q.canonicalize()
    assert abs(np.vdot(v, q.state)) ** 2 < 0.99
    engine = Path(multi_css_sector.__file__)
    try:
        head = subprocess.check_output(
            ["git", "-C", str(engine.parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        head = None
    return {
        "GTC_head": head,
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "logical_coefficients": len(v),
        "data_qubits": 64,
        "basis_support": c.basis_support,
        "recovery_cases": len(cases),
        "max_infidelity": float(err),
        "amplitude_queries": samples,
        "undetectable_logical_control": True,
        "scope": "Actual GTC MultiCSSSector on one arbitrary complex 12-logical state, bounded radius3 decoder, ideal syndrome and abstract state only; no physical noisy extraction.",
    }


def run():
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = Fraction(old["exact_lower"])
    code = tuple(list(map(int, old[q])) for q in ("sx", "sz", "lx", "lz"))
    verify_auto(code)
    count, arrays, digest = incidence(code)
    panel = screen_panel(code)
    scored = []
    stats = []
    for w in (1, 2, 3, 4):
        rows = reps(w)
        for pos in rows:
            T = sum(1 << q for q in pos)
            u = score_extension(panel, T)
            lo = Fraction(u * 9999**60, 10000**64)
            zu = lo + ZTAIL
            xu, a, f5, f6 = x_opt_bound(pos, arrays)
            hi = zu + xu - zu * xu
            scored.append((hi, pos, u, lo, xu, a, f5, f6))
        best = min(r for r in scored if len(r[1]) == w)
        stats.append(
            {
                "subset_size": w,
                "orbit_representatives": len(rows),
                "all_subsets": math.comb(63, w),
                "best_sites": list(best[1]),
                "best_upper": float(best[0]),
                "best_lower": float(best[3]),
                "X_logical_weight_10_11_12": best[5],
            }
        )
        print("best", stats[-1], flush=True)
    scored.sort()
    hi, pos, u, lo, xu, a, f5, f6 = scored[0]
    T = sum(1 << q for q in pos)
    c = extension(code, T)
    assert independent_z(c) == u
    direct = direct_x(c)
    assert direct["weights_0_to_12"][10:13] == a
    out = {
        "APEDP_head": SOURCE,
        "source_highrate_sha256": hashlib.sha256(
            (D / "qec64-highrate.json").read_bytes()
        ).hexdigest(),
        "active_X_words_exhaustively_visited": 1 << 30,
        "active_X_weight_13_14_15_logical_counts": count[:3],
        "active_X_weight_13_14_15_stabilizer_counts": count[3:],
        "incidence_digest": digest,
        "subset_orbit_statistics": stats,
        "selected_sites": list(pos),
        "selected_mask": str(T),
        "z_min_mass_units": u,
        "failure_lower": float(lo),
        "failure_upper": float(hi),
        "exact_lower": str(lo),
        "exact_upper": str(hi),
        "x_tail_upper": float(xu),
        "X_logical_weight_10_11_12": a,
        "X_weight5_failure_count_upper": f5,
        "X_weight6_failure_count_upper": f6,
        "z_tail": float(ZTAIL),
        "prior_lower": float(prior),
        "strict_win": hi < prior,
        "guaranteed_reduction": float(1 - hi / prior),
        "independent_physical_X_enumeration": direct,
        "virtual": virtual(c),
        **{k: [str(v) for v in x] for k, x in zip(("sx", "sz", "lx", "lz"), c, strict=False)},
        "scope": "64 active parity-extended CSS, 12 logicals. All spectator-X attachment subsets of size1-4 modulo verified cyclic/Frobenius coordinate automorphisms. Exact Z quotient <=4; physical X min-weight decoder rigorous union bound using exhaustive low-weight logical-X support incidences. Ideal independent biased data channel only.",
    }
    return out


if __name__ == "__main__":
    out = run()
    (D / "qec64-parity-optimized.json").write_text(json.dumps(out, indent=2) + "\n")
