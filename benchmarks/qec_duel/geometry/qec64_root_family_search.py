"""Broader exact cyclic CSS root-interval and logical quotient search.

Same 63 active + one fixed spectator, one logical, perfect syndrome, iid X/Z.
Exhaust all compatible consecutive-root pairs with certified dX>=13,dZ>=7,
and every nonzero quotient character for each distinct pair. Reversal-equivalent
pairs are represented once. Low-weight Z logical risk counted exactly by
multiplicity and parity, with rigorous binomial omitted tails.
"""

import json
import math
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from qec64_cyclic_css import PX as PX
from qec64_cyclic_css import PZ as PZ
from qec64_cyclic_css import basis, dual, generator, x_tail
from qec64_cyclic_css import orth as orth

D = Path(__file__).parent
N = 63
BASE = "aab065c2b8dfabc96e9dd1ca5919216f588310af"
GTC = "fc92e33e0c4e0645009e5d03c9249d63c7413e76"


def root_pairs():
    seen = set()
    cos = []
    for i in range(N):
        if i in seen:
            continue
        c = set()
        v = i
        while v not in c:
            c.add(v)
            v = 2 * v % N
        seen |= c
        cos.append(c)
    site = {i: j for j, c in enumerate(cos) for i in c}
    weights = [len(c) for c in cos]
    neg = [site[(-min(c)) % N] for c in cos]
    full = (1 << len(cos)) - 1
    runs = {}
    for i in range(N):
        m = 0
        for length in range(1, N):
            m |= 1 << site[(i + length - 1) % N]
            if m == full:
                break
            if length > runs.get(m, (0, 0))[0]:
                runs[m] = (length, i)
    degree = lambda m: sum(w for j, w in enumerate(weights) if m >> j & 1)
    negate = lambda m: sum(1 << neg[j] for j in range(len(cos)) if m >> j & 1)
    compatible = []
    reps = []
    for a, (ax, i) in runs.items():
        if ax < 12:
            continue
        for b, (bz, j) in runs.items():
            if bz < 6 or a & negate(b) or degree(a) + degree(b) > 62:
                continue
            compatible.append((a, b))
            if (a, b) > (negate(a), negate(b)):
                continue  # coordinate inversion exact equivalence
            reps.append((i, ax, j, bz, 63 - degree(a) - degree(b), a, b))
    assert len(compatible) == 2 * len(reps)
    return sorted(reps), len(compatible)


def family(params):
    i, a, j, b, k, _, _ = params
    gx, _rx = generator(i, a)
    gz, _rz = generator(j, b)
    cx = [gx << q for q in range(N - (gx.bit_length() - 1))]
    cz = [gz << q for q in range(N - (gz.bit_length() - 1))]
    sx = dual(cz)
    sz = dual(cx)
    assert all(not orth(x, z) for x in sx for z in sz)
    base = list(sx)
    lx = []
    for v in cx:
        if len(basis([*base, v])) > len(base):
            base.append(v)
            lx.append(v)
    assert len(lx) == k
    return sx, sz, lx, cx, cz


def signatures(sx, lx):
    sig = np.array(
        [sum(((g >> q) & 1) << i for i, g in enumerate(sx + lx)) for q in range(N)], dtype=np.uint64
    )
    keys = []
    weights = []
    for w in range(5):
        if not w:
            v = np.array([0], np.uint64)
        else:
            ix = np.array(list(combinations(range(N), w)), np.int16)
            v = np.zeros(len(ix), np.uint64)
            for i in range(w):
                v ^= sig[ix[:, i]]
        assert len(v) == math.comb(N, w)
        keys.append(v)
        weights.append(np.full(len(v), w, np.uint8))
    return np.concatenate(keys), np.concatenate(weights)


def exact_all_selectors(sx, lx):
    keys, w = signatures(sx, lx)
    r = len(sx)
    K = 1 << len(lx)
    mask = (1 << r) - 1
    syn = keys & mask
    chars = (keys >> r).astype(np.int32)
    order = np.argsort(syn)
    sy = syn[order]
    ch = chars[order]
    w = w[order]
    bounds = np.r_[0, np.flatnonzero(sy[1:] != sy[:-1]) + 1, len(sy)]
    diff = np.zeros(K, np.int64)
    patterns = defaultdict(Counter)
    amb = 0
    lower = 0
    for a, b in pairwise(bounds):
        if b - a <= 1:
            continue
        amb += 1
        labels = ch[a:b]
        ww = w[a:b]
        small = np.flatnonzero(ww < 4)
        if len(small):
            assert len(small) == 1 and ww[small[0]] == 3 and len(labels) - 1 < 9999
            ref = int(labels[small[0]])
            for v in labels[ww == 4]:
                diff[int(v) ^ ref] += 1
            lower += 1
        else:
            base = int(labels[0])
            normal = tuple(sorted(int(v) ^ base for v in labels))
            if normal[-1] == 0:
                continue
            if len(normal) == 2:
                diff[normal[1]] += 1
            else:
                patterns[len(normal)][normal] += 1
    # Every error of weight <=3 is unique by dZ>=7. For groups containing one
    # weight-3 event, that event dominates the weight-4 mass under target pZ.
    # All other groups have identical weight-4 probabilities. Therefore a
    # single exact integer count per selector suffices.
    sel = np.arange(K, dtype=np.uint32)
    risk = np.zeros(K, np.int64)
    for k in np.flatnonzero(diff):
        risk += diff[k] * (np.bitwise_count(sel & np.uint32(k)) & 1).astype(np.int64)
    for count, group in patterns.items():
        items = list(group.items())
        for at in range(0, len(items), 48):
            cur = items[at : at + 48]
            arr = np.array([a for a, _ in cur], dtype=np.uint32)
            weights = np.array([b for _, b in cur], dtype=np.int64)
            ones = (
                (np.bitwise_count(arr[:, :, None] & sel[None, None, :]) & 1)
                .sum(axis=1)
                .astype(np.int64)
            )
            risk += (np.minimum(ones, count - ones) * weights[:, None]).sum(axis=0)
    assert risk[0] == 0
    return risk[1:], {
        "low_weight_patterns": len(keys),
        "ambiguous_syndrome_groups": amb,
        "groups_with_weight3": lower,
        "normalized_multigroup_patterns": sum(map(len, patterns.values())),
    }


def z_bounds(count, p=PZ):
    low = count * p**4 * (1 - p) ** (N - 4)
    tail = 1 - sum(Fraction(math.comb(N, w)) * p**w * (1 - p) ** (N - w) for w in range(5))
    return low, low + tail


def restrict(sz, cz, xlogical):
    base = list(sz)
    zl = next(v for v in cz if orth(xlogical, v))
    for v in cz:
        u = v ^ (zl if orth(v, xlogical) else 0)
        if len(basis([*base, u])) > len(base):
            base.append(u)
    return base, zl


def independent_bound(sx, lx, p=PZ):
    # independent full low-weight histogram in units 1/p.denominator^4.
    c = defaultdict(Counter)
    sig = [sum(((g >> q) & 1) << i for i, g in enumerate([*sx, lx])) for q in range(N)]
    for w in range(5):
        a, b = p.numerator, p.denominator
        v = a**w * (b - a) ** (4 - w)
        for pos in combinations(range(N), w):
            k = 0
            for q in pos:
                k ^= sig[q]
            c[k & ((1 << len(sx)) - 1)][k >> len(sx)] += v
    lo = sum(min(z.get(0, 0), z.get(1, 0)) for z in c.values()) * Fraction(
        (p.denominator - p.numerator) ** (N - 4), p.denominator**N
    )
    tail = 1 - sum(Fraction(math.comb(N, w)) * p**w * (1 - p) ** (N - w) for w in range(5))
    return lo, lo + tail


def virtual(sx, sz, lx, lz):
    from axiom_gtc.css_code_sector import CSSCode, CSSCodeSector, LowWeightCSSDecoder

    code = CSSCode(64, tuple(sx), (*tuple(sz), 1 << 63), lx, lz)
    decoder = LowWeightCSSDecoder(code)
    rng = random.Random(261226)
    state = np.array([0.6, 0.8j])
    cases = 0
    maxerror = 0.0
    for i in range(64):
        for x, z in [(1 << i, 0), (0, 1 << i), (1 << i, 1 << i)]:
            v = CSSCodeSector(code, state)
            v.pauli(x, z)
            assert v.syndrome() == code.syndrome(x, z)
            assert v.correct(decoder)
            err = abs(1 - abs(np.vdot(state, v.state)) ** 2)
            assert err < 1e-12
            maxerror = max(maxerror, float(err))
            cases += 1
    for _ in range(64):
        x = z = 0
        for q in rng.sample(range(64), 3):
            b = rng.randrange(1, 4)
            x |= (b & 1) << q
            z |= ((b >> 1) & 1) << q
        v = CSSCodeSector(code, state)
        v.pauli(x, z)
        assert v.correct(decoder)
        err = abs(1 - abs(np.vdot(state, v.state)) ** 2)
        assert err < 1e-12
        cases += 1
        maxerror = max(maxerror, float(err))
    for x, z in [(lx, 0), (0, lz)]:
        v = CSSCodeSector(code, state)
        v.pauli(x, z)
        assert v.syndrome() == (0, 0)
        assert v.correct(decoder)
        assert abs(np.vdot(state, v.state)) ** 2 < 0.99
    v = CSSCodeSector(code, state)
    tested_amp = 0
    largest = 0.0
    for branch in (0, 1):
        for _ in range(256):
            word = lx if branch else 0
            for g in sx:
                if rng.randrange(2):
                    word ^= g
            err = abs(v.amplitude(word) - state[branch] / math.sqrt(code.basis_support))
            assert err < 1e-12
            largest = max(largest, float(err))
            tested_amp += 1
    # Materialize actual SparseQuantum basis branch only if within unchanged cap.
    output = {}
    if code.basis_support <= 1_000_000:
        a = v.materialize_sparse_basis(0)
        assert a.support == code.basis_support
        output = {
            "actual_sparse_basis_entries": a.support,
            "probability_mass": str(sum(a.probabilities().values())),
        }
    else:
        output = {
            "actual_sparse_basis_entries": None,
            "reason": "unchanged backend cap; compact state only",
        }
    return {
        "correctable_state_cases": cases,
        "max_state_infidelity_abs": maxerror,
        "amplitude_queries_checked": tested_amp,
        "max_amplitude_error": largest,
        "undetected_logical_controls": 2,
        "compact_logical_coefficients": 2,
        "basis_support": code.basis_support,
        "combined_support": 2 * code.basis_support,
        **output,
    }


def run():
    t = time.monotonic()
    pairs, n = root_pairs()
    rows = []
    best = None
    for par in pairs:
        sx, sz, lx, _cx, cz = family(par)
        risks, stats = exact_all_selectors(sx, lx)
        sel = int(np.argmin(risks) + 1)
        count = int(risks[sel - 1])
        low, up = z_bounds(count)
        xt = x_tail(PX, par[1] + 1)
        upper = up + xt - up * xt
        row = {
            "root_intervals_XZ": list(par[:4]),
            "initial_logical_count": len(lx),
            "selector_count": len(risks),
            "best_selector": sel,
            "weight4_failure_count": count,
            "z_lower": float(low),
            "total_upper": float(upper),
            **stats,
        }
        rows.append(row)
        print(row, flush=True)
        if best is None or upper < best[0]:
            best = (upper, low, par, sel, sx, sz, lx, cz, stats)
    upper, low, par, sel, sx, sz, lx, cz, stats = best
    xlogical = 0
    for j, g in enumerate(lx):
        if sel >> j & 1:
            xlogical ^= g
    zz, zlogical = restrict(sz, cz, xlogical)
    assert len(sx) + len(zz) == 62
    il, iu = independent_bound(sx, xlogical)
    assert il == low
    prior = json.loads((D / "qec64-cyclic-css.json").read_text())
    # exact source endpoint from component strings, not rounded reference.
    pz = Fraction(prior["exact_z_failure_upper"])
    px = Fraction(prior["exact_x_tail_upper"])
    prior_hi = pz + px - pz * px
    prior_lo = Fraction(prior["exact_z_failure_lower"])
    print("best", par, sel, "upper", float(upper), "ref lower", float(prior_lo), flush=True)
    return {
        "source_APEDP_head": BASE,
        "source_GTC_head": GTC,
        "root_pairs_total_including_reversals": n,
        "families_modulo_reversal": len(pairs),
        "quotient_selectors_evaluated": sum(x["selector_count"] for x in rows),
        "families": rows,
        "selected_root_intervals": list(par[:4]),
        "selected_selector": sel,
        "x_stabilizers": [str(v) for v in sx],
        "z_stabilizers": [str(v) for v in zz] + [str(1 << 63)],
        "logical_x_witness": str(xlogical),
        "logical_z_witness": str(zlogical),
        "distance_x_lower": par[1] + 1,
        "distance_z_lower": par[3] + 1,
        "failure_lower": float(low),
        "failure_upper": float(upper),
        "prior_lower": float(prior_lo),
        "prior_upper": float(prior_hi),
        "strict_guaranteed_win": upper < prior_lo,
        "independent_exact_z_lower": str(il),
        "independent_exact_z_upper": str(iu),
        "virtual": virtual(sx, zz, xlogical, zlogical),
        "seconds": time.monotonic() - t,
        "scope": "All consecutive root interval pairs with dX>=13,dZ>=7 in 63 cyclic coordinates modulo reversal and all logical quotient selectors, 64 allocated plus fixed spectator; ideal iid biased code-capacity bounds, actual GTC compact CSS virtual tests and bounded sparse materialization. No global optimum, circuit noise or hardware claim.",
    }


if __name__ == "__main__":
    out = run()
    (D / "qec64-root-family-search.json").write_text(json.dumps(out, indent=2) + "\n")
