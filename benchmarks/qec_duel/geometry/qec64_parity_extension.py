"""X-basis spectator extension with exact full quotient Z ML screen."""

import itertools as itertools
import json as json
import math as math
import random as random
from collections import Counter as Counter
from collections import defaultdict
from fractions import Fraction as Fraction
from pathlib import Path as Path

import numpy as np
from qec64_cyclic_css import PX as PX
from qec64_cyclic_css import PZ as PZ
from qec64_cyclic_css import basis
from qec64_cyclic_css import orth as orth

D = Path(__file__).parent
N = 63
SOURCE = "b583f2f185be2263a0e0551b43d1a02588eeceb3"


def extension(code, T):
    sx, sz, lx, lz = code
    if not 0 < T < 1 << 63:
        raise ValueError("active subset")
    assert sz[-1] == 1 << 63
    # Initialize spectator in |+>, CNOT spectator→all selected active sites.
    # X adds one check, Z masks add spectator bit according to intersection.
    out = (
        [*list(sx), 1 << 63 | T],
        [v | (orth(v, T) << 63) for v in sz[:-1]],
        list(lx),
        [v | (orth(v, T) << 63) for v in lz],
    )
    a, b, c, d = out
    k = len(c)
    assert (
        len(a) + len(b) + k == 64
        and len(basis(a + c)) == len(a) + k
        and len(basis(b + d)) == len(b) + k
    )
    assert all(not orth(x, z) for x in a for z in b + d) and all(
        not orth(x, z) for x in c for z in b
    )
    assert all(orth(x, z) == int(i == j) for i, x in enumerate(c) for j, z in enumerate(d))
    return out


def x_tail(w):
    # Old 63-active X code distance≥13, hence effective errors <=6 corrected.
    # Given spectator X component s, effective active errors on T are iid
    # Bernoulli(p or 1-p). Other active sites unchanged. Exact mixture.
    def tail_bin(n, threshold):
        if threshold < 0:
            return Fraction(1)
        if threshold >= n:
            return Fraction(0)
        return 1 - sum(
            Fraction(math.comb(n, i)) * PX**i * (1 - PX) ** (n - i) for i in range(threshold + 1)
        )

    risk = Fraction(0)
    for s in (0, 1):
        p = PX if not s else 1 - PX
        cond = sum(
            Fraction(math.comb(w, i)) * p**i * (1 - p) ** (w - i) * tail_bin(63 - w, 6 - i)
            for i in range(w + 1)
        )
        risk += (1 - PX if not s else PX) * cond
    return risk


def screen_panel(code):
    sx, _sz, lx, _lz = code
    k = len(lx)
    cols = np.array(
        [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(64)], np.uint64
    )
    keys = []
    weights = []
    masks = []
    for w in range(5):
        a = (
            np.array(list(itertools.combinations(range(64), w)), np.int16).reshape((-1, w))
            if w
            else np.zeros((1, 0), np.int16)
        )
        v = np.zeros(len(a), np.uint64)
        m = v.copy()
        for i in range(w):
            v ^= cols[a[:, i]]
            m |= np.uint64(1) << a[:, i].astype(np.uint64)
        keys.append(v)
        masks.append(m)
        weights.append(np.full(len(a), 9999 ** (4 - w), np.uint64))
    v = np.concatenate(keys)
    u = np.concatenate(weights)
    m = np.concatenate(masks)
    order = np.argsort(v)
    v = v[order]
    u = u[order]
    m = m[order]
    at = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    mass = np.add.reduceat(u, at)
    syn = v[at] >> np.uint64(k)
    group = np.r_[0, np.flatnonzero(syn[1:] != syn[:-1]) + 1]
    return u, m, at, mass, group, int(u.sum())


def score_extension(panel, T):
    u, m, at, mass, group, total = panel
    parity = np.bitwise_count(m & np.uint64(T | (1 << 63))) & 1
    ones = np.add.reduceat(u * parity, at)
    zeros = mass - ones
    success = int(np.maximum.reduceat(ones, group).sum()) + int(
        np.maximum.reduceat(zeros, group).sum()
    )
    return total - success


def independent_z(code):
    sx, _sz, lx, _lz = code
    k = len(lx)
    cols = [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(64)]
    mass = defaultdict(Counter)
    for w in range(5):
        u = 9999 ** (4 - w)
        for pos in itertools.combinations(range(64), w):
            v = 0
            for q in pos:
                v ^= cols[q]
            mass[v >> k][v & ((1 << k) - 1)] += u
    return sum(sum(c.values()) - max(c.values()) for c in mass.values())


ZTAIL = 1 - sum(math.comb(64, w) * PZ**w * (1 - PZ) ** (64 - w) for w in range(5))


def bounds(units, w):
    lo = Fraction(units * 9999**60, 10000**64)
    zu = lo + ZTAIL
    xu = x_tail(w)
    return lo, zu + xu - zu * xu


def main():
    old = json.loads((D / "qec64-highrate.json").read_text())["selected_k12"]
    prior = Fraction(old["exact_lower"])
    code = tuple(list(map(int, old[q])) for q in ("sx", "sz", "lx", "lz"))
    panel = screen_panel(code)
    scored = []
    for w in (1, 2):
        for sites in itertools.combinations(range(63), w):
            T = sum(1 << q for q in sites)
            u = score_extension(panel, T)
            lo, hi = bounds(u, w)
            scored.append((hi, T, u))
        best = min(r for r in scored if r[1].bit_count() == w)
        print("best", w, best[1], best[2], float(best[0]), flush=True)
    scored.sort()
    hi, T, u = scored[0]
    c = extension(code, T)
    assert independent_z(c) == u
    lo, _ = bounds(u, T.bit_count())
    out = {
        "APEDP_head": SOURCE,
        "physical_allocated": 64,
        "logical_qubits": 12,
        "patterns": sum(math.comb(64, w) for w in range(5)),
        "one_site_candidates": 63,
        "two_site_candidates": 1953,
        "selected_sites": [q for q in range(63) if T >> q & 1],
        "selected_mask": str(T),
        "z_min_mass_units": u,
        "failure_lower": float(lo),
        "failure_upper": float(hi),
        "exact_lower": str(lo),
        "exact_upper": str(hi),
        "x_tail_upper": float(x_tail(T.bit_count())),
        "z_tail": float(ZTAIL),
        "prior_lower": float(prior),
        "strict_win": hi < prior,
        "guaranteed_reduction": float(1 - hi / prior),
        "sx": [str(v) for v in c[0]],
        "sz": [str(v) for v in c[1]],
        "lx": [str(v) for v in c[2]],
        "lz": [str(v) for v in c[3]],
        "ranked": [
            {"sites": [q for q in range(63) if T >> q & 1], "units": u, "upper": float(h)}
            for h, T, u in scored[:50]
        ],
        "scope": "64 active parity-extended CSS from prior spectator code, 12 logicals. Independent iid X/Z, ideal syndrome. Exact total Z quotient weight<=4, rigorous effective X-channel mixture tail from original dX>=13. No noisy extraction or universal optimality.",
    }
    (D / "qec64-parity-extension.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
