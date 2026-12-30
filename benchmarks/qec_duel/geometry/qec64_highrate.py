"""Research-only high-rate CSS cyclic code-capacity exploration."""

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
from qec64_cyclic_css import basis as basis
from qec64_cyclic_css import dual, generator
from qec64_cyclic_css import orth as orth

N = 63
D = Path(__file__).parent
SOURCE = "c2859609db5596bbd2c5037c6385560a8172f414"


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
    rows = []
    for a, (ax, i) in runs.items():
        if ax < 8:
            continue
        for b, (bz, j) in runs.items():
            k = 63 - degree(a) - degree(b)
            if bz < 4 or a & negate(b) or k < 8:
                continue
            if (a, b) > (negate(a), negate(b)):
                continue
            rows.append((i, ax, j, bz, k))
    return sorted(rows)


def make_family(par):
    i, a, j, b, k = par
    gx, _rx = generator(i, a)
    gz, _rz = generator(j, b)
    cx = [gx << q for q in range(N - (gx.bit_length() - 1))]
    cz = [gz << q for q in range(N - (gz.bit_length() - 1))]
    sx = dual(cz)
    sz = dual(cx)
    assert len(sx) + len(sz) == N - k and all(not orth(x, z) for x in sx for z in sz)
    base = list(sx)
    lx = []
    for v in cx:
        if len(basis([*base, v])) > len(base):
            base.append(v)
            lx.append(v)
    base = list(sz)
    raw = []
    for v in cz:
        if len(basis([*base, v])) > len(base):
            base.append(v)
            raw.append(v)
    assert len(lx) == len(raw) == k
    # Invert pairing by independent GF2 elimination, retaining actual Z masks.
    piv = {}
    for z in raw:
        v = sum(orth(x, z) << i for i, x in enumerate(lx))
        while v:
            h = v.bit_length() - 1
            if h in piv:
                u, w = piv[h]
                v ^= u
                z ^= w
            else:
                piv[h] = (v, z)
                break
    assert len(piv) == k
    lz = []
    for i in range(k):
        v = 1 << i
        z = 0
        while v:
            u, w = piv[v.bit_length() - 1]
            v ^= u
            z ^= w
        lz.append(z)
    assert all(orth(x, z) == int(i == j) for i, x in enumerate(lx) for j, z in enumerate(lz))
    sz += [1 << 63]
    assert len(basis(sx)) == len(sx) and len(basis(sz)) == len(sz) and len(sx) + len(sz) + k == 64
    assert all(not orth(x, z) for x in sx + lx for z in sz) and all(
        not orth(x, z) for x in sx for z in lz
    )
    return sx, sz, lx, lz


def as_json(code):
    return {k: [str(v) for v in x] for k, x in zip(("sx", "sz", "lx", "lz"), code, strict=False)}


def tail(p, w):
    return 1 - sum(Fraction(math.comb(N, i)) * p**i * (1 - p) ** (N - i) for i in range(w + 1))


def simple_bound(par):
    dx, dz = par[1] + 1, par[3] + 1
    tx = tail(PX, (dx - 1) // 2)
    tz = tail(PZ, (dz - 1) // 2)
    return tx + tz - tx * tz


def pattern_panel():
    out = []
    for w in range(5):
        a = (
            np.array(list(itertools.combinations(range(N), w)), np.int16).reshape((-1, w))
            if w
            else np.zeros((1, 0), np.int16)
        )
        assert len(a) == math.comb(N, w)
        out.append(a)
    return out


def exact_z_units(code, panel):
    sx, _sz, lx, _lz = code
    k = len(lx)
    # Syndrome primary and full k-bit logical quotient secondary. Each sorted
    # pair's probability is aggregated BEFORE maximizing over all logical classes.
    cols = np.array(
        [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(N)], np.uint64
    )
    keys = []
    weights = []
    for w, a in enumerate(panel):
        v = np.zeros(len(a), np.uint64)
        for i in range(w):
            v ^= cols[a[:, i]]
        keys.append(v)
        weights.append(np.full(len(a), 9999 ** (4 - w), np.uint64))
    v = np.concatenate(keys)
    u = np.concatenate(weights)
    order = np.argsort(v)
    v = v[order]
    u = u[order]
    at = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    mass = np.add.reduceat(u, at)
    syn = v[at] >> np.uint64(k)
    group = np.r_[0, np.flatnonzero(syn[1:] != syn[:-1]) + 1]
    total = int(u.sum())
    success = int(np.maximum.reduceat(mass, group).sum())
    assert total >= success and len(v) == 637393
    return total - success, len(group), len(at)


def independent_z(code):
    sx, _sz, lx, _lz = code
    k = len(lx)
    cols = [sum(((x >> q) & 1) << i for i, x in enumerate(lx + sx)) for q in range(N)]
    mass = defaultdict(Counter)
    n = 0
    for w in range(5):
        unit = 9999 ** (4 - w)
        for pos in itertools.combinations(range(N), w):
            v = 0
            for q in pos:
                v ^= cols[q]
            mass[v >> k][v & ((1 << k) - 1)] += unit
            n += 1
    assert n == 637393
    return sum(sum(c.values()) - max(c.values()) for c in mass.values())


def exact_bounds(par, units):
    low = Fraction(units * 9999**59, 10000**63)
    tz = tail(PZ, 4)
    tx = tail(PX, par[1] // 2)
    zu = low + tz
    return low, zu + tx - zu * tx, tx, tz


def as_row(par, units, sy, cls):
    lo, hi, tx, tz = exact_bounds(par, units)
    return {
        "root_parameters": list(par),
        "logical_qubits": par[-1],
        "data_allocated": 64,
        "data_active": 63,
        "distance_x_lower": par[1] + 1,
        "distance_z_lower": par[3] + 1,
        "allocated_per_logical": 64 / par[-1],
        "z_minimum_risk_units": units,
        "z_syndromes": sy,
        "z_syndrome_logical_classes": cls,
        "failure_lower": float(lo),
        "failure_upper": float(hi),
        "exact_lower": str(lo),
        "exact_upper": str(hi),
        "x_tail_upper": float(tx),
        "z_omitted_tail": float(tz),
        "distance_only_upper": float(simple_bound(par)),
    }


def steane_reference():
    # Independent exact bit-component ML for [[7,1,3]] CSS: Hamming dual
    # has columns 1..7; the all-one logical witness commutes with checks.
    def part(p):
        c = defaultdict(lambda: [0, 0])
        for mask in range(128):
            s = 0
            for q in range(7):
                if mask >> q & 1:
                    s ^= q + 1
            w = mask.bit_count()
            c[s][w % 2] += p**w * (1 - p) ** (7 - w)
        return sum(min(v) for v in c.values())

    x, z = part(PX), part(PZ)
    f = x + z - x * z
    return 1 - (1 - f) ** 9


def reference_15():
    r = json.loads((D / "higher-order-independent.json").read_text())["selected"]
    l = Fraction(int(r["exact_integer_lower_numerator"]), int(r["denominator"]))
    u = Fraction(int(r["exact_integer_upper_numerator"]), int(r["denominator"]))
    return 1 - (1 - l) ** 4, 1 - (1 - u) ** 4


def run():
    panel = pattern_panel()
    pars = root_pairs()
    rows = []
    for par in pars:
        code = make_family(par)
        units, sy, cls = exact_z_units(code, panel)
        rows.append(as_row(par, units, sy, cls))
    rows.sort(
        key=lambda r: (Fraction(r["exact_upper"]), -r["logical_qubits"], r["root_parameters"])
    )
    # Fixed target k=12 for same-budget 4×[[15,3,5]] comparison; reference k9
    # Steane and Pareto frontier reported separately, no per-logical risk transfer.
    best12 = next(r for r in rows if r["logical_qubits"] == 12)
    best9 = next(r for r in rows if r["logical_qubits"] == 9)
    frontier = []
    for k in sorted({r["logical_qubits"] for r in rows}):
        r = next(r for r in rows if r["logical_qubits"] == k)
        if not any(
            z["logical_qubits"] >= k
            and Fraction(z["exact_upper"]) <= Fraction(r["exact_upper"])
            and (z["logical_qubits"] > k or Fraction(z["exact_upper"]) < Fraction(r["exact_upper"]))
            for z in rows
        ):
            frontier.append(r)
    for r in [best12, best9, *frontier]:
        code = make_family(tuple(r["root_parameters"]))
        assert independent_z(code) == r["z_minimum_risk_units"]
    ref12l, ref12u = reference_15()
    ref9 = steane_reference()
    assert Fraction(best12["exact_upper"]) < ref12l
    assert Fraction(best9["exact_upper"]) < ref9
    return {
        "source_APEDP_head": SOURCE,
        "root_families_exactly_screened": len(rows),
        "patterns_per_family": 637393,
        "channel": {"px": float(PX), "pz": float(PZ)},
        "all_candidates": rows,
        "selected_k12": {**best12, **as_json(make_family(tuple(best12["root_parameters"])))},
        "selected_k9": {**best9, **as_json(make_family(tuple(best9["root_parameters"])))},
        "pareto_frontier": frontier,
        "reference_k12": {
            "name": "4 independent noise-tailored [[15,3,5]] blocks from APEDP higher-order-independent.json, plus 4 fixed spectators",
            "failure_lower": float(ref12l),
            "failure_upper": float(ref12u),
            "exact_lower": str(ref12l),
            "exact_upper": str(ref12u),
            "guaranteed_ratio": float(ref12l / Fraction(best12["exact_upper"])),
        },
        "reference_k9": {
            "name": "9 independent [[7,1,3]] Steane CSS blocks plus 1 fixed spectator; complete exact 2^7 component ML",
            "failure": float(ref9),
            "exact_failure": str(ref9),
            "guaranteed_ratio": float(ref9 / Fraction(best9["exact_upper"])),
        },
        "scope": "64 allocated data, 63 active + fixed spectator, k>=8 CSS cyclic consecutive-root pairs, ideal independent biased code-capacity ML block failure (any of k logical errors). Exact full logical quotient Z truncated <=4 and conservative X distance tail; no universal optimum, circuit noise or hardware claim.",
    }


if __name__ == "__main__":
    out = run()
    (D / "qec64-highrate.json").write_text(json.dumps(out, indent=2) + "\n")
