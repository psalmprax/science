"""Higher-rate k16 CSS discovery by optimized logical-check extension."""

import hashlib as hashlib

from qec64_highrate import PX as PX
from qec64_highrate import PZ as PZ
from qec64_highrate import Counter as Counter
from qec64_highrate import Fraction as Fraction
from qec64_highrate import N as N
from qec64_highrate import Path as Path
from qec64_highrate import as_json as as_json
from qec64_highrate import basis as basis
from qec64_highrate import independent_z as independent_z
from qec64_highrate import itertools as itertools
from qec64_highrate import json as json
from qec64_highrate import make_family as make_family
from qec64_highrate import math as math
from qec64_highrate import np as np
from qec64_highrate import orth as orth
from qec64_highrate import pattern_panel as pattern_panel
from qec64_highrate import random as random
from qec64_parity_wide import canonical

SOURCE = "1d2b690900c7f71b0b5ab8d8038e92e4a1dc6af0"
PAR = (0, 11, 1, 6, 17)


def add_x_check(code, selector):
    sx, sz, lx, lz = code
    k = len(lx)
    assert 0 < selector < 1 << k
    p = (selector & -selector).bit_length() - 1
    g = 0
    for i, x in enumerate(lx):
        if selector >> i & 1:
            g ^= x
    out = (
        [*list(sx), g],
        list(sz),
        [x for i, x in enumerate(lx) if i != p],
        [z ^ (lz[p] if selector >> i & 1 else 0) for i, z in enumerate(lz) if i != p],
    )
    a, b, c, d = out
    assert len(a) + len(b) + len(c) == 64 and len(c) == 16
    assert len(basis(a + c)) == len(a) + len(c) and len(basis(b + d)) == len(b) + len(d)
    assert all(not orth(x, z) for x in a for z in b + d) and all(
        not orth(x, z) for x in c for z in b
    )
    assert all(orth(x, z) == int(i == j) for i, x in enumerate(c) for j, z in enumerate(d))
    return out


def span_screen(code, panel):
    sx, _sz, lx, _lz = code
    k = len(lx)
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
    key = v[at]
    syn = key >> np.uint64(k)
    lab = key & np.uint64((1 << k) - 1)
    groups = np.r_[0, np.flatnonzero(syn[1:] != syn[:-1]) + 1, len(syn)]
    risk = 0
    gain = 0
    out = Counter()
    for a, b in zip(groups[:-1], groups[1:], strict=False):
        if b - a <= 1:
            continue
        ix = np.argsort(-mass[a:b].astype(np.int64))
        m = list(map(int, mass[a:b][ix]))
        l = list(map(int, lab[a:b][ix]))
        risk += sum(m) - m[0]
        diff = []
        for j in range(1, len(m)):
            diff.append(l[j] ^ l[0])
            d = m[j] - (m[j + 1] if j + 1 < len(m) else 0)
            if d:
                out[canonical(diff)] += d
                gain += d
    return risk - gain, out, risk
