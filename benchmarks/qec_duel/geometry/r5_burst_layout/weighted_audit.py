"""Fresh channel bias validation of frozen placement; exact rational masses."""

from burst_layout import Counter as Counter
from burst_layout import Path as Path
from burst_layout import defaultdict as defaultdict
from burst_layout import hashlib as hashlib
from burst_layout import json as json
from burst_layout import load_code as load_code
from burst_layout import np as np
from burst_layout import panels as panels
from burst_layout import shift_shapes as shift_shapes
from burst_layout import time as time
from robust_layout import new_panels as new_panels


def weighted_score(cols, regions, num, den):
    a = cols[regions]
    v = np.zeros((len(a), 1), np.uint32)
    weights = np.ones(1, np.int64)
    for i in range(a.shape[1]):
        v = np.concatenate((v, v ^ a[:, i : i + 1]), axis=1)
        weights = np.concatenate((weights * (den - num), weights * num))
    mass = np.tile(weights, len(a))
    v = v.ravel()
    idx = np.argsort(v)
    v = v[idx]
    mass = mass[idx]
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    mass = np.add.reduceat(mass, starts)
    synd = v[starts] >> 12
    grouped = np.r_[0, np.flatnonzero(synd[1:] != synd[:-1]) + 1]
    total = len(regions) * den ** regions.shape[1]
    return total - int(np.maximum.reduceat(mass, grouped).sum()), total


def direct(cols, regions, num, den):
    m = defaultdict(Counter)
    n = regions.shape[1]
    w = [num**i * (den - num) ** (n - i) for i in range(n + 1)]
    for r in regions:
        v = 0
        last = 0
        m[0][0] += w[0]
        for i in range(1, 1 << n):
            g = i ^ (i >> 1)
            j = (g ^ last).bit_length() - 1
            last = g
            v ^= int(cols[r[j]])
            m[v >> 12][v & 4095] += w[g.bit_count()]
    return sum(sum(c.values()) - max(c.values()) for c in m.values()), len(regions) * den**n


def main(source, layout, out):
    labels, _ = load_code(source)
    p = np.array(json.loads(Path(layout).read_text())["site_to_code"])
    rows = []
    for name, panel in zip(("blind_L", "blind_stair", "blind_T"), new_panels(), strict=False):
        for num, den in ((1, 10), (1, 4)):
            b = weighted_score(labels, panel, num, den)
            o = weighted_score(labels[p], panel, num, den)
            assert b == direct(labels, panel, num, den) and o == direct(labels[p], panel, num, den)
            rows.append(
                {
                    "panel": name,
                    "site_Z_probability": f"{num}/{den}",
                    "source": b[0],
                    "proposed": o[0],
                    "total": b[1],
                    "source_probability": b[0] / b[1],
                    "proposed_probability": o[0] / o[1],
                    "relative_reduction": 1 - o[0] / b[0],
                }
            )
    Path(out).write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
