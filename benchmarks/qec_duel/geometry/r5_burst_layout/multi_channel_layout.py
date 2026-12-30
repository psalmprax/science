"""Third-stage robust layout: actual exact MAP for several noise intensities."""

from weighted_audit import Path as Path
from weighted_audit import direct as direct
from weighted_audit import hashlib as hashlib
from weighted_audit import json as json
from weighted_audit import load_code as load_code
from weighted_audit import new_panels as new_panels
from weighted_audit import np as np
from weighted_audit import panels as panels
from weighted_audit import shift_shapes as shift_shapes
from weighted_audit import time as time
from weighted_audit import weighted_score as weighted_score


def shape_panels():
    rng = np.random.default_rng(550113)
    seen = set()
    out = []
    for _i in range(6):
        while True:
            pts = {(0, 0)}
            while len(pts) < 12:
                a, b = tuple(sorted(pts))[int(rng.integers(len(pts)))]
                x, y = ((1, 0), (-1, 0), (0, 1), (0, -1))[int(rng.integers(4))]
                pts.add((a + x, b + y))
            a = min(x for x, y in pts)
            b = min(y for x, y in pts)
            pts = tuple(sorted((x - a, y - b) for x, y in pts))
            if max(x for x, y in pts) < 6 and max(y for x, y in pts) < 6 and pts not in seen:
                break
        seen.add(pts)
        out.append(shift_shapes([pts, [(y, x) for x, y in pts]]))
    return out


def execute(source, prior, out):
    labels, _ = load_code(source)
    train = panels()
    holdout = shape_panels()
    assert not any(
        set(map(tuple, a)) & set(map(tuple, b))
        for a in train + tuple(new_panels())
        for b in holdout
    )
    combos = [(a, num, den) for a in train for num, den in ((1, 10), (1, 4), (1, 2))]
    base = np.array([weighted_score(labels, *a)[0] for a in combos])
    rng = np.random.default_rng(712985)

    def score(p):
        s = np.array([weighted_score(labels[p], *a)[0] for a in combos])
        r = s / base
        return float(r.max() + 0.5 * r.mean()), s

    best = np.arange(64)
    bs, counts = score(best)
    t = time.perf_counter()
    records = []
    p = np.asarray(json.loads(Path(prior).read_text())["site_to_code"])
    v, c = score(p)
    if v < bs:
        best, bs, _counts = p, v, c
    for i in range(64):
        p = rng.permutation(64)
        v, c = score(p)
        if v < bs:
            best, bs, _counts = p, v, c
    rand_best = bs
    for i in range(512):
        p = best.copy()
        a, b = rng.choice(64, 2, replace=False)
        p[a], p[b] = p[b], p[a]
        v, c = score(p)
        if v < bs:
            best, bs, _counts = p, v, c
            records.append((i, v, c.tolist()))
        if i % 64 == 0:
            print("step", i, "score", bs, flush=True)
    rows = []
    for i, panel in enumerate(list(train) + holdout):
        for num, den in ((1, 10), (1, 4), (1, 2)):
            b = weighted_score(labels, panel, num, den)
            o = weighted_score(labels[best], panel, num, den)
            assert b == direct(labels, panel, num, den) and o == direct(
                labels[best], panel, num, den
            )
            rows.append(
                {
                    "panel": f"{'selection' if i < 3 else 'blind'}_{i}",
                    "site_Z_probability": f"{num}/{den}",
                    "regions": len(panel),
                    "source": b[0],
                    "proposed": o[0],
                    "total": b[1],
                    "relative_reduction": 1 - o[0] / b[0],
                }
            )
    data = {
        "seed": 712985,
        "selection": "min(max risk ratio + .5 mean risk ratio) over three training geometries and three Z probabilities",
        "site_to_code": best.tolist(),
        "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        "heldout_shape_hash": hashlib.sha256(b"".join(a.tobytes() for a in holdout)).hexdigest(),
        "random_best": rand_best,
        "search_history": records,
        "panels": rows,
        "elapsed_s": time.perf_counter() - t,
    }
    Path(out).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    import sys

    execute(*sys.argv[1:])
