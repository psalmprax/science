"""Second-stage robust minimax layout, with newly frozen held-out shapes."""

from burst_layout import Path as Path
from burst_layout import hashlib as hashlib
from burst_layout import independent as independent
from burst_layout import json as json
from burst_layout import load_code as load_code
from burst_layout import np as np
from burst_layout import panels as panels
from burst_layout import rect as rect
from burst_layout import shift_shapes as shift_shapes
from burst_layout import syndromic_score as syndromic_score
from burst_layout import time as time


def new_panels():
    l = rect(2, 5) + [(2, 3), (2, 4)]  # connected asymmetric tail on one end
    s = [
        (r, c)
        for r in range(5)
        for c in range(4)
        if (r, c)
        in {
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
            (1, 2),
            (2, 1),
            (2, 2),
            (3, 1),
            (3, 2),
            (3, 3),
            (4, 2),
            (4, 3),
        }
    ]
    t = [
        (r, c)
        for r in range(5)
        for c in range(4)
        if (r, c)
        in {
            (0, 1),
            (0, 2),
            (1, 1),
            (1, 2),
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 1),
            (3, 2),
            (4, 1),
            (4, 2),
        }
    ]
    return [shift_shapes([a, [(c, r) for r, c in a]]) for a in (l, s, t)]


def execute(source, out):
    labels, _ = load_code(source)
    train = panels()
    holdout = new_panels()
    assert all(a.shape[1] == 12 for a in train + tuple(holdout))
    assert not any(set(map(tuple, a)) & set(map(tuple, b)) for a in train for b in holdout)
    base = np.array([syndromic_score(labels, a)[0] for a in train])
    rng = np.random.default_rng(126857)

    def score(p):
        s = np.array([syndromic_score(labels[p], a)[0] for a in train])
        r = s / base
        return float(r.max() + 0.2 * r.mean()), s

    best = np.arange(64)
    bs, counts = score(best)
    t = time.perf_counter()
    random_stats = []
    for i in range(96):
        p = rng.permutation(64)
        v, c = score(p)
        random_stats.append(v)
        if v < bs:
            best, bs, _counts = p, v, c
    rand_best = bs
    history = []
    for i in range(384):
        p = best.copy()
        a, b = rng.choice(64, 2, replace=False)
        p[a], p[b] = p[b], p[a]
        v, c = score(p)
        if v < bs:
            best, bs, _counts = p, v, c
            history.append((i, v, c.tolist()))
    rows = []
    for name, panel in zip(
        (
            "selection_rect",
            "selection_notch",
            "selection_cross",
            "blind_L",
            "blind_stair",
            "blind_T",
        ),
        train + tuple(holdout),
        strict=False,
    ):
        b = syndromic_score(labels, panel)
        o = syndromic_score(labels[best], panel)
        assert b == independent(labels, panel) and o == independent(labels[best], panel)
        rows.append(
            {
                "panel": name,
                "regions": len(panel),
                "source": b[0],
                "proposed": o[0],
                "total": b[1],
                "relative_reduction": 1 - o[0] / b[0],
                "independent": True,
            }
        )
    data = {
        "seed": 126857,
        "selection": "min(max risk ratio + .2 mean risk ratio); no heldout labels used",
        "site_to_code": best.tolist(),
        "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        "heldout_shape_hash": hashlib.sha256(b"".join(a.tobytes() for a in holdout)).hexdigest(),
        "random_best": rand_best,
        "random_scores": random_stats,
        "search_history": history,
        "panels": rows,
        "elapsed_s": time.perf_counter() - t,
    }
    Path(out).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    import sys

    execute(*sys.argv[1:])
