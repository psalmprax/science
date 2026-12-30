"""Transfer the actual trained hybrid proof ranker to QEC proposal ordering.

The model predicts exact truncated Z-ML loss, not the complete X/Z reliability.
One fixed pool and evaluation budget, no inference access to full test labels.
Full selected candidates independently replay exact X/Z bounds.
"""

import argparse as argparse
import itertools
import json as json
import math
import os as os
import random as random
import subprocess as subprocess
import time as time
from fractions import Fraction as Fraction
from pathlib import Path as Path

import numpy as np
import torch as torch
from qec64_k16_refine import ATTACHMENT as ATTACHMENT
from qec64_k16_refine import PAR as PAR
from qec64_k16_refine import PX as PX
from qec64_k16_refine import SELECTOR as SELECTOR
from qec64_k16_refine import D as D
from qec64_k16_refine import add_x_check as add_x_check
from qec64_k16_refine import as_json, hist, macwilliams, oracle64, xbound, zbound
from qec64_k16_refine import extension as extension
from qec64_k16_refine import make_family as make_family
from qec64_k16_refine import sha as sha
from qec64_k16_refine import virtual as virtual
from qec64_parity_extension import score_extension
from qec64_parity_extension import screen_panel as screen_panel
from qec64_parity_wide import compress as compress
from sklearn.ensemble import ExtraTreesRegressor as ExtraTreesRegressor
from sklearn.linear_model import Ridge as Ridge
from torch.nn import functional as F

SEED = 261281
SOURCE = "51a149daa9cf8b88ccb086d6f3f0439462f8347a"
GTC = "164393113f130fb025f8f2312e7a29b3500d630f"


def candidate_pool(seed, n, seen):
    rng = random.Random(seed)
    out = []
    parent = [q for q in range(63) if ATTACHMENT >> q & 1]
    while len(out) < n:
        w = rng.choice((5, 6))
        count = rng.choice((2, 3, 4)) if len(out) % 2 == 0 else 0
        retained = rng.sample(parent, count)
        sites = retained + rng.sample([q for q in range(63) if q not in retained], w - count)
        mask = sum(1 << q for q in sites)
        if mask not in seen:
            seen.add(mask)
            out.append(mask)
    return out


def geometry(T):
    sites = [q for q in range(63) if T >> q & 1]
    w = len(sites)
    pairs = np.zeros(31)
    for a, b in itertools.combinations(sites, 2):
        d = min((a - b) % 63, (b - a) % 63)
        pairs[d - 1] += 1
    pairs /= math.comb(w, 2)
    f = np.exp(2j * np.pi * np.array(sites)[:, None] * np.arange(1, 9)[None, :] / 63).mean(0)
    gaps = [(sites[(i + 1) % w] - p) % 63 for i, p in enumerate(sites)]
    return [
        *pairs,
        *f.real,
        *f.imag,
        w / 6,
        (T & ATTACHMENT).bit_count() / 4,
        max(gaps) / 63,
        min(gaps) / 63,
    ]


def compile_cpp(root, work):
    p = work / "screen"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=c++17",
            str(root / "qec_hybrid_screen.cpp"),
            "-o",
            str(p),
        ],
        check=True,
    )
    return p


def screen(exe, groups, fixed, sample, masks, full):
    # Partial-mode only reads the fixed 4,096 sampled group indices.
    inp = (
        f"{fixed} {len(groups)} {len(masks)} {len(sample)}\n"
        + "".join(" ".join(map(str, (v, len(k), *k))) + "\n" for k, v in groups)
        + " ".join(map(str, sample))
        + "\n"
        + " ".join(map(str, masks))
        + "\n"
    )
    start = time.perf_counter()
    res = subprocess.check_output(
        [str(exe), "full" if full else "partial"],
        input=inp,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "8"},
    )
    rows = [list(map(int, l.split())) for l in res.splitlines()]
    assert [r[0] for r in rows] == masks
    return np.array([r[1:] for r in rows], np.float64), time.perf_counter() - start


def train(gtc, mode, seed, X, y, Xv, yv, work):
    import stem_cost_ranker as ranker

    torch.manual_seed(seed)
    m = ranker.Model(mode, 59)
    src = gtc / f"benchmarks/data/stem-cost-canonical-checkpoints/stem-cost-{mode}-{seed}.npz"
    with np.load(src) as w:
        m.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    opt = torch.optim.AdamW(m.parameters(), lr=0.0015)
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    xv = torch.tensor(Xv, dtype=torch.float32)
    yv = torch.tensor(yv, dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed + 7)
    best = float("inf")
    state = None
    history = []
    t = time.perf_counter()
    for epoch in range(1, 26):
        m.train()
        for ids in torch.randperm(len(xt), generator=rng).split(128):
            opt.zero_grad(set_to_none=True)
            pred = m(xt[ids])
            target = yt[ids]
            loss = (
                F.smooth_l1_loss(pred, target)
                + 0.2
                * F.softplus(
                    -(pred[::2] - pred[1::2]) * torch.sign(target[::2] - target[1::2])
                ).mean()
            )
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            val = float(F.mse_loss(m(xv), yv))
        history.append(val)
        if val < best:
            best = val
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            best_epoch = epoch
    m.load_state_dict(state)
    path = work / f"qec-{mode}-{seed}.npz"
    np.savez_compressed(path, **{k: v.numpy() for k, v in state.items()})
    return m, {
        "parameters": sum(p.numel() for p in m.parameters()),
        "source_checkpoint_sha256": sha(src),
        "checkpoint": path.name,
        "checkpoint_sha256": sha(path),
        "epochs": 25,
        "best_epoch": best_epoch,
        "validation_mse": best,
        "history": history,
        "training_seconds": time.perf_counter() - t,
    }


def certs(base, choices, work):
    # Direct, independent dual enumeration for each finalist; no surrogate X estimate.
    exe = work / "weight"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=c++17",
            str(D / "qec64_k16_parity_weight.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    active = base[1][:-1]
    assert len(active) == 28
    old = json.loads((D / "qec64-k16-study.json").read_text())
    f6 = old["initial"]["exact_weight6_ML_failure_patterns"]
    min_active = min(i for i, v in enumerate(hist(base[0], 63)) if i and v)
    assert min_active == 16
    inp = " ".join(map(str, [len(active), len(choices)] + active + [T for T, _ in choices])) + "\n"
    start = time.perf_counter()
    raw = subprocess.check_output(
        [str(exe)], input=inp, text=True, env={**os.environ, "OMP_NUM_THREADS": "8"}
    ).splitlines()
    assert len(raw) == len(choices)
    rows = []
    for (T, u), l in zip(choices, raw, strict=False):
        code = extension(base, T)
        B = list(map(int, l.split()))
        A = macwilliams(B, 64)
        assert macwilliams(A, 64) == B
        S = hist(code[0], 64)
        L = [a - b for a, b in zip(A, S, strict=False)]
        assert min(L) >= 0
        uu = oracle64(code)
        assert u == uu
        xu, fc = xbound(L, 64)
        # Reuse exact active-only weight-six ambiguity lower, and replace
        # active-active unordered union by group loss as in published T4.
        over = 24570 * math.comb(12, 6) // 2 - f6
        assert fc[5] >= over
        fc[5] -= over
        xu -= over * PX**6 * (1 - PX) ** 58
        xl = f6 * PX**6 * (1 - PX) ** 58
        zl, zu = zbound(u, 64)
        lo = zl + xl - zl * xl
        hi = zu + xu - zu * xu
        dx = next(i for i, v in enumerate(L) if i and v)
        rows.append(
            {
                "mask": str(T),
                "sites": [q for q in range(63) if T >> q & 1],
                "Z_units": u,
                "X_distance": dx,
                "X_logical_weights_0_through_14": L[:15],
                "X_dual_hist": B,
                "X_stabilizer_hist": S,
                "X_classical_hist": A,
                "X_fail_upper_counts": fc,
                "failure_lower": float(lo),
                "failure_upper": float(hi),
                "exact_lower": str(lo),
                "exact_upper": str(hi),
                **as_json(code),
            }
        )
        print("certificate", T, u, dx, float(lo), float(hi), flush=True)
    return rows, time.perf_counter() - start


def main(gtc, work, out):
    import sys

    sys.path.insert(0, str(gtc / "benchmarks"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    work.mkdir(parents=True, exist_ok=True)
    parent = json.loads((D / "qec64-k16-refine.json").read_text())
    base = add_x_check(make_family(PAR), SELECTOR)
    panel = screen_panel(base)
    fixed, g, _stats = compress(panel)
    groups = sorted(g.items())
    exe = compile_cpp(D, work)
    rng = random.Random(SEED)
    sample = rng.sample(range(len(groups)), 4096)
    seen = {ATTACHMENT}
    trainmask = candidate_pool(SEED, 3072, seen)
    valmask = candidate_pool(SEED + 1, 768, seen)
    testmask = candidate_pool(SEED + 2, 4096, seen)
    pool = trainmask + valmask + testmask
    direct = score_extension(panel, ATTACHMENT)
    Check, _ = screen(exe, groups, fixed, sample, [ATTACHMENT], True)
    assert int(Check[0, 0]) == direct == 227384
    partial, partsec = screen(exe, groups, fixed, sample, pool, False)
    # 51 cheap geometric scalars and eight fixed partial exact group sums.
    feat = np.array([geometry(T) for T in pool])
    assert feat.shape[1] == 51
    X = np.column_stack([feat, partial / 4096])
    assert X.shape[1] == 59
    nt = len(trainmask)
    nv = len(valmask)
    exact, labsec = screen(exe, groups, fixed, sample, trainmask + valmask, True)
    exact = exact[:, 0]
    for T, u in zip(trainmask[:4], exact[:4], strict=False):
        assert score_extension(panel, T) == u
    scale = X[:nt].std(0)
    scale[scale < 1e-10] = 1.0
    mu = X[:nt].mean(0)
    X = (X - mu) / scale
    ymu = exact[:nt].mean()
    ys = exact[:nt].std()
    y = -(exact - ymu) / ys
    test = X[nt + nv :]
    ranks = {}
    runs = {}
    predictions = {}

    def add(key, pred):
        assert len(pred) == len(testmask) and np.isfinite(pred).all()
        ranks[key] = np.argsort(-pred, kind="stable")[:64]
        predictions[key] = np.asarray(pred)

    add("random", np.random.default_rng(SEED + 3).random(len(testmask)))
    add("geometry_near_parent", np.array([(T & ATTACHMENT).bit_count() for T in testmask], float))
    add("sampled_exact_geometry", -partial[nt + nv :].sum(1))
    add("ridge", Ridge(alpha=1).fit(X[:nt], y[:nt]).predict(test))
    add(
        "extra_trees",
        ExtraTreesRegressor(n_estimators=100, min_samples_leaf=3, random_state=SEED, n_jobs=2)
        .fit(X[:nt], y[:nt])
        .predict(test),
    )
    for seed in (261264, 261265):
        for mode in ("hybrid", "classical"):
            key = f"{mode}_{seed}"
            m, r = train(gtc, mode, seed, X[:nt], y[:nt], X[nt : nt + nv], y[nt:], work)
            start = time.perf_counter()
            with torch.no_grad():
                pred = np.concatenate(
                    [
                        m(torch.tensor(a, dtype=torch.float32)).numpy()
                        for a in np.array_split(test, 16)
                    ]
                )
            r["prediction_seconds"] = time.perf_counter() - start
            runs[key] = r
            add(key, pred)
            print("trained", key, r["best_epoch"], r["validation_mse"], flush=True)
    # Freeze ranking before test exact labels; full oracle replay afterwards for assessment only.
    frozen = {k: [int(i) for i in v] for k, v in ranks.items()}
    (work / "rank-order.json").write_text(json.dumps(frozen, indent=2))
    testtrue, refsec = screen(exe, groups, fixed, sample, testmask, True)
    testtrue = testtrue[:, 0].astype(int)
    reference = np.argsort(testtrue, kind="stable")
    results = {}
    for k, ids in ranks.items():
        best = sorted(ids, key=lambda i: (testtrue[i], testmask[i]))
        results[k] = {
            "evaluations": len(ids),
            "best_Z_units": int(testtrue[best[0]]),
            "top8_mean_Z_units": float(testtrue[best[:8]].mean()),
            "best_mask": str(testmask[best[0]]),
            "oracle_rank_of_best": int(np.where(reference == best[0])[0][0]) + 1,
            "ranked_test_indices": list(map(int, ids)),
            "best_two": [int(i) for i in best[:2]],
        }
        print(k, results[k]["best_Z_units"], results[k]["oracle_rank_of_best"], flush=True)
    ids = []
    for k, v in results.items():
        for i in v["best_two"]:
            if i not in ids:
                ids.append(i)
    for i in reference[:2]:
        if i not in ids:
            ids.append(int(i))
    assert len(ids) <= 20
    # Underlying exact helper caps each native batch at 16 candidates.
    certified = []
    ct = 0.0
    for j in range(0, len(ids), 8):
        new, elapsed = certs(base, [(testmask[i], int(testtrue[i])) for i in ids[j : j + 8]], work)
        certified += new
        ct += elapsed
    for v in certified:
        i = testmask.index(int(v["mask"]))
        v["proposed_by"] = [k for k, res in results.items() if i in res["best_two"]]
        v["reference_top_two"] = i in reference[:2]
    selected = min(certified, key=lambda x: Fraction(x["exact_upper"]))
    if selected["X_distance"] >= 7:
        selected["virtual"] = virtual(extension(base, int(selected["mask"])))
    # exact labels stored so every reported ranking and outcome can be replayed.
    np.savez_compressed(
        work / "qec-learned-panel.npz",
        trainmask=np.array(trainmask, np.uint64),
        valmask=np.array(valmask, np.uint64),
        testmask=np.array(testmask, np.uint64),
        trainval_labels=exact.astype(np.int64),
        test_labels=testtrue,
        feature_mean=mu,
        feature_scale=scale,
        sample=np.array(sample, np.int32),
        target_mean=ymu,
        target_scale=ys,
        **{f"pred_{k}": v for k, v in predictions.items()},
    )
    out.write_text(
        json.dumps(
            {
                "scope": "QEC-specific transfer of actual frozen 59-input learned proof-action ranker checkpoints and matched classical models; exact Z4 score surrogate only; disjoint generated masks, equal 64 full-Z queries per arm, common 4096 sampled groups, full reference scored only after ranking. Training labels are not included in per-panel query budget; no quantum hardware or general advantage claim.",
                "source_APEDP_head": SOURCE,
                "source_GTC_head": GTC,
                "selector": SELECTOR,
                "incumbent_mask": str(ATTACHMENT),
                "train": nt,
                "validation": nv,
                "test": len(testmask),
                "group_count": len(groups),
                "sample_count": len(sample),
                "partial_seconds_all": partsec,
                "train_full_Z_seconds": labsec,
                "test_reference_Z_seconds": refsec,
                "reference_best_Z_units": int(testtrue[reference[0]]),
                "reference_best_mask": str(testmask[reference[0]]),
                "training": runs,
                "results": results,
                "certification_seconds": ct,
                "certified": certified,
                "selected": selected,
                "T4_exact_lower": parent["exact_lower"],
                "T4_exact_upper": parent["exact_upper"],
                "frozen_T12_exact_lower": parent["frozen_T12_exact_lower"],
                "frozen_T12_exact_upper": parent["frozen_T12_exact_upper"],
                "strict_win_T4": Fraction(selected["exact_upper"])
                < Fraction(parent["exact_lower"]),
                "strict_win_T12": Fraction(selected["exact_upper"])
                < Fraction(parent["frozen_T12_exact_lower"]),
                "panel_sha256": sha(work / "qec-learned-panel.npz"),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "SELECTED",
        selected["mask"],
        selected["failure_lower"],
        selected["failure_upper"],
        selected["proposed_by"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gtc", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    main(a.gtc.resolve(), a.work, a.out)
