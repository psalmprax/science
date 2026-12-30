"""Fresh search with exact low-X geometric features and joint certificate proxy."""

from collections import Counter

from qec64_parity_next910 import coeff
from qec_hybrid_discovery import ATTACHMENT as ATTACHMENT
from qec_hybrid_discovery import GTC as GTC
from qec_hybrid_discovery import PAR as PAR
from qec_hybrid_discovery import PX as PX
from qec_hybrid_discovery import SEED as SEED
from qec_hybrid_discovery import SELECTOR as SELECTOR
from qec_hybrid_discovery import SOURCE as SOURCE
from qec_hybrid_discovery import D as D
from qec_hybrid_discovery import ExtraTreesRegressor as ExtraTreesRegressor
from qec_hybrid_discovery import F as F
from qec_hybrid_discovery import Fraction as Fraction
from qec_hybrid_discovery import Path as Path
from qec_hybrid_discovery import Ridge as Ridge
from qec_hybrid_discovery import add_x_check as add_x_check
from qec_hybrid_discovery import argparse as argparse
from qec_hybrid_discovery import certs as certs
from qec_hybrid_discovery import compile_cpp as compile_cpp
from qec_hybrid_discovery import compress as compress
from qec_hybrid_discovery import extension as extension
from qec_hybrid_discovery import geometry as geometry
from qec_hybrid_discovery import json as json
from qec_hybrid_discovery import make_family as make_family
from qec_hybrid_discovery import np as np
from qec_hybrid_discovery import os as os
from qec_hybrid_discovery import random as random
from qec_hybrid_discovery import screen as screen
from qec_hybrid_discovery import screen_panel as screen_panel
from qec_hybrid_discovery import sha as sha
from qec_hybrid_discovery import subprocess as subprocess
from qec_hybrid_discovery import time as time
from qec_hybrid_discovery import torch as torch
from qec_hybrid_discovery import virtual as virtual


def low_x(exe, words, masks):
    inp = (
        f"{len(words)} {len(masks)}\n"
        + " ".join(map(str, words))
        + "\n"
        + " ".join(map(str, masks))
        + "\n"
    )
    start = time.perf_counter()
    raw = subprocess.check_output(
        [str(exe)], input=inp, text=True, env={**os.environ, "OMP_NUM_THREADS": "8"}
    )
    rows = [list(map(int, l.split())) for l in raw.splitlines()]
    assert [r[0] for r in rows] == masks
    return np.array([r[1:] for r in rows], np.int64), time.perf_counter() - start


def proxy(counts):
    # Nonnegative contribution to the conservative X pair-union certificate,
    # expressed in units of one weight4 Z pattern. Not actual failure risk.
    one = Fraction(9999**60, 10000**64)
    factors = np.array(
        [
            float(
                sum(Fraction(coeff(d, w)) * PX**w * (1 - PX) ** (64 - w) for w in range(1, 8)) / one
            )
            for d in range(7, 11)
        ]
    )
    return counts[:, 7:11] @ factors


def fit(gtc, mode, seed, X, y, Xv, yv, prior, work):
    import stem_cost_ranker as ranker

    torch.manual_seed(seed)
    m = ranker.Model(mode, 59)
    src = prior / f"qec-{mode}-{seed}.npz"
    with np.load(src) as w:
        m.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files})
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    xv = torch.tensor(Xv, dtype=torch.float32)
    yv = torch.tensor(yv, dtype=torch.float32)
    rng = torch.Generator().manual_seed(seed + 17)
    best = float("inf")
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
    path = work / f"qec-joint-{mode}-{seed}.npz"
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


def newpool(seed, n, seen, parent):
    rng = random.Random(seed)
    out = []
    C = [q for q in range(63) if parent >> q & 1]
    while len(out) < n:
        w = rng.choice((5, 6))
        count = rng.choice((3, 4, 5)) if len(out) % 2 == 0 else 0
        retained = rng.sample(C, min(count, w))
        sites = retained + rng.sample(
            [q for q in range(63) if q not in retained], w - len(retained)
        )
        T = sum(1 << q for q in sites)
        if T not in seen:
            seen.add(T)
            out.append(T)
    return out


def main2(gtc, prior, work, out):
    import sys

    sys.path.insert(0, str(gtc / "benchmarks"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    work.mkdir(parents=True, exist_ok=True)
    old = json.loads((D / "qec-hybrid-discovery.json").read_text())
    parent = int(old["selected"]["mask"])
    with np.load(prior / "qec-learned-panel.npz") as p:
        trainmask = list(map(int, p["trainmask"]))
        valmask = list(map(int, p["valmask"]))
        oldtest = list(map(int, p["testmask"]))
        sample = list(map(int, p["sample"]))
        exact = p["trainval_labels"].astype(float)
    seen = set(trainmask + valmask + oldtest + [ATTACHMENT, parent])
    testmask = newpool(SEED + 11, 4096, seen, parent)
    base = add_x_check(make_family(PAR), SELECTOR)
    panel = screen_panel(base)
    fixed, g, _stats = compress(panel)
    groups = sorted(g.items())
    exe = compile_cpp(D, work)
    pool = trainmask + valmask + testmask
    partial, partsec = screen(exe, groups, fixed, sample, pool, False)
    # Rebuild exact active low-word list, unless the verified initial run produced it.
    wordpath = prior / "xwords.txt"
    if not wordpath.is_file():
        xl = work / "xlow"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-std=c++17",
                str(D / "qec_hybrid_x_low.cpp"),
                "-o",
                str(xl),
            ],
            check=True,
        )
        with wordpath.open("w") as f:
            subprocess.run(
                [str(xl)],
                input=" ".join(map(str, base[0] + base[2])) + "\n",
                text=True,
                stdout=f,
                check=True,
                env={**os.environ, "OMP_NUM_THREADS": "8"},
            )
    wordlines = list(map(int, wordpath.read_text().split()))
    words = wordlines[1:]
    assert wordlines[0] == len(words) == 301770
    assert Counter(w.bit_count() for w in words) == {12: 24570, 14: 277200}
    xs = work / "xscreen"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=c++17",
            str(D / "qec_hybrid_x_screen.cpp"),
            "-o",
            str(xs),
        ],
        check=True,
    )
    xc, xsec = low_x(xs, words, pool)
    xp = proxy(xc)
    feat = np.array([geometry(T)[:-4] for T in pool])
    assert feat.shape[1] == 47
    X = np.column_stack([feat, partial / 4096, np.log1p(xc[:, 7:11])])
    assert X.shape[1] == 59
    nt = len(trainmask)
    nv = len(valmask)
    n = nt + nv
    yraw = exact + xp[:n]
    mu = X[:nt].mean(0)
    sd = X[:nt].std(0)
    sd[sd < 1e-10] = 1.0
    X = (X - mu) / sd
    ymu = yraw[:nt].mean()
    ys = yraw[:nt].std()
    y = -(yraw - ymu) / ys
    test = X[n:]
    ranks = {}
    predictions = {}
    runs = {}

    def add(k, pred):
        assert len(pred) == len(testmask) and np.isfinite(pred).all()
        predictions[k] = np.asarray(pred)
        ranks[k] = np.argsort(-pred, kind="stable")[:64]

    add("random", np.random.default_rng(SEED + 12).random(len(testmask)))
    add("geometry_near_parent", np.array([(T & parent).bit_count() for T in testmask], float))
    add("sampled_joint_geometry", -(partial[n:].sum(1) * len(groups) / len(sample) + xp[n:]))
    add("ridge", Ridge(alpha=1).fit(X[:nt], y[:nt]).predict(test))
    add(
        "extra_trees",
        ExtraTreesRegressor(n_estimators=100, min_samples_leaf=3, random_state=SEED, n_jobs=2)
        .fit(X[:nt], y[:nt])
        .predict(test),
    )
    for seed in (261264, 261265):
        for mode in ("hybrid", "classical"):
            k = f"{mode}_{seed}"
            m, r = fit(gtc, mode, seed, X[:nt], y[:nt], X[nt:n], y[nt:], prior, work)
            start = time.perf_counter()
            with torch.no_grad():
                p = np.concatenate(
                    [
                        m(torch.tensor(a, dtype=torch.float32)).numpy()
                        for a in np.array_split(test, 16)
                    ]
                )
            r["prediction_seconds"] = time.perf_counter() - start
            runs[k] = r
            add(k, p)
            print("joint trained", k, r["best_epoch"], r["validation_mse"], flush=True)
    (work / "rank-order.json").write_text(
        json.dumps({k: list(map(int, v)) for k, v in ranks.items()})
    )
    true, refsec = screen(exe, groups, fixed, sample, testmask, True)
    true = true[:, 0].astype(int)
    joint = true + xp[n:]
    ref = np.argsort(joint, kind="stable")
    results = {}
    for k, ids in ranks.items():
        best = sorted(ids, key=lambda i: (joint[i], testmask[i]))
        results[k] = {
            "evaluations": len(ids),
            "best_proxy": float(joint[best[0]]),
            "best_Z_units": int(true[best[0]]),
            "best_mask": str(testmask[best[0]]),
            "oracle_rank_of_best": int(np.where(ref == best[0])[0][0]) + 1,
            "ranked_test_indices": list(map(int, ids)),
            "best_two": list(map(int, best[:2])),
        }
        print(k, results[k]["best_proxy"], results[k]["oracle_rank_of_best"], flush=True)
    ids = []
    for v in results.values():
        for i in v["best_two"]:
            if i not in ids:
                ids.append(i)
    for i in ref[:4]:
        if i not in ids:
            ids.append(int(i))
    certified = []
    ct = 0.0
    for j in range(0, len(ids), 8):
        new, elapsed = certs(base, [(testmask[i], int(true[i])) for i in ids[j : j + 8]], work)
        certified += new
        ct += elapsed
    for v in certified:
        i = testmask.index(int(v["mask"]))
        v["proposed_by"] = [k for k, res in results.items() if i in res["best_two"]]
        v["reference_top_four"] = i in ref[:4]
        assert v["X_logical_weights_0_through_14"][:11] == xc[n + i].tolist()
    best = min(certified, key=lambda x: Fraction(x["exact_upper"]))
    if best["X_distance"] >= 7:
        best["virtual"] = virtual(extension(base, int(best["mask"])))
    best_hybrid = min(
        (v for v in certified if any(k.startswith("hybrid") for k in v["proposed_by"])),
        key=lambda x: Fraction(x["exact_upper"]),
    )
    if best_hybrid["X_distance"] >= 7:
        best_hybrid["virtual"] = virtual(extension(base, int(best_hybrid["mask"])))
    p = work / "qec-joint-panel.npz"
    np.savez_compressed(
        p,
        trainmask=np.array(trainmask, np.uint64),
        valmask=np.array(valmask, np.uint64),
        testmask=np.array(testmask, np.uint64),
        trainval_labels=exact.astype(np.int64),
        test_labels=true,
        low_x=xc,
        partial=partial.astype(np.int64),
        sample=np.array(sample, np.int32),
        feature_mean=mu,
        feature_scale=sd,
        target_mean=ymu,
        target_scale=ys,
        **{f"pred_{k}": v for k, v in predictions.items()},
    )
    out.write_text(
        json.dumps(
            {
                "scope": "Fresh disjoint T5/T6 panel; transfer QEC-tuned hybrid/classical rankers to joint partial certificate prediction. Exact active weight12/14 words yield all physical nontrivial X logical counts d<=10 for T5/T6. Proxy adds exact truncated Z loss and nonnegative low-X contribution to conservative certificate; not true logical risk or full upper bound. Same exact-Z query budgets; common exact X feature cost and training overhead separately reported.",
                "source_APEDP_head": SOURCE,
                "source_GTC_head": GTC,
                "prior_receipt_sha256": sha(D / "qec-hybrid-discovery.json"),
                "parent_mask": str(parent),
                "train": nt,
                "validation": nv,
                "test": len(testmask),
                "new_test_mask_overlap_with_previous": len(set(testmask) & set(oldtest)),
                "active_word_counts": {"12": 24570, "14": 277200},
                "active_words_sha256": sha(wordpath),
                "low_X_screen_seconds": xsec,
                "partial_Z_seconds": partsec,
                "reference_Z_seconds": refsec,
                "reference_best_proxy": float(joint[ref[0]]),
                "reference_best_mask": str(testmask[ref[0]]),
                "results": results,
                "training": runs,
                "certified": certified,
                "certification_seconds": ct,
                "selected": best,
                "best_hybrid": best_hybrid,
                "strict_win_T4": Fraction(best["exact_upper"]) < Fraction(old["T4_exact_lower"]),
                "strict_win_T12": Fraction(best["exact_upper"])
                < Fraction(old["frozen_T12_exact_lower"]),
                "panel_sha256": sha(p),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "JOINT SELECTED",
        best["mask"],
        best["failure_lower"],
        best["failure_upper"],
        best["proposed_by"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gtc", required=True, type=Path)
    p.add_argument("--prior", required=True, type=Path)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    main2(a.gtc.resolve(), a.prior.resolve(), a.work.resolve(), a.out)
