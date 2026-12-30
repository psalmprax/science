"""Small civilian scientific-model benchmark with explicit theory assumptions.

No derivative estimate or constraint is claimed to be a universal law. The
positive-coefficient dissipative family is one candidate; held-out residuals
can reject it. Fits use separate training, validation and test samples.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import nnls


def features(x, v):
    return np.column_stack(
        [np.ones_like(x), x, v, x * x, x * v, v * v, x**3, x * x * v, x * v * v, v**3]
    )


def fit_model(x, v, y, validation, *, constrained=False, max_terms=4):
    X = features(x, v)
    vx, vv, vy = validation
    V = features(vx, vv)
    # Constrained family: -k*x-c*v-a*x^3-d*x^2*v-b*v^3,
    # nonnegative restoring/dissipation coefficients.
    allowed = (1, 2, 6, 7, 9) if constrained else tuple(range(X.shape[1]))
    best = None
    for k in range(1, min(max_terms, len(allowed)) + 1):
        for ids in combinations(allowed, k):
            A = X[:, ids]
            try:
                co = (
                    -nnls(-A, y, maxiter=300)[0]
                    if constrained
                    else np.linalg.lstsq(A, y, rcond=None)[0]
                )
            except (RuntimeError, np.linalg.LinAlgError):
                continue
            val = float(np.mean((V[:, ids] @ co - vy) ** 2))
            key = (val + 0.0015 * k, k, ids)
            if best is None or key < best[0]:
                best = (key, ids, co)
    if best is None:
        raise ValueError("no fit")
    _, ids, co = best
    w = np.zeros(X.shape[1])
    w[list(ids)] = co
    return w


def energy_power(x, v, w):
    """Residual d/dt of potential inferred from odd restoring terms."""
    return v * (features(x, v) @ w - w[1] * x - w[6] * x**3)


def validate_dissipative(w):
    w = np.asarray(w)
    return (
        w.shape == (10,)
        and np.all(np.isfinite(w))
        and np.all(w[[0, 3, 4, 5, 8]] == 0)
        and np.all(w[[1, 2, 6, 7, 9]] <= 0)
    )


def run(seed_count=32):
    results = []
    injected = []
    max_positive = 0
    good = 0
    for seed in range(seed_count):
        rng = np.random.default_rng(seed + 4813)
        k, c, a, d, b = (
            rng.uniform(0.8, 2),
            rng.uniform(0.06, 0.32),
            rng.uniform(0.10, 0.30),
            rng.uniform(0, 0.10),
            rng.uniform(0, 0.10),
        )

        def sample(n, scale, noise, rng=rng, k=k, c=c, a=a, d=d, b=b):
            x, v = rng.uniform(-scale, scale, (2, n))
            y = -(k * x + c * v + a * x**3 + d * x * x * v + b * v**3)
            return x, v, y + rng.normal(0, noise, n)

        x, v, y = sample(32, 1, 0.12)
        val = sample(64, 1, 0.12)
        tx, tv, ty = sample(400, 2.6, 0)
        X = features(x, v)
        V = features(tx, tv)
        dense = np.linalg.lstsq(X, y, rcond=None)[0]
        sparse = fit_model(x, v, y, val)
        constrained = fit_model(x, v, y, val, constrained=True)
        if not validate_dissipative(constrained):
            raise ValueError("theory constraint")
        row = {"seed": seed}
        for name, w in (("ols", dense), ("sparse", sparse), ("constrained", constrained)):
            row[name] = {
                "test_rmse": float(np.sqrt(np.mean((V @ w - ty) ** 2))),
                "positive_energy_fraction": float(np.mean(energy_power(tx, tv, w) > 1e-10)),
            }
        max_positive = max(max_positive, float(np.max(energy_power(tx, tv, constrained))))
        # Model-class falsification: unseen external constant forcing.
        fx, fv, fy = sample(128, 1, 0)
        fy = fy + 0.6
        threshold = max(
            0.05,
            3 * float(np.sqrt(np.mean((features(val[0], val[1]) @ constrained - val[2]) ** 2))),
        )
        residual = float(np.sqrt(np.mean((features(fx, fv) @ constrained - fy) ** 2)))
        injected.append(residual > threshold)
        # Exact algebraic sign plus numerical diagnostic, not sensor proof.
        good += row["constrained"]["positive_energy_fraction"] == 0
        results.append(row)
    summary = {}
    for name in ("ols", "sparse", "constrained"):
        summary[name] = {
            m: float(np.mean([r[name][m] for r in results]))
            for m in ("test_rmse", "positive_energy_fraction")
        }
    return {
        "scope": "synthetic_dissipative_oscillators",
        "seeds": seed_count,
        "test_points_per_seed": 400,
        "mean": summary,
        "constrained_sign_passes": good,
        "max_positive_power": max_positive,
        "out_of_family_forcing_rejected": sum(injected),
        "constrained_beats_sparse": sum(
            r["constrained"]["test_rmse"] < r["sparse"]["test_rmse"] for r in results
        ),
        "rows": results,
    }


def inverse_spectrum(seeds=32):
    """Known reference dictionary, noisy synthetic spectra; no atomic claim."""
    x = np.linspace(-3, 3, 200)
    centers = np.linspace(-2, 2, 12)
    A = np.exp(-(((x[:, None] - centers[None, :]) / 0.45) ** 2))
    result = []
    for seed in range(seeds):
        r = np.random.default_rng(seed + 21)
        w = np.zeros(len(centers))
        w[r.choice(len(w), 3, replace=False)] = r.uniform(0.4, 1.3, 3)
        y = A @ w + r.normal(0, 0.09, len(x))
        ls = np.linalg.lstsq(A, y, rcond=None)[0]
        nn = nnls(A, y)[0]
        result.append((np.linalg.norm(ls - w), np.linalg.norm(nn - w), int(np.sum(ls < 0))))
    return {
        "scope": "synthetic nonnegative inverse mixture",
        "seeds": seeds,
        "ols_mean_coefficient_error": float(np.mean([a for a, b, c in result])),
        "nnls_mean_coefficient_error": float(np.mean([b for a, b, c in result])),
        "nnls_wins": int(sum(b < a for a, b, c in result)),
        "negative_ols_coefficients": sum(c for a, b, c in result),
    }
