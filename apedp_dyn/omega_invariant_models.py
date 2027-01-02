"""Small civilian scientific-model benchmark with explicit theory assumptions.

No derivative estimate or constraint is claimed to be a universal law. The
positive-coefficient dissipative family is one candidate; held-out residuals
can reject it. Fits use separate training, validation and test samples.
"""

from itertools import combinations
from typing import Literal, TypeAlias, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import nnls

FloatArray: TypeAlias = NDArray[np.float64]
Sample: TypeAlias = tuple[FloatArray, FloatArray, FloatArray]
ModelName: TypeAlias = Literal["ols", "sparse", "constrained"]
Metrics: TypeAlias = dict[str, float]


class ModelRow(TypedDict):
    seed: int
    ols: Metrics
    sparse: Metrics
    constrained: Metrics


def features(x: FloatArray, v: FloatArray) -> FloatArray:
    return cast(FloatArray, np.column_stack(
        [np.ones_like(x), x, v, x * x, x * v, v * v, x**3, x * x * v, x * v * v, v**3]
    ))


def fit_model(x: FloatArray, v: FloatArray, y: FloatArray, validation: Sample, *, constrained: bool = False, max_terms: int = 4) -> FloatArray:
    X = features(x, v)
    vx, vv, vy = validation
    V = features(vx, vv)
    # Constrained family: -k*x-c*v-a*x^3-d*x^2*v-b*v^3,
    # nonnegative restoring/dissipation coefficients.
    allowed = (1, 2, 6, 7, 9) if constrained else tuple(range(X.shape[1]))
    best: tuple[tuple[float, int, tuple[int, ...]], tuple[int, ...], FloatArray] | None = None
    for k in range(1, min(max_terms, len(allowed)) + 1):
        for ids in combinations(allowed, k):
            A = X[:, ids]
            try:
                # These solvers return floating coefficient arrays for the
                # declared floating design and target.
                co = cast(FloatArray, (
                    -nnls(-A, y, maxiter=300)[0]
                    if constrained
                    else np.linalg.lstsq(A, y, rcond=None)[0]
                ))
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


def energy_power(x: FloatArray, v: FloatArray, w: FloatArray) -> FloatArray:
    """Residual d/dt of potential inferred from odd restoring terms."""
    return cast(FloatArray, v * (features(x, v) @ w - w[1] * x - w[6] * x**3))


def validate_dissipative(w: ArrayLike) -> bool:
    values = np.asarray(w)
    return bool(
        values.shape == (10,)
        and np.all(np.isfinite(values))
        and np.all(values[[0, 3, 4, 5, 8]] == 0)
        and np.all(values[[1, 2, 6, 7, 9]] <= 0)
    )


def run(seed_count: int = 32) -> dict[str, object]:
    results: list[ModelRow] = []
    injected: list[bool] = []
    max_positive: float = 0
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

        def sample(n: int, scale: float, noise: float, rng: np.random.Generator = rng, k: float = k, c: float = c, a: float = a, d: float = d, b: float = b) -> Sample:
            x, v = rng.uniform(-scale, scale, (2, n))
            y = -(k * x + c * v + a * x**3 + d * x * x * v + b * v**3)
            return cast(FloatArray, x), cast(FloatArray, v), cast(FloatArray, y + rng.normal(0, noise, n))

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
        def metrics(w: FloatArray, V: FloatArray = V, ty: FloatArray = ty, tx: FloatArray = tx, tv: FloatArray = tv) -> Metrics:
            return {
                "test_rmse": float(np.sqrt(np.mean((V @ w - ty) ** 2))),
                "positive_energy_fraction": float(np.mean(energy_power(tx, tv, w) > 1e-10)),
            }
        row: ModelRow = {"seed": seed, "ols": metrics(dense), "sparse": metrics(sparse), "constrained": metrics(constrained)}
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
    summary: dict[str, Metrics] = {}
    names: tuple[ModelName, ...] = ("ols", "sparse", "constrained")
    for name in names:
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


def inverse_spectrum(seeds: int = 32) -> dict[str, object]:
    """Known reference dictionary, noisy synthetic spectra; no atomic claim."""
    x = np.linspace(-3, 3, 200)
    centers = np.linspace(-2, 2, 12)
    A = np.exp(-(((x[:, None] - centers[None, :]) / 0.45) ** 2))
    result: list[tuple[float, float, int]] = []
    for seed in range(seeds):
        r = np.random.default_rng(seed + 21)
        w = np.zeros(len(centers))
        w[r.choice(len(w), 3, replace=False)] = r.uniform(0.4, 1.3, 3)
        y = A @ w + r.normal(0, 0.09, len(x))
        ls = np.linalg.lstsq(A, y, rcond=None)[0]
        nn = nnls(A, y)[0]
        result.append((float(np.linalg.norm(ls - w)), float(np.linalg.norm(nn - w)), int(np.sum(ls < 0))))
    return {
        "scope": "synthetic nonnegative inverse mixture",
        "seeds": seeds,
        "ols_mean_coefficient_error": float(np.mean([a for a, b, c in result])),
        "nnls_mean_coefficient_error": float(np.mean([b for a, b, c in result])),
        "nnls_wins": int(sum(b < a for a, b, c in result)),
        "negative_ols_coefficients": sum(c for a, b, c in result),
    }
