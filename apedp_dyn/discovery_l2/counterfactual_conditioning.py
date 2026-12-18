"""Experimental paired numerical diagnostic, not a discovery or promotion route.

Compare raw and column-scaled least squares on the same development design.
No external data access, evaluator truth, or automatic search redirection.
"""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

MAX_ROWS = 4096
MAX_COLUMNS = 64


def compare_conditioning(design: ArrayLike, target: ArrayLike) -> dict[str, Any]:
    """Measure paired in-sample numerical behavior; no generalization claim."""
    x = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float)
    if (x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.size
            or not 1 <= x.shape[1] <= MAX_COLUMNS
            or not x.shape[1] <= x.shape[0] <= MAX_ROWS):
        raise ValueError("invalid or oversized development design")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite development data")
    scale = np.max(np.abs(x), axis=0)
    scale[scale == 0] = 1.0
    z = x / scale

    def measure(matrix: NDArray[np.float64]) -> dict[str, Any]:
        try:
            coef, _, rank, singular = np.linalg.lstsq(matrix, y, rcond=None)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                residual = matrix @ coef - y
                if not np.isfinite(residual).all():
                    return {"status": "UNRESOLVED"}
                magnitude = float(np.max(np.abs(residual)))
                rms = (magnitude * float(np.sqrt(np.mean((residual / magnitude)**2)))
                       if magnitude else 0.0)
                condition = (float(singular[0] / singular[-1])
                             if singular[-1] > 0 else None)
            if not np.isfinite(rms):
                return {"status": "UNRESOLVED"}
            return {"status": "MEASURED", "rank": int(rank),
                    "residual_rms": rms,
                    "condition": condition if condition is not None
                    and np.isfinite(condition) else None}
        except (np.linalg.LinAlgError, FloatingPointError):
            return {"status": "UNRESOLVED"}

    return {"schema": "apedp.conditioning-diagnostic/v1",
            "scope": "DEVELOPMENT_IN_SAMPLE",
            "rows": x.shape[0], "columns": x.shape[1],
            "baseline": measure(x), "alternative": measure(z),
            "causal_claim": None, "promotion": None}
