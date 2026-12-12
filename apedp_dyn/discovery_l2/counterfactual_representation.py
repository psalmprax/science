"""Experimental fixed-budget representation comparison on development rows.

Explicit train/validation partitions are caller supplied development data only.
No referee holdout access, automatic selection, or scientific verdict.
"""
import numpy as np


def compare_representations(train_x, train_y, validation_x, validation_y):
    """Compare equal-width linear bases: additive, product, sum-square.

    Each basis has four columns and uses the same rows and least-squares solver.
    The fixed basis vocabulary is a diagnostic, not autonomous invention.
    """
    def checked(x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if (x.ndim != 2 or x.shape[1] != 2 or y.shape != (len(x),)
                or not 4 <= len(x) <= 4096
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("expected finite two-input development partition")
        return x, y

    x, y = checked(train_x, train_y)
    v, w = checked(validation_x, validation_y)
    # Exact repeated input coordinates are not independent validation evidence.
    if set(map(tuple, x)).intersection(map(tuple, v)):
        raise ValueError("development partitions share input coordinates")
    def basis(rows, kind):
        a, b = rows.T
        with np.errstate(over="ignore", invalid="ignore"):
            extra = {"ADDITIVE_SQUARE": lambda: a*a + b*b,
                     "PRODUCT": lambda: a*b,
                     "SUM_SQUARE": lambda: (a+b)**2}[kind]()
        return np.column_stack((np.ones(len(rows)), a, b, extra))

    results = {}
    for kind in ("ADDITIVE_SQUARE", "PRODUCT", "SUM_SQUARE"):
        a, b = basis(x, kind), basis(v, kind)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            results[kind] = {"status": "UNRESOLVED"}
            continue
        scale = np.max(np.abs(a), axis=0)
        scale[scale == 0] = 1
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                coef, _, rank, _ = np.linalg.lstsq(a / scale, y, rcond=None)
                train_rms = float(np.linalg.norm((a / scale) @ coef - y) / np.sqrt(len(y)))
                validation_rms = float(np.linalg.norm((b / scale) @ coef - w) / np.sqrt(len(w)))
            if not np.isfinite([train_rms, validation_rms]).all():
                results[kind] = {"status": "UNRESOLVED"}
                continue
            results[kind] = {"status": "MEASURED", "rank": int(rank),
                             "train_rms": train_rms, "validation_rms": validation_rms}
        except (np.linalg.LinAlgError, FloatingPointError):
            results[kind] = {"status": "UNRESOLVED"}
    return {"schema": "apedp.representation-diagnostic/v1",
            "scope": "CALLER_SUPPLIED_DEVELOPMENT_PARTITIONS",
            "train_rows": len(x), "validation_rows": len(v),
            "basis_width": 4, "results": results,
            "partition_check": "EXACT_INPUT_DISJOINT",
            "independence_verified": False,
            "selected": None, "promotion": None}
