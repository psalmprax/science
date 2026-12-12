"""Experimental fixed-budget representation comparison on development rows.

Explicit train/validation partitions are caller supplied development data only.
No referee holdout access, automatic selection, or scientific verdict.
"""
from collections.abc import Iterable
from itertools import islice
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def compare_representations(
    train_x: ArrayLike, train_y: ArrayLike, validation_x: ArrayLike, validation_y: ArrayLike, *,
    near_duplicate_atol: float = 0.0,
    train_groups: Iterable[str] | None = None, validation_groups: Iterable[str] | None = None,
    train_times: ArrayLike | None = None, validation_times: ArrayLike | None = None,
    temporal_gap: float = 0.0,
) -> dict[str, Any]:
    """Compare equal-width linear bases: additive, product, sum-square.

    Each basis has four columns and uses the same rows and least-squares solver.
    The fixed basis vocabulary is a diagnostic, not autonomous invention.
    """
    def checked(x: ArrayLike, y: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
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
    if not np.isfinite(near_duplicate_atol) or near_duplicate_atol < 0:
        raise ValueError("invalid near-duplicate tolerance")
    if near_duplicate_atol:
        # Chunked comparison bounds temporary memory; tolerance is in input units.
        for start in range(0, len(x), 64):
            with np.errstate(over="ignore"):
                delta = np.abs(x[start:start+64, None, :] - v[None, :, :])
            if np.any(np.all(delta <= near_duplicate_atol, axis=2)):
                raise ValueError("near-duplicate development coordinates")
    if (train_groups is None) != (validation_groups is None):
        raise ValueError("both group partitions are required")
    if train_groups is not None and validation_groups is not None:
        tg = tuple(islice(train_groups, len(x) + 1))
        vg = tuple(islice(validation_groups, len(v) + 1))
        if (len(tg) != len(x) or len(vg) != len(v)
                or any(type(g) is not str or not 1 <= len(g) <= 256 for g in tg + vg)):
            raise ValueError("expected nonempty string group identifiers per row")
        if set(tg).intersection(vg):
            raise ValueError("development partitions share groups")
    if not np.isfinite(temporal_gap) or temporal_gap < 0:
        raise ValueError("invalid temporal gap")
    if (train_times is None) != (validation_times is None):
        raise ValueError("both temporal partitions are required")
    if train_times is None and temporal_gap:
        raise ValueError("temporal gap requires timestamps")
    if train_times is not None and validation_times is not None:
        tt, vt = np.asarray(train_times, dtype=float), np.asarray(validation_times, dtype=float)
        if (tt.shape != (len(x),) or vt.shape != (len(v),)
                or not np.isfinite(tt).all() or not np.isfinite(vt).all()):
            raise ValueError("expected finite timestamp per row")
        if not float(np.max(tt)) + temporal_gap < float(np.min(vt)):
            raise ValueError("development partitions violate temporal separation")
    def basis(rows: NDArray[np.float64], kind: str) -> NDArray[np.float64]:
        a, b = rows.T
        with np.errstate(over="ignore", invalid="ignore"):
            extra = {"ADDITIVE_SQUARE": lambda: a*a + b*b,
                     "PRODUCT": lambda: a*b,
                     "SUM_SQUARE": lambda: (a+b)**2}[kind]()
        return np.column_stack((np.ones(len(rows)), a, b, extra))

    def stable_rms(residual: NDArray[np.float64]) -> float:
        if not np.isfinite(residual).all():
            return float("inf")
        magnitude = float(np.max(np.abs(residual)))
        return (magnitude * float(np.sqrt(np.mean((residual / magnitude)**2)))
                if magnitude else 0.0)

    results: dict[str, dict[str, Any]] = {}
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
                train_rms = stable_rms((a / scale) @ coef - y)
                validation_rms = stable_rms((b / scale) @ coef - w)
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
            "near_duplicate_atol": float(near_duplicate_atol),
            "group_disjoint_checked": train_groups is not None,
            "temporal_disjoint_checked": train_times is not None,
            "temporal_gap": float(temporal_gap),
            "independence_verified": False,
            "selected": None, "promotion": None}
