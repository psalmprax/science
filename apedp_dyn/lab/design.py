"""Cost-aware experiment design from rival forecasts.

Status: experimental

The optional native backend requires an explicit build. On Linux, run
`rustc --edition=2021 -O --crate-type=cdylib rust/lab-design/lib.rs -o /tmp/liblab_design.so`
and set APEDP_LAB_DESIGN_LIB to the absolute path of that trusted library on
each worker. This module never compiles code or starts an external service.
"""

from __future__ import annotations

import ctypes
import os
from concurrent.futures import Executor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

_Array: TypeAlias = NDArray[np.float64]


def _values(raw: ArrayLike, name: str) -> _Array:
    if np.ma.is_masked(raw):
        raise ValueError(f"{name} cannot contain masked observations")
    values = np.asarray(raw)
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numeric values")
    result = np.require(values, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")
    if values.dtype.kind in "iu" and values.itemsize == 8:
        with np.errstate(invalid="ignore"):
            if not np.array_equal(result.astype(values.dtype), values):
                raise ValueError(f"{name} contains integers that lose precision in float64")
    return result


@lru_cache
def _kernel(path: str) -> Any:
    if not Path(path).is_absolute():
        raise ValueError("set APEDP_LAB_DESIGN_LIB to the absolute path of the compiled library")
    fn = ctypes.CDLL(path).lab_disagreement_v1
    matrix: Any = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    vector: Any = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [matrix, vector, ctypes.c_size_t, ctypes.c_size_t, vector]
    fn.restype = ctypes.c_int
    return fn


def _score(task: tuple[int, _Array, _Array, str]) -> tuple[int, _Array]:
    index, x, cost, backend = task
    rows, rivals = x.shape
    if backend == "rust":
        kernel = _kernel(os.environ.get("APEDP_LAB_DESIGN_LIB", ""))
        scores = np.empty(rows, dtype=np.float64)
        if kernel(x, cost, rows, rivals, scores):
            raise ValueError("invalid native design inputs")
    else:
        # Mean squared pairwise difference is twice the unbiased row variance.
        # Shift before centering to preserve small differences at large offsets.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            shifted = x - x[:, :1]
            shifted -= shifted.mean(axis=1, keepdims=True)
            shifted *= (np.sqrt(2.0 / (rivals - 1)) / np.sqrt(cost))[:, None]
            scores = np.einsum("ij,ij->i", shifted, shifted)
    return index, scores


def rank_design(
    predictions: ArrayLike,
    costs: ArrayLike,
    *,
    workers: int = 1,
    backend: str = "numpy",
    executor: Executor | None = None,
) -> _Array:
    """Score each pool row by mean squared pairwise disagreement per unit cost.

    Columns are rival predictions. Higher scores indicate more disagreement.
    Work is linear in the number of predictions. Set workers to split rows
    across local threads or a caller-owned executor with a compatible map().
    Distributed workers need the same package and backend installed.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if backend not in ("numpy", "rust"):
        raise ValueError("backend must be numpy or rust")
    x = _values(predictions, "predictions")
    cost = _values(costs, "costs")
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("predictions must have one row per experiment and at least two rivals")
    if cost.shape != (len(x),) or (cost <= 0).any():
        raise ValueError("provide one positive cost per row")
    if not len(x):
        return np.empty(0, dtype=np.float64)

    count = min(len(x), workers)
    sections = np.array_split(x, count)
    prices = np.array_split(cost, count)
    tasks = [(i, sections[i], prices[i], backend) for i in range(count)]
    if executor is not None:
        results = executor.map(_score, tasks)
    elif count == 1:
        results = map(_score, tasks)
    else:
        with ThreadPoolExecutor(max_workers=count) as pool:
            results = pool.map(_score, tasks)

    parts: dict[int, _Array] = {}
    for index, scores in results:
        if type(index) is not int or index not in range(count) or index in parts:
            raise ValueError("invalid or duplicate design partition")
        if (
            not isinstance(scores, np.ndarray)
            or scores.dtype != np.float64
            or scores.shape != prices[index].shape
        ):
            raise ValueError("invalid design partition shape or dtype")
        if np.ma.is_masked(scores) or not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("invalid or unrepresentable design score")
        if (scores == 0).any():
            zeros = sections[index][scores == 0]
            if (zeros != zeros[:, :1]).any():
                raise ValueError("nonzero design score underflowed")
        parts[index] = scores
    if len(parts) != count:
        raise ValueError("missing design partition")
    return parts[0] if count == 1 else np.concatenate([parts[i] for i in range(count)])
