"""Audit-only tests of experiment ranking, worker integrity and native parity."""

import itertools
import multiprocessing
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from apedp_dyn.lab.design import rank_design


def _reference(x, cost):
    pairs = itertools.combinations(x.T, 2)
    return np.mean([(a - b) ** 2 for a, b in pairs], axis=0) / cost


def test_cost_changes_preference_and_agreement_is_uninformative():
    forecasts = [[0, 3], [0, 4], [3, 3]]
    np.testing.assert_allclose(rank_design(forecasts, [1, 4, 1]), [9, 4, 0])
    assert rank_design(np.empty((0, 2)), []).shape == (0,)


def test_large_common_offsets_and_representable_extreme_cost_ratios():
    x = [[2.0**53, 2.0**53 + 2], [0, 1e-200], [0, 1e200]]
    scores = rank_design(x, [1, 1e-200, 1e200])
    np.testing.assert_allclose(scores, [4, 1e-200, 1e200], atol=0)


@pytest.mark.parametrize("workers", [1, 2, 5, 20])
def test_matches_explicit_pairs_on_strided_input(workers):
    rng = np.random.default_rng(59)
    x = rng.normal(size=(11, 16))[:, ::2]
    cost = rng.uniform(1, 2, len(x))[::-1]
    x.flags.writeable = cost.flags.writeable = False
    expected = _reference(x, cost)
    actual = rank_design(x, cost, workers=workers)
    np.testing.assert_allclose(actual, expected, rtol=x.shape[1] * np.finfo(float).eps)
    np.testing.assert_array_equal(actual, rank_design(x, cost))


@pytest.mark.parametrize(
    "x, cost",
    [
        ([[1]], [1]),
        ([1, 2], [1]),
        ([[0, 1]], []),
        ([[0, 1]], [[1]]),
        ([[1, np.nan]], [1]),
        ([[np.inf, 1]], [1]),
        ([[1, 3j]], [1]),
        ([[1, 3]], [0]),
        ([[1, 3]], [-1]),
        ([[1, 3]], [np.inf]),
        ([[1, 3]], [np.nan]),
        (np.ma.array([[1, 2]], mask=[[False, True]]), [1]),
        ([[2**53, 2**53 + 1]], [1]),
        ([[1e300, -1e300]], [1]),
        ([[0, 1e-300]], [1]),
    ],
)
def test_invalid_or_unrepresentable_values_cannot_rank(x, cost):
    with pytest.raises(ValueError):
        rank_design(x, cost)


@pytest.mark.parametrize(
    "options", [{"workers": 0}, {"workers": False}, {"workers": 2.5}, {"backend": "other"}]
)
def test_invalid_settings_are_explicit(options):
    with pytest.raises(ValueError):
        rank_design([[0, 1]], [1], **options)


def test_process_executor_and_caller_ownership():
    x = np.arange(30, dtype=float).reshape(10, 3) ** 2
    costs = np.arange(1, 11)
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as executor:
        scores = rank_design(x, costs, workers=3, executor=executor)
        assert executor.submit(abs, -4).result() == 4
    np.testing.assert_allclose(scores, _reference(x, costs))


@pytest.mark.parametrize(
    "fault", [None, "duplicate", "absent", "index", "shape", "nan", "negative", "masked"]
)
def test_reassembly_checks_all_partitions(fault):
    class Remote:
        def map(self, fn, tasks):
            parts = [fn(task) for task in tasks]
            if fault == "duplicate":
                parts.append(parts[0])
            elif fault == "absent":
                parts.pop()
            elif fault == "index":
                parts[0] = (-1, parts[0][1])
            elif fault == "shape":
                parts[0] = (0, np.zeros(3))
            elif fault == "masked":
                parts[0] = (0, np.ma.masked_all(2))
            elif fault in ("nan", "negative"):
                parts[0][1][0] = np.nan if fault == "nan" else -1
            return reversed(parts)

    x = np.array([[0, 2], [0, 3], [0, 5]])
    cost = np.ones(3)
    if fault:
        with pytest.raises(ValueError):
            rank_design(x, cost, workers=2, executor=Remote())
    else:
        np.testing.assert_allclose(rank_design(x, cost, workers=2, executor=Remote()), [4, 9, 25])


def test_native_requires_explicit_path(monkeypatch):
    monkeypatch.delenv("APEDP_LAB_DESIGN_LIB", raising=False)
    with pytest.raises(ValueError, match="APEDP_LAB_DESIGN_LIB"):
        rank_design([[0, 1]], [1], backend="rust")


def test_native_kernel_parity(tmp_path, monkeypatch):
    compiler = shutil.which("rustc")
    if not compiler:
        pytest.skip("optional Rust toolchain missing")
    source = Path(__file__).resolve().parents[1] / "rust/lab-design/lib.rs"
    library = tmp_path / "liblab_design.so"
    subprocess.run(
        [compiler, "--edition=2021", "-O", "--crate-type=cdylib", str(source), "-o", str(library)],
        check=True,
    )
    monkeypatch.setenv("APEDP_LAB_DESIGN_LIB", str(library))
    _assert_rust_matches_numpy()


def test_workspace_built_kernel_parity():
    """The library `cargo build --release --locked -p lab-design` makes gives NumPy's scores.

    CI builds it with the repository's pinned toolchain and lockfile and sets
    APEDP_LAB_DESIGN_LIB to it (decision D-52). Elsewhere the test has nothing to check.
    """
    library = os.environ.get("APEDP_LAB_DESIGN_LIB", "")
    if not library:
        pytest.skip("APEDP_LAB_DESIGN_LIB is not set; CI sets it after building the kernel")
    assert Path(library).is_file(), library
    _assert_rust_matches_numpy()


def _assert_rust_matches_numpy() -> None:
    rng = np.random.default_rng(503)
    for rivals in (2, 3, 32, 127):
        x = rng.normal(size=(47, rivals)) + 1e12
        costs = rng.uniform(1, 3, len(x))
        expected = rank_design(x, costs)
        scores = rank_design(x, costs, backend="rust")
        np.testing.assert_allclose(scores, expected, rtol=rivals * np.finfo(float).eps)
        np.testing.assert_array_equal(scores, rank_design(x, costs, backend="rust", workers=4))
