"""Regression checks for the held-out active-design ODE experiment."""
from __future__ import annotations

from scripts.benchmark_ode_active_design_blind import run_benchmark


def test_active_design_benchmark_is_reproducible_and_support_bounded():
    first = run_benchmark(seed=20261205, n_systems=12, replicates=20)
    second = run_benchmark(seed=20261205, n_systems=12, replicates=20)
    assert first == second
    for result in first["results"].values():
        assert result["max_active_support_distance"] <= 0.75 + 1e-12
        assert result["trials"] == 240
        assert 0.0 <= result["active_accuracy"] <= 1.0
        assert 0.0 <= result["random_accuracy"] <= 1.0


def test_active_design_improves_identification_on_fixed_regression_fixture():
    result = run_benchmark(seed=20261205, n_systems=12, replicates=20)
    primary = result["results"]["noise_0.01"]
    assert primary["active_accuracy"] > primary["random_accuracy"]
    assert primary["active_accuracy"] >= primary["baseline_accuracy"]
