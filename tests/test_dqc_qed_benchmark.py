"""Tests for the fresh-seed DQC trajectory discovery benchmark."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.benchmark_dqc_qed_001 import (
    ARMS,
    ClassicalFourierTrajectoryModel,
    _paired_system_comparison,
    _strict_success,
    build_task,
)


def test_dqc_benchmark_uses_six_families_and_representable_terms():
    assert len(ARMS) == 7
    library = set(build_task("harmonic", 0).library.names)
    from scripts.benchmark_dqc_qed_001 import FAMILIES

    assert len(FAMILIES) == 6
    for variants in FAMILIES.values():
        assert len(variants) == 3
        for equation in variants:
            assert {name for name, _ in equation} <= library


def test_fresh_task_generation_is_deterministic_and_development_only():
    one = build_task("duffing", 1, data_seed=20301306)
    two = build_task("duffing", 1, data_seed=20301306)
    np.testing.assert_array_equal(one.dev_states, two.dev_states)
    np.testing.assert_array_equal(one.dev_target, two.dev_target)
    np.testing.assert_array_equal(one.holdout_states, two.holdout_states)
    assert one.truth_names == ("x", "v", "x^3")
    assert one.dev_states.shape == (960, 2)
    assert one.holdout_states.shape == (240, 2)
    objective = one.objective()
    assert not hasattr(objective, "holdout_states")
    assert not hasattr(objective, "truth_support")
    assert not hasattr(objective, "truth_coefficients")


def test_fourier_trajectory_first_and_second_derivatives_are_analytic():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 3))
    y = np.sin(1.2 * X[:, 0] - 0.4 * X[:, 1] + 0.7 * X[:, 2])
    model = ClassicalFourierTrajectoryModel(feature_count=48, ridge=1e-7, seed=17).fit(X, y)
    probes = np.asarray([[-0.4, 0.2, 0.8], [0.1, -0.7, 0.3], [0.7, 0.4, -0.2]])
    first, second = model.predict_time_derivatives(probes)
    epsilon = 1e-4
    numeric_first = (
        model.predict(probes + np.asarray([epsilon, 0.0, 0.0]))
        - model.predict(probes - np.asarray([epsilon, 0.0, 0.0]))
    ) / (2 * epsilon)
    numeric_second = (
        model.predict(probes + [epsilon, 0.0, 0.0])
        - 2 * model.predict(probes)
        + model.predict(probes - [epsilon, 0.0, 0.0])
    ) / (epsilon**2)
    np.testing.assert_allclose(first, numeric_first, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(second, numeric_second, rtol=3e-3, atol=3e-3)


def test_strict_success_requires_all_five_referee_checks():
    passing = {
        "status": "VALID",
        "recovered": True,
        "checks": [{"passed": True} for _ in range(5)],
    }
    incomplete = {**passing, "checks": [{"passed": True} for _ in range(4)]}
    one_failure = {**passing, "checks": [{"passed": True} for _ in range(4)] + [{"passed": False}]}
    wrong_support = {**passing, "recovered": False}
    assert _strict_success(passing)
    assert not _strict_success(incomplete)
    assert not _strict_success(one_failure)
    assert not _strict_success(wrong_support)


def test_paired_statistics_use_generated_system_as_unit():
    rows = []
    for arm, value in (("dqc_trajectory", True), ("random_restart", False)):
        for seed in (11, 29, 47, 61):
            rows.append(
                {"task_id": "system-A", "arm": arm, "strict_success": value}
            )
    comparison = _paired_system_comparison(rows, "random_restart")
    assert comparison["paired_systems"] == 1
    assert comparison["dqc_system_wins"] == 1
    assert comparison["discordant_systems"] == 1
    assert comparison["one_sided_exact_p"] == pytest.approx(0.5)
