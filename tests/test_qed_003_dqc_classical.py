"""Frozen-protocol tests for QED-003's data and paired system-level comparisons."""
from __future__ import annotations

import numpy as np

from scripts.benchmark_qed_003_dqc_classical import (
    DQC_PARAMS,
    RFF_PARAMS,
    DATA_SEED_BASE,
    FAMILIES,
    _comparison,
    _holm,
    build_task,
)


def test_qed003_uses_new_family_coefficients_seed_family_and_initial_conditions():
    task = build_task("duffing", 1)
    assert task.name == "qed-003/duffing/case-2"
    assert task.seed == DATA_SEED_BASE + 101
    assert task.seed != 20261205 + 101
    assert task.truth_names == ("x", "v", "x^3")
    assert task.dev_states.shape == (4 * 240, 2)
    assert task.holdout_states.shape == (240, 2)
    assert np.all(np.isfinite(task.dev_states))
    assert np.all(np.isfinite(task.dev_target))
    assert np.all(np.isfinite(task.holdout_states))
    objective = task.objective()
    assert objective.design.shape[0] == 960
    assert not hasattr(objective, "holdout_states")
    assert not hasattr(objective, "truth_support")


def test_all_qed003_family_terms_exist_in_the_frozen_ten_term_library():
    library = set(build_task("harmonic", 0).library.names)
    assert len(FAMILIES) == 6
    for family, variants in FAMILIES.items():
        assert len(variants) == 3
        for equation in variants:
            assert {name for name, _ in equation} <= library


def test_qed003_dqc_and_rff_learned_parameter_counts_are_matched():
    assert DQC_PARAMS == 8
    assert RFF_PARAMS == 8
    assert DQC_PARAMS == RFF_PARAMS


def test_qed003_comparison_uses_generated_system_as_paired_unit():
    rows = [
        {"task_id": "s1", "arm": "dqc_trajectory", "primary_success": True, "search_seed": 1},
        {"task_id": "s1", "arm": "dqc_trajectory", "primary_success": False, "search_seed": 2},
        {"task_id": "s1", "arm": "rff_trajectory", "primary_success": False, "search_seed": 1},
        {"task_id": "s1", "arm": "rff_trajectory", "primary_success": False, "search_seed": 2},
        {"task_id": "s2", "arm": "dqc_trajectory", "primary_success": False, "search_seed": 1},
        {"task_id": "s2", "arm": "dqc_trajectory", "primary_success": False, "search_seed": 2},
        {"task_id": "s2", "arm": "rff_trajectory", "primary_success": True, "search_seed": 1},
        {"task_id": "s2", "arm": "rff_trajectory", "primary_success": True, "search_seed": 2},
        {"task_id": "s3", "arm": "dqc_trajectory", "primary_success": True, "search_seed": 1},
        {"task_id": "s3", "arm": "dqc_trajectory", "primary_success": False, "search_seed": 2},
        {"task_id": "s3", "arm": "rff_trajectory", "primary_success": True, "search_seed": 1},
        {"task_id": "s3", "arm": "rff_trajectory", "primary_success": False, "search_seed": 2},
    ]
    result = _comparison(rows, "rff_trajectory")
    assert result["paired_systems"] == 3
    assert result["dqc_system_wins"] == 1
    assert result["dqc_system_losses"] == 1
    assert result["ties"] == 1


def test_qed003_holm_adjustment_is_monotone_in_sorted_p_values():
    raw = {"a": 0.01, "b": 0.02, "c": 0.5, "d": 0.04}
    adjusted = _holm(raw)
    ordered = [adjusted[name] for name in sorted(raw, key=raw.get)]
    assert ordered == sorted(ordered)
    assert all(0.0 <= value <= 1.0 for value in adjusted.values())
