"""Tests for the fresh-seed APEDP integration replication wrapper."""
from __future__ import annotations

import hashlib

import pytest

import scripts.benchmark_overmind_x_apedp_integration_008 as benchmark


def _fake_method_result(method: str, heldout_systems: int) -> dict:
    rows = []
    for system in range(heldout_systems):
        rows.append(
            {
                "system": system,
                "candidate_formulas": [f"{method}_{system}_x", f"{method}_{system}_y", f"{method}_{system}_z"],
                "candidate_formula_sha256": hashlib.sha256(
                    "\n".join(
                        [f"{method}_{system}_x", f"{method}_{system}_y", f"{method}_{system}_z"]
                    ).encode("utf-8")
                ).hexdigest(),
                "reported_components": 2,
                "component_rhs_errors": [0.001, 0.002],
            }
        )
    return {
        "method": method,
        "threshold": 0.02,
        "component_reported": 48,
        "component_abstained": 24,
        "component_false_promotions_over_5pct_rhs_error": 0,
        "complete_systems": 12,
        "system_forward_pass": 12,
        "system_forward_reject": 0,
        "system_forward_abstained": heldout_systems - 12,
        "mean_forward_r2_on_complete_systems": 0.999,
        "per_system": rows,
    }


def test_heldout_seed_is_new_and_separate_from_known_seed_families():
    assert benchmark.HELDOUT_SEED == 20281205
    assert benchmark.HELDOUT_SEED not in benchmark.KNOWN_SEEDS
    assert benchmark.HELDOUT_SEED != benchmark.DEV_SEED


def test_exact_interval_is_system_level_and_not_zero_width_for_zero_events():
    interval = benchmark.clopper_pearson_interval(0, 24)
    assert interval is not None
    assert interval[0] == 0.0
    assert 0.0 < interval[1] < 0.2
    assert benchmark.clopper_pearson_interval(0, 0) is None


def test_summarize_method_checks_accounting_and_formula_digests():
    raw = _fake_method_result("expanded_cv", 24)
    summary = benchmark.summarize_method(raw, 24)
    assert summary["system_with_false_component_promotion"] == 0
    assert summary["system_false_component_promotion_rate_95ci"]["upper"] > 0
    assert summary["complete_system_coverage"] == 0.5
    assert summary["candidate_formula_digests_valid"] is True


def test_summarize_method_rejects_invalid_candidate_digest():
    raw = _fake_method_result("expanded_cv", 24)
    raw["per_system"][0]["candidate_formula_sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="invalid candidate formula digest"):
        benchmark.summarize_method(raw, 24)


def test_run_uses_dev_tuning_and_new_seed_without_running_real_route(monkeypatch):
    calls = []

    def fake_tune_threshold(seed: int, systems: int, expanded: bool):
        calls.append(("tune", seed, systems, expanded))
        return {"selected_threshold": 0.02}

    def fake_evaluate_method(method: str, seed: int, systems: int, threshold: float):
        calls.append(("evaluate", method, seed, systems, threshold))
        return _fake_method_result(method, systems)

    monkeypatch.setattr(benchmark, "tune_threshold", fake_tune_threshold)
    monkeypatch.setattr(benchmark, "evaluate_method", fake_evaluate_method)

    result = benchmark.run(dev_systems=24, heldout_systems=24)

    assert result["decision"] == "PASS"
    assert result["heldout"]["seed"] == 20281205
    assert calls[0] == ("tune", benchmark.DEV_SEED, 24, True)
    assert calls[1][1:] == ("expanded_cv", 20281205, 24, 0.02)
    assert calls[2][1:] == ("expanded_stability", 20281205, 24, 0.02)


def test_gate_rejects_zero_coverage_abstainer():
    method = benchmark.summarize_method(_fake_method_result("expanded_cv", 24), 24)
    method["complete_systems"] = 0
    method["system_forward_pass"] = 0
    method["system_forward_abstained"] = 24
    gate = benchmark.method_gate(method, 24)
    assert gate["checks"]["minimum_complete_field_coverage"] is False
    assert gate["pass"] is False


def test_summarize_method_rejects_formula_digest_mismatch():
    raw = _fake_method_result("expanded_cv", 24)
    raw["per_system"][0]["candidate_formulas"][0] = "altered_formula"
    with pytest.raises(ValueError, match="mismatched candidate formula digest"):
        benchmark.summarize_method(raw, 24)
