"""Tests for the fresh-seed precision-aware full-route benchmark."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.ode import route_in_force
from scripts.benchmark_overmind_x_precision_aware_contrast import (
    HELDOUT_SEED,
    HELDOUT_SYSTEMS,
    METHOD_ALPHA,
    paired_primary_analysis,
    precision_floor_route,
)


def _constant_basis(values: np.ndarray) -> np.ndarray:
    return np.ones((len(values), 1))


def _method_result(pass_flags: list[bool]) -> dict[str, Any]:
    systems = []
    for index, passed in enumerate(pass_flags):
        systems.append({
            "system": index,
            "forward_audit": {
                "verdict": "FORWARD_PASS" if passed else "ABSTAINED_INCOMPLETE_FIELD"
            },
        })
    return {
        "per_system": systems,
        "component_false_promotions_over_5pct_rhs_error": 0,
        "system_forward_reject": 0,
        "complete_systems": sum(pass_flags),
    }


def test_protocol_uses_a_fresh_fixed_seed_family():
    assert HELDOUT_SEED == 20280419
    assert HELDOUT_SYSTEMS == 24


def test_paired_primary_analysis_uses_the_bonferroni_sign_test():
    baseline = _method_result([False] * HELDOUT_SYSTEMS)
    treatment = _method_result([True] * 6 + [False] * (HELDOUT_SYSTEMS - 6))
    result = paired_primary_analysis(baseline, treatment)
    assert result["paired_system_wins"] == 6
    assert result["paired_system_losses"] == 0
    assert result["one_sided_exact_sign_test_p"] == pytest.approx(0.015625)
    assert result["method_alpha_bonferroni"] == METHOD_ALPHA
    assert result["primary_pass"] is True


def test_paired_primary_analysis_rejects_a_false_promotion_increase():
    baseline = _method_result([False] * HELDOUT_SYSTEMS)
    treatment = _method_result([True] * 6 + [False] * (HELDOUT_SYSTEMS - 6))
    treatment["component_false_promotions_over_5pct_rhs_error"] = 1
    result = paired_primary_analysis(baseline, treatment)
    assert result["statistical_primary_criterion_passed"] is True
    assert result["safety_constraints_passed"] is False
    assert result["primary_pass"] is False


def test_precision_floor_route_uses_confirmation_rate_sd_and_restores_globals(monkeypatch):
    candidate = cc.FittedCandidate(
        "constant",
        _constant_basis,
        np.array([1.0]),
        np.ones((4, 1)),
        np.array([0.9, 1.1, 0.9, 1.1]),
    )
    original_noise_scale = cc.noise_scale
    original_discover = route_in_force.discover_component
    fake_pool = SimpleNamespace(rate_sd=np.array([0.5]))

    def fake_discover(_dev, _pool, _component, *args, **kwargs):
        return cc.noise_scale(candidate, "absolute")

    monkeypatch.setattr(route_in_force, "discover_component", fake_discover)
    try:
        with precision_floor_route() as stats:
            result = route_in_force.discover_component(None, fake_pool, 0)
        assert result == pytest.approx(0.5)
        assert stats["components_entered"] == 1
        assert stats["noise_scale_evaluations"] == 1
        assert stats["noise_scales_floored"] == 1
        assert stats["floors"] == [0.5]
        assert cc.noise_scale is original_noise_scale
    finally:
        monkeypatch.setattr(route_in_force, "discover_component", original_discover)
