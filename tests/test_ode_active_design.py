"""Tests for trust-region active measurement design."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.ode.active_design import select_active_points, select_random_points


def test_active_design_prefers_supported_disagreement_over_random_control():
    observed = np.linspace(-0.15, 0.15, 31)[:, None]
    rivals = ["x", "x**3"]
    active = select_active_points(
        rivals, ["x"], observed, noise_sd=0.03, count=3, cloud_size=4096,
        seed=17, trust_radius=0.8, jitter_scale=0.8, min_separation=0.05,
    )
    random = select_random_points(
        rivals, ["x"], observed, count=3, cloud_size=4096,
        seed=17, trust_radius=0.8, jitter_scale=0.8, min_separation=0.05,
    )
    assert len(active) == len(random) == 3
    assert all(point.support_distance <= 0.8 for point in active)
    active_gap = np.mean([abs(p.point[0] - p.point[0] ** 3) for p in active])
    random_gap = np.mean([abs(p[0] - p[0] ** 3) for p in random])
    assert active_gap > random_gap
    assert active[0].disagreement_sd > 0
    assert active[0].pair == (0, 1)


def test_active_design_is_reproducible_and_returns_diverse_points():
    observed = np.array([[-1.0, 0.0], [-0.5, 0.2], [0.5, -0.2], [1.0, 0.0]])
    kwargs = {
        "rivals": ["x + y", "x**3 - y"], "names": ["x", "y"],
        "observed_states": observed, "noise_sd": 0.1, "count": 3, "seed": 9,
    }
    first = select_active_points(**kwargs)
    second = select_active_points(**kwargs)
    assert first == second
    assert len(first) == 3
    points = np.asarray([p.point for p in first])
    assert len(np.unique(points, axis=0)) == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"noise_sd": 0.0},
        {"noise_sd": -1.0},
        {"count": 0},
        {"trust_radius": 0.0},
    ],
)
def test_active_design_rejects_invalid_settings(kwargs):
    settings = {
        "rivals": ["x", "x**2"], "names": ["x"],
        "observed_states": np.linspace(-1, 1, 10)[:, None], "noise_sd": 0.1,
    }
    settings.update(kwargs)
    with pytest.raises(ValueError):
        select_active_points(**settings)


def test_active_design_abstains_when_rivals_cannot_be_evaluated():
    points = select_active_points(
        ["sqrt(-1)", "log(-1)"], ["x"],
        np.linspace(-1, 1, 10)[:, None], noise_sd=0.1, count=4,
    )
    assert points == []
