"""Tests for adapting rival ODE laws to general information-gain design."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.ode.active_design_eig import design_ode_discriminating_measurements


def test_ode_adapter_selects_states_where_rival_laws_disagree():
    result = design_ode_discriminating_measurements(
        ["x", "x**3"],
        ["x"],
        [[-0.5], [0.0], [0.5]],
        measurement_noise_std=0.1,
        hypothesis_ids=["linear", "cubic"],
    )
    assert result.status == "PROPOSED"
    assert abs(result.selected[0].point[0]) == pytest.approx(0.5)
    assert result.selected[0].most_discriminable_pair == ("linear", "cubic")


def test_ode_adapter_abstains_when_rivals_agree_on_all_candidate_states():
    result = design_ode_discriminating_measurements(
        ["x", "x**3"],
        ["x"],
        [[-1.0], [0.0], [1.0]],
        measurement_noise_std=0.1,
    )
    assert result.status == "ABSTAIN_NO_DISCRIMINATING_EXPERIMENT"
    assert result.selected == ()


@pytest.mark.parametrize(
    ("states", "names"),
    [
        ([[0.0, 1.0]], ["x"]),
        ([[float("nan")]], ["x"]),
        ([0.0, 1.0], ["x", "y"]),
    ],
)
def test_ode_adapter_rejects_malformed_candidate_states(states, names):
    with pytest.raises(ValueError, match="candidate_states"):
        design_ode_discriminating_measurements(
            ["x", "x**2"],
            names,
            states,
            measurement_noise_std=0.1,
        )
