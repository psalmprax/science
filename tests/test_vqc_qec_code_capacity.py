from __future__ import annotations

import pytest

from apedp_dyn.vqc.qec_code_capacity import steane_code_capacity


def test_apedp_steane_exact_code_capacity_reference():
    result = steane_code_capacity(1e-3, 1e-4, logical_blocks=3)
    assert (result["n_physical"], result["k_logical"], result["d_x"], result["d_z"]) == (21, 3, 3, 3)
    assert result["p_logical_x_per_block"] == pytest.approx(2.090220974814024e-5, rel=1e-10)
    assert result["p_logical_z_per_block"] == pytest.approx(2.0990202097762977e-7, rel=1e-12)
    assert result["p_logical_total"] == pytest.approx(6.333498499111467e-5, rel=1e-12)
    assert result["measurement_noise"] == "none_perfect_syndrome"


def test_apedp_steane_rejects_invalid_channel_and_block_count():
    with pytest.raises(ValueError):
        steane_code_capacity(-0.1, 0.01)
    with pytest.raises(ValueError):
        steane_code_capacity(0.01, 0.01, logical_blocks=0)

def test_apedp_five_qubit_code_capacity_beats_steane_reference_on_asymmetric_channel():
    from apedp_dyn.vqc.qec_code_capacity import five_qubit_code_capacity

    result = five_qubit_code_capacity(1e-3, 1e-4, logical_blocks=3)
    assert (result["n_physical"], result["k_logical"], result["d_x"], result["d_z"]) == (15, 3, 3, 3)
    assert result["p_logical_per_block"] == pytest.approx(7.5356580959926225e-6, rel=1e-10)
    assert result["p_logical_total"] == pytest.approx(2.260680392995873e-5, rel=1e-10)
    steane = steane_code_capacity(1e-3, 1e-4, logical_blocks=3)
    assert result["p_logical_total"] < steane["p_logical_total"]
    assert result["n_physical"] < steane["n_physical"]
