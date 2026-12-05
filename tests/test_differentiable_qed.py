"""Analytic derivative and discovery tests for the DQC equation proposer."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.qed.tasks import damped_oscillator_task
from apedp_mmlm.differentiable_qed import (
    DifferentiableQuantumEquationProposer,
    DifferentiableQuantumFunction,
)


def test_parameter_shift_input_derivative_matches_a_tight_central_difference():
    x = np.linspace(-1.2, 1.2, 51).reshape(-1, 1)
    mean = float(np.mean(x))
    scale = float(np.std(x))
    z = (x[:, 0] - mean) / scale
    y = np.cos(2.0 * z + 0.37)

    model = DifferentiableQuantumFunction(1, n_qubits=1, depth=1, seed=7)
    model.fit(x, y, steps=80, learning_rate=0.04, batch_size=len(x), seed=7)

    probes = np.asarray([[-0.7], [0.1], [0.8]])
    analytic = model.predict_derivative(probes, 0)
    epsilon = 1e-6
    numeric = (
        model.predict(probes + epsilon) - model.predict(probes - epsilon)
    ) / (2.0 * epsilon)

    np.testing.assert_allclose(analytic, numeric, rtol=2e-5, atol=2e-5)
    assert model.fit_report["statevector_evaluations"] > 0
    assert model.fit_report["execution"] == "StatevectorBackend over canonical VQC Circuit IR"


def test_small_dqc_ansatz_can_fit_a_shifted_bandlimited_function():
    x = np.linspace(-1.2, 1.2, 81).reshape(-1, 1)
    z = (x[:, 0] - float(np.mean(x))) / float(np.std(x))
    y = np.cos(2.0 * z + 0.42)

    model = DifferentiableQuantumFunction(1, n_qubits=1, depth=1, seed=19)
    model.fit(x, y, steps=120, learning_rate=0.04, batch_size=len(x), seed=19)

    assert model.fit_report["train_rmse"] < 0.03
    assert np.all(np.isfinite(model.predict(x)))


def test_dqc_proposer_distils_from_development_data_with_a_hard_fit_budget():
    task = damped_oscillator_task(seed=17, budget=48)
    proposer = DifferentiableQuantumEquationProposer(
        depth=1,
        n_qubits=2,
        fit_steps=3,
        batch_size=32,
    )
    result = proposer.run_task(task, seed=5, budget=48)

    assert result.arm == "dqc_symbolic_distill"
    assert result.evaluations <= 48
    assert result.budget == 48
    assert result.detail["holdout_accessed"] is False
    assert result.detail["dqc_fit"]["execution"] == "StatevectorBackend over canonical VQC Circuit IR"
    assert result.status in {"searched", "abstained"}


def test_dqc_builds_hashable_canonical_vqc_circuit_ir():
    x = np.asarray([[-0.4], [0.2], [0.7]])
    y = np.cos(2.0 * (x[:, 0] - float(np.mean(x))) / float(np.std(x)) + 0.2)
    model = DifferentiableQuantumFunction(1, n_qubits=2, depth=2, seed=3)
    model.fit(x, y, steps=2, batch_size=len(x), seed=3)

    circuit = model.build_circuit(x[:1])
    assert circuit.sha256()
    assert circuit.resources()["qubits"] == 2
    assert circuit.resources()["gates"]["ry"] == 6
    assert circuit.resources()["gates"]["cx"] == 2
    assert model.fit_report["execution"] == "StatevectorBackend over canonical VQC Circuit IR"


def test_dqc_final_coefficients_are_refit_to_observed_development_derivatives(monkeypatch):
    """The circuit suggests support; only observed derivatives determine coefficients."""
    import apedp_mmlm.differentiable_qed as dqc_module

    task = damped_oscillator_task(seed=29, budget=8)

    def choose_known_support(objective, rng):
        objective.evaluate(task.truth_support)
        return {"method": "test_support_selector"}

    monkeypatch.setattr(dqc_module, "boolean_gp", choose_known_support)
    proposer = DifferentiableQuantumEquationProposer(
        depth=1,
        n_qubits=2,
        fit_steps=2,
        batch_size=24,
    )
    result = proposer.run_task(task, seed=13, budget=8)
    assert result.status == "searched"
    assert result.evaluations == 2
    assert result.detail["distillation_fits"] == 1
    assert result.detail["observed_data_refit_fits"] == 1
    assert result.detail["final_coefficient_target"] == "original observed development derivative"

    design = task.library.design_matrix(task.dev_states)
    columns = task.library.select(design, result.best.support)
    expected, *_ = np.linalg.lstsq(columns, task.dev_target, rcond=None)
    np.testing.assert_allclose(result.best.coefficients, expected, rtol=1e-12, atol=1e-12)
