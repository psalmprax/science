"""Analytic derivative and discovery tests for the DQC equation proposer."""
from __future__ import annotations

import numpy as np
import pytest

from apedp_dyn.qed.tasks import damped_oscillator_task
from apedp_mmlm.differentiable_qed import (
    DifferentiableQuantumEquationProposer,
    DifferentiableQuantumFunction,
    DifferentiableQuantumTrajectoryCandidateProposer,
    DifferentiableQuantumTrajectoryEquationProposer,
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


def test_second_parameter_shift_derivative_matches_external_central_difference():
    x = np.linspace(-1.0, 1.0, 61).reshape(-1, 1)
    z = (x[:, 0] - float(np.mean(x))) / float(np.std(x))
    y = np.cos(1.7 * z + 0.31) + 0.15 * np.sin(2.4 * z)

    model = DifferentiableQuantumFunction(1, n_qubits=2, depth=2, seed=23)
    model.fit(x, y, steps=20, learning_rate=0.03, batch_size=len(x), seed=23)

    probes = np.asarray([[-0.65], [-0.1], [0.55]])
    analytic = model.predict_second_derivative(probes, 0)
    epsilon = 1e-3
    numeric = (
        model.predict(probes + epsilon)
        - 2.0 * model.predict(probes)
        + model.predict(probes - epsilon)
    ) / (epsilon**2)
    np.testing.assert_allclose(analytic, numeric, rtol=5e-3, atol=5e-3)


def test_dqc_trajectory_proposer_uses_parameter_shift_and_refits_observed_law(monkeypatch):
    import apedp_mmlm.differentiable_qed as dqc_module

    full_task = damped_oscillator_task(seed=41, budget=8)
    trajectory_length = 80
    short_states = full_task.dev_states[:trajectory_length]
    short_target = full_task.dev_target[:trajectory_length]
    from apedp_dyn.qed.tasks import DiscoveryTask

    task = DiscoveryTask(
        name="dqc-trajectory-test",
        library=full_task.library,
        dev_states=short_states,
        dev_target=short_target,
        holdout_states=full_task.holdout_states,
        holdout_target=full_task.holdout_target,
        dt=full_task.dt,
        discovered=full_task.discovered,
        kinematic_pairs=full_task.kinematic_pairs,
        truth_support=full_task.truth_support,
        truth_coefficients=full_task.truth_coefficients,
        penalty=full_task.penalty,
        budget=8,
        noise_level=full_task.noise_level,
        seed=full_task.seed,
    )

    def choose_known_support(objective, rng):
        objective.evaluate(task.truth_support)
        return {"method": "test_support_selector"}

    monkeypatch.setattr(dqc_module, "boolean_gp", choose_known_support)
    proposer = DifferentiableQuantumTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=trajectory_length,
        n_qubits=3,
        depth=1,
        fit_steps=2,
        batch_size=32,
    )
    result = proposer.run_task(task, seed=17, budget=8)

    assert result.status == "searched"
    assert result.arm == "dqc_trajectory_symbolic_distill"
    assert result.evaluations == 2
    assert result.detail["derivative_method"] == "analytic first- and second-order parameter shift"
    assert result.detail["holdout_accessed"] is False
    design = task.library.design_matrix(task.dev_states)
    columns = task.library.select(design, result.best.support)
    expected, *_ = np.linalg.lstsq(columns, task.dev_target, rcond=None)
    np.testing.assert_allclose(result.best.coefficients, expected, rtol=1e-12, atol=1e-12)


def test_trajectory_proposer_rejects_mismatched_development_trajectory_shape():
    task = damped_oscillator_task(seed=43, budget=8)
    proposer = DifferentiableQuantumTrajectoryEquationProposer(
        trajectory_count=4,
        trajectory_length=240,
        fit_steps=1,
    )
    with pytest.raises(ValueError, match="expected 960 development rows"):
        proposer.run_task(task, seed=1)


def test_dqc_run_report_distinguishes_training_from_total_statevector_evaluations():
    task = damped_oscillator_task(seed=53, budget=8)
    proposer = DifferentiableQuantumEquationProposer(
        depth=1,
        n_qubits=2,
        fit_steps=2,
        batch_size=32,
    )
    result = proposer.run_task(task, seed=7, budget=8)
    report = result.detail["dqc_fit"]
    assert report["statevector_evaluations_total"] >= report["statevector_evaluations_fit"]
    assert report["last_circuit_sha256"]
    assert report["last_circuit_resources"]["qubits"] == 2


def test_trajectory_dqc_run_report_includes_derivative_and_execution_costs(monkeypatch):
    import apedp_mmlm.differentiable_qed as dqc_module

    base = damped_oscillator_task(seed=59, budget=8)
    trajectory_length = 48
    from apedp_dyn.qed.tasks import DiscoveryTask

    task = DiscoveryTask(
        name="dqc-trajectory-cost-test",
        library=base.library,
        dev_states=base.dev_states[:trajectory_length],
        dev_target=base.dev_target[:trajectory_length],
        holdout_states=base.holdout_states,
        holdout_target=base.holdout_target,
        dt=base.dt,
        discovered=base.discovered,
        kinematic_pairs=base.kinematic_pairs,
        truth_support=base.truth_support,
        truth_coefficients=base.truth_coefficients,
        penalty=base.penalty,
        budget=8,
        noise_level=base.noise_level,
        seed=base.seed,
    )
    monkeypatch.setattr(
        dqc_module,
        "boolean_gp",
        lambda objective, rng: (
            objective.evaluate(task.truth_support) and {"method": "test_support_selector"}
        ),
    )
    proposer = DifferentiableQuantumTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=trajectory_length,
        n_qubits=3,
        depth=1,
        fit_steps=1,
        batch_size=16,
    )
    result = proposer.run_task(task, seed=3, budget=8)
    report = result.detail["dqc_fit"]
    assert report["statevector_evaluations_total"] > report["statevector_evaluations_fit"]
    assert report["last_circuit_sha256"]
    assert result.detail["derivative_method"] == "analytic first- and second-order parameter shift"
    diagnostics = result.detail["trajectory_prediction_diagnostics"]
    assert set(diagnostics) == {
        "position_rmse",
        "velocity_rmse",
        "acceleration_rmse",
        "position_relative_rmse",
        "velocity_relative_rmse",
        "acceleration_relative_rmse",
    }
    assert all(np.isfinite(value) for value in diagnostics.values())


def test_dqc_standard_apepd_candidate_adapter_requires_measured_derivatives_and_scores():
    import pandas as pd

    from apedp_dyn.qed.tasks import damped_oscillator_task
    from apedp_mmlm.differentiable_qed import DifferentiableQuantumCandidateProposer

    task = damped_oscillator_task(seed=67, budget=16)
    dX = np.column_stack((task.dev_states[:, 1], task.dev_target))
    proposer = DifferentiableQuantumCandidateProposer(
        library=task.library,
        fit_budget=16,
        depth=1,
        n_qubits=2,
        fit_steps=2,
        batch_size=32,
    )
    with pytest.raises(ValueError, match="requires measured derivatives"):
        proposer.fit_and_propose(task.dev_states, None, variable_names=["x", "v"], target_column=1)

    candidates = proposer.fit_and_propose(
        task.dev_states,
        dX,
        variable_names=["x", "v"],
        target_column=1,
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.proposer_id == "differentiable_quantum_equation"
    assert candidate.metadata["holdout_accessed"] is False
    predictions = candidate.compute_score(
        pd.DataFrame(task.dev_states, columns=["x", "v"])
    )
    assert predictions.shape == (task.dev_states.shape[0],)
    assert np.all(np.isfinite(predictions))




def test_physics_informed_dqc_joint_fit_uses_three_channels_and_reports_resources():
    time = np.linspace(0.0, 2.0, 24)
    inputs = np.column_stack((time, np.full_like(time, 0.4), np.full_like(time, -0.2)))
    position = np.sin(time) + 0.3
    velocity = np.cos(time)
    acceleration = -np.sin(time)

    model = DifferentiableQuantumFunction(3, n_qubits=3, depth=1, seed=29)
    model.fit_physics_informed(
        inputs,
        position,
        velocity,
        acceleration,
        steps=1,
        batch_size=8,
        seed=31,
    )

    assert model.fit_report["training_mode"] == "physics_informed_position_velocity_acceleration"
    assert model.fit_report["statevector_evaluations"] > 0
    assert model.fit_report["position_rmse"] >= 0.0
    assert model.fit_report["velocity_rmse"] >= 0.0
    assert model.fit_report["acceleration_rmse"] >= 0.0
    assert model.fit_report["holdout_accessed"] is False
    assert model.fit_report["last_circuit_sha256"]
    assert model.fit_report["last_circuit_resources"]["qubits"] == 3


def test_physics_informed_dqc_triplet_matches_existing_exact_prediction_derivatives():
    time = np.linspace(-1.0, 1.0, 32)
    inputs = np.column_stack((time, np.full_like(time, 0.2), np.full_like(time, 0.4)))
    position = np.cos(1.7 * time) + 0.2

    model = DifferentiableQuantumFunction(3, n_qubits=3, depth=2, seed=43)
    model.fit(inputs, position, steps=2, learning_rate=0.03, batch_size=16, seed=43)
    probes = np.asarray([[0.13, 0.2, 0.4], [0.61, 0.2, 0.4]])
    scaled = (probes - model.input_mean) / model.input_scale

    for row_index, row in enumerate(scaled):
        raw, first, second = model._trajectory_feature_triplet(row, coordinate=0)
        np.testing.assert_allclose(
            model.output_scale * raw + model.output_bias,
            model.predict(probes[row_index:row_index + 1])[0],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            model.output_scale * first / model.input_scale[0],
            model.predict_derivative(probes[row_index:row_index + 1], 0)[0],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            model.output_scale * second / (model.input_scale[0] ** 2),
            model.predict_second_derivative(probes[row_index:row_index + 1], 0)[0],
            rtol=1e-10,
            atol=1e-10,
        )


def test_physics_informed_dqc_validates_observation_channels():
    model = DifferentiableQuantumFunction(3, n_qubits=3, depth=1)
    inputs = np.zeros((4, 3), dtype=float)
    values = np.ones(4, dtype=float)
    with pytest.raises(ValueError, match="position, velocity and acceleration"):
        model.fit_physics_informed(inputs, values, values[:-1], values, steps=1)
    with pytest.raises(ValueError, match="channel_weights"):
        model.fit_physics_informed(
            inputs, values, values, values, steps=1, channel_weights=(1.0, 0.0, 1.0)
        )


def test_physics_informed_trajectory_proposer_is_separate_from_position_only_default(monkeypatch):
    import apedp_mmlm.differentiable_qed as dqc_module
    from apedp_dyn.qed.tasks import DiscoveryTask
    from apedp_mmlm.differentiable_qed import (
        DifferentiableQuantumPhysicsInformedTrajectoryEquationProposer,
    )

    base = damped_oscillator_task(seed=101, budget=8)
    rows = 24
    task = DiscoveryTask(
        name="dqc-physics-informed-test",
        library=base.library,
        dev_states=base.dev_states[:rows],
        dev_target=base.dev_target[:rows],
        holdout_states=base.holdout_states,
        holdout_target=base.holdout_target,
        dt=base.dt,
        discovered=base.discovered,
        kinematic_pairs=base.kinematic_pairs,
        truth_support=base.truth_support,
        truth_coefficients=base.truth_coefficients,
        penalty=base.penalty,
        budget=8,
        noise_level=base.noise_level,
        seed=base.seed,
    )
    monkeypatch.setattr(
        dqc_module,
        "boolean_gp",
        lambda objective, rng: (
            objective.evaluate(task.truth_support) and {"method": "test_support_selector"}
        ),
    )
    baseline = DifferentiableQuantumTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=rows,
        n_qubits=3,
        depth=1,
        fit_steps=1,
        batch_size=8,
    )
    physics = DifferentiableQuantumPhysicsInformedTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=rows,
        n_qubits=3,
        depth=1,
        fit_steps=1,
        batch_size=8,
    )
    assert baseline.physics_informed is False
    assert physics.physics_informed is True
    result = physics.run_task(task, seed=7, budget=8)
    assert result.status == "searched"
    assert result.detail["training_mode"] == "physics_informed_position_velocity_acceleration"
    assert result.detail["holdout_accessed"] is False
    assert result.detail["dqc_fit"]["position_rmse"] >= 0.0
    assert result.detail["dqc_fit"]["velocity_rmse"] >= 0.0
    assert result.detail["dqc_fit"]["acceleration_rmse"] >= 0.0


def test_dqc_rejects_empty_training_data():
    model = DifferentiableQuantumFunction(1, n_qubits=1, depth=1)
    with pytest.raises(ValueError, match="at least two"):
        model.fit(np.empty((0, 1)), np.empty((0,)), steps=1)


def test_dqc_trajectory_nonfinite_predictions_produce_json_safe_diagnostics(monkeypatch):
    from apedp_dyn.qed.tasks import DiscoveryTask, damped_oscillator_task

    base = damped_oscillator_task(seed=73, budget=8)
    rows = 32
    task = DiscoveryTask(
        name="dqc-trajectory-nonfinite-test",
        library=base.library,
        dev_states=base.dev_states[:rows],
        dev_target=base.dev_target[:rows],
        holdout_states=base.holdout_states,
        holdout_target=base.holdout_target,
        dt=base.dt,
        discovered=base.discovered,
        kinematic_pairs=base.kinematic_pairs,
        truth_support=base.truth_support,
        truth_coefficients=base.truth_coefficients,
        penalty=base.penalty,
        budget=8,
        noise_level=base.noise_level,
        seed=base.seed,
    )
    monkeypatch.setattr(
        DifferentiableQuantumFunction,
        "predict",
        lambda self, X: np.full(len(np.asarray(X)), np.nan),
    )
    proposer = DifferentiableQuantumTrajectoryEquationProposer(
        trajectory_count=1,
        trajectory_length=rows,
        n_qubits=3,
        depth=1,
        fit_steps=1,
        batch_size=16,
    )
    result = proposer.run_task(task, seed=9, budget=8)
    assert result.status == "abstained"
    assert all(
        value is None
        for value in result.detail["trajectory_prediction_diagnostics"].values()
    )


def test_trajectory_dqc_candidate_adapter_requires_explicit_complete_segments(monkeypatch):
    import pandas as pd
    import apedp_mmlm.differentiable_qed as dqc_module

    from apedp_dyn.qed.tasks import damped_oscillator_task

    task = damped_oscillator_task(seed=79, budget=8)
    derivatives = np.column_stack((task.dev_states[:, 1], task.dev_target))

    def choose_known_support(objective, rng):
        objective.evaluate(task.truth_support)
        return {"method": "test_support_selector"}

    monkeypatch.setattr(dqc_module, "boolean_gp", choose_known_support)
    proposer = DifferentiableQuantumTrajectoryCandidateProposer(
        library=task.library,
        dt=task.dt,
        trajectory_count=1,
        trajectory_length=len(task.dev_states),
        fit_budget=8,
        n_qubits=3,
        depth=1,
        fit_steps=1,
        batch_size=32,
    )
    with pytest.raises(ValueError, match="complete ordered"):
        proposer.fit_and_propose(task.dev_states[:-1], derivatives[:-1], ["x", "v"])
    with pytest.raises(ValueError, match="requires measured derivative pairs"):
        proposer.fit_and_propose(task.dev_states, None, ["x", "v"])

    candidates = proposer.fit_and_propose(
        task.dev_states,
        derivatives,
        variable_names=["x", "v"],
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.proposer_id == "differentiable_quantum_trajectory_equation"
    assert candidate.formula.startswith("d(v)/dt =")
    assert candidate.metadata["holdout_accessed"] is False
    assert candidate.metadata["derivative_method"] == "analytic first- and second-order parameter shift"
    predicted = candidate.compute_score(
        pd.DataFrame(task.dev_states, columns=["x", "v"])
    )
    assert predicted.shape == (len(task.dev_states),)
    assert np.all(np.isfinite(predicted))


def test_trajectory_dqc_candidate_adapter_rejects_non_acceleration_target():
    from apedp_dyn.qed.tasks import damped_oscillator_task

    task = damped_oscillator_task(seed=83, budget=8)
    proposer = DifferentiableQuantumTrajectoryCandidateProposer(
        library=task.library,
        dt=task.dt,
        trajectory_count=1,
        trajectory_length=len(task.dev_states),
    )
    derivatives = np.column_stack((task.dev_states[:, 1], task.dev_target))
    with pytest.raises(ValueError, match="target_column=1"):
        proposer.fit_and_propose(
            task.dev_states,
            derivatives,
            variable_names=["x", "v"],
            target_column=0,
        )


def test_dqc_candidate_adapter_rejects_out_of_range_target_column():
    from apedp_dyn.qed.tasks import damped_oscillator_task
    from apedp_mmlm.differentiable_qed import DifferentiableQuantumCandidateProposer

    task = damped_oscillator_task(seed=89, budget=8)
    proposer = DifferentiableQuantumCandidateProposer(
        library=task.library,
        fit_budget=8,
        depth=1,
        n_qubits=2,
        fit_steps=1,
        batch_size=16,
    )
    derivatives = np.column_stack((task.dev_states[:, 1], task.dev_target))
    with pytest.raises(ValueError, match="out of range for dX"):
        proposer.fit_and_propose(
            task.dev_states,
            derivatives,
            variable_names=["x", "v"],
            target_column=2,
        )


def test_trajectory_dqc_requires_at_least_two_rows_per_segment():
    from apedp_mmlm.differentiable_qed import DifferentiableQuantumTrajectoryEquationProposer

    with pytest.raises(ValueError, match="trajectory_length must be at least 2"):
        DifferentiableQuantumTrajectoryEquationProposer(
            trajectory_count=1, trajectory_length=1, n_qubits=3
        )
