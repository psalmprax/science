"""Differentiable quantum-circuit function models for equation discovery.

Experimental QMoD-style proposer machinery. The circuit is currently executed by
APEDP's exact classical statevector tier: parameter-shift derivatives are exact
for the declared rotation gates, but this is not quantum-hardware execution or
evidence of quantum advantage.
"""
from __future__ import annotations

import time
import zlib
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.grammar.proposer_interface import (
    CandidateProposal,
    ProposerBase,
    StrategyArchetype,
)
from apedp_dyn.qed.arms import ABSTAINED, SEARCHED, ArmAbstained, ArmResult, boolean_gp
from apedp_dyn.qed.objective import BudgetExhausted, Fit, SupportObjective
from apedp_dyn.vqc.backends import StatevectorBackend
from apedp_dyn.vqc.circuit import Circuit, Gate


class DifferentiableQuantumFunction:
    """Small re-uploading quantum feature model with exact parameter-shift rules.

    The circuit encodes each input coordinate with an RY(2 z_i) rotation on its
    own qubit, applies trainable RY(theta[l, q]) rotations and an alternating
    nearest-neighbour CNOT entangler, then returns expectation Z_0. A fitted
    affine readout maps the expectation into target units.

    The input derivative is computed by shifting each input-encoding rotation
    independently and summing the chain-rule contributions. Trainable-angle
    gradients use the standard two-evaluation parameter-shift rule. Both are
    exact for this circuit ansatz; no finite-difference approximation is used
    internally.
    """

    def __init__(
        self,
        n_inputs: int,
        *,
        n_qubits: int | None = None,
        depth: int = 2,
        seed: int = 0,
    ) -> None:
        if isinstance(n_inputs, bool) or not isinstance(n_inputs, int) or n_inputs < 1:
            raise ValueError("n_inputs must be a positive integer")
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        resolved_qubits = max(2, n_inputs) if n_qubits is None else n_qubits
        if (
            isinstance(resolved_qubits, bool)
            or not isinstance(resolved_qubits, int)
            or resolved_qubits < n_inputs
        ):
            raise ValueError("n_qubits must be an integer >= n_inputs")
        if resolved_qubits > 12:
            raise ValueError("the dense differentiable circuit tier is capped at 12 qubits")

        self.n_inputs = n_inputs
        self.n_qubits = resolved_qubits
        self.depth = depth
        self.seed = int(seed)
        self.weights = np.random.default_rng(seed).normal(
            0.0, 0.15, size=(depth, resolved_qubits)
        )
        self.input_mean = np.zeros(n_inputs, dtype=float)
        self.input_scale = np.ones(n_inputs, dtype=float)
        self.output_scale = 1.0
        self.output_bias = 0.0
        self._fitted = False
        self.statevector_evaluations = 0
        self.last_circuit_sha256: str | None = None
        self.last_circuit_resources: dict[str, Any] = {}
        self.fit_report: dict[str, Any] = {}
        self._backend = StatevectorBackend()

    def _matrix(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        if values.ndim == 1:
            if self.n_inputs == 1:
                values = values.reshape(-1, 1)
            elif values.shape == (self.n_inputs,):
                values = values.reshape(1, -1)
        if values.ndim != 2 or values.shape[1] != self.n_inputs:
            raise ValueError(
                f"expected a 2-D input with {self.n_inputs} columns, got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("inputs must be finite")
        return values

    def _build_circuit_from_scaled(
        self,
        scaled_row: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        input_shift: tuple[int, int, float] | None = None,
        input_shifts: tuple[tuple[int, int, float], ...] | None = None,
        weight_shift: tuple[int, int, float] | None = None,
    ) -> Circuit:
        parameters = self.weights if weights is None else weights
        ops: list[Gate] = []
        for layer in range(self.depth):
            for coordinate in range(self.n_inputs):
                angle = 2.0 * float(scaled_row[coordinate])
                for shift_layer, shift_coordinate, delta in (
                    (() if input_shift is None else (input_shift,))
                    + (() if input_shifts is None else input_shifts)
                ):
                    if layer == shift_layer and coordinate == shift_coordinate:
                        angle += delta
                ops.append(Gate("ry", (coordinate,), (angle,)))

            for qubit in range(self.n_qubits):
                angle = float(parameters[layer, qubit])
                if weight_shift is not None:
                    shift_layer, shift_qubit, delta = weight_shift
                    if layer == shift_layer and qubit == shift_qubit:
                        angle += delta
                ops.append(Gate("ry", (qubit,), (angle,)))

            if self.n_qubits > 1:
                if layer % 2 == 0:
                    ops.extend(
                        Gate("cx", (qubit, qubit + 1))
                        for qubit in range(self.n_qubits - 1)
                    )
                else:
                    ops.extend(
                        Gate("cx", (qubit + 1, qubit))
                        for qubit in range(self.n_qubits - 2, -1, -1)
                    )

        circuit = Circuit(
            ops=tuple(ops),
            num_qubits=self.n_qubits,
            metadata={
                "model": "DQC_QED",
                "ansatz": "data_reuploading_ry_cnot",
            },
        )
        circuit.validate()
        return circuit

    def build_circuit(self, X: Any) -> Circuit:
        """Build the canonical VQC circuit for one original-coordinate input row."""
        values = self._matrix(X)
        if values.shape[0] != 1:
            raise ValueError("build_circuit expects exactly one input row")
        scaled = (values[0] - self.input_mean) / self.input_scale
        return self._build_circuit_from_scaled(scaled)

    def _raw_expectation(
        self,
        scaled_row: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        input_shift: tuple[int, int, float] | None = None,
        input_shifts: tuple[tuple[int, int, float], ...] | None = None,
        weight_shift: tuple[int, int, float] | None = None,
    ) -> float:
        circuit = self._build_circuit_from_scaled(
            scaled_row,
            weights=weights,
            input_shift=input_shift,
            input_shifts=input_shifts,
            weight_shift=weight_shift,
        )
        result = self._backend.run(circuit, shots=1, keep_states=True)
        if result.final_states is None or not result.final_states:
            raise RuntimeError("statevector backend did not return the final state")
        state = result.final_states[0]
        indices = np.arange(state.size)
        one = (indices & 1).astype(bool)
        p1 = float(np.sum(np.abs(state[one]) ** 2))
        self.statevector_evaluations += 1
        return float(1.0 - 2.0 * p1)

    def _raw_batch(self, scaled: np.ndarray) -> np.ndarray:
        return np.asarray([self._raw_expectation(row) for row in scaled], dtype=float)

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        steps: int = 80,
        learning_rate: float = 0.04,
        batch_size: int = 64,
        seed: int | None = None,
    ) -> DifferentiableQuantumFunction:
        """Fit trainable rotation angles using Adam and exact parameter shifts."""
        values = self._matrix(X)
        target = np.asarray(y, dtype=float).reshape(-1)
        if target.shape != (values.shape[0],):
            raise ValueError("target must contain one value per input row")
        if values.shape[0] < 2:
            raise ValueError("at least two finite training rows are required")
        if not np.all(np.isfinite(target)):
            raise ValueError("target must be finite")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

        started = time.perf_counter()
        self.statevector_evaluations = 0
        self.input_mean = np.mean(values, axis=0)
        self.input_scale = np.std(values, axis=0)
        self.input_scale = np.where(self.input_scale > 1e-9, self.input_scale, 1.0)
        scaled = (values - self.input_mean) / self.input_scale

        rng = np.random.default_rng(self.seed if seed is None else seed)
        self.weights = rng.normal(0.0, 0.15, size=(self.depth, self.n_qubits))
        first_moment = np.zeros_like(self.weights)
        second_moment = np.zeros_like(self.weights)
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8
        batch_n = min(batch_size, len(target))
        loss_history: list[float] = []

        for step in range(1, steps + 1):
            # The output affine readout is solved exactly for the current circuit
            # features. The envelope theorem permits the circuit-angle gradient
            # to hold this optimal readout fixed for the current update.
            raw_all = self._raw_batch(scaled)
            readout = np.linalg.lstsq(
                np.column_stack((raw_all, np.ones_like(raw_all))),
                target,
                rcond=None,
            )[0]
            self.output_scale, self.output_bias = float(readout[0]), float(readout[1])

            indices = (
                np.arange(len(target))
                if batch_n == len(target)
                else rng.choice(len(target), size=batch_n, replace=False)
            )
            batch_raw = raw_all[indices]
            residual = self.output_scale * batch_raw + self.output_bias - target[indices]
            batch_scaled = scaled[indices]
            gradient = np.zeros_like(self.weights)

            for layer in range(self.depth):
                for qubit in range(self.n_qubits):
                    plus = np.asarray(
                        [
                            self._raw_expectation(
                                row,
                                weight_shift=(layer, qubit, np.pi / 2.0),
                            )
                            for row in batch_scaled
                        ],
                        dtype=float,
                    )
                    minus = np.asarray(
                        [
                            self._raw_expectation(
                                row,
                                weight_shift=(layer, qubit, -np.pi / 2.0),
                            )
                            for row in batch_scaled
                        ],
                        dtype=float,
                    )
                    derivative = 0.5 * (plus - minus)
                    gradient[layer, qubit] = float(
                        np.mean(2.0 * residual * self.output_scale * derivative)
                    )

            gradient = np.clip(gradient, -10.0, 10.0)
            first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
            second_moment = beta2 * second_moment + (1.0 - beta2) * (gradient * gradient)
            corrected_first = first_moment / (1.0 - beta1**step)
            corrected_second = second_moment / (1.0 - beta2**step)
            self.weights -= learning_rate * corrected_first / (
                np.sqrt(corrected_second) + epsilon
            )

            if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
                current_raw = self._raw_batch(scaled)
                current_pred = self.output_scale * current_raw + self.output_bias
                loss_history.append(float(np.mean((current_pred - target) ** 2)))

        final_raw = self._raw_batch(scaled)
        final_readout = np.linalg.lstsq(
            np.column_stack((final_raw, np.ones_like(final_raw))),
            target,
            rcond=None,
        )[0]
        self.output_scale, self.output_bias = float(final_readout[0]), float(final_readout[1])
        final_prediction = self.output_scale * final_raw + self.output_bias
        self._record_circuit_metadata(self.build_circuit(values[-1:]))
        self._fitted = True
        self.fit_report = {
            "training_mode": "position_only",
            "steps": steps,
            "learning_rate": float(learning_rate),
            "batch_size": batch_n,
            "train_rmse": float(np.sqrt(np.mean((final_prediction - target) ** 2))),
            "loss_history": loss_history,
            "parameter_count": int(self.weights.size),
            "statevector_evaluations": int(self.statevector_evaluations),
            "statevector_evaluations_fit": int(self.statevector_evaluations),
            "wall_seconds": float(time.perf_counter() - started),
            "execution": "StatevectorBackend over canonical VQC Circuit IR",
            "last_circuit_sha256": self.last_circuit_sha256,
            "last_circuit_resources": dict(self.last_circuit_resources),
        }
        return self



    def _record_circuit_metadata(self, circuit: Circuit) -> None:
        """Hash and count one representative unshifted circuit, not every shift."""
        self.last_circuit_sha256 = circuit.sha256()
        self.last_circuit_resources = circuit.resources()

    def _trajectory_feature_triplet(
        self,
        scaled_row: np.ndarray,
        *,
        weights: np.ndarray | None = None,
        weight_shift: tuple[int, int, float] | None = None,
        coordinate: int = 0,
    ) -> tuple[float, float, float]:
        """Return the raw expectation and exact first/second input derivatives."""
        if not 0 <= coordinate < self.n_inputs:
            raise ValueError(f"coordinate {coordinate} is out of range")
        base = self._raw_expectation(
            scaled_row, weights=weights, weight_shift=weight_shift
        )
        first = 0.0
        second = 0.0
        for layer in range(self.depth):
            plus_first = self._raw_expectation(
                scaled_row,
                weights=weights,
                input_shift=(layer, coordinate, np.pi / 2.0),
                weight_shift=weight_shift,
            )
            minus_first = self._raw_expectation(
                scaled_row,
                weights=weights,
                input_shift=(layer, coordinate, -np.pi / 2.0),
                weight_shift=weight_shift,
            )
            first += plus_first - minus_first

            plus_second = self._raw_expectation(
                scaled_row,
                weights=weights,
                input_shift=(layer, coordinate, np.pi),
                weight_shift=weight_shift,
            )
            minus_second = self._raw_expectation(
                scaled_row,
                weights=weights,
                input_shift=(layer, coordinate, -np.pi),
                weight_shift=weight_shift,
            )
            second += plus_second - 2.0 * base + minus_second

        for left in range(self.depth):
            for right in range(left + 1, self.depth):
                plus_plus = self._raw_expectation(
                    scaled_row,
                    weights=weights,
                    input_shifts=(
                        (left, coordinate, np.pi / 2.0),
                        (right, coordinate, np.pi / 2.0),
                    ),
                    weight_shift=weight_shift,
                )
                plus_minus = self._raw_expectation(
                    scaled_row,
                    weights=weights,
                    input_shifts=(
                        (left, coordinate, np.pi / 2.0),
                        (right, coordinate, -np.pi / 2.0),
                    ),
                    weight_shift=weight_shift,
                )
                minus_plus = self._raw_expectation(
                    scaled_row,
                    weights=weights,
                    input_shifts=(
                        (left, coordinate, -np.pi / 2.0),
                        (right, coordinate, np.pi / 2.0),
                    ),
                    weight_shift=weight_shift,
                )
                minus_minus = self._raw_expectation(
                    scaled_row,
                    weights=weights,
                    input_shifts=(
                        (left, coordinate, -np.pi / 2.0),
                        (right, coordinate, -np.pi / 2.0),
                    ),
                    weight_shift=weight_shift,
                )
                second += 2.0 * (
                    plus_plus - plus_minus - minus_plus + minus_minus
                )
        return float(base), float(first), float(second)



    def fit_physics_informed(
        self,
        X: Any,
        position: Any,
        velocity: Any,
        acceleration: Any,
        *,
        steps: int = 20,
        learning_rate: float = 0.04,
        batch_size: int = 24,
        seed: int | None = None,
        channel_weights: tuple[float, float, float] = (1.0, 0.5, 0.25),
        time_coordinate: int = 0,
    ) -> DifferentiableQuantumFunction:
        """Jointly fit position, velocity and acceleration with exact circuit derivatives.

        The affine readout is solved by weighted least squares over all three
        channels. Circuit parameters are then updated using parameter-shift
        gradients of the joint objective. This constrains a single learned
        trajectory function and both of its time derivatives to agree with the
        measured development observations. It uses no holdout data and does
        not impose a planted equation or known physical coefficients.
        """
        values = self._matrix(X)
        position_values = np.asarray(position, dtype=float).reshape(-1)
        velocity_values = np.asarray(velocity, dtype=float).reshape(-1)
        acceleration_values = np.asarray(acceleration, dtype=float).reshape(-1)
        expected_shape = (values.shape[0],)
        if any(
            array.shape != expected_shape or not np.all(np.isfinite(array))
            for array in (position_values, velocity_values, acceleration_values)
        ):
            raise ValueError("position, velocity and acceleration must be finite and match X rows")
        if values.shape[0] < 2:
            raise ValueError("at least two finite trajectory rows are required")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if (
            len(channel_weights) != 3
            or any(not np.isfinite(weight) or weight <= 0 for weight in channel_weights)
        ):
            raise ValueError("channel_weights must contain three finite positive values")
        if isinstance(time_coordinate, bool) or not isinstance(time_coordinate, int):
            raise ValueError("time_coordinate must be an integer")
        if not 0 <= time_coordinate < self.n_inputs:
            raise ValueError("time_coordinate is out of range")

        started = time.perf_counter()
        self.statevector_evaluations = 0
        self.input_mean = np.mean(values, axis=0)
        self.input_scale = np.std(values, axis=0)
        self.input_scale = np.where(self.input_scale > 1e-9, self.input_scale, 1.0)
        scaled = (values - self.input_mean) / self.input_scale
        time_scale = float(self.input_scale[time_coordinate])
        target_scales = np.asarray(
            [
                max(float(np.std(position_values)), 1e-8),
                max(float(np.std(velocity_values)), 1e-8),
                max(float(np.std(acceleration_values)), 1e-8),
            ],
            dtype=float,
        )
        channel_factors = np.sqrt(np.asarray(channel_weights, dtype=float)) / target_scales

        rng = np.random.default_rng(self.seed if seed is None else seed)
        self.weights = rng.normal(0.0, 0.15, size=(self.depth, self.n_qubits))
        first_moment = np.zeros_like(self.weights)
        second_moment = np.zeros_like(self.weights)
        beta1, beta2 = 0.9, 0.999
        epsilon = 1e-8
        batch_n = min(batch_size, len(position_values))
        loss_history: list[float] = []

        def features_for_rows(
            rows: np.ndarray,
            *,
            weight_shift: tuple[int, int, float] | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            triplets = [
                self._trajectory_feature_triplet(
                    row,
                    weights=self.weights,
                    weight_shift=weight_shift,
                    coordinate=time_coordinate,
                )
                for row in rows
            ]
            triplet_matrix = np.asarray(triplets, dtype=float)
            return triplet_matrix[:, 0], triplet_matrix[:, 1], triplet_matrix[:, 2]

        def solve_readout(
            raw: np.ndarray,
            first: np.ndarray,
            second: np.ndarray,
        ) -> tuple[float, float]:
            position_design = np.column_stack((raw, np.ones_like(raw))) * channel_factors[0]
            velocity_feature = first / time_scale
            acceleration_feature = second / (time_scale**2)
            velocity_design = np.column_stack(
                (velocity_feature, np.zeros_like(velocity_feature))
            ) * channel_factors[1]
            acceleration_design = np.column_stack(
                (acceleration_feature, np.zeros_like(acceleration_feature))
            ) * channel_factors[2]
            design = np.vstack((position_design, velocity_design, acceleration_design))
            target = np.concatenate(
                (
                    position_values * channel_factors[0],
                    velocity_values * channel_factors[1],
                    acceleration_values * channel_factors[2],
                )
            )
            readout, *_ = np.linalg.lstsq(design, target, rcond=None)
            return float(readout[0]), float(readout[1])

        for step in range(1, steps + 1):
            raw_all, first_all, second_all = features_for_rows(scaled)
            self.output_scale, self.output_bias = solve_readout(
                raw_all,
                first_all,
                second_all,
            )

            indices = (
                np.arange(len(position_values))
                if batch_n == len(position_values)
                else rng.choice(len(position_values), size=batch_n, replace=False)
            )
            selected_raw = raw_all[indices]
            selected_first = first_all[indices]
            selected_second = second_all[indices]
            selected_position = position_values[indices]
            selected_velocity = velocity_values[indices]
            selected_acceleration = acceleration_values[indices]

            position_prediction = self.output_scale * selected_raw + self.output_bias
            velocity_prediction = self.output_scale * selected_first / time_scale
            acceleration_prediction = (
                self.output_scale * selected_second / (time_scale**2)
            )
            position_residual = (
                position_prediction - selected_position
            ) / target_scales[0]
            velocity_residual = (
                velocity_prediction - selected_velocity
            ) / target_scales[1]
            acceleration_residual = (
                acceleration_prediction - selected_acceleration
            ) / target_scales[2]

            batch_scaled = scaled[indices]
            gradient = np.zeros_like(self.weights)
            for layer in range(self.depth):
                for qubit in range(self.n_qubits):
                    plus_raw, plus_first, plus_second = features_for_rows(
                        batch_scaled,
                        weight_shift=(layer, qubit, np.pi / 2.0),
                    )
                    minus_raw, minus_first, minus_second = features_for_rows(
                        batch_scaled,
                        weight_shift=(layer, qubit, -np.pi / 2.0),
                    )
                    derivative_raw = 0.5 * (plus_raw - minus_raw)
                    derivative_first = 0.5 * (plus_first - minus_first)
                    derivative_second = 0.5 * (plus_second - minus_second)

                    gradient[layer, qubit] = 2.0 * (
                        channel_weights[0]
                        * float(np.mean(
                            position_residual
                            * self.output_scale
                            * derivative_raw
                            / target_scales[0]
                        ))
                        + channel_weights[1]
                        * float(np.mean(
                            velocity_residual
                            * self.output_scale
                            * derivative_first
                            / (time_scale * target_scales[1])
                        ))
                        + channel_weights[2]
                        * float(np.mean(
                            acceleration_residual
                            * self.output_scale
                            * derivative_second
                            / (time_scale**2 * target_scales[2])
                        ))
                    )

            gradient = np.clip(gradient, -10.0, 10.0)
            first_moment = beta1 * first_moment + (1.0 - beta1) * gradient
            second_moment = beta2 * second_moment + (1.0 - beta2) * (gradient * gradient)
            corrected_first = first_moment / (1.0 - beta1**step)
            corrected_second = second_moment / (1.0 - beta2**step)
            self.weights -= learning_rate * corrected_first / (
                np.sqrt(corrected_second) + epsilon
            )

            if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
                current_raw, current_first, current_second = features_for_rows(scaled)
                self.output_scale, self.output_bias = solve_readout(
                    current_raw,
                    current_first,
                    current_second,
                )
                position_prediction = self.output_scale * current_raw + self.output_bias
                velocity_prediction = self.output_scale * current_first / time_scale
                acceleration_prediction = self.output_scale * current_second / (time_scale**2)
                loss = (
                    channel_weights[0]
                    * float(np.mean(((position_prediction - position_values) / target_scales[0]) ** 2))
                    + channel_weights[1]
                    * float(np.mean(((velocity_prediction - velocity_values) / target_scales[1]) ** 2))
                    + channel_weights[2]
                    * float(np.mean(((acceleration_prediction - acceleration_values) / target_scales[2]) ** 2))
                )
                loss_history.append(loss)

        final_raw, final_first, final_second = features_for_rows(scaled)
        self.output_scale, self.output_bias = solve_readout(
            final_raw,
            final_first,
            final_second,
        )
        position_prediction = self.output_scale * final_raw + self.output_bias
        velocity_prediction = self.output_scale * final_first / time_scale
        acceleration_prediction = self.output_scale * final_second / (time_scale**2)
        self._record_circuit_metadata(self.build_circuit(values[-1:]))
        self._fitted = True
        self.fit_report = {
            "training_mode": "physics_informed_position_velocity_acceleration",
            "steps": steps,
            "learning_rate": float(learning_rate),
            "batch_size": batch_n,
            "channel_weights": list(map(float, channel_weights)),
            "position_rmse": float(np.sqrt(np.mean((position_prediction - position_values) ** 2))),
            "velocity_rmse": float(np.sqrt(np.mean((velocity_prediction - velocity_values) ** 2))),
            "acceleration_rmse": float(np.sqrt(np.mean((acceleration_prediction - acceleration_values) ** 2))),
            "position_relative_rmse": float(np.sqrt(np.mean((position_prediction - position_values) ** 2)) / target_scales[0]),
            "velocity_relative_rmse": float(np.sqrt(np.mean((velocity_prediction - velocity_values) ** 2)) / target_scales[1]),
            "acceleration_relative_rmse": float(np.sqrt(np.mean((acceleration_prediction - acceleration_values) ** 2)) / target_scales[2]),
            "loss_history": loss_history,
            "parameter_count": int(self.weights.size),
            "statevector_evaluations": int(self.statevector_evaluations),
            "statevector_evaluations_fit": int(self.statevector_evaluations),
            "wall_seconds": float(time.perf_counter() - started),
            "execution": "StatevectorBackend over canonical VQC Circuit IR",
            "last_circuit_sha256": self.last_circuit_sha256,
            "last_circuit_resources": dict(self.last_circuit_resources),
            "holdout_accessed": False,
        }
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the differentiable quantum function before prediction")
        values = self._matrix(X)
        scaled = (values - self.input_mean) / self.input_scale
        raw = self._raw_batch(scaled)
        return self.output_scale * raw + self.output_bias

    def predict_derivative(self, X: Any, coordinate: int) -> np.ndarray:
        """Return the exact input derivative via chained parameter-shift rules."""
        if not self._fitted:
            raise RuntimeError("fit the differentiable quantum function before differentiating")
        if isinstance(coordinate, bool) or not isinstance(coordinate, int):
            raise ValueError("coordinate must be an integer")
        if not 0 <= coordinate < self.n_inputs:
            raise ValueError(f"coordinate {coordinate} is out of range")
        values = self._matrix(X)
        scaled = (values - self.input_mean) / self.input_scale
        output = np.zeros(len(values), dtype=float)

        for row_index, row in enumerate(scaled):
            derivative = 0.0
            for layer in range(self.depth):
                plus = self._raw_expectation(
                    row,
                    input_shift=(layer, coordinate, np.pi / 2.0),
                )
                minus = self._raw_expectation(
                    row,
                    input_shift=(layer, coordinate, -np.pi / 2.0),
                )
                # RY uses angle 2*z. The chain factor of two cancels
                # the 1/2 in the standard parameter-shift identity.
                derivative += plus - minus
            output[row_index] = (
                self.output_scale * derivative / self.input_scale[coordinate]
            )
        return output

    def predict_second_derivative(self, X: Any, coordinate: int) -> np.ndarray:
        """Return the exact second input derivative via first- and mixed shifts.

        For each re-uploaded RY angle theta_j=2 z, the diagonal second-order
        contribution is f(theta_j+pi)-2f(theta_j)+f(theta_j-pi). For each pair
        of distinct re-upload gates, the mixed four-point shift contributes
        twice the alternating sum. This is the exact chain rule for this
        gate-separated encoding, not a finite-difference approximation.
        """
        if not self._fitted:
            raise RuntimeError("fit the differentiable quantum function before differentiating")
        if isinstance(coordinate, bool) or not isinstance(coordinate, int):
            raise ValueError("coordinate must be an integer")
        if not 0 <= coordinate < self.n_inputs:
            raise ValueError(f"coordinate {coordinate} is out of range")
        values = self._matrix(X)
        scaled = (values - self.input_mean) / self.input_scale
        output = np.zeros(len(values), dtype=float)

        for row_index, row in enumerate(scaled):
            base = self._raw_expectation(row)
            second = 0.0
            for layer in range(self.depth):
                plus = self._raw_expectation(
                    row,
                    input_shift=(layer, coordinate, np.pi),
                )
                minus = self._raw_expectation(
                    row,
                    input_shift=(layer, coordinate, -np.pi),
                )
                second += plus - 2.0 * base + minus

            for left in range(self.depth):
                for right in range(left + 1, self.depth):
                    plus_plus = self._raw_expectation(
                        row,
                        input_shifts=(
                            (left, coordinate, np.pi / 2.0),
                            (right, coordinate, np.pi / 2.0),
                        ),
                    )
                    plus_minus = self._raw_expectation(
                        row,
                        input_shifts=(
                            (left, coordinate, np.pi / 2.0),
                            (right, coordinate, -np.pi / 2.0),
                        ),
                    )
                    minus_plus = self._raw_expectation(
                        row,
                        input_shifts=(
                            (left, coordinate, -np.pi / 2.0),
                            (right, coordinate, np.pi / 2.0),
                        ),
                    )
                    minus_minus = self._raw_expectation(
                        row,
                        input_shifts=(
                            (left, coordinate, -np.pi / 2.0),
                            (right, coordinate, -np.pi / 2.0),
                        ),
                    )
                    second += 2.0 * (
                        plus_plus - plus_minus - minus_plus + minus_minus
                    )

            output[row_index] = (
                self.output_scale * second / (self.input_scale[coordinate] ** 2)
            )
        return output


class DifferentiableQuantumEquationProposer:
    """DQC function regression followed by sparse symbolic distillation.

    The statevector circuit learns the measured derivative on development
    observations. A classical Boolean-GP support search then distils that
    learned function into the shared equation term library. APEDP remains the
    independent authority for holdout forward validation and structural verdicts.
    """

    def __init__(
        self,
        *,
        depth: int = 2,
        n_qubits: int | None = None,
        fit_steps: int = 60,
        batch_size: int = 64,
        learning_rate: float = 0.04,
    ) -> None:
        if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        if isinstance(fit_steps, bool) or not isinstance(fit_steps, int) or fit_steps < 1:
            raise ValueError("fit_steps must be a positive integer")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.depth = depth
        self.n_qubits = n_qubits
        self.fit_steps = fit_steps
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)

    def run_task(self, task: Any, *, seed: int = 0, budget: int | None = None) -> ArmResult:
        """Fit and distil on development data; refit the selected support on observations.

        The DQC model proposes a smooth function. It is not the final scientific
        equation and must not supply the coefficients that APEDP later tests.
        Boolean-GP distillation selects a support on the DQC predictions; a
        separate, reserved development-only objective fit then estimates the
        reported coefficients against the original measured derivative.
        """
        started = time.perf_counter()
        fit_budget = task.budget if budget is None else budget
        if isinstance(fit_budget, bool) or not isinstance(fit_budget, int):
            raise ValueError("budget must be a positive integer")
        if fit_budget < 2:
            raise ValueError("budget must be at least 2: one distillation fit and one observed-data refit")

        model = DifferentiableQuantumFunction(
            task.dev_states.shape[1],
            n_qubits=self.n_qubits,
            depth=self.depth,
            seed=seed,
        )
        model.fit(
            task.dev_states,
            task.dev_target,
            steps=self.fit_steps,
            learning_rate=self.learning_rate,
            batch_size=self.batch_size,
            seed=seed,
        )
        fit_statevector_evaluations = int(model.fit_report["statevector_evaluations"])
        smoothed_target = model.predict(task.dev_states)
        model.fit_report["statevector_evaluations_total"] = int(model.statevector_evaluations)
        model.fit_report["last_circuit_sha256"] = model.last_circuit_sha256
        model.fit_report["last_circuit_resources"] = dict(model.last_circuit_resources)

        distillation_objective = SupportObjective(
            task.library,
            task.library.design_matrix(task.dev_states),
            smoothed_target,
            penalty=task.penalty,
            budget=fit_budget - 1,
        )
        rng = np.random.default_rng(seed + 1)
        distillation_detail: dict[str, Any] = {}
        status = SEARCHED
        reason = ""
        try:
            distillation_detail = boolean_gp(distillation_objective, rng)
        except (ArmAbstained, BudgetExhausted) as exc:
            status, reason = ABSTAINED, f"symbolic distillation could not complete: {exc}"

        selected = distillation_objective.best if status == SEARCHED else None
        if selected is None:
            status, reason = ABSTAINED, reason or "symbolic distillation returned no scored support"
            elapsed = time.perf_counter() - started
            return ArmResult(
                arm="dqc_symbolic_distill",
                status=status,
                reason=reason,
                best=None,
                evaluations=distillation_objective.evaluations,
                budget=fit_budget,
                seconds=elapsed,
                detail={
                    "proposer": "DQC function regression + Boolean-GP symbolic distillation",
                    "dqc_fit": dict(model.fit_report),
                    "symbolic_distillation": distillation_detail,
                    "distillation_target": "DQC-predicted development derivative",
                    "observed_data_refit": "not reached",
                    "holdout_accessed": False,
                    "objective_fits_accounted": int(distillation_objective.evaluations),
                },
            )

        # Critical separation: the circuit only chooses a support. The final
        # coefficient vector is estimated on the original observed derivative,
        # not on the circuit's own fitted predictions.
        observed_objective: SupportObjective = task.objective(budget=1)
        observed_fit = observed_objective.evaluate(selected.support)
        total_fits = distillation_objective.evaluations + observed_objective.evaluations
        if total_fits > fit_budget:
            raise AssertionError("DQC proposer exceeded its combined objective-fit budget")

        elapsed = time.perf_counter() - started
        return ArmResult(
            arm="dqc_symbolic_distill",
            status=SEARCHED,
            reason="",
            best=observed_fit,
            evaluations=total_fits,
            budget=fit_budget,
            seconds=elapsed,
            detail={
                "proposer": "DQC function regression + Boolean-GP support distillation + observed-data refit",
                "dqc_fit": dict(model.fit_report),
                "symbolic_distillation": distillation_detail,
                "distillation_target": "DQC-predicted development derivative",
                "final_coefficient_target": "original observed development derivative",
                "selected_support": [task.library.names[index] for index in selected.support],
                "distillation_objective": float(selected.objective),
                "observed_refit_objective": float(observed_fit.objective),
                "distillation_fits": int(distillation_objective.evaluations),
                "observed_data_refit_fits": int(observed_objective.evaluations),
                "objective_fits_accounted": int(total_fits),
                "holdout_accessed": False,
            },
        )




class DifferentiableQuantumTrajectoryEquationProposer:
    """QMoD-style trajectory model with circuit-derived first and second derivatives.

    The circuit learns x(t; x0, v0) from development trajectories. Its exact
    parameter-shift derivatives yield v=dx/dt and a=d2x/dt2 without finite
    differences. A symbolic proposer distils the acceleration law in (x, v);
    the final coefficients are refitted against the original observed
    development derivative and sent to APEDP for independent adjudication.
    """

    def __init__(
        self,
        *,
        trajectory_count: int = 4,
        trajectory_length: int = 240,
        n_qubits: int = 3,
        depth: int = 2,
        fit_steps: int = 40,
        batch_size: int = 64,
        learning_rate: float = 0.04,
        physics_informed: bool = False,
    ) -> None:
        if not isinstance(physics_informed, bool):
            raise ValueError("physics_informed must be boolean")
        for name, value in (
            ("trajectory_count", trajectory_count),
            ("trajectory_length", trajectory_length),
            ("n_qubits", n_qubits),
            ("depth", depth),
            ("fit_steps", fit_steps),
            ("batch_size", batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if trajectory_length < 2:
            raise ValueError("trajectory_length must be at least 2")
        if n_qubits < 3:
            raise ValueError("n_qubits must be at least 3 for (time, x0, v0) inputs")
        if n_qubits > 12:
            raise ValueError("the dense trajectory circuit tier is capped at 12 qubits")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        self.trajectory_count = trajectory_count
        self.trajectory_length = trajectory_length
        self.n_qubits = n_qubits
        self.depth = depth
        self.fit_steps = fit_steps
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)
        self.physics_informed = physics_informed

    def run_task(self, task: Any, *, seed: int = 0, budget: int | None = None) -> ArmResult:
        """Fit trajectory slices from development data only, then distil an ODE law."""
        started = time.perf_counter()
        fit_budget = task.budget if budget is None else budget
        if isinstance(fit_budget, bool) or not isinstance(fit_budget, int):
            raise ValueError("budget must be a positive integer")
        if fit_budget < 2:
            raise ValueError("budget must be at least 2 for distillation and observed-data refit")
        if task.dev_states.ndim != 2 or task.dev_states.shape[1] != 2:
            raise ValueError("trajectory proposer requires two-state development trajectories")
        expected_rows = self.trajectory_count * self.trajectory_length
        if task.dev_states.shape[0] != expected_rows:
            raise ValueError(
                f"expected {expected_rows} development rows from "
                f"{self.trajectory_count} trajectories x {self.trajectory_length}, "
                f"got {task.dev_states.shape[0]}"
            )
        if not np.isfinite(task.dt) or task.dt <= 0:
            raise ValueError("task.dt must be finite and positive")

        times = np.tile(np.arange(self.trajectory_length, dtype=float) * task.dt, self.trajectory_count)
        starts = task.dev_states[
            np.arange(self.trajectory_count, dtype=int) * self.trajectory_length
        ]
        initial_conditions = np.repeat(starts, self.trajectory_length, axis=0)
        inputs = np.column_stack((times, initial_conditions))
        model = DifferentiableQuantumFunction(
            n_inputs=3,
            n_qubits=self.n_qubits,
            depth=self.depth,
            seed=seed,
        )
        if self.physics_informed:
            model.fit_physics_informed(
                inputs,
                task.dev_states[:, 0],
                task.dev_states[:, 1],
                task.dev_target,
                steps=self.fit_steps,
                learning_rate=self.learning_rate,
                batch_size=self.batch_size,
                seed=seed,
                time_coordinate=0,
            )
        else:
            model.fit(
                inputs,
                task.dev_states[:, 0],
                steps=self.fit_steps,
                learning_rate=self.learning_rate,
                batch_size=self.batch_size,
                seed=seed,
            )

        fit_statevector_evaluations = int(model.fit_report["statevector_evaluations"])
        x_predicted = model.predict(inputs)
        v_predicted = model.predict_derivative(inputs, 0)
        acceleration_predicted = model.predict_second_derivative(inputs, 0)
        model.fit_report["statevector_evaluations_total"] = int(model.statevector_evaluations)
        model.fit_report["statevector_evaluations_fit"] = fit_statevector_evaluations
        model.fit_report["last_circuit_sha256"] = model.last_circuit_sha256
        model.fit_report["last_circuit_resources"] = dict(model.last_circuit_resources)
        predicted_states = np.column_stack((x_predicted, v_predicted))
        prediction_is_finite = bool(
            np.all(np.isfinite(predicted_states))
            and np.all(np.isfinite(acceleration_predicted))
        )
        if prediction_is_finite:
            position_error = x_predicted - task.dev_states[:, 0]
            velocity_error = v_predicted - task.dev_states[:, 1]
            acceleration_error = acceleration_predicted - task.dev_target
            prediction_diagnostics = {
                "position_rmse": float(np.sqrt(np.mean(position_error**2))),
                "velocity_rmse": float(np.sqrt(np.mean(velocity_error**2))),
                "acceleration_rmse": float(np.sqrt(np.mean(acceleration_error**2))),
                "position_relative_rmse": float(
                    np.sqrt(np.mean(position_error**2))
                    / max(float(np.std(task.dev_states[:, 0])), 1e-12)
                ),
                "velocity_relative_rmse": float(
                    np.sqrt(np.mean(velocity_error**2))
                    / max(float(np.std(task.dev_states[:, 1])), 1e-12)
                ),
                "acceleration_relative_rmse": float(
                    np.sqrt(np.mean(acceleration_error**2))
                    / max(float(np.std(task.dev_target)), 1e-12)
                ),
            }
        else:
            prediction_diagnostics = {
                "position_rmse": None,
                "velocity_rmse": None,
                "acceleration_rmse": None,
                "position_relative_rmse": None,
                "velocity_relative_rmse": None,
                "acceleration_relative_rmse": None,
            }
        if not prediction_is_finite:
            return ArmResult(
                arm="dqc_trajectory_symbolic_distill",
                status=ABSTAINED,
                reason="circuit-derived trajectory or derivatives were non-finite",
                best=None,
                evaluations=0,
                budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={
                    "dqc_fit": dict(model.fit_report),
                    "trajectory_prediction_diagnostics": prediction_diagnostics,
                    "holdout_accessed": False,
                    "derivative_method": "parameter shift",
                    "training_mode": model.fit_report.get("training_mode", "position_only"),
                },
            )

        distillation_objective = SupportObjective(
            task.library,
            task.library.design_matrix(predicted_states),
            acceleration_predicted,
            penalty=task.penalty,
            budget=fit_budget - 1,
        )
        distillation_detail: dict[str, Any] = {}
        status = SEARCHED
        reason = ""
        try:
            distillation_detail = boolean_gp(
                distillation_objective,
                np.random.default_rng(seed + 1),
            )
        except (ArmAbstained, BudgetExhausted) as exc:
            status, reason = ABSTAINED, f"trajectory-law distillation could not complete: {exc}"

        selected = distillation_objective.best if status == SEARCHED else None
        if selected is None:
            status, reason = ABSTAINED, reason or "trajectory-law distillation returned no support"
            return ArmResult(
                arm="dqc_trajectory_symbolic_distill",
                status=status,
                reason=reason,
                best=None,
                evaluations=distillation_objective.evaluations,
                budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={
                    "dqc_fit": dict(model.fit_report),
                    "trajectory_prediction_diagnostics": prediction_diagnostics,
                    "symbolic_distillation": distillation_detail,
                    "holdout_accessed": False,
                    "derivative_method": "parameter shift",
                },
            )

        observed_objective: SupportObjective = task.objective(budget=1)
        observed_fit = observed_objective.evaluate(selected.support)
        total_fits = distillation_objective.evaluations + observed_objective.evaluations
        if total_fits > fit_budget:
            raise AssertionError("trajectory proposer exceeded its objective-fit budget")

        return ArmResult(
            arm="dqc_trajectory_symbolic_distill",
            status=SEARCHED,
            reason="",
            best=observed_fit,
            evaluations=total_fits,
            budget=fit_budget,
            seconds=time.perf_counter() - started,
            detail={
                "proposer": "DQC trajectory fit + parameter-shift derivatives + Boolean-GP distillation",
                "dqc_fit": dict(model.fit_report),
                "trajectory_prediction_diagnostics": prediction_diagnostics,
                "symbolic_distillation": distillation_detail,
                "trajectory_count": self.trajectory_count,
                "trajectory_length": self.trajectory_length,
                "derivative_method": "analytic first- and second-order parameter shift",
                "training_mode": model.fit_report.get("training_mode", "position_only"),
                "support_target": "circuit-derived acceleration",
                "coefficient_target": "original observed development acceleration",
                "selected_support": [task.library.names[index] for index in selected.support],
                "distillation_fits": int(distillation_objective.evaluations),
                "observed_data_refit_fits": int(observed_objective.evaluations),
                "objective_fits_accounted": int(total_fits),
                "holdout_accessed": False,
            },
        )





class DifferentiableQuantumPhysicsInformedTrajectoryEquationProposer(
    DifferentiableQuantumTrajectoryEquationProposer
):
    """Trajectory DQC trained jointly on observed position, velocity and acceleration.

    This is an experimental alternative to the position-only trajectory proposer.
    The existing class default and its benchmark arm remain unchanged.
    """

    def __init__(
        self,
        *,
        trajectory_count: int = 4,
        trajectory_length: int = 240,
        n_qubits: int = 3,
        depth: int = 2,
        fit_steps: int = 20,
        batch_size: int = 24,
        learning_rate: float = 0.04,
    ) -> None:
        super().__init__(
            trajectory_count=trajectory_count,
            trajectory_length=trajectory_length,
            n_qubits=n_qubits,
            depth=depth,
            fit_steps=fit_steps,
            batch_size=batch_size,
            learning_rate=learning_rate,
            physics_informed=True,
        )


class DifferentiableQuantumCandidateProposer(ProposerBase):
    """Expose the DQC equation proposer through APEDP's standard proposal API.

    Measured derivatives must be supplied explicitly. The adapter does not
    silently estimate them with finite differences. It proposes one law and
    never adjudicates it; the receiving APEDP referee remains the authority.
    """

    def __init__(
        self,
        *,
        library: Any,
        penalty: float = 0.002,
        fit_budget: int = 256,
        seed: int = 0,
        depth: int = 2,
        n_qubits: int | None = None,
        fit_steps: int = 60,
        batch_size: int = 64,
        learning_rate: float = 0.04,
    ) -> None:
        if isinstance(fit_budget, bool) or not isinstance(fit_budget, int) or fit_budget < 2:
            raise ValueError("fit_budget must be an integer >= 2")
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("penalty must be finite and non-negative")
        self.library = library
        self.penalty = float(penalty)
        self.fit_budget = fit_budget
        self.seed = int(seed)
        self.depth = depth
        self.n_qubits = n_qubits
        self.fit_steps = fit_steps
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)

    @property
    def proposer_id(self) -> str:
        return "differentiable_quantum_equation"

    def fit_and_propose(
        self,
        X: np.ndarray,
        dX: np.ndarray | None = None,
        variable_names: list[str] | None = None,
        *,
        target_column: int = 0,
        **kwargs: Any,
    ) -> list[CandidateProposal]:
        states = np.asarray(X, dtype=float)
        if states.ndim != 2 or not np.all(np.isfinite(states)):
            raise ValueError("X must be a finite two-dimensional state matrix")
        if dX is None:
            raise ValueError(
                "DQC equation discovery requires measured derivatives in dX; "
                "finite-difference targets are not inferred implicitly"
            )
        derivatives = np.asarray(dX, dtype=float)
        if derivatives.ndim == 1:
            if target_column != 0:
                raise ValueError("a one-dimensional dX only supports target_column=0")
            target = derivatives
        elif derivatives.ndim == 2:
            if not 0 <= target_column < derivatives.shape[1]:
                raise ValueError(f"target_column {target_column} is out of range for dX")
            target = derivatives[:, target_column]
        else:
            raise ValueError("dX must be a one- or two-dimensional derivative array")
        if target.shape != (states.shape[0],) or not np.all(np.isfinite(target)):
            raise ValueError("selected measured derivative must be finite and match X rows")

        names = (
            [f"x{index}" for index in range(states.shape[1])]
            if variable_names is None
            else list(variable_names)
        )
        if len(names) != states.shape[1] or len(set(names)) != len(names):
            raise ValueError("variable_names must be unique and match the state dimension")
        if not 0 <= target_column < states.shape[1]:
            raise ValueError(f"target_column {target_column} is out of range for X")

        class _DevelopmentTask:
            """Only development observations and the budgeted objective are exposed."""

            def __init__(self) -> None:
                self.library = self_library
                self.dev_states = states
                self.dev_target = target
                self.penalty = penalty_value
                self.budget = budget

            def objective(self, *, budget: int | None = None) -> SupportObjective:
                return SupportObjective(
                    self.library,
                    self.library.design_matrix(self.dev_states),
                    self.dev_target,
                    penalty=penalty_value,
                    budget=self.budget if budget is None else budget,
                )

        self_library = self.library
        budget = self.fit_budget
        penalty_value = self.penalty
        task = _DevelopmentTask()
        result = DifferentiableQuantumEquationProposer(
            depth=self.depth,
            n_qubits=self.n_qubits,
            fit_steps=self.fit_steps,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
        ).run_task(task, seed=self.seed, budget=self.fit_budget)
        if result.best is None or result.status != SEARCHED:
            return []

        best = result.best
        formula = self.library.render(
            best.support,
            best.coefficients,
            lhs=f"d({names[target_column]})/dt",
        )
        support = list(best.support)
        coefficients = [float(value) for value in best.coefficients]
        library = self.library

        def compute_score(frame: pd.DataFrame) -> np.ndarray:
            values = np.asarray(frame.to_numpy(dtype=float), dtype=float)
            if values.ndim != 2:
                raise ValueError("candidate scoring expects a two-dimensional state frame")
            design = library.design_matrix(values)
            return library.select(design, support) @ np.asarray(coefficients, dtype=float)

        return [
            CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id=f"dqc_{zlib.crc32(formula.encode()) % 10**8}",
                formula=formula,
                strategy_archetype=StrategyArchetype.DYNAMICAL_SYSTEM,
                declared_scale_invariant=False,
                declared_nominal_dependencies=tuple(names),
                compute_score=compute_score,
                parameters={
                    "support": [self.library.names[index] for index in support],
                    "coefficients": coefficients,
                    "objective": float(best.objective),
                    "residual": float(best.residual),
                },
                metadata={
                    "method": "dqc_symbolic_distillation",
                    "evaluations": result.evaluations,
                    "budget": result.budget,
                    "dqc_fit": dict(result.detail.get("dqc_fit", {})),
                    "execution": "classical statevector simulation through canonical VQC Circuit IR",
                    "holdout_accessed": False,
                },
            )
        ]

class DifferentiableQuantumTrajectoryCandidateProposer(ProposerBase):
    """Expose the trajectory-based DQC proposer through APEDP's proposal API.

    Input rows must be concatenated complete trajectories in a declared order.
    No trajectory boundaries are inferred from the data. The two state columns
    are (position, velocity), and measured derivatives must be supplied as
    (velocity, acceleration). The trajectory model's circuit-derived
    derivatives select the symbolic support; final coefficients are refitted
    against the supplied measured acceleration.
    """

    def __init__(
        self,
        *,
        library: Any,
        dt: float,
        trajectory_count: int,
        trajectory_length: int,
        penalty: float = 0.002,
        fit_budget: int = 256,
        seed: int = 0,
        n_qubits: int = 3,
        depth: int = 2,
        fit_steps: int = 40,
        batch_size: int = 64,
        learning_rate: float = 0.04,
    ) -> None:
        for name, value in (
            ("trajectory_count", trajectory_count),
            ("trajectory_length", trajectory_length),
            ("fit_budget", fit_budget),
            ("n_qubits", n_qubits),
            ("depth", depth),
            ("fit_steps", fit_steps),
            ("batch_size", batch_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if trajectory_count < 1:
            raise ValueError("trajectory_count must be positive")
        if trajectory_length < 2:
            raise ValueError("trajectory_length must be at least 2")
        if fit_budget < 2:
            raise ValueError("fit_budget must be at least 2")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError("penalty must be finite and non-negative")
        if n_qubits < 3 or n_qubits > 12:
            raise ValueError("n_qubits must be between 3 and 12")
        if depth < 1 or fit_steps < 1 or batch_size < 1:
            raise ValueError("depth, fit_steps, and batch_size must be positive")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")

        self.library = library
        self.dt = float(dt)
        self.trajectory_count = trajectory_count
        self.trajectory_length = trajectory_length
        self.penalty = float(penalty)
        self.fit_budget = fit_budget
        self.seed = int(seed)
        self.n_qubits = n_qubits
        self.depth = depth
        self.fit_steps = fit_steps
        self.batch_size = batch_size
        self.learning_rate = float(learning_rate)

    @property
    def proposer_id(self) -> str:
        return "differentiable_quantum_trajectory_equation"

    def fit_and_propose(
        self,
        X: np.ndarray,
        dX: np.ndarray | None = None,
        variable_names: list[str] | None = None,
        *,
        target_column: int = 1,
        **kwargs: Any,
    ) -> list[CandidateProposal]:
        states = np.asarray(X, dtype=float)
        expected_rows = self.trajectory_count * self.trajectory_length
        if states.shape != (expected_rows, 2) or not np.all(np.isfinite(states)):
            raise ValueError(
                f"X must be a finite matrix of shape ({expected_rows}, 2) "
                "containing complete ordered (position, velocity) trajectories"
            )
        if dX is None:
            raise ValueError(
                "trajectory DQC requires measured derivative pairs (velocity, acceleration)"
            )
        derivatives = np.asarray(dX, dtype=float)
        if derivatives.shape != (expected_rows, 2) or not np.all(np.isfinite(derivatives)):
            raise ValueError(
                f"dX must be a finite matrix of shape ({expected_rows}, 2) "
                "with columns (velocity, acceleration)"
            )
        if target_column != 1:
            raise ValueError("trajectory DQC discovers acceleration and requires target_column=1")

        names = ["x", "v"] if variable_names is None else list(variable_names)
        if len(names) != 2 or len(set(names)) != 2:
            raise ValueError("variable_names must contain unique position and velocity names")

        class _DevelopmentTrajectoryTask:
            """Only ordered development trajectories and measured derivatives."""

            def __init__(self) -> None:
                self.library = library
                self.dev_states = states
                self.dev_target = derivatives[:, 1]
                self.dt = dt_value
                self.penalty = penalty_value
                self.budget = budget_value

            def objective(self, *, budget: int | None = None) -> SupportObjective:
                return SupportObjective(
                    self.library,
                    self.library.design_matrix(self.dev_states),
                    self.dev_target,
                    penalty=penalty_value,
                    budget=self.budget if budget is None else budget,
                )

        library = self.library
        dt_value = self.dt
        budget_value = self.fit_budget
        penalty_value = self.penalty
        task = _DevelopmentTrajectoryTask()
        result = DifferentiableQuantumTrajectoryEquationProposer(
            trajectory_count=self.trajectory_count,
            trajectory_length=self.trajectory_length,
            n_qubits=self.n_qubits,
            depth=self.depth,
            fit_steps=self.fit_steps,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
        ).run_task(task, seed=self.seed, budget=self.fit_budget)
        if result.best is None or result.status != SEARCHED:
            return []

        best = result.best
        formula = self.library.render(
            best.support,
            best.coefficients,
            lhs=f"d({names[1]})/dt",
        )
        support = list(best.support)
        coefficients = [float(value) for value in best.coefficients]
        library = self.library

        def compute_score(frame: pd.DataFrame) -> np.ndarray:
            values = np.asarray(frame.to_numpy(dtype=float), dtype=float)
            if values.ndim != 2 or values.shape[1] != 2:
                raise ValueError("trajectory candidate scoring expects a two-state frame")
            design = library.design_matrix(values)
            return library.select(design, support) @ np.asarray(coefficients, dtype=float)

        return [
            CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id=f"dqc_traj_{zlib.crc32(formula.encode()) % 10**8}",
                formula=formula,
                strategy_archetype=StrategyArchetype.DYNAMICAL_SYSTEM,
                declared_scale_invariant=False,
                declared_nominal_dependencies=tuple(names),
                compute_score=compute_score,
                parameters={
                    "support": [self.library.names[index] for index in support],
                    "coefficients": coefficients,
                    "objective": float(best.objective),
                    "residual": float(best.residual),
                },
                metadata={
                    "method": "dqc_trajectory_parameter_shift_distillation",
                    "evaluations": result.evaluations,
                    "budget": result.budget,
                    "trajectory_count": self.trajectory_count,
                    "trajectory_length": self.trajectory_length,
                    "dt": self.dt,
                    "derivative_method": "analytic first- and second-order parameter shift",
                    "dqc_fit": dict(result.detail.get("dqc_fit", {})),
                    "trajectory_prediction_diagnostics": dict(
                        result.detail.get("trajectory_prediction_diagnostics", {})
                    ),
                    "execution": "classical statevector simulation through canonical VQC Circuit IR",
                    "holdout_accessed": False,
                },
            )
        ]


__all__ = [
    "DifferentiableQuantumCandidateProposer",
    "DifferentiableQuantumEquationProposer",
    "DifferentiableQuantumTrajectoryCandidateProposer",
    "DifferentiableQuantumPhysicsInformedTrajectoryEquationProposer",
    "DifferentiableQuantumFunction",
    "DifferentiableQuantumTrajectoryEquationProposer",
]
