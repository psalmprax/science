"""Matched-capacity classical random-Fourier trajectory controls for QED-004.

The same seven-feature map is used in position-only and joint position /
velocity / acceleration modes. Gaussian frequencies and phases are fixed after
seeding; the seven readout weights and intercept are the eight fitted
parameters. Derivatives are analytic derivatives of the same feature map.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from apedp_dyn.qed.arms import (
    ABSTAINED,
    SEARCHED,
    ArmAbstained,
    ArmResult,
    boolean_gp,
)
from apedp_dyn.qed.objective import BudgetExhausted, SupportObjective


class RandomFourierTrajectoryModel:
    """RFF approximation to x(t; x0, v0), with analytic time derivatives."""

    def __init__(
        self,
        *,
        n_features: int = 7,
        gamma: float = 0.75,
        ridge: float = 1e-4,
        seed: int = 0,
    ) -> None:
        if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
            raise ValueError("n_features must be a positive integer")
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if not np.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and non-negative")
        self.n_features = n_features
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.seed = int(seed)
        self.input_mean = np.zeros(3, dtype=float)
        self.input_scale = np.ones(3, dtype=float)
        self.frequencies = np.empty((3, n_features), dtype=float)
        self.phases = np.empty(n_features, dtype=float)
        self.readout = np.zeros(n_features + 1, dtype=float)
        self._fitted = False
        self.feature_rows_evaluated = 0
        self.fit_report: dict[str, Any] = {}

    @staticmethod
    def _matrix(values: Any) -> np.ndarray:
        matrix = np.asarray(values, dtype=float)
        if matrix.ndim != 2 or matrix.shape[1] != 3:
            raise ValueError(f"trajectory inputs must have shape (N, 3), got {matrix.shape}")
        if matrix.shape[0] < 2 or not np.all(np.isfinite(matrix)):
            raise ValueError("trajectory inputs must contain at least two finite rows")
        return matrix

    def _feature_triplet(
        self, values: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return position, first-time-derivative and second-time-derivative features."""
        self.feature_rows_evaluated += int(values.shape[0])
        scaled = (values - self.input_mean) / self.input_scale
        angles = scaled @ self.frequencies + self.phases
        amplitude = np.sqrt(2.0 / self.n_features)
        omega_t = self.frequencies[0] / self.input_scale[0]
        position = amplitude * np.cos(angles)
        velocity = -amplitude * np.sin(angles) * omega_t[None, :]
        acceleration = -amplitude * np.cos(angles) * (omega_t[None, :] ** 2)
        return position, velocity, acceleration

    def fit(
        self,
        X: Any,
        position: Any,
        *,
        velocity: Any | None = None,
        acceleration: Any | None = None,
        channel_weights: tuple[float, float, float] = (1.0, 0.5, 0.25),
    ) -> "RandomFourierTrajectoryModel":
        """Fit position only, or jointly fit position and both measured derivatives."""
        started = time.perf_counter()
        values = self._matrix(X)
        position_values = np.asarray(position, dtype=float).reshape(-1)
        if position_values.shape != (len(values),) or not np.all(np.isfinite(position_values)):
            raise ValueError("position must be finite and contain one value per input row")
        physics_informed = velocity is not None or acceleration is not None
        if physics_informed and (velocity is None or acceleration is None):
            raise ValueError("physics-informed RFF requires both velocity and acceleration")
        if len(channel_weights) != 3 or any(
            not np.isfinite(weight) or weight <= 0 for weight in channel_weights
        ):
            raise ValueError("channel_weights must contain three finite positive values")

        velocity_values = acceleration_values = None
        if physics_informed:
            velocity_values = np.asarray(velocity, dtype=float).reshape(-1)
            acceleration_values = np.asarray(acceleration, dtype=float).reshape(-1)
            if any(
                array.shape != (len(values),) or not np.all(np.isfinite(array))
                for array in (velocity_values, acceleration_values)
            ):
                raise ValueError("velocity and acceleration must be finite and match X rows")

        self.feature_rows_evaluated = 0
        self.input_mean = np.mean(values, axis=0)
        self.input_scale = np.std(values, axis=0)
        self.input_scale = np.where(self.input_scale > 1e-9, self.input_scale, 1.0)
        rng = np.random.default_rng(self.seed)
        self.frequencies = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 * self.gamma),
            size=(3, self.n_features),
        )
        self.phases = rng.uniform(-np.pi, np.pi, size=self.n_features)

        position_features, velocity_features, acceleration_features = self._feature_triplet(values)
        zero = np.zeros(len(values), dtype=float)
        position_design = np.column_stack((position_features, np.ones(len(values)))
        )
        if physics_informed:
            assert velocity_values is not None and acceleration_values is not None
            target_scales = np.asarray(
                [
                    max(float(np.std(position_values)), 1e-8),
                    max(float(np.std(velocity_values)), 1e-8),
                    max(float(np.std(acceleration_values)), 1e-8),
                ],
                dtype=float,
            )
            factors = np.sqrt(np.asarray(channel_weights, dtype=float)) / target_scales
            velocity_design = np.column_stack((velocity_features, zero))
            acceleration_design = np.column_stack((acceleration_features, zero))
            design = np.vstack(
                (
                    position_design * factors[0],
                    velocity_design * factors[1],
                    acceleration_design * factors[2],
                )
            )
            target = np.concatenate(
                (
                    position_values * factors[0],
                    velocity_values * factors[1],
                    acceleration_values * factors[2],
                )
            )
            training_mode = "physics_informed_position_velocity_acceleration"
        else:
            design = position_design
            target = position_values
            training_mode = "position_only"

        penalty = np.eye(self.n_features + 1, dtype=float) * self.ridge
        penalty[-1, -1] = 0.0
        gram = design.T @ design + penalty
        rhs = design.T @ target
        solver = "solve"
        try:
            self.readout = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            self.readout, *_ = np.linalg.lstsq(gram, rhs, rcond=None)
            solver = "lstsq_fallback"
        if not np.all(np.isfinite(self.readout)):
            raise FloatingPointError("RFF trajectory readout is non-finite")

        pos_pred = position_design @ self.readout
        report: dict[str, Any] = {
            "training_mode": training_mode,
            "n_features": self.n_features,
            "gamma": self.gamma,
            "ridge": self.ridge,
            "trainable_parameter_count": int(self.readout.size),
            "fixed_random_parameter_count": int(self.frequencies.size + self.phases.size),
            "solver": solver,
            "position_rmse": float(np.sqrt(np.mean((pos_pred - position_values) ** 2))),
            "feature_rows_evaluated_fit": int(self.feature_rows_evaluated),
            "wall_seconds": float(time.perf_counter() - started),
            "feature_map": "sqrt(2/m) cos(normalized_input @ Gaussian_frequency + uniform_phase)",
            "holdout_accessed": False,
        }
        if physics_informed:
            assert velocity_values is not None and acceleration_values is not None
            vel_pred = velocity_features @ self.readout[:-1]
            acc_pred = acceleration_features @ self.readout[:-1]
            report.update(
                {
                    "velocity_rmse": float(np.sqrt(np.mean((vel_pred - velocity_values) ** 2))),
                    "acceleration_rmse": float(np.sqrt(np.mean((acc_pred - acceleration_values) ** 2))),
                    "channel_weights": list(channel_weights),
                }
            )
        self.fit_report = report
        self._fitted = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the RandomFourierTrajectoryModel before prediction")
        features, _first, _second = self._feature_triplet(self._matrix(X))
        result = features @ self.readout[:-1] + self.readout[-1]
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("RFF trajectory prediction is non-finite")
        return result

    def predict_time_derivative(self, X: Any, *, order: int = 1) -> np.ndarray:
        """Return analytic d^order x / dt^order for order 1 or 2."""
        if not self._fitted:
            raise RuntimeError("fit the RandomFourierTrajectoryModel before differentiation")
        if order not in (1, 2):
            raise ValueError("only first and second time derivatives are supported")
        _position, first, second = self._feature_triplet(self._matrix(X))
        result = (first if order == 1 else second) @ self.readout[:-1]
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(f"RFF order-{order} derivative is non-finite")
        return result


def _trajectory_inputs(task: Any, trajectory_count: int, trajectory_length: int) -> np.ndarray:
    expected_rows = trajectory_count * trajectory_length
    if task.dev_states.shape != (expected_rows, 2):
        raise ValueError(f"expected development states ({expected_rows}, 2), got {task.dev_states.shape}")
    times = np.tile(np.arange(trajectory_length, dtype=float) * float(task.dt), trajectory_count)
    starts = task.dev_states[np.arange(trajectory_count, dtype=int) * trajectory_length]
    return np.column_stack((times, np.repeat(starts, trajectory_length, axis=0)))


class RandomFourierTrajectoryEquationProposer:
    """Classical trajectory model followed by shared symbolic distillation."""

    def __init__(
        self,
        *,
        trajectory_count: int = 4,
        trajectory_length: int = 240,
        n_features: int = 7,
        gamma: float = 0.75,
        ridge: float = 1e-4,
        physics_informed: bool = False,
    ) -> None:
        for name, value in (
            ("trajectory_count", trajectory_count),
            ("trajectory_length", trajectory_length),
            ("n_features", n_features),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if trajectory_length < 2:
            raise ValueError("trajectory_length must be at least 2")
        if not isinstance(physics_informed, bool):
            raise ValueError("physics_informed must be boolean")
        if not np.isfinite(gamma) or gamma <= 0 or not np.isfinite(ridge) or ridge < 0:
            raise ValueError("gamma must be positive and ridge non-negative")
        self.trajectory_count = trajectory_count
        self.trajectory_length = trajectory_length
        self.n_features = n_features
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.physics_informed = physics_informed

    def run_task(self, task: Any, *, seed: int = 0, budget: int | None = None) -> ArmResult:
        started = time.perf_counter()
        fit_budget = task.budget if budget is None else budget
        if isinstance(fit_budget, bool) or not isinstance(fit_budget, int) or fit_budget < 2:
            raise ValueError("budget must be an integer >= 2")
        if task.dev_states.ndim != 2 or task.dev_states.shape[1] != 2:
            raise ValueError("RFF trajectory proposer requires two-state development trajectories")
        if not np.isfinite(task.dt) or task.dt <= 0:
            raise ValueError("task.dt must be finite and positive")

        inputs = _trajectory_inputs(task, self.trajectory_count, self.trajectory_length)
        model = RandomFourierTrajectoryModel(
            n_features=self.n_features,
            gamma=self.gamma,
            ridge=self.ridge,
            seed=seed,
        )
        if self.physics_informed:
            model.fit(
                inputs,
                task.dev_states[:, 0],
                velocity=task.dev_states[:, 1],
                acceleration=task.dev_target,
            )
        else:
            model.fit(inputs, task.dev_states[:, 0])

        x_predicted = model.predict(inputs)
        v_predicted = model.predict_time_derivative(inputs, order=1)
        acceleration_predicted = model.predict_time_derivative(inputs, order=2)
        predicted_states = np.column_stack((x_predicted, v_predicted))
        diagnostics = {
            "position_rmse": float(np.sqrt(np.mean((x_predicted - task.dev_states[:, 0]) ** 2))),
            "velocity_rmse": float(np.sqrt(np.mean((v_predicted - task.dev_states[:, 1]) ** 2))),
            "acceleration_rmse": float(np.sqrt(np.mean((acceleration_predicted - task.dev_target) ** 2))),
        }
        model.fit_report["feature_rows_evaluated_total"] = int(model.feature_rows_evaluated)
        model.fit_report["holdout_accessed"] = False
        if not np.all(np.isfinite(predicted_states)) or not np.all(np.isfinite(acceleration_predicted)):
            return ArmResult(
                arm="rff_trajectory_symbolic_distill",
                status=ABSTAINED,
                reason="RFF trajectory or analytic derivatives were non-finite",
                best=None,
                evaluations=0,
                budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={"rff_fit": dict(model.fit_report), "trajectory_diagnostics": diagnostics},
            )

        distillation_objective = SupportObjective(
            task.library,
            task.library.design_matrix(predicted_states),
            acceleration_predicted,
            penalty=task.penalty,
            budget=fit_budget - 1,
        )
        try:
            distillation = boolean_gp(distillation_objective, np.random.default_rng(seed + 1))
        except (ArmAbstained, BudgetExhausted) as exc:
            return ArmResult(
                arm="rff_trajectory_symbolic_distill",
                status=ABSTAINED,
                reason=f"RFF symbolic distillation could not complete: {exc}",
                best=None,
                evaluations=distillation_objective.evaluations,
                budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={"rff_fit": dict(model.fit_report), "trajectory_diagnostics": diagnostics},
            )

        selected = distillation_objective.best
        if selected is None:
            return ArmResult(
                arm="rff_trajectory_symbolic_distill",
                status=ABSTAINED,
                reason="RFF symbolic distillation returned no scored support",
                best=None,
                evaluations=distillation_objective.evaluations,
                budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={"rff_fit": dict(model.fit_report), "trajectory_diagnostics": diagnostics},
            )

        observed_objective = task.objective(budget=1)
        observed_fit = observed_objective.evaluate(selected.support)
        total_fits = distillation_objective.evaluations + observed_objective.evaluations
        if total_fits > fit_budget:
            raise AssertionError("RFF proposer exceeded its objective-fit budget")
        return ArmResult(
            arm="rff_trajectory_symbolic_distill",
            status=SEARCHED,
            reason="",
            best=observed_fit,
            evaluations=total_fits,
            budget=fit_budget,
            seconds=time.perf_counter() - started,
            detail={
                "proposer": "RFF trajectory regression + Boolean-GP distillation",
                "rff_fit": dict(model.fit_report),
                "trajectory_diagnostics": diagnostics,
                "symbolic_distillation": distillation,
                "selected_support": [task.library.names[index] for index in selected.support],
                "distillation_fits": int(distillation_objective.evaluations),
                "observed_data_refit_fits": int(observed_objective.evaluations),
                "objective_fits_accounted": int(total_fits),
                "holdout_accessed": False,
                "training_mode": model.fit_report["training_mode"],
            },
        )


__all__ = ["RandomFourierTrajectoryEquationProposer", "RandomFourierTrajectoryModel"]
