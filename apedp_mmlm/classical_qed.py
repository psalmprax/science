"""Classical control models for equation-discovery experiments.

Status: experimental

The random-Fourier trajectory model is deliberately capacity-matched to the
small DQC trajectory ansatz: seven fitted feature weights plus one intercept
versus six circuit rotation angles plus an affine scale and bias. Its random
frequencies/phases are fixed after seeding; only the eight readout parameters
are fitted.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from apedp_dyn.qed.arms import ABSTAINED, SEARCHED, ArmAbstained, ArmResult, boolean_gp
from apedp_dyn.qed.objective import BudgetExhausted, SupportObjective


class RandomFourierTrajectoryModel:
    """RFF approximation to x(t; x0, v0), with analytic time derivatives."""

    def __init__(self, *, n_features: int = 7, gamma: float = 0.75,
                 ridge: float = 1e-4, seed: int = 0) -> None:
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

    def _features(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.feature_rows_evaluated += int(values.shape[0])
        scaled = (values - self.input_mean) / self.input_scale
        angles = scaled @ self.frequencies + self.phases
        return np.sqrt(2.0 / self.n_features) * np.cos(angles), angles

    def fit(self, X: Any, y: Any) -> RandomFourierTrajectoryModel:
        started = time.perf_counter()
        self.feature_rows_evaluated = 0
        values = self._matrix(X)
        target = np.asarray(y, dtype=float).reshape(-1)
        if target.shape != (values.shape[0],) or not np.all(np.isfinite(target)):
            raise ValueError("position target must be finite and contain one value per input row")
        self.input_mean = np.mean(values, axis=0)
        self.input_scale = np.std(values, axis=0)
        self.input_scale = np.where(self.input_scale > 1e-9, self.input_scale, 1.0)

        rng = np.random.default_rng(self.seed)
        self.frequencies = rng.normal(
            loc=0.0, scale=np.sqrt(2.0 * self.gamma), size=(3, self.n_features)
        )
        self.phases = rng.uniform(-np.pi, np.pi, size=self.n_features)
        features, _angles = self._features(values)
        design = np.column_stack((features, np.ones(values.shape[0], dtype=float)))
        penalty = np.eye(design.shape[1], dtype=float) * self.ridge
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
        prediction = design @ self.readout
        self._fitted = True
        self.fit_report = {
            "n_features": self.n_features,
            "gamma": self.gamma,
            "ridge": self.ridge,
            "trainable_parameter_count": int(self.readout.size),
            "fixed_random_parameter_count": int(self.frequencies.size + self.phases.size),
            "solver": solver,
            "training_rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
            "feature_rows_evaluated_fit": int(self.feature_rows_evaluated),
            "wall_seconds": float(time.perf_counter() - started),
            "feature_map": "sqrt(2/m) cos(normalized_input @ Gaussian_frequency + uniform_phase)",
        }
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the RandomFourierTrajectoryModel before prediction")
        values = self._matrix(X)
        features, _angles = self._features(values)
        result = features @ self.readout[:-1] + self.readout[-1]
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("RFF trajectory prediction is non-finite")
        return result

    def predict_time_derivative(self, X: Any, *, order: int = 1) -> np.ndarray:
        """Analytic d^order x / dt^order for order 1 or 2."""
        if not self._fitted:
            raise RuntimeError("fit the RandomFourierTrajectoryModel before differentiation")
        if order not in (1, 2):
            raise ValueError("only first and second time derivatives are supported")
        values = self._matrix(X)
        _features, angles = self._features(values)
        omega_t = self.frequencies[0] / self.input_scale[0]
        if order == 1:
            derivative_features = (
                -np.sqrt(2.0 / self.n_features) * np.sin(angles) * omega_t[None, :]
            )
        else:
            derivative_features = (
                -np.sqrt(2.0 / self.n_features) * np.cos(angles) * (omega_t[None, :] ** 2)
            )
        result = derivative_features @ self.readout[:-1]
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(f"RFF order-{order} time derivative is non-finite")
        return result


def _trajectory_inputs(task: Any, trajectory_count: int, trajectory_length: int) -> np.ndarray:
    expected_rows = trajectory_count * trajectory_length
    if task.dev_states.shape != (expected_rows, 2):
        raise ValueError(f"expected development states ({expected_rows}, 2), got {task.dev_states.shape}")
    times = np.tile(np.arange(trajectory_length, dtype=float) * float(task.dt), trajectory_count)
    starts = task.dev_states[np.arange(trajectory_count, dtype=int) * trajectory_length]
    return np.column_stack((times, np.repeat(starts, trajectory_length, axis=0)))


class RandomFourierTrajectoryEquationProposer:
    """Classical matched-capacity trajectory model + shared symbolic distillation."""

    def __init__(self, *, trajectory_count: int = 4, trajectory_length: int = 240,
                 n_features: int = 7, gamma: float = 0.75, ridge: float = 1e-4) -> None:
        for name, value in (("trajectory_count", trajectory_count),
                            ("trajectory_length", trajectory_length),
                            ("n_features", n_features)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if trajectory_length < 2:
            raise ValueError("trajectory_length must be at least 2")
        if not np.isfinite(gamma) or gamma <= 0 or not np.isfinite(ridge) or ridge < 0:
            raise ValueError("gamma must be positive and ridge non-negative")
        self.trajectory_count = trajectory_count
        self.trajectory_length = trajectory_length
        self.n_features = n_features
        self.gamma = float(gamma)
        self.ridge = float(ridge)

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
            n_features=self.n_features, gamma=self.gamma, ridge=self.ridge, seed=seed
        )
        model.fit(inputs, task.dev_states[:, 0])
        x_predicted = model.predict(inputs)
        v_predicted = model.predict_time_derivative(inputs, order=1)
        acceleration_predicted = model.predict_time_derivative(inputs, order=2)
        model.fit_report["feature_rows_evaluated_total"] = int(model.feature_rows_evaluated)
        predicted_states = np.column_stack((x_predicted, v_predicted))
        position_error = x_predicted - task.dev_states[:, 0]
        velocity_error = v_predicted - task.dev_states[:, 1]
        acceleration_error = acceleration_predicted - task.dev_target
        diagnostics = {
            "position_rmse": float(np.sqrt(np.mean(position_error**2))),
            "velocity_rmse": float(np.sqrt(np.mean(velocity_error**2))),
            "acceleration_rmse": float(np.sqrt(np.mean(acceleration_error**2))),
        }
        if not np.all(np.isfinite(predicted_states)) or not np.all(np.isfinite(acceleration_predicted)):
            return ArmResult(
                arm="rff_trajectory_symbolic_distill", status=ABSTAINED,
                reason="RFF trajectory or analytic derivatives were non-finite",
                best=None, evaluations=0, budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={"rff_fit": dict(model.fit_report), "trajectory_diagnostics": diagnostics},
            )

        distillation_objective = SupportObjective(
            task.library, task.library.design_matrix(predicted_states), acceleration_predicted,
            penalty=task.penalty, budget=fit_budget - 1,
        )
        try:
            distillation = boolean_gp(distillation_objective, np.random.default_rng(seed + 1))
        except (ArmAbstained, BudgetExhausted) as exc:
            return ArmResult(
                arm="rff_trajectory_symbolic_distill", status=ABSTAINED,
                reason=f"RFF symbolic distillation could not complete: {exc}",
                best=None, evaluations=distillation_objective.evaluations, budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={"rff_fit": dict(model.fit_report), "trajectory_diagnostics": diagnostics},
            )
        selected = distillation_objective.best
        if selected is None:
            return ArmResult(
                arm="rff_trajectory_symbolic_distill", status=ABSTAINED,
                reason="RFF symbolic distillation returned no scored support",
                best=None, evaluations=distillation_objective.evaluations, budget=fit_budget,
                seconds=time.perf_counter() - started,
                detail={"rff_fit": dict(model.fit_report), "trajectory_diagnostics": diagnostics},
            )

        observed_objective: SupportObjective = task.objective(budget=1)
        observed_fit = observed_objective.evaluate(selected.support)
        total_fits = distillation_objective.evaluations + observed_objective.evaluations
        if total_fits > fit_budget:
            raise AssertionError("RFF proposer exceeded its objective-fit budget")
        return ArmResult(
            arm="rff_trajectory_symbolic_distill", status=SEARCHED, reason="",
            best=observed_fit, evaluations=total_fits, budget=fit_budget,
            seconds=time.perf_counter() - started,
            detail={
                "proposer": "random Fourier trajectory regression + Boolean-GP distillation",
                "rff_fit": dict(model.fit_report),
                "trajectory_diagnostics": diagnostics,
                "symbolic_distillation": distillation,
                "selected_support": [task.library.names[index] for index in selected.support],
                "distillation_fits": int(distillation_objective.evaluations),
                "observed_data_refit_fits": int(observed_objective.evaluations),
                "objective_fits_accounted": int(total_fits),
                "holdout_accessed": False,
            },
        )


__all__ = ["RandomFourierTrajectoryEquationProposer", "RandomFourierTrajectoryModel"]
