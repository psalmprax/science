r"""Robot Trajectory Transport: unicycle kinematics with Jet2 steering integration.

Status: experimental

Scope & honesty ceiling:
- Implements the kinematic (first-order, nonholonomic) differential-drive robot
  model ``[x, y, theta]`` with exact closed-form arc stepping and drives it with
  the repository's continuous transport stepper
  (``apedp_dyn.video.jet_flow_stepper``) under both open-loop commands and a
  smooth feedback law.
- Purely kinematic: no wheel dynamics, no friction/slip, no obstacles, no
  sensors. Tests verify arc analytics, step-size convergence against the exact
  solution, global goal convergence from random starts, and Lyapunov descent of
  the goal distance. Manipulator arms and dynamic (torque-level) control are out
  of scope.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

_TWO_PI = 2.0 * np.pi


def wrap_angle(angle: float) -> float:
    """Wrap to the documented codomain ``(-pi, pi]``.

    The naive ``(angle + pi) % 2*pi - pi`` formulation maps ``+pi`` to ``-pi``,
    silently emitting ``-pi`` (outside the declared codomain) exactly at the
    boundary case; canonicalizing ``-pi`` to ``+pi`` restores the contract.
    """
    wrapped = (angle + np.pi) % _TWO_PI - np.pi
    return np.pi if wrapped <= -np.pi else float(wrapped)


@dataclass
class NavigationResult:
    """Closed-loop navigation trace ending at the goal."""

    trajectory: np.ndarray
    distances: np.ndarray
    success: bool
    steps: int
    goal: np.ndarray = field(default_factory=lambda: np.zeros(2))


def exact_unicycle_step(pose: np.ndarray, linear_velocity: float, angular_velocity: float, dt: float) -> np.ndarray:
    """Exact integration of constant ``(v, omega)`` over ``dt`` without small-omega cancellation."""
    x, y, theta = pose
    dtheta = float(angular_velocity) * float(dt)
    half_dtheta = 0.5 * dtheta
    if abs(half_dtheta) < 1e-4:
        h2 = half_dtheta * half_dtheta
        sinc_half = 1.0 - h2 / 6.0 + (h2 * h2) / 120.0
    else:
        sinc_half = float(np.sin(half_dtheta) / half_dtheta)
    theta_mid = float(theta) + half_dtheta
    arc_chord = float(linear_velocity) * float(dt) * sinc_half
    _out: np.ndarray = np.array(
        [
            float(x) + arc_chord * np.cos(theta_mid),
            float(y) + arc_chord * np.sin(theta_mid),
            float(theta) + dtheta,
        ]
    )
    return _out


def simulate_unicycle_exact(
    pose0: np.ndarray,
    controls: Sequence[tuple[float, float]],
    dt: float,
) -> np.ndarray:
    """Exact pose trajectory under a control sequence ``[(v, omega), ...]``."""
    trajectory = [np.asarray(pose0, dtype=np.float64).copy()]
    for linear_velocity, angular_velocity in controls:
        trajectory.append(exact_unicycle_step(trajectory[-1], linear_velocity, angular_velocity, dt))
    _out: np.ndarray = np.stack(trajectory)
    return _out


def unicycle_velocity_fn(linear_velocity: float, angular_velocity: float) -> Callable[[np.ndarray, float], np.ndarray]:
    """Constant-command unicycle RHS ``dz/dt`` for the transport stepper."""

    def velocity_fn(z: np.ndarray, _t: float) -> np.ndarray:
        x_component = linear_velocity * np.cos(z[2])
        y_component = linear_velocity * np.sin(z[2])
        _out: np.ndarray = np.array([x_component, y_component, angular_velocity])
        return _out

    return velocity_fn


def propagate_with_stepper(
    pose0: np.ndarray,
    controls: Sequence[tuple[float, float]],
    dt: float,
    order: int = 2,
) -> np.ndarray:
    """Pose trajectory from the JetFlowStepper under piecewise-constant commands."""
    from apedp_dyn.video.jet_flow_stepper import JetFlowConfig, JetFlowStepper

    stepper = JetFlowStepper(JetFlowConfig(num_steps=1, order=order))
    poses = [np.asarray(pose0, dtype=np.float64).copy()]
    for linear_velocity, angular_velocity in controls:
        pose, _, _ = stepper.step(
            unicycle_velocity_fn(linear_velocity, angular_velocity), poses[-1], 0.0, dt
        )
        poses.append(pose)
    _out: np.ndarray = np.stack(poses)
    return _out


def goal_feedback_velocity_fn(
    goal_xy: np.ndarray,
    position_tolerance: float,
    linear_gain: float = 1.0,
    angular_gain: float = 2.0,
    max_linear_velocity: float = 2.0,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Smooth polar feedback law ``v = k_v rho cos(alpha)``, ``omega = k_w alpha``."""

    goal_xy = np.asarray(goal_xy, dtype=np.float64)

    def velocity_fn(z: np.ndarray, _t: float) -> np.ndarray:
        offset = goal_xy - z[:2]
        rho = float(np.linalg.norm(offset))
        if rho < position_tolerance:
            value = np.asarray(np.zeros(3))
            if not isinstance(value, np.ndarray):
                raise TypeError("expected a NumPy array result")
            return value
        alpha = wrap_angle(np.arctan2(offset[1], offset[0]) - z[2])
        linear_velocity = min(linear_gain * rho * np.cos(alpha), max_linear_velocity)
        linear_velocity = max(linear_velocity, 0.0)
        angular_velocity = angular_gain * alpha
        _out: np.ndarray = np.array(
            [
                linear_velocity * np.cos(z[2]),
                linear_velocity * np.sin(z[2]),
                angular_velocity,
            ]
        )
        return _out

    return velocity_fn


def navigate_to_goal(
    start_pose: np.ndarray,
    goal_xy: np.ndarray,
    step_size: float = 0.05,
    max_steps: int = 4000,
    position_tolerance: float = 0.01,
    linear_gain: float = 1.0,
    angular_gain: float = 2.0,
    order: int = 2,
) -> NavigationResult:
    """Drive the unicycle to ``goal_xy`` with the transport stepper (closed loop)."""
    from apedp_dyn.video.jet_flow_stepper import JetFlowConfig, JetFlowStepper

    stepper = JetFlowStepper(JetFlowConfig(num_steps=1, order=order))
    velocity_fn = goal_feedback_velocity_fn(
        goal_xy, position_tolerance, linear_gain=linear_gain, angular_gain=angular_gain
    )
    goal_xy = np.asarray(goal_xy, dtype=np.float64)
    current = np.asarray(start_pose, dtype=np.float64).copy()
    trajectory = [current.copy()]
    distances = [float(np.linalg.norm(goal_xy - current[:2]))]
    success = distances[0] < position_tolerance
    steps = 0
    while not success and steps < max_steps:
        current, _, _ = stepper.step(velocity_fn, current, 0.0, step_size)
        trajectory.append(current.copy())
        distances.append(float(np.linalg.norm(goal_xy - current[:2])))
        steps += 1
        success = distances[-1] < position_tolerance
    return NavigationResult(
        trajectory=np.stack(trajectory),
        distances=np.asarray(distances),
        success=success,
        steps=steps,
        goal=goal_xy,
    )
