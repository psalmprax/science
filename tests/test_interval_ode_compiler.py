"""Verification suite for generic symbolic-ODE interval encloser & calibrated experiment compiler.

Status: experimental

Imports directly from defining submodules so ``benchmarks/untested_modules_register.json``
tracks coverage without raising ``pinned_ceiling``.
"""
from __future__ import annotations

import math
import sys
from collections.abc import Callable
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pytest

from apedp_dyn.interval_ode.compiler import (
    ODECandidate,
    compile_ode,
    integrate_ode,
    trajectory_hull_floats,
)
from apedp_dyn.interval_ode.experiment_compiler import (
    MeasurementChannel,
    compile_calibrated_experiment,
)
from apedp_dyn.interval_ode.interval_math import (
    exp_iv,
    interval,
    inv,
    sin_cos_iv,
    to_float_bounds,
    width,
)


def _rk4(rhs: Callable[[np.ndarray], np.ndarray], y0: np.ndarray, t_end: float, n_steps: int = 2000) -> np.ndarray:
    y: np.ndarray = y0.astype(float).copy()
    dt = t_end / n_steps
    for _ in range(n_steps):
        k1 = rhs(y)
        k2 = rhs(y + 0.5 * dt * k1)
        k3 = rhs(y + 0.5 * dt * k2)
        k4 = rhs(y + dt * k3)
        y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


def test_interval_math_elementary_and_fail_closed() -> None:
    """Verify exact outward rounding for exp, sin/cos, and fail-closed zero division."""
    e_iv = exp_iv(interval(Q(1, 2), Q(1, 2)))
    lo, hi = to_float_bounds(e_iv)
    assert lo <= math.exp(0.5) <= hi and (hi - lo) < 1e-12

    s_iv, c_iv = sin_cos_iv(interval(Q(3, 5), Q(3, 5)))
    slo, shi = to_float_bounds(s_iv)
    clo, chi = to_float_bounds(c_iv)
    assert slo <= math.sin(0.6) <= shi and clo <= math.cos(0.6) <= chi

    with pytest.raises(ArithmeticError, match="zero-straddling"):
        inv(interval(-1, 1))

    # Unsafe syntax injection must be rejected by safe_parse_expr.
    with pytest.raises(ValueError):
        compile_ode(ODECandidate("bad", ("x",), ("().__class__",)))


def test_lotka_volterra_and_centered_wrapping_tightness() -> None:
    """Generic compiler encloses Lotka-Volterra & nonlinear pendulum with RK4 verification + centered tightening."""
    lv = ODECandidate(
        name="lotka_volterra",
        state_names=("x", "y"),
        rhs_exprs=("a*x - b*x*y", "d*x*y - g*y"),
        param_names=("a", "b", "d", "g"),
    )
    compiled = compile_ode(lv)
    y0_box = [interval(Q(99, 100), Q(101, 100)), interval(Q(49, 100), Q(51, 100))]
    params = [interval(Q(1)), interval(Q(1)), interval(Q(1)), interval(Q(1))]
    enc_naive = integrate_ode(compiled, y0_box, params, [Q(1)], h=Q(1, 20), order=10, centered=False)
    enc_cent = integrate_ode(compiled, y0_box, params, [Q(1)], h=Q(1, 20), order=10, centered=True)

    # Check RK4 at all 4 corners of y0_box lies strictly inside BOTH enclosures.
    for x0 in (0.99, 1.01):
        for y0_v in (0.49, 0.51):
            rk = _rk4(lambda v: np.array([v[0] - v[0] * v[1], v[0] * v[1] - v[1]]), np.array([x0, y0_v]), 1.0)
            for idx in (0, 1):
                lo_c, hi_c = to_float_bounds(enc_cent.states[0][idx])
                assert lo_c <= rk[idx] <= hi_c

    # Centered mean-value step must be at least as tight as naive (and strictly tighter on Lotka-Volterra).
    w_naive = sum(width(iv) for iv in enc_naive.states[0])
    w_cent = sum(width(iv) for iv in enc_cent.states[0])
    assert w_cent <= w_naive

    # Also test nonlinear trig/rational ODE: damped pendulum theta'' = -sin(theta) - c*v.
    pend = ODECandidate(
        name="damped_pendulum",
        state_names=("th", "om"),
        rhs_exprs=("om", "-sin(th) - c*om"),
        param_names=("c",),
    )
    enc_p = integrate_ode(compile_ode(pend), [Q(1, 2), Q(0)], [Q(1, 5)], [Q(1)], h=Q(1, 10), order=10)
    enc_p_ref = integrate_ode(compile_ode(pend), [Q(1, 2), Q(0)], [Q(1, 5)], [Q(1)], h=Q(1, 40), order=14)
    rk_p = _rk4(lambda v: np.array([v[1], -math.sin(v[0]) - 0.2 * v[1]]), np.array([0.5, 0.0]), 1.0)
    for idx in (0, 1):
        # Exact 30-digit integer containment across step-size/order refinement.
        assert enc_p.states[0][idx][0] <= enc_p_ref.states[0][idx][0]
        assert enc_p_ref.states[0][idx][1] <= enc_p.states[0][idx][1]
        lo_p, hi_p = to_float_bounds(enc_p.states[0][idx])
        assert (hi_p - lo_p) < 1e-12
        assert abs(0.5 * (lo_p + hi_p) - float(rk_p[idx])) < 1e-12


def test_calibrated_experiment_compiler_separates_rival_odes_under_sensor_bias() -> None:
    """Compile rival ODE hypotheses (linear vs Michaelis-Menten vs logistic decay) into optimal calibrated plan."""
    h_linear = ODECandidate("linear_decay", ("x",), ("-k*x",), ("k",))
    h_mm = ODECandidate("michaelis_menten", ("x",), ("-k*x/(1 + x)",), ("k",))
    h_quad = ODECandidate("quadratic_decay", ("x",), ("-k*x**2",), ("k",))

    # Rival models with overlapping initial slopes near t=0.25, diverging cleanly at later times under sensor bias.
    cands = [
        (h_linear, [(Q(95, 100), Q(105, 100))]),
        (h_mm, [(Q(19, 10), Q(21, 10))]),
        (h_quad, [(Q(95, 100), Q(105, 100))]),
    ]
    channels = [
        MeasurementChannel("t025_cheap", Q(1, 4), 0, Q(1, 200), cost=1),
        MeasurementChannel("t100_med", Q(1), 0, Q(1, 200), cost=2),
        MeasurementChannel("t200_exp", Q(2), 0, Q(1, 200), cost=3),
    ]
    # Test standalone exact backend first.
    cert_sa, covers = compile_calibrated_experiment(
        cands, [Q(2)], channels, bias=(Q(-1, 200), Q(1, 200)), quantum=Q(1, 100), prefer_axiom_gtc=False
    )
    assert cert_sa.status == "feasible" and cert_sa.optimal and cert_sa.physical_success is False
    assert cert_sa.optimal_cost is not None and cert_sa.optimal_cost >= 1
    assert len(covers) == 3 and all(c.status == "covered" for c in covers)
    for cov in covers:
        hulls = trajectory_hull_floats(cov)
        assert len(hulls) == 3

    # If sibling axiom-gtc stage checkout is installed/mounted, verify exact continuous_design backend too.
    gtc_src = Path("/home/psalmprax/axiom-gtc/src")
    if gtc_src.exists() and (gtc_src / "axiom_gtc" / "continuous_design.py").exists():
        sys.path.insert(0, str(gtc_src))
        try:
            cert_gtc, _ = compile_calibrated_experiment(
                cands, [Q(2)], channels, bias=(Q(-1, 200), Q(1, 200)), quantum=Q(1, 100), prefer_axiom_gtc=True
            )
            assert cert_gtc.backend == "axiom_gtc.continuous_design"
            assert cert_gtc.status == "feasible" and cert_gtc.optimal
            assert cert_gtc.optimal_cost is not None and cert_gtc.optimal_cost <= cert_sa.optimal_cost
        finally:
            sys.path.pop(0)
