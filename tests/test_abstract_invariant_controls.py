"""Independent mathematical oscillator and finite-distribution controls.

No change to an incumbent integrator. A map can be symplectic while violating
its intended update, just as a finite-window probability can hide a tail.
"""

from fractions import Fraction as F

import numpy as np
import sympy as sp

from apedp_dyn.model import DynamicalEquation, PhysicalModel, StateVariable
from apedp_dyn.simulation.ode_solver import simulate


def test_exact_symplectic_contract_and_missing_kick_mutant():
    h = sp.Rational(1, 10)
    J = sp.Matrix([[0, 1], [-1, 0]])
    kick = sp.Matrix([[1, 0], [-h / 2, 1]])
    drift = sp.Matrix([[1, h], [0, 1]])
    actual = kick * drift * kick
    expected = sp.Matrix([[1 - h * h / 2, h], [-h + h**3 / 4, 1 - h * h / 2]])
    K = sp.diag(1 - h * h / 4, 1)
    assert actual == expected and actual.T * J * actual == J and actual.T * K * actual == K
    reverse = kick.inv() * drift.inv() * kick.inv()
    assert reverse * actual == sp.eye(2) and actual.det() == 1
    wrong = drift * kick
    assert wrong.T * J * wrong == J  # symplectic alone cannot validate semantics
    assert wrong != expected and wrong.T * K * wrong != K
    euler = sp.Matrix([[1, h], [-h, 1]])
    assert euler.T * J * euler != J


def test_existing_ode_solver_against_independent_analytic_oscillator():
    model = PhysicalModel(
        (StateVariable("q", "dimensionless", 1.0), StateVariable("p", "dimensionless", 0.0)),
        (),
        (),
        (DynamicalEquation("q", "p"), DynamicalEquation("p", "-q")),
    )
    result = simulate(
        model,
        (0.0, 10.0),
        lambda t: np.zeros(0),
        np.array([1.0, 0.0]),
        n_eval=101,
        rtol=1e-10,
        atol=1e-10,
        backend="scipy",
    )
    assert result.success, result.detail
    expected = np.stack([np.cos(result.t), -np.sin(result.t)])
    assert np.max(np.abs(result.y - expected)) < 1e-7
    # An independent trajectory check, not a claim that LSODA is symplectic.
    assert np.max(np.abs(np.sum(result.y**2, axis=0) - 1)) < 1e-7


def test_cutoff_order_negative_control_exact_probability():
    # Normalized finite law (3/4 δ0 + 1/4 δn); not a quantum or physical model.
    def detector(n: int, R: int) -> F:
        return F(3, 4) + (F(1, 4) if n <= R else F(0))

    for R in (1, 10, 100, 1000):
        assert detector(R + 1, R) == F(3, 4)
        assert detector(R, R) == 1
    # Taking n→∞ at fixed R leaves 3/4; increasing R first accounts for all mass.
