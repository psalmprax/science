"""Comprehensive regression tests for physics CBF, biophysics BAR, ODE/PDE referee,
and high-dimensional PDE defect fixes.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from apedp_dyn.biophysics.alchemical_fep_gateway import (
    RT_300K_KCAL_MOL,
    bennett_acceptance_ratio,
    zwanzig_free_energy,
)
from apedp_dyn.conf.canonical_spec import (
    ODE_REFEREE_MIN_MEAN_R2,
    ODE_REFEREE_MIN_WORST_R2,
)
from apedp_dyn.epistemic.coupled_discovery import (
    CoupledEquationInfo,
    CoupledSystemDiscoveryResult,
)
from apedp_dyn.epistemic.experiment_ledger import (
    CandidateLifecycleState,
    FullLineageExperimentLedger,
    HoldoutContaminationError,
)
from apedp_dyn.epistemic.high_dim_pde import (
    DEFAULT_HIGH_DIM_PDE_MIN_HOLDOUT_R2,
    EpistemicPdeVerdict,
    HighDimPdeDiscoveryResult,
    _build_result_from_rust_json,
    _split_and_smooth_snapshots,
    adjudicate_high_dim_pde_discovery,
    discover_pde_3d,
    discover_pde_allen_cahn_hd,
    discover_pde_black_scholes_barenblatt_100d,
    discover_pde_hjb_100d,
    discover_pde_nd_cartesian,
    discover_pde_neural_pinn_hd,
    discover_pde_point_cloud_hd,
    discover_pde_radial_hd,
    discover_pde_rbf_point_cloud_hd,
    discover_pde_separable_hd,
    discover_pde_tensor_train_hd,
    tikhonov_smooth_trajectory,
)
from apedp_dyn.ode import referee as ode_referee_module
from apedp_dyn.ode.data import OdeTrajectoryData
from apedp_dyn.ode.referee import EpistemicOdeVerdict, OdeReferee
from apedp_dyn.pde.data import PdePointCloudData
from apedp_dyn.pde.referee import (
    DEFAULT_PDE_MAX_WHITENESS_RHO1,
    DEFAULT_PDE_MIN_HOLDOUT_R2,
    DEFAULT_PDE_MIN_PREDICTIVE_R2,
    PdeReferee,
)
from apedp_dyn.robotics.cbf_certificate import (
    CBFQPCertificateAssumptions,
    CertificateViolation,
    solve_cbf_qp,
)

# ---------------------------------------------------------------------------
# 1. Robotics CBF-QP Certificate (apedp_dyn/robotics/cbf_certificate.py)
# ---------------------------------------------------------------------------


def _cbf_assumptions(
    *,
    v_max: float = 1.0,
    r_safe: float = 0.5,
    gamma: float = 2.0,
    dt: float = 0.05,
    max_agents: int = 64,
    tol: float = 1e-9,
) -> CBFQPCertificateAssumptions:
    return CBFQPCertificateAssumptions(
        v_max=v_max,
        r_safe=r_safe,
        gamma=gamma,
        dt=dt,
        max_agents=max_agents,
        tol=tol,
    )


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_cbf_qp_fails_closed_on_non_finite_inputs(bad_val: float) -> None:
    assm = _cbf_assumptions()
    # n == 1: non-finite position or velocity
    with pytest.raises(CertificateViolation, match="non-finite"):
        solve_cbf_qp(np.array([[bad_val, 0.0]]), np.array([[0.1, 0.1]]), assm)
    with pytest.raises(CertificateViolation, match="non-finite"):
        solve_cbf_qp(np.array([[0.0, 0.0]]), np.array([[bad_val, 0.0]]), assm)

    # n == 2: non-finite position or velocity
    with pytest.raises(CertificateViolation, match="non-finite"):
        solve_cbf_qp(
            np.array([[0.0, 0.0], [2.0, bad_val]]),
            np.array([[0.1, 0.0], [-0.1, 0.0]]),
            assm,
        )
    with pytest.raises(CertificateViolation, match="non-finite"):
        solve_cbf_qp(
            np.array([[0.0, 0.0], [2.0, 0.0]]),
            np.array([[0.1, 0.0], [0.0, bad_val]]),
            assm,
        )


def test_cbf_qp_fails_closed_on_extreme_overflow_and_bad_assumptions() -> None:
    assm = _cbf_assumptions()
    # Finite positions whose pairwise difference overflows float64 must fail closed, never emit NaN.
    with pytest.raises(CertificateViolation, match="non-finite"):
        solve_cbf_qp(
            np.array([[1e308, 0.0], [-1e308, 0.0]]),
            np.array([[0.0, 0.0], [0.0, 0.0]]),
            assm,
        )
    with pytest.raises(CertificateViolation, match="matching"):
        solve_cbf_qp(np.array([[0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 0.0]]), assm)
    with pytest.raises(ValueError, match="finite"):
        _cbf_assumptions(v_max=float("nan"))
    with pytest.raises(ValueError, match="tol"):
        _cbf_assumptions(tol=-1e-9)
    with pytest.raises(ValueError, match="max_iter"):
        solve_cbf_qp(np.array([[0.0, 0.0]]), np.array([[0.0, 0.0]]), assm, max_iter=-1)


def test_cbf_qp_single_agent_enforces_euclidean_norm_bound() -> None:
    assm = _cbf_assumptions(v_max=1.0)
    pos = np.array([[0.0, 0.0]])

    # Prior defect: [1.0, 1.0] was box-clipped to [1.0, 1.0] with ||v||_2 = 1.4142 > 1.0.
    v_diag = solve_cbf_qp(pos, np.array([[1.0, 1.0]]), assm)
    assert np.all(np.isfinite(v_diag))
    assert float(np.linalg.norm(v_diag[0])) <= assm.v_max + assm.tol
    np.testing.assert_allclose(v_diag[0], [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], atol=1e-12)

    # Arbitrary outside-ball velocity projects radially onto the v_max circle.
    v_out = solve_cbf_qp(pos, np.array([[3.0, -4.0]]), assm)
    np.testing.assert_allclose(v_out[0], [0.6, -0.8], atol=1e-12)
    assert float(np.linalg.norm(v_out[0])) <= assm.v_max + assm.tol

    # Inside-ball and zero velocities stay exact.
    v_in = solve_cbf_qp(pos, np.array([[0.3, 0.4]]), assm)
    np.testing.assert_allclose(v_in[0], [0.3, 0.4], atol=1e-12)
    v_zero = solve_cbf_qp(pos, np.array([[0.0, 0.0]]), assm)
    np.testing.assert_allclose(v_zero[0], [0.0, 0.0], atol=1e-12)

    # Extreme finite velocity whose squared norm would overflow float64 still projects cleanly.
    v_huge = solve_cbf_qp(pos, np.array([[1e308, 1e308]]), assm)
    assert np.all(np.isfinite(v_huge))
    np.testing.assert_allclose(v_huge[0], [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], atol=1e-12)

    # Sub-1e-12 v_max still enforces the norm ball.
    tiny_assm = _cbf_assumptions(v_max=1e-14, tol=1e-18)
    v_tiny = solve_cbf_qp(pos, np.array([[5e-13, 0.0]]), tiny_assm)
    assert float(np.linalg.norm(v_tiny[0])) <= tiny_assm.v_max + tiny_assm.tol

    # n == 0 returns empty (0, 2) cleanly.
    v_empty = solve_cbf_qp(np.empty((0, 2)), np.empty((0, 2)), assm)
    assert v_empty.shape == (0, 2)


# ---------------------------------------------------------------------------
# 2. Biophysics BAR Estimator (apedp_dyn/biophysics/alchemical_fep_gateway.py)
# ---------------------------------------------------------------------------


def test_bar_unequal_sample_sizes_zero_dg_is_unbiased() -> None:
    # Exact identical zero work with n_f=100, n_r=1000 must give exact 0.0 (not -1.3727).
    dg_zero, se_zero = bennett_acceptance_ratio(np.zeros(100), np.zeros(1000))
    assert dg_zero == pytest.approx(0.0, abs=1e-12)
    assert se_zero == pytest.approx(0.0, abs=1e-12)

    # Identical zero-dG physical Boltzmann ensembles (identical harmonic oscillators shifted in space):
    # U_0(x) = 0.5*k*x^2, U_1(x) = 0.5*k*(x - x0)^2 => exact Delta G = 0 and identical work distributions.
    rng = np.random.default_rng(2026)
    rt = RT_300K_KCAL_MOL
    k, x0 = 2.0, 0.8
    estimates_100_1000: list[float] = []
    estimates_1000_100: list[float] = []
    for _ in range(40):
        xs0 = rng.normal(0.0, math.sqrt(rt / k), size=100)
        xs1 = rng.normal(x0, math.sqrt(rt / k), size=1000)
        du_f = 0.5 * k * (xs0 - x0) ** 2 - 0.5 * k * xs0**2
        du_r = 0.5 * k * xs1**2 - 0.5 * k * (xs1 - x0) ** 2
        dg_a, se_a = bennett_acceptance_ratio(du_f, du_r)
        assert math.isfinite(dg_a) and se_a > 0.0
        assert abs(dg_a) < 0.25  # Old biased code gave ~ -1.385!
        estimates_100_1000.append(dg_a)

        dg_b, _ = bennett_acceptance_ratio(du_r, du_f)
        assert abs(dg_b) < 0.25
        estimates_1000_100.append(dg_b)

    assert abs(float(np.mean(estimates_100_1000))) < 0.025
    assert abs(float(np.mean(estimates_1000_100))) < 0.025

    # Synthetic identical zero-mean Gaussian work with n_f=100, n_r=1000 also stays near 0 (not -1.385).
    du_f_syn = rng.normal(0.0, 0.25, size=100)
    du_r_syn = rng.normal(0.0, 0.25, size=1000)
    dg_syn, _ = bennett_acceptance_ratio(du_f_syn, du_r_syn)
    assert abs(dg_syn) < 0.15


def test_bar_equal_and_unequal_nonzero_dg_accuracy_and_se() -> None:
    # Analytical 1D Boltzmann harmonic oscillators:
    # U_0(x) = 0.5*k0*x^2, U_1(x) = 0.5*k1*(x - x0)^2 + dg0
    # Exact Delta G = dg0 + 0.5 * RT * ln(k1 / k0).
    rng = np.random.default_rng(77)
    rt = RT_300K_KCAL_MOL
    k0, k1, x0, dg0 = 2.0, 4.0, 0.8, -1.5
    true_dg = dg0 + 0.5 * rt * math.log(k1 / k0)

    for n_f, n_r in [(400, 400), (100, 1000), (1000, 100)]:
        trial_dgs: list[float] = []
        trial_ses: list[float] = []
        for _ in range(30):
            xs0 = rng.normal(0.0, math.sqrt(rt / k0), size=n_f)
            xs1 = rng.normal(x0, math.sqrt(rt / k1), size=n_r)
            du_f = (0.5 * k1 * (xs0 - x0) ** 2 + dg0) - (0.5 * k0 * xs0**2)
            du_r = (0.5 * k0 * xs1**2) - (0.5 * k1 * (xs1 - x0) ** 2 + dg0)
            dg, se = bennett_acceptance_ratio(du_f, du_r)
            trial_dgs.append(dg)
            trial_ses.append(se)

        mean_dg = float(np.mean(trial_dgs))
        emp_std = float(np.std(trial_dgs, ddof=1))
        mean_se = float(np.mean(trial_ses))
        assert abs(mean_dg - true_dg) < 0.05, f"({n_f}, {n_r}): mean_dg={mean_dg}, true={true_dg}"
        assert 0.4 * emp_std <= mean_se <= 2.5 * emp_std

    # Large constant shift must not overflow or clamp in log-space.
    dg_big, se_big = bennett_acceptance_ratio(np.full(50, 100.0), np.full(500, -100.0))
    assert dg_big == pytest.approx(100.0, abs=1e-9)
    assert se_big == pytest.approx(0.0, abs=1e-12)


def test_bar_and_zwanzig_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="finite"):
        zwanzig_free_energy(np.array([1.0, float("nan")]))
    with pytest.raises(ValueError, match="temperature_k"):
        zwanzig_free_energy(np.array([1.0]), temperature_k=0.0)
    with pytest.raises(ValueError, match="finite"):
        bennett_acceptance_ratio(np.array([0.0, float("inf")]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="temperature_k"):
        bennett_acceptance_ratio(np.array([0.0]), np.array([0.0]), temperature_k=-10.0)
    with pytest.raises(ValueError, match="tol"):
        bennett_acceptance_ratio(np.array([0.0]), np.array([0.0]), tol=0.0)
    with pytest.raises(ValueError, match="max_iter"):
        bennett_acceptance_ratio(np.array([0.0]), np.array([0.0]), max_iter=0)


# ---------------------------------------------------------------------------
# 3. PDE Referee (apedp_dyn/pde/referee.py)
# ---------------------------------------------------------------------------


def _make_heat_cloud(
    *,
    dim: int = 20,
    nt: int = 20,
    m: int = 40,
    dt: float = 0.004,
    h: float = 0.03,
    alpha: float = 0.5,
    seed: int = 200,
    single_mode: bool = False,
    noise_std: float = 0.0,
) -> PdePointCloudData:
    rng_k = np.random.default_rng(2026)
    k1 = rng_k.normal(0.0, 1.0, size=dim)
    k1 = k1 / np.linalg.norm(k1) * 1.2
    k2 = rng_k.normal(0.0, 1.0, size=dim)
    k2 = k2 / np.linalg.norm(k2) * 2.5

    def law(t_val: float, pts: np.ndarray) -> np.ndarray:
        if single_mode:
            r2 = np.sum(pts**2, axis=-1)
            return np.asarray((1.0 / t_val) ** (dim / 2.0) * np.exp(-r2 / (4.0 * alpha * t_val)), dtype=float)
        return np.asarray(
            1.0 * np.exp(-alpha * np.sum(k1**2) * t_val) * np.cos(pts @ k1 + 0.3)
            + 0.8 * np.exp(-alpha * np.sum(k2**2) * t_val) * np.cos(pts @ k2 - 0.7),
            dtype=float,
        )

    rng = np.random.default_rng(seed)
    anc = rng.uniform(-0.25, 0.25, size=(m, dim))
    u_a = np.zeros((nt, m))
    u_p = np.zeros((nt, m, dim))
    u_m = np.zeros((nt, m, dim))
    for ti in range(nt):
        tv = 1.0 + ti * dt
        u_a[ti] = law(tv, anc)
        for k in range(dim):
            p = anc.copy()
            p[:, k] += h
            u_p[ti, :, k] = law(tv, p)
            q = anc.copy()
            q[:, k] -= h
            u_m[ti, :, k] = law(tv, q)
    if noise_std > 0.0:
        scale = float(np.std(u_a))
        u_a += rng.normal(0.0, noise_std * scale, size=u_a.shape)
        u_p += rng.normal(0.0, noise_std * scale, size=u_p.shape)
        u_m += rng.normal(0.0, noise_std * scale, size=u_m.shape)
    return PdePointCloudData.from_axis_star(u_a, u_p, u_m, dt=dt, h=h, dimension=dim)


def _pde_result(
    active_terms: list[str],
    coefficients: list[float],
    dimension: int = 20,
    formula: str = "test_pde",
) -> HighDimPdeDiscoveryResult:
    return HighDimPdeDiscoveryResult(
        formula=formula,
        active_terms=active_terms,
        coefficients=coefficients,
        residual_rmse=0.001,
        r2_dev=0.999,
        is_exact_recovery=True,
        dimension=dimension,
        method_used=f"meshfree_point_cloud_{dimension}d",
        holdout_r2=0.999,
        holdout_passed=True,
    )


def test_pde_referee_computes_real_diagnostics_not_hardcoded() -> None:
    clean_cloud = _make_heat_cloud(dim=20, seed=201, noise_std=0.0)
    noisy_cloud = _make_heat_cloud(dim=20, seed=201, noise_std=1e-3)
    collinear_cloud = _make_heat_cloud(dim=20, seed=202, single_mode=True)

    cand = _pde_result(["laplacian_20d(u)"], [0.5], dimension=20)
    referee = PdeReferee()
    adj_clean = referee.adjudicate_result(cand, clean_cloud)
    adj_noisy = referee.adjudicate_result(cand, noisy_cloud)
    adj_coll = referee.adjudicate_result(cand, collinear_cloud)

    assert adj_clean.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW
    # Diagnostics must be genuinely computed, never the old hardcoded (0.0, 0.0, 10.0).
    assert math.isfinite(adj_clean.max_dictionary_collinearity)
    assert adj_clean.max_dictionary_collinearity > 0.0
    assert math.isfinite(adj_clean.subwindow_max_rel_drift)
    assert adj_clean.subwindow_max_rel_drift > 0.0
    assert math.isfinite(adj_clean.stencil_snr)
    assert adj_clean.stencil_snr != 10.0
    # Adding noise must genuinely reduce stencil SNR.
    assert adj_noisy.stencil_snr < adj_clean.stencil_snr
    # Single-mode Gaussian exhibits high dictionary collinearity.
    assert adj_coll.max_dictionary_collinearity > 0.90


def test_pde_referee_rejects_loosened_thresholds() -> None:
    with pytest.raises(ValueError, match="cannot loosen"):
        PdeReferee(min_holdout_r2=DEFAULT_PDE_MIN_HOLDOUT_R2 - 0.1)
    with pytest.raises(ValueError, match="cannot loosen"):
        PdeReferee(max_whiteness_rho1=DEFAULT_PDE_MAX_WHITENESS_RHO1 + 0.1)
    with pytest.raises(ValueError, match="min_predictive_r2"):
        PdeReferee(min_predictive_r2=DEFAULT_PDE_MIN_PREDICTIVE_R2 - 0.1)
    with pytest.raises(TypeError, match="bool"):
        PdeReferee(min_holdout_r2=True)

    # Tightening is allowed.
    strict = PdeReferee(min_holdout_r2=0.98, max_whiteness_rho1=0.25, min_predictive_r2=0.60)
    assert strict._min_holdout_r2 == 0.98
    assert strict._max_whiteness_rho1 == 0.25


def test_pde_referee_whiteness_gate_separates_structured_vs_white_residuals() -> None:
    # Construct a 1D spatial field where u_t = 0.5 * u_xx + unmodeled_residual with R^2 ~ 0.975.
    # Case A: temporally correlated structured residual (high |rho_1| > 0.50) -> rejected by whiteness.
    # Case B: temporally white residual (low |rho_1| < 0.50) -> accepted as IDENTIFIED_CAUSAL_LAW.
    dim, nt, m = 1, 40, 50
    dt, h = 0.005, 0.02
    rng = np.random.default_rng(314)
    x = rng.uniform(-1.0, 1.0, size=(m, 1))
    k1, k2 = 1.5, 2.7

    def base_field(t_val: float, pts: np.ndarray) -> np.ndarray:
        return np.asarray(
            np.exp(-0.5 * k1**2 * t_val) * np.cos(k1 * pts[:, 0])
            + 0.7 * np.exp(-0.5 * k2**2 * t_val) * np.sin(k2 * pts[:, 0]),
            dtype=float,
        )

    u_a_base = np.zeros((nt, m))
    u_p = np.zeros((nt, m, 1))
    u_m = np.zeros((nt, m, 1))
    for ti in range(nt):
        tv = 0.5 + ti * dt
        u_a_base[ti] = base_field(tv, x)
        u_p[ti, :, 0] = base_field(tv, x + h)
        u_m[ti, :, 0] = base_field(tv, x - h)

    # Compute exact u_t scale so added residual targets ~2% unexplained variance (R^2 ~ 0.98).
    ut_clean = (u_a_base[2:] - u_a_base[:-2]) / (2.0 * dt)
    ut_std = float(np.std(ut_clean))

    # Case A: add slowly-varying temporal perturbation ONLY to u_anchors via integrated smooth drift,
    # keeping probes aligned so residual has high lag-1 autocorrelation (~0.98) and R^2 ~ 0.975.
    t_grid = np.arange(nt) * dt
    smooth_drift_rate = 0.16 * ut_std * np.cos(2.0 * x[:, 0])[None, :] * np.ones((nt, 1))
    delta_smooth = smooth_drift_rate * t_grid[:, None]
    cloud_structured = PdePointCloudData.from_axis_star(
        u_a_base + delta_smooth,
        u_p + delta_smooth[:, :, None],
        u_m + delta_smooth[:, :, None],
        dt=dt,
        h=h,
        dimension=dim,
    )

    # Case B: add temporally white perturbation to u_t by injecting alternating/i.i.d. impulse increments.
    # For independent noise e_t on u_a, central diff (e_{t+1} - e_{t-1})/(2dt) has lag-1 autocorr == 0!
    eps_white = rng.normal(0.0, 0.16 * ut_std * dt * math.sqrt(2.0), size=(nt, m))
    # Add equally to anchors and probes so second-difference Laplacian is completely unchanged.
    cloud_white = PdePointCloudData.from_axis_star(
        u_a_base + eps_white,
        u_p + eps_white[:, :, None],
        u_m + eps_white[:, :, None],
        dt=dt,
        h=h,
        dimension=dim,
    )

    cand = _pde_result(["laplacian_1d(u)"], [0.5], dimension=1)
    referee = PdeReferee(min_holdout_r2=0.95, max_whiteness_rho1=0.50)

    adj_struct = referee.adjudicate_result(cand, cloud_structured)
    assert 0.95 <= adj_struct.frozen_oos_r2 < 0.999
    assert adj_struct.verdict == EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE
    assert "whiteness" in adj_struct.rational_justification.lower()

    adj_white = referee.adjudicate_result(cand, cloud_white)
    assert 0.95 <= adj_white.frozen_oos_r2 < 0.999
    assert adj_white.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW


def test_pde_referee_kuramoto_sivashinsky_allowed_vs_backward_heat_rejected() -> None:
    # Construct a 1D anti-diffusive trajectory u_t = -0.5 * u_xx (single mode cos(k x) exp(+0.5 k^2 t))
    # so frozen_r2 on -0.5 * u_xx is ~1.0, isolating the thermodynamic/UV well-posedness gate.
    dim, nt, m = 1, 16, 40
    dt, h = 0.002, 0.02
    k = 1.0
    rng = np.random.default_rng(19)
    x = rng.uniform(-1.0, 1.0, size=(m, 1))
    u_a = np.zeros((nt, m))
    u_p = np.zeros((nt, m, 1))
    u_m = np.zeros((nt, m, 1))
    for ti in range(nt):
        tv = ti * dt
        growth = math.exp(+0.5 * (k**2) * tv)
        u_a[ti] = growth * np.cos(k * x[:, 0])
        u_p[ti, :, 0] = growth * np.cos(k * (x[:, 0] + h))
        u_m[ti, :, 0] = growth * np.cos(k * (x[:, 0] - h))
    cloud = PdePointCloudData.from_axis_star(u_a, u_p, u_m, dt=dt, h=h, dimension=dim)

    referee = PdeReferee(enforce_thermodynamic_arrow=True)

    # 1. Pure backward-heat (-u_xx without 4th-order stabilization) MUST be rejected.
    backward_heat = _pde_result(["u_xx"], [-0.5], dimension=1, formula="u_t = -0.5 * u_xx")
    adj_bh = referee.adjudicate_result(backward_heat, cloud)
    assert adj_bh.verdict == EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE
    assert "Thermodynamic arrow of time violated" in adj_bh.rational_justification

    # 2. Kuramoto-Sivashinsky (-u_xx - u_xxxx) MUST NOT be falsely rejected by thermodynamic arrow!
    ks_cand = _pde_result(
        ["u_xx", "u_xxxx"], [-0.5, -0.1], dimension=1, formula="u_t = -0.5 * u_xx - 0.1 * u_xxxx"
    )
    adj_ks = referee.adjudicate_result(ks_cand, cloud)
    assert adj_ks.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW

    # Also test isotropic biharmonic notation (-laplacian_1d(u) - biharmonic_lap2(u)).
    ks_iso = _pde_result(
        ["laplacian_1d(u)", "biharmonic_lap2(u)"],
        [-0.5, -0.1],
        dimension=1,
        formula="u_t = -0.5 * laplacian_1d(u) - 0.1 * biharmonic_lap2(u)",
    )
    adj_ks_iso = referee.adjudicate_result(ks_iso, cloud)
    assert adj_ks_iso.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW

    # 3. Positive 4th-order biharmonic (+u_xxxx) causes UV blowup and MUST be rejected.
    uv_blowup = _pde_result(["u_xx", "u_xxxx"], [-0.5, +0.1], dimension=1)
    adj_uv = referee.adjudicate_result(uv_blowup, cloud)
    assert adj_uv.verdict == EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE
    assert "Ultraviolet blowup" in adj_uv.rational_justification

    # 4. Nonlinear u*u_xxxx does NOT guarantee linear UV stabilization -> rejected.
    nonlin_biharm = _pde_result(["u_xx", "u*u_xxxx"], [-0.5, -0.1], dimension=1)
    adj_nl = referee.adjudicate_result(nonlin_biharm, cloud)
    assert adj_nl.verdict == EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE
    assert "Thermodynamic arrow of time violated" in adj_nl.rational_justification


def test_pde_referee_ledger_burns_holdout_on_failure_and_blocks_reuse() -> None:
    cloud = _make_heat_cloud(dim=20, seed=300)
    ledger = FullLineageExperimentLedger()
    referee = PdeReferee(experiment_ledger=ledger)

    # Failing candidate (wrong diffusion sign / coefficient) burns the holdout slice.
    bad_cand = _pde_result(["laplacian_20d(u)"], [-0.5], dimension=20, formula="u_t = -0.5 * laplacian_20d(u)")
    adj_fail = referee.adjudicate_result(
        bad_cand,
        cloud,
        candidate_id="pde_cand_bad",
        dataset_id="HEAT_20D",
        slice_identifier="HOLDOUT_S1",
    )
    assert adj_fail.verdict != EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW
    assert ledger.is_holdout_burned("HEAT_20D", "HOLDOUT_S1")
    assert ledger.get_candidate("pde_cand_bad").state == CandidateLifecycleState.CONFIRMATION_REJECTED

    # Reusing the burned slice (even under a renamed slice_identifier with identical data!) raises.
    good_cand = _pde_result(["laplacian_20d(u)"], [0.5], dimension=20, formula="u_t = 0.5 * laplacian_20d(u)")
    with pytest.raises(HoldoutContaminationError):
        referee.adjudicate_result(
            good_cand,
            cloud,
            candidate_id="pde_cand_retry",
            dataset_id="HEAT_20D",
            slice_identifier="HOLDOUT_S1",
        )
    with pytest.raises(HoldoutContaminationError):
        referee.adjudicate_result(
            good_cand,
            cloud,
            candidate_id="pde_cand_renamed",
            dataset_id="HEAT_20D",
            slice_identifier="HOLDOUT_RENAMED",
        )

    # Fresh holdout slice passes cleanly and records CONFIRMED_VALID without burning.
    fresh_cloud = _make_heat_cloud(dim=20, seed=301)
    adj_pass = referee.adjudicate_result(
        good_cand,
        fresh_cloud,
        candidate_id="pde_cand_good",
        dataset_id="HEAT_20D",
        slice_identifier="HOLDOUT_S2",
    )
    assert adj_pass.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW
    assert not ledger.is_holdout_burned("HEAT_20D", "HOLDOUT_S2")
    assert ledger.get_candidate("pde_cand_good").state == CandidateLifecycleState.CONFIRMED_VALID

    # adjudicate_full also enforces ledger burn and passes valid causal laws.
    dev_cloud = _make_heat_cloud(dim=20, seed=302)
    oos_full_bad = _make_heat_cloud(dim=20, seed=303)
    adj_full_bad = referee.adjudicate_full(
        bad_cand,
        dev_cloud,
        oos_full_bad,
        candidate_id="pde_full_bad",
        dataset_id="HEAT_20D",
        slice_identifier="HOLDOUT_FULL_S1",
    )
    assert adj_full_bad.verdict != EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW
    assert ledger.is_holdout_burned("HEAT_20D", "HOLDOUT_FULL_S1")
    with pytest.raises(HoldoutContaminationError):
        referee.adjudicate_full(
            good_cand,
            dev_cloud,
            oos_full_bad,
            candidate_id="pde_full_retry",
            dataset_id="HEAT_20D",
            slice_identifier="HOLDOUT_FULL_S1",
        )


# ---------------------------------------------------------------------------
# 4. High-Dim PDE (apedp_dyn/epistemic/high_dim_pde.py)
# ---------------------------------------------------------------------------


def test_high_dim_pde_never_falls_back_holdout_r2_to_r2_dev() -> None:
    base_raw: dict[str, Any] = {
        "formula": "u_t = +0.5000 * laplacian_20d(u)",
        "active_terms": ["laplacian_20d(u)"],
        "coefficients": [0.5],
        "residual_rmse": 1e-4,
        "r2": 0.99999,
        "is_exact_recovery": True,
    }

    # Missing frozen_holdout_r2 must yield NaN and holdout_passed=False (never r2_dev!).
    res_missing = _build_result_from_rust_json(base_raw, 20, "meshfree_point_cloud_20d")
    assert math.isnan(res_missing.holdout_r2)
    assert res_missing.holdout_passed is False

    # Explicit None or NaN must also fail closed.
    res_none = _build_result_from_rust_json({**base_raw, "frozen_holdout_r2": None}, 20, "m")
    assert math.isnan(res_none.holdout_r2)
    assert res_none.holdout_passed is False

    res_nan = _build_result_from_rust_json({**base_raw, "frozen_holdout_r2": float("nan")}, 20, "m")
    assert math.isnan(res_nan.holdout_r2)
    assert res_nan.holdout_passed is False

    # Boundary around DEFAULT_HIGH_DIM_PDE_MIN_HOLDOUT_R2.
    res_below = _build_result_from_rust_json(
        {**base_raw, "frozen_holdout_r2": DEFAULT_HIGH_DIM_PDE_MIN_HOLDOUT_R2 - 1e-4}, 20, "m"
    )
    assert res_below.holdout_passed is False
    res_above = _build_result_from_rust_json(
        {**base_raw, "frozen_holdout_r2": DEFAULT_HIGH_DIM_PDE_MIN_HOLDOUT_R2 + 1e-4}, 20, "m"
    )
    assert res_above.holdout_passed is True


def test_high_dim_pde_holdout_ratio_is_enforced_not_discarded() -> None:
    # Rust-fixed paths must reject non-0.25 or invalid holdout_ratio rather than silently ignoring it.
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_3d(np.zeros((8, 5, 5, 5)), 0.01, 0.1, 0.1, 0.1, holdout_ratio=0.40)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_nd_cartesian(np.zeros((8, 5, 5, 5, 5)), 0.01, 0.1, holdout_ratio=0.10)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_radial_hd(np.linspace(0.2, 1.0, 8), np.zeros((8, 8)), 0.01, 0.1, 20, holdout_ratio=0.35)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_rbf_point_cloud_hd(np.zeros((10, 10)), np.zeros((8, 10)), 0.01, 10, holdout_ratio=0.50)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_point_cloud_hd(
            np.zeros((8, 5)), np.zeros((8, 5, 10)), np.zeros((8, 5, 10)), 0.01, 0.05, 10, holdout_ratio=0.30
        )
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_tensor_train_hd(np.zeros((8, 1, 10, 8)), 0.01, 0.1, 10, holdout_ratio=0.40)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_neural_pinn_hd(
            np.zeros((6, 10)), np.zeros((4, 10)), np.zeros(4), np.zeros((8, 4)), 0.01, 10, holdout_ratio=0.40
        )
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_separable_hd(np.zeros((8, 10)), 0.01, 0.1, 10, holdout_ratio=0.40)

    # Short trajectories (< 6 time steps) fail closed instead of silently skipping holdout.
    with pytest.raises(ValueError, match="at least 6 time steps"):
        discover_pde_point_cloud_hd(
            np.zeros((4, 5)), np.zeros((4, 5, 10)), np.zeros((4, 5, 10)), 0.01, 0.05, 10
        )

    # Python snapshot discovery paths honor custom holdout_ratio and reject out-of-range ratios.
    rng = np.random.default_rng(11)
    nt, m = 20, 40
    t = np.arange(nt)[:, None] * 0.01
    x = rng.uniform(-1.0, 1.0, size=(1, m))
    u = np.exp(-0.1 * t) * np.cos(x)
    lap = -u
    drift = -np.exp(-0.1 * t) * np.sin(x)
    gsq = drift**2

    res_20 = discover_pde_black_scholes_barenblatt_100d(u, lap, drift, dt=0.01, dimension=10, holdout_ratio=0.20)
    res_40 = discover_pde_black_scholes_barenblatt_100d(u, lap, drift, dt=0.01, dimension=10, holdout_ratio=0.40)
    assert math.isfinite(res_20.holdout_r2) and math.isfinite(res_40.holdout_r2)

    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_black_scholes_barenblatt_100d(u, lap, drift, dt=0.01, dimension=10, holdout_ratio=0.0)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_hjb_100d(u, lap, gsq, dt=0.01, dimension=10, holdout_ratio=1.0)
    with pytest.raises(ValueError, match="holdout_ratio"):
        discover_pde_allen_cahn_hd(u, lap, dt=0.01, dimension=10, holdout_ratio=-0.2)


def test_tikhonov_smoother_docstring_and_zero_train_holdout_leakage() -> None:
    doc = (tikhonov_smooth_trajectory.__doc__ or "").lower()
    assert "acausal" in doc
    assert "preserving causal" not in doc

    # Mutating future holdout rows by +1e6 MUST NOT change smoothed dev rows by even 1 ULP.
    rng = np.random.default_rng(9)
    arr_a = rng.normal(size=(24, 15))
    arr_b = arr_a.copy()
    arr_b[18:, :] += 1e6  # perturb strictly inside the holdout partition

    (dev_a,), (oos_a,) = _split_and_smooth_snapshots((arr_a,), holdout_ratio=0.25, smooth_alpha=0.5)
    (dev_b,), (oos_b,) = _split_and_smooth_snapshots((arr_b,), holdout_ratio=0.25, smooth_alpha=0.5)
    np.testing.assert_array_equal(dev_a, dev_b)
    assert not np.allclose(oos_a, oos_b)


def test_adjudicate_high_dim_pde_fails_closed_on_nan_holdout() -> None:
    dev = _make_heat_cloud(dim=20, seed=401)
    oos = _make_heat_cloud(dim=20, seed=402)
    assert dev.u_anchors is not None and dev.u_probes_plus is not None and dev.u_probes_minus is not None
    assert oos.u_anchors is not None and oos.u_probes_plus is not None and oos.u_probes_minus is not None

    bad_oos_anc = oos.u_anchors.copy()
    bad_oos_anc[5, 0] = float("nan")
    cand = _pde_result(["laplacian_20d(u)"], [0.5], dimension=20)
    adj = adjudicate_high_dim_pde_discovery(
        cand,
        dev.u_anchors,
        dev.u_probes_plus,
        dev.u_probes_minus,
        bad_oos_anc,
        oos.u_probes_plus,
        oos.u_probes_minus,
        dt=dev.dt,
        h=dev.h or 0.03,
    )
    assert adj.verdict == EpistemicPdeVerdict.REJECTED_NO_CANDIDATE


# ---------------------------------------------------------------------------
# 5. ODE Referee (apedp_dyn/ode/referee.py)
# ---------------------------------------------------------------------------


def _ode_eq(state: str, terms: list[str], coeffs: list[float]) -> CoupledEquationInfo:
    return CoupledEquationInfo(
        state_variable=state,
        formula=f"d{state}/dt = test",
        active_terms=terms,
        coefficients=coeffs,
        r2=0.999,
        residual_rmse=0.001,
    )


def test_ode_referee_docstring_and_canonical_threshold_floors() -> None:
    # Docstring must not falsely claim a residual whiteness check.
    assert "whiteness" not in (ode_referee_module.__doc__ or "").lower()

    default_ref = OdeReferee()
    assert default_ref._min_mean_r2 == ODE_REFEREE_MIN_MEAN_R2
    assert default_ref._min_worst_r2 == ODE_REFEREE_MIN_WORST_R2

    # Tightening canonical floors is allowed.
    strict_ref = OdeReferee(min_mean_r2=0.99, min_worst_r2=0.95)
    assert strict_ref._min_mean_r2 == 0.99
    assert strict_ref._min_worst_r2 == 0.95

    # Loosening below canonical spec minimums must raise ValueError.
    with pytest.raises(ValueError, match="looser than the preregistered canonical floor"):
        OdeReferee(min_mean_r2=ODE_REFEREE_MIN_MEAN_R2 - 0.01)
    with pytest.raises(ValueError, match="looser than the preregistered canonical floor"):
        OdeReferee(min_worst_r2=ODE_REFEREE_MIN_WORST_R2 - 0.01)
    with pytest.raises(ValueError, match="finite"):
        OdeReferee(min_mean_r2=float("nan"))
    with pytest.raises(ValueError, match=r"exceed 1\.0"):
        OdeReferee(min_worst_r2=1.05)
    with pytest.raises(TypeError, match="bool"):
        OdeReferee(min_mean_r2=True)


def test_ode_referee_returns_unstable_divergent_when_worst_r2_is_negative() -> None:
    dt = 0.01
    t = np.arange(80) * dt

    # Case A: 2-state system where x is exact (R^2 = 1.0) and y has negative R^2 (~ -0.7),
    # yielding positive mean_r2 (~0.15 < 0.95) yet worst_r2 < 0 -> MUST be UNSTABLE_DIVERGENT.
    x_true = np.exp(-0.5 * t)
    y_true = np.exp(-0.5 * t)
    hold_2 = OdeTrajectoryData(t=t, states={"x": x_true, "y": y_true}, dt=dt)
    cand_2 = CoupledSystemDiscoveryResult(
        equations=[
            _ode_eq("x", ["x"], [-0.5]),
            _ode_eq("y", ["y"], [-0.15]),  # tracks worse than holdout mean -> R^2 in (-1, 0)
        ],
        mean_system_r2=0.999,
        worst_state_r2=0.999,
        is_exact_recovery=False,
    )
    adj_2 = OdeReferee().adjudicate_result(cand_2, hold_2)
    assert 0.0 < adj_2.mean_holdout_r2 < ODE_REFEREE_MIN_MEAN_R2
    assert adj_2.worst_state_r2 < 0.0
    assert adj_2.verdict == EpistemicOdeVerdict.UNSTABLE_DIVERGENT

    # Case B: 61-state decoupled system where 60 states match exactly (R^2 ~ 1.0) and 1 state
    # has finite negative R^2 (~ -0.7) so mean_r2 >= 0.95 YET worst_r2 < 0 -> UNSTABLE_DIVERGENT!
    states_61: dict[str, np.ndarray] = {}
    eqs_61: list[CoupledEquationInfo] = []
    for idx in range(60):
        name = f"s{idx}"
        states_61[name] = np.exp(-0.5 * t)
        eqs_61.append(_ode_eq(name, [name], [-0.5]))
    states_61["s60"] = np.exp(-0.5 * t)
    eqs_61.append(_ode_eq("s60", ["s60"], [-0.15]))
    hold_61 = OdeTrajectoryData(t=t, states=states_61, dt=dt)
    cand_61 = CoupledSystemDiscoveryResult(
        equations=eqs_61,
        mean_system_r2=0.999,
        worst_state_r2=0.999,
        is_exact_recovery=False,
    )
    adj_61 = OdeReferee().adjudicate_result(cand_61, hold_61)
    assert adj_61.mean_holdout_r2 >= ODE_REFEREE_MIN_MEAN_R2
    assert adj_61.worst_state_r2 < 0.0
    assert adj_61.verdict == EpistemicOdeVerdict.UNSTABLE_DIVERGENT

    # Case C: positive worst_r2 below threshold (0 <= worst_r2 < 0.85) -> PREDICTIVE_WRONG_STRUCTURE.
    cand_mild = CoupledSystemDiscoveryResult(
        equations=[_ode_eq("x", ["x"], [-0.35])],
        mean_system_r2=0.99,
        worst_state_r2=0.99,
        is_exact_recovery=False,
    )
    hold_1 = OdeTrajectoryData(t=t, states={"x": x_true}, dt=dt)
    adj_mild = OdeReferee().adjudicate_result(cand_mild, hold_1)
    assert 0.0 <= adj_mild.worst_state_r2 < ODE_REFEREE_MIN_WORST_R2
    assert adj_mild.verdict == EpistemicOdeVerdict.PREDICTIVE_WRONG_STRUCTURE


def test_ode_referee_ledger_burns_holdout_and_handles_structural_faults() -> None:
    dt = 0.01
    t = np.arange(80) * dt
    hold = OdeTrajectoryData(t=t, states={"x": np.exp(-0.5 * t)}, dt=dt)
    bad = CoupledSystemDiscoveryResult(
        equations=[_ode_eq("x", ["x"], [0.5])],
        mean_system_r2=0.99,
        worst_state_r2=0.99,
        is_exact_recovery=False,
    )
    good = CoupledSystemDiscoveryResult(
        equations=[_ode_eq("x", ["x"], [-0.5])],
        mean_system_r2=0.999,
        worst_state_r2=0.999,
        is_exact_recovery=True,
    )

    ledger = FullLineageExperimentLedger()
    referee = OdeReferee(experiment_ledger=ledger)
    adj_fail = referee.adjudicate_result(
        bad,
        hold,
        candidate_id="ode_bad",
        dataset_id="DECAY_1D",
        slice_identifier="H1",
    )
    assert adj_fail.verdict == EpistemicOdeVerdict.UNSTABLE_DIVERGENT
    assert ledger.is_holdout_burned("DECAY_1D", "H1")

    # Reusing the burned slice (or same data under a new slice name) raises HoldoutContaminationError.
    with pytest.raises(HoldoutContaminationError):
        referee.adjudicate_result(
            good, hold, candidate_id="ode_retry", dataset_id="DECAY_1D", slice_identifier="H1"
        )
    with pytest.raises(HoldoutContaminationError):
        referee.adjudicate_result(
            good, hold, candidate_id="ode_alias", dataset_id="DECAY_1D", slice_identifier="H1_RENAMED"
        )

    # Fresh holdout trajectory passes cleanly.
    t_fresh = (100 + np.arange(80)) * dt
    hold_fresh = OdeTrajectoryData(t=t_fresh, states={"x": 2.0 * np.exp(-0.5 * (t_fresh - t_fresh[0]))}, dt=dt)
    adj_ok = referee.adjudicate_result(
        good, hold_fresh, candidate_id="ode_good", dataset_id="DECAY_1D", slice_identifier="H2"
    )
    assert adj_ok.verdict == EpistemicOdeVerdict.IDENTIFIED_DYNAMICAL_LAW
    assert not ledger.is_holdout_burned("DECAY_1D", "H2")
    assert ledger.get_candidate("ode_good").state == CandidateLifecycleState.CONFIRMED_VALID

    # Duplicate state equations fail closed as INSUFFICIENT_EVIDENCE.
    dup = CoupledSystemDiscoveryResult(
        equations=[_ode_eq("x", ["x"], [-0.5]), _ode_eq("x", ["x"], [-0.5])],
        mean_system_r2=0.999,
        worst_state_r2=0.999,
        is_exact_recovery=False,
    )
    adj_dup = OdeReferee().adjudicate_result(dup, hold)
    assert adj_dup.verdict == EpistemicOdeVerdict.INSUFFICIENT_EVIDENCE

    # Mismatched active_terms / coefficients lengths fail closed with ValueError.
    bad_len = CoupledSystemDiscoveryResult(
        equations=[_ode_eq("x", ["x", "x^2"], [-0.5])],
        mean_system_r2=0.999,
        worst_state_r2=0.999,
        is_exact_recovery=False,
    )
    with pytest.raises(ValueError, match="mismatched"):
        OdeReferee().adjudicate_result(bad_len, hold)
