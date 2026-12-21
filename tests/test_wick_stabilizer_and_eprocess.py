"""Tests for Wick-renormalized nonlinear differential stabilizers, fault-tolerant
adaptive e-processes, real experimental physics data parsing, and the zero-axiom
Lean 4.24.0 kernel-checked module ``lean_checked/ApedpChecked/WickStabilizerThreshold.lean``.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from apedp_dyn.epistemic.fault_tolerant_eprocess import (
    AdaptiveEProcess,
    ThresholdoutSyndrome,
    choose_next_discriminating_point,
    compute_code_distance,
    gaussian_lr_evalue,
    paired_loss_evalue,
)
from apedp_dyn.proposers.wick_stabilizer import (
    DIVERGENCE_LIBRARY,
    WickStabilizerProposer,
    _solve_subset,
    _unscale_coefficients,
    build_wick_weak_form,
    cross_split_square,
    discover_wick_stabilizers,
    estimate_noise_variance,
    wick_monomials,
    wick_pointwise_covariance,
)

ROOT = Path(__file__).resolve().parents[1]
TERM_INDEX = {t.name: i for i, t in enumerate(DIVERGENCE_LIBRARY)}


# ── 1. Wick Renormalization Mathematical Identities ───────────────────────────


def test_wick_monomials_exact_zero_bias_on_symmetric_finite_noise() -> None:
    """Exact verification of Theorem 1A on a discrete Gaussian-matched noise distribution."""
    # Exact 3-point discrete distribution matching N(0, sigma^2) up to 4th moment (m4 = 3*sigma^4):
    # P(eps = 0) = 2/3, P(eps = +sqrt(3)*sigma) = 1/6, P(eps = -sqrt(3)*sigma) = 1/6.
    sigma = 0.7
    v = sigma * sigma
    support = np.array([-math.sqrt(3.0) * sigma, 0.0, math.sqrt(3.0) * sigma])
    weights = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
    for f in (-2.3, -0.5, 0.0, 1.7, 3.1):
        y = f + support
        monos = wick_monomials(y, v, max_power=4)
        for deg in range(5):
            expected = float(np.dot(weights, monos[deg]))
            assert expected == pytest.approx(f**deg, abs=1e-12)
        # Naive square is strictly biased upward by +sigma^2
        naive_sq = float(np.dot(weights, y * y))
        assert naive_sq == pytest.approx(f * f + v, abs=1e-12)


def test_wick_pointwise_covariance_is_exact_psd_and_matches_monte_carlo() -> None:
    rng = np.random.default_rng(7)
    f_val = 1.4
    sigma = 0.35
    v = sigma * sigma
    analytic = wick_pointwise_covariance(np.array([f_val]), np.array([v]))[0]
    # Symmetry and PSD
    assert np.allclose(analytic, analytic.T, atol=1e-15)
    eigvals = np.linalg.eigvalsh(analytic)
    assert float(np.min(eigvals)) >= -1e-15

    # Monte Carlo confirmation (200k draws)
    y = f_val + rng.normal(0.0, sigma, size=200_000)
    monos = wick_monomials(y, v, max_power=3)
    samples = np.vstack([monos[0], monos[1], monos[2], monos[3]])
    emp_cov = np.cov(samples)
    assert np.allclose(emp_cov, analytic, rtol=0.05, atol=0.01)


def test_estimate_noise_variance_uneven_grid_and_cross_split_unbiased() -> None:
    rng = np.random.default_rng(123)
    x = np.sort(rng.uniform(-2.0, 2.0, size=600))
    f = np.tanh(1.5 * x)
    sigma_true = 0.08
    y = f + rng.normal(0.0, sigma_true, size=x.size)
    v_est = estimate_noise_variance(x, y)
    assert math.sqrt(v_est) == pytest.approx(sigma_true, rel=0.12)

    # Cross-split square removes the +sigma^2 bias without knowing sigma
    sq_means: list[float] = []
    for s in range(80):
        r = np.random.default_rng(500 + s)
        yi = f + r.normal(0.0, sigma_true, size=x.size)
        sq_means.append(float(np.mean(cross_split_square(yi) - f * f)))
    assert abs(float(np.mean(sq_means))) < 0.004  # vs naive bias +0.0064


def test_wick_tls_beats_naive_on_noisy_oov_nonlinear_laws() -> None:
    """Verify Wick-TLS eliminates O(sigma^2) + heteroscedastic Gram bias on noisy nonlinear ODEs."""
    cases: list[tuple[np.ndarray, Callable[[np.ndarray], np.ndarray], tuple[str, ...], np.ndarray]] = [
        (
            np.linspace(-3.0, 3.0, 400),
            lambda x: 1.0 / (1.0 + np.exp(-2.0 * x)),
            ("y'", "y", "y^2"),
            np.array([1.0, -2.0, 2.0]),
        ),
        (
            np.linspace(0.1, 4.0, 400),
            lambda x: (2.0 * x) / (0.5 + x),
            ("x*y'", "y", "y^2"),
            np.array([1.0, -1.0, 0.5]),
        ),
        (
            np.linspace(-2.5, 2.5, 400),
            lambda x: 1.0 / (np.cosh(1.2 * x) ** 2),
            ("y''", "y", "y^2"),
            np.array([1.0, -5.76, 8.64]),
        ),
        (
            np.linspace(-3.0, 3.0, 400),
            lambda x: 1.0 / np.cosh(1.2 * x),
            ("y''", "y", "y^3"),
            np.array([1.0, -1.44, 2.88]),
        ),
    ]
    for idx, (x, fn, sup_names, truth_raw) in enumerate(cases):
        y_clean = fn(x)
        rms = float(np.sqrt(np.mean(y_clean * y_clean)))
        subset = tuple(TERM_INDEX[t] for t in sup_names)
        order = sorted(range(len(subset)), key=lambda i: subset[i])
        subset_s = tuple(subset[i] for i in order)
        truth = truth_raw[order]
        lead = max(range(len(subset_s)), key=lambda j: (DIVERGENCE_LIBRARY[subset_s[j]].deriv, abs(truth[j])))
        truth = truth / truth[lead]

        naive_errs: list[float] = []
        wick_errs: list[float] = []
        for seed in range(5):
            rng = np.random.default_rng(2000 + idx * 100 + seed)
            y_obs = y_clean + rng.normal(0.0, 0.10 * rms, size=x.size)
            wf_n = build_wick_weak_form(x, y_obs, mode="naive")
            c_n = _unscale_coefficients(wf_n, subset_s, _solve_subset(wf_n, subset_s)[0])
            wf_w = build_wick_weak_form(x, y_obs, mode="wick_tls")
            c_w = _unscale_coefficients(wf_w, subset_s, _solve_subset(wf_w, subset_s)[0])
            naive_errs.append(float(np.linalg.norm(c_n - truth) / np.linalg.norm(truth)))
            wick_errs.append(float(np.linalg.norm(c_w - truth) / np.linalg.norm(truth)))

        assert float(np.median(wick_errs)) < float(np.median(naive_errs))
        assert float(np.median(wick_errs)) < 0.08
        # On high-nonlinearity supports (langmuir, sech2, sech), Wick-TLS beats naive by > 3x
        if idx >= 1:
            assert float(np.median(wick_errs)) < 0.35 * float(np.median(naive_errs))


def test_wick_stabilizer_proposer_contract_recovers_oov_tanh() -> None:
    x = np.linspace(-2.5, 2.5, 300)
    rng = np.random.default_rng(9)
    y = np.tanh(1.5 * x) + rng.normal(0.0, 0.02, size=x.size)
    prop = WickStabilizerProposer(max_terms=3, top_k=5)
    cands = prop.fit_and_propose({"x": x, "y": y}, target_col="y")
    assert cands
    assert any("tanh" in c.formula for c in cands)
    assert all(c.proposer_id == "wick_stabilizer_wick_tls" for c in cands)


# ── 2. Fault-Tolerant Adaptive E-Process & Code-Distance Tests ──────────────


def test_fresh_ancilla_firewall_refuses_dev_and_duplicate_observations() -> None:
    ep = AdaptiveEProcess(alpha=0.01, chain_depth=5)
    ep.register_development_data([1.0, 2.0], [3.0, 4.0])
    assert ep.rejection_threshold == pytest.approx(500.0)

    with pytest.raises(ValueError, match="development set"):
        ep.update_gaussian(1.0, 3.0, mu_null=3.0, mu_alt=3.5, sigma=0.5)

    step = ep.update_gaussian(5.0, 6.0, mu_null=5.0, mu_alt=6.0, sigma=0.5)
    assert step.step_index == 1 and step.e_factor > 1.0

    with pytest.raises(ValueError, match="already consumed"):
        ep.update_gaussian(5.0, 6.0, mu_null=5.0, mu_alt=6.0, sigma=0.5)


def test_gaussian_and_bounded_loss_evalues_respect_martingale_expectation() -> None:
    rng = np.random.default_rng(314)
    ys = rng.normal(0.0, 1.0, size=50_000)
    evals = [gaussian_lr_evalue(float(y), mu_null=0.0, mu_alt=0.6, sigma=1.0) for y in ys]
    assert float(np.mean(evals)) == pytest.approx(1.0, rel=0.03)

    # Under H0 (centered symmetric bounded differences), Hoeffding e-value has E[e] <= 1
    diffs = rng.uniform(-1.0, 1.0, size=20_000)
    b_evals = [paired_loss_evalue(float(d), 0.0, scale_bound=1.0, bet=0.5) for d in diffs]
    assert float(np.mean(b_evals)) <= 1.02


def test_adaptive_peeking_blows_up_fixed_p_but_not_eprocess() -> None:
    alpha = 0.05
    z_crit = float(norm.ppf(1.0 - alpha))
    fixed_fp = 0
    eproc_fp = 0
    n_trials = 300
    horizon = 150
    for seed in range(n_trials):
        rng = np.random.default_rng(7000 + seed)
        ys = rng.normal(0.0, 1.0, size=horizon)
        z_stats = np.cumsum(ys) / np.sqrt(np.arange(1, horizon + 1))
        if bool(np.any(z_stats >= z_crit)):
            fixed_fp += 1
        ep = AdaptiveEProcess(alpha=alpha)
        for t in range(horizon):
            if ep.update_gaussian(float(t), float(ys[t]), mu_null=0.0, mu_alt=0.5, sigma=1.0).rejected_null:
                eproc_fp += 1
                break
    assert fixed_fp / n_trials > 0.20
    assert eproc_fp / n_trials <= 0.06


def test_code_distance_matches_exact_covariance_and_thresholdout_budget() -> None:
    delta = [0.5, -0.3, 0.8, 0.2]
    sd = [0.2, 0.25, 0.15, 0.3]
    repeats = [2, 3, 1, 4]
    rho = [0.1, 0.2, 0.0, 0.3]
    offset_sd = 0.15
    cd = compute_code_distance(delta, sd, repeats, rho=rho, offset_sd=offset_sd, chain_depth=10, alpha=0.01)
    # Independent exact matrix solve d^T Cov^{-1} d
    cov: np.ndarray = np.full((4, 4), offset_sd**2, dtype=float)
    for i in range(4):
        cov[i, i] += (sd[i] ** 2) * (rho[i] + (1.0 - rho[i]) / repeats[i])
    expected_d2 = float(np.asarray(delta) @ np.linalg.solve(cov, np.asarray(delta)))
    assert cd.mahalanobis_sq == pytest.approx(expected_d2, rel=1e-12)
    assert cd.recommended_rounds_for_chain is not None and cd.recommended_rounds_for_chain >= 1

    # Thresholdout budget enforcement
    ts = ThresholdoutSyndrome(threshold=0.05, noise_scale=0.01, budget=2, seed=0)
    # Matching dev/holdout scores should not burn budget
    score, triggered = ts.query(0.50, 0.50)
    assert not triggered and score == 0.50
    # Extreme overfitting burns budget until RuntimeError
    burned = 0
    for _ in range(10):
        try:
            _, trig = ts.query(0.95, 0.05)
            if trig:
                burned += 1
        except RuntimeError:
            break
    assert burned == 2

    # Discriminating point selection chooses largest standardized separation
    pool = np.array([0.0, 1.0, 2.0])
    idx, growth = choose_next_discriminating_point(pool, lambda t: t, lambda t: t * t, sigma=0.5)
    assert idx == 2 and growth > 0.0


# ── 3. Real Experimental Physics Datasets on Disk ───────────────────────────


def test_real_physics_datasets_kepler_leavitt_langmuir_bertozzi_ame2020() -> None:
    # 1. Kepler solar system (8 planets): discovers x*y' - 1.5*y = 0 -> p = a * d^1.5
    kep_rows = [
        [float(v) for v in line.split("#", 1)[0].split()]
        for line in (ROOT / "benchmarks" / "real_data" / "development" / "kepler_solar_system.dat")
        .read_text(encoding="utf-8-sig")
        .splitlines()[1:]
        if line.split("#", 1)[0].strip()
    ]
    kp = np.array([r[0] for r in kep_rows], dtype=float)
    kd = np.array([r[3] for r in kep_rows], dtype=float)
    _wfk, fits_k = discover_wick_stabilizers(
        kd, kp, sigma=0.005, mode="wick_tls", max_terms=2, n_windows=3, top_k=3, solve_closed_form=True
    )
    assert fits_k[0].closed_form_family == "power_law"
    assert fits_k[0].closed_form_rmse is not None and fits_k[0].closed_form_rmse < 0.05

    # 2. Leavitt (1912) Cepheids (26 stars): discovers linear period-luminosity x*y'' = 0
    leav_rows = [
        [float(v) for v in line.split(",")]
        for line in (ROOT / "benchmarks" / "real_data" / "development" / "leavitt.csv")
        .read_text(encoding="utf-8")
        .splitlines()[1:]
        if line.strip()
    ]
    lx = np.array([r[0] for r in leav_rows], dtype=float)
    ly = np.array([r[1] for r in leav_rows], dtype=float)
    _wflv, fits_lv = discover_wick_stabilizers(lx, ly, mode="wick_tls", max_terms=2, n_windows=6, top_k=3)
    assert set(fits_lv[0].term_names) in ({"y''"}, {"x*y''"})

    # 3. Langmuir (1918) mica adsorption: discovers Temkin isotherm x*y' - c = 0 (RMSE ~ 2.59 vs Langmuir 2.58)
    lang_rows = [
        [float(tok) for tok in line.split()]
        for line in (ROOT / "benchmarks" / "real_data" / "development" / "langmuir_table_ix.dat")
        .read_text(encoding="utf-8-sig")
        .splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    p_arr = np.array([r[0] for r in lang_rows], dtype=float)
    q_arr = np.array([r[1] for r in lang_rows], dtype=float)
    _wf, fits_l = discover_wick_stabilizers(
        p_arr, q_arr, sigma=0.5, mode="wick_tls", max_terms=3, n_windows=4, top_k=5, solve_closed_form=True
    )
    assert fits_l[0].closed_form_family == "logarithm"
    assert fits_l[0].closed_form_rmse is not None and fits_l[0].closed_form_rmse < 3.0

    # 4. Bertozzi (1964) relativistic electrons: decisively rejects Newtonian kinematics via e-process
    bert = json.loads((ROOT / "data" / "bertozzi_1964.jsonl").read_text(encoding="utf-8").splitlines()[0])
    m0 = float(bert["electron_rest_MeV"])
    ep = AdaptiveEProcess(alpha=0.01, chain_depth=10)
    for r in bert["runs"]:
        ke = float(r["KE_MeV"])
        vc = float(r["v_over_c"])
        ep.update_gaussian(
            ke,
            vc,
            mu_null=math.sqrt(2.0 * ke / m0),
            mu_alt=math.sqrt(1.0 - (1.0 + ke / m0) ** (-2.0)),
            sigma=0.05,
        )
    assert ep.rejected is True
    assert ep.log_wealth > 10_000.0  # unclamped exact sum ~+11,650 (was +2,112.72 when clamped at +700/step)

    # 5. AME2020 real experimental nuclear binding energies (non-# / non-* entries)
    from scripts.study_wick_and_real_data import _parse_ame2020_experimental

    nuc = _parse_ame2020_experimental(ROOT / "data" / "mass_1.mas20.txt")
    assert len(nuc) == 2550
    assert all(math.isfinite(r["B_over_A_keV"]) and r["unc_keV"] >= 0.0 for r in nuc)
    sn_chain = sorted([r for r in nuc if r["Z"] == 50], key=lambda r: r["N"])
    pb_chain = sorted([r for r in nuc if r["Z"] == 82], key=lambda r: r["N"])
    assert len(sn_chain) == 35 and any(r["N"] == 82 for r in sn_chain)
    assert len(pb_chain) == 38 and any(r["N"] == 126 for r in pb_chain)
    pb_n = np.array([r["N"] for r in pb_chain], dtype=float)
    pb_ba = np.array([r["B_over_A_keV"] for r in pb_chain], dtype=float) / 1000.0
    _wfpb, fits_pb = discover_wick_stabilizers(
        pb_n, pb_ba, mode="wick_tls", max_terms=3, n_windows=12, disjoint=True, top_k=3, solve_closed_form=False
    )
    assert fits_pb and fits_pb[0].whitened_eigenvalue is not None and math.isfinite(fits_pb[0].whitened_eigenvalue)
    assert fits_pb[0].max_abs_z is not None and math.isfinite(fits_pb[0].max_abs_z)


def test_prepare_1d_subsamples_per_point_sigma_with_idx() -> None:
    """Regression test (HIGH #1): per-point sigma must be indexed by [mask][idx][order] when n > MAX_ROWS."""
    from apedp_dyn.proposers.wick_stabilizer import MAX_ROWS, _prepare_1d

    n = MAX_ROWS + 500
    x = np.linspace(0.0, 10.0, n)[::-1].copy()
    y = np.sin(x)
    sigma = np.linspace(0.01, 5.01, n)
    x[10] = np.nan
    y[200] = np.inf
    u, _y_scaled, _shift, x_scale, y_scale, sigma_scaled = _prepare_1d(x, y, sigma=sigma)
    assert u.size == MAX_ROWS
    mask = np.isfinite(x) & np.isfinite(y)
    xf = x[mask]
    idx: np.ndarray = np.linspace(0, xf.size - 1, MAX_ROWS, dtype=int)
    order = np.argsort(xf[idx], kind="mergesort")
    assert np.allclose(sigma_scaled, sigma[mask][idx][order] / y_scale, atol=1e-15, rtol=1e-15)
    assert np.allclose(u * x_scale, xf[idx][order], atol=1e-15, rtol=1e-15)
    with pytest.raises(ValueError, match="align"):
        _prepare_1d(x[:50], y[:50], sigma=sigma[:49])


def test_proposer_renames_variable_without_corrupting_exp() -> None:
    """Regression test (HIGH #2): replacing x -> 't' must not turn 'exp(...)' into 'etp(...)'."""
    t = np.linspace(-2.0, 2.0, 200)
    cands_exp = WickStabilizerProposer(max_terms=2, top_k=6).fit_and_propose(
        {"t": t, "y": 1.5 * np.exp(0.8 * t)}, target_col="y"
    )
    assert cands_exp and any("exp(" in c.formula and "t" in c.formula for c in cands_exp)
    assert all("etp" not in c.formula for c in cands_exp)
    cands_log = WickStabilizerProposer(max_terms=3, top_k=8).fit_and_propose(
        {"t": t, "y": 2.0 / (1.0 + np.exp(-1.5 * t))}, target_col="y"
    )
    assert cands_log and any("exp(" in c.formula and "t" in c.formula for c in cands_log)
    assert all("etp" not in c.formula for c in cands_log)


def test_cross_split_marks_covariance_diagnostics_invalid() -> None:
    """Regression test (MEDIUM #7): cross_split must not emit invalid diagonal-cov diagnostics."""
    x = np.linspace(-2.0, 2.0, 120)
    wf, fits = discover_wick_stabilizers(
        x, np.tanh(1.2 * x), mode="cross_split", max_terms=3, top_k=2, solve_closed_form=False
    )
    assert wf.covariance_valid is False and fits
    for fit in fits:
        assert fit.covariance_diagnostics_valid is False
        assert fit.whitened_eigenvalue is None and fit.gap_ratio is None
        assert fit.window_z_scores is None and fit.max_abs_z is None


def test_gaussian_eprocess_preserves_unclamped_log_wealth_and_no_lower_floor() -> None:
    """Regression test (MEDIUM #4): log_wealth must not clamp at +/-700; tiny e-values underflow to 0.0."""
    from apedp_dyn.epistemic.fault_tolerant_eprocess import gaussian_lr_log_evalue

    assert gaussian_lr_log_evalue(50.0, mu_null=0.0, mu_alt=50.0, sigma=1.0) == pytest.approx(1250.0, rel=1e-12)
    ep = AdaptiveEProcess(alpha=0.01)
    ep.update_gaussian(1.0, 50.0, mu_null=0.0, mu_alt=50.0, sigma=1.0)
    ep.update_gaussian(2.0, 50.0, mu_null=0.0, mu_alt=50.0, sigma=1.0)
    assert ep.log_wealth == pytest.approx(2500.0, rel=1e-12) and math.isfinite(ep.wealth)
    assert gaussian_lr_evalue(0.0, mu_null=0.0, mu_alt=50.0, sigma=1.0) == 0.0


def test_paired_loss_evalue_refuses_out_of_bound_difference() -> None:
    """Regression test (MEDIUM #5): out-of-bound |loss_null - loss_alt| raises ValueError, never clips."""
    with pytest.raises(ValueError, match="scale_bound"):
        paired_loss_evalue(3.0, 0.0, scale_bound=2.0)
    with pytest.raises(ValueError, match="scale_bound"):
        paired_loss_evalue(0.0, 3.0, scale_bound=2.0)
    assert math.isfinite(paired_loss_evalue(2.0, 0.0, scale_bound=2.0, bet=0.5))
    assert math.isfinite(paired_loss_evalue(0.0, 2.0, scale_bound=2.0, bet=0.5))


def test_eprocess_input_validation_guards() -> None:
    with pytest.raises(ValueError, match="finite"):
        compute_code_distance([float("nan")], [0.1])
    with pytest.raises(ValueError, match="finite"):
        compute_code_distance([0.5], [0.1], rho=[float("nan")])
    with pytest.raises(ValueError, match="finite"):
        compute_code_distance([0.5], [0.1], offset_sd=float("inf"))
    pool = np.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="strictly positive"):
        choose_next_discriminating_point(pool, lambda t: t, lambda t: t * t, sigma=0.0)
    with pytest.raises(ValueError, match="align"):
        choose_next_discriminating_point(pool, lambda t: t[:2], lambda t: t, sigma=0.5)


# ── 4. Zero-Axiom Lean 4 Formal Proof Audit ─────────────────────────────────


def test_lean_wick_stabilizer_threshold_proof_is_checked_zero_axioms() -> None:
    lean_file = ROOT / "lean_checked" / "ApedpChecked" / "WickStabilizerThreshold.lean"
    assert lean_file.is_file()
    text = lean_file.read_text(encoding="utf-8")

    # Static zero-axiom / zero-sorry classification matching scripts/check_lean_checked.py
    from scripts.check_lean_checked import RECORD, STANDARD_AXIOMS, static_check

    problems, declared = static_check()
    assert problems == [], f"lean_checked static check failed: {problems}"
    for thm in (
        "wick4_unbiased",
        "cross_split_unbiased",
        "wick_stabilizer_vanishes",
        "whitened_gram_strict_min",
        "adaptive_opt_stopping",
        "adaptive_ville_ineq",
        "ft_threshold_suppression",
        "more_rounds_preserves_threshold",
    ):
        assert thm in declared, f"Missing expected theorem {thm}"
    assert "axiom " not in text

    record = json.loads(RECORD.read_text(encoding="utf-8"))
    by_thm = record["axioms_by_theorem"]
    for fqn in (
        "ApedpChecked.Wick.wick4_unbiased",
        "ApedpChecked.Wick.adaptive_ville_ineq",
        "ApedpChecked.Wick.ft_threshold_suppression",
    ):
        assert fqn in by_thm, f"Theorem {fqn} absent from axiom_audit.json"
        assert set(by_thm[fqn]) <= set(STANDARD_AXIOMS)

    # Live Lean 4.24.0 kernel verification via scripts/check_lean_checked.py when installed
    if shutil.which("lake") and shutil.which("lean"):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "check_lean_checked.py"), "--check", "--require-lean"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"check_lean_checked failed:\n{proc.stdout}\n{proc.stderr}"
