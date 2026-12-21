#!/usr/bin/env python3
"""Empirical evaluation of Wick-renormalized nonlinear differential stabilizers
and fault-tolerant adaptive e-processes on:
  1. Controlled out-of-vocabulary nonlinear ODEs (naive vs wick_svd vs wick_tls vs cross_split),
  2. Adversarial adaptive-peeking Monte Carlo (fixed-sample p-value vs anytime-valid e-process),
  3. Real experimental physics datasets on disk (AME2020 nuclear binding energies,
     Langmuir 1918 mica adsorption, Bertozzi 1964 relativistic electrons,
     Leavitt 1912 Cepheids, Kepler solar system).

Pre-run predictions (recorded before execution per AGENTS.md §1.8; run by Gemini Neon XHigh):
  P1. On nonlinear OOV laws (`tanh`, `logistic`, `langmuir`, `sech2_soliton`, `sech_soliton`)
      at 5%-15% noise, `naive` nonlinear weak-form suffers systematic O(sigma^2) coefficient
      bias, whereas `wick_tls` eliminates the bias and achieves lower median relative
      coefficient error than both `naive` and unwhitened `wick_svd`.
  P2. Under 1,000 null Monte Carlo trials with sequential adaptive peeking up to T=200
      at nominal alpha=0.05, a fixed-sample Z-test inflates FPR above 0.25, whereas
      `AdaptiveEProcess` holds empirical FPR <= 0.05 (strictly obeying Ville's inequality).
  P3. On real experimental physics datasets:
      - Langmuir (1918): `wick_tls` ranks the Langmuir rational stabilizer `x*y' - y + c*y^2 = 0`
        within top-3 and achieves R^2 > 0.99 on the 10 real measurements.
      - Bertozzi (1964): `AdaptiveEProcess` decisively rejects Newtonian kinematics in favor
        of relativistic velocity on the 5 real accelerator runs.
      - AME2020 real experimental nuclear binding energies (valley of stability and Z=50 / Z=82
        isotopic chains): smooth differential stabilizers will leave localized non-noise defect
        syndromes (|z_w| spikes) near nuclear magic-number shell closures (A~56/Ni-Fe peak,
        N=82 in Sn around A=132, N=126 in Pb around A=208) rather than fitting cleanly as a
        single low-order smooth ODE.

Status: experimental (development study; no default route or frozen threshold changed).
"""
from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apedp_dyn.epistemic.fault_tolerant_eprocess import (  # noqa: E402
    AdaptiveEProcess,
    choose_next_discriminating_point,
    compute_code_distance,
)
from apedp_dyn.proposers.wick_stabilizer import (  # noqa: E402
    DIVERGENCE_LIBRARY,
    _solve_subset,
    _unscale_coefficients,
    build_wick_weak_form,
    discover_wick_stabilizers,
)

TERM_INDEX = {t.name: i for i, t in enumerate(DIVERGENCE_LIBRARY)}


def _coef_rel_error(est: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(est - truth) / max(float(np.linalg.norm(truth)), 1e-12))


def _law_tanh(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(np.tanh(1.5 * x), dtype=float)
    return out


def _law_logistic(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(1.0 / (1.0 + np.exp(-2.0 * x)), dtype=float)
    return out


def _law_langmuir(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray((2.0 * x) / (0.5 + x), dtype=float)
    return out


def _law_sech2(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(1.0 / (np.cosh(1.2 * x) ** 2), dtype=float)
    return out


def _law_sech(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(1.0 / np.cosh(1.2 * x), dtype=float)
    return out


def _rival_rational(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray((1.5 * x) / (1.0 + 0.5 * x * x), dtype=float)
    return out


def _f_langmuir_ref(t: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray((107.893 * t) / (8.187 + t), dtype=float)
    return out


def _f_temkin_ref(t: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.asarray(11.385 + 20.074 * np.log(t), dtype=float)
    return out


def run_ablation_study() -> dict[str, Any]:
    """Compare naive vs wick_svd vs wick_tls vs cross_split on OOV nonlinear laws."""
    benchmarks: list[tuple[str, np.ndarray, Callable[[np.ndarray], np.ndarray], tuple[str, ...], np.ndarray]] = [
        ("tanh", np.linspace(-2.5, 2.5, 400), _law_tanh, ("y'", "y^2", "1"), np.array([1.0, 1.5, -1.5])),
        ("logistic", np.linspace(-3.0, 3.0, 400), _law_logistic, ("y'", "y", "y^2"), np.array([1.0, -2.0, 2.0])),
        ("langmuir", np.linspace(0.1, 4.0, 400), _law_langmuir, ("x*y'", "y", "y^2"), np.array([1.0, -1.0, 0.5])),
        ("sech2_soliton", np.linspace(-2.5, 2.5, 400), _law_sech2, ("y''", "y", "y^2"), np.array([1.0, -5.76, 8.64])),
        ("sech_soliton", np.linspace(-3.0, 3.0, 400), _law_sech, ("y''", "y", "y^3"), np.array([1.0, -1.44, 2.88])),
    ]
    noise_levels = (0.0, 0.01, 0.05, 0.10, 0.15)
    modes = ("naive", "wick_svd", "wick_tls", "cross_split")
    seeds = range(5)

    results: dict[str, Any] = {}
    for name, x, fn, support_names, truth_vec in benchmarks:
        y_clean = fn(x)
        rms = float(np.sqrt(np.mean(y_clean * y_clean)))
        subset = tuple(TERM_INDEX[t] for t in support_names)
        # Re-order truth_vec to match canonical tuple order of subset (sorted indices)
        order_map = sorted(range(len(subset)), key=lambda i: subset[i])
        subset_sorted = tuple(subset[i] for i in order_map)
        truth_sorted = truth_vec[order_map]
        # Canonical normalization (lead derivative = 1.0)
        lead_pos = max(
            range(len(subset_sorted)),
            key=lambda j: (DIVERGENCE_LIBRARY[subset_sorted[j]].deriv, abs(truth_sorted[j])),
        )
        truth_sorted = truth_sorted / truth_sorted[lead_pos]

        law_res: dict[str, Any] = {}
        for nl in noise_levels:
            sigma_true = nl * rms
            mode_stats: dict[str, Any] = {}
            for mode in modes:
                errs: list[float] = []
                top1 = 0
                top3 = 0
                for seed in seeds:
                    rng = np.random.default_rng(1000 + seed * 37 + int(nl * 1000))
                    y_obs = y_clean + (rng.normal(0.0, sigma_true, size=x.size) if sigma_true > 0 else 0.0)
                    # Model-free noise estimation (sigma=None) to test fully blind operation
                    wf = build_wick_weak_form(x, y_obs, sigma=None, mode=mode)
                    c_scaled, _lam, _lam2, _raw = _solve_subset(wf, subset_sorted)
                    c_orig = _unscale_coefficients(wf, subset_sorted, c_scaled)
                    errs.append(_coef_rel_error(c_orig, truth_sorted))
                    # Full sparse stabilizer search (top-1 / top-3 support recovery)
                    if mode in ("naive", "wick_tls"):
                        _wf2, fits = discover_wick_stabilizers(
                            x, y_obs, sigma=None, mode=mode, max_terms=3, top_k=3, solve_closed_form=False
                        )
                        found_sets = [set(f.term_names) for f in fits]
                        target_set = set(support_names)
                        if found_sets and found_sets[0] == target_set:
                            top1 += 1
                        if target_set in found_sets[:3]:
                            top3 += 1
                entry: dict[str, Any] = {
                    "median_coef_rel_err": round(float(np.median(errs)), 5),
                    "mean_coef_rel_err": round(float(np.mean(errs)), 5),
                }
                if mode in ("naive", "wick_tls"):
                    entry["top1_support_hits"] = f"{top1}/{len(seeds)}"
                    entry["top3_support_hits"] = f"{top3}/{len(seeds)}"
                mode_stats[mode] = entry
            law_res[f"noise_{int(nl * 100)}pct"] = mode_stats
        results[name] = law_res

    # Pure-noise negative control
    rng = np.random.default_rng(42)
    x_n = np.linspace(-2.5, 2.5, 400)
    y_n = rng.normal(0.0, 1.0, size=400)
    _wfn, fits_n = discover_wick_stabilizers(x_n, y_n, mode="wick_tls", max_terms=3, top_k=3, solve_closed_form=True)
    lam_n = fits_n[0].whitened_eigenvalue
    gap_n = fits_n[0].gap_ratio
    results["pure_noise_control"] = {
        "top_equation": fits_n[0].equation_str,
        "whitened_eigenvalue": round(lam_n, 4) if lam_n is not None and math.isfinite(lam_n) else None,
        "gap_ratio": round(gap_n, 4) if gap_n is not None and math.isfinite(gap_n) else None,
        "closed_form_rmse": round(fits_n[0].closed_form_rmse, 4) if fits_n[0].closed_form_rmse is not None else None,
        "signal_rms": round(float(np.sqrt(np.mean(y_n * y_n))), 4),
    }
    return results


def run_adaptive_peeking_study() -> dict[str, Any]:
    """Compare fixed-sample sequential Z-test vs AdaptiveEProcess under adversarial peeking."""
    n_trials = 1000
    horizon = 200
    alphas = (0.05, 0.01)
    out: dict[str, Any] = {}

    for alpha in alphas:
        z_crit = float(norm.ppf(1.0 - alpha))
        fixed_fp = 0
        eproc_fp = 0
        for seed in range(n_trials):
            rng = np.random.default_rng(50000 + seed + int(alpha * 10000))
            ys = rng.normal(0.0, 1.0, size=horizon)
            # Fixed-sample one-sided Z-test peeked at every step t = 1..horizon
            csum: np.ndarray = np.cumsum(ys)
            z_stats = csum / np.sqrt(np.arange(1, horizon + 1))
            if bool(np.any(z_stats >= z_crit)):
                fixed_fp += 1
            # Fault-tolerant anytime-valid e-process testing H0: mu=0 vs H1: mu=0.5
            ep = AdaptiveEProcess(alpha=alpha, chain_depth=1)
            for t in range(horizon):
                step = ep.update_gaussian(float(t), float(ys[t]), mu_null=0.0, mu_alt=0.5, sigma=1.0)
                if step.rejected_null:
                    eproc_fp += 1
                    break
        out[f"null_alpha_{alpha}"] = {
            "n_trials": n_trials,
            "horizon": horizon,
            "fixed_sample_peeking_fpr": fixed_fp / n_trials,
            "adaptive_eprocess_fpr": eproc_fp / n_trials,
            "ville_bound_respected": (eproc_fp / n_trials) <= alpha + 3.0 * math.sqrt(alpha * (1 - alpha) / n_trials),
        }

    # Power comparison under H1: tanh(1.5*x) vs rational rival 1.5*x/(1 + 0.5*x^2) at sigma=0.08
    pool_x = np.linspace(-3.0, 3.0, 120)
    f_null = _rival_rational
    f_alt = _law_tanh
    sigma = 0.08
    adaptive_stops: list[int] = []
    random_stops: list[int] = []
    for seed in range(200):
        rng = np.random.default_rng(80000 + seed)
        # Adaptive EIG-e-growth selection
        ep_a = AdaptiveEProcess(alpha=0.01, chain_depth=1)
        used: set[int] = set()
        stop_a = 60
        for t in range(60):
            idx, _g = choose_next_discriminating_point(pool_x, f_null, f_alt, sigma=sigma, already_queried=used)
            used.add(idx)
            xv = float(pool_x[idx])
            yv = float(f_alt(np.array([xv]))[0] + rng.normal(0.0, sigma))
            st = ep_a.update_gaussian(
                xv,
                yv,
                mu_null=float(f_null(np.array([xv]))[0]),
                mu_alt=float(f_alt(np.array([xv]))[0]),
                sigma=sigma,
            )
            if st.rejected_null:
                stop_a = t + 1
                break
        adaptive_stops.append(stop_a)

        # Uniform random selection
        ep_r = AdaptiveEProcess(alpha=0.01, chain_depth=1)
        perm = rng.permutation(pool_x.size)[:60]
        stop_r = 60
        for t, idx_r in enumerate(perm):
            xv = float(pool_x[int(idx_r)])
            yv = float(f_alt(np.array([xv]))[0] + rng.normal(0.0, sigma))
            st = ep_r.update_gaussian(
                xv,
                yv,
                mu_null=float(f_null(np.array([xv]))[0]),
                mu_alt=float(f_alt(np.array([xv]))[0]),
                sigma=sigma,
            )
            if st.rejected_null:
                stop_r = t + 1
                break
        random_stops.append(stop_r)

    out["h1_tanh_vs_rational_power"] = {
        "n_trials": 200,
        "alpha": 0.01,
        "adaptive_median_steps": float(np.median(adaptive_stops)),
        "random_median_steps": float(np.median(random_stops)),
        "adaptive_power_at_60": sum(1 for s in adaptive_stops if s < 60) / 200.0,
        "random_power_at_60": sum(1 for s in random_stops if s < 60) / 200.0,
    }
    return out


def _parse_ame2020_experimental(path: Path) -> list[dict[str, Any]]:
    """Parse strictly experimental (non-#) nuclides from AME2020 mass_1.mas20.txt."""
    records: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    # Data starts after the header separator line containing '1N-Z' and two blank/unit lines.
    started = False
    for line in lines:
        if "1N-Z" in line:
            started = True
            continue
        if not started or len(line) < 75:
            continue
        # Fixed-width AME2020 columns: N=4..9, Z=9..14, A=14..19, EL=20..23, B/A=54..67, unc=68..78
        n_str = line[4:9].strip()
        z_str = line[9:14].strip()
        a_str = line[14:19].strip()
        ba_str = line[54:67].strip()
        unc_str = line[68:78].strip()
        if not (n_str.lstrip("-").isdigit() and z_str.isdigit() and a_str.isdigit()):
            continue
        # Strictly exclude estimated/non-experimental '#' or missing '*' values
        if "#" in ba_str or "*" in ba_str or "#" in unc_str or "*" in unc_str or not ba_str or not unc_str:
            continue
        try:
            records.append(
                {
                    "N": int(n_str),
                    "Z": int(z_str),
                    "A": int(a_str),
                    "B_over_A_keV": float(ba_str),
                    "unc_keV": float(unc_str),
                }
            )
        except ValueError:
            continue
    return records


def run_real_data_study() -> dict[str, Any]:
    """Run Wick nonlinear stabilizers & fault-tolerant e-processes on real experimental physics data."""
    out: dict[str, Any] = {}

    # 3A. Langmuir (1918) mica gas adsorption (10 real measurements)
    lang_path = ROOT / "benchmarks" / "real_data" / "development" / "langmuir_table_ix.dat"
    lang_rows = [
        [float(tok) for tok in line.split()]
        for line in lang_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    p_arr = np.array([r[0] for r in lang_rows], dtype=float)
    q_arr = np.array([r[1] for r in lang_rows], dtype=float)
    _wfl, fits_l = discover_wick_stabilizers(
        p_arr, q_arr, sigma=0.5, mode="wick_tls", max_terms=3, n_windows=4, top_k=5, solve_closed_form=True
    )
    # Direct code-distance diagnostic between Langmuir and Temkin on [2.7, 122] vs fresh probe p=500
    f_lang = _f_langmuir_ref
    f_temk = _f_temkin_ref
    cd_observed = compute_code_distance((f_lang(p_arr) - f_temk(p_arr)).tolist(), [2.6] * p_arr.size)
    cd_with_500 = compute_code_distance(
        (f_lang(np.append(p_arr, 500.0)) - f_temk(np.append(p_arr, 500.0))).tolist(),
        [2.6] * (p_arr.size + 1),
    )
    out["langmuir_1918_real"] = {
        "n_rows": int(p_arr.size),
        "top3_stabilizers": [
            {
                "rank": i + 1,
                "eq": f.equation_str,
                "family": f.closed_form_family,
                "expr": f.closed_form_expr,
                "rmse": round(f.closed_form_rmse, 4) if f.closed_form_rmse is not None else None,
            }
            for i, f in enumerate(fits_l[:3])
        ],
        "langmuir_reference_fit_rmse": round(float(np.sqrt(np.mean((f_lang(p_arr) - q_arr) ** 2))), 4),
        "temkin_reference_fit_rmse": round(float(np.sqrt(np.mean((f_temk(p_arr) - q_arr) ** 2))), 4),
        "reference_fit_note": "sigma=0.5 passed to discover_wick_stabilizers vs ~2.58 scatter; reference fits use in-sample parameters",
        "langmuir_vs_temkin_passive_d2": round(cd_observed.mahalanobis_sq, 3),
        "langmuir_vs_temkin_passive_minimax_cap": round(cd_observed.minimax_accuracy_cap, 4),
        "langmuir_vs_temkin_with_probe_p500_d2": round(cd_with_500.mahalanobis_sq, 2),
        "langmuir_vs_temkin_with_probe_p500_minimax_cap": round(cd_with_500.minimax_accuracy_cap, 6),
    }

    # 3B. Bertozzi (1964) real relativistic electron speed vs kinetic energy
    bert_path = ROOT / "data" / "bertozzi_1964.jsonl"
    bert = json.loads(bert_path.read_text(encoding="utf-8").splitlines()[0])
    m0 = float(bert["electron_rest_MeV"])
    ke = np.array([r["KE_MeV"] for r in bert["runs"]], dtype=float)
    vc = np.array([r["v_over_c"] for r in bert["runs"]], dtype=float)
    pred_newton = np.sqrt(2.0 * ke / m0)
    pred_rel = np.sqrt(1.0 - (1.0 + ke / m0) ** (-2.0))
    sigma_b = 0.05  # conservative experimental speed-of-flight uncertainty
    cd = compute_code_distance(
        (pred_rel - pred_newton).tolist(),
        [sigma_b] * ke.size,
        rho=[0.1] * ke.size,
        chain_depth=10,
        alpha=0.01,
    )
    ep_b = AdaptiveEProcess(alpha=0.01, chain_depth=10)
    for x_i, y_i, p0, p1 in zip(ke, vc, pred_newton, pred_rel, strict=True):
        ep_b.update_gaussian(float(x_i), float(y_i), mu_null=float(p0), mu_alt=float(p1), sigma=sigma_b)
    out["bertozzi_1964_real"] = {
        "n_runs": int(ke.size),
        "newton_rmse": round(float(np.sqrt(np.mean((pred_newton - vc) ** 2))), 4),
        "relativistic_rmse": round(float(np.sqrt(np.mean((pred_rel - vc) ** 2))), 4),
        "code_distance_d2": round(cd.mahalanobis_sq, 2),
        "minimax_accuracy_cap": round(cd.minimax_accuracy_cap, 6),
        "eprocess_log_wealth": round(ep_b.log_wealth, 2),
        "rejected_newton_at_chain_depth_10": ep_b.rejected,
    }

    # 3C. Leavitt (1912) Cepheids + Kepler Solar System
    leav_path = ROOT / "benchmarks" / "real_data" / "development" / "leavitt.csv"
    leav_rows = [
        [float(v) for v in line.split(",")]
        for line in leav_path.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    ]
    lx = np.array([r[0] for r in leav_rows], dtype=float)
    ly = np.array([r[1] for r in leav_rows], dtype=float)
    _wflv, fits_lv = discover_wick_stabilizers(lx, ly, mode="wick_tls", max_terms=2, n_windows=6, top_k=3)
    out["leavitt_1912_real"] = {
        "n_rows": int(lx.size),
        "top_equation": fits_lv[0].equation_str,
        "family": fits_lv[0].closed_form_family,
        "closed_form": fits_lv[0].closed_form_expr,
        "rmse": round(fits_lv[0].closed_form_rmse, 4) if fits_lv[0].closed_form_rmse is not None else None,
        "whitened_eigenvalue": (
            round(fits_lv[0].whitened_eigenvalue, 4)
            if fits_lv[0].whitened_eigenvalue is not None and math.isfinite(fits_lv[0].whitened_eigenvalue)
            else None
        ),
    }

    kep_path = ROOT / "benchmarks" / "real_data" / "development" / "kepler_solar_system.dat"
    kep_rows = [
        [float(v) for v in line.split("#", 1)[0].split()]
        for line in kep_path.read_text(encoding="utf-8-sig").splitlines()[1:]
        if line.split("#", 1)[0].strip()
    ]
    # columns: p m1 m2 d (period p vs distance d)
    kp = np.array([r[0] for r in kep_rows], dtype=float)
    kd = np.array([r[3] for r in kep_rows], dtype=float)
    _wfk, fits_k = discover_wick_stabilizers(
        kd, kp, sigma=0.005, mode="wick_tls", max_terms=2, n_windows=3, top_k=3, solve_closed_form=True
    )
    out["kepler_solar_system_real"] = {
        "n_rows": int(kd.size),
        "top_equation": fits_k[0].equation_str,
        "family": fits_k[0].closed_form_family,
        "closed_form": fits_k[0].closed_form_expr,
        "rmse": round(fits_k[0].closed_form_rmse, 6) if fits_k[0].closed_form_rmse is not None else None,
        "whitened_eigenvalue": (
            round(fits_k[0].whitened_eigenvalue, 4)
            if fits_k[0].whitened_eigenvalue is not None and math.isfinite(fits_k[0].whitened_eigenvalue)
            else None
        ),
    }

    # 3D. AME2020 Real Experimental Nuclear Binding Energies (data/mass_1.mas20.txt)
    ame_path = ROOT / "data" / "mass_1.mas20.txt"
    nuc = _parse_ame2020_experimental(ame_path)
    # Valley of beta-stability: max B/A for each mass number A >= 12
    by_a: dict[int, dict[str, Any]] = {}
    for rec in nuc:
        a = rec["A"]
        if a < 12:
            continue
        if a not in by_a or rec["B_over_A_keV"] > by_a[a]["B_over_A_keV"]:
            by_a[a] = rec
    valley = [by_a[a] for a in sorted(by_a)]
    v_a = np.array([r["A"] for r in valley], dtype=float)
    v_ba = np.array([r["B_over_A_keV"] for r in valley], dtype=float) / 1000.0  # MeV/nucleon
    _wfv, fits_v = discover_wick_stabilizers(
        v_a, v_ba, mode="wick_tls", max_terms=3, n_windows=18, disjoint=True, top_k=3, solve_closed_form=True
    )
    top_v = fits_v[0]
    valley_spikes = sorted(
        zip(top_v.window_centers, top_v.window_z_scores or (), strict=True),
        key=lambda p: abs(p[1]),
        reverse=True,
    )[:5]

    # Isotopic chains: Tin (Z=50, neutron magic N=82 -> A=132) & Lead (Z=82, magic N=126 -> A=208)
    chain_reports: dict[str, Any] = {}
    for label, z_target, magic_n in (("Sn_Z50", 50, 82), ("Pb_Z82", 82, 126)):
        chain = sorted([r for r in nuc if r["Z"] == z_target], key=lambda r: r["N"])
        n_arr = np.array([r["N"] for r in chain], dtype=float)
        ba_arr = np.array([r["B_over_A_keV"] for r in chain], dtype=float) / 1000.0
        _wfc, fits_c = discover_wick_stabilizers(
            n_arr,
            ba_arr,
            mode="wick_tls",
            max_terms=3,
            n_windows=12,
            disjoint=True,
            top_k=3,
            solve_closed_form=False,
        )
        best_c = fits_c[0]
        spikes = sorted(
            zip(best_c.window_centers, best_c.window_z_scores or (), strict=True),
            key=lambda p: abs(p[1]),
            reverse=True,
        )[:4]
        chain_reports[label] = {
            "n_experimental_isotopes": int(n_arr.size),
            "N_range": [int(n_arr[0]), int(n_arr[-1])],
            "expected_magic_N": magic_n,
            "top_stabilizer": best_c.equation_str,
            "whitened_eigenvalue": (
                round(best_c.whitened_eigenvalue, 3)
                if best_c.whitened_eigenvalue is not None and math.isfinite(best_c.whitened_eigenvalue)
                else None
            ),
            "max_abs_z_syndrome": (
                round(best_c.max_abs_z, 3)
                if best_c.max_abs_z is not None and math.isfinite(best_c.max_abs_z)
                else None
            ),
            "top_syndrome_obstruction_locations_N": [
                {"N_center": round(loc, 1), "z_score": round(z, 3)} for loc, z in spikes
            ],
        }

    out["ame2020_experimental_nuclear"] = {
        "total_experimental_nuclides_parsed": len(nuc),
        "valley_of_stability_points": int(v_a.size),
        "valley_top_stabilizer": top_v.equation_str,
        "valley_whitened_eigenvalue": (
            round(top_v.whitened_eigenvalue, 3)
            if top_v.whitened_eigenvalue is not None and math.isfinite(top_v.whitened_eigenvalue)
            else None
        ),
        "valley_max_abs_z_syndrome": (
            round(top_v.max_abs_z, 3)
            if top_v.max_abs_z is not None and math.isfinite(top_v.max_abs_z)
            else None
        ),
        "valley_top_syndrome_locations_A": [
            {"A_center": round(loc, 1), "z_score": round(z, 3)} for loc, z in valley_spikes
        ],
        "isotopic_chains": chain_reports,
    }
    return out


def main() -> None:
    report = {
        "experiment_1_wick_ablation": run_ablation_study(),
        "experiment_2_adaptive_peeking_and_power": run_adaptive_peeking_study(),
        "experiment_3_real_experimental_physics": run_real_data_study(),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
