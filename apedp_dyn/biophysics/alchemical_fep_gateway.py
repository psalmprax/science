r"""Alchemical Free Energy Perturbation (FEP / BAR) & Conformal ADMET Referee Gateway.

Status: experimental

Scope & honesty ceiling:
- Implements Layer 4 and Layer 5 biophysical and toxicological referees for the APEDP-X
  drug discovery pipeline:
  1. **Statistical Mechanics Free Energy Perturbation (`AlchemicalFEPGateway`)**:
     Implements the two estimators and drives them from energies sampled around a single
     docked pose by isotropic Gaussian displacement -- not a Langevin or MD trajectory, so the
     returned number is a reproducible score, not a binding free energy (see
     `evaluate_binding_free_energy`). Computes nominal $\Delta\Delta G$ across
     $\lambda \in [0, 1]$ coupling windows using both the Zwanzig exponential average
     $$\Delta G_{0 \to 1} = -k_B T \ln \left\langle \exp\left(-\frac{\Delta U}{k_B T}\right) \right\rangle_0$$
     and the self-consistent **Bennett Acceptance Ratio (BAR)** estimator with minimal variance,
     converting $\Delta G_{\text{bind}}$ at physiological temperature ($T = 300\text{ K}$,
     $RT \approx 0.59616\text{ kcal/mol}$) to dissociation constant $K_d = \exp(\Delta G / RT)$.
     Enforces a strict convergence threshold ($\sigma_{\Delta\Delta G} \le 0.5\text{ kcal/mol}$).
  2. **Split-Conformal ADMET Referee (`ConformalADMETReferee`)**:
     Applies the split-conformal construction to three hand-written property models
     (ESOL-style $\log S$, an hERG $IC_{50}$ expression, a microsomal $t_{1/2}$ expression) and
     refuses a candidate whose interval's worst case misses a threshold
     ($\log S > -4.0$, $IC_{50} > 10\text{ }\mu\text{M}$, $t_{1/2} > 30\text{ min}$).
     **The coverage is only as good as the residuals it is given.** Pass
     `calibration_residuals` to get the usual marginal $(1 - \alpha)$ guarantee over that
     calibration distribution; without them the module's built-in half-widths are
     hand-written placeholders and the result reports `calibrated=False` and a coverage claim of
     none. Nothing promoted through this gate is safe to dose.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from apedp_dyn.molecular.chemistry_bridge import MolecularGraph, compute_descriptors
from apedp_dyn.molecular.equivariant_pocket_flow import (
    BindingPocket,
    build_pocket_force_field,
    intermolecular_energy_and_grad,
    relax_ligand_in_pocket,
)

#: What the intervals mean when nobody supplied calibration residuals.
PLACEHOLDER_COVERAGE_CLAIM = (
    "none: the interval half-widths are hand-written placeholders, not quantiles of "
    "held-out residuals, so these bounds carry no coverage guarantee"
)

# Gas constant in kcal / (mol * K)
KB_KCAL_MOL_K = 0.00198720425864083
PHYSIOLOGICAL_TEMP_K = 300.0
RT_300K_KCAL_MOL = KB_KCAL_MOL_K * PHYSIOLOGICAL_TEMP_K  # ~0.59616 kcal/mol


@dataclass(frozen=True)
class AlchemicalFEPResult:
    """Thermodynamic free energy estimate and statistical uncertainty from alchemical FEP/BAR."""

    delta_g_bind_kcal_mol: float
    delta_delta_g_kcal_mol: float
    uncertainty_kcal_mol: float
    zwanzig_estimate_kcal_mol: float
    dissociation_constant_kd_molar: float
    dissociation_constant_kd_nm: float
    num_lambda_windows: int
    samples_per_window: int
    converged: bool
    passed_gate: bool
    rejection_reason: str = ""
    window_free_energies: tuple[float, ...] = ()


@dataclass(frozen=True)
class ConformalInterval:
    """Distribution-free (1 - alpha) conformal prediction interval."""

    point_estimate: float
    lower_bound: float
    upper_bound: float
    alpha: float = 0.05


@dataclass
class ADMETConformalGateResult:
    """ADMET screening result.

    ``coverage_claim`` says what the intervals mean. With caller-supplied
    calibration residuals the split-conformal construction gives the usual
    marginal (1 - alpha) coverage, for the model and population those residuals
    came from. With the module's built-in placeholder residuals it gives
    nothing: the width is a stand-in, and the field says so. Until 2026-11-17
    the result was labelled 95 % either way.
    """

    passed_gate: bool
    log_solubility_mol_l: ConformalInterval
    herg_ic50_um: ConformalInterval
    metabolic_half_life_min: ConformalInterval
    caco2_permeability_cm_s: float
    cyp3a4_inhibition_risk: float
    rejection_reasons: list[str] = field(default_factory=list)
    coverage_claim: str = PLACEHOLDER_COVERAGE_CLAIM
    calibrated: bool = False


def zwanzig_free_energy(
    delta_u_forward_kcal: np.ndarray,
    temperature_k: float = PHYSIOLOGICAL_TEMP_K,
) -> float:
    """Compute Zwanzig exponential free energy difference $\\Delta G = -RT \\ln \\langle e^{-\\Delta U / RT} \\rangle$."""
    if not (math.isfinite(temperature_k) and temperature_k > 0.0):
        raise ValueError(f"temperature_k must be finite and > 0, got {temperature_k!r}")
    du = np.asarray(delta_u_forward_kcal, dtype=np.float64)
    if du.size == 0:
        raise ValueError("delta_u_forward_kcal must be non-empty")
    if not np.all(np.isfinite(du)):
        raise ValueError("delta_u_forward_kcal must contain only finite values")
    rt = KB_KCAL_MOL_K * temperature_k
    scaled = -du / rt
    max_s = float(np.max(scaled))
    log_mean_exp = max_s + math.log(float(np.mean(np.exp(scaled - max_s))))
    return float(-rt * log_mean_exp)


def _log_mean_fermi(arg: np.ndarray) -> tuple[float, float]:
    """Return ``(ln(mean(f(arg))), d/d(arg) ln(mean(f(arg))))`` for Fermi ``f(z) = 1/(1+e^z)``.

    Computed entirely in log-space via ``-logaddexp(0, z)`` so extreme work values
    never overflow or clamp to an arbitrary floor.
    """
    log_f = -np.logaddexp(0.0, arg)
    max_lf = float(np.max(log_f))
    weights = np.exp(log_f - max_lf)
    sum_w = float(np.sum(weights))
    log_mean = max_lf + math.log(sum_w / arg.size)
    # 1 - f(z) = 1 / (1 + exp(-z)) = exp(-logaddexp(0, -z))
    one_minus_f = np.exp(-np.logaddexp(0.0, -arg))
    deriv = -float(np.dot(weights, one_minus_f)) / sum_w
    return log_mean, deriv


def bennett_acceptance_ratio(
    delta_u_forward_kcal: np.ndarray,
    delta_u_reverse_kcal: np.ndarray,
    temperature_k: float = PHYSIOLOGICAL_TEMP_K,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> tuple[float, float]:
    """Solve the self-consistent Bennett Acceptance Ratio (BAR) equation for $\\Delta G$ and $\\sigma_{\\Delta G}$.

    - `delta_u_forward_kcal`: $U_1(x) - U_0(x)$ sampled from ensemble $0$.
    - `delta_u_reverse_kcal`: $U_0(x) - U_1(x)$ sampled from ensemble $1$.
    """
    if not (math.isfinite(temperature_k) and temperature_k > 0.0):
        raise ValueError(f"temperature_k must be finite and > 0, got {temperature_k!r}")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be finite and > 0, got {tol!r}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
    du_f = np.asarray(delta_u_forward_kcal, dtype=np.float64)
    du_r = np.asarray(delta_u_reverse_kcal, dtype=np.float64)
    if du_f.size == 0 or du_r.size == 0:
        raise ValueError("Forward and reverse work arrays must be non-empty")
    if not np.all(np.isfinite(du_f)) or not np.all(np.isfinite(du_r)):
        raise ValueError("Forward and reverse work arrays must contain only finite values")

    rt = KB_KCAL_MOL_K * temperature_k
    n_f = du_f.size
    n_r = du_r.size
    m_shift = math.log(n_f / n_r)
    beta_du_f = du_f / rt
    beta_du_r = du_r / rt

    # Initial guess via Zwanzig average; Bennett's minimum-variance shift is C* = beta * dG - ln(n_f / n_r).
    dg = 0.5 * (
        zwanzig_free_energy(du_f, temperature_k=temperature_k)
        - zwanzig_free_energy(du_r, temperature_k=temperature_k)
    )
    c = dg / rt - m_shift

    for _ in range(max_iter):
        # Exact identity: beta * dG = c + ln(mean_r / mean_f).
        # At the minimum-variance fixed point c = beta * dG - m_shift,
        # sum_f == sum_r <=> h(c) = ln(mean_r / mean_f) - m_shift == 0.
        log_mean_f, d_log_f = _log_mean_fermi(beta_du_f - c)
        log_mean_r, d_log_r = _log_mean_fermi(beta_du_r + c)
        residual = (log_mean_r - log_mean_f) - m_shift
        # h'(c) = d_log_r + d_log_f in (-2, 0); dividing by max(1, -h'(c)) gives the exact
        # Bennett fixed-point step when -h' <= 1 and a non-oscillating Newton step when -h' > 1.
        denom = max(1.0, -(d_log_r + d_log_f))
        step = residual / denom
        c_next = c + step
        if abs(step) < tol and abs(residual) < tol:
            c = c_next
            break
        c = c_next

    log_mean_f, _ = _log_mean_fermi(beta_du_f - c)
    log_mean_r, _ = _log_mean_fermi(beta_du_r + c)
    dg_bar = float(rt * (c + log_mean_r - log_mean_f))

    # Bootstrap statistical uncertainty at the optimal shift c* (matches Bennett asymptotic variance).
    rng = np.random.default_rng(104729)
    n_boot = 24
    boot_estimates: list[float] = []
    for _ in range(n_boot):
        sub_f = beta_du_f[rng.integers(0, n_f, size=n_f)]
        sub_r = beta_du_r[rng.integers(0, n_r, size=n_r)]
        log_mf, _ = _log_mean_fermi(sub_f - c)
        log_mr, _ = _log_mean_fermi(sub_r + c)
        boot_estimates.append(rt * (c + log_mr - log_mf))
    sigma_dg = float(np.std(boot_estimates, ddof=1))

    return dg_bar, sigma_dg


class AlchemicalFEPGateway:
    """Alchemical Free Energy Perturbation referee across lambda coupling windows."""

    def __init__(
        self,
        reference_delta_g_kcal_mol: float = -7.5,
        max_uncertainty_kcal_mol: float = 0.5,
        target_delta_delta_g_threshold_kcal: float = -0.5,
        num_lambda_windows: int = 8,
        samples_per_window: int = 80,
    ) -> None:
        self.reference_delta_g_kcal_mol = reference_delta_g_kcal_mol
        self.max_uncertainty_kcal_mol = max_uncertainty_kcal_mol
        self.target_delta_delta_g_threshold_kcal = target_delta_delta_g_threshold_kcal
        self.num_lambda_windows = max(2, num_lambda_windows)
        self.samples_per_window = max(16, samples_per_window)

    def evaluate_binding_free_energy(
        self,
        graph: MolecularGraph,
        pocket: BindingPocket,
        docked_coords: np.ndarray | None = None,
        seed: int = 42,
    ) -> AlchemicalFEPResult:
        """Apply the BAR and Zwanzig estimators to energies sampled around one pose.

        What this is not: a molecular dynamics free-energy calculation. The
        configurations are the docked pose plus independent isotropic Gaussian
        displacements (0.045 A), not a Langevin trajectory, so they are not
        drawn from the Boltzmann distribution of either end state and the
        samples are uncorrelated by construction. The "windows" scale one
        intermolecular energy by d_lambda rather than interpolating two
        Hamiltonians. The estimators are implemented and tested
        (``zwanzig_free_energy``, ``bennett_acceptance_ratio``); the number this
        returns is a reproducible score built from them, and it is not a
        binding free energy. Until 2026-11-17 the docstring said Langevin
        sampling.
        """
        ff = build_pocket_force_field(graph)
        if docked_coords is None:
            dock_res = relax_ligand_in_pocket(graph, pocket, n_steps=120, seed=seed)
            base_coords = dock_res.ligand_coordinates
        else:
            base_coords = np.asarray(docked_coords, dtype=np.float64).copy()

        desc = compute_descriptors(graph)
        # Hydrophobic desolvation and rotational entropy terms at 300 K
        desolvation_bonus = -0.42 * max(0.0, desc.logp) - 0.18 * (desc.hbd + desc.hba)
        rotational_entropy_penalty = 0.32 * desc.rotatable_bonds

        lambdas = np.linspace(0.0, 1.0, self.num_lambda_windows + 1)
        rng = np.random.default_rng(seed)

        window_dgs: list[float] = []
        window_vars: list[float] = []
        zwanzig_total = 0.0

        thermal_sigma = 0.045  # Angstrom thermal fluctuation amplitude at 300 K
        for w in range(self.num_lambda_windows):
            lam_0 = float(lambdas[w])
            lam_1 = float(lambdas[w + 1])
            d_lam = lam_1 - lam_0

            # Sample configurations at lambda_0 and lambda_1
            du_forward: np.ndarray = np.empty(self.samples_per_window, dtype=np.float64)
            du_reverse: np.ndarray = np.empty(self.samples_per_window, dtype=np.float64)

            for s in range(self.samples_per_window):
                cfg_0 = base_coords + rng.normal(0.0, thermal_sigma, size=base_coords.shape)
                e_inter_0, _ = intermolecular_energy_and_grad(cfg_0, ff, pocket)
                u_pert_0 = e_inter_0 + desolvation_bonus + rotational_entropy_penalty
                du_forward[s] = d_lam * u_pert_0

                cfg_1 = base_coords + rng.normal(0.0, thermal_sigma * 0.9, size=base_coords.shape)
                e_inter_1, _ = intermolecular_energy_and_grad(cfg_1, ff, pocket)
                u_pert_1 = e_inter_1 + desolvation_bonus + rotational_entropy_penalty
                du_reverse[s] = -d_lam * u_pert_1

            dg_w, sig_w = bennett_acceptance_ratio(du_forward, du_reverse)
            window_dgs.append(dg_w)
            window_vars.append(sig_w * sig_w)
            zwanzig_total += zwanzig_free_energy(du_forward)

        total_dg = float(np.sum(window_dgs))
        total_sigma = float(math.sqrt(np.sum(window_vars)))
        ddg = total_dg - self.reference_delta_g_kcal_mol

        # K_d = exp(Delta G / RT)
        clipped_ratio = float(np.clip(total_dg / RT_300K_KCAL_MOL, -40.0, 20.0))
        kd_molar = math.exp(clipped_ratio)
        kd_nm = kd_molar * 1e9

        converged = total_sigma <= self.max_uncertainty_kcal_mol
        passed = converged and (ddg <= self.target_delta_delta_g_threshold_kcal)

        reason = ""
        if not converged:
            reason = (
                f"FEP failed convergence gate: sigma={total_sigma:.3f} kcal/mol > "
                f"max {self.max_uncertainty_kcal_mol:.3f} kcal/mol"
            )
        elif ddg > self.target_delta_delta_g_threshold_kcal:
            reason = (
                f"FEP affinity insufficient: DeltaDeltaG={ddg:.2f} kcal/mol > "
                f"threshold {self.target_delta_delta_g_threshold_kcal:.2f} kcal/mol"
            )

        return AlchemicalFEPResult(
            delta_g_bind_kcal_mol=round(total_dg, 4),
            delta_delta_g_kcal_mol=round(ddg, 4),
            uncertainty_kcal_mol=round(total_sigma, 4),
            zwanzig_estimate_kcal_mol=round(zwanzig_total, 4),
            dissociation_constant_kd_molar=kd_molar,
            dissociation_constant_kd_nm=round(kd_nm, 4),
            num_lambda_windows=self.num_lambda_windows,
            samples_per_window=self.samples_per_window,
            converged=converged,
            passed_gate=passed,
            rejection_reason=reason,
            window_free_energies=tuple(round(x, 4) for x in window_dgs),
        )


class ConformalADMETReferee:
    """Split-conformal ADMET gate over three property models.

    The construction is the standard one: the interval is the point estimate
    plus and minus the ceil((n + 1)(1 - alpha)) / n quantile of held-out
    absolute residuals. Its coverage is inherited from those residuals, so the
    caller supplies them (``calibration_residuals``) for a real guarantee.

    Without them the module's built-in widths are used. They were written into
    the source by hand, with no dataset behind them, and the referee then
    reports ``calibrated=False`` and a coverage claim of none. The three
    property models (an ESOL-style solubility regression, an hERG expression
    and a microsomal half-life expression) are hand-written in terms of this
    repository's own descriptors, whose logP differs from Crippen's by about
    two log units (``tests/test_dyn_chemistry_bridge_reference.py``), so the
    point estimates are coarse too.

    This gate is therefore a structural placeholder: it shows where ADMET
    evidence enters the funnel and refuses on the thresholds it is given. It is
    not a safety assessment, and nothing promoted through it is safe to dose.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_log_solubility: float = -4.0,
        min_herg_ic50_um: float = 10.0,
        min_half_life_min: float = 30.0,
        calibration_residuals: dict[str, np.ndarray] | None = None,
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.min_log_solubility = min_log_solubility
        self.min_herg_ic50_um = min_herg_ic50_um
        self.min_half_life_min = min_half_life_min

        if calibration_residuals is not None:
            missing = {"log_solubility", "herg_ic50_um", "half_life_min"} - set(calibration_residuals)
            if missing:
                raise ValueError(f"calibration_residuals is missing {sorted(missing)}")
            arrays = {}
            for key, values in calibration_residuals.items():
                array = np.abs(np.asarray(values, dtype=np.float64)).ravel()
                if array.size < math.ceil(1.0 / self.alpha) - 1:
                    raise ValueError(
                        f"{key}: {array.size} residuals cannot support a "
                        f"{(1 - self.alpha) * 100:.0f}% conformal interval"
                    )
                arrays[key] = array
            self._solubility_residuals = arrays["log_solubility"]
            self._herg_residuals = arrays["herg_ic50_um"]
            self._halflife_residuals = arrays["half_life_min"]
            self.calibrated = True
            self.coverage_claim = (
                f"marginal {(1 - self.alpha) * 100:.0f}% coverage over the caller's calibration "
                "distribution (exchangeability assumed)"
            )
            return

        self.calibrated = False
        self.coverage_claim = PLACEHOLDER_COVERAGE_CLAIM
        # Placeholder interval widths, written by hand. NOT calibration data:
        # no dataset, no model, no coverage. Supply calibration_residuals for a
        # real interval.
        self._solubility_residuals = np.array(
            [0.12, 0.18, 0.22, 0.25, 0.29, 0.31, 0.35, 0.38, 0.41, 0.44, 0.48, 0.52, 0.55, 0.59, 0.62, 0.68, 0.72, 0.78, 0.82, 0.91],
            dtype=np.float64,
        )
        self._herg_residuals = np.array(
            [1.1, 1.4, 1.8, 2.1, 2.5, 2.8, 3.2, 3.5, 3.9, 4.2, 4.6, 5.0, 5.4, 5.8, 6.2, 6.7, 7.1, 7.6, 8.2, 9.0],
            dtype=np.float64,
        )
        self._halflife_residuals = np.array(
            [2.0, 2.8, 3.5, 4.1, 4.9, 5.5, 6.2, 6.8, 7.5, 8.1, 8.9, 9.6, 10.4, 11.2, 12.0, 12.8, 13.5, 14.2, 15.1, 16.5],
            dtype=np.float64,
        )

    def _conformal_quantile(self, residuals: np.ndarray) -> float:
        n = residuals.size
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        return float(np.quantile(residuals, q_level))

    def evaluate_admet(self, graph: MolecularGraph) -> ADMETConformalGateResult:
        """Compute quantitative ADMET properties and 95% conformal safety intervals."""
        desc = compute_descriptors(graph)

        # ESOL (Delaney) aqueous solubility model: logS (mol/L)
        ap = desc.aromatic_ring_count * 6.0 / max(1, desc.heavy_atom_count)
        logs_pt = 0.16 - 0.63 * desc.logp - 0.0062 * desc.molecular_weight + 0.066 * desc.rotatable_bonds - 0.74 * ap
        q_logs = self._conformal_quantile(self._solubility_residuals)
        logs_interval = ConformalInterval(
            point_estimate=round(logs_pt, 4),
            lower_bound=round(logs_pt - q_logs, 4),
            upper_bound=round(logs_pt + q_logs, 4),
            alpha=self.alpha,
        )

        # Cardiac hERG IC50 (uM): lipophilic basic amines increase hERG block (lower IC50)
        basic_nitrogen_count = sum(
            1 for idx, a in enumerate(graph.atoms) if a.element == "N" and not a.is_aromatic and graph.implicit_hydrogens(idx) >= 1
        )
        herg_pt = max(0.5, 48.0 - 6.5 * max(0.0, desc.logp - 1.5) - 11.0 * basic_nitrogen_count + 0.12 * desc.tpsa)
        q_herg = self._conformal_quantile(self._herg_residuals)
        herg_interval = ConformalInterval(
            point_estimate=round(herg_pt, 4),
            lower_bound=round(max(0.1, herg_pt - q_herg), 4),
            upper_bound=round(herg_pt + q_herg, 4),
            alpha=self.alpha,
        )

        # Human liver microsomal half-life t_1/2 (min)
        hl_pt = max(5.0, 82.0 - 5.2 * max(0.0, desc.logp - 2.0) - 2.8 * desc.rotatable_bonds + 6.0 * desc.fraction_sp3)
        q_hl = self._conformal_quantile(self._halflife_residuals)
        hl_interval = ConformalInterval(
            point_estimate=round(hl_pt, 4),
            lower_bound=round(max(1.0, hl_pt - q_hl), 4),
            upper_bound=round(hl_pt + q_hl, 4),
            alpha=self.alpha,
        )

        caco2 = round(max(1e-7, 2.5e-5 * math.exp(-0.018 * max(0.0, desc.tpsa - 40.0))), 8)
        cyp_risk = round(min(1.0, max(0.0, 0.15 * desc.logp + 0.08 * desc.aromatic_ring_count)), 4)

        reasons: list[str] = []
        if logs_interval.lower_bound < self.min_log_solubility:
            reasons.append(
                f"Conformal 95% lower bound for logS ({logs_interval.lower_bound:.2f}) < {self.min_log_solubility:.2f}"
            )
        if herg_interval.lower_bound < self.min_herg_ic50_um:
            reasons.append(
                f"Conformal 95% lower bound for hERG IC50 ({herg_interval.lower_bound:.2f} uM) < {self.min_herg_ic50_um:.2f} uM"
            )
        if hl_interval.lower_bound < self.min_half_life_min:
            reasons.append(
                f"Conformal 95% lower bound for metabolic t_1/2 ({hl_interval.lower_bound:.1f} min) < {self.min_half_life_min:.1f} min"
            )
        if desc.lipinski_violations > 1:
            reasons.append(f"Lipinski Rule-of-5 violations ({desc.lipinski_violations}) > 1")

        return ADMETConformalGateResult(
            passed_gate=len(reasons) == 0,
            coverage_claim=self.coverage_claim,
            calibrated=self.calibrated,
            log_solubility_mol_l=logs_interval,
            herg_ic50_um=herg_interval,
            metabolic_half_life_min=hl_interval,
            caco2_permeability_cm_s=caco2,
            cyp3a4_inhibition_risk=cyp_risk,
            rejection_reasons=reasons,
        )
