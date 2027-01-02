"""Epistemic Referee contract for continuous PDE validation.

Adheres strictly to AGENTS.md:
- Never inspects development data during hypothesis generation.
- Evaluates candidate parameters frozen on the sealed holdout slice.
- Burns holdout slice via ``FullLineageExperimentLedger`` when a candidate fails confirmation.
- Enforces physical causality (thermodynamic arrow of time, accounting for stabilizing
  higher-order even dissipation such as Kuramoto-Sivashinsky biharmonic damping),
  residual whiteness, and computed holdout diagnostics (collinearity, drift, stencil SNR).

``DEFAULT_PDE_MIN_HOLDOUT_R2``, ``DEFAULT_PDE_MIN_PREDICTIVE_R2``, and
``DEFAULT_PDE_MAX_WHITENESS_RHO1`` are module-local defaults, not entries in
``specifications/canonical_preregistered_spec_v1.json`` (AGENTS.md §1.3).
"""
from __future__ import annotations

import math

import numpy as np

from apedp_dyn.epistemic.experiment_ledger import (
    CandidateLifecycleState,
    DatasetRole,
    FullLineageExperimentLedger,
    fingerprint_holdout_slice,
)
from apedp_dyn.epistemic.high_dim_pde import (
    DEFAULT_HIGH_DIM_PDE_MIN_HOLDOUT_R2,
    EpistemicPdeAdjudication,
    EpistemicPdeVerdict,
    HighDimPdeDiscoveryResult,
    adjudicate_high_dim_pde_discovery,
    evaluate_point_cloud_pde_frozen_oos,
)
from apedp_dyn.pde.data import PdePointCloudData
from apedp_dyn.pde.periodic_ns import (
    PeriodicNsAdjudication,
    PeriodicNsCandidate,
    PeriodicNsObservation,
    _finite_real,
    _hash_velocities,
    adjudicate_periodic_ns,
)

DEFAULT_PDE_MIN_HOLDOUT_R2 = 0.95
DEFAULT_PDE_MIN_PREDICTIVE_R2 = 0.40
DEFAULT_PDE_MAX_WHITENESS_RHO1 = 0.50
_WHITENESS_MIN_UNEXPLAINED_VARIANCE = 1e-3
_ISOTROPIC_BIHARMONIC_TOKENS = (
    "biharmonic",
    "laplacian^2",
    "laplacian_sq",
    "lap2",
    "nabla^4",
)
_AXIS_BIHARMONIC_TO_SECOND = {
    "u_xxxx": "u_xx",
    "u_yyyy": "u_yy",
    "u_zzzz": "u_zz",
}
_BIHARMONIC_TOKENS = _ISOTROPIC_BIHARMONIC_TOKENS + tuple(_AXIS_BIHARMONIC_TO_SECOND)


def _is_bare_laplacian_term(term: str) -> bool:
    """True for linear second-order diffusion terms (``laplacian``, ``u_xx``, etc.)."""
    low = term.lower().strip()
    if "*" in low or any(tok in low for tok in _BIHARMONIC_TOKENS):
        return False
    if low in ("u_xx", "u_yy", "u_zz"):
        return True
    return "laplacian" in low


def _is_bare_biharmonic_term(term: str) -> bool:
    """True for linear 4th-order even dissipation terms (e.g. ``u_xxxx``, ``biharmonic_lap2(u)``)."""
    low = term.lower().strip()
    if "*" in low:
        return False
    return any(tok in low for tok in _BIHARMONIC_TOKENS)


def _check_thermodynamic_arrow(
    active_terms: list[str],
    coefficients: list[float],
) -> tuple[bool, str]:
    """Check parabolic/biharmonic ultraviolet well-posedness and thermodynamic arrow of time.

    For ``u_t = c_2 * laplacian(u) + c_4 * laplacian^2(u)``, Fourier mode ``e^{i k.x}``
    has real growth rate ``-c_2 |k|^2 + c_4 |k|^4``:
    - Any positive 4th-order biharmonic coefficient (``c_4 > 0``) causes ultraviolet blowup.
    - A negative 4th-order biharmonic coefficient (``c_4 < 0``, e.g. Kuramoto-Sivashinsky
      ``-u_xx - u_xxxx`` or Cahn-Hilliard) ensures UV dissipation even when ``c_2 < 0``.
    - A negative 2nd-order diffusion term (``c_2 < 0``) without stabilizing 4th-order
      dissipation is ill-posed backward heat diffusion and is rejected.
    """
    if len(active_terms) != len(coefficients):
        raise ValueError(
            f"active_terms ({len(active_terms)}) and coefficients ({len(coefficients)}) must have equal length"
        )
    has_isotropic_stabilizer = False
    stabilized_axes: set[str] = set()
    for term, coeff in zip(active_terms, coefficients, strict=True):
        if not _is_bare_biharmonic_term(term):
            continue
        c_val = float(coeff)
        if c_val > 0.0:
            return (
                False,
                f"Ultraviolet blowup violated: positive 4th-order biharmonic coefficient "
                f"({c_val:.4f} on '{term}') amplifies high-wavenumber modes as exp(+c4*|k|^4*t).",
            )
        if c_val < 0.0:
            low = term.lower().strip()
            if low in _AXIS_BIHARMONIC_TO_SECOND:
                stabilized_axes.add(_AXIS_BIHARMONIC_TO_SECOND[low])
            else:
                has_isotropic_stabilizer = True

    for term, coeff in zip(active_terms, coefficients, strict=True):
        if _is_bare_laplacian_term(term) and float(coeff) < 0.0:
            low = term.lower().strip()
            stabilized = (
                has_isotropic_stabilizer
                or low in stabilized_axes
                or (low in ("laplacian(u)", "laplacian_1d(u)") and "u_xx" in stabilized_axes)
            )
            if not stabilized:
                return (
                    False,
                    f"Thermodynamic arrow of time violated: negative diffusion coefficient "
                    f"({float(coeff):.4f} on '{term}') without stabilizing 4th-order dissipation.",
                )
    return True, ""


def _compute_holdout_diagnostics(
    result: HighDimPdeDiscoveryResult,
    holdout_data: PdePointCloudData,
    h_val: float,
) -> tuple[float, float, float, float]:
    """Compute real collinearity, subwindow drift, stencil SNR, and lag-1 residual |rho_1|."""
    if len(result.active_terms) != len(result.coefficients):
        raise ValueError(
            f"active_terms ({len(result.active_terms)}) and coefficients "
            f"({len(result.coefficients)}) must have equal length"
        )
    if (
        holdout_data.u_anchors is None
        or holdout_data.u_probes_plus is None
        or holdout_data.u_probes_minus is None
    ):
        raise ValueError("holdout_data must contain axis-star probes")

    u_anc = np.asarray(holdout_data.u_anchors, dtype=np.float64)
    u_plus = np.asarray(holdout_data.u_probes_plus, dtype=np.float64)
    u_minus = np.asarray(holdout_data.u_probes_minus, dtype=np.float64)
    nt, m = u_anc.shape
    if nt < 3:
        raise ValueError(f"holdout_data requires at least 3 time steps, got {nt}")
    n_int = nt - 2
    dim = result.dimension

    ut_mat = (u_anc[2:, :] - u_anc[:-2, :]) / (2.0 * holdout_data.dt)
    u_mid = u_anc[1:-1, :]
    d_xk = (u_plus[1:-1, :, :] - u_minus[1:-1, :, :]) / (2.0 * h_val)
    d_xkxk = (u_plus[1:-1, :, :] - 2.0 * u_mid[:, :, None] + u_minus[1:-1, :, :]) / (h_val * h_val)
    lap_mat = np.sum(d_xkxk, axis=-1)
    gsq_mat = np.sum(d_xk * d_xk, axis=-1)

    u_flat = u_mid.ravel()
    lap_flat = lap_mat.ravel()
    gsq_flat = gsq_mat.ravel()
    basis = {
        "u": u_flat,
        "u^2": u_flat * u_flat,
        f"laplacian_{dim}d(u)": lap_flat,
        "|grad_u|^2": gsq_flat,
        f"u*laplacian_{dim}d(u)": u_flat * lap_flat,
    }
    eval_basis = dict(basis)
    eval_basis["laplacian(u)"] = lap_flat
    if dim == 1:
        eval_basis["u_xx"] = lap_flat
        eval_basis["u_x"] = d_xk[:, :, 0].ravel()

    # 1. Pairwise dictionary collinearity (computed over the 5 canonical non-aliased terms)
    cols = list(basis.values())
    corrs: list[float] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v1, v2 = cols[i], cols[j]
            if float(np.std(v1)) > 1e-12 and float(np.std(v2)) > 1e-12:
                r = float(abs(np.corrcoef(v1, v2)[0, 1]))
                if math.isfinite(r):
                    corrs.append(r)
    max_collinearity = max(corrs) if corrs else float("nan")

    # 2. Temporal stencil SNR (honest NaN when too few interior steps to estimate noise)
    if n_int >= 4:
        diff2_ut = ut_mat[2:, :] - 2.0 * ut_mat[1:-1, :] + ut_mat[:-2, :]
        sigma_noise = float(np.std(diff2_ut) / np.sqrt(6.0))
        sigma_signal = float(np.std(ut_mat))
        stencil_snr = sigma_signal / (sigma_noise + 1e-12)
    else:
        stencil_snr = float("nan")

    # 3. Sub-window relative parameter drift across holdout halves
    active_in_basis = [t for t in result.active_terms if t in eval_basis]
    half = n_int // 2
    if half >= 2 and active_in_basis:
        def _fit_half(t_slice: slice) -> np.ndarray:
            design = np.column_stack(
                [eval_basis[t].reshape(n_int, m)[t_slice, :].ravel() for t in active_in_basis]
            )
            y_sub = ut_mat[t_slice, :].ravel()
            reg = 1e-6 * np.eye(design.shape[1])
            coeffs_sub, _, _, _ = np.linalg.lstsq(design.T @ design + reg, design.T @ y_sub, rcond=None)
            _out: np.ndarray = np.asarray(coeffs_sub, dtype=np.float64)
            return _out

        c1 = _fit_half(slice(0, half))
        c2 = _fit_half(slice(half, n_int))
        drifts = [
            abs(float(v1) - float(v2)) / max(abs(float(v1)), abs(float(v2)), 1e-4)
            for v1, v2 in zip(c1, c2, strict=True)
        ]
        subwindow_drift = float(max(drifts)) if drifts else float("nan")
    else:
        subwindow_drift = float("nan")

    # 4. Lag-1 temporal autocorrelation |rho_1| of frozen holdout residuals
    pred_flat = np.zeros_like(ut_mat.ravel())
    for term, coeff in zip(result.active_terms, result.coefficients, strict=True):
        if term in eval_basis:
            pred_flat += float(coeff) * eval_basis[term]
    resid_mat = ut_mat - pred_flat.reshape(n_int, m)
    if n_int >= 2:
        r_prev = resid_mat[:-1, :].ravel()
        r_next = resid_mat[1:, :].ravel()
        if float(np.std(r_prev)) > 1e-12 and float(np.std(r_next)) > 1e-12:
            rho1 = float(abs(np.corrcoef(r_prev, r_next)[0, 1]))
        else:
            rho1 = 0.0
    else:
        rho1 = float("nan")

    return max_collinearity, subwindow_drift, stencil_snr, rho1


class PdeReferee:
    """Epistemic referee adjudicating spatio-temporal PDE candidate hypotheses."""

    def __init__(
        self,
        min_holdout_r2: float = DEFAULT_PDE_MIN_HOLDOUT_R2,
        max_whiteness_rho1: float = DEFAULT_PDE_MAX_WHITENESS_RHO1,
        enforce_thermodynamic_arrow: bool = True,
        min_predictive_r2: float = DEFAULT_PDE_MIN_PREDICTIVE_R2,
        experiment_ledger: FullLineageExperimentLedger | None = None,
    ):
        for name, raw in (
            ("min_holdout_r2", min_holdout_r2),
            ("min_predictive_r2", min_predictive_r2),
            ("max_whiteness_rho1", max_whiteness_rho1),
        ):
            if isinstance(raw, bool):
                raise TypeError(f"{name} must be a finite float, not bool ({raw!r})")
        if not (math.isfinite(min_holdout_r2) and DEFAULT_PDE_MIN_HOLDOUT_R2 <= min_holdout_r2 <= 1.0):
            raise ValueError(
                f"min_holdout_r2 must be in [{DEFAULT_PDE_MIN_HOLDOUT_R2}, 1.0] (cannot loosen floor), "
                f"got {min_holdout_r2!r}"
            )
        if not (
            math.isfinite(min_predictive_r2)
            and DEFAULT_PDE_MIN_PREDICTIVE_R2 <= min_predictive_r2 <= min_holdout_r2
        ):
            raise ValueError(
                f"min_predictive_r2 must be in [{DEFAULT_PDE_MIN_PREDICTIVE_R2}, min_holdout_r2], "
                f"got {min_predictive_r2!r}"
            )
        if not (math.isfinite(max_whiteness_rho1) and 0.0 < max_whiteness_rho1 <= DEFAULT_PDE_MAX_WHITENESS_RHO1):
            raise ValueError(
                f"max_whiteness_rho1 must be in (0.0, {DEFAULT_PDE_MAX_WHITENESS_RHO1}] (cannot loosen ceiling), "
                f"got {max_whiteness_rho1!r}"
            )
        self._min_holdout_r2 = float(min_holdout_r2)
        self._min_predictive_r2 = float(min_predictive_r2)
        self._max_whiteness_rho1 = float(max_whiteness_rho1)
        self._enforce_thermodynamic_arrow = bool(enforce_thermodynamic_arrow)
        self._experiment_ledger = experiment_ledger

    def _begin_ledger_exposure(
        self,
        ledger: FullLineageExperimentLedger | None,
        candidate_id: str | None,
        dataset_id: str | None,
        slice_identifier: str | None,
        formula: str,
        holdout_anchors: np.ndarray,
    ) -> FullLineageExperimentLedger | None:
        if ledger is None:
            return None
        if not candidate_id or not dataset_id or not slice_identifier:
            raise ValueError(
                "candidate_id, dataset_id, and slice_identifier are required when experiment_ledger is supplied"
            )
        try:
            ledger.get_candidate(candidate_id)
        except KeyError:
            ledger.register_candidate(
                candidate_id=candidate_id,
                proposer_id="pde_referee",
                formula=formula,
            )
        fp = fingerprint_holdout_slice(holdout_anchors)
        ledger.record_data_exposure(
            candidate_id=candidate_id,
            dataset_id=dataset_id,
            slice_identifier=slice_identifier,
            role=DatasetRole.CONFIRMATION_HOLDOUT,
            outcome_status="IN_PROGRESS",
            fingerprint=fp,
        )
        return ledger

    @staticmethod
    def _finalize_ledger(
        ledger: FullLineageExperimentLedger | None,
        candidate_id: str | None,
        adjudication: EpistemicPdeAdjudication,
    ) -> None:
        if ledger is None or candidate_id is None:
            return
        passed = adjudication.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW
        ledger.update_lifecycle_state(
            candidate_id=candidate_id,
            new_state=(
                CandidateLifecycleState.CONFIRMED_VALID
                if passed
                else CandidateLifecycleState.CONFIRMATION_REJECTED
            ),
            rejection_reason=None if passed else adjudication.rational_justification,
            metrics={"frozen_oos_r2": float(adjudication.frozen_oos_r2)},
        )

    def adjudicate_result(
        self,
        result: HighDimPdeDiscoveryResult,
        holdout_data: PdePointCloudData,
        *,
        experiment_ledger: FullLineageExperimentLedger | None = None,
        candidate_id: str | None = None,
        dataset_id: str | None = None,
        slice_identifier: str | None = None,
    ) -> EpistemicPdeAdjudication:
        """Adjudicate a discovered PDE result against a sealed holdout point cloud."""
        if holdout_data.u_anchors is None or holdout_data.u_probes_plus is None or holdout_data.u_probes_minus is None:
            raise ValueError("holdout_data must contain axis-star probes for frozen evaluation")

        active_ledger = experiment_ledger if experiment_ledger is not None else self._experiment_ledger
        active_ledger = self._begin_ledger_exposure(
            active_ledger,
            candidate_id,
            dataset_id,
            slice_identifier,
            result.formula,
            holdout_data.u_anchors,
        )

        h_val = holdout_data.h if holdout_data.h is not None else 0.04
        # Evaluate frozen coefficients on unseen holdout
        frozen_r2 = evaluate_point_cloud_pde_frozen_oos(
            result,
            holdout_data.u_anchors,
            holdout_data.u_probes_plus,
            holdout_data.u_probes_minus,
            dt=holdout_data.dt,
            h=h_val,
        )
        max_collinearity, subwindow_drift, stencil_snr, whiteness_rho1 = _compute_holdout_diagnostics(
            result, holdout_data, h_val
        )

        # Enforce thermodynamic arrow of time & ultraviolet well-posedness
        if self._enforce_thermodynamic_arrow:
            arrow_ok, arrow_msg = _check_thermodynamic_arrow(result.active_terms, result.coefficients)
            if not arrow_ok:
                adj = EpistemicPdeAdjudication(
                    verdict=EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE,
                    discovered=result,
                    frozen_oos_r2=float(frozen_r2),
                    max_dictionary_collinearity=max_collinearity,
                    subwindow_max_rel_drift=subwindow_drift,
                    stencil_snr=stencil_snr,
                    rational_justification=f"{arrow_msg} (lag-1 residual |rho1|={whiteness_rho1:.4f}).",
                )
                self._finalize_ledger(active_ledger, candidate_id, adj)
                return adj

        if not math.isfinite(frozen_r2) or frozen_r2 < self._min_predictive_r2:
            verdict = EpistemicPdeVerdict.REJECTED_NO_CANDIDATE
            reason = (
                f"Catastrophic holdout collapse with R^2={frozen_r2:.6f} "
                f"< {self._min_predictive_r2} (lag-1 residual |rho1|={whiteness_rho1:.4f})."
            )
        elif frozen_r2 < self._min_holdout_r2:
            verdict = EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE
            reason = (
                f"Holdout R^2={frozen_r2:.6f} below causal threshold {self._min_holdout_r2} "
                f"(lag-1 residual |rho1|={whiteness_rho1:.4f})."
            )
        elif (
            (1.0 - frozen_r2) > _WHITENESS_MIN_UNEXPLAINED_VARIANCE
            and math.isfinite(whiteness_rho1)
            and whiteness_rho1 > self._max_whiteness_rho1
        ):
            verdict = EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE
            reason = (
                f"Holdout residuals fail whiteness check: lag-1 |rho1|={whiteness_rho1:.4f} "
                f"> {self._max_whiteness_rho1} with nontrivial residual variance "
                f"(R^2={frozen_r2:.6f}); structured unmodeled dynamics suspected."
            )
        else:
            verdict = EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW
            reason = (
                f"Passed frozen holdout confirmation with R^2={frozen_r2:.6f} >= {self._min_holdout_r2} "
                f"(lag-1 residual |rho1|={whiteness_rho1:.4f})."
            )

        adj = EpistemicPdeAdjudication(
            verdict=verdict,
            discovered=result,
            frozen_oos_r2=float(frozen_r2),
            max_dictionary_collinearity=max_collinearity,
            subwindow_max_rel_drift=subwindow_drift,
            stencil_snr=stencil_snr,
            rational_justification=reason,
        )
        self._finalize_ledger(active_ledger, candidate_id, adj)
        return adj

    def adjudicate_full(
        self,
        result: HighDimPdeDiscoveryResult,
        dev_data: PdePointCloudData,
        holdout_data: PdePointCloudData,
        *,
        experiment_ledger: FullLineageExperimentLedger | None = None,
        candidate_id: str | None = None,
        dataset_id: str | None = None,
        slice_identifier: str | None = None,
    ) -> EpistemicPdeAdjudication:
        """Adjudicate via the full 5-way epistemic taxonomy with both dev and holdout data."""
        if (dev_data.u_anchors is None or dev_data.u_probes_plus is None or dev_data.u_probes_minus is None
                or holdout_data.u_anchors is None or holdout_data.u_probes_plus is None
                or holdout_data.u_probes_minus is None):
            raise ValueError("Both dev_data and holdout_data must contain axis-star probes")
        active_ledger = experiment_ledger if experiment_ledger is not None else self._experiment_ledger
        active_ledger = self._begin_ledger_exposure(
            active_ledger,
            candidate_id,
            dataset_id,
            slice_identifier,
            result.formula,
            holdout_data.u_anchors,
        )
        h_val = holdout_data.h if holdout_data.h is not None else 0.04
        adj = adjudicate_high_dim_pde_discovery(
            result,
            dev_data.u_anchors,
            dev_data.u_probes_plus,
            dev_data.u_probes_minus,
            holdout_data.u_anchors,
            holdout_data.u_probes_plus,
            holdout_data.u_probes_minus,
            dt=holdout_data.dt,
            h=h_val,
            min_causal_oos_r2=max(self._min_holdout_r2, DEFAULT_HIGH_DIM_PDE_MIN_HOLDOUT_R2),
            min_predictive_r2=self._min_predictive_r2,
        )
        if self._enforce_thermodynamic_arrow:
            arrow_ok, arrow_msg = _check_thermodynamic_arrow(result.active_terms, result.coefficients)
            if not arrow_ok and adj.verdict == EpistemicPdeVerdict.IDENTIFIED_CAUSAL_LAW:
                adj = EpistemicPdeAdjudication(
                    verdict=EpistemicPdeVerdict.PREDICTIVE_WRONG_STRUCTURE,
                    discovered=adj.discovered,
                    frozen_oos_r2=adj.frozen_oos_r2,
                    max_dictionary_collinearity=adj.max_dictionary_collinearity,
                    subwindow_max_rel_drift=adj.subwindow_max_rel_drift,
                    stencil_snr=adj.stencil_snr,
                    rational_justification=arrow_msg,
                )
        self._finalize_ledger(active_ledger, candidate_id, adj)
        return adj


    def adjudicate_periodic_incompressible(
        self,
        result: PeriodicNsCandidate,
        development: PeriodicNsObservation,
        holdout: PeriodicNsObservation,
        *,
        experiment_ledger: FullLineageExperimentLedger | None = None,
        candidate_id: str | None = None,
        dataset_id: str | None = None,
        slice_identifier: str | None = None,
    ) -> PeriodicNsAdjudication:
        """Admit only scoped manufactured vector/pressure PDE observations.

        This independent path is deliberately distinct from the scalar R²
        taxonomy: passing sampled manufactured identities is not an unrestricted
        causal-law proof. Reused/relabelled observations fail before scoring.
        An optional existing lineage ledger retains the same holdout burn rules.
        """
        if not isinstance(result, PeriodicNsCandidate) or not isinstance(development, PeriodicNsObservation) or not isinstance(holdout, PeriodicNsObservation):
            return PeriodicNsAdjudication(False, "typed development/candidate/holdout required", {}, {})
        if not all(_finite_real(x) for x in (result.viscosity, result.advection, result.pressure)):
            return PeriodicNsAdjudication(False, "invalid candidate coefficients", {}, {})
        if result.training_velocity_hashes != _hash_velocities(development):
            return PeriodicNsAdjudication(False, "development provenance mismatch", {}, {})
        same_control = (
            development.family, development.wave, development.amplitudes, development.reference_viscosity
        ) == (holdout.family, holdout.wave, holdout.amplitudes, holdout.reference_viscosity)
        if same_control:
            dev_times = [development.center_time + j * development.dt for j in range(-2, 3)]
            hold_times = [holdout.center_time + j * holdout.dt for j in range(-2, 3)]
            if any(abs(a-b) <= math.ulp(max(abs(a), abs(b))) * 4 for a in dev_times for b in hold_times):
                return PeriodicNsAdjudication(False, "development/holdout times overlap across grid resolutions", {}, {})
        ledger = experiment_ledger if experiment_ledger is not None else self._experiment_ledger
        # Bind the burn to observed velocity independently of pressure gauge
        # and pressure revisions; changing pressure must not revive the same
        # failed held-out velocity. Pressure is still checked in adjudication.
        observations = holdout.velocity.reshape(5, -1)
        ledger = self._begin_ledger_exposure(ledger, candidate_id, dataset_id, slice_identifier,
                                             result.formula, observations)
        adj = adjudicate_periodic_ns(result, holdout)
        if ledger is not None and candidate_id is not None:
            ledger.update_lifecycle_state(
                candidate_id=candidate_id,
                new_state=(CandidateLifecycleState.CONFIRMED_VALID if adj.accepted
                           else CandidateLifecycleState.CONFIRMATION_REJECTED),
                rejection_reason=None if adj.accepted else adj.reason,
                metrics=adj.residuals,
            )
        return adj
