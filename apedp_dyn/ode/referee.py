"""Epistemic Referee contract for continuous ODE and coupled dynamical system validation.

Adheres strictly to AGENTS.md:
- Never inspects development data during hypothesis generation.
- Evaluates candidate ODE rollout on the sealed holdout trajectory.
- Enforces forward trajectory stability, preregistered mean/worst-state R^2 floors
  (callers may tighten but never loosen canonical thresholds), and holdout slice
  burning via ``FullLineageExperimentLedger`` when a candidate fails confirmation.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from apedp_dyn.epistemic.coupled_discovery import CoupledSystemDiscoveryResult
from apedp_dyn.epistemic.experiment_ledger import (
    CandidateLifecycleState,
    DatasetRole,
    FullLineageExperimentLedger,
    fingerprint_holdout_slice,
)
from apedp_dyn.ode.data import OdeTrajectoryData

_UNSTABLE_STATE_MAGNITUDE = 1e12


class EpistemicOdeVerdict(str, Enum):
    """Epistemic taxonomy for continuous dynamical systems."""
    IDENTIFIED_DYNAMICAL_LAW = "IDENTIFIED_DYNAMICAL_LAW"
    PREDICTIVE_WRONG_STRUCTURE = "PREDICTIVE_WRONG_STRUCTURE"
    # FLAW-13: a rollout that is numerically finite yet catastrophically
    # non-predictive (worst-state or mean holdout R^2 < 0) is not "predictive
    # with the wrong structure" — it tracks the holdout WORSE than its own
    # mean would. A dedicated honest verdict keeps R^2 >= 0 wrong-structure
    # cases and negative-R² divergences apart.
    UNSTABLE_DIVERGENT = "UNSTABLE_DIVERGENT"
    UNSTABLE_FORWARD_SIMULATION = "UNSTABLE_FORWARD_SIMULATION"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass(frozen=True)
class EpistemicOdeAdjudication:
    verdict: EpistemicOdeVerdict
    mean_holdout_r2: float
    worst_state_r2: float
    is_stable: bool
    rational_justification: str


def _parse_monomial_factors(
    term: str, name_to_index: dict[str, int], state_variable: str
) -> list[tuple[str, int]]:
    """Parse ``x*x^2*y`` into ``[("x", 1), ("x", 2), ("y", 1)]``.

    Raises on any factor that is not a known state with a positive integer
    power (fail closed: no silent reinterpretation of malformed terms).
    """
    factors = [] if term in ("1", "const", "") else term.split("*")
    parsed: list[tuple[str, int]] = []
    for factor in factors:
        base, sep, power = factor.partition("^")
        exponent = 1
        if sep:
            try:
                exponent = int(power)
            except ValueError as exc:
                raise ValueError(
                    f"Term '{term}' in equation '{state_variable}' references "
                    f"non-integer power '{factor}'."
                ) from exc
            if exponent <= 0:
                raise ValueError(
                    f"Term '{term}' in equation '{state_variable}' references "
                    f"non-positive power '{factor}'."
                )
        if base not in name_to_index:
            raise ValueError(
                f"Term '{term}' in equation '{state_variable}' references unknown "
                f"state '{base}' (available: {sorted(name_to_index)})."
            )
        parsed.append((base, exponent))
    return parsed


def _build_rhs_terms(
    result: CoupledSystemDiscoveryResult, name_to_index: dict[str, int]
) -> list[tuple[str, list[tuple[list[tuple[str, int]], float]]]]:
    """Translate discovered equations into evaluable monomial term lists."""
    rhs_terms: list[tuple[str, list[tuple[list[tuple[str, int]], float]]]] = []
    for eq in result.equations:
        if eq.state_variable not in name_to_index:
            raise ValueError(
                f"Discovered equation for state '{eq.state_variable}' has no matching "
                f"holdout trajectory state (available: {sorted(name_to_index)})."
            )
        terms: list[tuple[list[tuple[str, int]], float]] = []
        if len(eq.active_terms) != len(eq.coefficients):
            raise ValueError(
                f"Equation for state '{eq.state_variable}' has mismatched active_terms "
                f"({len(eq.active_terms)}) and coefficients ({len(eq.coefficients)})."
            )
        for term, coeff in zip(eq.active_terms, eq.coefficients, strict=True):
            terms.append(
                (_parse_monomial_factors(term, name_to_index, eq.state_variable), float(coeff))
            )
        rhs_terms.append((eq.state_variable, terms))
    return rhs_terms


def _evaluate_rhs(
    rhs_terms: list[tuple[str, list[tuple[list[tuple[str, int]], float]]]],
    y: np.ndarray,
    name_to_index: dict[str, int],
) -> np.ndarray:
    out: np.ndarray = np.zeros(len(rhs_terms), dtype=float)
    for i, (_, terms) in enumerate(rhs_terms):
        acc = 0.0
        for factors, coeff in terms:
            prod = 1.0
            for base, exponent in factors:
                value = y[name_to_index[base]]
                # Squaring is the dominant overflow risk at the rollout's
                # instability boundary; overflow is caught downstream by the
                # non-finite guard in _rk4_rollout.
                with np.errstate(over="ignore", invalid="ignore"):
                    prod *= float(value) ** exponent
            acc += coeff * prod
        out[i] = acc
    return out


def _rk4_rollout(
    rhs_terms: list[tuple[str, list[tuple[list[tuple[str, int]], float]]]],
    name_to_index: dict[str, int],
    y0: np.ndarray,
    dt: float,
    n_steps: int,
) -> tuple[np.ndarray, bool]:
    """Fixed-step RK4 rollout of the discovered system from the holdout IC."""
    sim: np.ndarray = np.empty((n_steps + 1, len(y0)), dtype=float)
    sim[0] = y0
    y = np.array(y0, dtype=float)
    for k in range(n_steps):
        with np.errstate(over="ignore", invalid="ignore"):
            k1 = _evaluate_rhs(rhs_terms, y, name_to_index)
            k2 = _evaluate_rhs(rhs_terms, y + 0.5 * dt * k1, name_to_index)
            k3 = _evaluate_rhs(rhs_terms, y + 0.5 * dt * k2, name_to_index)
            k4 = _evaluate_rhs(rhs_terms, y + dt * k3, name_to_index)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) > _UNSTABLE_STATE_MAGNITUDE:
            sim[k + 1:] = np.nan
            return sim, False
        sim[k + 1] = y
    return sim, True


def _r_squared(observed: np.ndarray, simulated: np.ndarray) -> float:
    residual = float(np.sum((observed - simulated) ** 2))
    total = float(np.sum((observed - np.mean(observed)) ** 2))
    if total <= 1e-18:
        return 1.0 if residual <= 1e-18 else float("-inf")
    return 1.0 - residual / total


def _no_looser_floor(name: str, given: float | None, canonical: float) -> float:
    """Allow tightening a preregistered floor, never loosening it."""
    if given is None:
        return float(canonical)
    if isinstance(given, bool):
        raise TypeError(f"{name} must be a finite float, not bool ({given!r})")
    val = float(given)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {given!r}")
    if val < canonical:
        raise ValueError(
            f"{name} cannot be looser than the preregistered canonical floor "
            f"{canonical} (got {val!r})"
        )
    if val > 1.0:
        raise ValueError(f"{name} cannot exceed 1.0 (got {val!r})")
    return val


class OdeReferee:
    """Epistemic referee adjudicating ODE candidate hypotheses.

    The verdict is computed exclusively from a forward RK4 rollout of the
    discovered system on the sealed holdout trajectory. The discovery-side
    in-sample fit statistic is never used as holdout evidence.
    """

    def __init__(
        self,
        min_mean_r2: float | None = None,
        min_worst_r2: float | None = None,
        experiment_ledger: FullLineageExperimentLedger | None = None,
    ):
        # FLAW-13: thresholds come from the preregistered canonical
        # specification (AGENTS.md §1.3), not ad-hoc literals. Explicit
        # constructor arguments may tighten the floors, never loosen them.
        from apedp_dyn.conf.canonical_spec import (
            ODE_REFEREE_MIN_MEAN_R2,
            ODE_REFEREE_MIN_WORST_R2,
        )

        self._min_mean_r2 = _no_looser_floor("min_mean_r2", min_mean_r2, ODE_REFEREE_MIN_MEAN_R2)
        self._min_worst_r2 = _no_looser_floor("min_worst_r2", min_worst_r2, ODE_REFEREE_MIN_WORST_R2)
        self._experiment_ledger = experiment_ledger

    @staticmethod
    def _begin_ledger_exposure(
        ledger: FullLineageExperimentLedger | None,
        candidate_id: str | None,
        dataset_id: str | None,
        slice_identifier: str | None,
        result: CoupledSystemDiscoveryResult,
        states: dict[str, np.ndarray],
        t_vec: np.ndarray,
    ) -> FullLineageExperimentLedger | None:
        if ledger is None:
            return None
        if not candidate_id or not dataset_id or not slice_identifier:
            raise ValueError(
                "candidate_id, dataset_id, and slice_identifier are required when experiment_ledger is supplied"
            )
        formula = "; ".join(eq.formula for eq in result.equations) or "<empty>"
        try:
            ledger.get_candidate(candidate_id)
        except KeyError:
            ledger.register_candidate(
                candidate_id=candidate_id,
                proposer_id="ode_referee",
                formula=formula,
            )
        fp = (
            fingerprint_holdout_slice(
                np.column_stack([states[k] for k in sorted(states)]),
                index=t_vec,
            )
            if states and len(t_vec) > 0
            else None
        )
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
        adjudication: EpistemicOdeAdjudication,
    ) -> EpistemicOdeAdjudication:
        if ledger is not None and candidate_id is not None:
            passed = adjudication.verdict == EpistemicOdeVerdict.IDENTIFIED_DYNAMICAL_LAW
            ledger.update_lifecycle_state(
                candidate_id=candidate_id,
                new_state=(
                    CandidateLifecycleState.CONFIRMED_VALID
                    if passed
                    else CandidateLifecycleState.CONFIRMATION_REJECTED
                ),
                rejection_reason=None if passed else adjudication.rational_justification,
                metrics={
                    "mean_holdout_r2": float(adjudication.mean_holdout_r2),
                    "worst_state_r2": float(adjudication.worst_state_r2),
                },
            )
        return adjudication

    def adjudicate_result(
        self,
        result: CoupledSystemDiscoveryResult,
        holdout_data: OdeTrajectoryData | Mapping[str, Sequence[float]],
        *,
        experiment_ledger: FullLineageExperimentLedger | None = None,
        candidate_id: str | None = None,
        dataset_id: str | None = None,
        slice_identifier: str | None = None,
    ) -> EpistemicOdeAdjudication:
        """Adjudicate a discovered coupled system by forward-integrating it on the sealed holdout.

        ``holdout_data`` must be an :class:`OdeTrajectoryData`; a plain mapping is
        interpreted with unit timestep (documented fallback for callers without a
        time vector). The holdout trajectory must have been held out of discovery.
        """
        if isinstance(holdout_data, OdeTrajectoryData):
            holdout = holdout_data
        elif isinstance(holdout_data, Mapping):
            holdout = OdeTrajectoryData.from_dict(holdout_data, dt=1.0)
        else:
            raise TypeError(
                f"holdout_data must be OdeTrajectoryData or a state mapping, got {type(holdout_data).__name__}"
            )

        states = {name: np.asarray(values, dtype=float) for name, values in holdout.states.items()}
        active_ledger = experiment_ledger if experiment_ledger is not None else self._experiment_ledger
        active_ledger = self._begin_ledger_exposure(
            active_ledger,
            candidate_id,
            dataset_id,
            slice_identifier,
            result,
            states,
            holdout.t,
        )

        n_t = len(holdout.t)
        if not result.equations:
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=EpistemicOdeVerdict.INSUFFICIENT_EVIDENCE,
                    mean_holdout_r2=float("nan"),
                    worst_state_r2=float("nan"),
                    is_stable=False,
                    rational_justification="Discovery result contains no equations to adjudicate.",
                ),
            )
        if n_t < 2:
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=EpistemicOdeVerdict.INSUFFICIENT_EVIDENCE,
                    mean_holdout_r2=float("nan"),
                    worst_state_r2=float("nan"),
                    is_stable=False,
                    rational_justification=f"Holdout trajectory has {n_t} point(s); forward rollout requires >= 2.",
                ),
            )

        if not (math.isfinite(float(holdout.dt)) and float(holdout.dt) > 0.0):
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=EpistemicOdeVerdict.INSUFFICIENT_EVIDENCE,
                    mean_holdout_r2=float("nan"),
                    worst_state_r2=float("nan"),
                    is_stable=False,
                    rational_justification=f"Holdout timestep dt must be finite and > 0 (got {holdout.dt!r}).",
                ),
            )

        # The simulation state vector is ordered by the discovered equations, but
        # the holdout supplies states as a mapping whose *insertion order* need
        # not match. Indexing with holdout-dict positions therefore scrambles
        # coupled dynamics whenever the engine emits equations in a different
        # order, raises IndexError when the holdout carries extra variables, and
        # silently certifies half the physics when the discovery result misses
        # holdout vars entirely. Fail closed on any set mismatch or duplicate
        # state equation, then index y strictly in the discovered equation sequence.
        discovered_states = {eq.state_variable for eq in result.equations}
        if len(discovered_states) != len(result.equations):
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=EpistemicOdeVerdict.INSUFFICIENT_EVIDENCE,
                    mean_holdout_r2=float("nan"),
                    worst_state_r2=float("nan"),
                    is_stable=False,
                    rational_justification=(
                        "Discovery result contains duplicate equations for the same state variable."
                    ),
                ),
            )
        holdout_states = set(states)
        if discovered_states != holdout_states:
            missing = sorted(holdout_states - discovered_states)
            extra = sorted(discovered_states - holdout_states)
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=EpistemicOdeVerdict.INSUFFICIENT_EVIDENCE,
                    mean_holdout_r2=float("nan"),
                    worst_state_r2=float("nan"),
                    is_stable=False,
                    rational_justification=(
                        "Discovered state set does not match the holdout state set; "
                        f"undiscovered holdout states: {missing or 'none'}; "
                        f"equations without a holdout trajectory: {extra or 'none'}. "
                        "No partial system can be certified as a complete dynamical law."
                    ),
                ),
            )

        # State vector and factor lookups both use the discovered equation order.
        state_to_index = {eq.state_variable: idx for idx, eq in enumerate(result.equations)}
        rhs_terms = _build_rhs_terms(result, state_to_index)
        equation_states = [state for state, _ in rhs_terms]
        y0 = np.array([states[state][0] for state in equation_states], dtype=float)

        sim, stable = _rk4_rollout(rhs_terms, state_to_index, y0, float(holdout.dt), n_t - 1)
        if not stable:
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=EpistemicOdeVerdict.UNSTABLE_FORWARD_SIMULATION,
                    mean_holdout_r2=float("nan"),
                    worst_state_r2=float("nan"),
                    is_stable=False,
                    rational_justification=(
                        "Forward integration of the discovered system diverged "
                        f"(non-finite or |state| > {_UNSTABLE_STATE_MAGNITUDE:g}) on the holdout trajectory."
                    ),
                ),
            )

        per_state_r2 = {
            state: _r_squared(states[state], sim[:, j]) for j, state in enumerate(equation_states)
        }
        mean_r2 = float(np.mean(list(per_state_r2.values())))
        worst_r2 = float(np.min(list(per_state_r2.values())))
        metrics = ", ".join(f"{name} R^2={value:.6f}" for name, value in per_state_r2.items())

        if not np.isfinite(mean_r2) or mean_r2 < self._min_mean_r2:
            # FLAW-13: mean or worst-state R^2 < 0 means the rollout tracks the holdout
            # WORSE than the data mean — a catastrophically divergent trajectory,
            # not merely "predictive with the wrong structure".
            divergent = (
                (not np.isfinite(mean_r2))
                or mean_r2 < 0.0
                or (not np.isfinite(worst_r2))
                or worst_r2 < 0.0
            )
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=(
                        EpistemicOdeVerdict.UNSTABLE_DIVERGENT
                        if divergent
                        else EpistemicOdeVerdict.PREDICTIVE_WRONG_STRUCTURE
                    ),
                    mean_holdout_r2=mean_r2,
                    worst_state_r2=worst_r2,
                    is_stable=True,
                    rational_justification=(
                        f"Holdout rollout mean R^2 ({mean_r2:.4f}) below threshold {self._min_mean_r2} "
                        f"[{metrics}]. In-sample kernel fit R^2={result.mean_system_r2:.4f} not used as evidence."
                    ),
                ),
            )

        if not np.isfinite(worst_r2) or worst_r2 < self._min_worst_r2:
            divergent = (not np.isfinite(worst_r2)) or worst_r2 < 0.0
            return self._finalize_ledger(
                active_ledger,
                candidate_id,
                EpistemicOdeAdjudication(
                    verdict=(
                        EpistemicOdeVerdict.UNSTABLE_DIVERGENT
                        if divergent
                        else EpistemicOdeVerdict.PREDICTIVE_WRONG_STRUCTURE
                    ),
                    mean_holdout_r2=mean_r2,
                    worst_state_r2=worst_r2,
                    is_stable=True,
                    rational_justification=(
                        f"Holdout rollout worst-state R^2 ({worst_r2:.4f}) below threshold {self._min_worst_r2} "
                        f"[{metrics}]. In-sample kernel fit R^2={result.mean_system_r2:.4f} not used as evidence."
                    ),
                ),
            )

        return self._finalize_ledger(
            active_ledger,
            candidate_id,
            EpistemicOdeAdjudication(
                verdict=EpistemicOdeVerdict.IDENTIFIED_DYNAMICAL_LAW,
                mean_holdout_r2=mean_r2,
                worst_state_r2=worst_r2,
                is_stable=True,
                rational_justification=(
                    f"Forward holdout rollout satisfies mean and worst-state R^2 criteria [{metrics}]; "
                    "integration remained finite over the full holdout horizon."
                ),
            ),
        )
