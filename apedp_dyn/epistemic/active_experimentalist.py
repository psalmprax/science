"""Level-5 roadmap Pillar 3: Closed-Loop Active Experimental Disambiguation.

When adjudication halts at MULTI_HYPOTHESIS, this layer does NOT stop — it
designs the experiment that destroys the ambiguity, on the proposer side of
the referee separation:

1. Maximal epistemic divergence: with surviving hypotheses f_1..f_n over a
   declared domain, the objective is

     D(x) = max_{i<j} |f_i(x) - f_j(x)| - k * sigma_noise

   with k imported from the frozen active-disambiguation policy
   (`DEFAULT_DETECTABILITY_K`) — the same noise-normalized detectability
   bar the E4 policy already pinned; no new epistemic threshold is
   declared here. x* = argmax D(x) over the domain grid.
2. Structured acquisition orders: `DataAcquisitionOrder` carries the
   variable, the clustered target_ranges around the top divergence
   coordinates and the rationale. The external acquisition source (robot
   lab, sensor stream, synthetic counterfactual) is a CALLABLE the caller
   supplies — this module never fabricates data.
3. Referee handoff: acquired points are validated (inside the ordered
   ranges, finite) and reduced to per-hypothesis residuals the CALLER
   feeds to `adjudicate()`. No promotion or rejection is decided here —
   the proposer/referee separation (AGENTS §1.1) is absolute: an
   experimentalist that re-adjudicated its own loops would be grading its
   own homework.

Flaw-contract notes:
- Orders are DETERMINISTIC functions of (hypotheses, domain, sigma):
  frozen grids, no sampling, no seeds to tune.
- Empty-order emission (D(x*) <= 0 everywhere) is the honest
  INSUFFICIENT_DISAMBIGUATION outcome, NOT a permission to loosen k.
Status: experimental (Level-5 roadmap Phase 3; referee stays cryptographic).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.special import roots_hermitenorm

from apedp_dyn.epistemic.active_disambiguation.policy import DEFAULT_DETECTABILITY_K

__all__ = [
    "DOMAIN_GRID_DEFAULT",
    "INFO_GAIN_STOP_EPS",
    "DataAcquisitionOrder",
    "ExperimentOrder",
    "OrderRoundResult",
    "closed_loop_order",
    "design_experiment_orders",
    "design_information_orders",
    "expected_information_gain",
    "record_order_results",
    "referee_handoff",
]

DOMAIN_GRID_DEFAULT = 400
NORMAL_QUADRATURE_POINTS = 600  # deterministic divergence grid; documented heuristic
RANGE_MERGE_GAP_FRACTION = 0.05  # cluster optima closer than 5% of the domain
RANGE_PAD_FRACTION = 0.01  # pad each emitted range by 1% so boundary x* is reachable
MAX_RANGES_PER_ORDER = 2


@dataclass(frozen=True)
class DataAcquisitionOrder:
    variable: str
    target_ranges: tuple[tuple[float, float], ...]
    rationale: str = ""
    pole_margin: float = float("nan")  # D value at the emitted x*


@dataclass(frozen=True)
class OrderRoundResult:
    rounds: int
    orders: tuple[DataAcquisitionOrder, ...]
    accepted_points: int
    rejected_points: int
    referee_handoff: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    notes: str = ""


def design_experiment_orders(
    hypotheses: Mapping[str, Callable[[float], float]],
    domain: tuple[float, float],
    sigma_noise: float,
    variable: str = "x",
    detectability_k: float = DEFAULT_DETECTABILITY_K,
    n_grid: int = DOMAIN_GRID_DEFAULT,
) -> tuple[DataAcquisitionOrder, ...]:
    """x* = argmax (max pairwise divergence) − k·sigma on a frozen grid."""
    if len(hypotheses) < 2:
        raise ValueError("active disambiguation needs >= 2 surviving hypotheses")
    if not (sigma_noise > 0):
        raise ValueError("sigma_noise must be positive (the noise model is not optional)")
    lo, hi = float(domain[0]), float(domain[1])
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError(f"invalid domain {domain}")
    grid = np.linspace(lo, hi, n_grid)
    names = tuple(hypotheses)
    preds = np.column_stack([np.asarray([hypotheses[n](v) for v in grid], dtype=float) for n in names])
    # Pairwise max-gap per grid point (n_pairs, n_grid) → collapse over pairs.
    gap_matrix = np.stack([np.abs(preds[:, i] - preds[:, j])
                           for i in range(len(names)) for j in range(i + 1, len(names))])
    gaps = gap_matrix.max(axis=0)
    d = gaps - detectability_k * sigma_noise
    x_star = int(np.argmax(d))
    if d[x_star] <= 0:
        return ()  # INSUFFICIENT_DISAMBIGUATION: no experiment distinguishes survivors
    # Cluster grid coordinates whose D > 0 into contiguous ranges.
    above = np.where(d > 0)[0]
    gap_idx = int(np.ceil(RANGE_MERGE_GAP_FRACTION * n_grid))
    clusters: list[list[int]] = [[int(above[0])]]
    for idx in above[1:]:
        if idx - clusters[-1][-1] <= gap_idx:
            clusters[-1].append(int(idx))
        else:
            clusters.append([int(idx)])
    clusters.sort(key=lambda c: -float(d[c].max()))
    clusters = clusters[:MAX_RANGES_PER_ORDER]
    pad = RANGE_PAD_FRACTION * (hi - lo)
    ranges: list[tuple[float, float]] = []
    for c in clusters:
        r_lo = max(lo, float(grid[min(c)]) - pad)
        r_hi = min(hi, float(grid[max(c)]) + pad)
        ranges.append((float(r_lo), float(r_hi)))
    rationale = (
        f"argmax over frozen grid of {len(names)}-hypothesis divergence minus "
        f"k*sigma (k={detectability_k}); primary x*={float(grid[x_star]):.6g}, "
        f"D(x*)={float(d[x_star]):.6g}"
    )
    pole = float(d[x_star])
    out = []
    for k_idx, (r_lo, r_hi) in enumerate(ranges):
        out.append(DataAcquisitionOrder(variable, ((r_lo, r_hi),),
                                        rationale if k_idx == 0 else f"secondary divergence band of: {rationale}",
                                        pole))
    return tuple(out)


def _real_readings(values: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(values):
        raise ValueError("measurements must be real")
    if np.ma.isMaskedArray(values):
        filled: np.ndarray = np.ma.asarray(values, dtype=float).filled(np.nan)
        return filled
    readings: np.ndarray = np.asarray(values, dtype=float)
    return readings


def record_order_results(
    order: ExperimentOrder | DataAcquisitionOrder,
    x_new: np.ndarray,
    y_new: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Validate acquired points against the order's ranges (fail-closed).

    Returns (x_ok, y_ok, n_accepted, n_rejected). Points outside every
    target range or non-finite are REJECTED, not clamped — an acquisition
    source that silently returns out-of-band values is a broken instrument,
    and clamping would launder its failure into referee evidence.
    """
    x_new = _real_readings(x_new)
    y_new = _real_readings(y_new)
    if x_new.ndim != 1 or y_new.ndim != 1:
        raise ValueError("one coordinate and one scalar reading per observation are required")
    if x_new.shape != y_new.shape:
        raise ValueError("x_new and y_new shapes differ")
    in_band: np.ndarray = np.zeros(len(x_new), dtype=bool)
    for r_lo, r_hi in order.target_ranges:
        in_band |= (x_new >= r_lo) & (x_new <= r_hi)
    ok = in_band & np.isfinite(x_new) & np.isfinite(y_new)
    return x_new[ok], y_new[ok], int(ok.sum()), int((~ok).sum())


def referee_handoff(
    hypotheses: Mapping[str, Callable[[float], float]],
    x_eval: np.ndarray,
    y_obs: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Per-hypothesis residuals on the acquired points (input to adjudicate()).

    Keys: ``observations`` -> {"x_eval","y_obs"}; one entry per hypothesis
    name -> {"residuals", "predictions"}. The user of adjudicate() does the
    verdict; this layer only packages its inputs.
    """
    x_eval = _real_readings(x_eval)
    y_obs = _real_readings(y_obs)
    if "observations" in hypotheses:
        raise ValueError("observations is reserved for the referee handoff")
    if x_eval.ndim != 1 or x_eval.shape != y_obs.shape:
        raise ValueError("one scalar reading per coordinate is required")
    if not (np.isfinite(x_eval).all() and np.isfinite(y_obs).all()):
        raise ValueError("referee observations must be finite")
    out: dict[str, dict[str, np.ndarray]] = {
        "observations": {"x_eval": x_eval, "y_obs": y_obs}
    }
    for name, fn in hypotheses.items():
        pred: np.ndarray = _real_readings(np.asarray([fn(v) for v in x_eval]))
        if pred.shape != y_obs.shape or not np.isfinite(pred).all():
            raise ValueError(f"{name} must predict one finite value at each observation")
        with np.errstate(over="ignore"):
            residuals = y_obs - pred
        if not np.isfinite(residuals).all():
            raise ValueError(f"{name} has a non-finite residual")
        out[name] = {"residuals": residuals, "predictions": pred}
    return out


def closed_loop_order(
    hypotheses: Mapping[str, Callable[[float], float]],
    domain: tuple[float, float],
    sigma_noise: float,
    acquisition: Callable[[DataAcquisitionOrder], tuple[np.ndarray, np.ndarray]],
    variable: str = "x",
    rounds: int = 3,
    detectability_k: float = DEFAULT_DETECTABILITY_K,
) -> OrderRoundResult:
    """Emit orders, ingest acquired data, shrink ambiguity per round.

    The acquisition callable returns (x_new, y_new) for each order; points
    outside the ordered ranges are REJECTED and counted. After every round
    the loop re-scores the divergence: if the survivors' objective collapses
    below the detectability bar on the frozen grid, the loop stops honestly
    and hands the residuals to the caller for the referee, never deciding
    promotion internally.
    """
    orders_all: list[DataAcquisitionOrder] = []
    xs_used: list[np.ndarray] = []
    ys_used: list[np.ndarray] = []
    accepted_total = rejected_total = 0
    notes = ""
    survived = dict(hypotheses)
    for r in range(rounds):
        orders = design_experiment_orders(survived, domain, sigma_noise, variable,
                                          detectability_k)
        if not orders:
            notes = f"round {r}: objective below the detectability bar on the frozen grid"
            break
        orders_all.extend(orders)
        x_new, y_new = acquisition(orders[0])
        x_ok, y_ok, n_ok, n_rej = record_order_results(orders[0], x_new, y_new)
        accepted_total += n_ok
        rejected_total += n_rej
        if n_ok == 0:
            notes = f"round {r}: acquisition returned no in-band points (instrument honesty enforced)"
            break
        # Survivors that cannot follow the acquired data are re-scored NEXT
        # round by the referee; the loop's own narrowing is by divergence
        # only, which is proposer-side information.
        xs_used.append(x_ok)
        ys_used.append(y_ok)
        survived = dict(hypotheses)  # frozen: re-scoring happens through the referee
    handoff = referee_handoff(hypotheses, np.concatenate(xs_used) if xs_used else np.array([]),
                              np.concatenate(ys_used) if ys_used else np.array([]))
    return OrderRoundResult(rounds=len(orders_all), orders=tuple(orders_all),
                            accepted_points=accepted_total, rejected_points=rejected_total,
                            referee_handoff=handoff, notes=notes)


# ---------------------------------------------------------------------------
# EHI external-review redesign: raw prediction-difference maximization is
# not an experiment-design objective — an unbounded gap can select regions
# where measurement is unreliable, unsafe, or pure extrapolation. The
# principled objective is expected information gain I(H; Y | x, D_observed),
# computed EXACTLY here for Gaussian observation noise by quadrature over
# the predictive mixture (uniform hypothesis priors), minus feasibility and
# cost. The divergence orders above remain as the cheap screening objective;
# the information layer is what leaves the building to a lab.
# ---------------------------------------------------------------------------

INFO_GAIN_STOP_EPS = 1e-3  # nats; below this, no honest experiment exists


@dataclass(frozen=True)
class ExperimentOrder:
    """A structured acquisition request (EHI field-complete)."""

    variable: str
    target_ranges: tuple[tuple[float, float], ...]
    hypotheses: tuple[str, ...]
    predicted_outcomes: dict[str, float]
    expected_information_gain: float  # nats at the primary x*
    measurement_precision: float  # largest sigma that keeps the gain alive
    cost: float
    decision_criterion: str
    rationale: str = ""


def _predictions_at(hypotheses: Mapping[str, Callable[[float], float]], x: float) -> np.ndarray:
    means = _real_readings(np.asarray([fn(x) for fn in hypotheses.values()]))
    if means.ndim != 1 or not np.isfinite(means).all():
        raise ValueError("expected one finite prediction from each hypothesis")
    return means


@lru_cache
def _normal_quadrature(n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = roots_hermitenorm(n)
    return nodes, weights / weights.sum()


def expected_information_gain(
    hypotheses: Mapping[str, Callable[[float], float]],
    x: float,
    sigma_noise: float,
    n_quad: int = NORMAL_QUADRATURE_POINTS,
) -> float:
    """I(H;Y|x) for Gaussian observation noise (nats), by deterministic quadrature.

    Priors are uniform. The predictive density is the mixture
    p(y|x) = (1/N) sum_h N(y; mu_h(x), sigma²), and
    I = integral p(y) sum_h P(h|y) log(N P(h|y)) dy.
    The posterior is normalized from the component densities (not from the
    mixture density alone), and trapezoidal integration includes the y-grid
    spacing. Identical predictions therefore yield zero information, while
    well-separated predictions approach log(N).
    """
    if len(hypotheses) < 2:
        raise ValueError("information gain needs at least two hypotheses")
    if not (np.isfinite(sigma_noise) and sigma_noise > 0):
        raise ValueError("sigma_noise must be finite and positive")
    if isinstance(n_quad, bool) or not isinstance(n_quad, int) or n_quad < 2:
        raise ValueError("n_quad must be an integer >= 2")
    if not np.isfinite(x):
        raise ValueError("experiment coordinate x must be finite")

    try:
        mus = _predictions_at(hypotheses, float(x))
    except (TypeError, ValueError, ArithmeticError):
        return float("-inf")
    return _gain_from_means(mus, sigma_noise, n_quad)


def _gain_from_means(mus: np.ndarray, sigma_noise: float, n_quad: int) -> float:
    # Integrate each predictive density in its own standard normal coordinates.
    # A single grid in observation units can miss every peak for separated means.
    z, weights = _normal_quadrature(n_quad)
    n_hypotheses = len(mus)
    log_count = math.log(n_hypotheses)
    contributions = []
    with np.errstate(over="ignore", under="ignore"):
        for mu in mus:
            offsets = (mu - mus) / sigma_noise
            log_ratios = (z**2 - (z + offsets[:, None]) ** 2) / 2.0
            log_posterior = -np.logaddexp.reduce(log_ratios, axis=0)
            contributions.append(float(weights @ (log_count + log_posterior)))
    information = math.fsum(contributions) / n_hypotheses
    if not np.isfinite(information):
        return float("-inf")
    # Numerical quadrature can produce tiny negative values or overshoot log(N).
    return float(np.clip(information, 0.0, math.log(n_hypotheses)))

def design_information_orders(
    hypotheses: Mapping[str, Callable[[float], float]],
    domain: tuple[float, float],
    sigma_noise: float,
    variable: str = "x",
    cost_model: Callable[[float], float] | None = None,
    feasible_ranges: tuple[tuple[float, float], ...] = (),
    grid_n: int = DOMAIN_GRID_DEFAULT,
) -> tuple[ExperimentOrder, ...]:
    """x* = argmax I(H;Y|x) subject to feasible ranges, cost, noise.

    Orders remain proposer-side acquisition suggestions only. The caller must
    acquire data, hand it to the independent referee, and apply the separate
    evidence/promotion policy. Infeasible coordinates are never included in an
    emitted acquisition range.
    """
    if len(hypotheses) < 2:
        raise ValueError("information design needs >= 2 competing hypotheses")
    if not (np.isfinite(sigma_noise) and sigma_noise > 0):
        raise ValueError(
            "invalid measurement noise model sigma_noise=" + repr(sigma_noise)
            + " — information-objective design is undefined without a positive"
            " noise reference; refusing a silent fallback"
        )
    if isinstance(grid_n, bool) or not isinstance(grid_n, int) or grid_n < 2:
        raise ValueError("grid_n must be an integer >= 2")
    lo, hi = float(domain[0]), float(domain[1])
    if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
        raise ValueError(f"invalid domain {domain}")

    if feasible_ranges:
        clipped: list[tuple[float, float]] = []
        for f_lo, f_hi in feasible_ranges:
            f_lo, f_hi = float(f_lo), float(f_hi)
            if not (np.isfinite(f_lo) and np.isfinite(f_hi) and f_hi >= f_lo):
                raise ValueError(f"invalid feasible range {(f_lo, f_hi)}")
            left, right = max(lo, f_lo), min(hi, f_hi)
            if left <= right:
                clipped.append((left, right))
        clipped.sort()
        feasible_bounds: list[tuple[float, float]] = []
        for left, right in clipped:
            if feasible_bounds and left <= feasible_bounds[-1][1]:
                previous_left, previous_right = feasible_bounds[-1]
                feasible_bounds[-1] = (previous_left, max(previous_right, right))
            else:
                feasible_bounds.append((left, right))
    else:
        feasible_bounds = [(lo, hi)]
    if not feasible_bounds:
        return ()

    grid = np.linspace(lo, hi, grid_n)
    feasible_components: np.ndarray = np.full(len(grid), -1, dtype=int)
    for component, (f_lo, f_hi) in enumerate(feasible_bounds):
        feasible_components[(grid >= f_lo) & (grid <= f_hi)] = component
    feasible = feasible_components >= 0
    if not feasible.any():
        return ()

    names = tuple(hypotheses)
    predictions: dict[int, dict[str, float]] = {}
    mi: np.ndarray = np.zeros(len(grid), dtype=float)
    for index in np.flatnonzero(feasible):
        try:
            means = _predictions_at(hypotheses, float(grid[index]))
        except (TypeError, ValueError, ArithmeticError) as exc:
            raise ValueError("one or more hypotheses produced non-finite predictions in the feasible domain") from exc
        predictions[int(index)] = dict(zip(names, means.tolist(), strict=True))
        mi[index] = _gain_from_means(means, sigma_noise, NORMAL_QUADRATURE_POINTS)
    if not np.all(np.isfinite(mi[feasible])):
        raise ValueError("one or more hypotheses produced non-finite predictions in the feasible domain")

    if cost_model is not None:
        costs: np.ndarray = np.zeros(len(grid), dtype=float)
        costs[feasible] = np.asarray(
            [float(cost_model(float(grid[index]))) for index in np.where(feasible)[0]],
            dtype=float,
        )
        if not np.all(np.isfinite(costs[feasible])) or np.any(costs[feasible] < 0.0):
            raise ValueError("cost_model must return finite, non-negative costs throughout the feasible domain")
        cost_scale = float(np.max(costs[feasible]))
        if cost_scale > 0.0:
            discount = 1.0 - 0.5 * costs / cost_scale
        else:
            discount = np.ones_like(costs)
        utility = np.where(feasible, mi * discount, float("-inf"))
    else:
        utility = np.where(feasible, mi, float("-inf"))

    x_star = int(np.argmax(utility))
    if not np.isfinite(utility[x_star]) or mi[x_star] <= INFO_GAIN_STOP_EPS:
        return ()

    # Keep only near-optimal feasible points, and never bridge an infeasible gap.
    near = feasible & (utility >= utility[x_star] - 1e-12)
    indices = np.where(near)[0]
    gap_idx = max(1, int(np.ceil(RANGE_MERGE_GAP_FRACTION * grid_n)))
    clusters: list[list[int]] = [[int(indices[0])]]
    for index in indices[1:]:
        previous = clusters[-1][-1]
        if (
            index - previous <= gap_idx
            and feasible_components[previous] == feasible_components[int(index)]
        ):
            clusters[-1].append(int(index))
        else:
            clusters.append([int(index)])
    clusters.sort(key=lambda cluster: -float(utility[cluster].max()))
    clusters = clusters[:MAX_RANGES_PER_ORDER]

    pad = RANGE_PAD_FRACTION * (hi - lo)
    orders: list[ExperimentOrder] = []
    for cluster in clusters:
        # Bind the predictions, uncertainty and cost to this feasible range.
        selected = max(cluster, key=lambda i: utility[i])
        x_primary = float(grid[selected])
        preds = predictions[selected]
        gap = max(preds.values()) - min(preds.values())
        precision = gap / DEFAULT_DETECTABILITY_K if gap > 0 else sigma_noise
        if not math.isfinite(precision):
            raise ValueError("measurement precision must be finite")
        component_id = int(feasible_components[min(cluster)])
        allowed = (
            feasible_bounds[component_id]
            if 0 <= component_id < len(feasible_bounds)
            and int(feasible_components[max(cluster)]) == component_id
            else None
        )
        if allowed is None:
            # The cluster is split by a gap between feasible intervals.
            continue
        r_lo = max(allowed[0], float(grid[min(cluster)]) - pad)
        r_hi = min(allowed[1], float(grid[max(cluster)]) + pad)
        orders.append(ExperimentOrder(
            variable=variable,
            target_ranges=((float(r_lo), float(r_hi)),),
            hypotheses=names,
            predicted_outcomes=preds,
            expected_information_gain=float(mi[selected]),
            measurement_precision=float(precision),
            cost=float(costs[selected]) if cost_model is not None else 0.0,
            decision_criterion=(
                "acquire until the independent referee adjudicates the incoming residuals, "
                f"or the acquisition budget ends; stop when realized gain < {INFO_GAIN_STOP_EPS} nats"
            ),
            rationale=(
                "argmax of mutual information over the frozen, feasibility- and cost-discounted grid; "
                f"primary x*={x_primary:.6g}, I*={float(mi[selected]):.4f} nats"
            ),
        ))
    return tuple(orders)
