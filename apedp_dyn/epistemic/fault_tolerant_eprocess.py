"""Fault-tolerant adaptive discovery via anytime-valid e-processes and code-distance gates.

Status: experimental

Not in force: no default discovery route, threshold, or referee gate is altered.

Mathematical summary
--------------------
Adaptive experimentation suffers from two distinct overfitting hazards that mirror
measurement backaction and hook errors in Quantum Error Correction (QEC):

1. **Adaptive stopping / peeking bias:** Using fixed-sample p-values after adaptively
   choosing query locations ``x_t`` and stopping time ``tau`` inflates Type-I error
   well above ``alpha``. Replacing p-values with an **anytime-valid e-process**
   ``E_t = prod_{s=1}^t e_s(x_s, y_s)`` satisfying ``E_{H0}[e_s | F_{s-1}] <= 1``
   enforces exact anytime Type-I control ``P_{H0}(exists t: E_t >= 1/alpha) <= alpha``
   by Ville's inequality (kernel-checked for discrete adapted decision trees in
   ``lean_checked/ApedpChecked/WickStabilizerThreshold.lean``).

2. **Fresh-ancilla isolation & code-distance gating:**
   - Any observation touched during development/proposing/refitting is hashed into a
     development set and strictly refused from confirmation e-updates (preventing
     adaptive hypothesis-mutation contamination).
   - Before spending adaptive measurements, the Gaussian minimax separation under
     heteroscedastic noise, repeat correlation ``rho`` ("hook error"), and offset
     drift bounds whether the rival laws clear the separation threshold.
   - Over a recursive discovery chain of depth ``D``, allocating budget
     ``alpha_j = alpha / D`` (or geometric ``alpha / 2^j``) guarantees cumulative
     logical error ``<= alpha`` with only logarithmic ``O(log(D/alpha))`` transversal
     syndrome overhead per step.

3. **Bounded-leakage Thresholdout syndrome (static holdout analogue):**
   For static holdout datasets where fresh measurements are unavailable, a noisy
   threshold syndrome reveals only whether development and holdout loss disagree
   beyond a tolerance, matching QEC's principle of extracting error syndromes without
   exposing raw logical coordinates.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np


def _observation_fingerprint(x: float | Sequence[float], y: float) -> str:
    if isinstance(x, Sequence) and not isinstance(x, (str, bytes)):
        x_norm: list[float] | float = [0.0 if float(v) == 0.0 else float(v) for v in x]
    else:
        x_norm = 0.0 if float(x) == 0.0 else float(x)
    y_norm = 0.0 if float(y) == 0.0 else float(y)
    payload = json.dumps([x_norm, y_norm], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GaussianCodeDistance:
    """Exact minimax discrimination bound between two rival laws under correlated noise."""

    mahalanobis_sq: float
    minimax_accuracy_cap: float
    per_round_bhattacharyya_factor: float
    recommended_rounds_for_chain: int | None


def compute_code_distance(
    delta: Sequence[float],
    sd: Sequence[float],
    repeats: Sequence[int] | None = None,
    *,
    rho: Sequence[float] | None = None,
    offset_sd: float = 0.0,
    free_offset: bool = False,
    chain_depth: int = 1,
    alpha: float = 0.01,
) -> GaussianCodeDistance:
    """Compute exact Gaussian separation ``d^2``, minimax accuracy cap, and FT chain rounds.

    Uses the exact orthogonal weighted sum formula for common-covariance Gaussian models
    with location-wise repeat correlation ``rho_i in [0, 1]`` (hook-error analogue) and
    shared offset uncertainty ``offset_sd`` or unrestricted ``free_offset``.
    """
    n = len(delta)
    if n < 1 or len(sd) != n:
        raise ValueError("delta and sd must be nonempty and aligned")
    rep = list(repeats) if repeats is not None else [1] * n
    corr = list(rho) if rho is not None else [0.0] * n
    if len(rep) != n or len(corr) != n:
        raise ValueError("repeats and rho must align with delta")
    if not (0.0 < alpha < 1.0) or chain_depth < 1:
        raise ValueError("alpha must be in (0, 1) and chain_depth >= 1")
    if not math.isfinite(offset_sd) or offset_sd < 0.0 or (free_offset and offset_sd > 0.0):
        raise ValueError("invalid offset model: offset_sd must be finite and >= 0 (0 if free_offset)")

    variances: list[float] = []
    for d, s, r, k in zip(delta, sd, corr, rep, strict=True):
        if (
            not math.isfinite(d)
            or s <= 0.0
            or not math.isfinite(s)
            or not math.isfinite(r)
            or not (0.0 <= r <= 1.0)
            or k < 1
        ):
            raise ValueError("finite delta, sd > 0, rho in [0, 1], repeats >= 1 required")
        variances.append(s * s * (r + (1.0 - r) / k))

    weights = [1.0 / v for v in variances]
    w_sum = math.fsum(weights)
    mu = math.fsum(w * d for w, d in zip(weights, delta, strict=True)) / w_sum
    center = math.fsum(w * (d - mu) ** 2 for w, d in zip(weights, delta, strict=True))
    d2 = center if free_offset else center + w_sum * mu * mu / (1.0 + offset_sd * offset_sd * w_sum)
    cap = 0.5 * (1.0 + math.erf(math.sqrt(max(d2, 0.0)) / math.sqrt(8.0)))
    # Exact Gaussian Bhattacharyya factor exp(-d^2 / 8) bounding single-round Chernoff error.
    bhatt = math.exp(-max(d2, 0.0) / 8.0)
    if d2 <= 1e-12:
        rounds = None
    else:
        # m = ceil(8 / d^2 * ln(chain_depth / alpha)) ensures D * exp(-m * d^2 / 8) <= alpha.
        rounds = max(1, math.ceil((8.0 / d2) * math.log(chain_depth / alpha)))
    return GaussianCodeDistance(
        mahalanobis_sq=d2,
        minimax_accuracy_cap=cap,
        per_round_bhattacharyya_factor=bhatt,
        recommended_rounds_for_chain=rounds,
    )


def gaussian_lr_log_evalue(
    y: float,
    mu_null: float,
    mu_alt: float,
    sigma: float,
    *,
    shrinkage: float = 1.0,
) -> float:
    """Exact unclamped log likelihood-ratio e-value testing ``H0: Y ~ N(mu_null, sigma^2)`` vs ``H1: N(mu_alt, sigma^2)``."""
    if not all(math.isfinite(v) for v in (y, mu_null, mu_alt, sigma, shrinkage)):
        raise ValueError("all inputs to gaussian_lr_evalue must be finite")
    if sigma <= 0.0:
        raise ValueError("sigma must be strictly positive")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError("shrinkage must be in [0, 1]")
    delta = mu_alt - mu_null
    lam_delta = shrinkage * delta
    return (lam_delta * (y - mu_null) - 0.5 * lam_delta * lam_delta) / (sigma * sigma)


def gaussian_lr_evalue(
    y: float,
    mu_null: float,
    mu_alt: float,
    sigma: float,
    *,
    shrinkage: float = 1.0,
) -> float:
    """Likelihood-ratio e-value testing ``H0: Y ~ N(mu_null, sigma^2)`` vs ``H1: N(mu_alt, sigma^2)``.

    For any predictable ``(mu_null, mu_alt, sigma)`` chosen *before* observing ``Y``,
    ``E_{H0}[exp(lam * ((Y - mu_null)*delta - 0.5*lam*delta^2) / sigma^2)] = 1``
    identically for any ``lam = shrinkage in [0, 1]``, so the product forms an exact
    nonnegative martingale under ``H0`` (and a supermartingale under any sub-Gaussian
    null with variance proxy ``<= sigma^2``). Upper-clamped at ``exp(700)`` only for
    float64 overflow safety (no lower floor; tiny values underflow cleanly to ``0.0``).
    Use ``gaussian_lr_log_evalue`` or ``AdaptiveEProcess.log_wealth`` for exact
    unclamped additive evidence magnitude.
    """
    log_e = gaussian_lr_log_evalue(y, mu_null, mu_alt, sigma, shrinkage=shrinkage)
    return math.exp(min(log_e, 700.0))


def paired_loss_evalue(
    loss_null: float,
    loss_alt: float,
    scale_bound: float,
    *,
    bet: float = 0.5,
) -> float:
    """Nonparametric Hoeffding-type e-value for bounded loss differences ``d = loss_null - loss_alt``.

    Under the composite null ``E[loss_null - loss_alt | F_{t-1}] <= 0`` with
    ``|loss_null - loss_alt| <= scale_bound``, setting ``z = d / scale_bound``
    and ``e = exp(bet * z - 0.5 * bet^2)`` satisfies ``E_{H0}[e | F_{t-1}] <= 1`` by
    Hoeffding's lemma for every predictable ``bet >= 0``. Fails closed with
    ``ValueError`` if ``|d| > scale_bound`` rather than silently clipping.
    """
    if not all(math.isfinite(v) for v in (loss_null, loss_alt, scale_bound, bet)):
        raise ValueError("inputs must be finite")
    if scale_bound <= 0.0 or bet < 0.0:
        raise ValueError("scale_bound > 0 and bet >= 0 required")
    diff = loss_null - loss_alt
    if not math.isfinite(diff) or abs(diff) > scale_bound:
        raise ValueError(f"loss difference {diff} exceeds declared scale_bound {scale_bound}")
    z = diff / scale_bound
    return math.exp(bet * z - 0.5 * bet * bet)


@dataclass(frozen=True)
class EProcessStep:
    """One recorded fresh-ancilla step in an anytime-valid adaptive e-process."""

    step_index: int
    observation_hash: str
    e_factor: float
    cumulative_e: float
    log_cumulative_e: float
    rejected_null: bool


@dataclass
class AdaptiveEProcess:
    """Anytime-valid sequential e-process with a strict fresh-ancilla firewall.

    Guarantees ``P_{H0}(exists t <= T: E_t >= 1/alpha) <= alpha`` under arbitrary
    adaptive sampling and stopping policies, while refusing any observation that
    appeared in the development set or was already consumed in this confirmation stream.
    """

    alpha: float = 0.01
    chain_depth: int = 1
    development_fingerprints: set[str] = field(default_factory=set)
    consumed_fingerprints: set[str] = field(default_factory=set)
    log_wealth: float = 0.0
    max_log_wealth: float = 0.0
    steps: list[EProcessStep] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")
        if self.chain_depth < 1:
            raise ValueError("chain_depth must be >= 1")

    @property
    def step_alpha(self) -> float:
        """Bonferroni/union-bound per-step level for a recursive chain of depth ``D``."""
        return self.alpha / self.chain_depth

    @property
    def rejection_threshold(self) -> float:
        """Anytime-valid e-value threshold ``1 / step_alpha = chain_depth / alpha``."""
        return self.chain_depth / self.alpha

    @property
    def wealth(self) -> float:
        return math.exp(min(self.log_wealth, 700.0))

    @property
    def rejected(self) -> bool:
        return self.max_log_wealth >= math.log(self.rejection_threshold)

    def register_development_data(self, xs: Sequence[float | Sequence[float]], ys: Sequence[float]) -> int:
        """Record all development observations so they can never enter confirmation."""
        if len(xs) != len(ys):
            raise ValueError("xs and ys must have equal length")
        for x_val, y_val in zip(xs, ys, strict=True):
            self.development_fingerprints.add(_observation_fingerprint(x_val, float(y_val)))
        return len(self.development_fingerprints)

    def _claim_fresh_observation(self, x: float | Sequence[float], y: float) -> str:
        fp = _observation_fingerprint(x, y)
        if fp in self.development_fingerprints:
            raise ValueError("Fresh-ancilla violation: observation belongs to development set")
        if fp in self.consumed_fingerprints:
            raise ValueError("Fresh-ancilla violation: observation already consumed in confirmation")
        self.consumed_fingerprints.add(fp)
        return fp

    def update_gaussian(
        self,
        x: float | Sequence[float],
        y: float,
        *,
        mu_null: float,
        mu_alt: float,
        sigma: float,
        shrinkage: float = 1.0,
    ) -> EProcessStep:
        """Ingest one fresh post-commitment observation using exact Gaussian LR e-value."""
        fp = self._claim_fresh_observation(x, y)
        log_e = gaussian_lr_log_evalue(y, mu_null, mu_alt, sigma, shrinkage=shrinkage)
        return self._record_log_step(fp, log_e)

    def update_bounded_loss(
        self,
        x: float | Sequence[float],
        y: float,
        *,
        loss_null: float,
        loss_alt: float,
        scale_bound: float,
        bet: float = 0.5,
    ) -> EProcessStep:
        """Ingest one fresh post-commitment observation using Hoeffding bounded-loss e-value."""
        fp = self._claim_fresh_observation(x, y)
        e_val = paired_loss_evalue(loss_null, loss_alt, scale_bound, bet=bet)
        return self._record_step(fp, e_val)

    def _record_log_step(self, fp: str, log_e: float) -> EProcessStep:
        if not math.isfinite(log_e):
            raise ValueError("log e-value must be finite")
        self.log_wealth += log_e
        if self.log_wealth > self.max_log_wealth:
            self.max_log_wealth = self.log_wealth
        e_val = math.exp(min(log_e, 700.0))
        step = EProcessStep(
            step_index=len(self.steps) + 1,
            observation_hash=fp,
            e_factor=e_val,
            cumulative_e=self.wealth,
            log_cumulative_e=self.log_wealth,
            rejected_null=self.rejected,
        )
        self.steps.append(step)
        return step

    def _record_step(self, fp: str, e_val: float) -> EProcessStep:
        if e_val < 0.0 or not math.isfinite(e_val):
            raise ValueError("e-value must be finite and nonnegative")
        if e_val == 0.0:
            self.log_wealth = -math.inf
        else:
            self.log_wealth += math.log(e_val)
        if self.log_wealth > self.max_log_wealth:
            self.max_log_wealth = self.log_wealth
        step = EProcessStep(
            step_index=len(self.steps) + 1,
            observation_hash=fp,
            e_factor=e_val,
            cumulative_e=0.0 if math.isinf(self.log_wealth) and self.log_wealth < 0 else self.wealth,
            log_cumulative_e=self.log_wealth,
            rejected_null=self.rejected,
        )
        self.steps.append(step)
        return step


@dataclass
class ThresholdoutSyndrome:
    """Bounded-leakage reusable-holdout syndrome channel (Dwork et al. 2015).

    QEC commuting-syndrome analogue for a fixed static holdout dataset:
    - If ``|dev_score - hold_score| <= threshold + gamma_noise + xi_noise``, reveals
      ``dev_score``. This does NOT leak zero holdout bits: non-triggering queries
      still leak the bounded inequality ``|dev_score - hold_score| <= T + gamma + xi``
      (DP-bounded leakage; valid privacy calibration requires scaling ``noise_scale``
      to query sensitivity and ``n_holdout``, which this standalone helper does not
      enforce).
    - Only when overfitting exceeds the noisy threshold does it spend 1 unit of the
      overfitting budget ``budget`` and return ``hold_score + eta_noise``.
    """

    threshold: float
    noise_scale: float
    budget: int
    seed: int = 0
    overfitting_events_spent: int = 0
    queries_answered: int = 0

    def __post_init__(self) -> None:
        if self.threshold <= 0.0 or self.noise_scale <= 0.0 or self.budget < 1:
            raise ValueError("threshold > 0, noise_scale > 0, and budget >= 1 required")
        self._rng = np.random.default_rng(self.seed)
        self._gamma = float(self._rng.laplace(0.0, 2.0 * self.noise_scale))

    def query(self, dev_score: float, holdout_score: float) -> tuple[float, bool]:
        """Return ``(released_score, triggered_overfit_syndrome)``."""
        if self.overfitting_events_spent >= self.budget:
            raise RuntimeError("Thresholdout overfitting budget exhausted; holdout sealed")
        if not (math.isfinite(dev_score) and math.isfinite(holdout_score)):
            raise ValueError("scores must be finite")
        self.queries_answered += 1
        xi = float(self._rng.laplace(0.0, 4.0 * self.noise_scale))
        if abs(dev_score - holdout_score) > self.threshold + self._gamma + xi:
            self.overfitting_events_spent += 1
            self._gamma = float(self._rng.laplace(0.0, 2.0 * self.noise_scale))
            eta = float(self._rng.laplace(0.0, self.noise_scale))
            return holdout_score + eta, True
        return dev_score, False


def choose_next_discriminating_point(
    pool_x: np.ndarray,
    f_null: Callable[[np.ndarray], np.ndarray],
    f_alt: Callable[[np.ndarray], np.ndarray],
    *,
    sigma: float | np.ndarray,
    already_queried: set[int] | None = None,
) -> tuple[int, float]:
    """Select the unqueried point maximizing expected log-e-value growth ``0.5 * (delta/sigma)^2``."""
    xs = np.asarray(pool_x, dtype=float)
    if xs.ndim == 0 or xs.shape[0] < 1:
        raise ValueError("pool_x must be a nonempty array")
    pred0 = np.asarray(f_null(xs), dtype=float)
    pred1 = np.asarray(f_alt(xs), dtype=float)
    if pred0.ndim != 1 or pred1.ndim != 1 or pred0.shape != pred1.shape or pred0.shape[0] != xs.shape[0]:
        raise ValueError("f_null and f_alt outputs must align with pool_x")
    sig = np.asarray(sigma, dtype=float)
    if sig.ndim == 0:
        sig_val = float(sig)
        if not math.isfinite(sig_val) or sig_val <= 0.0:
            raise ValueError("sigma must be finite and strictly positive")
        sig = np.full(xs.shape[0], sig_val)
    else:
        sig = sig.ravel()
        if sig.size != xs.shape[0] or not np.all(np.isfinite(sig)) or np.any(sig <= 0.0):
            raise ValueError("per-point sigma must align with pool_x and be finite and strictly positive")
    growth = 0.5 * ((pred1 - pred0) / sig) ** 2
    used = already_queried or set()
    best_idx = -1
    best_val = -1.0
    for idx in range(xs.shape[0]):
        if idx in used or not math.isfinite(float(growth[idx])):
            continue
        if float(growth[idx]) > best_val:
            best_val = float(growth[idx])
            best_idx = idx
    if best_idx < 0:
        raise ValueError("no valid unqueried points remaining in pool")
    return best_idx, best_val
