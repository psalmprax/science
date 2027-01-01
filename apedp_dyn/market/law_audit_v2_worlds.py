"""Simulated markets for Finance Audit v2: matched dependence, regime shifts, SV-Gaussian, SV-t8, and GARCH(1,1).

Status: audit-only

**Why.** Cold reviews of Finance Audit v1 found four structural gaps in the v1 simulated worlds
(``law_audit_worlds.py``, ``law_audit_more_worlds.py``, both frozen):
1. Every v1 Batch 1 world had power-law tails; none tested Gaussian or Student-t(8) shocks under
   log-normal stochastic volatility (Defect #4).
2. No v1 world simulated single-scale GARCH(1,1), which triggers false survival on ``cascade > 0``
   (Defect #10).
3. Cross-sectional dependence was ~1.6x weaker than the real crypto panel (0.31 vs 0.51 return
   correlation, 0.24 vs 0.38 volatility correlation) and lacked cross-block regime shifts (Defect #7).
4. Leverage acted only on the common factor, missing the real panel's market-vs-idiosyncratic sign
   split (Defect #3).

This module constructs v2 worlds addressing all four gaps while leaving all frozen v1 modules untouched.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from apedp_dyn.market import law_audit_v2 as v2

DAILY_SCALE = 0.04
VOLUME_NOISE = 0.7
POWER_LEVEL = 0.7
DRIFT_HALFLIFE = 14.0
TRANSITORY_HALFLIFE = 5.0
CASCADE_DAYS = 7
CASCADE_CAP = 4.0
FLOW_SAME_DAY = 0.5
TYPICAL_MOVE = 1.3 * DAILY_SCALE
MEAN_ABS_NORMAL = float(np.sqrt(2.0 / np.pi))
DEFAULT_REGIME_SWITCH_PROB = 0.01  # ~100-day mean regime duration across blocks


@dataclass(frozen=True)
class WorldV2:
    """One simulated market for Finance Audit v2."""

    name: str
    tail: float = 3.0                 # Student-t df; float("inf") for pure Gaussian shocks
    autocorrelation: float = 0.0      # MA(1) return autocorrelation
    vol_model: str = "sv"             # "sv" (log-normal SV) or "garch11" (single-scale GARCH(1,1))
    memory: str = "power"             # "power", "exponential", or "none" (for vol_model="sv")
    beta: float = 0.3
    halflife: float = 5.0
    vol_scale: float = 0.7
    garch_omega: float = 0.03
    garch_alpha: float = 0.14
    garch_beta: float = 0.83
    common: float = 0.63              # empirically matched to real ~0.51 pairwise return correlation
    common_volatility: float = 0.65   # empirically matched to real ~0.38 pairwise volatility rank correlation
    regime_shift: float = 0.30        # cross-block 2-state Markov volatility regime amplitude
    market_leverage: float = 0.5      # > 0 => classic negative market-index leverage
    idio_leverage: float = 0.0        # > 0 => negative idiosyncratic leverage; < 0 => positive crypto-like
    volume_link: float = 1.0
    skew: float = 0.0
    drift: float = 0.0
    transitory: float = 0.0
    cascade: float = 0.0
    flow: float = 0.0
    stable: float = 0.0


def volatility_autocorrelation(world: WorldV2, days: int) -> np.ndarray:
    lag: np.ndarray = np.arange(days, dtype=float)
    if world.memory == "power":
        rho: np.ndarray = np.ones(days, dtype=float)
        rho[1:] = POWER_LEVEL * lag[1:] ** (-world.beta)
        return rho
    if world.memory == "exponential":
        decay: np.ndarray = 0.5 ** (lag / world.halflife)
        return decay
    if world.memory == "none":
        delta: np.ndarray = (lag == 0).astype(float)
        return delta
    raise ValueError(f"unknown memory {world.memory!r}")


def gaussian_series(rho: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    row = np.concatenate([rho, rho[-2:0:-1]])
    spectrum = np.clip(np.fft.fft(row).real, 0.0, None)
    noise = rng.standard_normal((len(row), size)) + 1j * rng.standard_normal((len(row), size))
    series: np.ndarray = np.fft.fft(np.sqrt(spectrum / len(row))[:, None] * noise, axis=0).real[: len(rho)]
    return series


def surprises(rho: np.ndarray, series: np.ndarray) -> np.ndarray:
    """Durbin-Levinson one-step innovations of a unit-variance series (1D or 2D column-wise)."""
    arr = np.atleast_2d(np.asarray(series, dtype=float))
    squeeze = series.ndim == 1
    if squeeze:
        arr = arr.T  # (T, 1)
    days, cols = arr.shape
    out: np.ndarray = np.empty((days, cols), dtype=float)
    out[0] = arr[0]
    weights: np.ndarray = np.zeros(0, dtype=float)
    variance = 1.0
    for t in range(1, days):
        partial = float((rho[t] - weights @ rho[t - 1: 0: -1]) / variance)
        weights = np.concatenate([weights - partial * weights[::-1], [partial]])
        variance *= max(1.0 - partial * partial, 1e-12)
        pred = weights @ arr[t - 1:: -1]
        out[t] = (arr[t] - pred) / np.sqrt(variance)
    res: np.ndarray = out[:, 0] if squeeze else out
    return res


def shocks(tail: float, normal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if not np.isfinite(tail):
        return normal
    scale = np.sqrt((tail - 2.0 if tail > 2.0 else tail) / rng.chisquare(tail, normal.shape))
    draw: np.ndarray = normal * scale
    return draw


def persistent(halflife: float, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    phi = 0.5 ** (1.0 / halflife)
    noise = rng.standard_normal(shape)
    out: np.ndarray = np.empty(shape, dtype=float)
    out[0] = noise[0]
    step = np.sqrt(1.0 - phi * phi)
    for t in range(1, shape[0]):
        out[t] = phi * out[t - 1] + step * noise[t]
    return out


def markov_regime(days: int, amplitude: float, rng: np.random.Generator, p_switch: float = DEFAULT_REGIME_SWITCH_PROB) -> np.ndarray:
    """Two-state Markov regime process (+/- amplitude) creating cross-block non-stationarity (Defect #7)."""
    if amplitude <= 0.0:
        return np.zeros((days, 1), dtype=float)
    state = 1.0 if rng.random() < 0.5 else -1.0
    out: np.ndarray = np.empty((days, 1), dtype=float)
    flips = rng.random(days) < p_switch
    for t in range(days):
        if flips[t]:
            state = -state
        out[t, 0] = amplitude * state
    return out


def stable_draws(index: float, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    angle = rng.uniform(-np.pi / 2.0, np.pi / 2.0, shape)
    wait = rng.exponential(1.0, shape)
    draws: np.ndarray = (
        np.sin(index * angle) / np.cos(angle) ** (1.0 / index)
        * (np.cos(angle - index * angle) / wait) ** ((1.0 - index) / index)
    )
    return draws


def stable_returns(index: float, common: float, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    shared = stable_draws(index, (shape[0], 1), rng)
    own = stable_draws(index, shape, rng)
    out: np.ndarray = 0.5 * DAILY_SCALE * (common ** (1.0 / index) * shared + (1.0 - common) ** (1.0 / index) * own)
    return out


def with_cascade(returns: np.ndarray, strength: float) -> np.ndarray:
    out = returns.copy()
    for t in range(1, len(out)):
        recent = out[max(0, t - CASCADE_DAYS): t]
        net = np.abs(recent.sum(axis=0)) / (TYPICAL_MOVE * np.sqrt(CASCADE_DAYS))
        out[t] = out[t] * np.exp(strength * (np.minimum(net, CASCADE_CAP) - MEAN_ABS_NORMAL))
    return out


def _simulate_garch11(
    world: WorldV2,
    days: int,
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-scale GARCH(1,1) returns and log-volatility with matched cross-sectional dependence (Defect #10)."""
    omega, alpha, beta = world.garch_omega, world.garch_alpha, world.garch_beta
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or (alpha + beta) >= 0.999:
        raise ValueError(f"invalid stationary GARCH(1,1) parameters: omega={omega}, alpha={alpha}, beta={beta}")
    uncond = omega / (1.0 - alpha - beta)

    z_common = shocks(world.tail, rng.standard_normal((days, 1)), rng)
    z_own = shocks(world.tail, rng.standard_normal((days, count)), rng)
    # Clip extreme variance spikes to realistic bounds so t_3 GARCH(1,1) stays finite-variance
    z_common_c = np.clip(z_common, -20.0, 20.0)
    z_own_c = np.clip(z_own, -20.0, 20.0)
    max_var = 100.0 * uncond

    h_mkt: np.ndarray = np.empty((days, 1), dtype=float)
    h_own: np.ndarray = np.empty((days, count), dtype=float)
    h_mkt[0, 0] = uncond
    h_own[0, :] = uncond
    r_mkt: np.ndarray = np.empty((days, 1), dtype=float)
    r_idio: np.ndarray = np.empty((days, count), dtype=float)
    for t in range(days):
        r_mkt[t, 0] = np.sqrt(h_mkt[t, 0]) * z_common_c[t, 0]
        r_idio[t, :] = np.sqrt(h_own[t, :]) * z_own_c[t, :]
        if t + 1 < days:
            h_mkt[t + 1, 0] = min(omega + alpha * (r_mkt[t, 0] ** 2) + beta * h_mkt[t, 0], max_var)
            h_own[t + 1, :] = np.minimum(omega + alpha * (r_idio[t, :] ** 2) + beta * h_own[t, :], max_var)

    c = world.common
    returns = DAILY_SCALE * (np.sqrt(c) * r_mkt + np.sqrt(1.0 - c) * r_idio)
    total_var = c * h_mkt + (1.0 - c) * h_own
    log_vol = 0.5 * np.log(np.maximum(total_var, 1e-12))
    return returns, log_vol


def panel_shape_for_horizon(
    horizon: str = "1y",
    *,
    n_assets: int = 80,
    manifest: Mapping[str, Mapping[str, str]] | None = None,
) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
    """Build ``(dates, assets, mask)`` at exact verdict window lengths (1y=365d, 2y=731d, 5y=1826d)."""
    periods = {
        "1y": ("2026-11-01", "2027-10-31"),
        "2y": ("2026-11-01", "2028-10-31"),
        "5y": ("2021-01-01", "2025-12-31"),
    }
    if horizon not in periods:
        raise ValueError(f"horizon must be one of {tuple(periods)}, got {horizon!r}")
    start, end = periods[horizon]
    dates = np.arange(np.datetime64(start), np.datetime64(end) + np.timedelta64(1, "D"))
    if manifest is not None and horizon == "5y":
        first, last = manifest["first_bar"], manifest["last_bar"]
        assets = tuple(
            sorted(
                a for a in first
                if np.datetime64(first[a]) <= dates[-1] and np.datetime64(last[a]) >= dates[0]
            )
        )
        begin = np.array([np.datetime64(first[a]) for a in assets])
        finish = np.array([np.datetime64(last[a]) for a in assets])
        mask = (dates[:, None] >= begin[None, :]) & (dates[:, None] <= finish[None, :])
        return dates, assets, mask

    days = len(dates)
    assets = tuple(f"C{i:03d}" for i in range(n_assets))
    mask = np.ones((days, n_assets), dtype=bool)
    # Realistic staggered listings and delistings (~15% late starters, ~15% early stoppers)
    n_late = max(1, n_assets // 8)
    n_stop = max(1, n_assets // 8)
    mask[: days // 5, :n_late] = False
    mask[-days // 5:, n_late: n_late + n_stop] = False
    return dates, assets, mask


def simulate(
    world: WorldV2,
    dates: np.ndarray,
    assets: tuple[str, ...],
    mask: np.ndarray,
    rng: np.random.Generator,
) -> v2.PanelV2:
    """Simulate a full ``PanelV2`` (closes, quote USDT volumes, quote taker-buy volumes) from ``world``."""
    days, count = mask.shape
    shape = (days, count)
    regime = markov_regime(days, world.regime_shift, rng)

    if world.vol_model == "garch11":
        returns, log_vol = _simulate_garch11(world, days, count, rng)
        log_vol = log_vol + regime
        returns = returns * np.exp(regime)
    elif world.vol_model == "sv":
        rho = volatility_autocorrelation(world, days)
        shared_vol = gaussian_series(rho, 1, rng)
        own_vol = gaussian_series(rho, count, rng)
        cv = world.common_volatility
        log_vol = world.vol_scale * (np.sqrt(cv) * shared_vol + np.sqrt(1.0 - cv) * own_vol) + regime

        drawn_common = rng.standard_normal((days + 1, 1))
        if world.market_leverage and world.vol_scale:
            surp_m = surprises(rho, shared_vol[:, 0])
            drawn_common[1:days, 0] = (
                -world.market_leverage * surp_m[1:]
                + np.sqrt(max(1.0 - world.market_leverage ** 2, 0.0)) * drawn_common[1:days, 0]
            )

        drawn_own = rng.standard_normal((days + 1, count))
        if world.idio_leverage and world.vol_scale:
            surp_o = surprises(rho, own_vol)
            drawn_own[1:days, :] = (
                -world.idio_leverage * surp_o[1:, :]
                + np.sqrt(max(1.0 - world.idio_leverage ** 2, 0.0)) * drawn_own[1:days, :]
            )

        common_s = shocks(world.tail, drawn_common, rng)
        own_s = shocks(world.tail, drawn_own, rng)
        theta = world.autocorrelation
        c = world.common
        shock = (
            np.sqrt(c) * (common_s[1:] + theta * common_s[:-1])
            + np.sqrt(1.0 - c) * (own_s[1:] + theta * own_s[:-1])
        ) / np.sqrt(1.0 + theta * theta)
        returns = DAILY_SCALE * np.exp(log_vol) * shock
    else:
        raise ValueError(f"unknown vol_model {world.vol_model!r}")

    surprise_flow = rng.standard_normal(shape)
    if world.stable:
        returns = np.where(mask, stable_returns(world.stable, world.common, shape, rng), 0.0)
    if world.drift:
        returns = returns + world.drift * DAILY_SCALE * persistent(DRIFT_HALFLIFE, shape, rng)
    if world.transitory:
        fading = world.transitory * DAILY_SCALE * persistent(TRANSITORY_HALFLIFE, shape, rng)
        returns = returns + np.diff(fading, axis=0, prepend=np.zeros((1, count)))
    if world.flow:
        returns[1:] = returns[1:] + world.flow * DAILY_SCALE * surprise_flow[:-1]
    if world.skew:
        returns = returns * np.where(returns < 0.0, 1.0 + world.skew, 1.0 - world.skew)
    if world.cascade:
        returns = with_cascade(np.where(mask, returns, 0.0), world.cascade)

    masked_ret = np.where(mask, returns, 0.0)
    log_price = np.cumsum(masked_ret, axis=0)
    close: np.ndarray = np.where(mask, 100.0 * np.exp(np.clip(log_price, -40.0, 40.0)), np.nan)

    # Heterogeneous cross-sectional liquidity tiers in USDT quote volume
    base_liq = rng.normal(15.0, 1.8, size=(1, count))
    log_qvol = base_liq + world.volume_link * log_vol + VOLUME_NOISE * rng.standard_normal(shape)
    quote_volume: np.ndarray = np.where(mask, np.exp(np.clip(log_qvol, 2.0, 35.0)), np.nan)

    imbalance = np.clip(
        (FLOW_SAME_DAY * masked_ret / TYPICAL_MOVE + np.sqrt(1.0 - FLOW_SAME_DAY ** 2) * surprise_flow) / 3.0,
        -0.95,
        0.95,
    )
    taker_buy_quote: np.ndarray = np.where(mask, quote_volume * (1.0 + imbalance) / 2.0, np.nan)
    return v2.PanelV2(dates, assets, close, quote_volume, taker_buy_quote)


def inject_corporate_actions(panel: v2.PanelV2) -> v2.PanelV2:
    """Inject realistic redenomination split, ticker reuse, and long halt into the first 3 columns."""
    close = panel.close.copy()
    qvol = panel.quote_volume.copy()
    taker = panel.taker_buy_quote.copy()
    days, cols = close.shape
    mid = days // 2
    if cols >= 1 and days >= 80:
        # 1:1000 redenomination split across a 3-day halt (quote volume unchanged, price / 1000)
        close[mid: mid + 3, 0] = np.nan
        qvol[mid: mid + 3, 0] = np.nan
        taker[mid: mid + 3, 0] = np.nan
        close[mid + 3:, 0] = close[mid + 3:, 0] / 1000.0
    if cols >= 2 and days >= 120:
        # Ticker reuse (LUNA-like 17-day gap + 10000x price jump)
        close[mid: mid + 17, 1] = np.nan
        qvol[mid: mid + 17, 1] = np.nan
        taker[mid: mid + 17, 1] = np.nan
        close[mid + 17:, 1] = close[mid + 17:, 1] * 10000.0
    if cols >= 3 and days >= 220:
        # Long delisting/relisting halt (60 days, same price level -> no split, triggers EWMA reset)
        close[mid: mid + 60, 2] = np.nan
        qvol[mid: mid + 60, 2] = np.nan
        taker[mid: mid + 60, 2] = np.nan
    return v2.PanelV2(panel.dates, panel.assets, close, qvol, taker)


def empirical_dependence(panel: v2.PanelV2) -> dict[str, float]:
    """Measure average pairwise return correlation and volatility rank correlation of ``panel``."""
    prep = v2.prepare(panel, v2.AuditConfig(block_days=45, min_days=min(50, max(10, len(panel.dates) // 2))))
    if prep.g.shape[1] < 2:
        return {"mean_return_corr": float("nan"), "mean_vol_rank_corr": float("nan")}
    # Compute pairwise Pearson correlations over overlapping finite days
    def _mean_offdiag(mat: np.ndarray) -> float:
        m = np.where(np.isfinite(mat), mat, 0.0)
        ok: np.ndarray = np.isfinite(mat).astype(float)
        n = ok.T @ ok
        sx = m.T @ ok
        sy = ok.T @ m
        sxx = (m * m).T @ ok
        syy = ok.T @ (m * m)
        sxy = m.T @ m
        with np.errstate(invalid="ignore", divide="ignore"):
            cov = sxy - sx * sy / n
            vx = sxx - sx * sx / n
            vy = syy - sy * sy / n
            corr = np.where((n > 20) & (vx > 0) & (vy > 0), cov / np.sqrt(vx * vy), np.nan)
        np.fill_diagonal(corr, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmean(corr))

    return {
        "mean_return_corr": _mean_offdiag(prep.g),
        "mean_vol_rank_corr": _mean_offdiag(prep.vol),
    }


# --- Calibration and power world suites ---


def _no_vol_world(name: str, *, tail: float) -> WorldV2:
    return WorldV2(
        name,
        tail=tail,
        memory="none",
        vol_scale=0.0,
        regime_shift=0.0,
        market_leverage=0.0,
        idio_leverage=0.0,
        volume_link=0.0,
    )


#: Worlds used to calibrate stretch factors (matched dependence + regime shifts + null worlds).
CALIBRATION_WORLDS_V2: tuple[WorldV2, ...] = (
    WorldV2("quiet_matched"),
    WorldV2("quiet_tail_2.2", tail=2.2),
    WorldV2("quiet_tail_4", tail=4.0),
    WorldV2("sv_gaussian", tail=float("inf")),
    WorldV2("sv_t8", tail=8.0),
    WorldV2("garch11", vol_model="garch11", tail=3.0),
    _no_vol_world("normal", tail=float("inf")),
)

#: Full power & specificity suite (null worlds, adversarial confounds, and signal worlds).
POWER_WORLDS_V2: tuple[WorldV2, ...] = (
    WorldV2("all_hold", skew=0.12, drift=0.10, cascade=0.35, flow=0.05),
    WorldV2("all_hold_weak", skew=0.06, drift=0.05, cascade=0.20, flow=0.025),
    WorldV2("simpson_split", market_leverage=0.65, idio_leverage=-0.65),
    WorldV2("sv_gaussian", tail=float("inf")),
    WorldV2("sv_t8", tail=8.0),
    WorldV2("garch11", vol_model="garch11", tail=3.0),
    WorldV2("garch11_gaussian", vol_model="garch11", tail=float("inf")),
    WorldV2("stable_1.7", stable=1.7, regime_shift=0.0),
    _no_vol_world("normal", tail=float("inf")),
    _no_vol_world("constant_volatility", tail=3.0),
    WorldV2("all_inverse", market_leverage=-0.6, skew=-0.12, transitory=1.0, cascade=-0.25, flow=-0.05),
    WorldV2("reversal_0.06", autocorrelation=-0.06),
    WorldV2("momentum_ltw", drift=0.12),
    WorldV2("no_leverage", market_leverage=0.0, idio_leverage=0.0),
    WorldV2("no_volume_link", volume_link=0.0),
)


def holds(world: WorldV2, claim: str) -> bool:
    """Ground-truth oracle for whether ``claim`` holds in ``world`` (never redefined around estimator bias)."""
    moving = (world.vol_model == "garch11") or (world.vol_scale > 0.0 and not world.stable)
    heavy_shocks = bool(world.stable) or bool(np.isfinite(world.tail))
    if claim == "tail":
        return (not world.stable) and (2.0 < world.tail < 5.0)
    if claim == "tail_cubic":
        return (not world.stable) and (2.72 <= world.tail <= 3.13)
    if claim == "random":
        return (world.autocorrelation == 0.0) and (world.drift == 0.0) and (world.transitory == 0.0)
    if claim == "memory":
        return world.vol_model == "sv" and moving and world.memory == "power" and (0.2 <= world.beta <= 0.4)
    if claim == "index_leverage":
        return world.vol_model == "sv" and moving and world.market_leverage > 0.0
    if claim == "volume":
        return moving and world.volume_link > 0.0
    if claim == "independent":
        return not moving
    if claim == "asymmetry":
        return world.skew > 0.0
    if claim == "gaussianity":
        return (not world.stable) and (moving or heavy_shocks)
    if claim == "conditional":
        return moving
    if claim == "still_heavy":
        return moving or heavy_shocks
    if claim == "cascade":
        return world.cascade > 0.0
    if claim == "momentum":
        return world.drift > 0.0 and not world.transitory
    if claim == "flow":
        return world.flow > 0.0
    raise ValueError(f"unknown claim {claim!r}")
