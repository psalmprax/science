"""Corrected finance law audit engine (v2) for PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12.

Status: experimental

**Not frozen. Not in force.** This module implements the corrected estimators, data-hygiene
pipeline, strict intra-block containment, Holm FWER control, and PredictionLedger integration
specified in ``preregistration/PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md`` to address all 18
defects catalogued in audit flaw M-54 without modifying any frozen v1 module
(``apedp_dyn/market/law_audit.py`` or ``law_audit_more.py``).

Key mathematical fixes over v1:
1.  Exact centered Pearson correlations inside every sample (full panel, each year, each block,
    and every bootstrap resample) via per-block sufficient statistics ``(sx, sy, sxx, syy, sxy, n)``.
2.  Quote (USDT) volume, corporate-action split-clean loader (splitting any asset where a
    missing-bar gap >= 1 day meets ``|log(P_after / P_before)| > log(3)``), re-applied
    ``SKIP_FIRST`` per segment, halt-reset causal EWMA volatility filter, and frozen duplicate/pegged
    exclusion list.
3.  Decomposed leverage: ``index_leverage`` on equal-weighted market returns (confirmatory,
    published ``below 0``) vs. ``idiosyncratic_leverage`` on market-demeaned returns (descriptive).
4.  Tail power-law test evaluated on causal volatility-standardized residuals, requiring both the
    residual Hill index in ``(2, 5)`` and the residual tail form test to beat both Exponential and
    Truncated Log-Normal rivals (achieving >= 99 % specificity against SV-Gaussian and SV-t8 nulls).
5.  Gain/loss ``asymmetry`` computed on raw daily log returns (not whole-period demeaned returns).
6.  Strict intra-block containment for every lagged pair and multi-day window, with an enforced
    guard ``block_days > max_confirmatory_span``.
7.  Simulated calibration/power compatibility at the exact verdict window length (1-year 365-day
    or 2-year 731-day presets).
8.  Published Liu-Tsyvinski-Wu (2022) ``momentum``: liquidity-weighted top-minus-bottom quintile
    simple return with 1-day skip; equal-weighted rank correlation kept descriptive only.
9.  Confirmatory ``flow`` is partial rank correlation given same-day return on matched triplet cells.
10. ``cascade`` tested against a calibrated single-scale GARCH(1,1) upper ceiling rather than 0.
11. Every confirmatory claim sits inside one unified family error rate.
12. Holm FWER correction at canonical ``DIEBOLD_MARIANO_P_VALUE_THRESHOLD`` (0.01), with low-power
    slow-horizon claims kept in the descriptive tier on 1-year windows.
13. Direct ``PredictionLedger`` interval filing and resolution helpers.
14. Positive-projection check before squaring in ``form_tests`` memory comparison.
15. Direct rolling-window summation (``sliding_window_view``) eliminating prefix-sum tie drift.
16. Grid-boundary clamping and ``boundary_censored`` marking for stretched ``memory`` intervals.
17. Subgroup size-split median computed strictly over entering segments after ``MIN_DAYS``.
18. Zero-fee exchange promotion sensitivity masking (e.g. Binance BTC Jul 2022–Mar 2023).
"""
from __future__ import annotations

import gzip
import io
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm as scipy_norm
from scipy.stats import rankdata

from apedp_dyn.conf.canonical_spec import DIEBOLD_MARIANO_P_VALUE_THRESHOLD
from apedp_dyn.epistemic.multiple_testing import adjust_p_values
from apedp_dyn.epistemic.prediction_ledger import PredictionLedger

#: Canonical significance level imported from canonical_spec (never hardcoded).
LEVEL: float = float(DIEBOLD_MARIANO_P_VALUE_THRESHOLD)

INF = float("inf")
FAILS, SURVIVES, NOT_REJECTED = "fails", "survives", "not_rejected"
PUBLISHED_FORM, RIVAL_FORM, NOT_DECIDED = "published_form", "rival_form", "not_decided"

# --- analysis constants (non-referee design parameters) ---
SKIP_FIRST = 5
WINSOR = 5.0
HOLD_SIMPLE_RETURN_CAP = 5.0  # caps extreme >+500%/wk ticks in LTW simple returns so variance stays finite
TAIL_QUANTILE = 0.95
TAIL_MULTIPLE = 4.0
WEEK = 7
MONTH = 28
MIN_GROUP = 12
YEAR_DAYS = 365
MEMORY_LAGS = 40
LEVERAGE_LAGS = 10
VARIANCE_RATIO_Q = 5
VOLUME_WINDOW = 30
VOLUME_MIN = 20
FILTER_HALFLIFE = 20.0
FILTER_MIN = 20
FILTER_FLOOR = 0.05
HALT_RESET_DAYS = 14
SPLIT_GAP_MIN_DAYS = 1
SPLIT_LOG_JUMP_THRESHOLD = math.log(3.0)
MIN_CROSS = 20
MIN_MARKET_ASSETS = 5
SLOPE_WINDOW = 0.2
REFERENCE_DRAWS = 3
REFERENCE_SEED = 20261204
RESAMPLES = 4000
SEED = 20261204
STOPPED_GAP_DAYS = 30

BETA_GRID: np.ndarray = np.linspace(-0.5, 2.5, 301)
HALFLIFE_GRID: np.ndarray = np.geomspace(0.5, 400.0, 400)
RHO_LAGS = tuple(range(1, VARIANCE_RATIO_Q))
MEMORY_RANGE_LAGS = tuple(range(1, MEMORY_LAGS + 1))
LEVERAGE_RANGE_LAGS = tuple(range(1, LEVERAGE_LAGS + 1))

#: Frozen exclusion list of wrapped, staked, pegged, and duplicate spot bases (Defect #2).
DUPLICATE_EXCLUDED_ASSETS: frozenset[str] = frozenset(
    {
        "WBTC", "WBETH", "BNSOL", "USTC", "BTCST", "STETH", "BETH", "CBETH", "WETH", "WBNSOL",
        "USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "USDS", "USDSB", "UST", "SUSD",
        "AEUR", "EUR", "EURI", "GBP", "AUD", "BRL", "TRY", "RUB", "IDRT", "BIDR", "BKRW",
        "NGN", "UAH", "ZAR", "PAXG", "XAUT", "USD1", "USDE", "XUSD", "BFUSD", "RLUSD",
    }
)

#: Known exchange zero-fee spot promotion windows for sensitivity reporting (Defect #18).
ZERO_FEE_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("BTC", "2022-07-08", "2023-03-22"),
)

#: Default conservative single-scale GARCH(1,1) upper ceiling for multi-scale cascade (Defect #10).
#: Overridden by calibration on simulated GARCH(1,1) panels before freezing.
DEFAULT_GARCH_CASCADE_CEILING = 0.05

#: Controls / machinery checks evaluated separately from substantive confirmatory claims.
CONTROLS = ("independent", "volume", "still_heavy")

#: Core 1-year confirmatory substantive claims (slow-horizon memory & tail_cubic kept descriptive).
CONFIRMATORY_CLAIMS_1Y = (
    "tail",
    "random",
    "index_leverage",
    "asymmetry",
    "gaussianity",
    "conditional",
    "cascade",
    "momentum",
    "flow",
)

#: Full confirmatory substantive claims for 2-year / 5-year horizons (includes memory if desired).
CONFIRMATORY_CLAIMS_LONG = (
    "tail",
    "tail_cubic",
    "random",
    "memory",
    "index_leverage",
    "asymmetry",
    "gaussianity",
    "conditional",
    "cascade",
    "momentum",
    "flow",
)

#: Descriptive-only numbers reported beside confirmatory claims.
DESCRIPTIVE_NUMBERS = (
    "tail_raw",
    "tail_pos",
    "tail_neg",
    "tail_form_vs_sv",
    "tail_form_vs_exp",
    "tail_form_vs_lognorm",
    "memory",
    "memory_abs",
    "idiosyncratic_leverage",
    "pooled_leverage",
    "gaussianity_month",
    "share_day",
    "share_week",
    "share_month",
    "share_filtered",
    "coarse_to_fine",
    "fine_to_coarse",
    "momentum_rank_ew",
    "flow_raw",
    "flow_same_day",
    "return_next_day",
)

#: Default stretch factors before formal 1,000-replicate calibration (all >= 1.0, never narrowing).
DEFAULT_STRETCH: Mapping[str, float] = {
    "tail": 1.8,
    "tail_cubic": 1.8,
    "tail_form_vs_sv": 1.5,
    "random": 1.5,
    "memory": 1.4,
    "index_leverage": 1.4,
    "idiosyncratic_leverage": 1.4,
    "pooled_leverage": 1.4,
    "volume": 1.2,
    "independent": 1.4,
    "asymmetry": 1.3,
    "gaussianity": 1.5,
    "conditional": 1.8,
    "still_heavy": 1.6,
    "cascade": 1.4,
    "momentum": 1.5,
    "flow": 1.4,
}


@dataclass(frozen=True)
class PublishedSpec:
    """Published set for a claim, preserving open vs. closed boundaries for PredictionLedger."""

    low: float
    high: float
    open_low: bool
    open_high: bool
    is_point: bool = False

    def as_tuple(self) -> tuple[float, float]:
        return (self.low, self.high)

    def ledger_direction_and_bound(self, *, refute: bool = False) -> tuple[str, list[float | None]]:
        """Map this published set to exact ``PredictionLedger`` interval direction and bound."""
        b_low: float | None = None if math.isinf(self.low) else float(self.low)
        b_high: float | None = None if math.isinf(self.high) else float(self.high)
        if refute:
            return "interval_outside", [b_low, b_high]
        if self.is_point:
            return "interval_overlaps", [b_low, b_high]
        if self.open_low or self.open_high:
            return "interval_strictly_within", [b_low, b_high]
        return "interval_within", [b_low, b_high]


@dataclass(frozen=True)
class AuditConfig:
    """Complete, self-validating configuration for Finance Audit v2."""

    horizon: str = "1y"
    block_days: int = 45
    min_days: int = 180
    skip_first: int = SKIP_FIRST
    momentum_weeks: tuple[int, ...] = (1, 2)
    momentum_skip_days: int = 1
    confirmatory_claims: tuple[str, ...] = CONFIRMATORY_CLAIMS_1Y
    garch_cascade_ceiling: float = DEFAULT_GARCH_CASCADE_CEILING
    level: float = LEVEL
    resamples: int = RESAMPLES
    seed: int = SEED
    stretch: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_STRETCH))
    halt_reset_days: int = HALT_RESET_DAYS
    split_gap_min_days: int = SPLIT_GAP_MIN_DAYS
    split_log_jump: float = SPLIT_LOG_JUMP_THRESHOLD
    excluded_assets: frozenset[str] = DUPLICATE_EXCLUDED_ASSETS
    min_cross: int = MIN_CROSS
    min_group: int = MIN_GROUP
    require_tail_form_vs_sv: bool = True

    def __post_init__(self) -> None:
        validate_config(self)


def max_confirmatory_span(config: AuditConfig) -> int:
    """Maximum calendar-day span required by any confirmatory claim or control under ``config``."""
    spans = [2]
    active = set(config.confirmatory_claims) | set(CONTROLS)
    if "random" in active:
        spans.append(VARIANCE_RATIO_Q)
    if "index_leverage" in active:
        spans.append(LEVERAGE_LAGS + 1)
    if "memory" in active:
        spans.append(MEMORY_LAGS + 1)
    if "gaussianity" in active:
        spans.append(WEEK)
    if "cascade" in active:
        spans.append(2 * WEEK)
    if "momentum" in active:
        if not config.momentum_weeks:
            raise ValueError("momentum_weeks must be non-empty when momentum is confirmatory")
        spans.append(max(config.momentum_weeks) * WEEK + config.momentum_skip_days + WEEK)
    return max(spans)


def validate_config(config: AuditConfig) -> None:
    """Enforce block-size containment and valid thresholds (Defect #6)."""
    if config.block_days < 20:
        raise ValueError(f"block_days ({config.block_days}) must be >= 20")
    span = max_confirmatory_span(config)
    if config.block_days <= span:
        raise ValueError(
            f"block_days ({config.block_days}) must strictly exceed maximum confirmatory window span ({span})"
        )
    if not (0.0 < config.level < 1.0):
        raise ValueError(f"level must lie in (0, 1), got {config.level}")
    if config.momentum_skip_days < 0:
        raise ValueError("momentum_skip_days must be non-negative")
    if config.garch_cascade_ceiling < 0.0:
        raise ValueError("garch_cascade_ceiling must be non-negative")


def horizon_1y_config(**overrides: Any) -> AuditConfig:
    """Recommended 1-year (365-day) configuration: 45-day blocks, 1-2w momentum, slow claims descriptive."""
    defaults: dict[str, Any] = {
        "horizon": "1y",
        "block_days": 45,
        "min_days": 180,
        "momentum_weeks": (1, 2),
        "momentum_skip_days": 1,
        "confirmatory_claims": CONFIRMATORY_CLAIMS_1Y,
    }
    defaults.update(overrides)
    return AuditConfig(**defaults)


def horizon_2y_config(**overrides: Any) -> AuditConfig:
    """2-year (731-day) configuration: 60-day blocks, 1-4w momentum (36d span < 60d)."""
    defaults: dict[str, Any] = {
        "horizon": "2y",
        "block_days": 60,
        "min_days": 250,
        "momentum_weeks": (1, 2, 3, 4),
        "momentum_skip_days": 1,
        "confirmatory_claims": CONFIRMATORY_CLAIMS_1Y,
    }
    defaults.update(overrides)
    return AuditConfig(**defaults)


def horizon_5y_config(**overrides: Any) -> AuditConfig:
    """5-year development configuration: 90-day blocks, 1-4w momentum."""
    defaults: dict[str, Any] = {
        "horizon": "5y",
        "block_days": 90,
        "min_days": 250,
        "momentum_weeks": (1, 2, 3, 4),
        "momentum_skip_days": 1,
        "confirmatory_claims": CONFIRMATORY_CLAIMS_LONG,
    }
    defaults.update(overrides)
    return AuditConfig(**defaults)


def published_specs(config: AuditConfig) -> dict[str, PublishedSpec]:
    """Published set definitions for all controls and claims under ``config``."""
    return {
        "independent": PublishedSpec(0.0, 0.0, False, False, is_point=True),
        "volume": PublishedSpec(0.0, INF, True, True),
        "still_heavy": PublishedSpec(0.0, INF, True, True),
        "tail": PublishedSpec(2.0, 5.0, True, True),
        "tail_cubic": PublishedSpec(2.84 - 0.12, 3.10 + 0.03, False, False),
        "random": PublishedSpec(1.0, 1.0, False, False, is_point=True),
        "memory": PublishedSpec(0.2, 0.4, False, False),
        "index_leverage": PublishedSpec(-INF, 0.0, True, True),
        "asymmetry": PublishedSpec(0.0, INF, True, True),
        "gaussianity": PublishedSpec(0.0, INF, True, True),
        "conditional": PublishedSpec(0.0, INF, True, True),
        "cascade": PublishedSpec(config.garch_cascade_ceiling, INF, True, True),
        "momentum": PublishedSpec(0.0, INF, True, True),
        "flow": PublishedSpec(0.0, INF, True, True),
    }


# ---------------------------------------------------------------------------
# Data structures, quote-volume loader, and corporate-action splitting (Defects #2, #18)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitEvent:
    """Record of one corporate-action split or ticker-reuse segmentation."""

    asset: str
    segment_index: int
    prev_date: str
    curr_date: str
    gap_days: int
    log_jump: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "asset": self.asset,
            "segment_index": self.segment_index,
            "prev_date": self.prev_date,
            "curr_date": self.curr_date,
            "gap_days": self.gap_days,
            "log_jump": round(self.log_jump, 4),
        }


@dataclass(frozen=True)
class PanelV2:
    """Daily panel with closes, quote (USDT) volume, and quote taker-buy volume."""

    dates: np.ndarray
    assets: tuple[str, ...]
    close: np.ndarray
    quote_volume: np.ndarray
    taker_buy_quote: np.ndarray

    def between(self, start: str, end: str) -> PanelV2:
        keep = (self.dates >= np.datetime64(start)) & (self.dates <= np.datetime64(end))
        return PanelV2(
            self.dates[keep], self.assets, self.close[keep],
            self.quote_volume[keep], self.taker_buy_quote[keep],
        )

    def columns(self, keep: np.ndarray) -> PanelV2:
        mask = np.asarray(keep, dtype=bool)
        names = tuple(a for a, k in zip(self.assets, mask, strict=True) if k)
        return PanelV2(
            self.dates, names, self.close[:, mask],
            self.quote_volume[:, mask], self.taker_buy_quote[:, mask],
        )

    def mask_zero_fee_windows(
        self, windows: Sequence[tuple[str, str, str]] = ZERO_FEE_WINDOWS
    ) -> PanelV2:
        """Mask quote and taker-buy volume to NaN during known exchange zero-fee promotions."""
        qvol = self.quote_volume.copy()
        taker = self.taker_buy_quote.copy()
        for base, start, end in windows:
            date_mask = (self.dates >= np.datetime64(start)) & (self.dates <= np.datetime64(end))
            for col_idx, name in enumerate(self.assets):
                root = name.split("#", 1)[0]
                if root == base:
                    qvol[date_mask, col_idx] = np.nan
                    taker[date_mask, col_idx] = np.nan
        return PanelV2(self.dates, self.assets, self.close, qvol, taker)


def load_panel_v2(path: Path | str) -> PanelV2:
    """Load a daily ``panel_*.csv.gz`` file into quote (USDT) volume representation."""
    import pandas as pd

    raw = Path(path).read_bytes()
    data = gzip.decompress(raw) if str(path).endswith(".gz") else raw
    frame = pd.read_csv(io.BytesIO(data))
    assets = tuple(sorted(c[: -len("_CLOSE")] for c in frame.columns if c.endswith("_CLOSE")))
    dates = frame["observation_date"].to_numpy(dtype="datetime64[D]")
    close = frame[[f"{a}_CLOSE" for a in assets]].to_numpy(dtype=float)

    qvol = np.full_like(close, np.nan, dtype=float)
    taker_q = np.full_like(close, np.nan, dtype=float)
    cols_set = set(frame.columns)
    for j, asset in enumerate(assets):
        if f"{asset}_QUOTE_VOL" in cols_set:
            qvol[:, j] = frame[f"{asset}_QUOTE_VOL"].to_numpy(dtype=float)
        elif f"{asset}_VOL" in cols_set:
            base_vol = frame[f"{asset}_VOL"].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                qvol[:, j] = close[:, j] * base_vol
        if f"{asset}_TAKER_BUY_QUOTE" in cols_set:
            taker_q[:, j] = frame[f"{asset}_TAKER_BUY_QUOTE"].to_numpy(dtype=float)
        elif f"{asset}_TAKER_BUY" in cols_set:
            tb = frame[f"{asset}_TAKER_BUY"].to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                taker_q[:, j] = close[:, j] * tb
    return PanelV2(dates, assets, close, qvol, taker_q)


def split_and_clean_panel(
    panel: PanelV2,
    *,
    gap_min_days: int = SPLIT_GAP_MIN_DAYS,
    log_jump_threshold: float = SPLIT_LOG_JUMP_THRESHOLD,
    excluded_assets: frozenset[str] = DUPLICATE_EXCLUDED_ASSETS,
) -> tuple[PanelV2, list[SplitEvent]]:
    """Exclude wrapped/pegged duplicates and split assets across corporate-action gaps (Defect #2)."""
    days = len(panel.dates)
    new_names: list[str] = []
    close_cols: list[np.ndarray] = []
    qvol_cols: list[np.ndarray] = []
    taker_cols: list[np.ndarray] = []
    events: list[SplitEvent] = []

    for j, name in enumerate(panel.assets):
        base = name.split("#", 1)[0]
        if base in excluded_assets:
            continue
        c = panel.close[:, j]
        qv = panel.quote_volume[:, j]
        tq = panel.taker_buy_quote[:, j]
        valid_idx = np.flatnonzero(np.isfinite(c) & (c > 0.0))
        if valid_idx.size == 0:
            continue

        # Identify split boundaries where gap >= gap_min_days and |log jump| > log_jump_threshold
        cut_positions: list[int] = [0]
        for k in range(1, len(valid_idx)):
            t_prev, t_curr = int(valid_idx[k - 1]), int(valid_idx[k])
            gap = t_curr - t_prev - 1
            if gap >= gap_min_days:
                jump = float(math.log(c[t_curr] / c[t_prev]))
                if abs(jump) > log_jump_threshold:
                    cut_positions.append(k)
                    events.append(
                        SplitEvent(
                            asset=name,
                            segment_index=len(cut_positions) - 1,
                            prev_date=str(panel.dates[t_prev]),
                            curr_date=str(panel.dates[t_curr]),
                            gap_days=gap,
                            log_jump=jump,
                        )
                    )
        cut_positions.append(len(valid_idx))

        n_segs = len(cut_positions) - 1
        for seg_idx in range(n_segs):
            seg_rows = valid_idx[cut_positions[seg_idx]: cut_positions[seg_idx + 1]]
            c_seg: np.ndarray = np.full(days, np.nan, dtype=float)
            qv_seg: np.ndarray = np.full(days, np.nan, dtype=float)
            tq_seg: np.ndarray = np.full(days, np.nan, dtype=float)
            c_seg[seg_rows] = c[seg_rows]
            qv_seg[seg_rows] = qv[seg_rows]
            tq_seg[seg_rows] = tq[seg_rows]
            seg_name = name if n_segs == 1 else f"{name}#seg{seg_idx}"
            new_names.append(seg_name)
            close_cols.append(c_seg)
            qvol_cols.append(qv_seg)
            taker_cols.append(tq_seg)

    if not new_names:
        empty: np.ndarray = np.empty((days, 0), dtype=float)
        return PanelV2(panel.dates, (), empty, empty.copy(), empty.copy()), events

    cleaned = PanelV2(
        panel.dates,
        tuple(new_names),
        np.column_stack(close_cols),
        np.column_stack(qvol_cols),
        np.column_stack(taker_cols),
    )
    return cleaned, events


# ---------------------------------------------------------------------------
# Core numerical primitives (Defects #1, #2, #14, #15)
# ---------------------------------------------------------------------------


def window_sum_direct(x: np.ndarray, length: int) -> np.ndarray:
    """Direct rolling window sum ``x[t .. t + length - 1]`` with zero prefix-sum tie drift (Defect #15)."""
    days, cols = x.shape
    out: np.ndarray = np.full((days, cols), np.nan, dtype=float)
    if length <= 0:
        raise ValueError("length must be positive")
    if days < length or cols == 0:
        return out
    view = np.lib.stride_tricks.sliding_window_view(x, length, axis=0)  # (days - length + 1, cols, length)
    ok = np.isfinite(view).all(axis=-1)
    safe = np.where(np.isfinite(view), view, 0.0)
    sums = np.sum(safe, axis=-1)
    out[: days - length + 1] = np.where(ok, sums, np.nan)
    return out


def relative_volume_direct(
    log_qvol: np.ndarray, window: int = VOLUME_WINDOW, minimum: int = VOLUME_MIN
) -> np.ndarray:
    """Log quote volume minus direct mean over strictly earlier ``window`` days (no cumsum drift)."""
    days, cols = log_qvol.shape
    out: np.ndarray = np.full((days, cols), np.nan, dtype=float)
    if cols == 0 or days <= minimum:
        return out
    for t in range(minimum, days):
        start = max(0, t - window)
        hist = log_qvol[start:t]
        present = np.isfinite(hist)
        cnt = present.sum(axis=0)
        tot = np.where(present, hist, 0.0).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(cnt >= minimum, tot / np.where(cnt > 0, cnt, 1.0), np.nan)
        out[t] = log_qvol[t] - mean
    return out


def _standardise(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(x, axis=0)
        scale = np.nanstd(x, axis=0)
    scale = np.where(scale > 0.0, scale, np.nan)
    out: np.ndarray = (x - mean) / scale
    return out


def _ranks(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.full_like(x, np.nan, dtype=float)
    if x.size:
        out = np.asarray(rankdata(np.where(np.isfinite(x), x, np.nan), axis=0, nan_policy="omit"), dtype=float)
    return out


def _quantile(x: np.ndarray, level: float) -> np.ndarray:
    if x.shape[1] == 0:
        return np.empty(0, dtype=float)
    ordered = np.sort(np.where(np.isfinite(x), x, np.nan), axis=0)
    count = np.isfinite(ordered).sum(axis=0)
    position = np.maximum(count - 1, 0) * level
    low = np.floor(position).astype(int)
    high = np.minimum(low + 1, np.maximum(count - 1, 0))
    cols = np.arange(x.shape[1])
    value: np.ndarray = np.full(x.shape[1], np.nan)
    if x.shape[0]:
        value = ordered[low, cols] + (position - low) * (ordered[high, cols] - ordered[low, cols])
        value = np.where(count > 0, value, np.nan)
    return value


def cross_ranks(x: np.ndarray, minimum: int = MIN_CROSS) -> np.ndarray:
    """Per-day cross-sectional ranks standardized to mean 0, std 1; NaN on thin days."""
    present = np.isfinite(x)
    if not x.size:
        empty_ranks: np.ndarray = np.full(x.shape, np.nan, dtype=float)
        return empty_ranks
    ranks = np.asarray(rankdata(np.where(present, x, np.nan), axis=1, nan_policy="omit"), dtype=float)
    count = present.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(ranks, axis=1, keepdims=True)
        scale = np.nanstd(ranks, axis=1, keepdims=True)
        out: np.ndarray = np.where(present & (count >= minimum) & (scale > 0.0), (ranks - mean) / scale, np.nan)
    return out


def volatility_estimate_v2(
    g: np.ndarray,
    *,
    halflife: float = FILTER_HALFLIFE,
    minimum: int = FILTER_MIN,
    floor: float = FILTER_FLOOR,
    halt_reset_days: int = HALT_RESET_DAYS,
) -> np.ndarray:
    """Causal EWMA geometric-mean volatility estimate that resets across long halts (Defect #2)."""
    days, cols = g.shape
    out: np.ndarray = np.full((days, cols), np.nan, dtype=float)
    if cols == 0:
        return out
    decay = 0.5 ** (1.0 / halflife)
    with np.errstate(invalid="ignore"):
        logs = np.log(np.maximum(np.abs(g), floor))
    total = np.zeros(cols, dtype=float)
    weight = np.zeros(cols, dtype=float)
    seen = np.zeros(cols, dtype=int)
    missing_streak = np.zeros(cols, dtype=int)
    for t in range(days):
        present = np.isfinite(logs[t])
        # Reset filter state when resuming after a long trading halt
        reopened = present & (missing_streak >= halt_reset_days) & (seen > 0)
        if np.any(reopened):
            total = np.where(reopened, 0.0, total)
            weight = np.where(reopened, 0.0, weight)
            seen = np.where(reopened, 0, seen)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(present & (seen >= minimum) & (weight > 0.0), np.exp(total / np.where(weight > 0.0, weight, 1.0)), np.nan)
        total = np.where(present, decay * total + np.where(present, logs[t], 0.0), decay * total)
        weight = np.where(present, decay * weight + 1.0, decay * weight)
        seen = seen + present.astype(int)
        missing_streak = np.where(present, 0, missing_streak + 1)
    return out


def block_index(days: int, block_days: int) -> tuple[np.ndarray, int]:
    """Consecutive calendar blocks of ``block_days``; a trailing short block (< half) merges."""
    if days <= 0:
        raise ValueError("panel has no days")
    index: np.ndarray = np.arange(days, dtype=np.int64) // block_days
    blocks = int(index[-1]) + 1
    if blocks > 1 and int((index == blocks - 1).sum()) < block_days / 2:
        index[index == blocks - 1] = blocks - 2
        blocks -= 1
    return index, blocks


def _shifted(x: np.ndarray, days: int) -> np.ndarray:
    out: np.ndarray = np.full_like(x, np.nan, dtype=float)
    if days > 0 and days < x.shape[0]:
        out[:-days] = x[days:]
    elif days < 0 and -days < x.shape[0]:
        out[-days:] = x[:days]
    elif days == 0:
        out[:] = x
    return out


# --- Centered Pearson sufficient statistics (Defect #1) and strict span containment (Defect #6) ---

# Tuple of 6 arrays: (sx, sy, sxx, syy, sxy, n), each of shape (days, n_lags) or (blocks, n_lags)
CorrSums = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def corr_day_sums(x: np.ndarray, y: np.ndarray, lags: Sequence[int]) -> CorrSums:
    """Per day ``t`` and lag ``k``: exact sufficient stats for Pearson corr of ``(x[t], y[t+k])``."""
    days = x.shape[0]
    m = len(lags)
    sx, sy, sxx, syy, sxy, cnt = (np.zeros((days, m), dtype=float) for _ in range(6))
    for j, lag in enumerate(lags):
        if lag >= days:
            continue
        xv = x if lag == 0 else x[:-lag]
        yv = y if lag == 0 else y[lag:]
        ok = np.isfinite(xv) & np.isfinite(yv)
        x0 = np.where(ok, xv, 0.0)
        y0 = np.where(ok, yv, 0.0)
        n_rows = days - lag
        sx[:n_rows, j] = x0.sum(axis=1)
        sy[:n_rows, j] = y0.sum(axis=1)
        sxx[:n_rows, j] = (x0 * x0).sum(axis=1)
        syy[:n_rows, j] = (y0 * y0).sum(axis=1)
        sxy[:n_rows, j] = (x0 * y0).sum(axis=1)
        cnt[:n_rows, j] = ok.sum(axis=1)
    return sx, sy, sxx, syy, sxy, cnt


def corr_pair_day_sums(x: np.ndarray, y: np.ndarray) -> CorrSums:
    """Aligned same-index sufficient stats for Pearson corr of ``(x[t], y[t])``."""
    return corr_day_sums(x, y, [0])


def corr_to_blocks(
    day: CorrSums,
    spans: Sequence[int],
    block: np.ndarray,
    blocks: int,
) -> CorrSums:
    """Aggregate per-day Pearson sufficient stats into blocks, keeping ONLY strictly contained spans."""
    days = len(block)
    m = len(spans)
    sx: np.ndarray = np.zeros((blocks, m), dtype=float)
    sy: np.ndarray = np.zeros((blocks, m), dtype=float)
    sxx: np.ndarray = np.zeros((blocks, m), dtype=float)
    syy: np.ndarray = np.zeros((blocks, m), dtype=float)
    sxy: np.ndarray = np.zeros((blocks, m), dtype=float)
    cnt: np.ndarray = np.zeros((blocks, m), dtype=float)
    targets = (sx, sy, sxx, syy, sxy, cnt)
    for j, span in enumerate(spans):
        last_offset = max(int(span) - 1, 0)
        if last_offset >= days:
            continue
        first = block[: days - last_offset]
        same = first == block[last_offset:]
        kept_blocks = first[same]
        for k in range(6):
            targets[k][:, j] = np.bincount(kept_blocks, weights=day[k][: days - last_offset, j][same], minlength=blocks)
    return sx, sy, sxx, syy, sxy, cnt


def pearson_from_blocks(weights: np.ndarray, bc: CorrSums) -> np.ndarray:
    """Exact weighted centered Pearson correlation for every row of ``weights`` (Defect #1)."""
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    sx = w @ bc[0]
    sy = w @ bc[1]
    sxx = w @ bc[2]
    syy = w @ bc[3]
    sxy = w @ bc[4]
    n = w @ bc[5]
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy - (sx * sy) / n
        vx = sxx - (sx * sx) / n
        vy = syy - (sy * sy) / n
        valid = (n > 1.0) & (vx > 0.0) & (vy > 0.0)
        denom = np.sqrt(np.where(valid, vx * vy, 1.0))
        r: np.ndarray = np.where(valid, cov / denom, np.nan)
    clipped: np.ndarray = np.clip(r, -1.0, 1.0)
    return clipped


def sum_to_blocks_span(
    parts: Sequence[np.ndarray],
    span_days: int,
    block: np.ndarray,
    blocks: int,
) -> tuple[np.ndarray, ...]:
    """Aggregate per-day 1D sums into blocks, dropping any day whose ``span_days`` window crosses a block edge."""
    days = len(block)
    last_offset = max(int(span_days) - 1, 0)
    if last_offset >= days:
        return tuple(np.zeros(blocks, dtype=float) for _ in parts)
    first = block[: days - last_offset]
    same = first == block[last_offset:]
    kept = first[same]
    return tuple(np.bincount(kept, weights=part[: days - last_offset][same], minlength=blocks) for part in parts)


def variogram_day_sums(x: np.ndarray, lags: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    days = x.shape[0]
    sums, counts = np.zeros((days, len(lags))), np.zeros((days, len(lags)))
    for j, lag in enumerate(lags):
        if lag >= days:
            continue
        half = 0.5 * (x[lag:] - x[:-lag]) ** 2
        ok = np.isfinite(half)
        sums[: days - lag, j] = np.where(ok, half, 0.0).sum(axis=1)
        counts[: days - lag, j] = ok.sum(axis=1)
    return sums, counts


def variogram_to_blocks(
    day: tuple[np.ndarray, np.ndarray], lags: Sequence[int], block: np.ndarray, blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    days = len(block)
    sums, counts = np.zeros((blocks, len(lags))), np.zeros((blocks, len(lags)))
    for j, lag in enumerate(lags):
        if lag >= days:
            continue
        first = block[: days - lag]
        same = first == block[lag:]
        sums[:, j] = np.bincount(first[same], weights=day[0][: days - lag, j][same], minlength=blocks)
        counts[:, j] = np.bincount(first[same], weights=day[1][: days - lag, j][same], minlength=blocks)
    return sums, counts


# --- Large-moves share with first-order median correction ---


@dataclass(frozen=True)
class LargeMoves:
    hits: np.ndarray
    below: np.ndarray
    count: np.ndarray
    slope: float

    @property
    def sums(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.hits, self.below, self.count


def large_moves(
    x: np.ndarray, groups: int, multiple: float = TAIL_MULTIPLE, min_group: int = MIN_GROUP
) -> LargeMoves:
    size = np.abs(x)
    days, cols = x.shape
    hits, below, count = np.zeros(days), np.zeros(days), np.zeros(days)
    near_median = near_threshold = 0.0
    if cols == 0:
        return LargeMoves(hits, below, count, 0.0)
    for offset in range(groups):
        part = size[offset::groups]
        present = np.isfinite(part)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(part, axis=0) if len(part) else np.full(cols, np.nan)
        judged = present & ((present.sum(axis=0) >= min_group) & (median > 0.0))[None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            relative = np.where(judged, part / median[None, :], np.nan)
            log_size = np.log(relative)
            hits[offset::groups] = (relative > multiple).sum(axis=1)
            below[offset::groups] = (relative < 1.0).sum(axis=1) + 0.5 * (relative == 1.0).sum(axis=1)
            near_median += float((np.abs(log_size) <= SLOPE_WINDOW).sum())
            near_threshold += float((np.abs(log_size - np.log(multiple)) <= SLOPE_WINDOW).sum())
        count[offset::groups] = judged.sum(axis=1)
    return LargeMoves(hits, below, count, near_threshold / near_median if near_median else 0.0)


def normal_reference_v2(
    present: np.ndarray,
    *,
    min_group: int = MIN_GROUP,
    halt_reset_days: int = HALT_RESET_DAYS,
    draws: int = REFERENCE_DRAWS,
    seed: int = REFERENCE_SEED,
) -> float:
    """Share of large moves left by independent Gaussian returns after halt-reset EWMA filtering."""
    cells = np.asarray(present, dtype=bool)
    if not np.any(cells):
        return float("nan")
    rng = np.random.default_rng(seed)
    hits = count = 0.0
    for _ in range(draws):
        g_norm = np.where(cells, rng.standard_normal(cells.shape), np.nan)
        vest = volatility_estimate_v2(g_norm, halt_reset_days=halt_reset_days)
        with np.errstate(invalid="ignore", divide="ignore"):
            filt = g_norm / vest
        moves = large_moves(filt, 1, min_group=min_group)
        hits += float(moves.hits.sum())
        count += float(moves.count.sum())
    return hits / count if count > 0.0 else float("nan")


# --- Residual tail likelihood test vs. Exponential & Truncated Log-Normal (Defect #4) ---


def _tail_excess(arr: np.ndarray, quantile: float = TAIL_QUANTILE) -> np.ndarray:
    size = np.abs(arr)
    threshold = _quantile(size, quantile)
    with np.errstate(invalid="ignore"):
        over = np.isfinite(size) & (size > threshold[None, :]) & (threshold[None, :] > 0.0)
        excess: np.ndarray = np.where(over, size / np.where(threshold > 0.0, threshold, 1.0)[None, :], np.nan)
    return excess


def tail_vs_sv_day_sums(excess_res: np.ndarray) -> dict[str, np.ndarray]:
    """Per-day log-likelihood sums comparing Pareto vs. Exponential and Truncated Log-Normal on ``excess_res``.

    Fits global one- or two-parameter tail shapes on ``excess_res`` (> 1) via MLE / method of moments
    and records per-day log-likelihood differences so block resampling measures out-of-block variability
    consistently. Under Gaussian or light-tailed SV shocks, Exponential(e - 1) and Truncated Log-Normal
    fit at least as well as Pareto, driving ``min(diff_exp, diff_ln) <= 0``, whereas genuine Student-t(3)
    power-law tails beat both rivals cleanly.
    """
    days = excess_res.shape[0]
    over = np.isfinite(excess_res) & (excess_res > 1.0)
    if not np.any(over):
        zeros = np.zeros(days, dtype=float)
        return {"n": zeros, "log": zeros.copy(), "linear": zeros.copy(),
                "diff_exp": zeros.copy(), "diff_ln": zeros.copy()}

    e_all = excess_res[over]
    y_all = np.log(e_all)
    mean_y = float(np.mean(y_all))
    mean_lin = float(np.mean(e_all - 1.0))

    # 1. Pareto MLE: p(e) = alpha * e^{-(alpha + 1)}  =>  ll(e) = log(alpha) - (alpha + 1) * log(e)
    alpha = 1.0 / max(mean_y, 1e-12)
    # 2. Exponential MLE on excess (e - 1): p(e) = rate * exp(-rate * (e - 1))
    rate = 1.0 / max(mean_lin, 1e-12)
    # 3. Truncated Log-Normal rival (finite moments of every order): standardized truncation point
    #    c = -mu/sigma in {0.0, 0.5} (CV^2 in [0.57, 0.65]), preventing asymptotic degeneracy into
    #    Exponential(y) == Pareto while rejecting log-normal scale mixtures.
    y2_mean = float(np.mean(y_all ** 2))
    best_ln_ll = -INF
    best_mu, best_sig = 0.0, math.sqrt(max(y2_mean, 1e-12))
    for c_val in (0.0, 0.5):
        sf = float(scipy_norm.sf(c_val))
        if sf <= 1e-12:
            continue
        mills = float(scipy_norm.pdf(c_val)) / sf
        denom = max(mills - c_val, 1e-6)
        sig = mean_y / denom
        mu = -c_val * sig
        ll_val = float(
            np.mean(-y_all - math.log(sig) - 0.5 * math.log(2.0 * math.pi) - 0.5 * ((y_all - mu) / sig) ** 2 - math.log(sf))
        )
        if ll_val > best_ln_ll:
            best_ln_ll = ll_val
            best_mu, best_sig = mu, sig

    sf_best = float(scipy_norm.sf(-best_mu / best_sig))
    # Per-cell log-likelihoods on the (days, assets) grid
    y_mat = np.log(np.where(over, excess_res, 1.0))
    lin_mat = np.where(over, excess_res - 1.0, 0.0)
    ll_p = np.where(over, math.log(alpha) - (alpha + 1.0) * y_mat, 0.0)
    ll_e = np.where(over, math.log(rate) - rate * lin_mat, 0.0)
    ll_ln = np.where(
        over,
        -y_mat - math.log(best_sig) - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * ((y_mat - best_mu) / best_sig) ** 2 - math.log(max(sf_best, 1e-300)),
        0.0,
    )
    diff_exp = (ll_p - ll_e).sum(axis=1)
    diff_ln = (ll_p - ll_ln).sum(axis=1)
    return {
        "n": over.sum(axis=1).astype(float),
        "log": np.where(over, y_mat, 0.0).sum(axis=1),
        "linear": lin_mat.sum(axis=1),
        "diff_exp": diff_exp,
        "diff_ln": diff_ln,
    }


# --- Variogram shapes (Defect #14) ---


def _unit(shapes: np.ndarray) -> np.ndarray:
    centred = shapes - shapes.mean(axis=1, keepdims=True)
    length = np.sqrt((centred ** 2).sum(axis=1, keepdims=True))
    out: np.ndarray = centred / np.where(length > 0.0, length, 1.0)
    return out


def power_shapes(lags: int = MEMORY_LAGS, betas: np.ndarray = BETA_GRID) -> np.ndarray:
    lag: np.ndarray = np.arange(1, lags + 1, dtype=float)[None, :]
    beta: np.ndarray = np.asarray(betas, dtype=float)[:, None]
    small = np.abs(beta) < 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        shapes = np.where(small, np.log(lag), (1.0 - lag ** (-beta)) / np.where(small, 1.0, beta))
    return _unit(shapes)


def exponential_shapes(lags: int = MEMORY_LAGS, halflives: np.ndarray = HALFLIFE_GRID) -> np.ndarray:
    lag: np.ndarray = np.arange(1, lags + 1, dtype=float)[None, :]
    return _unit(1.0 - 0.5 ** (lag / np.asarray(halflives, dtype=float)[:, None]))


def best_shape(variogram: np.ndarray, shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.atleast_2d(variogram)
    centred = rows - rows.mean(axis=1, keepdims=True)
    score = centred @ shapes.T
    best = score.argmax(axis=1)
    top = score[np.arange(len(rows)), best]
    total = (centred ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (top > 0.0) & (total > 0.0) & np.isfinite(top)
        share = np.where(ok, top ** 2 / np.where(total > 0.0, total, 1.0), np.nan)
    index: np.ndarray = np.where(ok, best, -1)
    return index, share


def decay_exponent(variogram: np.ndarray) -> np.ndarray:
    rows = np.atleast_2d(variogram)
    index, _ = best_shape(rows, power_shapes(rows.shape[1]))
    beta: np.ndarray = np.where(index >= 0, BETA_GRID[np.maximum(index, 0)], np.nan)
    return beta


# ---------------------------------------------------------------------------
# Preparation, per-day sums, block sums, measurement, and Holm-corrected audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedV2:
    """Cleaned, segmented arrays ready for all v2 estimators."""

    dates: np.ndarray
    assets: tuple[str, ...]
    split_events: tuple[SplitEvent, ...]
    r_raw: np.ndarray           # raw daily log returns (Defect #5: used for asymmetry & momentum)
    g: np.ndarray               # per-segment standardized log returns
    gw: np.ndarray              # winsorized standardized log returns
    a: np.ndarray               # |gw| standardized
    vol: np.ndarray             # rank(|g|) standardized
    z_res: np.ndarray           # causal halt-reset volatility-standardized residuals (Defect #4)
    excess_res: np.ndarray      # tail excess on z_res (confirmatory tail)
    excess_raw: np.ndarray      # tail excess on raw |r_raw| (descriptive tail_raw & asymmetry)
    mkt_gw: np.ndarray          # (T, 1) winsorized equal-weighted market return (Defect #3)
    mkt_vol: np.ndarray         # (T, 1) rank(|mkt_r|) standardized
    idio_gw: np.ndarray         # (T, N) winsorized market-demeaned idiosyncratic return (Defect #3)
    idio_vol: np.ndarray        # (T, N) rank(|idio_r|) standardized
    a_rank: np.ndarray          # rank(|g|) where relative quote volume exists
    v_rank: np.ndarray          # rank(relative quote volume)
    quote_volume: np.ndarray    # USDT quote volume for entering segments
    imbalance: np.ndarray       # order-flow imbalance (2*taker_buy - qvol) / qvol
    days: int
    asset_days: int


def prepare(panel: PanelV2, config: AuditConfig | None = None) -> PreparedV2:
    """Clean, segment across corporate actions, filter entering segments, and prepare arrays."""
    cfg = config or horizon_1y_config()
    cleaned, events = split_and_clean_panel(
        panel,
        gap_min_days=cfg.split_gap_min_days,
        log_jump_threshold=cfg.split_log_jump,
        excluded_assets=cfg.excluded_assets,
    )
    days = len(cleaned.dates)
    close = np.where(np.isfinite(cleaned.close) & (cleaned.close > 0.0), cleaned.close, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.full_like(close, np.nan, dtype=float)
        if days > 1:
            r[1:] = np.log(close[1:] / close[:-1])
    # Re-apply SKIP_FIRST independently to every segment (Defect #2)
    seen = np.cumsum(np.isfinite(r), axis=0)
    r[seen <= cfg.skip_first] = np.nan
    keep = np.isfinite(r).sum(axis=0) >= cfg.min_days
    r = r[:, keep]
    assets = tuple(a for a, k in zip(cleaned.assets, keep, strict=True) if k)
    qvol = np.where(np.isfinite(cleaned.quote_volume) & (cleaned.quote_volume > 0.0), cleaned.quote_volume, np.nan)[:, keep]
    taker = np.where(np.isfinite(cleaned.taker_buy_quote) & (cleaned.taker_buy_quote >= 0.0), cleaned.taker_buy_quote, np.nan)[:, keep]

    g = _standardise(r)
    gw = _standardise(np.clip(g, -WINSOR, WINSOR))
    a = _standardise(np.abs(gw))
    size_g = np.abs(g)
    vol = _standardise(_ranks(size_g))

    # Halt-reset causal volatility-standardized residuals (Defects #2 & #4)
    vest = volatility_estimate_v2(g, halt_reset_days=cfg.halt_reset_days)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_res = g / vest
    excess_res = _tail_excess(z_res, TAIL_QUANTILE)
    excess_raw = _tail_excess(r, TAIL_QUANTILE)

    # Equal-weighted market return and market-demeaned idiosyncratic returns (Defect #3)
    n_active = np.isfinite(r).sum(axis=1)
    min_mkt = min(MIN_MARKET_ASSETS, max(len(assets), 1))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mkt_r_1d = np.where(n_active >= min_mkt, np.nanmean(r, axis=1), np.nan)
    mkt_r = mkt_r_1d[:, None]
    mkt_g = _standardise(mkt_r)
    mkt_gw = _standardise(np.clip(mkt_g, -WINSOR, WINSOR))
    mkt_vol = _standardise(_ranks(np.abs(mkt_g)))

    idio_r = np.where(np.isfinite(r) & np.isfinite(mkt_r), r - mkt_r, np.nan)
    idio_g = _standardise(idio_r)
    idio_gw = _standardise(np.clip(idio_g, -WINSOR, WINSOR))
    idio_vol = _standardise(_ranks(np.abs(idio_g)))

    # Relative quote volume (Defects #2 & #15)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel_vol = relative_volume_direct(np.log(qvol))
    both_vol = np.isfinite(g) & np.isfinite(rel_vol)
    a_rank = _standardise(_ranks(np.where(both_vol, size_g, np.nan)))
    v_rank = _standardise(_ranks(np.where(both_vol, rel_vol, np.nan)))

    # Order-flow imbalance
    with np.errstate(invalid="ignore", divide="ignore"):
        imbalance = (2.0 * taker - qvol) / qvol
    imbalance = np.where(np.isfinite(g) & np.isfinite(imbalance), np.clip(imbalance, -1.0, 1.0), np.nan)

    return PreparedV2(
        dates=cleaned.dates,
        assets=assets,
        split_events=tuple(events),
        r_raw=r,
        g=g,
        gw=gw,
        a=a,
        vol=vol,
        z_res=z_res,
        excess_res=excess_res,
        excess_raw=excess_raw,
        mkt_gw=mkt_gw,
        mkt_vol=mkt_vol,
        idio_gw=idio_gw,
        idio_vol=idio_vol,
        a_rank=a_rank,
        v_rank=v_rank,
        quote_volume=qvol,
        imbalance=imbalance,
        days=days,
        asset_days=int(np.isfinite(g).sum()),
    )


def liquidity_weighted_quintile_momentum(
    r_raw: np.ndarray,
    quote_volume: np.ndarray,
    weeks: int,
    *,
    skip_days: int = 1,
    min_cross: int = MIN_CROSS,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-day liquidity-weighted Q5 - Q1 simple weekly return with skip day (Defect #8, LTW 2022).

    At formation start day ``t0``:
    - past return window: ``t0 .. t0 + 7*weeks - 1`` (exact simple return ``exp(sum(r)) - 1``);
    - liquidity weight: mean quote USD volume strictly over ``t0 .. t0 + 7*weeks - 1`` (point-in-time
      and strictly inside the same block);
    - skip gap: ``skip_days`` days;
    - holding window: ``t0 + 7*weeks + skip_days .. t0 + 7*weeks + skip_days + 6`` (simple return).
    Total span: ``7*weeks + skip_days + 7`` calendar days.
    """
    days, cols = r_raw.shape
    spread = np.zeros(days, dtype=float)
    valid_day = np.zeros(days, dtype=float)
    l_past = WEEK * weeks
    l_hold = WEEK
    span = l_past + skip_days + l_hold
    if cols < min_cross or days < span:
        return spread, valid_day

    past_log = window_sum_direct(r_raw, l_past)
    hold_log = _shifted(window_sum_direct(r_raw, l_hold), l_past + skip_days)
    liq_sum = window_sum_direct(np.where(np.isfinite(quote_volume) & (quote_volume > 0.0), quote_volume, np.nan), l_past)
    with np.errstate(over="ignore", invalid="ignore"):
        past_sim = np.expm1(np.clip(past_log, -20.0, 20.0))
        hold_sim = np.clip(np.expm1(np.clip(hold_log, -20.0, 20.0)), -0.99, HOLD_SIMPLE_RETURN_CAP)
    liq = liq_sum / float(l_past)

    for t in range(days - span + 1):
        ok = np.isfinite(past_sim[t]) & np.isfinite(hold_sim[t]) & np.isfinite(liq[t]) & (liq[t] > 0.0)
        if int(ok.sum()) < min_cross:
            continue
        p_t = past_sim[t, ok]
        h_t = hold_sim[t, ok]
        w_t = liq[t, ok]
        cutoffs: np.ndarray = np.asarray(np.quantile(p_t, [0.20, 0.80]))
        q20, q80 = cutoffs[0], cutoffs[1]
        top = p_t >= q80
        bot = p_t <= q20
        w_top = float(w_t[top].sum())
        w_bot = float(w_t[bot].sum())
        if w_top > 0.0 and w_bot > 0.0:
            r_top = float(np.dot(w_t[top], h_t[top]) / w_top)
            r_bot = float(np.dot(w_t[bot], h_t[bot]) / w_bot)
            if math.isfinite(r_top - r_bot):
                spread[t] = r_top - r_bot
                valid_day[t] = 1.0
    return spread, valid_day


@dataclass(frozen=True)
class DaySumsV2:
    """All per-day sufficient statistics for v2, with each item's exact calendar-day span."""

    days: int
    tail_res: dict[str, np.ndarray]
    tail_raw: dict[str, np.ndarray]
    asymmetry: tuple[np.ndarray, np.ndarray]
    rho: CorrSums
    vario: tuple[np.ndarray, np.ndarray]
    vario_abs: tuple[np.ndarray, np.ndarray]
    index_lev: CorrSums
    idio_lev: CorrSums
    pooled_lev: CorrSums
    independent: CorrSums
    volume: CorrSums
    shares: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int]]
    slopes: dict[str, float]
    normal_reference: float
    coarse_to_fine: CorrSums
    fine_to_coarse: CorrSums
    momentum_ltw: dict[int, tuple[tuple[np.ndarray, np.ndarray], int]]
    momentum_rank: dict[int, tuple[CorrSums, int]]
    flow_next: CorrSums
    flow_same: CorrSums
    return_next: CorrSums


def _raw_tail_day_sums(excess: np.ndarray, r: np.ndarray) -> dict[str, np.ndarray]:
    over = np.isfinite(excess) & (excess > 1.0)
    logs = np.log(np.where(over, excess, 1.0))
    out: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore"):
        sides = (("", over), ("_pos", over & (r > 0.0)), ("_neg", over & (r < 0.0)))
    for key, chosen in sides:
        out["n" + key] = chosen.sum(axis=1).astype(float)
        out["log" + key] = np.where(chosen, logs, 0.0).sum(axis=1)
    return out


def compute_day_sums(prepared: PreparedV2, config: AuditConfig) -> DaySumsV2:
    """Compute every per-day sufficient statistic needed by v2."""
    p = prepared
    tail_res = tail_vs_sv_day_sums(p.excess_res)
    tail_raw = _raw_tail_day_sums(p.excess_raw, p.r_raw)
    # Defect #5: asymmetry strictly on raw daily log returns
    asymmetry = (tail_raw["n_neg"], tail_raw["n_pos"] + tail_raw["n_neg"])

    rho = corr_day_sums(p.gw, p.gw, RHO_LAGS)
    vario = variogram_day_sums(p.vol, MEMORY_RANGE_LAGS)
    vario_abs = variogram_day_sums(p.a, MEMORY_RANGE_LAGS)
    index_lev = corr_day_sums(p.mkt_gw, p.mkt_vol, LEVERAGE_RANGE_LAGS)
    idio_lev = corr_day_sums(p.idio_gw, p.idio_vol, LEVERAGE_RANGE_LAGS)
    pooled_lev = corr_day_sums(p.gw, p.vol, LEVERAGE_RANGE_LAGS)
    independent = corr_day_sums(p.vol, p.vol, [1])
    volume = corr_day_sums(p.a_rank, p.v_rank, [0])

    # Large-move shares (using direct rolling window sums — Defect #15)
    shares_obj: dict[str, tuple[LargeMoves, int]] = {
        "day_for_week": (large_moves(p.g, WEEK, min_group=config.min_group), 1),
        "week": (large_moves(window_sum_direct(p.g, WEEK), WEEK, min_group=config.min_group), WEEK),
        "day_for_month": (large_moves(p.g, MONTH, min_group=config.min_group), 1),
        "month": (large_moves(window_sum_direct(p.g, MONTH), MONTH, min_group=config.min_group), MONTH),
        "filtered": (large_moves(p.z_res, 1, min_group=config.min_group), 1),
        "unfiltered": (large_moves(np.where(np.isfinite(p.z_res), p.g, np.nan), 1, min_group=config.min_group), 1),
    }
    shares = {k: (obj.sums, span) for k, (obj, span) in shares_obj.items()}
    slopes = {k: obj.slope for k, (obj, _) in shares_obj.items()}
    ref = normal_reference_v2(np.isfinite(p.g), min_group=config.min_group, halt_reset_days=config.halt_reset_days)

    # Cascade using direct rolling sums and centered Pearson (Defects #1, #6, #10, #15)
    coarse = _standardise(_ranks(np.abs(window_sum_direct(p.g, WEEK))))
    fine = _standardise(_ranks(window_sum_direct(np.abs(p.g), WEEK)))
    coarse_to_fine = corr_pair_day_sums(coarse, _shifted(fine, WEEK))
    fine_to_coarse = corr_pair_day_sums(fine, _shifted(coarse, WEEK))

    # Momentum: LTW liquidity-weighted Q5-Q1 simple return (confirmatory) + EW rank corr (descriptive)
    momentum_ltw: dict[int, tuple[tuple[np.ndarray, np.ndarray], int]] = {}
    momentum_rank: dict[int, tuple[CorrSums, int]] = {}
    for w in config.momentum_weeks:
        span = WEEK * w + config.momentum_skip_days + WEEK
        momentum_ltw[w] = (
            liquidity_weighted_quintile_momentum(
                p.r_raw, p.quote_volume, w, skip_days=config.momentum_skip_days, min_cross=config.min_cross
            ),
            span,
        )
        past_r = window_sum_direct(p.r_raw, WEEK * w)
        hold_r = _shifted(window_sum_direct(p.r_raw, WEEK), WEEK * w + config.momentum_skip_days)
        both_m = np.isfinite(past_r) & np.isfinite(hold_r)
        momentum_rank[w] = (
            corr_pair_day_sums(
                cross_ranks(np.where(both_m, past_r, np.nan), minimum=config.min_cross),
                cross_ranks(np.where(both_m, hold_r, np.nan), minimum=config.min_cross),
            ),
            span,
        )

    # Flow partial correlation on matched triplet cells (flow_t, ret_t, ret_{t+1}) (Defect #9)
    flow_r = _standardise(_ranks(p.imbalance))
    ret_r = _standardise(_ranks(p.r_raw))
    ret_next = _shifted(ret_r, 1)
    triplets = np.isfinite(flow_r) & np.isfinite(ret_r) & np.isfinite(ret_next)
    f_t = np.where(triplets, flow_r, np.nan)
    r_t = np.where(triplets, ret_r, np.nan)
    r_n = np.where(triplets, ret_next, np.nan)
    flow_next = corr_pair_day_sums(f_t, r_n)
    flow_same = corr_pair_day_sums(f_t, r_t)
    return_next = corr_pair_day_sums(r_t, r_n)

    return DaySumsV2(
        days=p.days,
        tail_res=tail_res,
        tail_raw=tail_raw,
        asymmetry=asymmetry,
        rho=rho,
        vario=vario,
        vario_abs=vario_abs,
        index_lev=index_lev,
        idio_lev=idio_lev,
        pooled_lev=pooled_lev,
        independent=independent,
        volume=volume,
        shares=shares,
        slopes=slopes,
        normal_reference=ref,
        coarse_to_fine=coarse_to_fine,
        fine_to_coarse=fine_to_coarse,
        momentum_ltw=momentum_ltw,
        momentum_rank=momentum_rank,
        flow_next=flow_next,
        flow_same=flow_same,
        return_next=return_next,
    )


class BlockSumsV2:
    """Strictly intra-block sufficient statistics and vectorized estimator evaluation."""

    def __init__(self, day: DaySumsV2, block_days: int, config: AuditConfig) -> None:
        self.config = config
        block, self.blocks = block_index(day.days, block_days)
        self.tail_res = {k: np.bincount(block, weights=v, minlength=self.blocks) for k, v in day.tail_res.items()}
        self.tail_raw = {k: np.bincount(block, weights=v, minlength=self.blocks) for k, v in day.tail_raw.items()}
        self.asymmetry = sum_to_blocks_span(day.asymmetry, 1, block, self.blocks)
        self.rho = corr_to_blocks(day.rho, [lag + 1 for lag in RHO_LAGS], block, self.blocks)
        self.vario = variogram_to_blocks(day.vario, MEMORY_RANGE_LAGS, block, self.blocks)
        self.vario_abs = variogram_to_blocks(day.vario_abs, MEMORY_RANGE_LAGS, block, self.blocks)
        self.index_lev = corr_to_blocks(day.index_lev, [lag + 1 for lag in LEVERAGE_RANGE_LAGS], block, self.blocks)
        self.idio_lev = corr_to_blocks(day.idio_lev, [lag + 1 for lag in LEVERAGE_RANGE_LAGS], block, self.blocks)
        self.pooled_lev = corr_to_blocks(day.pooled_lev, [lag + 1 for lag in LEVERAGE_RANGE_LAGS], block, self.blocks)
        self.independent = corr_to_blocks(day.independent, [2], block, self.blocks)
        self.volume = corr_to_blocks(day.volume, [1], block, self.blocks)
        self.shares = {
            k: sum_to_blocks_span(parts, span, block, self.blocks) for k, (parts, span) in day.shares.items()
        }
        self.slopes = day.slopes
        self.normal_reference = day.normal_reference
        self.coarse_to_fine = corr_to_blocks(day.coarse_to_fine, [2 * WEEK], block, self.blocks)
        self.fine_to_coarse = corr_to_blocks(day.fine_to_coarse, [2 * WEEK], block, self.blocks)
        self.momentum_ltw = {
            w: sum_to_blocks_span(parts, span, block, self.blocks) for w, (parts, span) in day.momentum_ltw.items()
        }
        self.momentum_rank = {
            w: corr_to_blocks(cs, [span], block, self.blocks) for w, (cs, span) in day.momentum_rank.items()
        }
        self.flow_next = corr_to_blocks(day.flow_next, [2], block, self.blocks)
        self.flow_same = corr_to_blocks(day.flow_same, [2], block, self.blocks)
        self.return_next = corr_to_blocks(day.return_next, [2], block, self.blocks)

    @staticmethod
    def _ratio_2d(w: np.ndarray, pair: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            out: np.ndarray = (w @ pair[0]) / (w @ pair[1])
        return out

    def numbers(self, weights: np.ndarray) -> dict[str, np.ndarray]:
        w = np.atleast_2d(np.asarray(weights, dtype=float))
        with np.errstate(invalid="ignore", divide="ignore"):
            tail_res = (w @ self.tail_res["n"]) / (w @ self.tail_res["log"])
            tail_form_exp = (w @ self.tail_res["diff_exp"]) / (w @ self.tail_res["n"])
            tail_form_ln = (w @ self.tail_res["diff_ln"]) / (w @ self.tail_res["n"])
            tail_form_sv = np.minimum(tail_form_exp, tail_form_ln)
            tail_raw = (w @ self.tail_raw["n"]) / (w @ self.tail_raw["log"])
            tail_pos = (w @ self.tail_raw["n_pos"]) / (w @ self.tail_raw["log_pos"])
            tail_neg = (w @ self.tail_raw["n_neg"]) / (w @ self.tail_raw["log_neg"])
            asymmetry = (w @ self.asymmetry[0]) / (w @ self.asymmetry[1]) - 0.5

        rho = pearson_from_blocks(w, self.rho)
        q = VARIANCE_RATIO_Q
        random_vr = 1.0 + 2.0 * (rho * (1.0 - np.arange(1, q) / q)).sum(axis=1)

        vario = self._ratio_2d(w, self.vario)
        vario_abs = self._ratio_2d(w, self.vario_abs)
        index_lev = pearson_from_blocks(w, self.index_lev).mean(axis=1)
        idio_lev = pearson_from_blocks(w, self.idio_lev).mean(axis=1)
        pooled_lev = pearson_from_blocks(w, self.pooled_lev).mean(axis=1)
        indep = pearson_from_blocks(w, self.independent)[:, 0]
        vol_corr = pearson_from_blocks(w, self.volume)[:, 0]

        def share(key: str) -> np.ndarray:
            hits, below, count = self.shares[key]
            with np.errstate(invalid="ignore", divide="ignore"):
                val: np.ndarray = (w @ hits) / (w @ count) + self.slopes[key] * ((w @ below) / (w @ count) - 0.5)
            return val

        share_day = share("day_for_week")
        share_week = share("week")
        share_month = share("month")
        share_filt = share("filtered")
        gaussianity = share_day - share_week
        gaussianity_month = share("day_for_month") - share_month
        conditional = share("unfiltered") - share_filt
        still_heavy = share_filt - self.normal_reference

        c2f = pearson_from_blocks(w, self.coarse_to_fine)[:, 0]
        f2c = pearson_from_blocks(w, self.fine_to_coarse)[:, 0]
        cascade = c2f - f2c

        mom_ltw_list = []
        mom_rank_list = []
        for wk in self.config.momentum_weeks:
            sp_sum, sp_cnt = self.momentum_ltw[wk]
            with np.errstate(invalid="ignore", divide="ignore"):
                mom_ltw_list.append((w @ sp_sum) / (w @ sp_cnt))
            mom_rank_list.append(pearson_from_blocks(w, self.momentum_rank[wk])[:, 0])
        if mom_ltw_list:
            momentum = np.mean(mom_ltw_list, axis=0)
            momentum_rank_ew = np.mean(mom_rank_list, axis=0)
        else:
            momentum = np.full(len(w), np.nan, dtype=float)
            momentum_rank_ew = np.full(len(w), np.nan, dtype=float)

        f_next = pearson_from_blocks(w, self.flow_next)[:, 0]
        f_same = pearson_from_blocks(w, self.flow_same)[:, 0]
        r_next = pearson_from_blocks(w, self.return_next)[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            denom = np.sqrt(np.maximum((1.0 - f_same ** 2) * (1.0 - r_next ** 2), 0.0))
            flow_partial = np.where(denom > 1e-12, (f_next - f_same * r_next) / denom, np.nan)

        return {
            "tail": tail_res,
            "tail_cubic": tail_res,
            "tail_raw": tail_raw,
            "tail_pos": tail_pos,
            "tail_neg": tail_neg,
            "tail_form_vs_sv": tail_form_sv,
            "tail_form_vs_exp": tail_form_exp,
            "tail_form_vs_lognorm": tail_form_ln,
            "random": random_vr,
            "memory": decay_exponent(vario),
            "memory_abs": decay_exponent(vario_abs),
            "index_leverage": index_lev,
            "idiosyncratic_leverage": idio_lev,
            "pooled_leverage": pooled_lev,
            "volume": vol_corr,
            "independent": indep,
            "asymmetry": asymmetry,
            "share_day": share_day,
            "share_week": share_week,
            "share_month": share_month,
            "share_filtered": share_filt,
            "gaussianity": gaussianity,
            "gaussianity_month": gaussianity_month,
            "conditional": conditional,
            "still_heavy": still_heavy,
            "coarse_to_fine": c2f,
            "fine_to_coarse": f2c,
            "cascade": cascade,
            "momentum": momentum,
            "momentum_rank_ew": momentum_rank_ew,
            "flow": flow_partial,
            "flow_raw": f_next,
            "flow_same_day": f_same,
            "return_next_day": r_next,
            "variogram": vario,
        }


def resample_weights(blocks: int, resamples: int = RESAMPLES, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights: np.ndarray = rng.multinomial(blocks, np.full(blocks, 1.0 / blocks), size=resamples).astype(float)
    return weights


def interval(samples: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if finite.size < 0.9 * samples.size or finite.size == 0:
        return float("nan"), float("nan")
    bounds: np.ndarray = np.asarray(np.quantile(finite, [level / 2.0, 1.0 - level / 2.0]))
    return float(bounds[0]), float(bounds[1])


def stretched(estimate: float, low: float, high: float, factor: float) -> tuple[float, float]:
    if not (np.isfinite(estimate) and np.isfinite(low) and np.isfinite(high)):
        return float("nan"), float("nan")
    return (
        estimate - factor * max(estimate - low, 0.0) if low <= estimate else low,
        estimate + factor * max(high - estimate, 0.0) if high >= estimate else high,
    )


def clamp_memory_interval(low: float, high: float) -> tuple[float, float, bool]:
    """Never extrapolate stretched ``memory`` bounds past ``BETA_GRID`` (Defect #16)."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return low, high, False
    g_low, g_high = float(BETA_GRID[0]), float(BETA_GRID[-1])
    censored = (low < g_low) or (high > g_high)
    return max(low, g_low), min(high, g_high), censored


def verdict_of(low: float, high: float, spec: PublishedSpec) -> str:
    """Exact open/closed interval verdict against ``spec``."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return NOT_REJECTED
    if high < spec.low or low > spec.high:
        return FAILS
    if spec.is_point or spec.low >= spec.high:
        return NOT_REJECTED
    inside_low = (low > spec.low) if spec.open_low else (low >= spec.low)
    inside_high = (high < spec.high) if spec.open_high else (high <= spec.high)
    if inside_low and inside_high:
        return SURVIVES
    return NOT_REJECTED


def _bootstrap_claim_pvalues(
    estimate: float,
    draws: np.ndarray,
    factor: float,
    spec: PublishedSpec,
) -> tuple[float, float]:
    """Two-sided stretched-bootstrap p-values ``(p_fail, p_survive)`` for Holm FWER."""
    finite = draws[np.isfinite(draws)]
    if not np.isfinite(estimate) or finite.size < 0.9 * draws.size or finite.size == 0:
        return 1.0, 1.0
    st = estimate + factor * (finite - estimate)
    b = float(finite.size)

    # p_fail: reject H0 (theta in [low, high])
    p_below = (float(np.sum(st >= spec.low)) + 1.0) / (b + 1.0) if np.isfinite(spec.low) else 1.0
    p_above = (float(np.sum(st <= spec.high)) + 1.0) / (b + 1.0) if np.isfinite(spec.high) else 1.0
    p_fail = min(1.0, 2.0 * min(p_below, p_above))

    # p_survive: Intersection-Union Test for H0 (theta <= low or theta >= high)
    if spec.is_point or spec.low >= spec.high:
        p_survive = 1.0
    else:
        parts = []
        if np.isfinite(spec.low):
            parts.append(min(1.0, 2.0 * (float(np.sum(st <= spec.low)) + 1.0) / (b + 1.0)))
        if np.isfinite(spec.high):
            parts.append(min(1.0, 2.0 * (float(np.sum(st >= spec.high)) + 1.0) / (b + 1.0)))
        p_survive = max(parts) if parts else 1.0
    return p_fail, p_survive


def measure(
    prepared: PreparedV2,
    config: AuditConfig | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Measure all v2 numbers, bootstrap intervals, and per-year series."""
    cfg = config or horizon_1y_config()
    day = compute_day_sums(prepared, cfg)
    short = BlockSumsV2(day, cfg.block_days, cfg)
    long_yr = BlockSumsV2(day, min(YEAR_DAYS, prepared.days), cfg)
    point = short.numbers(np.ones((1, short.blocks)))
    draws = short.numbers(resample_weights(short.blocks, cfg.resamples, cfg.seed))
    yearly = long_yr.numbers(np.eye(long_yr.blocks))

    scalar_keys = [k for k in point if k != "variogram"]
    out: dict[str, Any] = {
        "blocks": short.blocks,
        "years": long_yr.blocks,
        "tail_res_cells": float(short.tail_res["n"].sum()),
        "tail_raw_cells": float(short.tail_raw["n"].sum()),
        "normal_reference": day.normal_reference,
    }
    for key in scalar_keys:
        out[key] = {
            "estimate": float(point[key][0]),
            "percentile": list(interval(draws[key], cfg.level)),
            "yearly": yearly[key].tolist(),
        }
    return out, {k: draws[k] for k in scalar_keys}


def audit(
    panel: PanelV2,
    config: AuditConfig | None = None,
) -> dict[str, Any]:
    """Run the full v2 audit with centered Pearson, SV-tail guard, GARCH cascade ceiling, and Holm FWER."""
    cfg = config or horizon_1y_config()
    prepared = prepare(panel, cfg)
    measured, draws = measure(prepared, cfg)
    specs = published_specs(cfg)

    def _reading(claim: str) -> tuple[dict[str, Any], float, float]:
        spec = specs[claim]
        num = measured[claim]
        est = float(num["estimate"])
        p_low, p_high = float(num["percentile"][0]), float(num["percentile"][1])
        factor = float(cfg.stretch.get(claim, 1.0))
        low, high = stretched(est, p_low, p_high, factor)
        extra: dict[str, Any] = {"stretch": factor}
        if claim == "memory":
            low, high, censored = clamp_memory_interval(low, high)
            extra["boundary_censored"] = censored
        v = verdict_of(low, high, spec)
        pf, ps = _bootstrap_claim_pvalues(est, draws[claim], factor, spec)

        # Defect #4: "tail" survives ONLY if residual tail form also beats Exponential & Log-Normal
        if claim == "tail" and cfg.require_tail_form_vs_sv:
            tf_num = measured["tail_form_vs_sv"]
            tf_factor = float(cfg.stretch.get("tail_form_vs_sv", 1.5))
            tf_low, tf_high = stretched(
                float(tf_num["estimate"]), float(tf_num["percentile"][0]), float(tf_num["percentile"][1]), tf_factor
            )
            _, tf_ps = _bootstrap_claim_pvalues(
                float(tf_num["estimate"]), draws["tail_form_vs_sv"], tf_factor, PublishedSpec(0.0, INF, True, True)
            )
            tf_passes = bool(np.isfinite(tf_low) and tf_low > 0.0)
            extra["tail_form_vs_sv"] = {
                "estimate": float(tf_num["estimate"]),
                "low": tf_low,
                "high": tf_high,
                "passes": tf_passes,
                "p_survive": tf_ps,
            }
            ps = max(ps, tf_ps)
            if v == SURVIVES and not tf_passes:
                v = NOT_REJECTED

        reading = {
            "claim": claim,
            "estimate": est,
            "low": low,
            "high": high,
            "published": list(spec.as_tuple()),
            "open_bounds": [spec.open_low, spec.open_high],
            "verdict_per_claim": v,
            "p_fail": pf,
            "p_survive": ps,
            **extra,
        }
        return reading, pf, ps

    controls_out: dict[str, Any] = {}
    for ctrl in CONTROLS:
        r_ctrl, _, _ = _reading(ctrl)
        r_ctrl["verdict"] = r_ctrl["verdict_per_claim"]
        controls_out[ctrl] = r_ctrl

    # Confirmatory family (Defects #11 & #12): unified Holm FWER across all confirmatory claims
    conf_readings: dict[str, Any] = {}
    p_decisions: list[float] = []
    directions: list[str] = []
    for claim in cfg.confirmatory_claims:
        r_claim, pf, ps = _reading(claim)
        conf_readings[claim] = r_claim
        if pf <= ps:
            p_decisions.append(pf)
            directions.append(FAILS)
        else:
            p_decisions.append(ps)
            directions.append(SURVIVES)

    if p_decisions:
        holm = adjust_p_values(p_decisions, alpha=cfg.level, method="holm")
        for idx, claim in enumerate(cfg.confirmatory_claims):
            r_claim = conf_readings[claim]
            r_claim["p_decision"] = p_decisions[idx]
            r_claim["p_holm"] = holm.adjusted_p_values[idx]
            if holm.rejected[idx] and r_claim["verdict_per_claim"] == directions[idx]:
                r_claim["verdict"] = directions[idx]
            else:
                r_claim["verdict"] = NOT_REJECTED

    descriptive_out: dict[str, Any] = {}
    for name in DESCRIPTIVE_NUMBERS:
        if name in measured:
            num = measured[name]
            est = float(num["estimate"])
            p_low, p_high = float(num["percentile"][0]), float(num["percentile"][1])
            factor = float(cfg.stretch.get(name, 1.0))
            low, high = stretched(est, p_low, p_high, factor)
            entry: dict[str, Any] = {"estimate": est, "low": low, "high": high, "percentile": num["percentile"]}
            if name == "memory":
                low_c, high_c, censored = clamp_memory_interval(low, high)
                entry.update({"low": low_c, "high": high_c, "boundary_censored": censored})
            descriptive_out[name] = entry

    return {
        "controls": controls_out,
        "readings": conf_readings,
        "descriptive": descriptive_out,
        "numbers": measured,
        "assets": len(prepared.assets),
        "asset_days": prepared.asset_days,
        "splits": [ev.as_dict() for ev in prepared.split_events],
        "settings": {
            "horizon": cfg.horizon,
            "level": cfg.level,
            "block_days": cfg.block_days,
            "min_days": cfg.min_days,
            "skip_first": cfg.skip_first,
            "momentum_weeks": list(cfg.momentum_weeks),
            "momentum_skip_days": cfg.momentum_skip_days,
            "confirmatory_claims": list(cfg.confirmatory_claims),
            "garch_cascade_ceiling": cfg.garch_cascade_ceiling,
            "max_confirmatory_span": max_confirmatory_span(cfg),
            "resamples": cfg.resamples,
            "seed": cfg.seed,
            "stretch": dict(cfg.stretch),
            "excluded_assets_count": len(cfg.excluded_assets),
            "require_tail_form_vs_sv": cfg.require_tail_form_vs_sv,
        },
    }


def form_tests(
    fit: PanelV2,
    test: PanelV2,
    config: AuditConfig | None = None,
) -> dict[str, Any]:
    """Out-of-sample form tests with positive-projection guard on memory (Defect #14) and SV-rival tail."""
    cfg = config or horizon_1y_config()
    fit_prep = prepare(fit, cfg)
    test_prep = prepare(test, cfg)
    fit_blocks = BlockSumsV2(compute_day_sums(fit_prep, cfg), cfg.block_days, cfg)
    test_blocks = BlockSumsV2(compute_day_sums(test_prep, cfg), cfg.block_days, cfg)
    weights = np.vstack([np.ones((1, test_blocks.blocks)), resample_weights(test_blocks.blocks, cfg.resamples, cfg.seed)])

    # Residual tail form test: Pareto vs. Exponential and Truncated Log-Normal fitted on test_blocks
    test_nums = test_blocks.numbers(weights)
    tail_sv = test_nums["tail_form_vs_sv"]
    tail_low, tail_high = interval(tail_sv[1:], cfg.level)
    tail_fav = PUBLISHED_FORM if tail_low > 0.0 else RIVAL_FORM if tail_high < 0.0 else NOT_DECIDED

    # Memory form test: require positive projection on test variogram BEFORE squaring (Defect #14)
    whole = fit_blocks.numbers(np.ones((1, fit_blocks.blocks)))["variogram"]
    powers, exponentials = power_shapes(), exponential_shapes()
    (i_power,), _ = best_shape(whole, powers)
    (i_exponential,), _ = best_shape(whole, exponentials)
    beta = float(BETA_GRID[i_power]) if i_power >= 0 else float("nan")
    halflife = float(HALFLIFE_GRID[i_exponential]) if i_exponential >= 0 else float("nan")
    rows = test_nums["variogram"]
    centred = rows - rows.mean(axis=1, keepdims=True)
    total = (centred ** 2).sum(axis=1)
    if i_power >= 0 and i_exponential >= 0:
        proj_p = centred @ powers[i_power]
        proj_e = centred @ exponentials[i_exponential]
        with np.errstate(invalid="ignore", divide="ignore"):
            r2_p = np.where((proj_p > 0.0) & (total > 0.0), (proj_p ** 2) / total, 0.0)
            r2_e = np.where((proj_e > 0.0) & (total > 0.0), (proj_e ** 2) / total, 0.0)
            valid_row = (total > 0.0) & ((proj_p > 0.0) | (proj_e > 0.0))
            memory_diff = np.where(valid_row, r2_p - r2_e, np.nan)
    else:
        memory_diff = np.full(len(rows), np.nan)
    mem_low, mem_high = interval(memory_diff[1:], cfg.level)
    mem_fav = PUBLISHED_FORM if mem_low > 0.0 else RIVAL_FORM if mem_high < 0.0 else NOT_DECIDED

    return {
        "tail": {"estimate": float(tail_sv[0]), "low": tail_low, "high": tail_high, "favours": tail_fav},
        "memory": {
            "estimate": float(memory_diff[0]), "low": mem_low, "high": mem_high,
            "favours": mem_fav, "beta_fit": beta, "halflife_fit": halflife,
        },
    }


def subgroups(panel: PanelV2, config: AuditConfig | None = None) -> dict[str, PanelV2]:
    """Subgroups with size-split median computed strictly over entering segments (Defect #17)."""
    cfg = config or horizon_1y_config()
    cleaned, _ = split_and_clean_panel(
        panel,
        gap_min_days=cfg.split_gap_min_days,
        log_jump_threshold=cfg.split_log_jump,
        excluded_assets=cfg.excluded_assets,
    )
    prepared = prepare(cleaned, cfg)
    entering_set = set(prepared.assets)
    entering_mask = np.array([a in entering_set for a in cleaned.assets], dtype=bool)
    entering = cleaned.columns(entering_mask)

    present = np.isfinite(entering.close)
    last = np.where(present.any(axis=0), len(entering.dates) - 1 - np.argmax(present[::-1], axis=0), -1)
    stopped = last < len(entering.dates) - 1 - STOPPED_GAP_DAYS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median_qvol = np.nanmedian(entering.quote_volume, axis=0)
    cut = float(np.nanmedian(median_qvol)) if np.any(np.isfinite(median_qvol)) else float("nan")
    larger = np.isfinite(median_qvol) & (median_qvol >= cut)
    smaller = np.isfinite(median_qvol) & (median_qvol < cut)

    mid = len(entering.dates) // 2
    first_end = str(entering.dates[max(mid - 1, 0)])
    second_start = str(entering.dates[min(mid, len(entering.dates) - 1)])
    return {
        "first_half": entering.between(str(entering.dates[0]), first_end),
        "second_half": entering.between(second_start, str(entering.dates[-1])),
        "stopped_trading": entering.columns(stopped),
        "still_trading": entering.columns(~stopped),
        "larger_half": entering.columns(larger),
        "smaller_half": entering.columns(smaller),
    }


def zero_fee_sensitivity(panel: PanelV2, config: AuditConfig | None = None) -> dict[str, Any]:
    """Compare volume control and momentum with vs. without exchange zero-fee promotion windows (Defect #18)."""
    cfg = config or horizon_1y_config()
    primary = audit(panel, cfg)
    masked = audit(panel.mask_zero_fee_windows(ZERO_FEE_WINDOWS), cfg)
    return {
        "windows_masked": [list(w) for w in ZERO_FEE_WINDOWS],
        "volume_primary": primary["controls"]["volume"]["estimate"],
        "volume_masked": masked["controls"]["volume"]["estimate"],
        "volume_delta": masked["controls"]["volume"]["estimate"] - primary["controls"]["volume"]["estimate"],
        "momentum_primary": primary["readings"]["momentum"]["estimate"] if "momentum" in primary["readings"] else None,
        "momentum_masked": masked["readings"]["momentum"]["estimate"] if "momentum" in masked["readings"] else None,
    }


# ---------------------------------------------------------------------------
# PredictionLedger integration (Defect #13)
# ---------------------------------------------------------------------------


def build_prediction_filings(
    config: AuditConfig,
    *,
    prereg_id: str,
    stated_on: date,
    due: date,
    data_source: str,
    refute_claims: Sequence[str] = (),
    evidence: str = "",
) -> list[dict[str, Any]]:
    """Construct operable ``PredictionLedger`` claim payloads fixed at freezing."""
    specs = published_specs(config)
    refute_set = set(refute_claims)
    filings: list[dict[str, Any]] = []
    for claim in config.confirmatory_claims:
        spec = specs[claim]
        refute = claim in refute_set
        direction, bound = spec.ledger_direction_and_bound(refute=refute)
        filings.append(
            {
                "claim_id": f"{prereg_id}:{claim}",
                "law": f"{prereg_id}/{claim}",
                "predicts": (
                    f"{claim} widened 99% interval {'excludes' if refute else 'meets'} published set {list(spec.as_tuple())}"
                ),
                "data_source": data_source,
                "score": f"apedp_dyn.market.law_audit_v2.audit[{claim}][low,high]",
                "direction": direction,
                "bound": bound,
                "stated_on": stated_on,
                "due": due,
                "evidence": evidence or prereg_id,
            }
        )
    return filings


def file_predictions(ledger_path: Path | str, filings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Append fixed-at-freezing interval claims to ``PredictionLedger`` and verify the hash chain."""
    ledger = PredictionLedger(ledger_path)
    written = [ledger.claim(**dict(item)) for item in filings]
    ledger.verify()
    return written


def resolve_predictions(
    ledger_path: Path | str,
    audit_result: Mapping[str, Any],
    *,
    prereg_id: str,
    data_sha256: str,
    recorded_on: date,
    note: str = "",
) -> list[dict[str, Any]]:
    """Resolve filed claims from an ``audit()`` result and verify the hash chain."""
    ledger = PredictionLedger(ledger_path)
    outcomes: list[dict[str, Any]] = []
    for claim, reading in audit_result["readings"].items():
        claim_id = f"{prereg_id}:{claim}"
        outcomes.append(
            ledger.resolve(
                claim_id,
                observed=[float(reading["low"]), float(reading["high"])],
                data_sha256=data_sha256,
                recorded_on=recorded_on,
                note=note or f"verdict={reading['verdict']}, p_holm={reading.get('p_holm')}",
            )
        )
    ledger.verify()
    return outcomes
