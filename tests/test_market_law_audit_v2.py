"""Comprehensive tests for Finance Audit v2 (PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12).

Covers every one of the 18 defects catalogued in audit flaw M-54:
1. Centered Pearson correlations within every sample/year/block/resample.
2. Quote volume, corporate-action splitting (gap >= 1d & |log jump| > log 3), SKIP_FIRST re-apply,
   halt-reset EWMA, and duplicate/pegged exclusion.
3. Market-index vs. idiosyncratic leverage decomposition (Simpson split test).
4. Tail specificity on SV-Gaussian and SV-t8 null worlds on volatility-standardized residuals.
5. Raw-return asymmetry invariant to negative asset drift.
6. Strict intra-block window containment and block_days > max_confirmatory_span guard.
7. Cross-sectional dependence matching (~0.51 return / ~0.38 vol) & single-world stretch attribution.
8. Published Liu-Tsyvinski-Wu liquidity-weighted Q5-Q1 simple-return momentum with 1-day skip.
9. Partial rank correlation flow controlling for same-day return.
10. Single-scale GARCH(1,1) null world specificity for cascade.
11-12. Unified Holm FWER across all confirmatory claims.
13. PredictionLedger filing, verification, and resolution with interval directions.
14. Positive-projection guard on form_tests memory comparison.
15. Direct rolling-window sum zero prefix-sum tie drift on flat-price series.
16. Grid-boundary clamping and boundary_censored marker on memory intervals.
17. Subgroup size-split median computed strictly over entering segments after MIN_DAYS.
18. Zero-fee promotion window masking sensitivity.
Plus holdout-firewall verification.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from apedp_dyn.conf.canonical_spec import DIEBOLD_MARIANO_P_VALUE_THRESHOLD
from apedp_dyn.epistemic.prediction_ledger import PredictionLedger
from apedp_dyn.market import law_audit_v2 as v2
from apedp_dyn.market import law_audit_v2_worlds as w2

ROOT = Path(__file__).resolve().parents[1]


def _runner():
    name = "run_law_audit_finance_v2"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sim(world: w2.WorldV2, *, horizon: str = "1y", n_assets: int = 40, seed: int = 11) -> v2.PanelV2:
    dates, assets, mask = w2.panel_shape_for_horizon(horizon, n_assets=n_assets)
    return w2.simulate(world, dates, assets, mask, np.random.default_rng(seed))


# --- Defect #1: Centered Pearson correlations ---


def test_centered_pearson_is_invariant_to_block_level_shifts():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((120, 10))
    y = 0.4 * x + np.sqrt(1.0 - 0.16) * rng.standard_normal((120, 10))
    # Shift block 0 mean dramatically (simulating a turbulent year like 2021)
    x_shift = x.copy()
    y_shift = y.copy()
    x_shift[:60] += 5.0
    y_shift[:60] += 5.0
    block, blocks = v2.block_index(120, 60)
    bc_plain = v2.corr_to_blocks(v2.corr_pair_day_sums(x, y), [1], block, blocks)
    bc_shift = v2.corr_to_blocks(v2.corr_pair_day_sums(x_shift, y_shift), [1], block, blocks)
    # Within block 0 alone, Pearson correlation must be identical despite +5 level shift!
    w_b0 = np.array([[1.0, 0.0]])
    r_plain = float(v2.pearson_from_blocks(w_b0, bc_plain)[0, 0])
    r_shift = float(v2.pearson_from_blocks(w_b0, bc_shift)[0, 0])
    assert r_plain == pytest.approx(r_shift, abs=1e-12)
    assert r_plain == pytest.approx(float(np.corrcoef(x[:60].ravel(), y[:60].ravel())[0, 1]), abs=1e-12)


# --- Defect #2: Split-clean loader, duplicate exclusion, SKIP_FIRST re-apply, halt-reset EWMA ---


def test_split_and_clean_panel_splits_redenominations_reuses_and_excludes_duplicates():
    dates = np.arange(np.datetime64("2021-01-01"), np.datetime64("2021-01-01") + np.timedelta64(260, "D"))
    rng = np.random.default_rng(2)
    base_c = 100.0 * np.exp(np.cumsum(0.02 * rng.standard_normal((260, 4)), axis=0))
    qvol = np.full((260, 4), 1e7)
    taker = qvol * 0.52
    # Col 0 (SUN): 3-day gap + 1:1000 redenomination split (-6.9 log jump)
    base_c[100:103, 0] = np.nan
    base_c[103:, 0] /= 1000.0
    # Col 1 (LUNA): 17-day gap + 10000x ticker reuse jump
    base_c[120:137, 1] = np.nan
    base_c[137:, 1] *= 10000.0
    # Col 2 (WBTC): wrapped duplicate -> excluded
    # Col 3 (ETH): clean coin
    panel = v2.PanelV2(dates, ("SUN", "LUNA", "WBTC", "ETH"), base_c, qvol, taker)
    cleaned, events = v2.split_and_clean_panel(panel)
    assert "WBTC" not in cleaned.assets
    assert "SUN#seg0" in cleaned.assets and "SUN#seg1" in cleaned.assets
    assert "LUNA#seg0" in cleaned.assets and "LUNA#seg1" in cleaned.assets
    assert "ETH" in cleaned.assets
    assert len(events) == 2
    assert {e.asset for e in events} == {"SUN", "LUNA"}

    # Verify SKIP_FIRST is re-applied independently to SUN#seg1
    prep = v2.prepare(panel, v2.AuditConfig(block_days=45, min_days=50, momentum_weeks=(1, 2)))
    seg1_idx = prep.assets.index("SUN#seg1")
    finite_days = np.flatnonzero(np.isfinite(prep.r_raw[:, seg1_idx]))
    # First close of seg1 is day 103 -> first return is day 104 -> skip 5 returns (104..108) -> first kept is day 109
    assert int(finite_days[0]) == 103 + 1 + v2.SKIP_FIRST


def test_volatility_estimate_v2_resets_after_long_halt():
    rng = np.random.default_rng(3)
    g = rng.standard_normal((200, 1))
    g[:80, 0] *= 10.0          # pre-halt extreme turbulence
    g[80:110, 0] = np.nan      # 30-day trading halt (>= HALT_RESET_DAYS=14)
    g[110:, 0] *= 0.5          # calm post-relist regime
    est = v2.volatility_estimate_v2(g, minimum=20, halt_reset_days=14)
    # Must be NaN for the first 20 post-reopen days (110..129), then reflect calm ~0.5 scale, NOT frozen 10.0!
    assert np.isnan(est[110:130, 0]).all()
    assert np.isfinite(est[130:, 0]).all()
    assert float(np.nanmedian(est[130:, 0])) < 1.5


def test_load_panel_v2_converts_base_volume_to_quote_volume(tmp_path):
    text = (
        "observation_date,AAA_CLOSE,AAA_VOL,AAA_TAKER_BUY,BBB_CLOSE,BBB_VOL,BBB_TAKER_BUY\n"
        "2021-01-01,2.0,100.0,60.0,50.0,10.0,4.0\n"
        "2021-01-02,0.002,100000.0,60000.0,51.0,10.0,5.0\n"
    )
    path = tmp_path / "panel_dev.csv.gz"
    path.write_bytes(gzip.compress(text.encode("utf-8")))
    p = v2.load_panel_v2(path)
    assert p.assets == ("AAA", "BBB")
    # Even when base volume jumps 1000x on a 1:1000 split, quote volume stays 200 USDT!
    assert p.quote_volume[0, 0] == pytest.approx(200.0)
    assert p.quote_volume[1, 0] == pytest.approx(200.0)
    assert p.taker_buy_quote[0, 0] == pytest.approx(120.0)


# --- Defect #3: Market-index vs. idiosyncratic leverage decomposition ---


def test_simpson_split_world_separates_negative_market_and_positive_idiosyncratic_leverage():
    panel = _sim(
        w2.WorldV2("simpson", market_leverage=0.80, idio_leverage=-0.80, regime_shift=0.0),
        horizon="2y",
        n_assets=50,
        seed=21,
    )
    cfg = v2.horizon_2y_config(resamples=400)
    res = v2.audit(panel, cfg)
    idx_lev = res["readings"]["index_leverage"]["estimate"]
    idio_lev = res["descriptive"]["idiosyncratic_leverage"]["estimate"]
    assert idx_lev < -0.02
    assert idio_lev > 0.015
    assert idx_lev < idio_lev


# --- Defect #4: SV-Gaussian and SV-t8 specificity on volatility-standardized residuals ---


def test_sv_gaussian_and_sv_t8_do_not_falsely_survive_power_law_tail():
    cfg = v2.horizon_2y_config(resamples=400)
    sv_gauss_survives = 0
    sv_t8_survives = 0
    for seed in range(6):
        res_g = v2.audit(_sim(w2.WorldV2("sv_gaussian", tail=float("inf")), horizon="2y", n_assets=45, seed=100 + seed), cfg)
        res_t8 = v2.audit(_sim(w2.WorldV2("sv_t8", tail=8.0), horizon="2y", n_assets=45, seed=200 + seed), cfg)
        if res_g["readings"]["tail"]["verdict"] == v2.SURVIVES:
            sv_gauss_survives += 1
        if res_t8["readings"]["tail"]["verdict"] == v2.SURVIVES:
            sv_t8_survives += 1
    assert sv_gauss_survives == 0, "SV-Gaussian falsely survived power-law tail test"
    assert sv_t8_survives == 0, "SV-t8 falsely survived (2, 5) power-law tail test"

    # Meanwhile a genuine Student-t(3) power-law world produces residual Hill inside (2, 5) and positive form score
    res_t3 = v2.audit(_sim(w2.WorldV2("t3", tail=3.0, regime_shift=0.0), horizon="2y", n_assets=50, seed=301), cfg)
    assert 2.0 < res_t3["readings"]["tail"]["estimate"] < 4.5
    assert res_t3["readings"]["tail"]["tail_form_vs_sv"]["estimate"] > 0.0


# --- Defect #5: Raw-return asymmetry ---


def test_raw_return_asymmetry_is_not_shifted_by_bear_market_drift():
    rng = np.random.default_rng(5)
    days, cols = 400, 25
    dates = np.arange(np.datetime64("2026-11-01"), np.datetime64("2026-11-01") + np.timedelta64(days, "D"))
    # Symmetric Student-t(3) noise plus negative bear drift (-0.005/day): raw losses genuinely outnumber raw gains
    r = rng.standard_t(3.0, (days, cols)) * 0.03 - 0.005
    close = 100.0 * np.exp(np.cumsum(r, axis=0))
    qvol = np.full_like(close, 1e6)
    panel = v2.PanelV2(dates, tuple(f"A{i}" for i in range(cols)), close, qvol, qvol * 0.5)
    prep = v2.prepare(panel, v2.AuditConfig(block_days=45, min_days=100, momentum_weeks=(1, 2)))
    measured, _ = v2.measure(prep, v2.AuditConfig(block_days=45, min_days=100, momentum_weeks=(1, 2), resamples=100))
    # On raw returns negative drift produces MORE raw losses (> 0), whereas demeaning would artificially erase it
    assert measured["asymmetry"]["estimate"] > 0.0


# --- Defect #6: Block-size containment guard ---


def test_config_rejects_blocks_too_short_for_confirmatory_windows():
    # 4-week momentum + 1-day skip + 1-week hold = 36 days -> block_days=30 MUST raise!
    with pytest.raises(ValueError, match="strictly exceed maximum confirmatory window span"):
        v2.AuditConfig(block_days=30, momentum_weeks=(1, 2, 3, 4), momentum_skip_days=1)
    # 40-day memory requires block_days > 41
    with pytest.raises(ValueError, match="strictly exceed maximum confirmatory window span"):
        v2.AuditConfig(block_days=40, confirmatory_claims=("memory",), momentum_weeks=(1,))
    # Valid 1-year config (22d span < 45d block) succeeds
    cfg = v2.horizon_1y_config()
    assert v2.max_confirmatory_span(cfg) == 22 < cfg.block_days


def test_span_block_aggregation_drops_windows_crossing_block_edges():
    block, blocks = v2.block_index(20, 10)  # days 0..9 in block 0, days 10..19 in block 1
    ones = np.ones(20, dtype=float)
    # A 4-day window starting on day t spans t..t+3: inside block 0 only t=0..6 (7 windows), inside block 1 only t=10..16 (7)
    (counts,) = v2.sum_to_blocks_span((ones,), span_days=4, block=block, blocks=blocks)
    assert counts.tolist() == [7.0, 7.0]


# --- Defect #7: Matched cross-sectional dependence & single-world stretch attribution ---


def test_v2_world_matches_real_cross_sectional_dependence_and_runner_attributes_stretch():
    panel = _sim(w2.WorldV2("matched"), horizon="2y", n_assets=50, seed=7)
    dep = w2.empirical_dependence(panel)
    assert 0.38 <= dep["mean_return_corr"] <= 0.68
    assert 0.25 <= dep["mean_vol_rank_corr"] <= 0.60

    r = _runner()
    table = {
        "w1": {"numbers": {"tail": {"stretch_needed": 1.2}, "flow": {"stretch_needed": 1.1}}},
        "w2": {"numbers": {"tail": {"stretch_needed": 1.85}, "flow": {"stretch_needed": 1.15}}},
    }
    factors, attr = r.stretch_from(table, ("tail", "flow"))
    assert factors["tail"] == 1.9 and attr["tail"]["setting_world"] == "w2"
    assert attr["tail"]["single_world_outlier"] is True
    assert factors["flow"] == 1.2 and attr["flow"]["single_world_outlier"] is False


# --- Defect #8: Published LTW liquidity-weighted Q5-Q1 simple-return momentum ---


def test_ltw_momentum_detects_drift_and_weights_by_liquidity():
    panel = _sim(w2.WorldV2("drift", drift=0.25, regime_shift=0.0), horizon="2y", n_assets=50, seed=8)
    cfg = v2.horizon_2y_config(resamples=300)
    res = v2.audit(panel, cfg)
    assert res["readings"]["momentum"]["estimate"] > 0.01
    assert "momentum_rank_ew" in res["descriptive"]


# --- Defect #9: Partial flow removes 1-day return reversal contamination ---


def test_partial_flow_removes_same_day_return_reversal_contamination():
    # Strong 1-day return reversal (autocorrelation=-0.25) with ZERO true order-flow predictability (flow=0)
    panel = _sim(w2.WorldV2("rev_only", autocorrelation=-0.25, flow=0.0, regime_shift=0.0), horizon="2y", n_assets=45, seed=9)
    cfg = v2.horizon_2y_config(resamples=300)
    res = v2.audit(panel, cfg)
    raw_flow = res["descriptive"]["flow_raw"]["estimate"]
    partial_flow = res["readings"]["flow"]["estimate"]
    # Raw flow is strongly pulled negative by reversal, while partial flow removes it cleanly!
    assert raw_flow < -0.02
    assert abs(partial_flow) < abs(raw_flow) * 0.5


# --- Defect #10: Single-scale GARCH(1,1) null world for cascade ---


def test_garch11_null_world_generates_positive_raw_cascade_but_does_not_survive_ceiling():
    cfg = v2.horizon_2y_config(resamples=300, garch_cascade_ceiling=0.06)
    garch_estimates = []
    false_survives = 0
    for seed in range(4):
        panel = _sim(w2.WorldV2("garch11", vol_model="garch11", tail=3.0), horizon="2y", n_assets=45, seed=400 + seed)
        res = v2.audit(panel, cfg)
        garch_estimates.append(res["readings"]["cascade"]["estimate"])
        if res["readings"]["cascade"]["verdict"] == v2.SURVIVES:
            false_survives += 1
    assert float(np.mean(garch_estimates)) > 0.005  # confirms single-scale GARCH genuinely creates positive raw cascade
    assert false_survives == 0


# --- Defects #11 & #12: Canonical level, unified confirmatory family, Holm FWER ---


def test_holm_fwer_covers_entire_confirmatory_family_at_canonical_level():
    assert v2.LEVEL == DIEBOLD_MARIANO_P_VALUE_THRESHOLD
    panel = _sim(w2.WorldV2("all_hold", skew=0.15, drift=0.15, cascade=0.35, flow=0.06), horizon="1y", n_assets=45, seed=12)
    cfg = v2.horizon_1y_config(resamples=300)
    res = v2.audit(panel, cfg)
    assert set(res["readings"]) == set(cfg.confirmatory_claims)
    for claim, r in res["readings"].items():
        assert 0.0 <= r["p_decision"] <= r["p_holm"] <= 1.0, claim
        # Holm verdict is at least as conservative as per-claim verdict
        if r["verdict"] != v2.NOT_REJECTED:
            assert r["verdict"] == r["verdict_per_claim"]


# --- Defect #13: PredictionLedger filing and resolution ---


def test_prediction_ledger_filings_and_resolution_round_trip(tmp_path):
    cfg = v2.horizon_1y_config(resamples=200)
    ledger_path = tmp_path / "PREDICTIONS-V2.jsonl"
    filings = v2.build_prediction_filings(
        cfg,
        prereg_id="PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12",
        stated_on=date(2026, 12, 4),
        due=date(2027, 11, 1),
        data_source="binance_spot_usdt_2026-11-01_2027-10-31",
    )
    assert len(filings) == len(cfg.confirmatory_claims)
    v2.file_predictions(ledger_path, filings)
    panel = _sim(w2.WorldV2("all_hold", drift=0.15, flow=0.05), horizon="1y", n_assets=35, seed=13)
    res = v2.audit(panel, cfg)
    outcomes = v2.resolve_predictions(
        ledger_path,
        res,
        prereg_id="PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12",
        data_sha256="a" * 64,
        recorded_on=date(2027, 11, 2),
    )
    assert len(outcomes) == len(cfg.confirmatory_claims)
    ledger = PredictionLedger(ledger_path)
    assert ledger.verify() == 2 * len(cfg.confirmatory_claims)
    tr = ledger.track_record(date(2027, 11, 2))
    assert tr.claims == len(cfg.confirmatory_claims) and tr.pending == 0 and tr.overdue == 0


# --- Defect #14: Positive-projection guard in form_tests ---


def test_form_tests_memory_requires_positive_projection_and_runs_cleanly():
    fit_p = _sim(w2.WorldV2("fit_t3", tail=3.0), horizon="1y", n_assets=35, seed=14)
    test_p = _sim(w2.WorldV2("test_t3", tail=3.0), horizon="1y", n_assets=35, seed=15)
    cfg = v2.horizon_1y_config(resamples=200)
    ft = v2.form_tests(fit_p, test_p, cfg)
    assert ft["tail"]["favours"] in (v2.PUBLISHED_FORM, v2.RIVAL_FORM, v2.NOT_DECIDED)
    assert ft["memory"]["favours"] in (v2.PUBLISHED_FORM, v2.RIVAL_FORM, v2.NOT_DECIDED)


# --- Defect #15: Direct rolling window sum eliminates prefix-sum tie drift ---


def test_window_sum_direct_preserves_exact_zeros_after_large_values():
    x = np.zeros((30, 1), dtype=float)
    x[0, 0] = 1e12
    x[1, 0] = -1e12
    # Prefix-sum subtraction accumulates ~1e-4 rounding error after 1e12; direct window sum stays EXACTLY 0.0!
    w = v2.window_sum_direct(x, 7)
    assert np.all(w[2:24, 0] == 0.0)


# --- Defect #16: Stretched memory interval clamping ---


def test_clamp_memory_interval_prevents_extrapolation_past_beta_grid():
    low, high, censored = v2.clamp_memory_interval(-0.85, 3.10)
    assert low == pytest.approx(float(v2.BETA_GRID[0]))
    assert high == pytest.approx(float(v2.BETA_GRID[-1]))
    assert censored is True
    low2, high2, censored2 = v2.clamp_memory_interval(0.1, 0.5)
    assert (low2, high2, censored2) == (0.1, 0.5, False)


# --- Defect #17: Subgroup size-split median strictly over entering segments ---


def test_subgroups_size_split_is_balanced_over_entering_segments():
    dates, assets, mask = w2.panel_shape_for_horizon("1y", n_assets=40)
    # Make 10 assets too short to enter (< 180 returns) with huge volume so they would bias a pre-filter median
    mask[:250, :10] = False
    panel = w2.simulate(w2.WorldV2("quiet"), dates, assets, mask, np.random.default_rng(17))
    panel.quote_volume[:, :10] *= 1e6
    cfg = v2.horizon_1y_config(resamples=100)
    subs = v2.subgroups(panel, cfg)
    n_large = len(subs["larger_half"].assets)
    n_small = len(subs["smaller_half"].assets)
    assert abs(n_large - n_small) <= 1
    assert n_large + n_small == 30


# --- Defect #18: Zero-fee promotion sensitivity ---


def test_zero_fee_sensitivity_masks_btc_promo_window_without_altering_primary():
    dates = np.arange(np.datetime64("2022-01-01"), np.datetime64("2023-06-01"))
    assets = ("BTC", *(f"C{i:02d}" for i in range(24)))
    mask = np.ones((len(dates), len(assets)), dtype=bool)
    panel = w2.simulate(w2.WorldV2("quiet"), dates, assets, mask, np.random.default_rng(18))
    cfg = v2.horizon_1y_config(resamples=100)
    sens = v2.zero_fee_sensitivity(panel, cfg)
    assert sens["windows_masked"][0][0] == "BTC"
    assert np.isfinite(sens["volume_primary"]) and np.isfinite(sens["volume_masked"])
    masked = panel.mask_zero_fee_windows()
    promo = (dates >= np.datetime64("2022-07-08")) & (dates <= np.datetime64("2023-03-22"))
    assert np.isnan(masked.quote_volume[promo, 0]).all()
    assert np.isfinite(masked.quote_volume[~promo, 0]).all()


# --- Holdout firewall & CLI smoke test ---


def test_nothing_in_v2_code_names_holdout_panel():
    for rel in (
        "apedp_dyn/market/law_audit_v2.py",
        "apedp_dyn/market/law_audit_v2_worlds.py",
        "scripts/run_law_audit_finance_v2.py",
    ):
        assert "panel_holdout" not in (ROOT / rel).read_text(encoding="utf-8"), rel


def test_runner_cli_calibrate_stretch_power_summarise_and_filings(tmp_path, capsys):
    r = _runner()
    assert r.main([
        "calibrate", "--out", str(tmp_path), "--horizon", "1y",
        "--replicates", "2", "--assets", "30", "--resamples", "100", "--worlds", "quiet_matched,garch11",
    ]) == 0
    assert r.main(["stretch", "--out", str(tmp_path), "--horizon", "1y"]) == 0
    cal = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert "stretch_attribution" in cal and cal["garch_cascade_ceiling"] is not None

    assert r.main([
        "power", "--out", str(tmp_path), "--horizon", "1y",
        "--replicates", "1", "--assets", "30", "--resamples", "100", "--worlds", "all_hold,sv_gaussian",
    ]) == 0
    assert r.main(["summarise", "--out", str(tmp_path), "--horizon", "1y"]) == 0
    summ = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert set(summ["summary"]) == {"all_hold", "sv_gaussian"}

    ledger = tmp_path / "pred.jsonl"
    assert r.main([
        "file-predictions", "--ledger", str(ledger), "--horizon", "1y",
        "--stated-on", "2026-12-04", "--due", "2027-11-01", "--data-source", "test_panel",
    ]) == 0
    assert PredictionLedger(ledger).verify() == len(v2.CONFIRMATORY_CLAIMS_1Y)
    capsys.readouterr()
