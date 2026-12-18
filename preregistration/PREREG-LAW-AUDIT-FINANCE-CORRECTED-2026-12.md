# PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12: the finance law audits, corrected (DRAFT)

**Status: draft, not frozen.** Written on 2 December 2026 by Claude Opus 5.5, on the owner's word ("yes" to drafting
a corrected audit for review), and updated on 4 December 2026 to resolve the draft defects found in alignment review.
It is frozen only after:

1. a cold review on record in `preregistration/REVIEW-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md`, section "Before
   freezing", by someone who did not write it (AGENTS.md 1.6);
2. the code it names exists and has been tested on simulated panels at the exact chosen verdict window length;
3. the owner's word.

`tests/test_cold_reviews_are_on_record.py` now keys on full dated plan IDs (supporting `-2026-12` and preventing
pre-rule stem-reuse bypasses). Nothing here is run, and nothing in force changes.

## Why

The two audits recorded on 2 December 2026 (`RESULT-LAW-AUDIT-FINANCE-2026-11.md`, `RESULT-LAW-AUDIT-FINANCE-MORE-2026-11.md`)
measured less than their laws' names say. Their cold reviews found the defects listed as flaw M-54 in
`docs/SYSTEM_FLAWS_AUDIT.md`. This plan audits the same published laws with each defect fixed, and fixes the terms of
any filing before its data. The development panel is already used, so it is used here only to build and calibrate.
The verdicts come from data no one has scored.

## The defects, and what this plan does instead

| # | defect in the frozen code (found by) | here |
|---|---|---|
| 1 | Correlations are uncentred sums of products, standardized once over five years (both reviewers; checked in the code) | Every correlation is a Pearson correlation, centred and scaled within the sample it is computed on: each resample, each year, each block |
| 2 | Base-unit volume; coins joined across redenominations and ticker reuse (second reviewer) | Quote (USDT) volume (`close * volume` or exchange quote volume). An asset is split into separate segments whenever a missing-bar gap of $\ge 1$ day meets a price jump of $|\log(P_{\text{after}} / P_{\text{before}})| > \log 3$ (catching all 9 development-panel splits/reuses, including 3–7 day Binance redenominations missed by a `> 7`-day rule); `SKIP_FIRST` is re-applied after each split/relist, EWMA volatility filters reset across long halts, and each segment enters only if it meets the minimum-returns rule. Wrapped, pegged and staked duplicates (`WBTC`, `WBETH`, `BNSOL`, `USTC`, etc.) are excluded by a list fixed at freezing |
| 3 | Pooled `leverage` hides opposite market and per-coin effects (second reviewer) | Index leverage on the equal-weighted market return (published: below 0, Bouchaud, Matacz and Potters 2001) is the confirmatory published law. Per-coin leverage on market-demeaned returns (`r_{t,i} - mkt_t`) is reported descriptively — or, if elevated to a claim at freezing, explicitly labelled as a new crypto hypothesis (`above 0`, derived from 2021–2025 development data) rather than a published equity law |
| 4 | The tail test passes Gaussian shocks with stochastic volatility; every simulated world had power-law tails (the plan itself; second reviewer) | The simulated worlds include tails without a power law: Gaussian and Student-$t$ (8 df) shocks under log-normal stochastic volatility. "Power-law tails" survives only if the tail form test prefers the power law against the stochastic-volatility mixture at $\ge 99\%$ specificity ($\le 1\%$ false pass rate in both non-power-law worlds, matching the canonical `0.01` level), evaluated on volatility-standardized residuals rather than raw marginal returns alone |
| 5 | `asymmetry` on demeaned returns, shifting it `−0.017` toward gains (second reviewer; checked) | Computed on raw daily log returns |
| 6 | Batch 2's windows cross block edges; a naive 30-day block cannot contain 36–40 day windows (second reviewer) | Every lagged pair and rolling window lies strictly inside one block, and `block_days` is constrained to exceed every confirmatory claim's maximum span ($\text{block\_days} \ge 45$ days, or slow-horizon windows exceeding `block_days` such as 40-day `memory` and 36-day 4-week `momentum` are capped/moved to a 2-year horizon or descriptive tier — never evaluated inside a shorter block) |
| 7 | The widening factors came from worlds less dependent than the panel (both reviewers) | The worlds are matched to the development panel's cross-sectional return and volatility correlation (0.51 and 0.38) and include regime shifts between blocks. Each factor comes from at least 1,000 replicates per world, and a factor that one world alone sets is reported as such |
| 8 | `momentum` was not the published metric (both reviewers) | The published one: the liquidity-weighted return of the top minus the bottom quintile by past 1- to 4-week return, with one day skipped (Liu, Tsyvinski and Wu 2022), subject to the block-length constraint in #6 (on a 1-year window with 45-day blocks, check simulated power for 1–2w vs. 1–4w). The equal-weighted rank correlation stays as a secondary number, never a verdict |
| 9 | `flow` contaminated by the daily reversal (both reviewers) | The partial rank correlation, given the same-day return |
| 10 | `cascade` cannot tell a cascade from single-scale GARCH (second reviewer) | The claim is tested against a single-scale GARCH(1,1) world calibrated to the panel. It survives only above what that world gives |
| 11 | `tail_cubic` left out of the headline error rate (second reviewer; checked) | Every confirmatory claim, strict readings included (if kept confirmatory), is in the error rate |
| 12 | Fourteen numbers at one level (first reviewer) | A family-wise level: Holm across the confirmatory substantive claims at `0.01`, with simulated power measured at the exact chosen verdict window length before freezing (low-power slow-horizon claims such as `memory` and `tail_cubic` are pruned to descriptive on a 1-year window rather than diluting family power). Per-claim intervals are also reported |
| 13 | Filings undecidable and their terms fixed after the result (both reviewers) | Fixed at freezing using `PredictionLedger`'s exact open/closed/interval directions (`apedp_dyn/epistemic/prediction_ledger.py`) and a committed `.jsonl` path below |
| 14 | `form_tests` squares `memory` projections without checking positive slope (second reviewer) | Require positive projection (`top > 0`) on the test variogram before squaring, matching `best_shape` |
| 15 | `window_sum` `np.cumsum()` subtraction breaks exact ties across SIMD/BLAS builds (~`1.8e-6` drift on flat-price coins) (second reviewer) | Use direct rolling window summation instead of prefix-sum subtraction |
| 16 | `BETA_GRID` stretching produces intervals past `[-0.5, 2.5]` grid bounds (second reviewer) | Do not extrapolate stretched `memory` intervals past grid bounds (mark boundary-censored or keep `memory` descriptive) |
| 17 | `subgroups()` computes its size-split median before `MIN_DAYS` filtering (`238` vs. `250`) (second reviewer) | Compute subgroup split medians strictly over the entering asset universe after `MIN_DAYS` filtering |
| 18 | Exchange zero-fee promotions (e.g., Binance `BTCUSDT` Jul 2022–Mar 2023) inflate volume 4.7× (second reviewer) | Report volume-control sensitivity excluding known exchange zero-fee promotion windows |

## Data

- **Building and calibrating:** the development panel (`crypto_usdt_daily/panel_development.csv.gz` at `a598b83`,
  2021–2025), already seen.
- **Verdicts (to decide at review; the owner chooses):**
  - **(a) The held-back window, 2026-02-01 to 2026-10-31.** 273 days, never scored, and opened once. Burns the holdout
    and leaves too few blocks once `block_days` is large enough to hold multi-week windows strictly inside one block.
  - **(b) Bars from 2026-11-01 to 2027-10-31 (1 year, 365 days),** read once after the last day (nothing is burned;
    verdict in November 2027), using blocks large enough to strictly contain every confirmatory window (for example,
    `block_days = 45` for fast/medium claims up to 22–36 days, with slow-horizon `memory` lags 1–40 and
    `gaussianity_month` kept descriptive — or extended to a 2-year horizon `2026-11-01` to `2028-10-31` with
    `block_days = 60` or `90`).

  The recommendation is **(b)** (leaving `panel_holdout.csv.gz` untouched), with the exact `block_days`, minimum
  returns, and confirmatory claim subset finalized only after simulated power is measured at the chosen window length.
  If (a) is chosen, its manifest (dates and asset count) may be read before freezing; its rows may not.

## Filing terms, fixed at freezing

- **Ledger file:** `preregistration/PREDICTIONS-LAW-AUDIT-FINANCE-CORRECTED-2026-12.jsonl`, managed by
  `apedp_dyn.epistemic.prediction_ledger.PredictionLedger`.
- **Entry rules:** Written at freezing, before the verdict data exist. Each confirmatory claim records its exact
  `score` computed by this plan's frozen code on the verdict data, its `due` date (the calendar day after the verdict
  window closes), and its published set using `PredictionLedger`'s exact open/closed/interval directions:
  - open survival (`(2, 5)`, `above 0`, `below 0`): `direction="interval_strictly_within"` with `bound=[low, high]`
    (`None` for an unbounded side);
  - closed survival (`[2.72, 3.13]`, `[0.2, 0.4]`): `direction="interval_within"`;
  - refutation / failure of a published set or point claim (`{0}`, `{1}`): `direction="interval_outside"`;
  - compatibility / non-rejection: `direction="interval_overlaps"`.
- Every resolution supplies the `[low, high]` widened interval produced by the frozen code and the SHA-256 of the
  verdict panel; `PredictionLedger.verify()` recomputes `held` from the frozen bound.

## Expectations

To be written at freezing, from the development panel's numbers under the corrected code. Each will say what it
expects and how wide, before the verdict data are read.

## Open questions for the cold review (with initial review input)

1. **Split rule for ticker reuse:** A `> 7`-day gap misses 7 of the 9 actual splits in the development panel (3–7 day
   Binance redenominations). Proposed resolution (incorporated in #2): split on `gap >= 1 day` with
   `|log jump| > log 3`, use quote (USDT) volume, re-apply `SKIP_FIRST`, and freeze a duplicate-ticker exclusion list.
2. **Published set for per-coin leverage:** Single-stock literature is mixed. Proposed resolution (incorporated in #3):
   keep market-index leverage (`< 0`) as the sole published leverage law and report per-coin idiosyncratic leverage
   descriptively (or label it explicitly as a new development-derived crypto hypothesis `> 0`).
3. **Tail form-test specificity vs. stochastic-volatility mixtures:** Proposed resolution (incorporated in #4): require
   $\ge 99\%$ specificity ($\le 1\%$ false pass rate on Gaussian-SV and $t_8$-SV worlds) and evaluate on
   volatility-standardized residuals.
4. **Data `(a)` vs. `(b)` and block-size compatibility:** Proposed resolution (incorporated in Data & #6): choose
   **(b)** so `panel_holdout.csv.gz` stays untouched, and enforce `block_days > max confirmatory window` (never 30-day
   blocks with 36–40 day windows), verified by simulated power before freezing.
5. **Holm at `0.01` across ~10 claims on a 1-year window:** Likely severely underpowered (the 2-year 2024–2025 slice
   decided 0/5 Batch 1 and 0/6 Batch 2 substantive laws even without Holm). Proposed resolution (incorporated in #12):
   prune low-power slow-horizon claims (`memory`, `tail_cubic`) to descriptive on a 1-year window and verify power in
   simulation before freezing.

## Implementation status (draft; unfrozen)

The v2 engine, simulated null/signal worlds, CLI runner, and unit tests addressing all 18 defects of flaw M-54 are
implemented as new, separate modules (no frozen v1 module is touched and `panel_holdout.csv.gz` is never opened or named):

- `apedp_dyn/market/law_audit_v2.py` (`Status: experimental`): centered Pearson sufficient statistics (#1), quote-volume
  loader, corporate-action split-clean segmentation (`gap >= 1 day` & `|log jump| > log 3`), per-segment `SKIP_FIRST`,
  halt-reset causal EWMA, and frozen duplicate/pegged exclusion list (#2), market-index vs. idiosyncratic leverage
  decomposition (#3), causal volatility-standardized residual tail test vs. Exponential and Truncated Log-Normal rivals
  (#4), raw-return asymmetry (#5), strict intra-block window containment with enforced `block_days > max_confirmatory_span`
  guard (#6), LTW liquidity-weighted Q5–Q1 simple-return momentum with 1-day skip and finite-variance weekly return cap
  `HOLD_SIMPLE_RETURN_CAP = 5.0` (#8), matched-triplet partial rank correlation `flow` (#9), calibrated GARCH(1,1)
  `cascade` ceiling (#10), unified Holm FWER across confirmatory claims at canonical `DIEBOLD_MARIANO_P_VALUE_THRESHOLD`
  (`0.01`) (#11–#12), `PredictionLedger` filing/resolution helpers (#13), positive-projection `form_tests` memory guard
  (#14), direct `sliding_window_view` rolling sums (#15), `BETA_GRID` boundary clamping (#16), post-filter subgroup
  size-split medians (#17), and zero-fee promotion sensitivity (#18).
- `apedp_dyn/market/law_audit_v2_worlds.py` (`Status: audit-only`): empirically matched cross-sectional dependence
  (`common=0.63`, `common_volatility=0.65`, realizing ~0.50 pairwise return correlation and ~0.40 volatility rank
  correlation on `quiet_matched`) with cross-block Markov volatility regimes (#7), `sv_gaussian` and `sv_t8`
  non-power-law tail nulls (#4), finite-variance single-scale `garch11` / `garch11_gaussian` nulls (#10), `simpson_split`
  leverage world (#3), heterogeneous liquidity tiers (#8), corporate-action injection helper (#2), and exact 1y/2y/5y
  panel shapes.
- `scripts/run_law_audit_finance_v2.py` (`Status: experimental`): CLI supporting `calibrate` (default 1,000 replicates),
  `stretch` (with single-world outlier attribution and GARCH(1,1) cascade ceiling extraction), `power` (automatically
  loading `calibration.json` when present or via `--calibration`), `summarise` (Holm FWER accounting),
  `file-predictions`, and freeze-guarded `run` (supporting `--calibration`).
- `tests/test_market_law_audit_v2.py`: **22/22 unit and adversarial tests passing** covering all 18 defects plus
  holdout-firewall and CLI checks (`mypy` and `ruff` clean).

**Smoke calibration & specificity check (development only, 2026-12-04; does not replace full 1,000-rep calibration):**
- 40-replicate 1y calibration (`calibrate` + `stretch`, 280 panels, `resamples=1000`): all 9 confirmatory claims
  calibrate cleanly (`index_leverage=1.5`, `asymmetry=1.7`, `flow=1.7`, `cascade=1.9`, `tail_form_vs_sv=1.9`,
  `momentum=2.1`, `random=2.2`, `gaussianity=2.4`, `tail=3.1`, `conditional=3.4`; descriptive `memory=13.7`, confirming
  why `memory` stays descriptive on 1y); calibrated GARCH(1,1) `cascade` ceiling = `0.113`.
- 15-replicate specificity & Holm-power probe with full `resamples=4000` across `sv_gaussian`, `sv_t8`, `garch11`,
  `all_hold`, and `simpson_split` at `1y` and `2y`: **0/75 false survivals at `1y` and 0/75 at `2y`** (`0/30` tail
  survivals on `sv_gaussian` and `sv_t8`, `0/30` cascade survivals on `garch11`); Holm power at `1y` is high on `flow`
  (14/15) and moderate on `gaussianity` (7/15), while slow-horizon/heavy-tail claims remain low-power on 1y with
  conservative default stretches — confirming that full 1,000-replicate calibration and 1y-vs-2y power evaluation are
  required before freezing.

**Remaining prerequisites before freezing:**
1. Run full 1,000-replicate simulated calibration (`calibrate` + `stretch`) and 200-replicate simulated power
   verification (`power` + `summarise`) at the owner-chosen horizon (`1y` vs. `2y`), and record the calibrated stretch
   factors, GARCH(1,1) cascade ceiling, and development-panel expectations here.
2. Independent cold review recorded in `preregistration/REVIEW-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md` ("Before freezing").
3. Explicit owner approval to freeze (`DIGEST-LAW-AUDIT-FINANCE-CORRECTED-2026-12.json`) and commit initial prospective
   filings in `preregistration/PREDICTIONS-LAW-AUDIT-FINANCE-CORRECTED-2026-12.jsonl`.
