# Cold review 2, third pass (verbatim): Antigravity, run by the owner

Pasted by the owner on 2 December 2026 at 04:46 Berlin. Kept exactly as pasted. **Not blind:** it was written
after both reviews and the corrected draft were public on `stage` (ee6d653). Checked by the author by reading the
frozen code: items 1 (the plan's own disclosure that every simulated world has power-law tails), 3 (correlations
computed as uncentred sums of products), 5 (asymmetry computed on demeaned, standardized returns), 6 (`tail_cubic`
left out of `LAWS`) and 7 (an asset needs 250 returns after 5 skipped days). The reviewer's own computations were
not rerun by the author: the 20 Gaussian-shock worlds, the market and idiosyncratic leverage, the corporate actions,
and the numbers under items 8 and 9.

```text
  Evaluation of the replicate results reveals an unexpected anomaly where normal distribution shocks yield a zero percent rejection rate across all trials. Initial assumptions pointed
  toward standard tail estimation variance, but uniformity across twenty replicates suggests a deeper structural artifact in the shock generation logic.
  
  Gaussian shocks combined with stochastic volatility incorrectly pass power-law tail criteria due to finite-sample estimation drift. Re-evaluating asymmetry metrics shows sign
  inversion caused by whole-period mean subtraction, where negative asset drift artificially shifts return thresholds and alters the perceived distribution of extreme moves.
  
  Whole-period mean subtraction confounds structural bear drift with empirical tail asymmetry, contradicting standard definitions. Decomposing the leverage metric exposes a stark
  divergence: the market index exhibits classic negative equity leverage, whereas idiosyncratic returns show strongly positive, persistent positive leverage across all lags. Pooling
  these distinct physical mechanisms previously masked the underlying structural dynamics.
  
  Aggregating opposing leverage signs causes cancellation to a neutral verdict, invalidating pooled multi-factor models. Unadjusted token splits and ticker reuses corrupt relative
  volume metrics with artificial multi-thousand-fold spikes lasting thirty days.
  
  Delisting gaps freeze pre-gap volatility metrics over extended multi-month windows, while zero-fee exchange promotions artificially inflate daily median volumes by nearly fivefold.
  Uncentered cross-product computations severely distort yearly correlations and artificially widen bootstrap intervals. Tail exponent audits rely on downward-biased estimator means,
  transforming expected false-failure rates into false rejections while enforcing unworkable prediction-ledger requirements.
  
  Data limitations restrict panel construction to windows terminating after mid-July 2027 to avoid NaN values, making multi-year block stretch factors impossible to calibrate
  concurrently. Frozen audit scripts enforce strict panel hash matching, forcing direct invocation of audit functions alongside manual fixes to panel-building scripts and asset
  exclusion rules by December 8. Bootstrap implementations rely on unwidened confidence intervals across insufficient blocks, while order-flow persistence diagnostics demand rigorous
  order-imbalance autocorrelation verification absent of contemporaneous return reversals.
  No — pushing past the first pass turns up nine deeper, higher-impact defects across the estimators, the simulated worlds, the data pipeline, and the prediction-ledger mandate,    
  each verified directly on a598b83:crypto_usdt_daily/panel_development.csv.gz (holdout untouched) and the frozen code:                                                              
  ──────
  1. Batch 1's flagship survival (tail + forms["tail"]) has a 100% false-survival rate (20/20) on pure Gaussian shocks + log-normal stochastic volatility (zero power-law tail)
                                                                                                                                                                                     
  • Batch 1 never tested a non-power-law stochastic-volatility world (PREREG-LAW-AUDIT-FINANCE-2026-11.md line 190 admits "Every world has power-law tails"), even though Batch 2
  built normal_shocks (tail = inf, Gaussian shocks × log-normal stochastic volatility — finite moments of every order, not a power law).                                             
  • Running lw.World("normal_shocks", tail=float("inf")) on the exact real panel presence mask through Batch 1's frozen la.audit() and la.form_tests() over 20 replicates:
      • tail estimate: mean 2.885 (range 2.766..2.994) — virtually identical to the real panel's 2.681.                                                                              
      • tail (2, 5) verdict: survives in 20/20 replicates (100%), not_rejected 0/20, fails 0/20.        
      • forms["tail"] (power law vs. exponential): published_form (power law) in 4/20, not_decided 16/20, rival_form 0/20.
  • Consequence: Batch 1's headline tail survival (2.681, survives, forms["tail"] = published_form) does not establish power-law tails or infinite higher moments. An exponential
  tail is a straw-man rival; a log-normal scale mixture of pure Gaussians passes tail 100% of the time and beats exponential 20% of the time (never losing).                      
  ──────
  2. leverage = +0.005 (not_rejected) is a textbook Simpson/aggregation cancellation hiding two massive, opposite, statistically sharp effects
  
  • Bouchaud, Matacz & Potters (2001) — the paper Batch 1 cites — specifically distinguishes market-index leverage from individual-asset leverage. Batch 1 pools all 488 individual
  coins without decomposing market vs. idiosyncratic returns.
  • Feeding the equal-weight market index and the market-demeaned idiosyncratic returns (r_{t,i} - mkt_t) directly into the frozen la.audit() on panel_development.csv.gz:
      • Equal-weight market index: −0.0294 ([-0.0985, +0.0378]), lags 1–4 = [−0.0928, −0.0644, −0.0428, −0.0142] — classic equity-index-style negative leverage (also BTC −0.0170,
      lags 1–3 [−0.041, −0.048, −0.030]; ETH −0.0182, lags 1–4 [−0.049, −0.051, −0.028, −0.043]).                                                                                  
      • Idiosyncratic altcoin returns (r_{t,i} − mkt_t): +0.0398, widened 99% CI [+0.0315, +0.0495] → FAILS overwhelmingly, lags 1–10 = [+0.1077, +0.0605, +0.0478, +0.0382, +0.0332,
      +0.0263, +0.0259, +0.0221, +0.0168, +0.0191] (positive at every single lag; e.g. DOGE +0.0476, XRP +0.0223, BNB +0.0213).
  • Consequence: Market-wide crash leverage (−0.029, lag-1 −0.093) and idiosyncratic altcoin pump-volatility (+0.040, [+0.031, +0.050], lag-1 +0.108) annihilate each other to +0.005
  when pooled. Neither the verdict (not_rejected) nor the author's expectation (+0.005, "held in sign only") reflects what is actually happening in the data — and law_audit_worlds. 
  py modeled leverage exclusively on the common factor, missing the real data's sign split completely.                                                                               
  ──────
  3. Uncentered E[xy] bug corrupts results.json's yearly correlations by up to 2.6× (and distorts bootstrap widths)
                                                                                                                                                                                     
  • Both apedp_dyn/market/law_audit.py:478-500 and apedp_dyn/market/law_audit_more.py:400-428 standardize x and y once over the 5-year panel, then compute every block, yearly, and  
  bootstrap "correlation" as uncentered 1/N ∑ xₜyₜ₊ₖ without re-centering or re-scaling.
  • Whenever a year's mean volatility sits away from the 5-year mean (2021: μ_{vol} = +0.336, μ_{fine} = +0.65; 2023: μ_{vol} = -0.236, μ_{fine} = -0.43), 1/N ∑ xₜyₜ₊ₖ = Cov(x, y) +
  μₓμ_y adds a spurious squared level shift straight into the reported correlation:
      • 2021 independent: reported +0.2247 vs. true Pearson +0.1082 (+108% inflation).
      • 2021 coarse_to_fine: reported +0.3895 (+0.3976 across all 2021 pairs) vs. true Pearson +0.2016 (~2× inflation).
      • 2021 fine_to_coarse: reported +0.3229 vs. true Pearson +0.1254 (2.6× inflation).
      • 2023 fine_to_coarse: reported +0.2062 vs. true Pearson +0.1120 (1.8× inflation, because (-0.24)(-0.43) = +0.10).
      • 2023 independent: reported +0.2108 vs. true Pearson +0.1704 (+24% inflation).
  • In the bootstrap, uncentered E[xy] inflates the unwidened 99% interval width of independent by ~10% (0.1100 vs. true Pearson 0.1002), and explains why flow_same_day needed an   
  absurd stretch_needed = 4.17 in Batch 2's calibration.json (quiet_beta_0.2, unwidened coverage 55%).
  ──────
  4. build_point_in_time_crypto_panel.py stitches different coins and unadjusted 1:1000 token splits into single columns — corrupting relative_volume, LUNA, and EWMA filtering      
  
  Inspecting all 13 interior missing-bar gaps (561 missing days) among the 488 entering assets reveals severe corporate-action corruption:
  
   Asset              │                      Gap │ Log price jump across gap │ Corporate action stitched into one     │ relative_volume artifact in first 10d after reopen
                      │                          │                           │ column                                 │
  ────────────────────┼──────────────────────────┼───────────────────────────┼────────────────────────────────────────┼──────────────────────────────────────────────────────────────
   LUNA               │ 17d (2022-05-13 → 05-31) │        +12.086 (177,000×) │ Two different assets: delisted Terra   │ SKIP_FIRST=5 never re-applied to Terra 2.0; LUNC's -8.12
                      │                          │                           │ Classic (LUNC) stitched onto brand-new │ crash inflates std=0.2219, crushing all Terra 2.0 g by ~3–4×
                      │                          │                           │ Terra 2.0 (LUNA)                       │
   SUN                │  3d (2021-06-14 → 06-18) │                    −6.727 │ 1:1000 redenomination split            │ +8.26 log-vol spike ([+8.26, +7.05, +6.29, +6.08, +5.70])
   QUICK              │  3d (2023-07-17 → 07-21) │                    −7.126 │ 1:1000 redenomination split            │ +8.01 log-vol spike ([+8.01, +6.54, +6.59, +6.28, +5.01])
   BNX                │  5d (2023-02-16 → 02-22) │                    −4.707 │ 1:100 redenomination split             │ +7.12 log-vol spike ([+6.70, +5.90, +7.12, +6.57, +5.32])
   COCOS              │  3d (2021-01-19 → 01-23) │                    +7.167 │ 1000:1 reverse split                   │ −5.14 log-vol drop ([None, −4.57, −5.14, −4.86, −5.06])
   DREP               │  3d (2021-03-29 → 04-02) │                    +4.678 │ 100:1 reverse split                    │ −4.18 log-vol drop ([−2.39, −3.68, −4.18, −3.78, −3.70])
   VIDT, STRAX, BTCST │                     3–8d │            −2.05 to −2.97 │ 1:10 swaps/splits                      │ Same base-volume discontinuity
   FTT, CVC           │               310d, 153d │              −0.27, −0.09 │ Delisting & re-listing                 │ volatility_estimate() decays total & weight equally across
                      │                          │                           │                                        │ the gap, freezing pre-delisting volatility and collapsing
                      │                          │                           │                                        │ weight to 2.15e-5 on reopen!
  
  • Why relative_volume broke: panel.volume stores base-token unit count (record[5] in Binance klines), NOT USDT quote volume. Every 1:1000 split multiplies base-token count by 1,  
  000×, creating a ±4 to ±8 log-unit (50×–3,800×) fake relative_volume spike for 30 consecutive days against pre-split bars.
  • Zero-fee BTCUSDT wash trading: Binance waived spot fees on BTCUSDT from 2022-07-08 to 2023-03-22. In panel_development.csv.gz, median daily BTC volume jumped 4.7× (50,941 → 239,
  745 BTC/day) and collapsed 7× (→ 34,071 BTC/day) when fees returned — distorting BTC volume/imbalance ranks and dollar-volume medians across 2022–2023.
  • Manifest vs. real panel gaps: panel_shape.json / lw.presence(first_bar, last_bar) filled all 561 interior gap days as continuous bars (606,434 vs. actual 605,873), so the       
  calibration worlds never contained interior delisting/split gaps.
  ──────
  5. Whole-period mean subtraction flips the sign of asymmetry (from +0.005 on raw returns to −0.012 on g)
  
  • Batch 2 defines asymmetry as "of each asset's largest 5 % of daily moves, the share that are losses, minus one half", but computes the 95% tail and sign from whole-period       
  demeaned g = (r − mean(r)) / std (law_audit_more.py line 356) rather than raw daily log returns r.
  • Because the typical altcoin in 2021–2025 had negative drift (mean(r) < 0), subtracting a negative mean shifts every return upward — pushing marginally large losses below the 95%
  threshold of |g| and pushing marginally large gains above it:
      • On raw daily log returns r: asymmetry = +0.00506 (50.51% of largest 5% moves are losses — positive, matching Cont's sign!).
      • On demeaned g (frozen audit): asymmetry = −0.01169 (48.83% losses — negative, a 0.0168 downward bias!).
  • The verdict remains not_rejected either way (CI ≈ ±0.10), but the estimator structurally confounds long-run bear-market drift with tail gain/loss asymmetry.
  ──────
  6. tail_cubic ([2.72, 3.13]) is never validated as true in any stochastic-volatility world — and the plan quietly redefined "truth" around its own estimator bias
  
  • Look at Batch 1's 18-world power table (PREREG-LAW-AUDIT-FINANCE-2026-11.md lines 146–163):
      • In all_hold (true shock exponent α = 3.0, dead center of [2.72, 3.13]): the 5% Hill estimator reads 2.32 and fails tail_cubic in 35/150 panels (23.3%).
      • Even in tail_4 (true α = 4.0) and tail_6 (true α = 6.0 — double the inverse cubic exponent!), 5% Hill reads 2.53 and 2.68 — still below 2.72!
  • Thus tail_cubic is marked holds = True in only 1 of 18 worlds (constant_volatility, zero volatility clustering), and 0 of 17 stochastic-volatility worlds. By defining holds()   
  against the biased 5% Hill mean (2.32) instead of the true tail exponent (3.0), run_law_audit_finance.py reclassified a 23% false rejection of a true α = 3 process as a "correct  
  failure" — and also excluded tail_cubic from LAWS (run_law_audit_finance.py line 249) when computing the headline "10 of 2,700 panels (0.4 %) failed a true law" error rate        
  (despite line 226 stating "The strict reading 1′ is treated as a law of its own").
  ──────
  7. The 2026-11-01+ prediction-ledger mandate is operationally under-specified and incompatible with the frozen code on sub-year horizons
  
  Both plans require filing dated claims in prediction_ledger.py within 7 days "about the same number, by the same frozen code, on bars from 2026-11-01 on, with the bound and the   
  due date fixed at filing." Look at three concrete collisions:
  
  1. Hard minimum horizon of 256 calendar days: law_audit.py enforces MIN_DAYS = 250 + SKIP_FIRST = 5 + 1 initial close = 256 calendar days before even a single asset can enter     
  prepare(). Any due date earlier than ~2027-07-15 returns 0 assets and NaN for every metric.
  2. Uncalibrated block count on 1-year horizons: Even a full year (2026-11-01 to 2027-10-31, 365 days) produces only 4 blocks (BLOCK_DAYS = 90, 35 distinct bootstrap multisets),   
  where the 20-block STRETCH factors are completely uncalibrated — whereas matching the 20-block calibration requires waiting until November 2031.
  3. Runner SHA-256 lock + scalar bound vs. 3-way verdict: The frozen runners (run_law_audit_finance.py, run_law_audit_finance_more.py) reject any file whose SHA-256 differs from   
  panel_development.csv.gz (96b5ee0b...), and prediction_ledger.py scores a scalar number against a fixed at_least / at_most bound (not a 3-way interval verdict). Before 8 December,
  each filing must pin: (a) calling la.audit()/lm.audit() directly (or a named scoring wrapper) rather than run_once, (b) the exact panel-build rules 
  (build_point_in_time_crypto_panel.py commit + exclusion list), (c) a due date ≥ 2027-07-15 (or 1 year: 2027-11-01), and (d) whether the scalar bound is on the point estimate or an
  interval endpoint.
  ──────
  8. form_tests technical weaknesses (law_audit.py lines 575–618) 
  
  • 8-block unwidened 99% bootstrap: test = 2024-01-01..2025-12-31 (731 days) yields only 8 blocks (last block 101 days), resampled at the 99% level with no STRETCH widening.
  • Missing sign check in forms["memory"] (line 608): ((centred @ powers[i_power]) ** 2 - (centred @ exponentials[i_exponential]) ** 2) / total squares the inner products without 
  verifying positivity (unlike best_shape line 405). On the real panel 0/4000 bootstrap draws were negative, so it did not trigger here, but it is a latent bug in the frozen
  estimator.
  • Mismatched fit/test universes: prepare(fit) keeps 358 assets (2021–2023) while prepare(test) keeps 426 assets (2024–2025), re-estimating each coin's 95% tail threshold inside   
  test.
  ──────
  9. Two sharp diagnostic checks that strengthen (or clarify) the real-data picture 
  
  For fairness, two hypotheses I tested empirically came back clean / informative: 
  
  • conditional (+0.0093, not_rejected) is NOT an artifact of using a 20-day geometric EWMA: testing standard RiskMetrics EWMA variance (λ = 0.94, half-life ~11d) gave +0.00929, λ =
  0.90 gave +0.00867, λ = 0.966 gave +0.00910, and geometric EWMA half-lives of 2d / 5d / 10d / 20d / 40d gave −0.0059 / +0.0058 / +0.0086 / +0.0093 / +0.0087. The 20-day geometric 
  filter is actually near-optimal; conditional genuinely faded in 2024–2025 (−0.0002, +0.0029) compared to 2021 (+0.0299). 
  • Day-of-week volatility effect & median-tie correction in large_moves() are negligible: Even though Saturday (median |g| = 0.349) and Sunday (0.412) are ~30% quieter than Monday 
  (0.517) and Wednesday (0.504), gaussianity with groups=1 (+0.00525) barely differs from groups=7 (+0.00459), and the full-panel median-tie deviation is < 1e-6.
  • flow vs. Chordia & Subrahmanyam (2004) mechanism: Order-flow imbalance actually is positively autocorrelated on Binance (lag-1 = +0.134, BTC = +0.241, ETH = +0.156, persisting
  to lag-7 = +0.090), yet raw flow is negative (−0.015) because 1-day return reversal (return_next_day = −0.050) overwhelms it, leaving flow_partial = +0.0022 ([-0.009, +0.013])
  consistent with zero.
  • Unclipped random (Lo–MacKinlay variance ratio): Computing VR without 5-sd clipping gives 0.935 on standardized g (direct Var(5d)/(5*Var(1d)) = 0.924) vs. 0.972 on unstandardized
  r_raw (where high-volatility coins dominate the pooled autocovariance; direct ratio 0.925) — confirming random's not_rejected verdict is not a winsorization artifact. ```
