# Cold review 2 (verbatim): Antigravity, run by the owner

Pasted by the owner on 1 December 2026 at 23:12 Berlin. Kept exactly as pasted, inside a text block so that its
layout survives. Its reviewer line says "Antigravity (second independent reviewer)" and names no model. It mentions
a local stage commit `a7d202e7`, which does not exist in this repository; its checks are against `2fb2a97` and
`a598b83`.

```text
  The protected test file remains entirely untouched, and repository integrity is verified through clean status checks without any file modifications. Preparing a comprehensive,
  self-contained analytical review based strictly on the uncompromised read operations.

  Here is my independent two-part cold review of PREREG-LAW-AUDIT-FINANCE-2026-11 and PREREG-LAW-AUDIT-FINANCE-MORE-2026-11 (drafted in                                              
  preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11/DRAFT.md), performed cold without inspecting any private review files and without opening panel_holdout.csv.gz. No repository     
  files were modified.                                                                                                                                                               
  ──────                                                                                                                                                                             
   Part 1 — 10-Point Cold Review ("Before the result")                                                                                                                               
                                                                                                                                                                                     
  • Reviewer: Antigravity (second independent reviewer)                                                                                                                              
  • Not an author of the plan: yes                                                                                                                                                   
  • Scope: preregistration/PREREG-LAW-AUDIT-FINANCE-2026-11.md, preregistration/PREREG-LAW-AUDIT-FINANCE-MORE-2026-11.md, preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11/DRAFT.md, 
  both results.json files (Batch 1, Batch 2), both digest manifests, both runners and modules, workflow .github/workflows/law-audit-finance.yml, commit 2fb2a97, public GitHub       
  Actions metadata for run 46549588581, and full local recomputation on a598b83:crypto_usdt_daily/panel_development.csv.gz.                                                          
                                                                                                                                                                                     
  Checklist verification                                                                                                                                                             
                                                                                                                                                                                     
  1. Frozen files — PASS.                                                                                                                                                            
      • At both 2fb2a9722ace603afb42f2111b46a27db4465305 (the run commit) and local stage (a7d202e7), all 6 files in preregistration/DIGEST-LAW-AUDIT-FINANCE.json and all 9 files in
      preregistration/DIGEST-LAW-AUDIT-FINANCE-MORE.json match their recorded SHA-256 digests and the "frozen" blocks in both results.json files bit-for-bit.                        
      • All 96 tests in tests/test_market_law_audit.py, tests/test_market_law_audit_more.py, and tests/test_cold_reviews_are_on_record.py pass locally.                              
  2. Data & holdout firewall — PASS (with scope note on Actions log auth).                                                                                                           
      • git show a598b83c851670bc7f95a29459631fca3b91936e:crypto_usdt_daily/panel_development.csv.gz hashes to 96b5ee0b88c4dd5c004565f2582c8683b440513ad5dc9f8d511a0fb49fa4644e,     
      matching both plans and manifest.json.                                                                                                                                         
      • At 2fb2a97, .github/workflows/law-audit-finance.yml is byte-identical to HEAD, fetches only crypto_usdt_daily/panel_development.csv.gz at PANEL_COMMIT:                      
      a598b83c851670bc7f95a29459631fca3b91936e, and contains zero references to panel_holdout. Neither runner nor library references panel_holdout.                                  
      • GitHub Actions API (runs/46549588581/jobs) confirms job run (id=142310781648, 01:02:09–01:03:26 UTC) ran the exact preregistered step sequence (Fetch the development panel..
      ., Batch 1 run/upload/print, Batch 2 run/upload/print), all success.                                                                                                           
      • Verification boundary: Downloading raw Actions step logs requires GitHub authentication, so I could not inspect the printed stdout text of run 46549588581 directly;         
      verification of the run's outputs rests on full independent local re-execution below.                                                                                          
  3. Raw outputs — PASS by independent recomputation (plus cross-machine float-drift finding).                                                                                       
      • Committed SHA-256 digests match DRAFT.md's prefixes:                                                                                                                         
          • Batch 1: 6368e00bd30e6fcd96a48f1e7308a8db3e322e34b7151ef45d7e172f32502abb                                                                                                
          • Batch 2: 138bc78dbd3398a0a0ea3eb3927a8ab824ee73d9354e16c63cc341566f460427                                                                                                
      • Re-running both frozen runners locally (scripts/run_law_audit_finance.py run and scripts/run_law_audit_finance_more.py run) against a598b83:panel_development.csv.gz         
      reproduces every asset count, verdict, form decision, and estimate:                                                                                                            
          • Batch 1: 0 non-float diffs; max_abs_float_diff = 1.33e-15 (pure IEEE-754 BLAS ordering).                                                                                 
          • Batch 2: 0 non-float diffs; max_abs_float_diff = 1.82e-06 (fine_to_coarse.yearly[1], coarse_to_fine.yearly[1] = 1.04e-6, cascade.yearly[1] = 7.83e-7).                   
          • Finding (non-blocking, root-caused): Batch 2 is not bit-for-bit reproducible across BLAS/SIMD builds because lm.window_sum() subtracts running np.cumsum() totals (~1e-14
          drift), which shatters exact floating-point ties on zero-return stretches (e.g., tick-quantized BTTC has 22.57% zero returns; at day 974 its 7-day window_sum(g, 7) differs
          by 7e-15 vs direct summation, shifting its standardized rankdata() rank by 0.244 sd!). No verdict or 3-decimal figure is affected.                                         
                                                                                                                                                                                     
  4. Denominators, inclusion rules, resampling & widening — PASS (plus two minor notes).                                                                                             
      • Independently verified on panel_development.csv.gz: 1,826 consecutive calendar days (2021-01-01..2025-12-31), 692 asset columns in the file (133 are all-NaN 2026-only       
      listings), 559 assets with >=1 bar in 2021–2025 (605,873 finite close bars vs 606,434 span-days from manifest.json's first_bar/last_bar due to 561 interior missing-bar gaps), 
      and 488 assets / 593,331 asset-days entering after dropping the first 5 returns and requiring >=250 returns. Matches both results.json files and DRAFT.md.                     
      • Resampling (block_days=90, 20 blocks with block 19 merged to 116 days since 26 < 45, resamples=4000, seed=20261120, level=0.01) and every STRETCH factor match both plans,   
      calibration.json, and results.json.                                                                                                                                            
      • Minor finding (non-primary subgroups): In scripts/run_law_audit_finance.py (line 332) and scripts/run_law_audit_finance_more.py (line 261), subgroups() computes np.         
      nanmedian(value) across all 559 assets with a bar (including the 71 short assets with <250 returns, whose median dollar volume is $3.48M vs $2.86M for the 488 entering assets),
      producing an asymmetric larger_half (238) vs smaller_half (250) split instead of 244 / 244.                                                                                    
  5. Every number in DRAFT.md vs results.json — FINDINGS (4 double-rounding errors in DRAFT.md + 1 factual error in CHANGELOG.md).                                                   
      • Finding 5a — Double-rounding in DRAFT.md (must fix before writing RESULT- files): Three interval endpoints were rounded from the runners' 4-decimal stdout rather than raw   
      results.json, flipping the 3rd decimal place by 0.001:                                                                                                                         
          • Batch 1 tail low: raw 2.1714874738510552 → should be 2.171, not 2.172 (stdout printed +2.1715).                                                                          
          • Batch 1 tail_cubic low: raw 2.1714874738510552 → should be 2.171, not 2.172.                                                                                             
          • Batch 1 random high: raw 1.0354585703255363 → should be 1.035, not 1.036 (stdout printed +1.0355).                                                                       
          • Batch 2 flow high: raw 0.002497640598683114 → should be +0.002, not +0.003 (stdout printed +0.0025).                                                                     
      • All other estimates, intervals, published sets, form tests (tail: +0.07156 [+0.03850, +0.10502] published_form; memory: +0.03679 [-0.00215, +0.05501] not_decided), and      
      flow_same_day (0.34073 → 0.341) match results.json.                                                                                                                            
      • Finding 5b — Factual error in CHANGELOG.md:263-264 (and commit 5ff015e6 message) (must fix): CHANGELOG.md states "power-law tails (index 2.68), time-scale asymmetry and     
      conditional heavy tails survive". That is false: conditional (law 8, conditional heavy tails) is not_rejected (+0.009, [-0.002, +0.027]). What survived was still_heavy (law 8′,
      the residual heavy-tail machinery check). DRAFT.md gets this right, but CHANGELOG.md must be corrected.                                                                        
  6. Controls and machinery checks first — PASS.                                                                                                                                     
      • Batch 1: independent = +0.156 [+0.095, +0.237] → fails; volume = +0.346 [+0.308, +0.383] → survives. Verdicts are validly issued.                                            
      • Batch 2: still_heavy = +0.036 [+0.024, +0.048] → survives; flow_same_day = 0.341 (unwidened 99% [0.310, 0.370], >= 0.1). Verdicts on all Batch 2 claims including flow are   
      validly issued.                                                                                                                                                                
  7. Verdict rule — PASS (minor boundary note).                                                                                                                                      
      • Recomputing la.stretched() and la.verdict() from raw results.json percentiles reproduces every single interval and verdict across all 14 claims identically.                 
      • Minor code-vs-prose note: la.verdict() uses closed inequalities low >= p_low and high <= p_high for SURVIVES even for open sets (2, 5), below 0, and above 0. No observed    
      interval touches a boundary, so zero verdicts are affected.                                                                                                                    
  8. Expectation scoring — FINDING on Batch 1 Expectation 5 (leverage).                                                                                                              
      • Batch 1 Expectation 5 (leverage): Plan states: "leverage: positive, the opposite sign to the law. On this market large gains are expected to be followed by at least as much 
      volatility as large losses." Unlike Expectation 3 (which explicitly disclaimed predicting interval exclusion), Expectation 5 made no such carve-out. Observed: +0.0048, CI [-0.
      0284, +0.0350] (negative in 2022 at -0.022 and in stopped_trading at -0.004). Scoring this "held in sign only" (and rolling it into "6 of 7 held" in CHANGELOG.md) over-credits
      an estimate statistically indistinguishable from zero. In the final RESULT- file, score it neutrally as "point estimate positive (+0.005), interval straddles zero (not        
      established)" and report the hit count explicitly as 5 held, 1 point-estimate sign only (CI spans zero), 1 missed.                                                             
      • Batch 1 Expectations 1–4, 6–7 & Batch 2 Expectations 1–7: All match the plans' wording faithfully (including Batch 1 #2 missed at 2.681 > 2.6 while < 2.72, and all four     
      Batch 2 missed calls: gaussianity, conditional, cascade, flow).                                                                                                                
  9. Consequences ("What follows") — FINDING (cross-batch conflation in DRAFT.md).                                                                                                   
      • Finding 9a (must fix): DRAFT.md lines 78–79 state for momentum (a Batch 2 claim): "It becomes the starting point of a search for what holds instead, under its own           
      preregistration." That requirement is in Batch 1 (PREREG-LAW-AUDIT-FINANCE-2026-11.md lines 220–221, where no law failed), not in Batch 2 (PREREG-LAW-AUDIT-FINANCE-MORE-2026- 
      11.md lines 240–243, which requires only recording the failure and filing a dated prediction-ledger claim within 7 days). Merging both plans' consequences into one section    
      falsely ported Batch 1's search mandate onto Batch 2's only failure. Split "What follows" by batch in the RESULT- files, and treat any follow-up search on momentum as an      
      explicit owner decision rather than a Batch 2 mandate.                                                                                                                         
      • Minor date note: Both plans say "Within seven days" of recording; "by 8 December 2026 at the latest" counts 7 days from the 1 December run date, which is strictly tighter   
      (acceptable, just note it is stricter than required if recorded after 1 December).                                                                                             
      • All other consequences (dated prediction-ledger filings for momentum, tail, cascade, still_heavy, volume on 2026-11-01+ bars; no claim filed for not_rejected; nothing sent  
      to the promotion referee; no discovery default changed) match both plans.                                                                                                      
  10. Nothing else ran — PASS.                                                                                                                                                       
      • Verified via git ls-remote origin and GitHub Actions API across all workflows: law-audit-finance.yml has exactly 3 runs (smoke-1 44810346728 Nov 20, smoke-2 44852832692 Nov 
      21, run-1 46549588581 Dec 1 00:58:39 UTC); law-audit-finance-run-1 is the sole law-audit-finance-run-* branch; no other finance/market workflow ran between freezing and commit
      5ff015e6; no frozen file changed after the push.                                                                                                                               
                                                                                                                                                                                     
  ──────                                                                                                                                                                             
   Part 2 — Adversarial Critique                                                                                                                                                     
                                                                                                                                                                                     
  Everything below was measured directly against a598b83:crypto_usdt_daily/panel_development.csv.gz (never touching panel_holdout.csv.gz) and the frozen audit/simulation code. None 
  of these invalidate the mechanical execution of the preregistered runs, but they severely constrain what scientific conclusions may honestly be drawn from the results and what    
  should be filed in the prediction ledger.                                                                                                                                          
                                                                                                                                                                                     
  1. The flagship failure (momentum: −0.050, fails) does NOT refute Liu, Tsyvinski & Wu (2022) — on this exact panel, LTW's actual published metric is strongly POSITIVE             
                                                                                                                                                                                     
  momentum is the sole law that failed across both batches, and DRAFT.md summarizes it as "the sign is reversed, with past winners earning less in the following week." Direct       
  diagnostics on panel_development.csv.gz show that this reversal is an artifact of four compounding operationalization choices that diverge sharply from Liu, Tsyvinski & Wu (2022):
                                                                                                                                                                                     
  1. Equal-weighted small-cap dominance vs. liquid/large-cap universe. Batch 2's plan itself notes (lines 47–48) "the positive findings concentrated in the largest coins, which is  
  what this panel holds." In reality, the panel contains 488 coins — ~388 mid/small-cap altcoins and 123 delisted coins — and law_audit_more.py computes an unweighted cross-        
  sectional Spearman correlation across all of them. Running the exact same frozen rank-correlation formula on point-in-time (trailing 30-day dollar-volume) top-N slices flips the  
  result completely:                                                                                                                                                                 
      • PIT Top-30: +0.0106 (skip=0d, wid [-0.0317, +0.0544]), +0.0123 (skip=1d, wid [-0.0276, +0.0536]) — positive (not_rejected).                                                  
      • PIT Top-50: −0.0051 (skip=0d) / −0.0026 (skip=1d) — essentially zero (not_rejected).                                                                                         
      • PIT Top-100: −0.0223 (skip=0d, wid [-0.0571, +0.0181]) / −0.0171 (skip=1d) — not_rejected.                                                                                   
      • PIT Top-200: −0.0478 (fails); audit's own larger_half (238 coins) is not_rejected (−0.026, [-0.059, +0.010]), while smaller_half (250 coins) is −0.071 (fails) and           
      stopped_trading (123 coins) is −0.065 (fails).                                                                                                                                 
  2. Liu, Tsyvinski & Wu's actual published portfolio metric (value-/volume-weighted Q5 − Q1 simple return) is POSITIVE on every lookback and every start offset. Computing non-     
  overlapping weekly top-quintile minus bottom-quintile 7-day returns (255 weeks, averaged across all 7 calendar-day start offsets, weighted by trailing 30-day USD volume as a      
  liquidity/size proxy):                                                                                                                                                             
      • k = 1w: VolW_sim = +0.86%/wk (range across 7 offsets: +0.41% to +1.21%; offset-0 t = +1.70), VolW_log = +0.64%/wk.                                                           
      • k = 2w: VolW_sim = +1.23%/wk (range +1.02% to +1.51%; offset-0 +1.43%/wk, t = +3.05), VolW_log = +1.01%/wk.                                                                  
      • k = 3w: VolW_sim = +1.03%/wk (range +0.75% to +1.24%; offset-0 +1.24%/wk, t = +2.68), VolW_log = +0.78%/wk.                                                                  
      • k = 4w: VolW_sim = +0.70%/wk (range +0.48% to +0.89%; offset-0 +0.89%/wk, t = +2.03), VolW_log = +0.62%/wk.                                                                  
      • With a 1-day skip, VolW_sim stays +0.67% to +1.15%/wk across all 4 lookbacks, and even equal-weighted simple-return Q5 − Q1 (EW_sim, skip=1d) is +0.07% (1w) to −0.12% (2w) —
      near zero!                                                                                                                                                                     
      • Why the sign inversion between VolW_sim (+1.2%/wk) and Spearman log-return correlation (−0.050)? Two mathematical mechanisms work together: (i) positive skewness (right-tail
      winners continue strongly while median altcoins mean-revert, and Spearman ranking discards tail magnitude), and (ii) Jensen's inequality / volatility drag (E[\log(1+R)]       
      \approx E[R] - \frac{1}{2}\sigma^2): notice EW_sim is −0.10% to −0.25%/wk while EW_log is −0.52% to −0.69%/wk — a ~0.45%/wk penalty solely from ranking log returns! Because   
      past big movers experience elevated next-week volatility (by Batch 2's own cascade = +0.105), volatility drag systematically lowers their log returns relative to simple       
      returns.                                                                                                                                                                       
  3. Shared noisy endpoint (close[t-1]) with zero skip day. past = log(close[t-1]/close[t-1-7k]) and ahead = log(close[t+6]/close[t-1]) share log(close[t-1]) with opposite signs.   
  Skipping 1 day cuts momentum by 31% (−0.0495 → −0.0343, wid [-0.0611, -0.0064]); skipping 2 days cuts it by 45% (−0.0272); skipping 7 days yields −0.0154 (not_rejected, [-0.0355, 
  +0.0056]).                                                                                                                                                                         
  4. The reversal regime already collapsed in 2025 — a major hazard for the 2026-11-01+ prediction-ledger filing. Yearly momentum decayed monotonically: −0.085 (2021) → −0.059      
  (2022) → −0.065 (2023) → −0.051 (2024) → −0.006 (2025) (momentum_2 = +0.0001 in 2025), matching return_next_day collapsing from −0.095 (2021) to −0.004/−0.019 (2024–2025).        
  test_period (2024–2025) is already not_rejected (−0.027, [-0.088, +0.030]). Filing an aggressive negative bound on 2026-11-01+ risks betting on a 2021–2023 micro-cap              
  microstructure regime that may already have vanished.                                                                                                                              
                                                                                                                                                                                     
  Takeaway: The RESULT- record must state plainly that equal-weighted log-return rank correlation across all 488 spot pairs fails (reverses), NOT that "past winners earn less" in   
  the sense of Liu, Tsyvinski & Wu (2022) — on this same panel, liquidity-weighted Q5 − Q1 simple returns are strongly positive.                                                     
  ──────                                                                                                                                                                             
  2. cascade (+0.105, survives) fails to identify a multi-scale cascade: plain single-scale GARCH(1,1) gets SURVIVES in 4 of 5 panels                                                
                                                                                                                                                                                     
  • The audit's null calibration worlds (apedp_dyn/market/law_audit_worlds.py) generate log-volatility as an exogenous, time-reversible stationary Gaussian process, so cascade ≈ 0  
  (−0.0017) whenever the bespoke cascade dial is off.                                                                                                                                
  • Live counterexample: Simulating a plain single-scale GARCH(1,1) process (\sigma^2_{t+1} = 0.03 + 0.14 r_t^2 + 0.83 \sigma_t^2, common + idiosyncratic t_3 shocks, zero multi-    
  scale cascade mechanism — literally the single-horizon baseline Müller et al. 1997 contrasted against!) on the real panel's presence mask and passing it through the frozen lm.    
  audit() gives:                                                                                                                                                                     
      • Rep 0: +0.0208 [-0.0077, +0.0446] → not_rejected                                                                                                                             
      • Rep 1: +0.0277 [+0.0019, +0.0495] → survives                                                                                                                                 
      • Rep 2: +0.0278 [+0.0042, +0.0522] → survives                                                                                                                                 
      • Rep 3: +0.0334 [+0.0001, +0.0576] → survives                                                                                                                                 
      • Rep 4: +0.0345 [+0.0046, +0.0733] → survives                                                                                                                                 
  • Why? Because coarse (|sum(g)|) is a high-noise, shock-sensitive 1-df variable whereas fine (sum(|g|)) is a lower-noise 7-day average of latent volatility. Any causal shock-to-  
  volatility feedback (|r_t| → \sigma_{t+k}) automatically makes corr(coarse_t, fine_{t+7}) > corr(fine_t, coarse_{t+7}) even on a single daily timescale!                           
  • Credit where due: on the real panel, cascade = +0.105 is ~3.5× larger than plain GARCH(1,1)'s +0.028, persists across lags 8–28 days (+0.087 at 8d, +0.041 at 28d), holds within 
  every single year when ranked per year (+0.107, +0.144, +0.152, +0.091, +0.082), and survives dropping the first 60 trading days (+0.107) and dropping block-straddling windows (+ 
  0.103, [+0.033, +0.182]). So real crypto genuinely exhibits strong time-irreversible volatility asymmetry — but the audit's test against > 0 cannot distinguish multi-scale cascade
  from single-scale GARCH(1,1) feedback (and in test_period 2024–2025, cascade is not_rejected: +0.086, [-0.012, +0.199]).                                                           
  ──────                                                                                                                                                                             
  3. Simulated calibration worlds understate real dependence by ~1.6×, ignore regime non-stationarity, omit block-edge protection in Batch 2, and estimate STRETCH noisily           
                                                                                                                                                                                     
  Both plans explicitly warn: "If real dependence is stronger than simulated, the intervals are still too narrow." Direct measurement confirms that caveat is triggered:             
                                                                                                                                                                                     
  1. Real cross-sectional dependence is ~1.6× stronger than the calibration worlds. Comparing panel_development.csv.gz to lw.World("all_hold") on the exact same presence mask:      
      • Average pairwise return correlation: real g = 0.508 (gw = 0.535) vs. simulated all_hold g = 0.308 (gw = 0.343).                                                              
      • Average pairwise volatility (rank |g|) correlation: real 0.375 vs. simulated 0.240.                                                                                          
      • Tail-day concentration: the real panel's top-20 days carry 17.8% of all 29,819 tail cells (worst single day puts 99.1% of active coins in the tail), exceeding all_hold (13. 
      9%) and even tail_2.2 (17.2%).                                                                                                                                                 
  2. Severe block heteroskedasticity + positive quarter-to-quarter autocorrelation. With block_days=90 over 1,826 days, block 19 is merged to 116 days (29% longer) at peak active   
  coin count (394 vs 177 in block 0), giving 42,564 asset-days vs 15,652 in block 0 (2.72× weight imbalance). Across the 20 consecutive 90-day blocks, lag-1 autocorrelation is      
  strongly positive where regimes shifted (conditional ac1 = +0.368, momentum +0.288, independent +0.182, return_next_day +0.147), violating i.i.d.-block resampling.                
  3. Batch 2 drops Batch 1's block-boundary firewall. Batch 1 uses la.to_blocks() to exclude lagged pairs crossing 90-day block edges. Batch 2 (lm.BlockSums) does not: it sums per- 
  day rows by block[t], letting momentum_4 span 35 days (28 days into the prior block + 6 days into the next — 39% of a block!), cascade span 14 days, and conditional/still_heavy   
  carry an infinite-memory EWMA across blocks. Dropping block-straddling windows on momentum moves the widened CI from [-0.0791, -0.0196] to [-0.0801, -0.0064] (cutting the margin  
  to zero by two-thirds).                                                                                                                                                            
  4. High-variance STRETCH calibration (q_0.99 from n=300 replicates). Taking the maximum across 5–7 worlds of the sample 99th quantile (the 3rd largest of 300 heavy-tailed ratios) 
  makes STRETCH vulnerable to single-world noise: momentum jumped to 1.5 solely from normal (1.417; all 6 realistic worlds were 0.98–1.19), and still_heavy jumped to 1.6 from one 1.
  580 draw (quiet_tail_2.2; the other 6 worlds were 1.11–1.23). Notably, both conditional (unwidened [+0.0028, +0.0192]) and flow (unwidened [-0.0309, -0.0015]) flipped verdicts    
  strictly because of STRETCH (1.8 and 1.3) — and on the real panel, an exact median-recomputed block bootstrap for conditional (200 draws: sd = 0.00282, 99% [+0.0033, +0.0182]) is 
  slightly tighter than the first-order Taylor approximation (sd = 0.00317, [+0.0042, +0.0199], r = 0.960).                                                                          
  ──────                                                                                                                                                                             
  4. Additional estimator, interpretation, and data-hygiene critiques                                                                                                                
                                                                                                                                                                                     
  • Hill plot drift on tail (2.681, survives): Evaluating Hill across tail cutoffs on panel_development.csv.gz shows steady upward drift: 2.49 (10%) → 2.68 (5%) → 2.83 (2.5%, n=15, 
  058) → 2.88 (2%, n=12,118) → 3.14 (1%, n=6,199) → 3.55 (0.5%, n=3,253). At 2–2.5%, tail sits squarely inside Gopikrishnan et al.'s [2.72, 3.13] inverse cubic range. The 5% value  
  of 2.68 reflects finite-quantile stochastic-volatility downward bias (as Batch 1's disclosures note for t_3: 2.3 vs 2.95), so DRAFT.md's remark that 2.68 "still lies below the    
  inverse cubic range, as expected" should be qualified. Also note the strong sign asymmetry (tail_pos = 2.495 vs tail_neg = 2.908, heavier right tail) and that tail is not_rejected
  in test_period (2.933, [1.877, 3.993]) and stopped_trading (2.451, [1.865, 3.033]).                                                                                                
  • flow (−0.015, not_rejected) is 100% 1-day return-reversal contamination: flow_partial (controlling for same-day return) is +0.0022 ([-0.0091, +0.0134]) — slightly positive in   
  fit_period (+0.0014), test_period (+0.0051), and larger_half (+0.0079). The raw −0.0148 is accounted for entirely by flow_same_day × return_next_day = 0.341 × (−0.050) = −0.0170. 
  In test_period (2024–2025), even raw flow turned positive (+0.0010).                                                                                                               
  • memory (0.140, [-0.549, +0.907]) stretches past physical & grid boundaries: Stretching pushes the lower bound to −0.549 (below the fitted grid floor −0.5) and test_period's     
  upper bound to +3.241 (above the grid ceiling +2.5), while negative β implies an unboundedly growing variogram rather than a decaying autocorrelation.
  • gaussianity (+0.005, not_rejected) failed to survive despite 98.6% simulated power (1,922/1,950 in Batch 2's power check; 2022 was negative at −0.0052; even 28-day
  gaussianity_month = +0.0154 has unwidened CI [-0.0053, +0.0358]). That sharp mismatch between simulated power and real behavior is itself strong evidence that real crypto's multi-
  week volatility regimes deviate substantially from the simulated worlds.
  • still_heavy (+0.036, survives) is a machinery sanity check, not a substantive law survival: It passed in 2,250/2,250 non-normal simulated worlds; keep it clearly separated from 
  substantive findings in summaries and CHANGELOG.md.
  • Universe hygiene leaks (checked, non-material to headlines): PEGGED_BASES excluded UST but kept USTC, and the 488 assets include wrapped/liquid-staking duplicates (WBTC = lowest
  daily std 0.0236, WBETH, BNSOL, BTCST), tick-quantized BTTC (22.57% zero returns), and extreme collapse/redenomination jumps (LUNA −8.12 log return on 2022-05-12, OM −1.83, VIDT  
  −1.72, FTT −1.39). Sensitivity check: dropping LUNA, LUNA+USTC+ANC+FTT+OM, or WBTC+WBETH+BNSOL+BTTC+USTC moves tail by < 0.009, random by < 0.003, and leverage by < 0.0001, so    
  Batch 1 headlines are robust, though future cross-sectional studies (especially on momentum) should clean duplicates and USTC.
  • Governance note — waived pre-freezing review: Both plans were frozen before the 1 December CI rule and received no independent "Before freezing" cold review. That gap is        
  directly responsible for the momentum operationalization mismatch, the GARCH(1,1) cascade confound, Batch 2's missing to_blocks boundary drop, and the subgroups() median bug being
  frozen into the runners.
  ──────
  Concrete fixes recommended before committing the RESULT- files
  
  1. Fix the 4 double-rounded table cells (tail/tail_cubic low 2.172 → 2.171, random high 1.036 → 1.035, flow high +0.003 → +0.002) by formatting directly from results.json.        
  2. Fix the factual error in CHANGELOG.md:263-264: replace "conditional heavy tails survive" with "residual heavy tails (still_heavy, the machinery check) survive; conditional     
  heavy tails (conditional) is not rejected".
  3. Separate "What follows" by batch: remove the Batch 1 "starting point of a search" mandate from momentum (Batch 2), leaving any follow-up search as an explicit owner decision.  
  4. Tighten Batch 1 Expectation 5 (leverage) scoring: report +0.005 [-0.028, +0.035] as point-estimate sign only / interval spans zero (not established), rather than folding it    
  into "6 of 7 held".
  5. Add plain interpretive caveats to the RESULT- records (without altering any frozen verdict):
      • For momentum: note that the failure is for equal-weighted log-return rank correlation over all 488 pairs with no skip day (test_period and larger_half are not_rejected, 2025
      is −0.006, PIT Top-30 is +0.011, and volume-weighted Q5 − Q1 simple returns are +0.70% to +1.23%/wk), and factor the 2025 regime decay into any 2026-11-01+ prediction-ledger  
      bound.
      • For cascade: note that while +0.105 is strong and year-consistent, the > 0 test does not separate multi-scale cascade from single-scale GARCH(1,1) feedback (which also gets 
      survives at ~+0.03).
      • For intervals: record that real cross-sectional dependence (0.51 return / 0.37 vol correlation) exceeds the calibration worlds (0.31 / 0.24), so intervals may still be anti-
      conservative under real regime shifts.```
