# PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12: the finance law audits, corrected (DRAFT)

**Status: draft, not frozen.** Written on 2 December 2026 by Claude Opus 5.5, on the owner's word ("yes" to drafting
a corrected audit for review). It is frozen only after:

1. a cold review on record in `preregistration/REVIEW-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md`, section "Before
   freezing", by someone who did not write it (AGENTS.md 1.6);
2. the code it names exists and has been tested on simulated panels;
3. the owner's word.

When it is frozen, `tests/test_cold_reviews_are_on_record.py` must learn plan names that end in `-2026-12`; today it
looks for reviews ending in `-2026-11`. Nothing here is run, and nothing in force changes.

## Why

The two audits recorded on 2 December 2026 (`RESULT-LAW-AUDIT-FINANCE-2026-11.md`, `RESULT-LAW-AUDIT-FINANCE-MORE-2026-11.md`)
measured less than their laws' names say. Their cold reviews found the defects listed as flaw M-53 in
`docs/SYSTEM_FLAWS_AUDIT.md`. This plan audits the same published laws with each defect fixed, and fixes the terms of
any filing before its data. The development panel is already used, so it is used here only to build and calibrate.
The verdicts come from data no one has scored.

## The defects, and what this plan does instead

| # | defect in the frozen code (found by) | here |
|---|---|---|
| 1 | Correlations are uncentred sums of products, standardized once over five years (both reviewers; checked in the code) | Every correlation is a Pearson correlation, centred and scaled within the sample it is computed on: each resample, each year, each block |
| 2 | Base-unit volume; coins joined across redenominations and ticker reuse (second reviewer) | Quote (USDT) volume. An asset is split into two where a gap of more than 7 days meets a price jump of more than log 3; both pieces enter only if each has enough returns. Wrapped, pegged and staked duplicates are excluded by a list fixed at freezing |
| 3 | Pooled `leverage` hides opposite market and per-coin effects (second reviewer) | Two laws: index leverage on the equal-weighted market return (published: negative, Bouchaud, Matacz and Potters 2001), and per-coin leverage on market-demeaned returns, as its own claim with its published set fixed at freezing from the cited literature |
| 4 | The tail test passes Gaussian shocks with stochastic volatility; every simulated world had power-law tails (the plan itself; second reviewer) | The worlds include tails without a power law: Gaussian and Student-t (8 degrees of freedom) shocks under log-normal stochastic volatility. "Power-law tails" survives only if the form test prefers the power law against the stochastic-volatility mixture, at a specificity measured in those worlds and fixed at freezing |
| 5 | `asymmetry` on demeaned returns (second reviewer; checked) | On raw daily log returns |
| 6 | Batch 2's windows cross block edges (second reviewer) | Every lagged pair lies inside one block, in every law |
| 7 | The widening factors came from worlds less dependent than the panel (both reviewers) | The worlds are matched to the development panel's cross-sectional return and volatility correlation (0.51 and 0.38) and include regime shifts between blocks. Each factor comes from at least 1,000 replicates per world, and a factor that one world alone sets is reported as such |
| 8 | `momentum` was not the published metric (both reviewers) | The published one: the liquidity-weighted return of the top minus the bottom quintile by past 1-, 2-, 3- and 4-week return, with one day skipped (Liu, Tsyvinski and Wu 2022). The equal-weighted rank correlation stays as a secondary number, never a verdict |
| 9 | `flow` contaminated by the daily reversal (both reviewers) | The partial rank correlation, given the same-day return |
| 10 | `cascade` cannot tell a cascade from single-scale GARCH (second reviewer) | The claim is tested against a single-scale GARCH(1,1) world calibrated to the panel. It survives only above what that world gives |
| 11 | `tail_cubic` left out of the headline error rate (second reviewer; checked) | Every claim, strict readings included, is in the error rate |
| 12 | Fourteen numbers at one level (first reviewer) | A family-wise level: Holm across the substantive claims at 0.01. The per-claim intervals are also reported |
| 13 | Filings undecidable and their terms fixed after the result (both reviewers) | The terms below are fixed at freezing |

## Data

- **Building and calibrating:** the development panel (`crypto_usdt_daily/panel_development.csv.gz` at `a598b83`,
  2021–2025), already seen.
- **Verdicts (to decide at review; the owner chooses):**
  - **(a) The held-back window, 2026-02-01 to 2026-10-31.** 273 days, never scored, and opened once. It needs shorter
    blocks (30 days, 9 blocks), a lower entry rule (at least 200 returns) and widening factors calibrated for 9-block
    panels. It burns the holdout.
  - **(b) Bars from 2026-11-01 to 2027-10-31,** read once after the last day. A year, 12 blocks of 30 days; nothing is
    burned; the verdict comes in November 2027.

  The author's recommendation is (b). It leaves the holdout for a claim that needs it, and a year gives the intervals
  room. If (a) is chosen, its manifest (dates and asset count) may be read before freezing. Its rows may not.

## Filing terms, fixed at freezing

Each claim's number, computed by this plan's frozen code on the verdict data. Its bound is its published set. Its due
date is the day after the verdict data ends. Its verdict follows the frozen rule, with no interval chosen later. The
prediction-ledger entry is written at freezing, before the data exist.

## Expectations

To be written at freezing, from the development panel's numbers under the corrected code. Each will say what it
expects and how wide, before the verdict data are read.

## Open questions for the cold review

1. Is the split rule for ticker reuse (a gap over 7 days with a jump over log 3) right? Should it be a list of known
   events instead?
2. Which published set should per-coin leverage have? The literature on single stocks is weaker and mixed.
3. What specificity should the tail form test reach against the stochastic-volatility mixture before "power-law
   tails" can survive?
4. Data (a) or (b)?
5. Is Holm at 0.01 across about ten claims too strict for a one-year window?
