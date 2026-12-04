# Result: PREREG-LAW-AUDIT-FINANCE-2026-11

**Run:** once, 1 December 2026, GitHub Actions run 46549588581 (branch `law-audit-finance-run-1`, commit `2fb2a97`,
started 00:58:39 UTC), on the owner's word. Both batches ran in one job, the first printed before the second started.
Every frozen file matched its digest, and the job's own `check_frozen()` passed.

**Data:** `crypto_usdt_daily/panel_development.csv.gz` at commit `a598b83`, SHA-256 `96b5ee0b…4fa4644e` as
preregistered. 488 assets and 593,331 asset-days entered, of 559 assets with a bar in 2021–2025. The holdout file was
not opened.

**Cold reviews:** two automated reviews, blind to each other, plus a third pass by the second reviewer that was not
blind. Findings and what was done are in `REVIEW-LAW-AUDIT-FINANCE-2026-11.md`, section "Before the result". The full texts are in
[`RESULT-LAW-AUDIT-FINANCE-2026-11/`](RESULT-LAW-AUDIT-FINANCE-2026-11/) (`COLD-REVIEW-1.md`, `COLD-REVIEW-2.md`,
`COLD-REVIEW-2-PASS-3.md`). Neither reviewer is a human. The second reviewer re-ran the frozen runner and reproduced
every count and verdict.
Output, unedited: [`RESULT-LAW-AUDIT-FINANCE-2026-11/results.json`](RESULT-LAW-AUDIT-FINANCE-2026-11/results.json)
(SHA-256 `6368e00bd30e6fcd…`, equal to the checksum the job printed).

## Outcome

Verdicts are issued: the negative control `independent` fails and the positive control `volume` survives.

| Number | Estimate | Interval (widened, 99 %) | Published set | Verdict |
|---|---|---|---|---|
| `independent` (negative control) | +0.156 | [+0.095, +0.237] | {0} | fails |
| `volume` (positive control) | +0.346 | [+0.308, +0.383] | above 0 | survives |
| `tail` (law 1) | 2.681 | [2.171, 3.399] | (2, 5) | survives |
| `tail_cubic` (law 1′) | 2.681 | [2.171, 3.399] | [2.72, 3.13] | not rejected |
| `random` (law 2) | 0.931 | [0.802, 1.035] | {1} | not rejected |
| `memory` (law 3) | 0.140 | [−0.549, 0.907] | [0.2, 0.4] | not rejected |
| `leverage` (law 4) | +0.005 | [−0.028, +0.035] | below 0 | not rejected |

Form tests (unwidened, on 8 blocks of 2024–2025): the tail favours the published power-law form; the decay of the
autocorrelation is not decided.

**Expectations, scored:** 5 held (the controls behave; `random` below 1; `memory` not rejected near 0.14; `volume`
above 0.2; the form tests as expected). 1 missed (the tail estimate, 2.68, was expected between 2.0 and 2.6). 1 not
established (`leverage` was expected positive: the point estimate is +0.005, but its interval spans zero).

## What these verdicts do not show

- **`tail` surviving does not establish a power law.** The plan disclosed that every simulated world had power-law
  tails. The second reviewer reports that Gaussian shocks with stochastic volatility, which have no power-law tail,
  pass this test in 20 of 20 worlds. The 5 % Hill estimate also rises with a stricter cutoff (2.83 at 2.5 %), so 2.68
  is how this estimator reads, not the exponent.
- **`leverage`** pools all coins. The second reviewer reports a market leverage near −0.03 and an idiosyncratic one
  near +0.04, which cancel.
- **Correlations are uncentred** in the frozen code (flaw M-54), so per-year and per-block figures in `results.json`
  carry a term from the means and should not be read as correlations.
- **The panel** joins some coins across redenominations and ticker reuse, and keeps base-unit volume. The second
  reviewer reports that this distorts relative volume around those dates, which bears on the `volume` control.
- **The intervals** may be too narrow, as the plan warned: the real panel's cross-sectional dependence (return
  correlation 0.51) exceeds the calibration worlds' (0.31).

## Deviation: no claim is filed

The plan requires each law that fails or survives to be filed as a dated claim in the prediction ledger within seven
days of this record, "by the same frozen code, on bars from 2026-11-01 on, with its bound and due date fixed at
filing". **Nothing is filed.** This was the owner's decision on 2 December 2026, 05:06 Berlin, on both reviews'
findings:
- the frozen code needs at least 256 days of bars per asset and was calibrated on 20 blocks of 90 days, so it cannot
  decide on new bars before about July 2027;
- a bound and due date fixed at filing would be chosen with this result in hand.

A corrected audit, with its filing terms fixed before its data, is drafted as a new plan,
[`PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md`](PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md). It is not frozen
until it has had a cold review. The frozen files of this plan are unchanged. Nothing goes to the promotion referee,
and no default of a discovery route changes.
