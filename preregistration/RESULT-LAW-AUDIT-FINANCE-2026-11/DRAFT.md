# Draft for the cold review: the two finance law audits, run once on 1 December 2026

**Superseded on 2 December 2026** by the records `preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11.md` and
`RESULT-LAW-AUDIT-FINANCE-MORE-2026-11.md`. Kept as the text the reviewers checked.

**Not a recorded result.** Under AGENTS.md 1.6, a result is recorded only after a cold review by someone who did
not write the plans. Both plans were written by Claude Opus 5.5. Each `RESULT-` file will be written after that review,
which goes in `preregistration/REVIEW-LAW-AUDIT-FINANCE-2026-11.md` and `REVIEW-LAW-AUDIT-FINANCE-MORE-2026-11.md`
(section "Before the result"); `tests/test_cold_reviews_are_on_record.py` refuses either record without it. This
draft lists what the record would say, so that the reviewer can check each line against the raw outputs.

## The run

- **Owner's word:** 1 December 2026, 01:5x Berlin ("Run the finance audit").
- **Run:** GitHub Actions run 46549588581, branch `law-audit-finance-run-1` at `2fb2a97`, started 00:58:39 UTC. The
  `run` job ran both batches in one job, the first printed before the second started. This was the first and only
  `law-audit-finance-run-*` branch (two smoke branches existed before).
- **Frozen files:** every file in `DIGEST-LAW-AUDIT-FINANCE.json` and `DIGEST-LAW-AUDIT-FINANCE-MORE.json` matched
  before the push, and each `results.json` carries the same digests under `frozen`.
- **Data:** `crypto_usdt_daily/panel_development.csv.gz` at commit `a598b83`. Its SHA-256 printed by the job,
  `96b5ee0b…4fa4644e`, is the preregistered one. The holdout file was not opened.
- **Raw outputs:** `results.json` of each batch, rebuilt from the job's log. Their SHA-256 values,
  `6368e00bd30e6fcd…` and `138bc78dbd3398a0…`, equal the checksums the job printed.
- **Panel read:** 488 assets and 593,331 asset-days entered. The file has 692 columns; 559 assets have a bar in
  2021–2025 (the plans' base), and 133 columns list only later.

## Batch 1: PREREG-LAW-AUDIT-FINANCE-2026-11

| Number | Estimate | Interval | Published set | Verdict |
|---|---|---|---|---|
| `independent` (negative control) | +0.156 | [+0.095, +0.237] | {0} | fails |
| `volume` (positive control) | +0.346 | [+0.308, +0.383] | above 0 | survives |
| `tail` (law 1) | 2.681 | [2.171, 3.399] | (2, 5) | survives |
| `tail_cubic` (law 1′) | 2.681 | [2.171, 3.399] | [2.72, 3.13] | not rejected |
| `random` (law 2) | 0.931 | [0.802, 1.035] | {1} | not rejected |
| `memory` (law 3) | 0.140 | [−0.549, 0.907] | [0.2, 0.4] | not rejected |
| `leverage` (law 4) | +0.005 | [−0.028, +0.035] | below 0 | not rejected |

Form tests: the tail favours the published power-law form (on an unwidened interval from 8 blocks; see the reviews'
caveats); the decay of the autocorrelation is not decided.

**The plan's expectations, scored:**

1. **Controls behave: held.** `independent` fails and `volume` survives, so verdicts are issued.
2. Tail estimate between 2.0 and 2.6: **missed**, at 2.68. The 5 % Hill estimate is below the inverse cubic range,
   but it rises with a stricter cutoff (both reviewers), so this says how the estimator reads, not that the exponent
   is below 2.72.
3. `random` below 1: **held** (0.93). Whether its interval excludes 1 was not predicted; it does not.
4. `memory` not rejected, with an estimate between 0.1 and 0.6: **held** (0.14).
5. `leverage` positive: **not established.** The point estimate is positive (+0.005), but its interval
   [−0.028, +0.035] spans zero. It counts neither as held nor as missed.
6. `volume` above 0.2: **held** (0.35).
7. Form tests (tail favours power law; decay not decided): **held**.

## Batch 2: PREREG-LAW-AUDIT-FINANCE-MORE-2026-11

| Number | Estimate | Interval | Published set | Verdict |
|---|---|---|---|---|
| `still_heavy` (machinery check, law 8′) | +0.036 | [+0.024, +0.048] | above 0 | survives |
| `cascade` (law 9, time-scale asymmetry) | +0.105 | [+0.041, +0.178] | above 0 | survives |
| `momentum` (law 10, momentum across coins) | −0.050 | [−0.079, −0.020] | above 0 | **fails** |
| `asymmetry` (law 6) | −0.012 | [−0.120, +0.088] | above 0 | not rejected |
| `gaussianity` (law 7) | +0.005 | [−0.008, +0.017] | above 0 | not rejected |
| `conditional` (law 8) | +0.009 | [−0.002, +0.027] | above 0 | not rejected |
| `flow` (law 11, order imbalance) | −0.015 | [−0.036, +0.002] | above 0 | not rejected |

The taker column's check (same-day rank correlation of imbalance with return) reads **0.341**, above the 0.1 the
plan requires ("above 0.1").

**The plan's expectations, scored:**

1. **The checks of the machinery hold: held.** `still_heavy` survives, and the taker check reads 0.34 against a bar
   of 0.1. Verdicts are issued, `flow` included.
2. `gaussianity` survives: **missed** (not rejected).
3. `conditional` survives: **missed** (not rejected).
4. `asymmetry` not rejected, within 0.05 of zero: **held** (−0.012).
5. `cascade` not rejected: **missed**, because it survives.
6. `momentum` does not survive: **held**. It fails: across all 488 coins, equally weighted, a coin's rank by past
   log return correlates negatively with its rank by next week's log return. That is not the published portfolio
   finding (see the caveats).
7. `flow` fails: **missed** (not rejected). The estimate is negative, as expected, but its interval crosses zero
   (to +0.002).

## What follows, under each plan's own rules (after the record)

**Batch 1 (PREREG-LAW-AUDIT-FINANCE-2026-11).** No law failed. The negative control `independent` fails, as
designed, and is not a law. `tail` (law 1) and the positive control `volume` survive. Each is to be filed as a dated
claim in the prediction ledger about the same number, by the same frozen code, on bars from 2026-11-01 on, with its
bound and due date fixed at filing, and becomes a control for later searches on this panel. Everything else is not
rejected, recorded with its interval as "this panel cannot tell closer than this", with no claim filed.

**Batch 2 (PREREG-LAW-AUDIT-FINANCE-MORE-2026-11).** `momentum` fails. Within seven days of the record it is filed
as a dated claim in the same way. Batch 2's plan asks for nothing more. A search for what holds instead is the owner's
choice, not a mandate of this plan. `cascade` and `still_heavy` survive and are filed the same way; `still_heavy` is
the machinery check, not a substantive law. The rest are not rejected, with no claim filed.

**Filings wait for their terms (both reviewers).** "The same frozen code" was calibrated on five-year panels of 20
blocks, so on a few months of new bars it cannot decide. And a bound and due date chosen at filing would be chosen
with the result known. Before anything is filed, the owner fixes and records the block size and minimum length for the
new data, the widening, the bound (the published set) and the due date. `momentum`'s yearly estimate fell from −0.085
(2021) to −0.006 (2025), which any bound must take into account.

**Not a trading claim.** No number goes to the promotion referee, and no default of a discovery route changes.

## Caveats from the two cold reviews (no verdict changes)

- **`momentum`.** The failure is for equal-weighted rank correlation of log returns over all 488 coins, with no skip
  day. Both reviewers find it carried by the smaller coins and the first three years: the larger half and 2024–2025
  are not rejected, and skipping one day shrinks it by about a third. The second reviewer reports, from its own
  computation (not rerun here), that liquidity-weighted top-minus-bottom-quintile simple returns, the metric of Liu,
  Tsyvinski and Wu (2022), are positive on this panel. So this does not refute their finding.
- **`flow`.** Its negative sign is the daily return reversal seen through the same-day correlation (0.341 × −0.050).
  Controlling for the same-day return, it is about zero.
- **`cascade`.** The sign is robust across years and lags. But the second reviewer reports that a single-scale
  GARCH(1,1) process also passes the test "above 0", so the test does not establish a multi-scale cascade.
- **Intervals.** The real panel's cross-sectional dependence is stronger than in the simulated worlds the widening
  factors were calibrated on (return correlation 0.51 against 0.31). So the intervals may still be too narrow, as both
  plans warn. Two of batch 2's misses (`conditional`, `flow`) come from the widening, not the resampling.
- **Frozen code.** Batch 2's windows may cross the 90-day block edges, which batch 1 excludes. The size split's median
  is taken over the 559 coins with a bar, not over the 488 that enter (238 against 250). Neither changes a verdict.
- **What some "survives" do not show (third pass of the second reviewer).**
  - `tail` surviving does not establish power-law tails. The reviewer reports that Gaussian shocks with stochastic
    volatility pass it in 20 of 20 simulated worlds, which the plan's own worlds could not test.
  - Pooled `leverage` may hide a market effect and an idiosyncratic effect of opposite sign.
  - Yearly and block correlations are uncentred (checked in the code), so year-by-year figures are inflated when a
    year's mean differs from the five-year mean.
  - The panel joins some coins across redenominations and ticker reuse, which distorts base-unit volume around those
    dates.
  - `asymmetry` is computed on demeaned returns, which moves it by about 0.017 toward gains (away from losses, from
    +0.0051 on raw returns to −0.0117 on demeaned `g`).
- **Lesser points** (in the full reviews):
  - multiple comparisons, under which `tail` survives only narrowly;
  - the controls test sensitivity, not specificity;
  - non-stationarity;
  - duplicate and wrapped tickers;
  - five post-listing days;
  - the choice of published sets;
  - the governance warning about the canonical-spec hash, while the audits' level is recorded as 0.01;
  - floating-point drift across machines in batch 2, at most 2 × 10⁻⁶.

## What the reviewer is asked to check

The reviewer must not have written either plan (AGENTS.md 1.6). Everything needed is in the public repository
`github.com/psalmprax/science`: the plans and frozen code at commit `2fb2a97` (the run's commit), the raw outputs and
this draft on branch `stage`, and the job log of GitHub Actions run 46549588581. Recompute; do not take this draft's
word for any number.

1. **Frozen files.** At `2fb2a97`, the SHA-256 of every file listed in `preregistration/DIGEST-LAW-AUDIT-FINANCE.json`
   and `DIGEST-LAW-AUDIT-FINANCE-MORE.json` equals the digest there and the copy under `frozen` in each `results.json`.
2. **Data.** The job log prints the development panel's SHA-256; it equals the one the plans preregistered
   (`96b5ee0b…4fa4644e`). No step of the job reads `panel_holdout.csv.gz`.
3. **Raw outputs.** The SHA-256 of each `results.json` equals the checksum the job printed (`6368e00bd30e6fcd…`,
   `138bc78dbd3398a0…`), so the files on `stage` are the run's own.
4. **Denominators.** The panel actually read (488 of 692 assets, 593,331 asset-days) matches `results.json` and
   follows the plans' inclusion rules. The resampling and the interval widening are the ones the plans fix.
5. **Every number** in the two tables above matches `results.json` (`audit.readings`, `audit.numbers.flow_same_day`,
   `forms`), including the published set each is judged against, as the plans state it.
6. **Controls first.** In batch 1 the plan issues verdicts only if `independent` fails and `volume` survives. In batch
   2 it needs `still_heavy` to survive and the taker check to read at least 0.1. Check that these held before any
   verdict was read.
7. **Each verdict** follows the frozen rule in `apedp_dyn/market/law_audit.py`: fails if the widened interval lies
   wholly outside the published set, survives if wholly inside, otherwise not rejected.
8. **Each expectation's scoring** above matches the plans' own wording. Check in particular the scoring of
   `leverage`, and the four "missed" in batch 2.
9. **Consequences.** "What follows" above is what the plans require: filings by 8 December 2026, no claim for "not
   rejected", nothing sent to the promotion referee.
10. **Nothing else ran.** `law-audit-finance-run-1` is the only `law-audit-finance-run-*` branch, with one run of the
    audit workflow, and nothing the plans forbid was run, read or changed between the push and the results.

The review goes in the section **Before the result** of `preregistration/REVIEW-LAW-AUDIT-FINANCE-2026-11.md` and
`REVIEW-LAW-AUDIT-FINANCE-MORE-2026-11.md`. Each names the reviewer, says "Not an author of the plan: yes", and lists
the checks done and the findings with what was done about each (`tests/test_cold_reviews_are_on_record.py`).
