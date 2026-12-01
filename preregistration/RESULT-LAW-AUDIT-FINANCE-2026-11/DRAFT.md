# Draft for the cold review: the two finance law audits, run once on 1 December 2026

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
- **Panel read:** 488 assets and 593,331 asset-days entered (692 assets in the file).

## Batch 1: PREREG-LAW-AUDIT-FINANCE-2026-11

| Number | Estimate | Interval | Published set | Verdict |
|---|---|---|---|---|
| `independent` (negative control) | +0.156 | [+0.095, +0.237] | {0} | fails |
| `volume` (positive control) | +0.346 | [+0.308, +0.383] | above 0 | survives |
| `tail` (law 1) | 2.681 | [2.172, 3.399] | (2, 5) | survives |
| `tail_cubic` (law 1′) | 2.681 | [2.172, 3.399] | [2.72, 3.13] | not rejected |
| `random` (law 2) | 0.931 | [0.802, 1.036] | {1} | not rejected |
| `memory` (law 3) | 0.140 | [−0.549, 0.907] | [0.2, 0.4] | not rejected |
| `leverage` (law 4) | +0.005 | [−0.028, +0.035] | below 0 | not rejected |

Form tests: the tail favours the published power-law form; the decay of the autocorrelation is not decided.

**The plan's expectations, scored:**

1. **Controls behave: held.** `independent` fails and `volume` survives, so verdicts are issued.
2. Tail estimate between 2.0 and 2.6: **missed**, at 2.68. It still lies below the inverse cubic range, as expected.
3. `random` below 1: **held** (0.93). Whether its interval excludes 1 was not predicted; it does not.
4. `memory` not rejected, with an estimate between 0.1 and 0.6: **held** (0.14).
5. `leverage` positive: **held in sign only.** The estimate is +0.005, and its interval contains zero.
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
| `flow` (law 11, order imbalance) | −0.015 | [−0.036, +0.003] | above 0 | not rejected |

The taker column's check (same-day rank correlation of imbalance with return) reads **0.341**, above the 0.1 the
plan requires.

**The plan's expectations, scored:**

1. **The checks of the machinery hold: held.** `still_heavy` survives, and the taker check reads 0.34 against a bar
   of 0.1. Verdicts are issued, `flow` included.
2. `gaussianity` survives: **missed** (not rejected).
3. `conditional` survives: **missed** (not rejected).
4. `asymmetry` not rejected, within 0.05 of zero: **held** (−0.012).
5. `cascade` not rejected: **missed**, because it survives.
6. `momentum` does not survive: **held**. It fails: the sign is reversed, with past winners earning less in the
   following week.
7. `flow` fails: **missed** (not rejected). The estimate is negative, as expected, but its interval reaches zero.

## What follows, under the plans' own rules (after the record)

- **Fail:** `momentum`. Within seven days of the record, and by 8 December 2026 at the latest, it is filed as a dated
  claim in the prediction ledger about the same number, by the same frozen code, on bars from 2026-11-01 on, with its
  bound and due date fixed at filing. It becomes the starting point of a search for what holds instead, under its own
  preregistration. The negative control `independent` fails, as designed, and is not a law.
- **Survive:** `tail` (law 1), `cascade` and `still_heavy`, and the positive control `volume`. Each is filed as a dated
  claim in the same way and becomes a control for later searches on this panel.
- **Not rejected:** everything else, each recorded with its interval as "this panel cannot tell closer than this". No
  claim is filed for these.
- **Not a trading claim.** No number goes to the promotion referee, and no default of a discovery route changes.

## What the reviewer is asked to check

1. Every number above against `results.json` (`audit.readings`, `audit.numbers.flow_same_day`, `forms`).
2. Each verdict against the frozen rule in `apedp_dyn/market/law_audit.py`: fails if the widened interval lies wholly
   outside the published set, survives if wholly inside, else not rejected.
3. Each expectation's scoring above against the plans' wording.
4. That nothing was run, read or changed between the push and the results that the plans do not allow.
