# Result: PREREG-LAW-AUDIT-FINANCE-MORE-2026-11

**Run:** once, 1 December 2026, GitHub Actions run 46549588581 (branch `law-audit-finance-run-1`, commit `2fb2a97`,
started 00:58:39 UTC), on the owner's word. Both batches ran in one job, the first printed before the second started.
Every frozen file matched its digest, and the job's own `check_frozen()` passed.

**Data:** `crypto_usdt_daily/panel_development.csv.gz` at commit `a598b83`, SHA-256 `96b5ee0b…4fa4644e` as
preregistered. 488 assets and 593,331 asset-days entered, of 559 assets with a bar in 2021–2025. The holdout file was
not opened.

**Cold reviews:** two automated reviews, blind to each other, plus a third pass by the second reviewer that was not
blind. Findings and what was done are in `REVIEW-LAW-AUDIT-FINANCE-MORE-2026-11.md`, section "Before the result". The full texts are in
[`RESULT-LAW-AUDIT-FINANCE-2026-11/`](RESULT-LAW-AUDIT-FINANCE-2026-11/) (`COLD-REVIEW-1.md`, `COLD-REVIEW-2.md`,
`COLD-REVIEW-2-PASS-3.md`). Neither reviewer is a human. The second reviewer re-ran the frozen runner and reproduced
every count and verdict.
Output, unedited: [`RESULT-LAW-AUDIT-FINANCE-MORE-2026-11/results.json`](RESULT-LAW-AUDIT-FINANCE-MORE-2026-11/results.json)
(SHA-256 `138bc78dbd3398a0…`, equal to the checksum the job printed).

## Outcome

Verdicts are issued. `still_heavy`, the machinery check, survives. The taker column's check (same-day rank
correlation of imbalance with return) reads 0.341, above 0.1.

| Number | Estimate | Interval (widened, 99 %) | Published set | Verdict |
|---|---|---|---|---|
| `still_heavy` (machinery check, law 8′) | +0.036 | [+0.024, +0.048] | above 0 | survives |
| `cascade` (law 9) | +0.105 | [+0.041, +0.178] | above 0 | survives |
| `momentum` (law 10) | −0.050 | [−0.079, −0.020] | above 0 | **fails** |
| `asymmetry` (law 6) | −0.012 | [−0.120, +0.088] | above 0 | not rejected |
| `gaussianity` (law 7) | +0.005 | [−0.008, +0.017] | above 0 | not rejected |
| `conditional` (law 8) | +0.009 | [−0.002, +0.027] | above 0 | not rejected |
| `flow` (law 11) | −0.015 | [−0.036, +0.002] | above 0 | not rejected |

**Expectations, scored:** 3 held (the machinery checks hold; `asymmetry` within 0.05 of zero; `momentum` does not
survive). 4 missed (`gaussianity` and `conditional` were expected to survive; `cascade` was expected not rejected but
survives; `flow` was expected to fail but is not rejected).

## What these verdicts do not show

- **`momentum` fails** as the plan defines it: equal-weighted rank correlation of log returns over all 488 coins,
  with no skip day. Both reviewers find it carried by the smaller coins and 2021–2023. The larger half and 2024–2025
  are not rejected, and its yearly value fell from −0.085 (2021) to −0.006 (2025). The second reviewer reports that
  the published portfolio metric (liquidity-weighted top-minus-bottom-quintile simple returns, Liu, Tsyvinski and Wu
  2022) is positive on this panel. This does not refute their finding.
- **`flow`'s** negative estimate is the daily return reversal seen through the same-day correlation. Controlling for
  the same-day return, it is about zero.
- **`cascade` surviving** does not establish a multi-scale cascade. The second reviewer reports that single-scale
  GARCH(1,1) feedback also passes "above 0".
- **`asymmetry`** is computed on demeaned returns, which moves it about 0.017 toward gains (away from losses, from +0.0051 on raw returns to −0.0117 on demeaned `g`; flaw M-54).
- **Two misses (`conditional`, `flow`) come from the widening factors,** not the resampling. Batch 2's windows may
  cross block edges. The real panel's dependence exceeds the calibration worlds'. So the intervals may still be too
  narrow.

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
