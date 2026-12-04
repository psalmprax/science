# REVIEW-LAW-AUDIT-FINANCE-MORE-2026-11: cold reviews of PREREG-LAW-AUDIT-FINANCE-MORE-2026-11

## Before freezing

The plan was frozen before AGENTS.md 1.6 required a review file (it is listed in `tests/test_cold_reviews_are_on_record.py` as frozen before the rule).

## Before the result

- **Reviewer:** two automated reviewers, run blind to each other on 1 December 2026. Neither is a human reviewer.
  1. A fresh, zero-context Claude agent session, launched by the author's session on the owner's instruction. It is
     the same model family as the author. It worked only from fresh clones of the public repository and GitHub's
     records, and never saw the author's conversation or working copy. Full text:
     `preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11/COLD-REVIEW-1.md`. Its files were hash-pinned
     (`260ed4568eabdfc6…`, `5db3799e3e82388b…`) and the hashes given to the owner before the second review was run.
  2. Antigravity, a separate tool run by the owner. It names no model, and it says it is not an author. Full text:
     `preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11/COLD-REVIEW-2.md`.
- **Not an author of the plan:** yes, for both. The plans, runners and draft were written by Claude Opus 5.5.
- **Checks done:**
  - The ten checks of the draft, by both reviewers: digests, data hash, raw-output checksums, denominators,
    resampling and widening, every number, the controls, every verdict, the expectations, the consequences, and
    nothing else run.
  - The first reviewer rebuilt both `results.json` byte for byte from the job log. The second re-ran both frozen
    runners on the development panel and reproduced every count and verdict, with floating-point differences of at
    most 2 × 10⁻⁶. That covers the first reviewer's unverified U6.
  - Both reviewers wrote an adversarial critique beyond the checklist.
- **Findings and what was done:** no finding changes a verdict, a control or a denominator. Both reviewers found
  items 1 and 2.
  1. Three interval bounds (four cells) were 0.001 off `results.json`, from rounding the log's four-decimal printout:
     `tail` and `tail_cubic` low 2.171, `random` high 1.035, `flow` high +0.002. *Corrected in the draft.*
  2. The draft gave `momentum` (batch 2) batch 1's "starting point of a search" clause. *"What follows" is now split by
     plan; any such search is the owner's choice.*
  3. `leverage` "held in sign only" overstated an estimate whose interval spans zero. *Now scored "not established";
     neither held nor missed.*
  4. The CHANGELOG said conditional heavy tails survive (second reviewer); it is `still_heavy`, the machinery check,
     that survives. *Corrected in `CHANGELOG.md`.*
  5. The draft's wording on the tail index read the 5 % Hill estimator as the exponent. *Qualified.*
  6. `momentum` comes from equal-weighted log-return ranks across all coins, carried by smaller coins and earlier
     years, and is not the published portfolio metric. `flow` is the daily reversal. The `cascade` test does not
     separate a cascade from single-scale GARCH. The real panel's dependence exceeds the calibration worlds. *Each is
     stated in the draft's new "Caveats" section, attributed. The second reviewer's own computations (liquidity-weighted
     quintile returns, GARCH simulation) were not rerun by the author.*
  7. The filings are not operable as written: the frozen code cannot decide on a few months of bars, and a bound and
     due date chosen at filing would be chosen after the result (first reviewer, P2-9; the second warns of
     `momentum`'s decay by 2025). *No filing is made. Its terms (block size and minimum length for new data, widening,
     bound = the published set, due date) go to the owner to fix and record first.*
  8. Frozen-code limits, which change no verdict: batch 2's windows cross block edges, and the size split's median
     counts 559 coins rather than 488 (second reviewer). Lesser points: multiple comparisons, control specificity,
     non-stationarity, duplicate tickers, five post-listing days, choice of published sets, the canonical-spec warning
     (level recorded as 0.01), and float drift across machines. *Listed in the draft; the code stays frozen.*
  9. Items no reviewer could see: the time of the owner's word, local actions before the push, the order in which
     verdicts were read, activity outside GitHub, and the uploaded artifacts (proxy refused). *Recorded as not
     verified.*
  10. **Third pass by the second reviewer (2 December 2026; not blind, since it came after both reviews were public).**
      Full text: `preregistration/RESULT-LAW-AUDIT-FINANCE-2026-11/COLD-REVIEW-2-PASS-3.md`. No verdict changes, but
      several "survives" no longer mean what the plans' names say.
      - Checked by the author in the frozen code:
        - Correlations are uncentred sums of products, standardized once over five years. So yearly and block
          figures, and the resampled widths, include a term from the means (the reviewer reports up to 2.6 times
          in 2021).
        - `asymmetry` is computed on demeaned returns.
        - `tail_cubic` is left out of the laws behind the plan's error rate.
        - A filing cannot be decided before about July 2027 (250 returns after 5 skipped days).
      - Reported by the reviewer, not rerun:
        - Gaussian shocks with stochastic volatility, which have no power-law tail, pass `tail` in 20 of 20 worlds.
          So `tail` surviving does not establish a power law; the plan itself said no simulated world could show
          this.
        - Pooled `leverage` (+0.005) is a market leverage around −0.03 cancelling an idiosyncratic one around +0.04.
        - Redenomination splits and two-coins-in-one-ticker joins (LUNA) corrupt base-unit volume around them,
          which bears on the `volume` control.
        - BTC volume during Binance's zero-fee period.
      - *What was done:* the draft's caveats now say all of this. The frozen code's defects are entered as flaw M-54
        in `docs/SYSTEM_FLAWS_AUDIT.md`, and stay frozen. No filing is made. A corrected audit needs a new plan,
        reviewed before freezing.
