# REVIEW-NO-SWITCH-2026-11: cold reviews of PREREG-NO-SWITCH-2026-11

The plan's own section 7 records this review as well. This file is the review record AGENTS.md 1.6 asks for, in
the form `tests/test_cold_reviews_are_on_record.py` checks.

## Before freezing

- **Reviewer:** the owner's outside reviewer, a separate AI assistant the owner runs (Gemini Neon, by the owner's
  account). Its findings reached this repository as a pasted reply from the owner on 30 November 2026.
- **Not an author of the plan:** yes. The plan, its runner and the step under test were written by Claude Opus 5.5.
- **Date:** 30 November 2026.
- **Reviewed:** the plan at commit `e29194b`, `scripts/run_no_switch_blind.py`,
  `apedp_dyn/discovery_l2/no_switch_route.py` and the rehearsal record `benchmarks/no_switch/rehearsal.json`.
- **Checks done:** every number of the rehearsal in section 7 recomputed from the raw record (exact); the plan's
  denominators, rule and consequences read against the runner line by line; the two questions the plan asked the
  reviewer answered.
- **Findings and what was done:**
  1. Reports that could not be scored, or not tried beyond the table, were in `S` as not wrong without the plan
     saying so. *Section 5 says so; the runner counts each kind apart.*
  2. One arm could mask the other. *The drawn arm's own `W >= 2 L` was added to the rule and the runner.*
  3. Keep `W >= 2 L` as written; say that reports accurate beyond the table do not block adopting. *Done.*
  4. Keep the curriculum's noise mix; show the drawn laws are not the rehearsal's. *The seed is the plan's digest;
     a drawn law that was a rehearsal law is marked and counted.*
  5. Freeze the step and the runner with the plan. *Done: `preregistration/DIGEST-NO-SWITCH.json`.*
  6. Say what the step does under `APEDP_TABLE_VOUCHING=first` and what `measured_range` then describes. *Said in
     `no_switch_route.py`.*
- **Frozen after the review:** 30 November 2026, plan SHA-256
  `1945365b6c46007a37a09550123366ad9ecdc20dea7e7687c9ed110323f73491`.

## Before the result

Not yet: the run waits for the reviewer's laws (`preregistration/no_switch_reviewer_laws.json`).
