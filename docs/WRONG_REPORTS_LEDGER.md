# Wrong reports: the research ledger

**Started 30 November 2026, on the owner's word ("do not stop until you find a top notch solution").** The route in
force reports too many wrong laws behind the product's own search. This ledger holds the bar, what is known, every idea
with its kill criterion written before it is tried, and every result. It is development work: nothing here changes
what is in force, and a solution goes to a frozen blind test with an outside cold review before it is proposed
(AGENTS.md 1.5 and 1.6).

## The bar

* **Counting:** the owner's of 29 November 2026. A report that is not the law's own form is wrong, unless it stays
  accurate on rows from a range twice as wide (`apedp_dyn/discovery_l2/wider_rows.py`).
* **Target:** a share of wrong reports at most `REPORTED_WRONG_SHARE_MAX` (5 %), with its 95 % upper bound at most
  10 % (`discovery_checks_v1.json`). It is measured behind the product's own search, on tables not chosen for the
  method.
* **Cost allowed:** at least 90 % of the true laws the route in force reports are kept, unless the owner states
  another trade.
* **Top notch:** the target met in development; then a red-team arm (tables built to fool the step) survived; then a
  frozen blind test met it.

## What is known (before round 1)

| run | tables | step | reported | the law | wrong | accurate beyond |
|---|---|---|---|---|---|---|
| no-switch rehearsal, 30 Nov (`benchmarks/no_switch/rehearsal.json`) | 240 ordinary development | in force | 142 | 85 | 24 (16.9 %) | 33 |
| | | without the switch | 107 | 84 | 9 (8.4 %) | 14 |
| edge-test run, 30 Nov (`benchmarks/edge_rows/dev_run1.json`) | 216 chosen for being hard | in force | 56 | 28 | 16 | 12 |
| | | without the switch | 43 | 28 | 11 | 4 |

* On the rehearsal's tables, the switch fired only at 1 % noise, never at noise 0.
* 10 of the 11 wrong reports left without the switch (216-table run) are accurate on the table and smooth beyond it;
  none sits at a pole. No check of the table's own rows can see them.
* Neither record keeps the laws or the candidates, so no idea could be tried offline. Round 1 collects them.

## Rounds

### Round 1: data (started 30 Nov 2026)

`scripts/run_wrong_report_diagnosis.py` (`.github/workflows/wrong-report-diagnosis.yml`, branch `wrong-report-run-1`):
240 fresh curriculum tables (seed 20261201, neither the rehearsal's nor the frozen plan's), each read twice by the
stage and route in force (seeds 0 and 1). It keeps the true law, every candidate refitted as the route refits and
counted, and what each step reported and why. *Result: not yet run.*

### Test bench (30 Nov 2026)

`scripts/replay_wrong_reports.py`: the search is the slow and random part of a reading, and the route after it is
fast and deterministic. Replaying a reading's recorded candidates through the route gave its recorded report again on
every development table tried. So a change to the route is tried on round 1's readings without searching again, and
variants are compared on identical candidates. Its first variant, *pooled*, runs the route on both readings'
candidates together. On the first real table of round 1, the true law was in only one reading's list.

### Red-team arm (30 Nov 2026)

`apedp_dyn/recursion/trap_laws.py` is a second generator, not the curriculum, for the trap arm AGENTS.md 1.6 asks of
a blind test. Its laws turn just beyond the table: saturation, a late peak, an onset, a slow wave, a far pole, and a
log singularity below the table. On most of them, the lowest polynomial that fits the table fails on the range twice
as wide. An idea that passes development faces these tables before any plan is written. A baseline is queued behind round 1: the same diagnosis on 120 trap tables (branch `wrong-report-traps-1`), so every idea is measured on them too.

## Ideas

Each idea has a kill criterion fixed before it is tried. On the recorded readings, an idea is killed if it removes
less than 30 % of the wrong reports or loses more than 10 % of the right ones.

| # | idea | mechanism | status |
|---|---|---|---|
| 1 | never switch | withhold where the last checks would swap in another member of the class | blind test frozen (PREREG-NO-SWITCH-2026-11), waiting for the reviewer's laws |
| 2 | stability | report only a form that both independent readings reach (or both halves of the rows) | to try on round 1's data |
| 3 | identifiability | withhold when a candidate of equal or lower size also fits within the noise and diverges beyond the range; the loose form (any rival) lost 23 of 35 right laws on 29 Nov | to try on round 1's data, with the rivals restricted |
| 4 | description-length margin | report only when the law beats the next candidate by a margin in bits | to try on round 1's data |
| 5 | combinations of 1 to 4 | each combination is its own idea | after 2 to 4 |
| 4 | (description length, built) | `margin(...)` in the analysis: report only when the law is shorter than the shortest candidate of another form by 2, 10 or 30 bits (4 bits per unit of size) | to try on round 1's data |
| 7 | pooled searches | the route on the candidates of two independent searches together: more chances that the true form is on the list, at the cost of more rivals | to replay on round 1's data; kill if it adds wrong reports faster than laws (wrong share no lower than the route in force's) |
| 6 | measurement beyond the range | ask the data source for rows outside the table (a simulator, or the user) | needs a source that can be asked; not available for a static table |
| — | edge test | hold out each input's edges, refit, test | dropped 30 Nov: three faults; withheld 2 wrong reports and 0 right ones |
