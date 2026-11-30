# PREREG-NO-SWITCH-2026-11: does the route's last step report fewer wrong laws if it stops switching?

**Status: draft, not frozen. Waiting for a cold review by someone who did not take part in the work (AGENTS.md 1.6).**
The owner asked for this plan on 30 November 2026 and asked for it to go to the outside reviewer before it is frozen.
Nothing in force changes because of it: its result proposes, and the owner decides (AGENTS.md 1.5).

## 1. The question

When the law the route takes fails one of the last checks' tests, the frozen checks (`vouching_v2.vouch`) report the
smallest other law of the class that passed: the switch. `apedp_dyn/discovery_l2/no_switch_route.py` reports nothing
then. Does that remove more wrong reports than right ones, on tables the change was not developed on?

**What is known before the run** (development only, the same 216 hard tables both times): behind the product's search
the switch reported 15 laws on 29 November (10 wrong, 3 the law, 2 accurate beyond the table) and 13 on 30 November
(5 wrong, 0 the law, 8 accurate beyond). The tables were chosen for being hard, and the change was thought of on them.

## 2. What is compared

Two last steps on one record of the frozen path, so that the two differ in that step and nothing else:

* **in force:** `vouched_route_v2.checked`;
* **no switch:** `no_switch_route.checked`.

Each table is searched once by the product's stage in force (`hard_exit.stage_in_force_that_cannot_hang`, 30 seconds a
search), read once by the frozen path (`default_route.discover_law`, absolute noise), and both last steps are applied to
that record. The no-switch step can only withhold: every report it makes, the step in force makes too.

## 3. Tables

* **Drawn (240 tables):** laws from the curriculum generator (`apedp_dyn/recursion/curriculum.py`,
  `Curriculum(seed).batch(240, ...)`), at the generator's own levels and noise levels. The seed is the first 15 hex
  digits of this plan's SHA-256 as frozen, so no one, the builder included, has seen these laws before the run.
* **The reviewer's (2 tables a law):** laws written by the outside reviewer after this plan is frozen, from their own
  knowledge and not from the curriculum generator, aimed at the switch if they wish (AGENTS.md 1.6: traps the check was
  not developed against). Each at 1 % and 5 % noise, with the curriculum's rows (700 to fit, 300 in the pool, 400 to
  score; inputs on [1, 5]). The file `preregistration/no_switch_reviewer_laws.json` (`{"laws": [{"text", "inputs"}]}`)
  is pinned by its SHA-256 in `scripts/run_no_switch_blind.py` before the run. The reviewer may send between 20 and 60
  laws of one to four inputs named `x0`, `x1`, ...

## 4. Counting

Each report is counted as the owner decided on 29 November 2026 (`apedp_dyn/discovery_l2/wider_rows.py`): the law
itself (its form, by `scripts/study_family_stream.score`); wrong (not accurate on the table's own range, or accurate
there and not on rows from a range twice as wide); or accurate beyond the table. A reading that ends in an error
reports nothing under both steps. The runner is `scripts/run_no_switch_blind.py --mode final`; it refuses to run until
the two digests are pinned.

## 5. Decision rule, fixed now

Over both arms together, take the reports the step in force made by switching: `S` of them, `W` wrong, `L` the law.

| outcome | condition | consequence |
|---|---|---|
| **adopt** | `S >= 10`, `W >= 2 L`, and the lower bound on `W / S` at confidence `REPORTED_WRONG_SHARE_BOUND_CONFIDENCE` (0.95, one-sided, Clopper-Pearson) is above `REPORTED_WRONG_SHARE_MAX` (0.05) | propose to the owner that the route stop switching |
| **too few to decide** | `S < 10` | no proposal; the switch is rare on such tables, and the plan says so |
| **not adopt** | otherwise | no proposal |

The two thresholds are the named ones of 25 November (`specifications/discovery_checks_v1.json`), used for what they
mean: the share of wrong reports and the confidence of its bound. The 10 and the factor 2 are this plan's. Both arms
are also reported apart; the decision is on both together.

Also reported, deciding nothing: reports, laws and wrong reports of each step, and whether each meets the limit on
the share of wrong reports (`report_share.verdict`).

## 6. What it does not show

* It does not show that the route meets the limit with or without the switch: development says neither does on hard
  tables (11 wrong of 43 at best).
* It measures the last step behind one search stage at one budget, with absolute noise, on invented laws.
* "The law" is judged by form on clean rows; "wrong" by the 2x range, which needs the true law, so none of it can be
  counted on real tables.

## 7. Before freezing

1. **Rehearsal** on development laws (`--mode rehearsal`, another seed), to see how often the switch reports anything on
   tables that were not chosen for being hard. If it is rare, 240 tables cannot reach `S >= 10`, and the size of the
   drawn arm is changed here before freezing. *Result (30 November 2026, GitHub run 46457816128 on commit `94365d2`,
   record `benchmarks/no_switch/rehearsal.json`):* 240 development tables (seed 20261130), no errors. The switch
   reported on 35 of them: `S = 35`, `W = 15`, `L = 1`, and 19 accurate beyond the table; the lower bound on `W / S` is
   0.286, so the rule would propose adopting. The switch fired only on the 120 tables with 1 % noise (35 of them), never
   on the 120 without noise. The step in force reported 142 laws, 24 wrong (16.9 %); never switching reported 107,
   9 wrong (8.4 %); both miss the limit. `S` is well above 10, so the drawn arm stays at 240 tables. Two things for
   the reviewer, not changed here because the builder has now seen development results: the rule weighs `W` against
   `L` only, while never switching also withholds the reports that are accurate beyond the table (19 here, more than
   the 15 wrong ones); and the curriculum gives half its tables no noise, where the switch did not fire at all.
2. **Cold review** of this plan against `scripts/run_no_switch_blind.py` and `no_switch_route.py`: the denominators, the
   rule and its consequences against what the runner computes. Its findings and what was done about each go into the
   result.
3. **Freezing:** this file's SHA-256 and the reviewer's laws' SHA-256 are pinned in the runner, in one commit, before
   the run. Then the run, once; deviations are recorded beside the result, never in this file.
