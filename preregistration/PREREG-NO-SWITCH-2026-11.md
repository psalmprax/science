# PREREG-NO-SWITCH-2026-11: does the route's last step report fewer wrong laws if it stops switching?

**Status: frozen on 30 November 2026, after a cold review by an outside reviewer who did not take part in the work
(AGENTS.md 1.6; section 7). Not run: the run waits for the reviewer's laws.** This file's SHA-256, and those of the
other files the run depends on, are in `preregistration/DIGEST-NO-SWITCH.json`. The owner asked for this plan on
30 November 2026. Nothing in force changes because of it: its result proposes, and the owner decides (AGENTS.md 1.5).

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
  is pinned by its SHA-256 in `preregistration/DIGEST-NO-SWITCH-LAWS.json` before the run. The reviewer may send
  between 20 and 60 laws of one to four inputs named `x0`, `x1`, ...; the runner refuses a file outside that before
  any table is read.
* A drawn law that is also one of the rehearsal's 240 laws (section 7) is marked in the record, and the number of
  them reported; it decides nothing. The seed comes from this file's digest and is unrelated to the rehearsal's, so
  any such law is there by chance.

## 4. Counting

Each report is counted as the owner decided on 29 November 2026 (`apedp_dyn/discovery_l2/wider_rows.py`): the law
itself (its form, by `scripts/study_family_stream.score`); wrong (not accurate on the table's own range, or accurate
there and not on rows from a range twice as wide); or accurate beyond the table. A reading that ends in an error
reports nothing under both steps. The runner is `scripts/run_no_switch_blind.py --mode final`; it refuses to run until
the frozen files and the reviewer's laws are pinned and match (section 7).

## 5. Decision rule, fixed now

Over both arms together, take the reports the step in force made by switching: `S` of them, `W` wrong, `L` the law.
`S` counts every such report, whatever it is counted as: one accurate beyond the table, one that could not be tried
beyond its table, and one that could not be scored at all are each in `S` and none is wrong, which can only make
adopting harder. The record counts each kind apart. Reports accurate beyond the table are reported and do not block
adopting: by the owner's counting of 29 November they are not the law, and never switching withholds them with the
wrong ones.

| outcome | condition | consequence |
|---|---|---|
| **adopt** | `S >= 10`, `W >= 2 L`, the lower bound on `W / S` at confidence `REPORTED_WRONG_SHARE_BOUND_CONFIDENCE` (0.95, one-sided, Clopper-Pearson) is above `REPORTED_WRONG_SHARE_MAX` (0.05), and on the drawn arm alone `W >= 2 L` too | propose to the owner that the route stop switching |
| **too few to decide** | `S < 10` | no proposal; the switch is rare on such tables, and the plan says so |
| **not adopt** | otherwise | no proposal |

The drawn arm's own `W >= 2 L` is there so that the reviewer's laws, which may be chosen to trap the switch, cannot
make the proposal by themselves.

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
   rule and its consequences against what the runner computes. *Done on 30 November 2026 by the owner's outside
   reviewer, on commit `e29194b`.* It checked every number of item 1 against the raw record and found them exact.
   Its findings, and what was done about each:
   * the two questions of item 1: keep `W >= 2 L` as written, and say in section 5 that reports accurate beyond the
     table do not block adopting; keep the curriculum's mix of noise. *Done: section 5.*
   * reports that could not be scored, or not tried beyond the table, were in `S` as not wrong without the plan
     saying so. *Section 5 says so, and the runner counts each kind apart.*
   * a guard so that one arm cannot mask the other: `W >= 2 L` on the drawn arm alone as well. *Added to the rule
     (section 5) and to the runner.*
   * show that the drawn laws are not the rehearsal's. *The seed is this file's digest; a drawn law that is also a
     rehearsal law is marked and counted (section 3).*
   * freeze the step and the runner with the plan. *Done: item 3.*
   * say what the step does with `APEDP_TABLE_VOUCHING=first`, and what `measured_range` then describes. *Said in
     `no_switch_route.py`: it withholds there too, and the mark describes the law kept as tentative.*
3. **Freezing:** the files the run depends on are pinned by their SHA-256 in `preregistration/DIGEST-NO-SWITCH.json`
   (this file; `scripts/run_no_switch_blind.py`; `apedp_dyn/discovery_l2/no_switch_route.py`;
   `.github/workflows/no-switch-final.yml`, which runs it; `apedp_dyn/recursion/curriculum.py`, which draws the
   laws; `apedp_dyn/discovery_l2/wider_rows.py`, `report_share.py` and `scripts/study_family_stream.py`, which count
   the reports). The reviewer's laws are pinned in `preregistration/DIGEST-NO-SWITCH-LAWS.json` when they arrive,
   before the run. The runner refuses to start unless every file is the one pinned, and records the digest of every
   repository file each shard loaded. Then the run, once; deviations are recorded beside the result, never in this
   file.
