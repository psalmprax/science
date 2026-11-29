# The owner's word of 29 November 2026: "take the best the decision"

The report of 28 November ended with three things waiting for the owner's word. On 29 November at
06:01 Berlin time the owner asked: `what is your decision for the 3 if you were me`. The answer
named a decision for each, and one thing beside them (merging `stage` into `master`), and said
that the new limit, the new route version and the merge each need the owner's explicit word. At
14:29 the owner answered: `take the best the decision`.

**Read as:** each recommendation is adopted. That reading was sent to the owner before the work
began, with the order of the work and this sentence: "If you meant only one of these, say which
and I'll stop the rest."

This file records each recommendation as it was put, what was done, what it does **not** cover
and what undoes it. No reviewer independent of the author has read any of it (AGENTS.md 1.6): one
could not be started in the session that did the work.

## An error in the answer of 06:01, corrected before the merge

The answer said that `master` was still the code of 16 November, 415 commits behind `stage`, and
that the merge of `stage` into `master` the owner had decided on 24 November was never made.
**All three statements were wrong.** That merge was made on 24 November (pull request #66).
`master` was the code of 24 November, 139 commits behind.

*Cause:* the working copy fetched `stage` only, so its record of where `master` stood was eight
days old, and the answer was written from it without asking GitHub. *Repaired:* the working copy
now fetches both branches. *Told to the owner:* before the merge, with the reason that still
held: `master` had none of the security repairs of 27 and 28 November.

## 1. A report that is accurate and is not the law's own form

*As recommended:* it does not count as a discovery. Keep the line that defines a wrong report, so
that no recorded result moves. Judge a new step by the laws it finds in their own form. Every
other report it adds must stay accurate on rows from a range twice as wide as the table's.

*Why:* an accurate fit is how an exponential got reported as an algebraic law on 28 November:
right inside the range of its rows and wrong beyond it. Of the 17 reports the step for decision 1
of that day added in development, 6 were the law itself and 11 were accurate fits that were not.

*Done:*

* Three named thresholds, in `specifications/discovery_checks_additions_v1.json`, pinned by hash
  in `apedp_dyn/conf/discovery_checks_additions.py`: `WIDER_ROWS_WIDEN` (0.5: each side of every
  input's range moves out by half the range's width), `WIDER_ROWS_CAP` (10: rows next to a pole of
  the true law are left out) and `WIDER_ROWS_MIN` (200: with fewer usable rows a law is not judged
  there). The owner's word named one number, twice as wide. The other two came with the measure
  the recommendation pointed to, the audit of 21 November that tried every recorded recovery on
  such rows (`scripts/check_recoveries_out_of_range.py`, audit M-23). In its committed record
  (`benchmarks/recoveries_out_of_range.json`) every recovery of the refined route holds there
  (174 of 174) and every one of the four-search route (189 of 189); 214 of 215 in the main
  search's result set, where the one that does not is a comparison engine's; and 171 of 173 in
  the language-model controller's, the two being the narrow passes that audit was made to find.
  All three values are that audit's, unchanged, and a test holds them equal.
* `apedp_dyn/discovery_l2/wider_rows.py`, the one place that applies them. It counts each
  reported law as the law, wrong, accurate beyond its table, or accurate and not testable beyond
  its table. "Wrong" now also means: accurate on the table's own range, not the law, and not
  accurate on the wider rows. The share of wrong reports is held to the limits of 25 November as
  before, with that meaning of wrong.
* The two plans drafted on 28 November now judge by the law's own form and count by this module
  (`preregistration/PREREG-NEXT-MEMBER-2026-11.md`, `PREREG-IMPLICIT-STAGE-2026-11.md`; both
  still drafts).

*Why a second file of thresholds.* `specifications/discovery_checks_v1.json` and the module that
pins it are two of the 45 files that PREREG-MMLM-ORDER-2026-11 holds byte for byte since
27 November, and the same file is one of the two the trustees are asked to sign for. A new entry
there would break the frozen plan's own check and change the message of the signing request. The
older six thresholds are untouched and still imported from the older module.

*Does not cover:*

* **Recorded results.** For plans frozen from 29 November; nothing recorded is judged again.
* **What the route in force reports.** It still reports laws of this kind, as it did (34 of the
  77 misses of the recorded portfolio run are such reports). Nothing a user sees has changed.
* **Real tables.** The measure needs the true law, so it judges a method on a benchmark. It says
  nothing about a law reported on a real table.
* **Good approximations.** Twice as wide is one distance. A quartic fitted to an exponential on
  [1, 3] reaches an R squared of 0.99899 there, just under the line; a quintic would pass. That
  is why "accurate beyond its table" is still not counted as the law.
* **The trustees' seal.** The new file is pinned in code only.

*What undoes it:* delete the three files and their two test files, and the sentence in AGENTS.md
1.3. No frozen plan uses them yet.

## 2. The outside note's repairs and its engine

*As recommended,* in this order:

1. **One new version of the route** with three repairs to how a law is chosen and vouched for:
   the last checks are handed every rival in fitted form; a fitting error drops the one candidate
   and no longer ends the reading; the next law of a group is tried when the shortest fails (the
   step of 28 November, folded in). Tested blind once. It replaces the route in force only if it
   passes what is fixed before the run, and then on the owner's word (AGENTS.md 1.5).
2. **A new PySR proposer** beside the frozen one: no function inside itself, duplicates told apart
   by shape. With it a time budget for the deeper pass, which takes 100 to 350 seconds on tables of
   three inputs where 30 were asked.
3. **Not the engine.** Its first step is the implicit-form proposer of 28 November. That proposer
   is run behind the product's search on GitHub's machines first. If it adds laws there, the
   engine has earned its build; if not, it joins the four sources of candidates that showed no
   gain beside the searches.

*State when this entry was written:* none of the three is built.

*Does not cover:* putting anything in force. A blind test needs a plan frozen after an
independent review (AGENTS.md 1.6), and none could be started from the session.

### Added the same evening: what was built, and what development showed

**1. The route: built, and the recommendation does not hold as it was put.**
`apedp_dyn/discovery_l2/fitted_class_route.py` has the three repairs. It was then measured in
development (`scripts/study_fitted_class_route.py`): the 122 tables the second family run left
without a law, with lists handed in three ways (the true form last of ten, alone, absent), 366
readings, and every report counted as point 1 above decides.

| last step | reported | the law | wrong | accurate beyond the table |
|---|---|---|---|---|
| the route in force | 134 | 111 | 14 | 9 |
| the three repairs, as recommended | 155 | 113 | 24 | 18 |
| comparing beyond the table, and nothing else | 118 | 104 | 5 | 9 |
| that, and the class's next law | 129 | 107 | 7 | 15 |
| that, and fitted rivals | 110 | 98 | 3 | 9 |
| all three changes | 122 | 102 | 5 | 15 |

* **The three repairs add 2 laws and 10 wrong reports.** Fitted rivals pass the checks' own tests
  more often. When the law taken fails a test, the frozen checks report the smallest law that
  passed in its place, and with fitted rivals that is often an approximation. The repair was
  meant to let a rival speak against the law. It also lets a rival take the law's place.
* **The route in force is itself over the limit on these tables by the new counting:** 14 wrong
  of 134 reports, where the limit of 25 November is 5 in 100. These are the hard remainder of one
  run with lists handed in, not a measured rate (audit M-48).
* **A fourth change, which was not in the recommendation and which the owner's word did not
  name,** lowers the wrong reports in every combination: the frozen checks' class rule also
  compares the laws on rows from a range twice as wide as the table's. Alone it takes the wrong
  reports from 14 to 5. It costs laws: 7 of 111, on tables where another law passed every test
  and parts from the true one beyond the table. It uses point 1's three thresholds for what
  "beyond the table" means; whether a rule inside the route should have thresholds of its own is
  the owner's to say.
* **On lists that do not hold the true form every version misses the limit** (3 wrong of 9
  reports at best). No last step can tell that the law was never proposed.

*What this does not show.* The lists were handed in, and the true form came with its exact
constants, which a search does not give; that flatters the route in force's own choice. The
fourth change was thought of on the same tables it was then counted on. So no version is chosen
here. The run of point 3 reads all eight last steps behind the product's search, and the choice
of what goes to a blind test waits for it.

*Recommendation as it now stands:* not "three repairs". Test blind the one change that lowered
wrong reports here, with or without the next law, once the run behind a search has shown which
holds there. That needs a frozen plan, and a frozen plan needs a reviewer who is not the author.

**2. The search stage: built, not measured.** `apedp_dyn/discovery_l2/search_stage_repaired.py`:
the deeper pass with the searches' own budget (`proposers/deep_pass_budgeted.py`); a fourth
search that rules out a function inside its own kind and hands its equations over across sizes
(`proposers/pysr_across_sizes.py`); and copies taken out before the ten places are filled
(`proposers/one_of_each_fit.py`). "Duplicates told apart by shape" was built as told apart by
fit: two proposals are one when the path's own fit of each gives the same values on the rows,
because two proposals of one shape whose refitted constants differ are different candidates.
PySR does not run where these were written, so every test of them uses a stand-in but one, which
runs on GitHub.

**3. The engine's first test: a run on GitHub's runners.** `scripts/run_search_repairs_dev.py`
reads 216 development tables three ways: the stage in force; the same with the implicit
proposer's first three formulas in the last three of its ten places; and the repaired stage of
2. Each reading goes through eight last steps, the route in force's and the seven variants of 1.
It is development: nothing was fixed beforehand and no result is recorded from it. The engine is
not started.

### The run behind the product's search (29 November, 16:13 to 18:01 UTC)

216 development tables, 30 seconds a search, on GitHub's runners
(`benchmarks/search_repairs/dev_run1.json`). Every reading ended; no search failed. Reports are
counted as point 1 decides.

**The route's last step, on the same readings of the stage in force:**

| last step | reported | the law | wrong | accurate beyond the table |
|---|---|---|---|---|
| the route in force | 60 | 35 | 17 | 8 |
| the three repairs, as recommended | 79 | 38 | 26 | 15 |
| comparing beyond the table, and nothing else | 19 | 12 | 4 | 3 |
| that, and the class's next law | 22 | 12 | 5 | 5 |
| that, and fitted rivals | 19 | 14 | 2 | 3 |
| all three changes | 23 | 14 | 4 | 5 |

* **The three repairs: 3 more laws, 9 more wrong reports.** The same verdict as on the lists.
* **Comparing beyond the table does not survive a real search.** It withholds 23 of the 35 laws
  to remove 13 of the 17 wrong reports. A search hands over many laws that pass every test on a
  table, some of them nearly always part beyond it, and the rule cannot tell which is the law,
  so it withholds them all. On the lists it had cost 7 laws of 111.
* **So no version goes to a blind test.** Nothing built for 1 is proposed for anything.

**The search stage, with the route in force's last step behind both:**

| stage | reported | the law | wrong | tables that gained / lost the law |
|---|---|---|---|---|
| in force | 60 | 35 | 17 | |
| with the implicit proposer's three formulas | 57 | 36 | 12 | 4 / 3 |
| repaired | 53 | 33 | 12 | 3 / 5 |

* **The repaired stage does what it was built for and finds no more laws.** Its searches ended
  within 72 seconds on every table; the stage in force took 181 seconds at the median on tables of
  three inputs and up to 304. Copies were taken out on 187 tables. 3 tables gained the law and 5
  lost it, which is no difference.
* **The implicit proposer shows no gain behind the product's search:** 4 tables gained the law
  and 3 lost it. *By the rule this point was adopted with, the engine has not earned its build,*
  and the proposer joins the sources of candidates that showed no gain beside the searches. The
  owner may overrule that. One thing in its favour is not a gain yet: on time dilation, where the
  route in force reported a wrong law on all six tables, two became the law itself.

**What the run found that nobody asked it:**

* **By the counting of point 1 the route in force reported 17 wrong laws in 60 on these tables,**
  behind its own search. The limit of 25 November is 5 in 100. On tables of three and four
  inputs: 11 reports, none the law, 6 wrong. On time dilation: wrong on all six tables. *These
  tables were chosen for being hard* (122 of them are the ones an earlier run left without a law;
  40 are beyond the conditions the route was measured on), so 17 in 60 is not the route's rate.
  And the run does not say how many of the 17 are wrong on their own table and how many only
  beyond it. But it is what the new counting was adopted to show, and the route in force is as it
  was (audit M-48).
* **On 4 of the 216 readings a proposal would have ended the route in force's reading in an
  error** (audit M-49). The screen dropped it; none of the four then reported a law.

*Two things this run cannot say.* It has no arm with the stage's first seven proposals alone, so
a table gained with the implicit formulas may have been gained by the three proposals they
displaced. And two searches of one table do not always give the same laws, so a difference of two
or three tables between stages is not a difference.

*What is in force after all of point 2:* what was in force before it.

## 3. Deploying

*As recommended:* not now. *Done:* nothing was changed; the repository variable `DEPLOY_TO_FLY`
is not set.

*Why:* the image serves the older package's API (`apedp.api`), not the route the recorded results
are about. Two outside reviews in two days each found faults in code that faces the network, and
nobody but their author has reviewed the repairs. And the image is built by the main workflow only
once every gate is green, the trustees' signature included.

*For later, as recommended:* a private deployment first, with `APEDP_API_KEY` set (the API refuses
to start without it), and a public one only as the break-the-referee challenge of the trust-first
plan.

## The merge of `stage` into `master`

*As recommended:* now, whatever is decided about deploying, because `master` is what a visitor to
the public repository sees and it had none of the security repairs.

*Done:* pull request #75, merged on 29 November at 13:35 UTC. `master` is `01c5f76`, a merge
commit whose files are exactly those of `stage` at `ef6002c` (the same tree). `stage`'s checks
had run on that commit the day before: the full suite passed on Python 3.10, 3.11 and 3.12, and
every job was green except the trustees' signature.

*What it started on `master`:* the main workflow; a check that the Docker image builds, which
builds it, starts it and throws it away (nothing is published); the native wheels, kept as build
artefacts and not published. Nothing was deployed.

*The checks on `master` after the merge* (run 46268285217 on `01c5f76`): the full suite passed on
Python 3.10, 3.11 and 3.12, and "Everything except the trustees' signature" is green. The
workflow as a whole is red for the trustees' signature alone, as it is on `stage`.

*What undoes it:* a revert of the merge commit on `master`, through `stage`.
