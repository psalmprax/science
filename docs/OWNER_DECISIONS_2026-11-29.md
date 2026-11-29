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

*State when this entry was written:* none of the three is built. Each is recorded below as it is.

*Does not cover:* putting anything in force. A blind test needs a plan frozen after an
independent review (AGENTS.md 1.6), and none could be started from the session.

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

*What undoes it:* a revert of the merge commit on `master`, through `stage`.
