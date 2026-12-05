# The owner's word of 5 December 2026: "do all the 3 aboves", and the question about hybrids

The report on idea 12 (ask for a measurement beyond the table) ended with three questions for the owner:

1. Should the product have a mode that asks for measurements? If not, it stays a research result.
2. Should a fresh confirmation be run, on new tables and traps from another generator, with the budget fixed first?
3. Should the second borrowed idea be built: searching log y, 1/y and y² as well as y?

At 02:30 Berlin time the owner answered: `do all the 3 aboves but do you think there is options of hybrid approach
in what you are doing above?`

**Read as:** yes to each of the three, and a question to be answered: whether the approaches can be combined. This
file records what was done on each, what it does **not** cover and what undoes it. Nothing here was read by a
reviewer independent of the author (AGENTS.md 1.6): none could be started in the session that did the work.

## 1. A mode that asks for measurements

*Done:* `apedp_dyn/discovery_l2/ask_mode.py`, and two additions to `apedp_dyn/ui/route_endpoint.py`.

* A request to `POST /api/discover/route` with `"ask": true` gets a `confirmation` beside the reading. It names a row
  beyond the table to measure, and an `id`.
* `POST /api/discover/confirm` takes the `id` and the readings so far, one more each time, and answers with the next
  row or with what the readings left of the route's report: confirmed, refuted, not confirmed, or not pinned.
* The check is idea 12's *verify*: the route's report is kept only if at most two readings confirm it, and no other
  formula is put in its place. A confirmed formula is labelled "screened predictive equation, confirmed by
  measurements beyond its table". It is still not called a law (decision memory, D-13).
* Open checks are kept in the server's memory under a random name, so no formula ever comes back from a caller to be
  parsed. A restart forgets them, and a server run as several processes may not find a check another process opened;
  the reply then says so and the caller sends the table again.

*What it does not cover:*

* **The default is unchanged.** Without `"ask": true` a reading is what it was, field for field (a test compares them).
* **It is experimental.** Its record is development evidence on 654 tables that had been inspected, and by the pass
  marks written before that run it **failed on the trap tables**: it withholds true laws their tables do not pin
  down. The reply carries that record and says so.
* **Its constants are not named thresholds.** The slack, the number of measurements and the others are a prototype's
  own. `specifications/discovery_checks_additions_v1.json` could not be edited from this session, so they are not
  pinned. Until the owner names and pins them, this mode stays experimental (AGENTS.md 1.3).
* **The dashboard does not show it.** `apedp_dyn/ui/dashboard.html` and `ui/server.py` are frozen files. The mode is
  reached through the two endpoints.
* It checks a report. Where the route reports nothing, it says so and asks for nothing.

*What undoes it:* remove the two `app.post` lines for `/api/discover/confirm` and the `ask` argument in
`route_endpoint.py`; nothing else calls `ask_mode.py`.

## 2. A fresh confirmation run (round 3 of the wrong-report loop)

*Done:* started on GitHub's machines on 5 December.

* 300 curriculum tables at 1 % noise, none sharing a structure with a law of round 1 or round 2
  (`scripts/run_wrong_report_diagnosis.py --set drawn3`, branch `wrong-report-run-3`).
* 120 tables of a second trap generator at 1 % noise (`apedp_dyn/recursion/trap_laws_2.py`, `--set traps3`, branch
  `wrong-report-traps-3`). Its six families are aimed at the mode.
* The second search and the views on the same tables (`scripts/run_search_recall.py --arms views`, branch
  `search-recall-run-3`).
* The arms, their predictions and their pass marks are in `docs/WRONG_REPORTS_LEDGER.md`, committed before any
  record of the run was fetched.

*What it does not cover:* with 420 tables it screens. It can kill an arm; it cannot promote one. The traps were
written by the author of the mode, so they are aimed at it and are not independent of it. The promotion run the
report rule describes (750 to 800 tables, a blind out-of-vocabulary arm, a cold review) is still held.

*What undoes it:* nothing in force depends on it. The run branches are never merged.

## 3. S8: views of the target

*Done:* `apedp_dyn/recursion/view_search.py`, with its test and an arm of the search-recall runner. Its prediction and
kill criterion were in `docs/SEARCH_RECALL_LEDGER.md` before it was built. A development check on round 2 adds the law
on 5 of the 160 tables where it was on no list: the low end of the prediction. Round 3 scores it on fresh tables.

*What it does not cover:* nothing in force calls it. An extension (logarithms of shifted leaves) was tried on made-up
laws and dropped.

## The question: is a hybrid possible?

Yes, in four ways (`docs/WRONG_REPORTS_LEDGER.md`, the section on the owner's question):

1. **More lists, one judge.** A measurement makes extra proposers safe: when the law is on any list it is picked,
   and a wrong candidate is refuted. Done for the second search and the views; round 3 scores both.
2. **Learn, then test.** A report its table does not pin down is pinned by a reading where it is least sure, and
   tested by a later one. Built (`contrast_beyond.hybrid`). In development it brings back all 8 trap laws that were
   withheld, and 6 wrong reports that were loose.
3. **Selected is not tested.** A contender is confirmed only by readings asked to test it while it led. Built, in
   the same function.
4. **A fixed table: its own outer rows as the measurement.** Not built; it needs the search run again on part of
   each table.

The hybrid is an arm of round 3. It is not the product's mode: that is *verify*, the arm with a record.

## What round 3 showed, for each of the above (5 December 2026, later the same day)

The full record is in `docs/WRONG_REPORTS_LEDGER.md` (round 3 result), `docs/SEARCH_RECALL_LEDGER.md` (S8 on round 3)
and `benchmarks/wrong_reports/round3_arms.json`. The marks were fixed before any of the round's data was fetched.

* **The mode that asks (decision 1).** On 299 fresh tables it kept 59 of the route's 60 true laws and left 4 wrong
  reports of 98, where the route has 64 of 196. On the 120 traps written against it, it left 1 wrong report of 37
  and withheld 12 of 38 true laws. That misses the mark fixed for it (keep 90 %), so it is killed as a candidate
  for a promotion run. It stays opt-in and experimental, and its reply now shows this round.
* **The fresh run (decision 2).** Every arm met its marks on the fresh tables and missed one on the traps. On new
  structures the route in force reports one wrong formula in three: 64 of 196, and 30 of 87 on the traps.
* **The views (decision 3).** S8 survives its kill criterion: the law is among the candidates on 17 more tables of
  300, or 10 to 12 counted as written. At the end of the line it adds no true laws.
* **The hybrid.** It is the arm nearest the marks. On the fresh tables it reports 79 true laws against the route's
  60, with 3.4 % wrong. On the traps it reports 39 against 38, with 5.8 % wrong: one report over the limit. It meets
  every mark in one draw of five. "More lists, one judge" held for wrong reports, which fall with the views'
  candidates, and not for true laws, which fall by two.

*What follows is the owner's.* Nothing is started. The four open points are at the end of the ledger's round 3 result:
whether the checking mode's mark fits an opt-in check, a next version tried on traps from another author, the error
the search in force raised on one table, and a second count for reports written at the law's own size.
