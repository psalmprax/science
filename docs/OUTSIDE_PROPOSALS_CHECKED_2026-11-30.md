# An outside assistant's diagnosis and two designs, checked (30 November 2026)

The owner passed on an outside assistant's answer to "the system might be average, how can you develop it into top
notch or invent new system". It read the code at `stage` `ca27549` and the committed records. This file says what of
it is true, what was done about it, and what is proposed. Development and review only. Nothing here changes what is
in force. Checked by the author of most of the code it criticises, and by nobody else.

## 1. The two bugs it calls live: both real, both repaired

| claim | checked | done |
|---|---|---|
| `exp(1e9999)` holds the formula parser | Yes. `exp`, `sinh` and `cosh` of a constant with a decimal number in it are worked out to full precision; the cost grows faster than the number's digits (0.005 s at 1e100, 0.15 s at 1e600, 0.4 s at 1e999, over 20 s at 1e9999). `exp(1e9999 + I)`, `exp(2*1e9999)` and `exp(1e9999 + 0*x)` did the same. `apedp.safety` re-exports the same parser. | `apedp_dyn/safety.py`. The first fix looked at three functions and at real parts only; a second outside review the same morning found two more ways through, and a sweep of every allowed function found the rest. The fix as it now stands is in audit M-51. |
| `_root_.sorryAx` passes the Lean check | Yes. The check refused `sorry`, `admit` and `sorryAx` only when no dot stood before them, so the same axiom by its full name passed. | `apedp_referee/proof_evidence.py`: `sorryAx` is refused with any prefix. Audit M-52. |

The repository's 53,659 formula strings parse the same before and after the parser repair (the comparison of
28 November, run again after each of the two fixes).

**A second outside review the same morning** confirmed the Lean fix and found two more ways through the parser:
`sin(1e9999*I)` and a long product of `1000!`. Both were real. A sweep of all 35 allowed functions with huge
complex and exact arguments then found more of the same kind, and all of them are now held (audit M-51). One line of
the first fix is reversed by the second: `exp(10**900)` is now refused, since an exact number given to any function
is held to 1,000 bits.

## 2. Its diagnosis, claim by claim

| claim | verdict |
|---|---|
| 10 of the route in force's 17 wrong reports behind the search come from its last checks' switch (the smallest other law that passed is reported when the taken one fails) | **True** (`benchmarks/search_repairs/dev_run1.json`). Of the 15 laws reported through the switch, 10 are wrong, 3 the law, 2 accurate beyond the table. This is the most useful point in the answer. See section 3. |
| The implicit proposer's own formulas gained no law | **True.** On the 4 tables that gained the law with its formulas in the stage, the law the path took was none of them. |
| The shape test tests all monomials up to degree four, so its 80 % power rule needs a large effect | **True in substance.** `DEGREE = 4`, capped at 160 shapes (the third degree left out beyond it). The power rule withheld 38 of the 52 readings of the true form lost at 5 % and 10 % noise (28 November). |
| The contrast's verdict depends on what else is proposed | **True**, already recorded: 8 of 160 tables changed with an unrelated law put first (`benchmarks/family_stream/dev_list_sensitivity.json`). |
| The last checks do not use the pool's labels | **True.** They are given the pool's inputs only (`vouched_route_v2.py`). |
| Relative-noise weights divide by `max(|prediction|, 1e-300)` | **True** (`contrast_confirmation.py`); it is how M-24 and M-49 arise. |
| Rust: `from_expression` does not parse; the validation pipeline invents its noise test and its bootstrap has no variance; `probe_singularity` sweeps one input at a time | **True.** `from_expression` stores the text and a complexity of 1. `noise_robustness_test` multiplies the error by a formula of the noise level. `bootstrap_estimate` averages circular shifts, which all have the same mean, so its spread is always zero. None of these is called by the table route. The validation pipeline is used by the older package (`apedp/advanced_search.py`) and `probe_singularity` by `apedp/model_synthesis.py`, both outside the route in force. Recorded as M-53, not repaired. |
| The numbers it quotes from five records (30 of 61, 29 of 118, 0 of 240, 1 of 120, 35 of 60) | Each matches its record. |

## 3. What the switch finding gives, counted from the records

Withholding a law where the route in force would switch to another, and changing nothing else (reported / the law /
wrong / accurate beyond the table):

| | the route in force | withholding instead of switching |
|---|---|---|
| behind the product's search, 216 development tables | 60 / 35 / 17 / 8 | 45 / 32 / 7 / 6 |
| the repaired search stage, same tables | 53 / 33 / 12 / 8 | 41 / 31 / 6 / 4 |
| lists handed in, 366 readings | 134 / 111 / 14 / 9 | 107 / 89 / 11 / 7 |

Behind a search it removes 10 of 17 wrong reports for 3 laws: the best trade any change has given on these tables.
On the lists it removes 3 wrong reports for 22 laws, because there the switch often reached the true form, which was
handed in with its exact constants. Even behind the search it leaves 7 wrong in 45, far above the limit of 5 in 100.
And these tables were chosen for being hard. It is counted from the rows, not built and not tested blind.

## 4. Its two designs

**Path A: a new referee and a new route beside the frozen ones.** What is sound in it:

* *Slab extrapolation with real labels* (hold out each input's edges, refit on the interior, test on the held-out
  rows). This answers exactly what failed on 29 November: comparing laws beyond the table had no labels there, so
  any rival that parted from the law could veto it. Here the rows beyond the interior are real. It costs rows on
  small tables. This is the change I would test first.
* *Never switch* (section 3).
* *Interval arithmetic over the box for poles and domains.* Sound, and the open M-34.
* *Typed outputs* (one law, a class, too little data): close to what the route records already; worth making explicit.

What is claimed beyond its evidence: the one-degree-of-freedom cross-fitted test is said to have "exact finite-sample"
error control and "5 to 9 times" the power. Splitting the rows halves what each half sees, and the power depends on
how well the residual predictor learns the misfit. Neither number is measured anywhere. Its first kill test is to run
"on the existing candidate pools of the 216 tables", which cannot be done: the records hold no laws or candidates, by
design. It needs a new run on GitHub's runners, about two hours.

The rank-2 and rank-3 tensor trains rest on a correct observation: the functions a core spans do not change under a
gauge transformation. Turning that span into named one-input functions is the hard part, and the answer does not show
it can be done on noisy rows.

**Path B: a new system from first principles.** A research programme of five parts (symmetry reduction, an e-graph with
exact derivatives, interval proofs, a calibrated referee, active design across tables). Each part is a known line of
work. Nothing in it is measured, and building it is months of work. Not started.

## 5. Proposed, for the owner's word

1. **A development run of three last steps behind the product's search,** on the 216 tables again: the route in
   force; the same withholding instead of switching; and that with slab extrapolation added, using real held-out
   rows. Counted as decided on 29 November, with a fourth count kept apart: wrong on the table itself, or only
   beyond it. About two hours on GitHub's runners. Then, only if one of them meets the limit on these tables, a plan
   for a blind test, frozen after a review by someone who is not the author.
2. **Not now:** the new referee as a whole, the tensor trains of higher rank, the Rust core, Path B.

## 6. The run of 30 November: no version meets the limit

`scripts/run_edge_rows_dev.py` on GitHub's runners (`benchmarks/edge_rows/dev_run1.json`; branch `edge-rows-run-1` at
`181b5e7`): the 216 development tables, each searched once by the stage in force at 30 seconds a search, four last
steps on the one reading. One of twelve shards was lost when GitHub's runner shut down, and was run again. Counted as
decided on 29 November (reported / the law / wrong / accurate beyond the table):

| last step | reported | the law | wrong | accurate beyond | wrong on the table | wrong only beyond it |
|---|---|---|---|---|---|---|
| the route in force | 56 | 28 | 16 | 12 | 2 | 14 |
| never switching | 43 | 28 | 11 | 4 | 1 | 10 |
| the edge test | 54 | 28 | 14 | 12 | 1 | 13 |
| both | 43 | 28 | 11 | 4 | 1 | 10 |

* **Never switching cost no law here.** The switch reported 13 laws: 5 wrong, 8 accurate beyond the table, none the
  law. Over this run and the one of 29 November together it reported 28: 15 wrong, 10 accurate beyond, 3 the law.
* **The edge test withheld 2 wrong reports and no right one** (both on tables of three and four inputs), and nothing
  that never switching did not already withhold.
* **What is left is not in the table.** 10 of the 11 wrong reports left are accurate on the table's own range, and
  none of them is a pole beyond it: they are smooth laws that agree with the true one on the table and its edges and
  part from it further out. No test of the table's rows can see them, whatever it does with them. Three are time
  dilation at 5 % and 10 % noise; seven are tables of the family stream or of three and four inputs.
* **The share of wrong reports: 11 of 43 at best, against a limit of 5 in 100.** So no blind test is proposed. The
  tables were chosen for being hard, so neither 16 of 56 nor 11 of 43 is the route's rate.

*What would reach what is left:* rows from beyond the table's range, measured. The route already asks for rows it
chooses (`measure`); in these benchmarks it may only ask inside the range. Where an experiment can be run, asking
outside it is the one lever on this kind of wrong report. It is not built.

*Never switching on its own* removed 15 wrong reports over two runs for 3 laws. It still misses the limit, so it
meets no rule for a blind test. Whether to test it blind anyway, as a step that lowers the wrong reports without
reaching the limit, is the owner's to decide.

## 7. A third review the same afternoon, and what was done

The owner passed on a third review, with a reply that agreed: drop the edge test, draft a blind test of never
switching for cold review, fix the parser by design rather than by case, and fix the Lean reading.

* **The parser: every one of its 20 formulas was real**, in four classes, and so were `u(2000)` being refused and a
  derivative's order slipping through. The cause was that the check and the evaluation were two parses. There is one
  now (audit M-51), and a parse in a separate process with a time and memory limit for formulas from web requests.
* **The Lean reading: the raw-string bypass was real,** and an interpolated string hid code the same way (M-52).
* **The run's numbers it quotes match the record.** Its three findings in `edge_rows.py` are recorded there and not
  repaired, since the edge test is dropped.
* **Never switching:** a module, a runner and a plan, `preregistration/PREREG-NO-SWITCH-2026-11.md`, drafted for the
  reviewer. A rehearsal on development laws comes first, to see whether the switch fires often enough on tables not
  chosen for being hard; if it is rare, the plan's drawn arm is made larger before it is frozen.

