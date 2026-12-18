# Search recall: what the search misses, what the research offers, and what to build

**Started 1 December 2026 on the owner's word ("research new search invention"), by Claude Opus 5.5.** This is the
companion of `docs/WRONG_REPORTS_LEDGER.md`. That ledger makes the referee report fewer wrong laws; this one asks why
the search so often never produces the law at all. It follows the same rules: a prediction and a kill criterion for
every idea, written before its data, then the result.

## Where the search stands (round 1 of the wrong-report loop)

On 240 fresh development tables, each searched twice by the stage in force (`benchmarks/wrong_reports/round1.json`):

| Noise | Tables | True law among the candidates (either search) | Missed, yet the table prefers the law | Missed, and the table does not prefer it |
|---|---|---|---|---|
| 0 | 119 | 64 (54 %) | **55** | 0 |
| 1 % | 120 | 31 (26 %) | **56** | 33 |

"The table prefers the law" means the true law, with its own constants, has a shorter description length on the
table's rows than every candidate the searches produced (`scripts/analyse_wrong_reports.py --learnability`; 4 bits per
unit of size, with size and error measured exactly as for the candidates). The split barely depends on that weight:
at 1 % it is 58 / 31 at 2 bits per unit of size, 56 / 33 at 4 and 54 / 35 at 8. Those 111 tables are **search failures on learnable laws**: a better search could find them. The 33
others are near the "unlearnable phase" that Fajardo-Fontiveros et al. describe, where no method can single out the
true model from the data. A search cannot fix those; withholding (identifiability) or more rows can. A second
independent search adds only 2 and 1 laws, so the misses are not bad luck. The search is aimed wrongly or spends its
effort badly.

## What the research offers (searched 1 December 2026)

* **The search wastes most of its evaluations.** In exhaustive enumerations of expressions up to length 10 to 20,
  Kronberger, de França, Desmond and others found only 10 to 20 % of what genetic programming evaluates to be unique
  after simplification. Random search over unique expressions reached the same success with about an order of
  magnitude fewer evaluations, and GP never found the global optimum in 50 runs ("The Inefficiency of Genetic
  Programming for Symbolic Regression", arXiv 2404.17292). E-graphs and equality saturation make "unique" cheap to
  test. SymRegg (de França and Kronberger, arXiv 2511.01009) is a search built around that test.
* **Diversity of structure, kept on purpose.** QDSR (arXiv 2503.19043) keeps a MAP-Elites archive of formulas with
  one niche per combination of length, number of constants, variable occurrences and unary functions. Without its
  units engine it reached 74.2 % exact recovery on the Feynman equations, above the previous best of about 70 %.
  With units it reached 91.6 %, and 79.4 % at its noise level of 0.1. The code is open
  (github.com/jpbruneton/QDSR).
* **Choose by description length, not error plus a parsimony knob.** Bayesian symbolic regression, the "Bayesian
  machine scientist" (Guimerà, Sales-Pardo and others), selects the model with the shortest description of model and
  data together. They show a learnable and an unlearnable phase as noise grows, and argue that heuristic criteria such
  as PySR's overfit structure. Exhaustive symbolic regression (Bartlett, Desmond, Ferreira) enumerates and ranks
  every formula up to a length by the same principle. Our wrong reports fit that diagnosis: median size 16.5 against
  9 for true laws.
* **Denoise before searching.** Several 2025 to 2026 methods first fit a smooth approximation, then extract the
  formula from it. Examples are a decoupled neural approximation followed by sparse recovery (arXiv 2609.01102), and
  SMILE (arXiv 2609.04639), which reports the best symbolic solution rate at the highest SRBench noise levels.
* **Language models as guides** (for example InsightSR, arXiv 2608.25291, which reports 95 % on Feynman). This
  repository measured the opposite on its own runs: a model writing laws recovered 78 against 152, and steering the
  search, 173 against 174. Not pursued without the owner's word.

## Ideas for the search

The yardstick is the same CPU spent on the search in force. An invention that cannot beat a longer PySR run on the
same tables is not an invention.

| # | idea | what it changes | prediction, before its data (1 Dec 2026) | kill criterion |
|---|---|---|---|---|
| S0 | **yardstick: a longer search** | the stage in force with 5 minutes instead of 30 s per search (a known lever: 2 h against 90 s gained 8 of 20 wide tables) | finds 10 to 20 of the 56 learnable misses at 1 %, 10 to 25 of the 55 at noise 0 | it is the yardstick; it is not killed |
| S1 | **unique-expression search, by description length** | a new search beside PySR: grow formulas in order of size, keep one per equality class (e-graph canonical form, `apedp_dyn/recursion/egraph.py`), fit constants, rank by description length with the table's noise level as the error floor | at equal CPU, finds 15 to 30 of the 55 at noise 0 and 10 to 25 of the 56 at 1 %, more than S0 | finds fewer than S0 at equal CPU, or fewer than 10 of the 56 |
| S2 | **quality-diversity archive** (QDSR's MAP-Elites, without units) | a new search beside PySR that keeps the best formula of every shape, so short structures are not crowded out by bloated ones | 10 to 20 of the 56 at 1 % | fewer than 8, or fewer than S0 |
| S3 | **description length instead of error plus parsimony, when choosing** | rank everything the searches return (PySR's hall of fame included) by description length with the noise floor | changes which law is handed in more than whether it is found: 3 to 8 more found | fewer than 3 |
| S4 | **denoise first** | search on smoothed targets (a Gaussian process, as PySR's `denoise`), then refit on the raw rows | 0 to 8 more at 1 %; at 1 % the rows are already smooth | fewer than 3 |

### From the owner's other project: non-neural program search (added 1 December 2026, before any data)

The owner's repository `psalmprax/non-neural-program-search` measured, on program synthesis, what this ledger is
about to try on formulas:

* **A plain search that keeps each value once beats a learned search per CPU second** (its study 25: 44 % of fresh
  5-line tasks within 0.31 s, against 10 %). "Keeps each value once" means two partial programs that compute the
  same outputs on the examples count as one. That is a stronger test than an e-graph's equality of form, and a
  cheaper one.
* **A small learned scorer inside that search pays where the plain search does not finish** (studies 26 and 27:
  +13.8 and +10.7 points on 6-line tasks within 1 s). Its relations are made from the vocabulary itself: the target
  passed through each one-argument function, compared with a value by a fixed set of generic comparisons. For a
  formula that would be y, log y, 1/y, y² and so on, each compared with a partial formula's values on the rows.
* **About half of the 5-line programs that fit three examples are wrong, for every search** (study 25). This is the
  wrong-report problem in another field; there too the remedy was to check on fresh inputs.
* Its quantum-inspired sequence models (Kraus and HQMM operators, a DMRG-trained matrix product state) lost to a
  4-gram at predicting programs and did not help its loop (study 14). Nothing here builds on them.
* Its study 28, in progress on 1 December, makes the C search (`xe.c`) take any vocabulary at compile time. A
  real-valued vocabulary would make it the engine for S5.

**What the missed laws look like.** Every one of the 56 learnable misses at 1 % is a sum, product or quotient of a
few one-constant pieces: `x/(x+c)`, `sqrt(x+c)`, `sin(c·x)`, `exp(-c·x)`, `log(c·x+1)`, `tanh(c·x)`, `1/x` and
powers. Every inner constant comes from the curriculum's eight values (0.3 to 3.7). A search given those eight values
would be fitting the development generator. So S5 fits each inner constant freely, and it is measured on the trap
tables (another generator) and the three open real tables as well, before anything is planned.

| # | idea | what it changes | prediction, before its data (1 Dec 2026) | kill criterion |
|---|---|---|---|---|
| S5 | **value-once bottom-up search with scale-and-shift pieces** (the non-neural project's search, carried to formulas; revised before any data, see below) | leaves are the inputs, their powers on a small grid of fractions, and pieces `a·f(b·(x − c)) + e` for f in 1/·, √·, log, exp, sin and tanh. b and c take values on a grid set by the table's range, not by any generator: b of either sign, c also beyond the table. The same shifted inverse is applied to the most promising leaves, so a denominator can carry its own offset. Products of promising terms are added. Each value vector is kept once, hashed after removing its scale and offset. Models are sums of up to three terms with outer constants by least squares. The best are refined jointly (every constant) and ranked by description length, so a piece whose shift or phase is zero is shorter and wins when the data allow | the law among its candidates, at no more CPU per table than one search in force (median 227 s): on 30 to 55 of the 120 tables at 1 % (in force: 31), which is 15 to 35 of the 56 learnable misses; on 50 to 85 of the 119 at noise 0 (in force: 64); on the 120 trap tables, at least as many as the search in force | the law on fewer than 10 of the 56 learnable misses at 1 %, or on fewer trap tables than the search in force |
| S6 | **S5 ordered by a value scorer** (the non-neural project's study 27 relations) | partial formulas whose values relate to y, log y, 1/y, … are expanded first | measured only after S5: 3 to 10 more within the same CPU | fewer than 3 more, or any loss on the trap tables |

**S5 revised before any data (1 December 2026, on the owner's question "why use one constant?").** The first
version put one constant inside each function. That number was read off the development generator, whose every piece
has one inner constant. Three of the six trap families need two: saturation `tanh(b·(x − c))`, onset
`1/(1 + exp(−(x − c)/w))` and slow wave `sin(b·x + φ)`. A scale and a shift inside each function are the two choices
every measurement makes (its units and its zero point), so they are not read off either generator. Inner constants
must sit on a grid before combining, because a value can be kept once only when it is a fixed vector. Outer
constants are free in any number, because they are fitted by least squares and removed before hashing. The
prediction was rewritten with the design; no S5 run existed before either version.

**Checked before the run (1 December 2026).** The search in force has no tanh: PySR there uses sqrt, exp, log,
sin, cos and square (`apedp_dyn/proposers/pysr_proposer.py`). The S5 prediction is scored on S5 restricted to those
functions (the arm "in force's functions"). S5 with tanh is reported beside it and is not scored against the
prediction. The run: `scripts/run_search_recall.py` on branch `search-recall-run-1`.

The 33 tables at 1 % where the table does not prefer the law are not counted against any idea.

## Results

### S5, run 1 (1 December 2026): killed alone, but it finds different laws

GitHub run 46574405605 (branch `search-recall-run-1`, commit 0edf9b1, run by Claude Opus 5.5); record
`benchmarks/search_recall/s5_run1.json`, 360 tables, all 14,400 candidates scored by the owner's counting after the
route's refit. Main arm, the search in force's functions (no tanh):

| tables | count | search in force, reading 0 | either reading | S5 | S5 or reading 0 | learnable misses | found by S5 |
|---|---|---|---|---|---|---|---|
| curriculum, noise 0 | 119 | 62 | 64 | 51 | **82** | 55 | 20 |
| curriculum, 1 % | 120 | 30 | 31 | 18 | **38** | 56 | 6 |
| traps, noise 0 | 60 | 33 | 35 | 40 | **51** | 25 | 17 |
| traps, 1 % | 60 | 29 | 31 | 24 | **37** | 29 | 7 |

S5 took 18 to 31 s per table (median by set; at most 41 s); one reading of the search in force takes about 227 s.

**Scored against the prediction written before the run:**
* The law among its candidates on 30 to 55 of 120 at 1 %: **failed** (18).
* 15 to 35 of the 56 learnable misses: **failed** (6).
* 50 to 85 of 119 at noise 0: held at the bottom edge (51), still below the search in force (62).
* At least as many trap tables as the search in force: held overall (64 against 62), though not at 1 % (24 against 29).
* **Kill criterion: met.** Fewer than 10 of the 56 learnable misses, so S5 as a search on its own is killed.

S5's own shortest description, counted, shows why it must never report alone (it has no withholding step): at 1 %,
13 the law, 59 accurate beyond and 48 wrong of 120. The arm with tanh, not scored: 57 and 17 on the curriculum at
noise 0 and 1 %, 38 and 26 on the traps; tanh did not help at 1 %.

**What was not predicted.** S5 finds laws the search in force does not. One reading of the search in force plus S5
has the law among its candidates more often than two readings of the search in force, everywhere: +18 tables at noise
0, +7 at 1 %, +16 and +6 on the traps. It does so at less CPU (about 250 s against 450). Because this was not
predicted, it is a hypothesis, tested next as S7 on tables S5 has never seen.

Why S5 alone falls short at 1 % is not yet diagnosed. Two candidates: laws nested deeper than it builds (a square
root of a sum, a ratio of two sums), and lookalikes whose description is about as short as the truth once the rows
are noisy.

### The search in force has no tanh, and the curriculum uses it (1 December 2026)

About one law in seven drawn by the curriculum contains tanh, and the search in force has never had one among its
candidates: 0 of 15 and 0 of 19 in round 1, 0 of 44 in round 2. Part of the "missed" count above is therefore laws the
search in force cannot write, not laws it failed to find. Until the owner decides whether tanh joins the search's
functions (a change to what is in force), results are also reported without tanh laws. Without them, the search in
force has the law among its candidates on 64 of 104 tables at noise 0 and 31 of 101 at 1 % (round 1). S5's fair arm
has no tanh either, so the S5 and S7 comparisons are unaffected.

**Report rule (1 December 2026, from the owner's outside review).** Every summary of reports gives all three
kinds, the law, accurate but not the law, and wrong, summing to the reports, with the wrong share's 95 % upper bound.
tanh laws are reported apart, as in-vocabulary against out-of-vocabulary.

### An outside review (1 December 2026, pasted by the owner)

The owner's outside reviewer converged on: keep a lean deduplicated search beside PySR for rival diversity, measure
the identifiability ceiling, and abstain by a calibrated gate. What each point maps to here:

| point | status |
|---|---|
| S5 beside PySR as a pool of rivals for the referee | being tested: S7 (recall) and idea 10 of the wrong-reports ledger (rivals; survived on round 1 and the traps) |
| the oracle ceiling: which misses are solvable at all | a first version is `--learnability` above (the truth against the candidates found). It is optimistic, because it compares only with what the searches found. A stronger version would compare the truth with the best rival from a wider pool (S5 and PySR together) |
| canonicalise before ranking | idea 9 of the wrong-reports ledger |
| at most a few slots per family in the top 20 | not tried; cheap in S5 |
| reject near-collinear sums inside the solve, not after polishing | not tried; S5 now drops them after refinement |
| screen blocks on residuals of the best fits, not only on y | not tried; it is the fix for factors like `exp(-0.45*x0)` that S5 first missed |
| a calibrated abstention gate (conformal or binomial bound) | idea 8 of the wrong-reports ledger; the red-team worlds it names exist (`benchmarks/red_team_checks_worlds.jsonl.gz`, 17,077) |
| e-graph genetic programming (eggp, de França and Kronberger, arXiv 2501.17848; SymRegg, arXiv 2511.01009) | verified as published; the strongest outside candidate for S1, not built here |
| choose by description length (S3) | its ceiling on round 2: the lost law is shorter in bits than the route's choice on 11 of 16 tables (wrong-reports ledger, round 2 review). Needs fresh tables to score |
| a hash-pinned grammar prior in place of symbol counts | not tried; the owner's non-neural project measured n-gram and grammar priors over programs, which predicted well but did not help its search (its studies 14 and 15) |

The reviewer's warning against piling on machinery is taken: none of these is started without a prediction and a
kill criterion, and the next two runs (S7, idea 10 on round 2) decide whether S5 stays at all.

### S7 (planned 1 December 2026, before its data)

| # | idea | prediction | kill criterion |
|---|---|---|---|
| S7 | **S5 beside the search in force**: the candidates of one reading of the search in force and of S5 together | on round 2's 300 fresh tables at 1 % noise (seed 20261202, never seen by S5): the law among the candidates of reading 0 or S5 on 10 to 30 more tables than among reading 0 or reading 1 | killed if the gain is under 5 tables |

Run by Claude Opus 5.5, branch `search-recall-run-2`, with only the search in force's functions.

### S7 result (1 December 2026): survived, above its predicted range

GitHub run 46585714005 (commit fb62e96, Claude Opus 5.5); record `benchmarks/search_recall/s7_run2.json`. Round 2's
300 tables at 1 % noise, 295 scored (5 dropped: a reading of the search in force errored).

| | tables | reading 0 | reading 0 or reading 1 | S5 | **reading 0 or S5** | gain |
|---|---|---|---|---|---|---|
| all | 295 | 97 | 101 | 81 | **135** | **+34** |
| without tanh laws | 251 | | 101 | 80 | 134 | +33 |
| tanh laws | 44 | | 0 | 1 | 1 | +1 |

* **Prediction (+10 to +30): beaten** (+34). **Kill criterion (under +5): survived.**
* The gain is on laws the search in force can write: without tanh laws it is +33.
* S5 alone did better on these tables than on round 1's (81 of 295 against 18 of 120). Its CPU was 27 s per table at
  the median (48 s at most), against 169 s for one reading of the search in force.
* S5's own shortest description is still no reporter: 116 of 295 wrong.
* What S7 shows: a second search of a different kind is worth far more than a second run of the same search.
  Whether to put S5 beside the search in force is the owner's decision (AGENTS.md 1.5), after a blind test. S7 measures only
whether the true form is on the list. Whether the route then reports more laws without more wrong reports is the next
step: the replay bench with S5's candidates added, which is idea 10 of the wrong-reports ledger. The right answer
there is to report nothing, which the wrong-report ledger's identifiability step does.

**Order.** S0 and S4 first: both are settings of the stage in force, and one development run on the 120 tables at 1 %
gives the yardstick. S5 is the first build, because it has measured evidence behind it in the owner's other project; S1 and S2 follow. Each is measured on the same tables at the same CPU, then on
fresh tables, then on the trap tables, and only then planned for a blind test.

### S8, views and splitting (planned 5 December 2026, before its data; not built)

Borrowed from the non-neural project's study 31 (registered before its test tasks were opened). There, offering the
search other **views** of the same data (a date as year, month and day; a number as its digits) and **splitting** the
output into pieces solved one by one raised the share of tasks right from 25.1 % to 43.7 %.

The same two moves for formulas:
* **Views of the target.** Search not only for y but for log y, 1/y, y² and √y as a sum of pieces, then turn the
  result back and refit every constant on y itself. A law that is a product or a quotient of pieces is a plain sum
  in the log view. A square root of a sum is a plain sum in the squared view, and one over a sum in the reciprocal
  view. These are the nested forms S5 cannot build (S5, run 1: "laws nested deeper than it builds").
* **Splitting.** In the log view the pieces of a product separate by input, so a two-input law becomes two
  one-input searches.

Ranking stays by description length on y, so a view only proposes; it never decides.

| # | idea | prediction (5 Dec 2026, Claude Fable 5.2) | kill criterion |
|---|---|---|---|
| S8 | **S5 with views of the target** (log, reciprocal, square, square root), each searched by the same value-once beam, results refit and ranked on y | on fresh curriculum tables at 1 % noise, the law among the candidates on 10 to 35 more tables of 300 than S5 without views, at no more than twice its CPU; with one reading of the search in force, 5 to 20 more than S7's pair | fewer than 8 more than S5 alone, or fewer trap tables with the law than S5 alone |

S8 is not built. Idea 12 of the wrong-reports ledger was tried first, because it was the nearer answer to the wall.

**What idea 12's first run says about the search (5 December 2026).** With one or two measurements beyond the table,
the right formula is picked on 278 of the 343 tables where it is on a list (the route in force: 211), and no wrong
formula is reported on any of them. Every wrong report left is on one of the 311 tables where the law is on no list.
So when a measurement can be asked, choosing is no longer the wall and the search is. On round 2 the law is on a
list for 135 of 295 tables; each table S8 adds to that is a table the measurements can then settle.

### S8 built, and a development check on round 2 (5 December 2026, the owner's word: "do all the 3")

Built as `apedp_dyn/recursion/view_search.py`. S5 runs on `y` unchanged. Then, on the rows where the target keeps its
usual sign and is not close to zero, a beam over S5's leaves alone looks for log y, 1/y, y² and √y as a sum of at
most four leaves. Each model is turned back into a formula for `y`; in the log view a coefficient of `log(u)` becomes
an exponent of `u` and is set to the nearest half or whole number when it is within 0.1 of one. Every other constant
is fitted again on `y`, and the candidate is ranked by its description length on `y`. The views add at most 10
candidates to S5's 20 and cost 2 to 3 CPU seconds a table beside S5's 27, so the prediction's "no more than twice
its CPU" holds with room.

**Development check, on tables already inspected.** Round 2 has 160 tables where the law was on no list (43 of them
use tanh). The views put the law on the list for 5 of them: three by the log view (`2.3·√(x0 + 0.3)·exp(−0.45·x0)`,
`0.7·x0·exp(−0.45·x0)`, `2.9·exp(−0.7·x0)/(x1 + 0.7)`) and two by the root view, whose square happens to expand into
the law's own terms. That would take round 2's pair from 135 to 140 of 295, the low end of the prediction. On 26 of
the 160 no view applies, because the target changes sign or most of it is close to zero.

**Tried and dropped before round 3.** Logarithms of shifted leaves in the log view, so that a factor such as
`1/(0.7 + exp(−0.7·x))` would be one piece. On made-up laws it found none of the five it was meant for and lost two
plain products it had found before. With thousands more pieces the plain model is crowded out of the few models kept
for each size, and on a table with 1 % noise the look-alikes fit the view as well as the law does. The search's
remaining misses are mostly of that kind: the table does not prefer the law.

**Round 3.** The search-recall runner reads round 3's 300 tables and 120 traps with the arm `with views` (branch
`search-recall-run-3`). Its candidates say which part each came from, so the one run gives S5 alone and S5 with the
views. S8's prediction and kill criterion above are scored on the 300 curriculum tables.

### S8 on round 3: it survives as a search, and adds no true laws at the end of the line (5 December 2026)

GitHub run 47466384026, record `benchmarks/search_recall/s8_run3.json`, summarised with the readings in force on
record (`summarise` in `scripts/run_search_recall.py`). Claude Fable 5.2.

| the 300 curriculum tables at 1 % noise | S5 alone | S5 with the views | prediction | |
|---|---|---|---|---|
| the law among the candidates | 37 | 54, so 17 more | 10 to 35 more | held |
| CPU seconds a table, median | 23.9 | 27.9, so 1.17 times | at most twice | held |
| with one reading of the search in force (299 tables; that reading alone: 89) | 103 | 111, so 8 more | 5 to 20 more | held |

The kill criterion is not met: 17 more than S5 alone where fewer than 8 would kill, and on the 120 traps the law is
among the candidates on 41 tables against S5's 35 (with one reading in force: 57 against 54). **S8 survives.**

**Which of the 17 are the law as written.** The form test fits a candidate's constants again to the clean law, so a
formula that is not the law as fitted can count.
* Ten are the law as the view wrote it, at the law's own size: for example `2.3*x1**2*exp(-0.3*x0)`, from the log
  view.
* Two are the law with a term that fits away to nothing.
* Four come from the root view. The square of its model expands into a family that holds the law, while the fitted
  formula has other constants: for `0.3*x0/((0.45 + 1/x0)*(x0 + 0.3))`, one double pole at -1.32 where the law has
  poles at -0.3 and -2.22.
* One is on a table whose law uses tanh. A product of three exponentials counts as the law there, because
  `tanh(1.3*x1)` is nearly flat over the table.

By view: log 12, root 4, reciprocal 1. On the traps three of the six are of the root kind: three *twin rates* laws,
one of them with rates fitted at 0.90 and 0.45 where the law has 1.11 and 0.24. Counted as written, the views add 10
to 12 tables on the curriculum set, which is still inside the prediction and above the kill line.

**At the end of the line the views add no true laws.** With the views' candidates the choosing arm of the
wrong-reports ledger (round 3 result) reports 76 true laws against 78 without them, and the hybrid 77 against 79.
My prediction was 1 to 6 more. They do report fewer wrong formulas (2 against 5, and 3 against 6) and more that are
accurate and not the law (104 against 86, and 107 against 93). On the 111 tables where the law is then on a list the
choosing arm reports 104 = 76 the law + 28 accurate + 0 wrong; on the 103 without the views, 98 = 78 + 19 + 1. More
candidates bring more look-alikes that the readings also confirm, and the shortest confirmed one is reported.

**What it says about the wall.** On structures no earlier round had, the law is on a list for 103 of 299 tables with
S5 and one reading in force, and for 111 with the views. Rounds 1 and 2 and the first traps had it on 343 of 654. Of
the 210 tables where the reading in force misses the law, 169 are tables that prefer the law to the best candidate
found; the views find 14 of those.

## Sources

* G. Kronberger, F. O. de França, H. Desmond, D. J. Bartlett, L. Kammerer, *The Inefficiency of Genetic Programming for
  Symbolic Regression*, arXiv 2404.17292.
* F. O. de França, G. Kronberger, *Equality Graph Assisted Symbolic Regression*, arXiv 2511.01009 (November 2025).
* J.-P. Bruneton, *Enhancing Symbolic Regression with Quality-Diversity and Physics-Inspired Constraints*, arXiv
  2503.19043.
* O. Fajardo-Fontiveros et al., *Fundamental limits to learning closed-form mathematical models from data*, Nat.
  Commun. 2023 (arXiv 2204.02704). R. Guimerà, M. Sales-Pardo, *Bayesian symbolic regression: automated equation
  discovery from a physicists' perspective*, arXiv 2507.19540.
* D. J. Bartlett, H. Desmond, P. G. Ferreira, *Exhaustive Symbolic Regression*, IEEE TEVC (arXiv 2211.11461);
  H. Desmond, arXiv 2507.13033.
* *Neural Symbolic Regression Using Deep Learning and Sparse Modeling*, arXiv 2609.01102; *SMILE*, arXiv 2609.04639.
