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

The 33 tables at 1 % where the table does not prefer the law are not counted against any idea. The right answer
there is to report nothing, which the wrong-report ledger's identifiability step does.

**Order.** S0 and S4 first: both are settings of the stage in force, and one development run on the 120 tables at 1 %
gives the yardstick. S1 and S2 are builds and come next. Each is measured on the same tables at the same CPU, then on
fresh tables, then on the trap tables, and only then planned for a blind test.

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
