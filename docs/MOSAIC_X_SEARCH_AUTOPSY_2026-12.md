# MOSAIC-X P0: Search Autopsy

**Date:** 7 December 2026  
**Status:** P0 evidence synthesis; development diagnosis, not a preregistered benchmark result.  
**Repository snapshot:** `stage` at `baa45629b34441567048fe4b674a4024ef2edd4f`.  
**Scope:** identify where the current equation-discovery pipeline loses recoverable laws before selecting the next MOSAIC-X implementation.

This report synthesizes the repository's recorded search-recall and wrong-report experiments and inspects the current search code. It does not claim that a new benchmark was executed for this report. All numbers below retain the status and limitations of their source records. In particular, records marked `development_not_a_result` are development evidence, not independent validation.

## 1. Executive finding

The evidence does not support one universal explanation for missed discoveries. It supports a sequence of distinct failure modes:

1. **Expressivity / grammar reachability:** a law may be impossible for the active vocabulary to write.
2. **Representation and candidate generation:** the law may be expressible in principle but absent from the representations or structures actually searched within budget.
3. **Search allocation and diversity:** the engine can spend evaluations exploring equivalent or unproductive candidates; a different search family can find laws that another search misses.
4. **Fitting, ranking and candidate-pool selection:** a correct form can be present yet be poorly fitted, displaced, or not selected for downstream confirmation.
5. **Finite-information / identifiability limits:** several explanations can remain indistinguishable on the observations. More search alone cannot supply missing information.

These failure modes require different remedies. Increasing the equation grammar does not fix a candidate-ranking failure; a better ranker does not discover a law outside every proposer’s candidate pool; and no search method can reliably identify a unique law when the observed data do not distinguish it.

**P0 conclusion:** before building a large autonomous Cartographer or recursive meta-search, APEDP needs instrumented, per-candidate provenance through the whole search pipeline. The existing ledgers establish strong aggregate evidence, but they do not yet assign every individual missed law to one precise causal stage.

## 2. Scope and repository state

The audited `stage` snapshot is `baa45629b34441567048fe4b674a4024ef2edd4f`.

MOSAIC-X Coordinate-Lift Proposer v0.1 was not part of that `stage` snapshot. Its work was originally developed on PR #81, then consolidated with the P0 search trace in draft PR [#85](https://github.com/psalmprax/science/pull/85). The coordinate-lift proposer remains experimental and is not called by the default route; this audit's measurements and diagnoses do not include it. No performance gain or adoption result is claimed for coordinate-lift.

Primary repository evidence inspected:

- `docs/SEARCH_RECALL_LEDGER.md`
- `docs/WRONG_REPORTS_LEDGER.md`
- `apedp_dyn/discovery_l2/main_search.py`
- `apedp_dyn/discovery_l2/refined_search.py`
- `apedp_dyn/discovery_l2/search_stage.py`
- `apedp_dyn/discovery_l2/contrast_confirmation.py`
- `apedp_dyn/proposers/pysr_proposer.py`
- `apedp_dyn/proposers/portfolio.py`
- `apedp_dyn/proposers/deep_pass.py`
- `apedp_dyn/recursion/value_once_search.py`
- `apedp_dyn/recursion/view_search.py`
- `apedp_dyn/recursion/egraph.py`
- `apedp_dyn/proposers/table_shape.py`
- `apedp_dyn/proposers/split_search.py`
- Recorded material under `benchmarks/wrong_reports/` and `benchmarks/search_recall/`.

## 3. What the current search pipeline actually does

The current equation path is not a single symbolic-regression call.

1. `main_search.discover` runs an exhaustive first pass, up to six nodes for at most five input variables and five nodes above that.
2. When the first pass has not settled the problem (or `always_search=True` is requested), it calls a proposer. The returned formulas are parsed, mapped to known inputs and polished by refitting numerical constants on the development rows.
3. The path deduplicates fitted candidates and limits the usable pool (default limit: 12).
4. `contrast_confirmation` chooses rows from the supplied input pool where the candidate predictions disagree, computes whether the budget can distinguish contenders before reading those target values, and then measures the selected rows.
5. The survivor is subjected to the development-residual and smoother-based adequacy checks. These can refuse a candidate; they do not create a missing candidate.

The refined route wraps the search with dimensionless-unit reduction where units are supplied, a polynomial-library proposer and a post-confirmation refit/pruning step. The search stage uses a four-member heterogeneous portfolio when at least four cores are available; on a smaller machine it uses one PySR search. The portfolio's four members are the default PySR search, a deeper exhaustive pass, an algebraic PySR search and a second PySR seed.

This matters for fair comparisons: results must identify the exact route, proposer set, core availability, budget, seed, row split and downstream confirmation configuration. A proposer-only recall result is not the same outcome as a final law reported by the complete path.

## 4. Evidence by failure class

### 4.1 Expressivity and vocabulary reachability

The active PySR wrapper declares binary operators `+`, `-`, `*`, `/` and unary operators `sqrt`, `exp`, `log`, `sin`, `cos`, `square`. It does not declare `tanh`.

The search-recall ledger records that about one in seven curriculum laws uses `tanh`, and the in-force search found none of those forms: 0 of 15 and 0 of 19 in round 1, and 0 of 44 in round 2. On the non-`tanh` subset, candidate recall was materially higher: 64 of 104 at noise 0 and 31 of 101 at 1% noise in round 1; 101 of 251 in round 2.

This is a demonstrated grammar-coverage gap, not evidence that the whole search problem is solved by adding `tanh`. The owner has deliberately kept vocabulary changes outside the default route pending a decision and fair evaluation. An out-of-vocabulary family used for a blind test must also be genuinely unseen by the builder.

**Implication:** every benchmark must report in-vocabulary and out-of-vocabulary recovery separately. The active grammar must be recorded with each run.

### 4.2 Candidate generation and representation reachability

The round-1 search-recall analysis used two readings of 240 development tables. Under its description-length learnability diagnostic:

| Noise | Tables | True law found by either reading | Missed, but the table prefers the true law | Missed, and the table does not prefer it |
|---|---:|---:|---:|---:|
| 0% | 119 | 64 | 55 | 0 |
| 1% | 120 | 31 | 56 | 33 |

The 56 cases at 1% and 55 at 0% are **search failures under that diagnostic**: the true law has a shorter description length on the observed rows than the candidates produced, but was not generated. The 33 remaining 1%-noise misses are not thereby proven impossible; they are cases where this particular description-length comparison does not prefer the true law. The ledger explicitly treats this as an approximate learnability diagnostic, not a theorem about identifiability.

A different kind of search contributed real candidate diversity. On round 2, the fair S5 value-once search plus one in-force reading put the true law on the candidate list for 135 of 295 scored tables, compared with 101 for two readings of the in-force search. S5 alone found 81. Its median cost was 27 seconds per table versus 169 seconds for one in-force reading. This supports heterogeneous search, not simply repeated random seeds.

The result does **not** make S5 a safe reporter: its own shortest-description output was wrong on 116 of 295 tables in that run. It is a proposer of additional candidates; the existing confirmation/referee path remains necessary.

### 4.3 Target views improve candidate recall, but not necessarily final discovery

S8 adds target views (`log y`, `1/y`, `y²`, `√y`) to S5. On round 3's 300 development tables at 1% noise:

- S5 alone placed the law among candidates on 37 tables.
- S5 with views did so on 54: +17.
- Median cost rose from 23.9 to 27.9 seconds per table.
- With one in-force reading, the combined candidate recall rose from 103 to 111 on 299 scored tables: +8.

However, at the end of the downstream selection path, the choosing arm reported 76 true laws with views against 78 without; the hybrid reported 77 against 79. The views also increased accurate-but-not-law reports. Some view candidates matched a family after refitting but did not reproduce the true form and constants as written.

**Implication:** candidate recall is a necessary intermediate metric, not a sufficient success metric. A search addition must be followed through fitting, candidate selection, contrast and final reporting.

### 4.4 Fitting, ranking and candidate-pool selection

Round 2 provides direct evidence that a true law can be present in the search list but lost later. The true law appeared on the first reading's candidate list on 97 tables; the route reported it on 74. The 23 losses were attributed as follows:

| Recorded reason | Tables |
|---|---:|
| A shorter lookalike was chosen | 9 |
| The law was on the list, but nothing was reported | 7 |
| A lookalike no shorter was chosen | 5 |
| The law was chosen, then replaced by a later step | 2 |

This is a distinct bottleneck from candidate generation. More proposers can enlarge the candidate pool and increase the number of lookalikes. The candidate-ranking and downstream decision stages therefore need explicit evaluation, with the three report buckets always retained: true law, accurate but not the law, and wrong.

The current path also has a bounded candidate pool. Its source order, polishing, deduplication and limit can affect which candidates reach contrast confirmation. The current artifacts do not yet provide a single complete per-candidate trace that quantifies every such effect across all runs.

### 4.5 Identifiability and finite information

The search-recall ledger's 33 of 120 1%-noise misses are not automatically evidence of an algorithmic failure: under the recorded description-length diagnostic, the table itself does not prefer the truth. A separate wrong-report result reinforces the distinction: when a true law is missing, a rival-based filter cannot withhold on the basis of a rival that was never generated.

The contrast-confirmation code is designed to abstain when the available pool cannot distinguish candidates at the required error rate. This is the right boundary. Evidence-partition search can choose a useful computation or a real experiment only when there is a source of answers. On a static table, it can map disagreement over the observed domain, but it cannot manufacture new scientific information.

**Implication:** record at least three outcomes separately: (a) no correct candidate generated, (b) multiple candidates observationally indistinguishable, and (c) evidence is sufficient but the route selected the wrong candidate. Do not label all three as search failure.

### 4.6 Decomposition is useful but currently narrow

The current `table_shape.py` method reads a restricted family of additive and multiplicative separations using a smooth Gaussian-process model with a product kernel. Its own description states that a law in which two inputs meet inside a sine or root is outside the forms it reads. The older quadratic separability method split only 2 of 300 tables in its recorded study.

The `split_search.py` experiment exposed another risk: a first run produced accurate whole-table predictions on 38 of 80 four- and five-input tables, but recovered the exact law on none. The documented cause was that smooth component tables carried the surrogate model's own wiggles, which the component searches fitted. The later method adds held-out rows and whole-expression refitting, but this history means decomposition accuracy must not be confused with structural recovery.

**Implication:** MOSAIC-X cartography must treat decomposition hypotheses as proposals with alternatives and held-out checks, not as trusted ground truth.

### 4.7 Search diversity, equality and quality-diversity are partial tools

The portfolio study found that four seeds of the same search recovered exactly what one search recovered on its table development set; members needed to differ in kind. The later heterogeneous portfolio did better on held-out SRBench problems. This supports diversity of search mechanism, not agent count or duplicated compute.

The e-graph currently proves equality only within its bounded rewrite rules; an unresolved result is not proof of inequality. The quality-diversity archive preserves structural niches among candidates already generated; its own documentation correctly states that it cannot recover an absent law. Neither component replaces representation invention or candidate generation.

## 5. P0 diagnosis: what is established and what remains open

| Finding | Evidence strength | What can be concluded |
|---|---|---|
| Active vocabulary excludes at least one recurring law family | Direct repository and benchmark evidence | Grammar coverage is a real source of misses |
| Many missed laws are preferred by the table's own description-length diagnostic | Recorded round-1 analysis | Candidate generation/search allocation is a major bottleneck |
| Heterogeneous search adds candidates more efficiently than repeating a search | Recorded S7 comparison | Different search mechanisms can be complementary |
| S8 improves candidate recall but not final true-law reports | Recorded S8 and replay outcomes | The end-to-end path, not proposer recall alone, determines value |
| True laws can be generated and subsequently lost | Recorded round-2 lost-law breakdown | Fitting, ranking and pool management need separate diagnostics |
| Some noisy tables do not prefer the true law | Description-length diagnostic | Search alone cannot be assumed to resolve all misses |
| Higher-order arbitrary representations are the dominant remaining cause | Not established | Requires instrumented and controlled tests |
| Residual cartography will outperform existing S5/S8 | Not established | Treat as a new hypothesis, not a result |
| Autonomous operator invention will improve blind recovery | Not established | Requires its own preregistered experiment |

## 6. The next implementation: P0-B Search Failure Trace

The next code change should be a read-only diagnostic layer, not a new proposer and not a production-route change.

Create a trace for each run and each candidate, recording:

- Run identity: dataset, split, seed, code and grammar hashes, proposer configuration, available cores, wall-clock and CPU budget.
- Generation: proposer ID, generation attempt, raw formula, representation or transform family, and generation time.
- Parsing and mapping: parse result, referenced inputs, temporary-coordinate substitutions and mapping result.
- Fitting: pre-polish and post-polish formula, fit status, constant count, error, complexity and fit time.
- Deduplication: canonical/equality key, duplicate group and which representative was retained; unresolved equality must remain unresolved.
- Selection: proposer rank, global rank, pool slot, reason retained or dropped, and candidate-pool limit.
- Confirmation: contrast design hash, whether a candidate was distinguishable before measurement, confirmation outcome and row count. Never expose confirmation target values to a proposer.
- Adequacy and final result: residual and smoother checks, accepted/refused/tentative outcome, and reason.
- Failure: typed stage, exception category, bounded message and time consumed.

The trace must not store hidden benchmark truth in the search process. Truth labels belong only to the evaluator after all proposals and predictions are frozen. The trace must not introduce access to confirmation holdout targets, change holdout-consumption policy, or let a proposer inspect its own adjudication result.

### Required miss taxonomy

Each evaluator-known miss should be attributable, where the available records allow, to one of:

1. `OUT_OF_VOCABULARY`
2. `REPRESENTATION_NOT_CONSTRUCTED`
3. `NOT_GENERATED_WITHIN_BUDGET`
4. `GENERATED_BUT_UNPARSEABLE_OR_UNMAPPABLE`
5. `FIT_OR_NUMERICAL_FAILURE`
6. `DUPLICATED_OR_PRUNED`
7. `DISPLACED_FROM_CANDIDATE_POOL`
8. `CANDIDATE_PRESENT_BUT_NOT_SELECTED`
9. `OBSERVATIONALLY_NON_IDENTIFIABLE`
10. `INSUFFICIENT_OR_INVALID_EVALUATION`

A cause must be marked `UNKNOWN` when the trace cannot establish it. Do not force a speculative root cause into a category.

### P0-B exit criteria

- Every candidate transition has a trace event, including proposer failures and candidates dropped before confirmation.
- The evaluator can reconstruct the candidate pool that entered confirmation.
- Proposer inputs and outputs remain development-only; confirmation targets remain inaccessible to proposers.
- A report can separate candidate recall, form recovery, accurate-but-not-law, wrong, and final refusal.
- A repeat run with the same frozen inputs and configuration produces the same trace ordering where the algorithm claims determinism.
- Existing regression and governance tests pass; no production route, referee, canonical threshold, grammar pin or sealed evaluation policy is changed.

## 7. Recommended MOSAIC-X build order after P0-B

1. **Minimal typed Scientific Hypothesis Representation.** Begin with equation hypotheses and typed extensions for discrete transitions, stochastic models, operators and graph mechanisms. Preserve units, domains, assumptions, state/observation distinctions, constraints, predictions, provenance and unresolved fields. Do not attempt a universal knowledge graph before a concrete second mathematical world works end to end.
2. **Representation Cartographer.** Reuse the existing pairwise coordinate-lift experiment where validated; add bounded higher-order coordinates, invariants, dimensionless reductions, target views and residual-conditioned representations. Each transformation must carry its inverse/mapping semantics, domain restrictions, cost and provenance.
3. **Mechanism and residual discovery.** Search cross-fitted residual structure and partial additive/multiplicative mechanisms. Guard against surrogate-wiggle fitting and require whole-model validation on rows not used to select components.
4. **Evidence-partition search.** Partition the current hypothesis set by predictions, uncertainty and domain. Choose the next computation or experiment only where a valid answer source exists. If no measurement source exists, report unresolved equivalence rather than implying an experiment occurred.
5. **Constraint-guided / proof-carrying search.** Add only sound, domain-scoped elimination certificates; heuristic screens may prioritize but must not silently eliminate candidates.
6. **Recursive meta-search and operator invention.** Let the system propose changes to search strategies in a sandbox, then evaluate them on fresh problems and blind traps. The meta-search cannot change its own acceptance rules or benchmark.

## 8. Required comparative evaluation

Every new search component must be compared under equal total compute and identical downstream adjudication. At minimum, separate:

- Current in-force route.
- Current route plus the existing S5/S8 candidate sources where the run supports a fair comparison.
- New component alone as a proposer.
- Current route plus the new component's candidates.
- A longer-run control for the current route.

Report separately: true-form recall, accurate-but-not-law candidates, wrong candidates, final true-law reports, refusals, compute, failure rate and confidence intervals. Break down by noise, input count, grammar coverage and trap family. Use fresh data and a genuinely independent blind family; the builder cannot author or cold-review their own preregistration. The reviewer must examine the plan before freezing and the results before recording, as required by `AGENTS.md` §1.6.

A development improvement is not an adoption result. A proposer must not decide whether its own candidate is accepted.

## 9. P0-B implementation: opt-in Search Failure Trace

The implementation is on draft PR [#85](https://github.com/psalmprax/science/pull/85). It is still an opt-in diagnostic path, not an adopted default search change.

- `apedp_dyn/discovery_l2/search_trace.py`: schema-v4 JSONL recorder with per-event SHA-256 chaining, bounded JSON payloads, common raw-observation field rejection, reserved-field protection and deep-copy event access. Its auditor checks the hash chain, provenance, candidate lifecycle, stage lifecycle, ordered confirmation pool, confirmation chronology and one final disposition per pool candidate. It distinguishes `VALID_COMPLETE`, `VALID_INCOMPLETE` and `INVALID`. The unkeyed hash chain is an integrity check, not an external signature or trusted timestamp.
- `main_search.discover(..., trace=SearchTrace(...))`: opt-in trace of first-pass search, first-pass fitting, proposer invocation, proposal parsing/mapping/fitting, deduplication, pool selection, exact/contrast confirmation and final dispositions. Proposer exceptions are paired with a failed proposer stage. First-pass parse and fit failures have explicit stage records; first-pass fit failure also closes the first-pass candidate lifecycle.
- `default_route.discover_law(..., trace=...)`: the public refined default-route wrapper now forwards the trace and replay provenance to the underlying main search. The frozen `route.py` was not edited. At present, tracing through explicitly selected legacy `main_search` or `l2` routes is rejected rather than silently ignored; other ODE/PDE and scientific routes are not instrumented.
- The contrast-confirmation exception path is reported as `stage_failed(stage="contrast_confirmation")`, separately from the proposer/first-pass stages. The auditor requires a preceding contrast start and rejects conflicting contrast terminal events.
- `scripts/audit_search_trace.py` validates a persisted trace and exits 0 for complete, 3 for structurally valid but incomplete, and 2 for invalid/unreadable files. Its audit reconstructs the exact ordered pool admitted to confirmation; reconstruction is not a scientific replay and does not recreate hidden confirmation targets.
- `scripts/run_wrong_report_diagnosis.py` now has opt-in `--trace-dir` and `--source-revision` arguments. It can write one provenance-pinned trace per deterministic seeded historical development-table reading. The dataset, split, generator version and code revision are recorded; truth labels remain in the separate evaluator result and are not passed into the trace recorder. Example:

```bash
python scripts/run_wrong_report_diagnosis.py run \
  --out /tmp/wrong-report-replay \
  --set drawn2 --limit 1 \
  --trace-dir /tmp/wrong-report-traces \
  --source-revision <FULL_GIT_SHA>
```

This command regenerates a historical development input using the repository's current seeded generator and reruns the current code. It is **not** an exact reproduction of the original 2026 run, does not recreate the earlier implementation or hardware conditions, and is not a blind/sealed benchmark. A real PySR-backed run is distinct from the script's `--stub` development path; do not use `--stub` for a scientific search-recall claim because it uses fixed formulas from the development problem.

The trace does not receive development arrays, confirmation-pool arrays, raw measured targets or prediction vectors. It records identifiers, candidate formulas, row indices, hashes, aggregate fit diagnostics and bounded proposer metadata. The development-data SHA-256 is an equality/integrity fingerprint, not anonymisation: users should not treat it as protection against matching a known or guessable dataset. The recorder is not passed to the proposer or measurement callback.

Exact-fit confirmation and contrast confirmation preserve the baseline's separate measurement phases. Each phase avoids duplicate row requests within its own design, but a row selected by both phases may be requested twice. This is intentional compatibility with the pre-PR #85 behavior: some callbacks represent stochastic or costly repeated measurements, and tracing must not silently turn two phases into one observation. The reported `rows_read` remains the sum of phase reads, not the number of unique pool indices across the run.

**Validation status:** new stage, first-pass failure, contrast failure, default-route forwarding and trace-parity regression tests are committed to the branch. The current head's GitHub Actions status must be checked before treating these tests as passed. Commit presence is not test evidence. No regenerated historical trace batch or coordinate-lift comparison result is claimed in this report yet.

This is still an incomplete P0-B milestone. The current trace covers the refined equation-discovery route through `main_search`; it is not a full-repository adapter for every proposer, ODE/PDE route or other mathematical domain. Semantic equivalence proofs, external ground-truth labels and sealed evaluation labels remain outside the trace. The evaluator-side classifier is now implemented in apedp_dyn/discovery_l2/miss_attribution.py as a conservative, audit-only diagnostic. The selected round-2 historical candidate-pool replay now applies its stored evaluator labels only after the proposer returns, then maps them to source-candidate identities and records a trace-backed attribution report. It reports only causes directly supported by trace events. Out-of-vocabulary, unconstructed-representation and not-generated-within-budget causes remain UNKNOWN until the trace records complete grammar, representation and generator-budget coverage. A batch historical autopsy still needs to be run and independently reviewed; the implementation is not itself an autopsy result.

## 10. Explicit non-changes

This P0 work changes no default proposer selection, referee authority or acceptance rule. P0-B adds opt-in trace forwarding through the refined wrapper; with tracing omitted, the normal return path and measurement design remain unchanged. The following remain unchanged:

- The default search route or proposer selection.
- The APEDP referee or its authority.
- Canonical specifications, thresholds or governance pins.
- Holdout, sealed evaluation or benchmark access rules.
- The coordinate-lift proposer remains experimental and outside the default route; its adoption is not established by this P0 trace work.

**Bottom line:** the next step remains the actual replay of selected historical cases through the traced route, followed by a controlled coordinate-lift experiment under matched compute and the same downstream adjudicator. Until those measurements are recorded, coordinate-lift remains experimental and no search-intelligence improvement is adopted.



## 11. Two distinct 600-reading investigations

The round-2 development record contains 300 deterministic problems and two readings per problem (600 readings total). Two complementary investigations must not be conflated.

### 11.1 Historical candidate-pool replay

`scripts/run_historical_candidate_pool_batch.py` reuses candidate formulas saved in the development record and passes them through today's refined adjudication route. It measures what the current downstream fitting, pool selection and confirmation path does with those recorded candidates.

It does **not** rerun the original search generator, reproduce the historical software/runtime, or measure current proposer recall. A missing historical candidate pool remains unavailable; it is not treated as an empty pool. A non-empty batch now fails closed unless every selected case returns a `VALID_COMPLETE` trace.

### 11.2 Full current-search traced replay

`scripts/run_wrong_report_diagnosis.py run --set drawn2` regenerates the same seeded round-2 development inputs and reruns the current search stage for both recorded reading seeds. With `--trace-dir` and a full `--source-revision`, it writes a SearchTrace for each reading and preserves the per-reading evaluator record separately.

The MOSAIC-X workflow runs these readings in ten non-overlapping shards. Each shard must produce exactly its expected number of `VALID_COMPLETE` traces. A final collector requires all 300 problem records and all 600 readings before producing the combined development autopsy. Missing artifacts, execution errors, incomplete traces or invalid traces fail the collector.

This is a current-code replay of deterministic historical development inputs, **not** an exact reproduction of the original 2026 execution conditions and not a blind/sealed benchmark. Its traces can attribute failures in today's search pipeline; its evaluator labels remain development-only.

The two investigations answer different questions and their reports must remain separate:
- candidate-pool replay: can the current downstream route adjudicate the historically recorded candidates differently?
- full-search traced replay: where does today's complete search route lose or transform the candidates on the seeded development inputs?


The full-search shard gate also records the byte length and SHA-256 of every
persisted JSONL trace. The final collector reopens each downloaded trace,
checks the file digest and size, reruns the trace auditor over the persisted
events, and compares that result with the per-reading summary. A missing,
modified, malformed or summary-mismatched trace fails the 600-reading
acceptance gate even when the in-memory run summary said it was complete.


The saved-pool replay has its own aggregate collector:
`scripts/aggregate_historical_candidate_pool_batches.py`. It requires all
ten shard reports, verifies their common source revision and source-record
SHA-256, checks each shard's exact non-overlapping population-index slice,
reconciles per-case status counts and complete-trace totals, and checks that
all 600 selected readings occur exactly once. The workflow also supplies the
frozen `round2.json` record so the aggregate independently recomputes its
digest and population size. Missing, duplicated, failed, incomplete, or
source-mismatched batches fail the collector. The resulting saved-pool
aggregate is retained separately from the full-search autopsy.
