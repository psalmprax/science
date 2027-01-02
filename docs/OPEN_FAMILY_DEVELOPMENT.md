# Experimental R7 open-family symbolic search

**Development only.** No production defaults, max-four external measurement
cap, acceptance thresholds, previously frozen records, or governance
signatures changed. The prior budget diagnostic indicates that candidate
coverage and uncertainty/prioritization, rather than a larger reading cap
alone, are the relevant bottlenecks.

R7 implements a deterministic bounded real-valued expression grammar, not
a fixed list of target laws. Its primitive variables are x0 and x1; it
composes generic unary and binary operators over two layers using a
root-diverse beam. Candidate amplitude/offset and pairwise linear
coefficients are fitted on an internal training subset, ranked on a separate
internal validation subset of the supplied table, and supplemented by
parameterized unary composition with bounded nonlinear variable projection.
A finite-domain screen and numeric affine-equivalence fingerprints collapse
redundant structures. At most four new proposals are appended to the R6
pool. The unchanged H4/finite-first policy decides whether any report is
admitted, with at most four unique external measurements. All candidate
proposers receive only the original training X,y, never truth, wider rows
or external readings.

Search has a real overhead: at most 52 first-layer and 1620 second-layer
structural generations before deduplication (plus two seeds); each admitted
term can require two linear fits. The shortlist adds at most 66 pair fits
and at most 72 bounded nonlinear starts (80 objective evaluations per
start). The experiment matches the external-reading cap, not candidate
generation compute.

The source, runner and protocol were frozen before a separate root agent
created an independent panel of 80 previously unseen cases, split 40/40
across eight new structures (seed root-independent-openfamily-202701020313).
Panel SHA-256:
`5078fb80813420e3f1a33de6f932a166ad6fa381daad07fd6cc36faf4730c7ce`.
No source changes after panel reveal. Common H4 is a degree 1–4 polynomial
candidate pool rather than a fresh product PySR search; R5/R6/R7 share the
same training table, incumbent, query noise stream and wider scoring.
Initial exact-form recall is scored only after selection and never passed
to a candidate generator or gate.

## Complete independent challenge: R7 rejected

| Arm | Variant | Reports | Exact laws | Wrong | One-sided 95% upper wrong share |
| --- | --- | ---: | ---: | ---: | ---: |
| algebraic (40) | H4/R5/R6/R7 | 27 | 0 | 0 | 10.50% |
| compositional (40) | H4 | 20 | 0 | 0 | 13.91% |
| compositional (40) | R5/R6 | 22 | 0 | 2 | 25.95% |
| compositional (40) | R7 | 22 | 0 | 3 | 31.59% |
| total (80) | H4 | 47 | 0 | 0 | 6.18% |
| total (80) | R5/R6 | 49 | 0 | 2 | 12.30% |
| total (80) | R7 | 49 | 0 | 3 | 15.07% |

The initial exact-form candidate recall improved from 0/80 in H4/R5/R6
to 4/80 in R7 (all four algebraic cases). **None of those forms became an
admitted exact law.** Compositional exact recall remains zero. R7 increases
wrong reports from two to three versus R5/R6, and neither stratum meets
the original one-sided 95% upper-share requirement. Retention is
unassessable (zero reference exact laws). No pooling may rescue either
stratum. This fails the frozen R7 improvement criterion and is a negative
outcome, not a promotion result.

Measurement overhead: H4 254 readings, R5/R6 258, R7 260, all with the
original cap and unique rows. Observed full four-arm run wall time
approximately 492 seconds (8m12s) with three workers; no separate CPU
timings per arm and no equal compute budget claim.

The independently authored panel, frozen protocol, raw per-row receipt,
initial-pool exact score records, separate count-only verification and
supplemental scalar audit are preserved in [new hash-addressed evidence](../benchmarks/open_family_dev/manifest.json). On 1024 fresh inside and 2048 fresh wider candidate points per problem, a separate closed AST interpreter using Python scalar math independently reproduced the wider outcomes: H4 47 pass, R5/R6 47 pass and 2 fail, R7 46 pass and 3 fail. The extra false report is real under this finite independent numeric recheck.
The candidate and gate were not tuned to this panel or either prior
independent panel. The next campaign must change the architecture on a new
development dataset and receive another independently supplied holdout,
not repeatedly fit these revealed cases. The strongest R5 historical
development benchmark remains, without production promotion.

Local 43 focused regression tests passed, including original contrast and
gate controls. New-module strict typing and lint are clean, and all four
canonical audit artifacts match. No external cold-review certification or
governance authorization is claimed.
