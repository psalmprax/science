# SearchTrace schema v4

**Status:** opt-in implementation on the MOSAIC-X P0-B draft branch; not yet adopted as a production-route default.

## What v4 records

SearchTrace v4 is an opt-in metadata ledger for
`discovery_l2.main_search.discover`. The refined public wrapper,
`default_route.discover_law`, forwards it to that path without changing the
ordinary no-trace call. Explicit legacy `main_search` and `l2` selections
through the wrapper currently reject a trace argument rather than silently
ignoring it. Other scientific routes remain uninstrumented. It records the run identity,
dataset/split/version identifiers, source revision, runtime versions, CPU
availability, algorithm/proposer source fingerprints, proposer configuration,
development-data fingerprint, confirmation-feature-pool fingerprint, budgets,
stage timings, candidate receipts/transitions, final candidate dispositions,
and confirmation row designs.

The recorder does not receive feature arrays, target arrays, measured target
values, predictions, or the measurement callback. The call site passes only
bounded metadata. The metadata guard rejects common raw-observation field
names at every nesting level. This is a guardrail, not a proof against a
malicious caller deliberately disguising data as an innocuous scalar field.

## Candidate lifecycle

Every proposal emitted by an external proposer and the built-in exhaustive
first-pass candidate receives a `candidate_received` event. It then needs
exactly one terminal lifecycle event:

- parse or mapping failure;
- fit failure;
- exclusion (constant, unmapped, non-finite, or pool limit);
- deduplication; or
- admission to the confirmation pool.

The auditor checks that admitted candidates map back to a receipt, that pool
ranks are contiguous and unique, that the pool-finalization event reproduces
the exact ordered candidate IDs, and that every pool member has exactly one
known final disposition after confirmation. A structurally unresolved
candidate keeps the trace at `VALID_INCOMPLETE`; unknown disposition labels
make it `INVALID`.

## Search-stage lifecycle

The auditor reconciles the instrumented stages: first-pass search, first-pass
candidate fitting, the optional external proposer, and experiment-ledger
recording. Every recorded `stage_started` must have exactly one corresponding
completion or failure event. A closed run with a stage left open remains
`VALID_INCOMPLETE`; a terminal stage event without a matching start, duplicate
terminal events, or an unknown stage is `INVALID`.

A proposer exception is recorded twice for different purposes:
`proposer_failed` carries the proposer identity, exception class and
allowlisted diagnostic summary; `stage_failed(stage="proposer")` closes the
stage lifecycle. The auditor verifies that these events pair and agree on
proposer identity and exception class. Free-form exception messages are not
stored. The built-in first-pass candidate's fitting failure is also emitted as
a candidate terminal event, so the first-pass receipt is not left apparently
unprocessed when settlement fitting raises.

Exact-confirmation measurement and contrast-confirmation exceptions are checked
against their own confirmation start/completion events. They are reported in
`confirmation_stage_failures` and leave the trace incomplete. A failed stage
is not a successful search, and its presence cannot make an interrupted run
complete.

## Confirmation measurement phase semantics

The exact-confirmation event contains the ordered pool-row indices and a
SHA-256 digest over their signed 64-bit little-endian encoding.

Contrast confirmation records each requested row batch and the subset newly
measured within the contrast phase. The contrast digest is calculated over requested
row indices in request order, with the same signed 64-bit little-endian
encoding. The auditor rebuilds both designs and checks the digests, row counts,
and row bounds against the recorded confirmation-pool size.

The exact-fit and contrast phases preserve the pre-existing independent
measurement semantics. Each phase avoids duplicate row reads within its own
design; a row may be read again if independently selected by the other phase.
The auditor therefore permits cross-phase overlap while continuing to reject
duplicates within either phase. It reports measurement_reads_by_phase and
measurement_row_reads_total separately from unique_measurement_row_indices
and unique_measurement_row_count. The search result rows_read must equal the
sum of exact and contrast phase reads. This matters for stochastic measurement
callbacks and avoids making observability a change to the measurement protocol.

## Provenance required for replayability

A trace may be structurally valid but is not called replayable unless it
contains all of the following:

- named `dataset_id`, `split_id`, and `dataset_version`;
- a hexadecimal Git `source_revision`;
- the development-data and confirmation-pool fingerprints and pool dimensions;
- grammar, search, trace, and active-proposer source fingerprints where
  applicable;
- runtime Python, NumPy, pandas, SciPy, and SymPy versions and platform; and
- run parameters including input names, seed, noise model, confirmation-row
  budget, candidate-pool limit, and an explicit compute-budget policy. A
  `caller_unspecified` records that no run-level limit was declared.
  `declared_unenforced` records caller-supplied CPU/wall limits that the
  current `main_search` path does not enforce; such a trace remains structurally
  valid but is not replayable as a bounded run. The `bounded` label is reserved
  until an enforcing runner can prove that its deadline covers the proposer
  tree and confirmation stages. Per-stage timings, CPU availability, and
  proposer-specific budget configuration are recorded separately.

The fingerprint is an integrity identifier, not a copy of the data. A data
owner must retain the matching dataset/split separately. The trace reconstructs
candidate-pool membership and the confirmation row design; it does not contain
the hidden confirmation targets and cannot independently recompute the
scientific verdict without access to those separately held observations.



## Historical seeded replay integration

`scripts/run_wrong_report_diagnosis.py` accepts `--trace-dir` and
`--source-revision`. With these options it emits a separate JSONL trace for
each seeded problem/reading and forwards the dataset, split, generator
version, and code revision through the refined default route. The runner's
evaluator record remains a separate object; the trace writer is never passed
the known law or raw confirmation targets.

`scripts/replay_historical_candidate_pool.py` performs a narrower downstream
autopsy. It reads a saved development-record candidate list, regenerates the
corresponding seeded development table, supplies only those saved formulas to
a proposer, and runs the current refined default route with the polynomial
candidate proposer disabled. It produces a separate report and SearchTrace
v4. Ground truth is evaluated only after the current route has completed; it
is not sent to the proposer or trace writer.

This candidate-pool replay does **not** reproduce historical candidate
generation, original code/runtime conditions, or equal compute budgets. It is
not a search-recall measurement, a blind/sealed benchmark, or evidence that a
new proposer improves discovery. It only helps determine whether the recorded
pool can be adjudicated differently by the current path.

The trace batch can be inspected with:

```bash
python scripts/audit_search_trace.py /path/to/one-trace.jsonl
```

A complete trace demonstrates structural and provenance completeness, not
that the selected formula is true. Re-running a seeded development generator
with the current code is a current-code replay of historical inputs, not an
exact reproduction of a past software version or a blind/sealed benchmark.
The `--stub` mode is a development smoke path only and must not be used to
claim search recall.

## Audit statuses

- `VALID_COMPLETE`: hash chain and lifecycle checks pass, the run closed,
  pool and dispositions reconcile, confirmation designs validate, and
  replay-grade provenance is present.
- `VALID_INCOMPLETE`: the recorded events are structurally valid, but the run
  did not close, a candidate/stage remains unresolved, or replay-grade
  provenance is missing.
- `INVALID`: malformed events, bad hash links, impossible lifecycle
  transitions, contradictory pool membership, invalid outcomes, or invalid
  confirmation designs were found.

A valid trace does not establish that the selected equation is true, unique,
novel, identifiable, or scientifically supported. The referee and blind
evaluation remain responsible for those conclusions.

## Integrity boundary

The event hash chain detects accidental mutation and inconsistent ordering.
It is not a digital signature or trusted timestamp: a party able to rewrite
the entire file can also recompute the chain. For tamper evidence against an
active attacker, an external signing key or append-only trusted store is
required.

Schema v4 adds replay-critical provenance and confirmation row indices. It is
not byte-compatible with pre-v4 confirmation traces; old traces must not be
silently relabelled as v4.


## Replayability and confirmation chronology

A non-empty run ID is required for replayability. When a proposer was configured
for a run, its proposer ID and implementation fingerprint are also required.
A missing identity does not make an otherwise well-formed trace structurally
invalid; it makes the trace incomplete for replay.

The auditor enforces the event order used by the search path: candidate-pool
finalization precedes exact or contrast confirmation; exact confirmation
completion follows its start; contrast starts only after exact confirmation has
completed (when exact confirmation ran); and each candidate's final
disposition follows either a terminal contrast result or an explicit
contrast-skipped event. A closed run with a premature disposition is invalid,
not complete.


The candidate IDs declared at exact- and contrast-confirmation start must be
non-empty subsets of the reconstructed candidate pool. This prevents a trace
from claiming a confirmation experiment over hypotheses that were never
actually admitted to the referee's pool.



## Nested proposer implementation provenance

When a proposer is configured, `run_started` also records
`proposer_component_manifest`. The manifest traverses only the repository's
known composition fields (`_inner`, `_members`, `_factory`, `_searches`,
and `_generator`). Each component records its qualified type, source
fingerprint, and allowlisted scalar configuration such as operator vocabulary,
seeds, budgets, beam widths and proposal limits. Callable factories and
`functools.partial` factories are fingerprinted as components in their own
right. Learned memory contents and runtime candidate results are never copied;
for the structure memory proposer, only the counts of remembered laws,
motifs and skeletons are recorded. Immutable input candidate archives are
represented by their item count and a canonical SHA-256 digest, not by a second
copy of their formula text. Their emitted proposals remain individually visible
in the candidate lifecycle events. Unsupported or unbounded archive state
keeps the manifest incomplete.

The aggregate `proposer_implementation_sha256` hashes the canonical manifest.
The auditor checks the manifest schema, component identities, individual
source hashes, component count and aggregate digest. A missing, truncated,
unknown or source-unavailable component makes the inventory incomplete and
the trace non-replayable; it does not make an otherwise well-formed trace
structurally invalid. Unknown object/configuration fields are not silently
discarded and counted as complete. This inventory is a bounded source/config
receipt, not a proof that a proposer has no hidden external dependencies or
that a third-party runtime is byte-for-byte reproducible.


## Explicit first-pass grammar coverage

The `run_started` event records the first-pass grammar explicitly:
binary and unary operator names, the maximum expression complexity for the
run, and the same implementation hash used by `first_pass_grammar_sha256`.
This allows an evaluator to inspect the active first-pass vocabulary without
reconstructing it from source code alone. It does not by itself prove that a
miss was out of vocabulary: proposer vocabularies, coordinate transforms,
alternative representations and other generation paths must also be
accounted for before assigning a pre-generation cause.


A source-unavailable component remains structurally valid but not replayable:
the manifest records a null component fingerprint and marks
`complete=false`. The auditor does not mistake an unavailable source for a
malformed trace, but it does prevent a replayability claim. A malformed
non-null digest or a mismatched aggregate manifest digest remains invalid.


## Per-member proposer runtime evidence

Composite proposers retain a bounded summary for each member: member index,
proposer ID and type, proposal count, elapsed time, exception class when a
member failed, and the member's allowlisted `last_run` diagnostics. The trace
sanitizer preserves safe nested search/generator summaries, including declared
operator vocabularies, budget-exhaustion flags, elapsed CPU/wall time,
coordinate-attempt counts, and portfolio member proposal counts. It omits
free-form exception messages and learned/raw observations. This lets the
autopsy distinguish a member that exhausted a declared budget from a member
that failed or returned no proposals, without allowing the proposer to inspect
evaluator truth or confirmation targets.


Remembered structure memory records only its operator vocabulary extracted
from stored motifs and law skeletons, together with the existing counts of
remembered laws, motifs and skeletons. The formulas themselves are not copied
into the run manifest. If the stored memory cannot be fully parsed, the
component inventory is marked incomplete and the trace is not replayable.


The manifest also records a SHA-256 fingerprint of the canonical remembered
memory snapshot (law count, motif keys/counts and whole-law skeleton keys/
variable counts). The hash identifies the exact memory state without writing
the remembered mathematical expressions into the run trace. An invalid or
unbounded memory snapshot makes the component inventory incomplete.
