# The OVERMIND-X experiment on `stage` (pull request 77)

**Status: experimental and audit-only. Nothing in force changed.** Merged into `stage` on 5 December 2026 on the
owner's word ("Merge into stage"), at the branch's head `4a8988e`. Reviewed and integrated by Claude Fable 5.2.

This page is the index of that work and the record of the review. Read it before citing any of the experiment's
numbers.

## Whose work this is

Another assistant wrote it on the branch `overmind-x-discovery-experiment`, committing in the owner's name, between
05:23 and 20:11 Berlin time on 5 December 2026 (56 commits). It opened pull request 77 against `master`. `master` takes nothing
directly (AGENTS.md 1.7), so the work was merged here instead. The branch stays, and work that lands on it later is
not on `stage` until it is merged again. One such commit arrived while the review ran: `4069c24` (20:54, a new
benchmark named QED-002). It is not reviewed and not merged.

## What came in

| Kind | Files |
| :--- | :--- |
| One module | `apedp_dyn/ode/active_design.py`: picks states to measure next so that rival ODE laws can be told apart. It proposes measurements and decides nothing. No route calls it. |
| Nine scripts | `scripts/benchmark_ode_active_design.py`, `benchmark_ode_active_design_blind.py`, `benchmark_overmind_x_end_to_end.py`, `benchmark_overmind_x_model_selection.py`, `benchmark_overmind_x_model_selection_v3.py`, `benchmark_overmind_x_apedp_referee.py`, `diagnose_overmind_x_apedp_referee.py`, `benchmark_overmind_x_precision_aware_contrast.py`, `benchmark_overmind_x_apedp_integration_008.py` |
| Nine test files | `tests/test_ode_active_design.py`, `test_ode_active_design_blind.py`, `test_overmind_x_*.py` (seven). 45 tests. |
| Nine workflows | `.github/workflows/overmind-x-*.yml` |
| Fifteen notes | `docs/PREREG-OVERMIND-X-*.md` (eight), `docs/RESULT-OVERMIND-X-*.md` (six), `docs/DIAGNOSTIC-OVERMIND-X-PRECISION-AWARE-CONTRAST-006.md` |

It also added a row for the module to `docs/DOCUMENTATION.md` and a test that holds that row's wording
(`tests/test_documentation_and_spec_integrity.py`).

## What the experiments found, in their own notes' terms

Every system is generated: the laws come from a small fixed set of terms, and the search is given a library that
holds those terms. None of this is a test on measured data, on laws outside the library, or against another engine.
The notes say so themselves.

| Experiment | Question | Outcome |
| :--- | :--- | :--- |
| ACTIVE-DESIGN-001 | Does the selector pick points where two rivals differ more than random points do? One fixture. | Yes: mean gap 0.170 against 0.082. A software check. |
| ACTIVE-DESIGN-002 | With the true law one of two supplied rivals, do chosen follow-up points identify it more often? 32 one-variable systems, 100 noise draws each. | At 1 % noise 83.0 % with chosen points, 78.7 % with random points, 72.6 % with none. At 5 %: 59.4 %, 57.1 %, 56.5 %. Its note calls it exploratory: the protocol was written down after the first run. |
| END-TO-END-001 | Sparse regression from noisy trajectories: a polynomial library against one with trigonometric and rational terms added. 24 three-variable systems. | **Negative.** The wider library finds 97.5 % of the true terms and 1,114 false ones (F1 0.29 against 0.40). |
| MODEL-SELECTION-002 | The same, with the threshold chosen on a development seed family. | **Negative.** Over 1,000 false terms in every arm with the wider library. |
| MODEL-SELECTION-003 | The same with wider starting states, eight trajectories a system and features scaled by their RMS. | The wider library finds 97.1 % of the terms with 5 false ones; held-out rate error 1.0 %. The conditions were changed after 002 failed. |
| INTEGRATION-004 | The candidates of 003 given to the ODE route in force, then the assembled system integrated on untouched trajectories. 12 systems. | 31 and 28 of 36 component laws reported, none more than 5 % wrong on the untouched trajectories; 9 and 5 of 12 systems complete. A corrected replay on a seed family already inspected. |
| DIAGNOSTIC-006 | Why did the route refuse an accurate candidate? Three systems chosen after seeing 004. | The refusal goes away if the contrast's noise scale may not fall below the confirmation rows' own rate error. After the fact; shows a possible cause. |
| CONTRAST-007 | That floor through the whole route against the route unchanged. 24 systems of a fresh seed family. | **Its plan's mark was missed.** Complete systems 14 to 16 and 9 to 9 (2 better, 0 worse, 22 equal; p = 0.25). The route stays as it is. |
| INTEGRATION-008 | 004 again on a fresh seed family, with marks fixed beforehand. | **Not run when this was merged.** Its first run was queued on GitHub. |

## Where this stands under the repository's rules

* **These notes are not preregistrations of this repository.** A preregistration here is frozen by digest in
  `preregistration/`, has an independent review on record before it is frozen and before its result is recorded
  (AGENTS.md 1.6), and is run once. These notes sit in `docs/`, have no digest and no review. Treat them as
  development records with fixed seeds. Do not cite them as preregistered results.
* **The history cannot show that a plan was fixed before its seeds were first run.** Plan, runner and tests arrive in
  one commit, and the recorded run follows within minutes. For 003 the run started in the minute of the commit. The
  recorded run of 002 (10:15 UTC) is later than the recorded run of 003 (10:02 UTC), though 002 is said to have
  motivated 003, so an earlier run of 002 exists that is not on record.
* **Runners changed between a plan's commit and its recorded run:**
  * END-TO-END-001: plan at `555870b`, run on `f38b2e0`. In between `5ff421f` changed how the held-out
    trajectories are built: before it they came from a system with other coefficients, after it from the same
    system started elsewhere. No deviation is recorded.
  * MODEL-SELECTION-002: plan at `a4e9299`, run on `944ea72`. In between `99eccf7` corrected the orientation of the
    true coefficients in the scorer and `b63db06` moved the scorer's access to the truth. No deviation is recorded.
  * INTEGRATION-004: the first run mistranslated interaction terms (`50eb8ae` repairs it). Its note says the
    recorded result is a corrected replay on an inspected seed family.
  * CONTRAST-007: plan at `87f39f9`, run on `eef0b18`, which adds the record of each candidate formula and its
    digest. The decision rule is unchanged.
* **"No false promotion" is not this repository's count.** The experiments count a reported component as false when
  its rate is more than 5 % wrong on untouched trajectories. The ledgers here count three kinds of report: the law,
  accurate but not the law, and wrong (`wider_rows.counted_as`). A component with a wrong term and a small error is
  no false promotion there and would be "accurate, not the law" here. That count has not been made for these runs.
  Zero in 31 reports bounds the rate below about 9 % at 95 %, and the arms share their systems, so their reports
  cannot be added up.
* **Two scripts change the route's behaviour while they run, without editing it.**
  `benchmark_overmind_x_precision_aware_contrast.py` replaces `contrast_confirmation.noise_scale` and
  `route_in_force.discover_component` for the length of a call; `diagnose_overmind_x_apedp_referee.py` replaces
  `contrast_confirmation.contrast_confirm`. Both put the original back in a `finally`.
  `contrast_confirmation.py` is held by thirteen frozen plans (`DIGEST-CONTRAST` and `DIGEST-MMLM-ORDER` among them)
  and its bytes are unchanged. Nothing outside those two scripts sees the change.

## What was changed on integration

All in the commit after the merge, so the merge itself is the branch as it was.

1. **The CI contract was not loosened.** The branch changed `tests/test_ci_quality_contract.py` to accept any job
   that installs `pytest` by name. `stage` keeps its rule: a job that runs the tests first installs the project
   with its test extra. Eight of the nine workflows now install the way every other workflow here does
   (`docs/DECISION_MEMORY.md` D-15 says why).
2. **The workflows no longer start on every pull request to `master`.** Eight of the nine had `pull_request:
   branches: [master]`, so any pull request to `master`, a Dependabot one included, started eight benchmark runs,
   one of them 32 minutes long. They now start on a push to the experiment's own branch, or on request.
3. `actions/upload-artifact` from v4 to v7, as in the rest of the tree; a 10-minute limit on the one job that had
   none.
4. **The selector's memory is bounded.** The distance from each candidate point to its nearest observed state was
   computed in one array of cloud points by observed states by dimensions: nothing for the benchmark's 8 observed
   states, 2 GB twice for 20,000. It is now computed a block of points at a time. Every number is the same to the
   last bit, and the benchmark's output file is unchanged byte for byte
   (`tests/test_ode_active_design_bounds.py`).
5. This page, the rows in `docs/DOCUMENTATION.md`, the entry in `CHANGELOG.md`.

Not changed: any runner, any plan or result note, any test of the branch, any file of a route.

## What was checked, and what was not

Checked on the merged tree (5 December 2026, this workspace, Python 3.13):

| Rerun here | Compared with | Result |
| :--- | :--- | :--- |
| `benchmark_ode_active_design.py` | ACTIVE-DESIGN-001's expected direction | holds: 0.170 against 0.082 |
| `benchmark_ode_active_design_blind.py` | the table in `PREREG-OVERMIND-X-ACTIVE-DESIGN-002.md` | every figure the same |
| `benchmark_overmind_x_end_to_end.py` | `RESULT-…-END-TO-END-ODE-001.md` | every figure the same |
| `benchmark_overmind_x_model_selection.py` | `RESULT-…-MODEL-SELECTION-002.md` | every figure the same |
| `benchmark_overmind_x_model_selection_v3.py` | `RESULT-…-MODEL-SELECTION-003.md` | every figure the same |
| `benchmark_overmind_x_apedp_referee.py` | `RESULT-…-APEDP-REFEREE-INTEGRATION-004.md` | every figure the same (elapsed time apart) |
| `diagnose_overmind_x_apedp_referee.py --systems 0,7,9` | `RESULT-…-APEDP-PRECISION-DIAGNOSTIC-006.md` | every verdict, error and p-value it cites the same |
| `benchmark_overmind_x_precision_aware_contrast.py` | `RESULT-…-PRECISION-AWARE-CONTRAST-007.md` | every figure of its three tables the same; one sentence differs (below) |

The one difference: the 007 note says the floor "activated for 104 of 360 noise-scale evaluations across the
experiment". This rerun gives 104 of 360 for the stability candidates and 113 of 360 for the others, so the note
quotes one kind of candidate's count as the experiment's. No decision rests on that count.

The route runs were made on `stage`'s tree, which differs from the tree they were first run on (`master` plus the
branch). That they agree shows that nothing `stage` added since `master` changes these results.

Also: the branch's tests pass under Python 3.13 and 3.11; `ruff` and `mypy` are clean on its Python files; the module
was read in full; the scripts were searched for what they import from the repository, what they write, any call
out to a process or the network, and where they replace a function of the route.

**Not checked:**

* The generators and scorers of the scripts were not read line by line. Whether a development seed family leaks
  into a held-out one was not tested beyond the seeds being different numbers.
* The raw artifacts of the recorded runs on GitHub. They cannot be downloaded through this workspace's proxy, so
  the comparison is with the figures the notes quote.
* `benchmark_overmind_x_apedp_integration_008.py` was **not run here**, on purpose: its plan names its first
  evaluation, and that was queued on GitHub.
* The selector was not attacked with hostile formulas. It parses rivals through
  `deciding_measurement.predictions`, whose bounds are the parser's.
* No count of the three kinds of report was made for the route runs.

## Limits of the module, recorded on review

* It may propose states outside the observed range, by up to the trust radius (0.75 standard deviations from the
  nearest observed state). `deciding_measurement.deciding_points` stays inside the range. The first fixture's chosen
  points are at ±0.177 for states observed on [−0.15, 0.15].
* It can return fewer points than asked for, and none when the rivals agree everywhere.
* A variable that never changes in the data is given a scale of 1 in its own units, so the cloud then moves it by
  about half a unit whatever the unit is.
* Its evidence is ACTIVE-DESIGN-002: one-variable systems, the true law among two supplied rivals, exploratory.

## How to run

```
PYTHONPATH=. python scripts/benchmark_ode_active_design_blind.py --output active_design_002.json
PYTHONPATH=. python scripts/benchmark_overmind_x_model_selection_v3.py --output model_selection_003.json
PYTHONPATH=. python scripts/benchmark_overmind_x_apedp_referee.py --output referee_004.json
```

The first two take under a minute. The route runs take 3 to 45 minutes each. A workflow can be started on request
only once its file is on `master`; until then they run on a push to the experiment's branch.

## Open, for the owner

1. Whether any of this goes further. By its own notes nothing here supports a change to a route: the one
   intervention that was tested on fresh seeds (CONTRAST-007) missed its mark.
2. INTEGRATION-008's result, when its run finishes, lands on the experiment's branch and needs another merge.
3. Each push to the experiment's branch starts 12 workflow runs there, and started 10 more while the pull request
   pointed at `master`. At 20:20 Berlin time on 5 December, 96 runs were queued and 20 running in this repository.
