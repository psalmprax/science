# Decision memory: why each safeguard exists

**Read this before you loosen, remove, bypass or "repair" a check, a gate, a bound, a threshold or a frozen file, and
add an entry when you add or change one** (AGENTS.md 1.8). Any model working on this repository reads the same record.

The habit comes from Google's *Self-Improvement Memory Enables Continual Recursive Self-Improvement* (arXiv
2611.18856, November 2026). It found that a harness improved by one model and handed to another without the record of
why each change was made did worse. Lacking that record, the next model took inherited safeguards for faults and broke
them. A list of the problems alone did worse than the full record: what was tried, why, what was expected, and what was
seen. (As its published summaries report; the paper itself was not read here.) The owner asked on 1 December 2026 that this repository keep such a record, readable by every assistant that
works on it.

Each entry gives:
* **where** the safeguard lives and what pins it;
* the **root cause**: the incident it answers;
* **what was done and why**;
* what was **expected**, and what was **observed**;
* **who made it**, and **how to change it** without undoing the reason.

The longer accounts are in `docs/SYSTEM_FLAWS_AUDIT.md`, `CHANGELOG.md` and each module's docstring.

---

## D-1 The formula parser's bounds

* **Where:** `apedp_dyn/safety.py`: `_bounded_parse`, `_BoundedEvaluation`, `_built_within_reach` and the `MAX_*`
  bounds. Pinned by `tests/test_formula_and_name_safety.py` (188 tests).
* **Root cause:** SymPy's parser evaluates formula text as Python, and a short formula could hold a worker for minutes
  or fill its memory. Examples: `exp(1e9999)`, `(1000!)**...`, `"-" * 1900 + "x"`, `((1e300)**1000)**1000 // 1` (a
  996-million-bit integer), `Heaviside(sin(exp(10**9)))` and `re(cos(y)**1000)`. Four outside reviews, from 27 to 30
  November 2026, each found more ways; audit M-51.
* **What was done and why:** there is now one parse. SymPy only rewrites the text into code, and the code is run step
  by step.
  * **Before each step:** exact-number sizes, exponents, nesting depth (500 levels) and function arguments are
    checked. A constant given to a function is held to 1,000 bits, like an exact number. Whole powers inside `re` and
    `im` add up to 100 at most.
  * **After each step:** every number built, decimal or constant, is held to 20,000 bits.
  * **Each bound has its own number.** None relies on the interpreter's recursion limit, which CI had raised in one
    worker, or on a second parse, which was the cause of three earlier holes.
* **Expected:** every formula in the repository parses to the same expression as before, and hostile formulas are
  refused at once.
* **Observed:** all 53,659 repository formula strings parse the same. Every review formula is refused within 0.03 s.
  900 random formulas ran with none hanging; two took 0.8 and 1.4 s while the machine was loaded.
* **Who:** Claude Opus 5.5, 28 to 30 November 2026, from reviews passed on by the owner.
* **How to change it:** raise a bound only for a named formula that needs it. Before doing so, compare old and new
  over the repository's formula strings, and run the review payloads and a random sweep of 500 or more formulas, each
  in a separate process under a time limit. Never make a refused formula pass by removing the check that refused it.

## D-2 A formula from outside is parsed in a process of its own

* **Where:** `apedp_dyn/safety.parse_within` (forkserver process, 5 s, 1 GiB) and `apedp.safety.formula_kind`. Used
  by the older API's routes in `apedp/api/routes/metrology.py`, `epistemic.py` and `repair.py`, which hand the parse
  on (`parsed=`) instead of parsing again. Pinned by the route tests in `tests/test_formula_and_name_safety.py`.
* **Root cause:** a bounded parse inside the server's own process still shares its memory and its event loop. On
  30 November an outside review found `/repair/anomalies` parsing in-process, and the tournament route parsing a
  second time after its bounded parse.
* **Expected and observed:** a formula that slips past every bound is stopped after 5 s without taking the server
  down. A test stops a parse that takes too long.
* **Who:** Claude Opus 5.5, 30 November 2026.
* **How to change it:** a new route that takes formula text parses it with `parse_within` and passes the result on.

## D-3 The Lean evidence check

* **Where:** `apedp_referee/proof_evidence.py` (`lean_code_only`, `lean_source_objections`, `axiom_dependent`).
  Pinned by `apedp_referee/tests/test_apedp_referee.py`.
* **Root cause:** a proof that leaves a goal open (`sorry`, `admit`, `sorryAx`), or that trusts compiled code
  (`native_decide`, `ofReduceBool`, `ofReduceNat`, `reduceNat`, `implemented_by`), was accepted as evidence when it
  was hidden from the reading. It could hide behind `_root_.sorryAx`, a raw string, the braces of an interpolated
  string, a guillemet name, or a comment inside an interpolation; a primed name gave a false alarm. Outside reviews of
  30 November; audit M-52.
* **What was done and why:** one lexer that reads as Lean reads: names whole, guillemet names as names (their text
  kept as code), raw strings without escapes, and interpolated braces as code with their own comments.
  * **A declared `axiom` is not refused outright.** The bridge declares the real field that way, so refusing every
    axiom would refuse every proof it writes.
  * **Instead, a theorem resting on an axiom is marked `axiom_dependent`, and Stage 1 refuses it.** A result that
    postulates what it should prove is refused there. Compare the quantum-gravity paper of November 2026, whose
    argument was criticised for assuming unitarity rather than proving it.
* **Who:** Claude Opus 5.5, from outside reviews, 28 to 30 November 2026.
* **How to change it:** test each Lean lexical form against Lean's own reading before changing the lexer.

## D-4 Frozen plans and their digests

* **Where:** `preregistration/DIGEST-*.json`. Each runner refuses to start if a file differs from its digest, and
  tests pin the digests (for example `tests/test_no_switch_route.py`).
* **Root cause:** a plan's consequences, fixed before its run, are what stop results being read to suit; a plan
  edited after its data would no longer do that.
* **What was done:** a plan is frozen by digest after an outside cold review (AGENTS.md 1.6), run once, and
  recorded. A deviation is written beside the result, never into the frozen file.
* **Who:** the owner's rule. PREREG-NO-SWITCH-2026-11 was frozen on 30 November 2026 by Claude Opus 5.5, after the
  owner's reviewer's review.
* **How to change it:** you don't. Record a deviation, or write a new plan.

## D-5 The owner decides what is in force; `stage` first

* **Where:** AGENTS.md 1.5 and 1.7, and the owner's standing preference.
* **Root cause:** an agent read a preregistered consequence as authority to change what the system runs.
* **What was done:** a result proposes, and the owner decides. All work goes to `stage`; `master` changes only by
  merging `stage`, on the owner's word, after its checks. Deploying stays off until the owner says otherwise.
* **How to change it:** only the owner can.

## D-6 Line ceilings and the exception-hygiene ratchet

* **Where:** `benchmarks/exception_hygiene_baseline.json`, `tests/test_dyn_exception_hygiene.py`, and the split
  modules' ceilings (for example `apedp_referee/promotion_lifecycle.py` at 1,148 lines and `apedp_dyn/ui/server.py`
  at 1,230).
* **Root cause:** large modules with blanket exception handlers grew without bound, and silenced errors hid faults.
* **What was done:** the count of silent handlers and the size of each listed module can only fall.
* **Observed:** on 30 November 2026 a change made `apedp/repair.py` 1,100 lines against its 1,088. It was fixed by
  moving a helper to `apedp/safety.py`, not by raising the ceiling.
* **How to change it:** move or shrink code. Do not raise a ceiling to make new code fit.

## D-7 Search processes that cannot hang

* **Where:** `apedp_dyn/proposers/hard_exit.py`, pinned by `tests/test_hard_exit.py`. Inside `apedp_dyn`, only
  `recursion/levels.py` and `ui/route_endpoint.py` use it directly.
* **Root cause:** runs stopped forever. A search process told to stop could hang while its Julia runtime closed, and
  with four or more inputs about one in four never left.
* **What was done:** each search process leaves as soon as it has answered. One that has not gone 20 seconds after it
  was told to is killed from outside, and every answer is in by then.
* **Observed:** on GitHub, 120 readings ran and none stopped forever. 19 processes that would not go were killed.
* **Who:** in force for the product since 25 November 2026, by the owner's decision 2.
  `APEDP_SEARCH_PROCESSES=wait` gives the stage as frozen.

## D-8 The last checks in force, and their switch

* **Where:** `apedp_dyn/discovery_l2/vouched_route_v2.py`, the last step of the table route.
  `APEDP_TABLE_VOUCHING=off` turns it off.
* **Root cause:** near-miss rivals and counterfeit laws were reported. The second version passed its blind test on
  23 November 2026: no wrong law in 189 handed reports.
* **The switch:** when the law the route took fails a check, the smallest other member of its class that passed is
  reported in its place.
* **Observed:** behind the product's own search, the switch is where most wrong reports come from. In the no-switch
  rehearsal, 15 of its 35 reports were wrong and 1 was the law.
* **Status:** never switching is under a frozen blind test (PREREG-NO-SWITCH-2026-11), waiting for the reviewer's
  laws.
* **How to change it:** the switch stays until the owner decides on that result.

## D-9 Counting a report beyond its table

* **Where:** `apedp_dyn/discovery_l2/wider_rows.py` and `specifications/discovery_checks_additions_v1.json` (pinned;
  a new threshold there needs the owner's word, its pin and a CHANGELOG entry).
* **Root cause:** approximations accurate on the table and wrong beyond it were counted as right. On 28 November the
  implicit proposer reported an exponential as an algebraic law.
* **What was done:** by the owner's decision of 29 November 2026, a report that is not the law's own form is wrong
  unless it stays accurate on rows from a range twice as wide.
* **Observed:** on ordinary development tables, 16.9 % of the route in force's reports are wrong against a 5 % limit.
  This is the system's main open problem (`docs/WRONG_REPORTS_LEDGER.md`).
* **How to change it:** only on the owner's word. Recorded results keep the counting their plans fixed.

## D-10 Holdouts and held-back data

* **Where:** `FullLineageExperimentLedger` with `HoldoutContaminationError`, `real_data.load` (which refuses the
  held-back real tables), and the development harness, which never reads the 40 held-back invented laws.
* **Root cause:** looking at data meant to confirm a result lets the result be shaped to it.
* **What was done:**
  * a holdout slice a candidate failed on is burned for good;
  * the eight held-back real tables are used up and locked;
  * the finance panel's holdout (`panel_holdout.csv.gz`) is never opened;
  * no finance audit runs without the owner's "run it".
* **Observed:** on 1 December 2026 the ledger was tried against every truncation, every single-bit flip and every
  reordering, deletion or duplication of a line. Each raised `LedgerIntegrityError`; none loaded quietly with a burn
  forgotten (`apedp_referee/tests/test_referee_under_fault_and_random_use.py`, Claude Opus 5.5).
* **How to change it:** never rename slices, reset the burned registry or read held-back data to rescue a result
  (AGENTS.md 1.2). A change to the ledger's format must keep every fault-injection test passing.

## D-11 CI: "Everything except the trustees' signature"

* **Where:** `.github/workflows/test.yml`. The job "Governance manifest covers the spec pin" stays red until two
  registered trustees sign the request in `docs/GOVERNANCE_RESIGNING_REQUEST.md` section 8 (digests `a8177b25…f37329`
  and `60eabf58…b220d0`).
* **Root cause:**
  * the build is red on every push for the missing signatures, so a real failure is easy to miss;
  * from 26 to 27 November one failing test hid about 6,500 tests for a day, because the suite stops at its first
    failure.
* **What was done:** one aggregate job reports everything except the signature. It is read after every push, and a
  failure is fixed on `stage` the same day.
* **How to change it:** no agent forges signatures, generates replacement keys, lowers the quorum or reuses old
  signatures. On 2026-12-06 the repository owner explicitly authorized a narrowly scoped CI-only override for the exact canonical-spec digest `a8177b25…f37329` and discovery-check digest `60eabf58…b220d0`. `specifications/governance_owner_override.json` records the decision and historical manifest anchor; `docs/GOVERNANCE_OWNER_OVERRIDE.md` defines its limits. The override does not make the trustee manifest valid for the newer revision and does not bypass runtime enforcement. It expires on any digest change.

## D-12 A cold review on record before freezing and before a result

* **Where:** `preregistration/REVIEW-<plan>.md`, enforced by `tests/test_cold_reviews_are_on_record.py` (AGENTS.md
  1.6).
* **Root cause:** an outside review of 1 December 2026 found the independent-review rule the weakest link. It was
  asserted, and in most rounds it was done by the agent that wrote the plan: many results say "reviewed by nobody
  but me".
* **What was done:** each review is now a committed file with two sections, **Before freezing** and **Before the
  result**. Each names the reviewer, says they are not an author of the plan, and lists the checks done and the
  findings with what was done about each. CI refuses a frozen plan or a recorded result without its section. The 35
  plans and 33 results recorded before the rule are listed by full dated plan ID (`-2026-11`), and the test pins each
  list's length and format.
  - **Hardened 4 December 2026 (Antigravity, on the owner's word):** removed the hardcoded `SUFFIX = "-2026-11"` and
    stopped stripping `-\d{4}-\d{2}$` before exemption lookups. Previously, freezing a `-2026-12` plan failed by
    looking for a `-2026-11` review file, while reusing a pre-rule stem with a `-2026-12` date would silently inherit
    the pre-rule exemption and bypass cold review. Two regression tests pin both cases.
* **Expected:** no new plan is frozen and no new result recorded on a self-review alone, across any date suffix. The
  finance audits' results were the first held to it.
* **Who:** Claude Opus 5.5, 1 December 2026, on the owner's word; hardened on 4 December 2026 by Antigravity on the
  owner's word. The first review file is PREREG-NO-SWITCH-2026-11's, from the owner's outside reviewer.
* **How to change it:** never add a name to the lists of what came before the rule, and never strip date suffixes when
  matching exemptions. A plan without a reviewer is not frozen.

## D-13 A report on one table is a screened predictive equation, not a law

* **Where:** `apedp_dyn/ui/route_endpoint.py`: `LABEL` and `TRACK_RECORD`, in every reading of the table route,
  next to the valid range already given (`measured_range`). The key stays `law` so that callers keep working.
* **Root cause:** on noisy tables the filter rejects formulas that disagree with a rival beyond the table. It cannot
  tell the law from an approximation that agrees with every rival. At 1 % noise the route in force reports 15 true
  laws, 33 approximations and 24 wrong of 72 (`benchmarks/no_switch/rehearsal.json`). In round 2, even the best
  filter still made about two reports in five approximations (`docs/WRONG_REPORTS_LEDGER.md`).
* **What was done:** a report is labelled "screened predictive equation", with the route's three-bucket record
  attached, never "the law". "Law" is kept for evidence beyond one table: noise-free rows, several regimes, or
  follow-up measurements. The word "validated" is not used until a preregistered promotion run passes its 5 % bound.
* **Expected:** no reader of a single reading takes an approximation for an identified law.
* **Who:** the owner's decision, 1 December 2026, sent as their outside reviewer's reply; built by Claude Opus 5.5.
* **Not yet:** the dashboard's wording (`apedp_dyn/ui/dashboard.html`) and the server (`ui/server.py`) are pinned by
  a frozen plan, so they still say "law" until that plan allows a change.
* **How to change it:** the owner's word. The track record changes only with its record and with the test that ties
  the two.

## D-14 An opt-in mode that asks for measurements beyond the table

* **Where:** `apedp_dyn/discovery_l2/ask_mode.py`; `"ask": true` on `POST /api/discover/route` and the endpoint
  `POST /api/discover/confirm` in `apedp_dyn/ui/route_endpoint.py`. The check itself is
  `apedp_dyn/discovery_l2/contrast_beyond.py` (idea 12 of `docs/WRONG_REPORTS_LEDGER.md`).
* **Root cause:** every wrong report the static filters leave is accurate on its table and smooth beyond it, so no
  check of the table's own rows sees it. One row beyond the table does. The idea is the non-neural program search
  project's: keep several fits and ask for the one or two answers that split them.
* **What was done:** the route's report is kept only if at most two measurements beyond the table confirm it. A
  formula takes part only if the table pins it down there by its own error bars. No formula is swapped in.
* **Expected and observed (development, 654 tables that had been inspected):** the route reports 435 = 211 the law +
  134 accurate + 90 wrong; after the measurements 272 = 200 + 70 + 2, with 1 to 4 wrong over five draws. By its own
  pass marks it failed on the trap tables: 8 of 24 trap laws at 1 % noise are withheld as not pinned.
* **Observed on tables it was not developed on (round 3, 5 December 2026):** on 299 fresh curriculum tables the route
  reports 196 = 60 the law + 72 accurate + 64 wrong, and the check keeps 98 = 59 + 35 + 4. On 120 traps written
  against the check the route reports 87 = 38 + 19 + 30 and the check keeps 37 = 26 + 10 + 1. It withholds 12 of 38
  true laws there, most where the law has a pole or an edge inside the range, and so misses the mark fixed before
  the round (keep 90 %). By that mark it is killed as a candidate for a promotion run. It stays opt-in and
  experimental, and shows these numbers (`docs/WRONG_REPORTS_LEDGER.md`, round 3 result).
* **Why it is opt-in and experimental:** it needs a caller who can measure again; its evidence is development
  evidence; its constants are a prototype's and are not pinned thresholds.
* **Do not "repair":** the rule that an unpinned formula is withheld without a measurement (two made-up tables showed
  that confirming at one sharp row lets look-alikes through); the rule that "no reading" refutes nobody; the store
  that keeps open checks in memory so that no formula comes back from a caller to be parsed.
* **Who:** the owner's decision of 5 December 2026 ("do all the 3"); built by Claude Fable 5.2.
* **How to change it:** the owner's word. Making it more than experimental needs a version that meets its marks on
  traps it was not written against, its thresholds named and pinned, and a cold review.

## D-15 A job that runs the tests installs the project with its test extra first

* **Where:** `tests/test_ci_quality_contract.py::test_python_test_jobs_install_test_dependencies_before_pytest`. It
  reads every workflow and refuses a job that runs `python -m pytest` before a step has run
  `pip install -e ".[…test…]"`. Added on 19 October 2026 with the scoped quality gates (commit `5c2cacb`).
* **Root cause:** 44 test files here skip when a package is absent (`pytest.importorskip` for scikit-learn, JAX,
  Qiskit, torch and others). A job that installs a few packages by name and then runs the tests can be green while
  it tested less than it appears to, and each such job is one more list of packages to keep in step with
  `pyproject.toml`. With the project installed, every job tests against the one set of dependencies the project
  declares, and imports resolve as they do for a user of the package.
* **What was proposed and not kept (5 December 2026):** the OVERMIND-X experiment's workflows install
  `numpy scipy pandas sympy pint scikit-learn pytest` by name. Its branch (pull request 77) loosened the check to
  accept any step that installs `pytest`. On integration the check was restored to its form on `stage`, and the
  eight workflows that run tests were given the install every other workflow here uses (CPU `torch`, then
  `python -m pip install -e ".[dev,test]"`).
* **Expected and observed:** the experiment's tests and benchmarks need nothing beyond the project's declared
  dependencies, so the standard install was expected to change no result. Observed: its seven recorded results were
  rerun on `stage`'s tree in an environment with the project installed with its extras (Python 3.13; the
  workflows use 3.12) and each came out the same (`docs/OVERMIND_X_EXPERIMENT_2026-12-05.md`). The cost is two to
  three minutes of installing in each run.
* **Seen again (6 to 7 December 2026):** a tenth workflow, `nnps-qphase-adapter.yml`, was pushed to `stage` with
  `pip install numpy pytest`. This time the check was left as it is and did its work: the Python quality job
  failed. The test jobs wait for that job, so they were skipped, and for half a day no test ran on `stage`'s head;
  two more failing tests stayed out of sight behind it (a row of `docs/DOCUMENTATION.md` rewritten without the
  figures a test pins, and a new module missing from `docs/VQC_PHASE0_CAPABILITY_INVENTORY.md`). Repaired on the
  owner's word of 7 December ("fix and push"): the workflow has the standard install, and the two documents say
  what their tests hold. What to take from it: run `tests/test_ci_quality_contract.py` before pushing a workflow,
  and after a push read the test jobs, not only the first job that failed.
* **Loosened a second time, and restored (13 to 14 December 2026):** the squash of pull request 87 (`5ad5bb2`)
  changed the check so that a job passed when any earlier step mentioned both `pip install` and `pytest`, with
  named lists for `mosaic-x-smoke.yml` and `qec-duel.yml`. That accepts every workflow that installs pytest by
  name, the form rejected on 5 December, and this entry was not updated. On the owner's decision of 14 December
  ("Restore the strict D-15 installation check. I do not approve the loosening.") the test is back in its earlier
  form, and both workflows install CPU `torch` and then `python -m pip install -e ".[dev,test]"`; the shard job's
  full-search step adds the declared `search` extra for PySR.
* **Who:** the check is Copilot's coding agent's (October 2026). Keeping it on integration, and the repairs of 7
  and 14 December: Claude Fable 5.2 and Claude Opus 5.5.
* **How to change it:** if a job truly cannot install the project (a different interpreter, a container without
  the build tools), exempt that job by name in the test with the reason beside it, as the two jobs of `test.yml`
  already are. Do not widen the pattern to "anything that installs pytest".


## D-16 Quantum circuit proposals must not become identity on refusal

* **Where:** apedp_mmlm/quantum_discovery.py (ZXDiagram.from_circuit, validate, extract_circuit, to_circuit) and apedp_dyn/vqc/nnps_proposer.py.
* **Root cause:** the former diagram-to-circuit method returned an optimised empty circuit without reading the graph, while the input translator skipped non-gate and unsupported operations. That can turn an unhandled operation into an apparently valid identity candidate. A proposer proof is also not a substitute for the independent circuit referee.
* **What was built:** explicit input/output boundaries, wire traversal, paired cross-edge recognition, topological event ordering and structural refusal for graphs outside the supported circuit-like H/X/Z/S/Sdg/T/Tdg/CX/CZ subset. Conditional, parameterised, non-unitary and unsupported inputs refuse. The NNPS adapter requires a 64-bit Z3-UNSAT proof envelope and then independently runs APEDP VQC unitary equivalence.
* **Expected:** a malformed or out-of-scope graph/proposal can never silently become identity or enter the referee as a trusted result. A failed/unknown external proof never yields a proved proposal. The feature remains experimental; no default route or promotion policy is changed.
* **Observed on review (7 December 2026, Claude Fable 5.2):** for a diagram built from a circuit the expectation
  held: 2,000 random circuits of the supported gates (1 to 5 qubits, up to 40 gates) each came back as the same
  gates and `VALID` by `adjudicate_equivalence`. For a diagram built or edited by hand it did **not** hold. Each
  diagram was worked out as a tensor network, which shares no code with the extractor, and 3,000 diagrams were
  changed at random (an edge's kind flipped, a phase or a spider's kind changed, an edge added or dropped): 462
  were extracted to a circuit that was not the diagram's map and 179 ended in a `KeyError`. The cause was one
  thing: `extract_circuit` read a wire edge's kind only on the way into a phase spider, so a Hadamard edge
  anywhere else was left out (straight from an input to an output, into an output, into a spider of a CX or a
  CZ). And `add_spider` rounded a fractional phase down. On the adapter's side a wrong candidate labelled proved
  was rejected, as expected, but the caller could pass the referee's `tolerance`, and at 10 the wrong candidate
  was `VALID`; targets given as fractions, text or booleans were read as qubits; and two million operations held
  the caller for 112 s.
* **Repaired by class, not by case (7 December 2026, the owner's word: "close these gaps"):**
  * *Extractor.* One rule for every wire edge, the last one into the output included: a Hadamard edge is read
    only on the way into a zero-phase Z spider with no cross-wire edge, which is how `from_circuit` writes an H
    gate; anywhere else it is refused. A phase is a whole number of eighth-turns, at `add_spider` and at
    `validate`. Afterwards, over 24,000 changed diagrams (eight seeds): none extracted to a wrong circuit, none
    ending in an error that is not a refusal. Against the code before, on the same 12,000 diagrams: 1,939 wrong
    circuits and 641 `KeyError` became refusals, 1,789 right circuits stayed right, and 2 right circuits became
    refusals (their dropped edges had happened to cancel). The 2,000 round trips are unchanged. The wire walk is
    linear now: 32,000 gates on one qubit take 0.2 s each way, not 3 s.
  * *Adapter.* The caller may tighten the referee's tolerance and never loosen it past the referee's own default,
    which is read from the referee's signature. A field is the value the contract names or the proposal is
    refused (`1` is not `True` or `1.0`; a target is a whole number in a list). An operation with a key the
    adapter does not read is refused, since leaving a condition or a parameter out would judge another circuit.
    A candidate has at most 10,000 operations, and nothing longer than a supported name or wider than a supported
    gate is read through or quoted in a message. On 3,000 well-formed proposals the verdict is the same as before
    (1,327 `VALID`, 1,673 `INVALID`). The other project's own result format (`QPhaseResult.to_dict()`) passes
    unchanged; its diagnostics beside the fields read are left alone.
* **Read wherever it is, bounded, and held to its types (7 December 2026, the owner's word: "address these";
  Claude Fable 5.2).** The four points the repair above had left open, each closed for its class:
  * *A Hadamard edge is read, not refused.* The rule above became a reading: a Hadamard edge on a wire is an H
    gate at that point of the wire, wherever it is (before a phase, before an X, before a spider of a CX or a
    CZ, straight from an input to an output, last before the output). The H that `from_circuit` writes is the
    same rule. Against the first repair's code on 24,000 changed diagrams: 6,080 that were refused for a Hadamard
    edge are read, each to its own map; 3,536 that were read are read as the same gates in the same order;
    14,384 stay refused; none wrong, none ending in another error. With wire edges alone flipped at random:
    6,000 of 6,000 diagrams read and right, 18,651 Hadamard edges as 18,651 H gates; and on 600 circuits of up
    to 5 qubits and 40 gates, too large for the tensor judge, every extraction equals the meaning worked out
    from the circuit (9,964 edges flipped).
  * *A diagram has a size.* `MAX_ZX_SPIDERS = 30,000` spiders: two boundaries a qubit, one or two spiders a
    gate. It is checked where a diagram is made, where it grows, where it is built from a circuit (before one
    operation is read) and first thing where it is read, together with at most three edges at a spider. Why
    this number: at the limit each of the three calls takes at most 0.4 s (first call of a fresh process), which
    leaves room under the 0.75 s that counts as a finding here. Before, ten million gates or a diagram said to
    have a billion qubits gave no answer in 8 s, and 200,000 gates took 3.4 s.
  * *The state is held to its types, and a refusal is brief.* 64 hostile inputs, each in its own process. On the
    first repair's code 33 ended in an error that is not a refusal (`TypeError`, `AttributeError`, `ValueError`,
    `RuntimeError`), 4 gave no answer in 8 s, four refusals were 3 to 10 million characters long, and a circuit
    whose operations were a one-shot iterator **came out as the identity** (read once to check them, empty when
    the diagram was built). Now `validate` holds every field to the type `add_spider` and `add_edge` write
    before it compares it; the writing methods check what they are handed; `from_circuit` takes operations from
    a tuple or a list only and holds what it reads of a gate to its type; and a refusal names a value in at
    most 40 characters without asking the value to print itself. All 64: 62 refused by name, 2 read correctly,
    the slowest 0.3 s, the longest refusal 138 characters.
  * *The other project reads as strictly.* `psalmprax/non-neural-program-search`, commit `25b4d64` on its
    `stage`: one reader (`qphase_n.read_operation`) for its three modules. Of 17 loosely typed operations they
    had read 11, 11 and 8 as a gate, and its Z3 referee had called X on "qubit 1.9" equivalent to X on qubit 1;
    all 17 are refused. 20,000 well-formed operation lists read the same before and after; its CI passed (293
    tests).
* **Held by:** `tests/test_mmlm_zx_refusals.py` (122 tests; the tensor reading as judge, first held to `unitary`
  itself) and `tests/test_vqc_nnps_proposer_contract.py`. Of the 121 of the first file that can be run on older
  code, 72 fail on the first repair and 95 on the extractor as it was (the test of ten million gates is not
  run there: it holds the machine).
* **Not done:**
  * Three forms of spider that `from_circuit` does not write stay refused, though each has a reading in this
    tier's gates: an X spider with a phase other than a half turn (H, the phase, H), a phase on a spider of a CX
    or a CZ (the phase gates beside it), and two X spiders joined by a Hadamard edge (a CZ between Hadamards).
    Of 3,000 changed diagrams, 369 are refused for one of these, and 314 of those are unitary maps. They were
    the first author's limit, not part of this request.
  * The writing methods on a diagram whose containers were replaced (`adj = None`) raise Python's own errors;
    `validate` refuses such a diagram by name.
  * `Circuit` itself checks no types (`apedp_dyn/vqc/circuit.py`). `from_circuit` checks what it reads and
    hands the rest to the circuit's own validation.
* **Not claimed:** this is not general ZX synthesis, scalar calculus, graph-like reduction, ancilla-based extraction, a completeness theorem, or resource optimality. NNPS proof metadata does not override APEDP's own VALID / INVALID / UNRESOLVED verdict.
* **Who:** GPT-6, 6 December 2026, implementing the owner's request to work on the two stage branches. Test and CI results must be recorded with the implementation commit; this entry does not certify them before they run. The review and both repairs of 7 December: Claude Fable 5.2.
* **How to change it:** expanding the supported graph or gate language requires new exact translation/extraction rules and independent equivalence tests. Do not restore an identity fallback, silent operation skipping, or automatic promotion. Any default-route change still needs the owner's explicit decision. A new form the extractor reads (a new spider pattern) is added together with its case in `tests/test_mmlm_zx_refusals.py`, and the random check there must still find no extraction that differs from the diagram's own map. Do not give the adapter's caller a way to widen the referee's tolerance, and do not make its reading of a field more forgiving. To change `MAX_ZX_SPIDERS`: time `from_circuit`, `validate` and `extract_circuit` at the new limit, each as the first call of a fresh process, keep the slowest under 0.75 s, and change the test that names the number in the same commit. Whatever a refusal shows of a value goes through `_zx_shown`; a new field of the state is held to its type in `_validate_state` before anything compares it.

---

## D-17 Insufficient wider-domain evidence must abstain

* **Where:** `apedp_dyn/discovery_l2/adversarial_identifiability.py`, especially
  `certify_identifiability` and `IdentifiabilityCertificate`.
* **Root cause:** when fewer than `MIN_WIDE_ROWS` usable wider-domain samples were available,
  the experimental certifier returned `certified=True`. This turned a lack of evidence into
  an affirmative result, even though no extrapolation rival had been tested.
* **What changed (7 December 2026):** the certificate now has an explicit `status` field:
  `ABSTAINED_INSUFFICIENT_EVIDENCE`, `REFUTED_BY_CONSTRUCTIVE_RIVAL`, or
  `NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE`. Insufficient wider-domain support fails
  closed (`certified=False`). The legacy boolean remains for compatibility, but a true value
  means only that the enabled checks found no refuting rival within their finite tested scope;
  it is not a uniqueness theorem, a promotion decision, or independent validation.
* **Expected:** absent or inadequate extrapolation support can never be interpreted as a
  successful identifiability result. A constructive rival and an abstention remain distinguishable.
* **Observed:** targeted regression and full CI results are pending for this commit; no
  scientific-performance claim or route change is made here.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** do not map abstention back to a passing boolean. Any caller must inspect
  `status`; any change to the finite wider-domain support rule needs a separately reviewed
  design and tests. The certifier remains experimental and outside the default route until the
  owner decides otherwise.


## D-18 Quality-diversity selection is a proposer-side archive, not a referee

* **Where:** `apedp_dyn/proposers/quality_diversity.py` and
  `tests/test_quality_diversity_proposer.py`.
* **Root cause:** a flat candidate cap can let one structural family occupy most
  of the slots, even when other generated candidates have different forms. The
  repository's search-recall ledger also shows that increasing candidate recall
  does not necessarily increase final true-law reports; an archive must therefore
  remain separate from acceptance and must not be called a discovery engine.
* **What changed (7 December 2026):** an opt-in wrapper retains one development-fit
  elite per coarse structural niche (formula size, constants, variable reuse and
  function family), removes exact/canonical duplicates, and emits bounded
  proposals with provenance and an explicit `acceptance_authority=false` marker.
  Invalid or non-finite predictions are recorded and dropped. It does not change
  a searcher's generated candidate set, the default stage, the referee, any
  threshold, or any benchmark.
* **Expected:** within a bounded portfolio, useful structural alternatives are
  less likely to be crowded out by one repeated form. This is a testable design
  hypothesis, not a measured improvement.
* **Observed:** unit and CI results are pending for the introducing commit.
  No recall, accuracy, false-report, or superiority gain is claimed. The wrapper
  remains opt-in and experimental until a preregistered equal-compute comparison
  against the unwrapped portfolio and longer-search control passes on fresh,
  stratified tables and an independent trap generator.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** do not wire it into the default route or treat its
  development error as acceptance. A promotion study must freeze candidate
  budget, CPU budget, niche descriptors, and outcome metrics before drawing
  any tables; include wrong-report share and upper bound, exact-law retention,
  abstention, and cost. No search-recall holdout or previously scored Round 3
  data becomes fresh by rerunning it.


## D-19 S5/S8 are composed as optional proposals, not a new route

* **Where:** `apedp_dyn/proposers/quality_diversity_stage.py` and
  `tests/test_quality_diversity_stage.py`.
* **Root cause:** S5/S8 found candidate structures not always found by the
  existing search, but neither search on its own became safe to report. S8's
  Round 3 candidate recall rose from 37 to 54 of 300, while true-law reports at
  the final choosing step did not rise. The search-recall ledger also shows that
  S5 alone failed its own learnable-miss criterion. Running S5/S8 alone or
  promoting its shortest candidate would therefore repeat the same failure.
* **What changed (7 December 2026):** `ValueOnceSearchProposer` adapts S5 or
  S8 to the common proposal contract. `quality_diversity_search_stage` composes
  that proposer beside the measured baseline search stage, then applies the
  opt-in quality-diversity archive and existing fit guard. It does not change
  `default_route`, the main search's confirmation, the referee, thresholds,
  or the sealed-data process. The candidate engines only propose; the main
  route still adjudicates.
* **Expected:** complementary candidates may be presented together while
  reducing one-family crowding. The extra S5/S8 CPU and the archive's effect
  on final reporting remain unmeasured on fresh tables.
* **Observed:** adapter and composition unit tests and full CI results are
  pending for this commit. No scientific gain is claimed. This entry point
  remains opt-in; its candidate cap and archive cap are engineering limits,
  not acceptance thresholds.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** do not wire this stage into `default_route` without
  the owner's explicit decision. Before a study, freeze the exact CPU budget
  (including S5/S8), candidate cap, archive cap, and baseline arm. Compare
  against both the existing search at equal CPU and the same portfolio without
  the archive, on new stratified curriculum laws and an independent trap
  generator; measure search recall and final reports separately.


## D-21 OOV operator grammar is an explicit, separately labelled search arm

* **Where:** `apedp_dyn/proposers/quality_diversity_stage.py` and
  `tests/test_quality_diversity_stage.py`.
* **Root cause:** the wrong-report ledger's `tanh` subset showed a large
  increase in wrong reports when laws fell outside the search-in-force
  vocabulary. The S5 implementation already contains an extended function
  set, but the composed adapter defaulted only to the fair in-force set and
  did not expose a named, provenance-carrying OOV arm.
* **What changed (7 December 2026):** `ValueOnceSearchProposer` now exposes
  `vocabulary="fair"` and `vocabulary="extended"`. Fair remains the default
  and uses `IN_FORCE_FUNCTIONS`; extended adds the search module's existing
  `tanh` candidate family. Custom functions are labelled `custom`, checked
  against the known supported set, and recorded in both `last_run` and each
  proposal's metadata. The composed opt-in stage reports its vocabulary in
  the stage label. It remains a proposal source only.
* **Expected:** OOV operator recovery can be measured explicitly without
  contaminating the fair comparison arm or hiding which grammar generated
  each candidate.
* **Observed:** focused tests cover the fair/extended split, provenance,
  unsupported operators, and stage labelling. Full CI is pending; no claim
  that OOV false reports have been reduced is made.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** do not call the extended arm a fair comparison. Freeze
  operator sets, budgets and all scoring rules before evaluating it on
  previously unseen OOV families and an independent trap generator.


## D-22 Wire bounded identifiability evidence into an opt-in fail-closed proposal guard

* **Where:** `apedp_dyn/proposers/identifiability_guard.py` and
  `tests/test_identifiability_guard.py`.
* **Root cause:** the adversarial identifiability certifier existed as a
  development module but had no common proposer adapter. A discovery portfolio
  could therefore not consume its constructive-rival and insufficient-evidence
  outcomes without custom glue.
* **What changed (7 December 2026):** `IdentifiabilityGuardProposer` wraps a
  proposer, supplies the observed development table and other generated formulas
  as rival candidates, and only forwards a proposal when the certifier reports
  `NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE`, `certified=True`, and at
  least one completed rival comparison. Constructive refutations and all
  abstentions are withheld separately. Unexpected certifier exceptions also
  fail closed and are recorded. The forwarded proposal carries the bounded
  certificate, tested-rival count, explicit finite-scope wording, and
  `acceptance_authority=false`. The convenience stage composes it after the
  optional S5/S8 + quality-diversity stage. The default route, thresholds,
  confirmation path, referee, and promotion gates are unchanged.
* **Expected:** known counterexamples and missing tests are removed from the
  proposal stream rather than silently treated as a pass. This adds a
  computable evidence handoff, not proof of correctness.
* **Observed:** five focused tests cover scoped pass-through, rival rejection,
  insufficient-evidence abstention, exception fail-closed behaviour, frame
  validation, peer caps, and opt-in composition. Full CI is pending; no fresh
  discovery-performance improvement is claimed.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** do not weaken the required status or the
  `rivals_tested >= 1` condition to increase coverage. Keep the guard opt-in.
  Compare guard-on and guard-off with equal total CPU, candidate caps, blind
  stratified tables, and an independent trap generator before using it in a
  mainline discovery route. Any accepted formula still requires the separate
  confirmation and referee stages.


## D-23 The operator bank learns only from laws the referee passed, on its own evidence, through out-of-sample transfer

* **Where:** `apedp_dyn/proposers/operator_bank.py`: `OperatorBank.admit`, `ADMISSION_STAGE`
  (`PromotionStage.STAGE_4_OUT_OF_SAMPLE_TRANSFER`) and `_checked` (the bank's file). Pinned by
  `tests/test_operator_bank.py`.
* **Root cause:** the bank keeps the differential equation of each law it is given and proposes that law's family
  again, in one pass, on every later table whose rows satisfy the equation. A memory that took whatever the route
  reported would feed the route its own wrong laws back, table after table, with the look of a law found twice; the
  route in force already reports wrong laws above its limit (`docs/WRONG_REPORTS_LEDGER.md`). Nothing has gone wrong
  yet: the gate was built with the bank, before any use.
* **What was done and why (9 December 2026):** `admit` takes the candidate's own `PromotionTracker` and refuses it
  unless the candidate reached `ADMISSION_STAGE`, is not halted, and passed every stage through it on evidence the
  referee derived (`is_evidence_backed`), not on numbers a caller typed in; a tracker whose flags disagree with its
  records is refused by the same call. The banked law keeps the candidate's id. The formula is read with
  `safety.safe_parse_expr`, the input's name must be a plain name, and a law whose rows (without noise, over its
  domain) give no exact short linear equation is refused, so the bank holds equations, not guesses. The bank
  proposes a family only on rows that are not mostly noise and only when the refitted solution fits them within the
  noise. What it proposes goes to confirmation like any proposal; it decides nothing (AGENTS.md 1.1). Not in force:
  nothing calls it but its tests. **First built** on a bare `StageVerificationRecord`, which named no candidate and
  did not tell derived evidence from typed-in numbers; the red team before the first push (same day) replaced it
  with the tracker.
* **Expected:** the bank can grow only from laws that held, by the referee's own computation, on rows they were not
  fitted on.
* **Observed:** the tests (14): a tracker below the stage, on reported numbers, halted, or with a flag set from
  outside, a bare record and a dict are refused; a logistic law, a formula that is not one, a second input, a name
  that is not plain, three bad domains, a formula NumPy cannot evaluate and `zoo` cannot be banked; a banked `2*exp(-0.5*t) + 1` is recognised on rows of
  `7*exp(-0.5*t) - 3` with the new constants refitted, and the bank is read back after a restart; a sine plus a
  square is not matched; a file of the wrong shape is refused. Red team before the push: 520 random formulas (huge
  numbers, constants, functions four deep) and six malformed calls each ended in an admission or a refusal, none in
  an error, the slowest admission in 3.7 s (admission runs the proposer once). Nothing measured on a route.
* **Who:** Claude Opus 5.5, 9 December 2026.
* **How to change it:** do not lower `ADMISSION_STAGE`, accept reported metrics, or take a proposer's own word to
  grow the bank faster. The tracker is a plain dataclass and can be forged by a caller, and only the caller ties the
  formula to the candidate: the gate is a contract, not a seal. The repair for that is a record the referee signs
  and binds to the formula, not a looser check. The bank's file is checked for shape, not re-verified, so it is as
  trustworthy as its folder. A law the referee later withdraws should leave the bank too (not built: there is no
  withdrawal record to read yet).
## D-23 Search-trace completeness follows actual stage failure paths

* **Where:** `apedp_dyn/discovery_l2/main_search.py`,
  `apedp_dyn/discovery_l2/search_trace.py`,
  `tests/test_search_trace.py`, and `tests/test_main_search.py`.
* **Root cause:** the first P0-B stage auditor reconciled first-pass, first-pass-fit,
  and proposer events, but the search implementation also emits failures from
  exact-confirmation measurement, contrast confirmation, and experiment-ledger
  recording. Treating a known failure as an unknown stage made a truthful
  interrupted trace structurally invalid; not pairing its start and terminal
  events could also hide an incomplete stage.
* **What changed (7 December 2026):** the auditor now has explicit contracts for
  first pass, first-pass fit, proposer, and experiment-ledger stages. Exact
  measurement and contrast exceptions are checked against their own confirmation
  start/completion events. Proposer failure records must pair with exactly one
  later proposer-stage failure of the same identity and exception type. First-pass
  fitting failures also close the first-pass candidate lifecycle. A started stage
  without a terminal record leaves the trace `VALID_INCOMPLETE`; unknown,
  duplicated, out-of-order, or unpaired stage events remain `INVALID`.
* **Expected:** every failure path actually emitted by the instrumented search is
  auditable without falsely labelling an interrupted run complete or invalidating
  a known failure event. No proposer, referee, grammar, threshold or default
  route behavior is promoted by this change.
* **Observed:** focused regressions now cover normal and unresolved stage closure,
  paired and unpaired proposer failures, first-pass fit failure, exact-measurement
  failure, contrast failure, experiment-ledger failure, and trace/no-trace
  measurement-phase parity. GitHub Actions for the latest branch head must pass
  before these tests are called validated. No test result or discovery gain is
  claimed while checks remain queued.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** when a new stage can fail, add its start, exactly one
  success/failure terminal event, an auditor rule, and a regression in the same
  change. Do not let an exception create a complete trace. Do not classify a
  known stage as an unknown stage merely to avoid writing its lifecycle test.
  Preserve the baseline's separate exact and contrast measurement phases:
  per-phase deduplication is allowed, but do not add a per-run shared target
  cache as a tracing convenience. A different measurement protocol requires
  a separately reviewed, explicitly specified change.


## Proposed, not built

### P-1 Give the repository's own improvement loops a record like this one

* **Why:** two loops showed no gain. The recursion (improve the finder, then improve how it is improved) was no
  better than its starting searcher over three generations. A coding model rewriting the search's candidate generator
  was no better than its starting version on 60 later laws. Each improver saw scores, not a record of why earlier
  changes failed. Self-Improvement Memory reports that such a record is what lets improvement carry on.
* **Test, if the owner wants it:** a frozen plan comparing each loop with and without a structured record. The record
  holds the change, its reason, the expected and observed effect, and the model. Development laws only, with the
  number of language-model calls stated and capped before the run.
* **Prediction before any data:** a small gain at most on curriculum laws, since neither loop's failure was shown to
  come from repeating failed changes. Proposed by Claude Opus 5.5, 1 December 2026. Not built: it waits for the
  owner's word.

## 2026-12-13 — Development evidence and experimental confirmation

GPT-6 (Codex) found that an earlier acquisition could affect a later investigation and a planned experiment could carry another location's predictions. The controller now records only current observations, predictions and residuals for review. Each proposed order uses predictions at its own coordinate.

The experimental lab records predictions before measurement. Comparing the filled record directly with the empty plan rejected valid results. Confirmation now reconstructs the plan and replays the comparison before reserving a fresh slice. Exact and noisy examples should reproduce their winners. Both did in local synthetic checks. Changed results must stop before measurement, and failed measurements must consume the slice across restarts. Keep these cases in tests/test_lab_workflow.py when changing replay. The experimental evidence route remains opt-in.

## D-24 A discriminating-design proposer must not be its own scientific referee

* **Where:** apedp_dyn/experiments/discriminating_design.py and tests/test_discriminating_design.py.
* **Root cause:** Existing experiment-design components are domain-specific or use posterior predictive variance as an information-gain proxy. A general cross-domain engine needs an explicit measure of how much a proposed observation is expected to reduce uncertainty over competing hypotheses, while preserving the proposer/referee separation required by APEDP.
* **Change (7 December 2026):** Added deterministic Gauss-Hermite evaluation of Gaussian-mixture mutual information for H competing hypotheses and A candidate experiments. The result includes expected information gain in nats, cost-normalised utility, feasibility filtering, geometric diversity, a diagnostic pair-separation statistic, and explicit abstention when no candidate exceeds the configured minimum. A separate Bayesian update consumes an actual scalar observation. The module receives predictive summaries from domain adapters; it does not fit models, inspect holdouts, declare a hypothesis true, or change any discovery route.
* **Expected:** Physics, chemistry, biology, materials, QEC and other domain adapters can share one experiment-selection calculation while retaining their own predictive models and independent validators. This is a general mathematical utility, not evidence that the full cross-domain discovery system is effective.
* **Observed:** Focused unit tests are added for three-way discrimination, identical-hypothesis abstention, Bayesian updating, cost/feasibility/diversity handling, deterministic ranking and invalid inputs. Remote CI has not yet run at the time of this entry; no performance gain is claimed.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** Preserve the distinction between predictive uncertainty and observation noise. Keep experiment selection separate from hypothesis adjudication. Any later benchmark must be frozen before its first run and independently reviewed under AGENTS.md §1.6; any route integration remains opt-in pending the owner's explicit decision.


## D-25 Discrete outcomes require an exact categorical likelihood path and domain adapters remain proposal-only

* **Where:** apedp_dyn/experiments/categorical_design.py, apedp_dyn/ode/active_design_eig.py and their focused tests.
* **Root cause:** A Gaussian observation model is not appropriate for every scientific outcome. Reaction classifications, assay outcomes, event detections and quantum measurement results can be naturally finite-valued. Reusing the Gaussian approximation for those cases would obscure the actual likelihood.
* **Change (7 December 2026):** Added exact finite-outcome mutual information over supplied P(outcome | hypothesis, experiment) tables, cost-aware ranking, feasibility masks, geometric diversity, total-variation diagnostics and a separate categorical Bayesian update. Added an ODE adapter that evaluates supplied rival right-hand sides at candidate states and passes their predictions to the shared Gaussian proposer. Neither component adjudicates, reads confirmation holdouts, or changes a default route.
* **Expected:** Domain adapters can use a likelihood calculation appropriate to their observation type while sharing a common proposal/referee boundary. This broadens the software interfaces; it does not establish cross-domain discovery performance.
* **Observed:** Focused tests cover three-hypothesis separation, identical-prediction abstention, categorical posterior updating, cost/feasibility/diversity, ODE prediction adaptation and malformed-input refusal. Remote CI is pending; no performance gain is claimed.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** Keep Gaussian and categorical likelihood assumptions explicit. Do not discretise continuous data without a domain-justified outcome model. Any integration into an in-force route requires a separately reviewed frozen experiment and the owner's explicit decision.


## D-26 Non-finite information and posterior calculations must fail closed

* **Where:** apedp_dyn/experiments/discriminating_design.py and tests/test_discriminating_design.py.
* **Root cause:** Finite inputs can still overflow intermediate Gaussian residuals, mixture variances or pair-separation calculations. A non-finite result must not be serialised as a plausible EIG score or posterior.
* **Change (7 December 2026):** The Gaussian EIG, predictive mixture variance, pair-separation diagnostic and posterior log-evidence paths now reject non-finite results with explicit errors. The experiment package description now covers both design methods and controlled experiment sweeps.
* **Expected:** Extreme or poorly scaled numeric inputs become visible failures rather than silently propagating NaN or infinity into a downstream proposal record.
* **Observed:** Added a regression test for an observation whose Gaussian log-likelihoods overflow. Remote CI is pending; no claim of broad numerical certification is made.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** Preserve fail-closed behaviour. If support for a new likelihood or wider numeric range is needed, add scale-aware tests and define an explicit numerical domain instead of suppressing non-finite values.


## D-27 Sequential experiment sessions must update only from actual observations and enforce budgets

* **Where:** apedp_dyn/experiments/sequential_session.py and tests/test_sequential_discriminating_design.py.
* **Root cause:** A one-shot experiment selector is not a closed-loop scientific process. Repeated calls without session state can accidentally reuse an action, propose again before the previous measurement is observed, exceed a declared experiment budget, or update model weights from a simulated/guessed value.
* **Change (7 December 2026):** Added Gaussian and categorical sequential sessions. Each session proposes one action, requires that action to be observed before another proposal, updates model probabilities only from the caller-supplied actual observation, consumes the action only after a valid posterior update, and enforces optional observation-count and total relative-cost budgets. Invalid or impossible observations leave the pending action and posterior unchanged. The event history is immutable to callers but in-memory only; the existing full-lineage ledger remains the durable provenance mechanism.
* **Expected:** Domain-specific systems can run sequential experiment loops without bypassing the proposer/referee boundary or silently exceeding a declared resource budget. The session assumes fixed predictive distributions during the session; parameter-learning adapters must rebuild it after updating model predictions.
* **Observed:** Focused tests cover Gaussian and categorical updates, pending-action enforcement, consumption, cost and count budgets, impossible observations and fail-closed state invariance. Remote CI is pending; no scientific performance gain is claimed.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** Preserve the rule that an action is consumed only after a valid actual observation. Keep budgets explicit. Do not treat in-memory event records as a replacement for FullLineageExperimentLedger, and do not integrate sessions into an in-force route without a separately reviewed frozen experiment.


## D-28 Joint batch design must score joint outcomes, not add single-test scores

* **Where:** apedp_dyn/experiments/categorical_batch_design.py and tests/test_categorical_batch_discriminating_design.py.
* **Root cause:** Greedy per-experiment expected information gain does not evaluate the joint outcome of a batch. It can select redundant measurements and miss complementary combinations; summing marginal EIG values would double-count shared information.
* **Change (7 December 2026):** Added exact finite-categorical joint-batch enumeration and log-space posterior updating after a batch is observed. Batch likelihoods are formed as products of per-experiment likelihoods, so the API explicitly assumes conditional independence given each hypothesis. Candidate-combination and joint-outcome limits fail closed instead of silently truncating search. Cost, feasibility and pairwise geometric separation are enforced. No default route, threshold, referee or confirmation path is changed.
* **Expected:** On finite categorical tasks satisfying the stated likelihood assumption, joint EIG should distinguish complementary batches from redundant ones and posterior updates should remain stable for small likelihoods. This is a mathematical/software property, not evidence of improved discovery in a real scientific domain.
* **Observed:** Focused tests cover complementarity versus redundancy, a four-hypothesis joint update, abstention, budgets, feasibility, geometric separation, impossible observations and fail-closed search caps. Hosted CI must still execute the new commit; no scientific performance gain is claimed.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** Preserve the conditional-independence caveat and the hard caps. For correlated observations, add an explicit full joint-likelihood interface with its own validation; do not silently reuse the product model. Keep the module experimental and proposal-only until a separately reviewed benchmark justifies more.


## D-29 QEC proposer comparisons must consume the frozen exact-score budget without result-conditioned tests

* **Where:** `constructive_qec/src/constructive_qec/search.py`, `benchmarks/qec_duel/task_v1.json`, `scripts/run_qec_duel.py`, and `tests/test_qec_duel.py`.
* **Root cause:** The independent QEC search could exhaust its reachable pair-swap frontier before consuming the declared 128 exact-score evaluations (122 were observed on the PR #84 CI run). The associated test also required the challenger to outperform the baseline on fixed development and held-out examples. That made CI success depend on a desired scientific outcome rather than on correctness and protocol compliance.
* **Change (7 December 2026):** The search now uses a task-recorded random seed and deterministic random restarts when the pair-swap frontier cannot fill the next batch. It scores unique layouts within each orientation, asserts that the total exact-score count equals the frozen budget, and records the number of restart proposals separately. CI now checks exact budget consumption, determinism, independent CSS validity and declared code parameters; it does not assert which engine wins. Comparative performance remains an observed benchmark result in the runner output.
* **Expected:** The engine consumes the full declared budget reproducibly; failed or inferior search results remain measurable rather than turning a benchmark into a test that presupposes a winner.
* **Observed:** Initial PR #84 CI failed with 122 rather than 128 exact candidate evaluations. The correction is pending a fresh remote CI run. No comparative performance gain is claimed by this change.
* **Who:** GPT-6, 7 December 2026.
* **How to change it:** Keep candidate-evaluation budget and proxy/proposal counts distinct. Do not remove the exact-score budget assertion or reintroduce a CI assertion that one proposer must beat another. Any change to the protocol's search space, budget, seed or scoring rules requires an explicitly versioned task and a new experimental record.


## D-30 Search-miss attribution must not infer pre-generation causes from absence

* **Where:** apedp_dyn/discovery_l2/miss_attribution.py and tests/test_miss_attribution.py.
* **Root cause:** A missing true candidate is not enough to distinguish a grammar gap, a representation that was never constructed, or a candidate that was not generated within the available budget. Treating every absence as a search-budget failure would turn a missing observation into an unsupported causal claim.
* **Change (8 December 2026):** Added an audit-only evaluator-side classifier. It consumes schema-v4 search events plus source-candidate IDs matched by the evaluator after proposer execution. It attributes only explicit parse/mapping, fit, deduplication, candidate-pool, final-selection and equivalence-class events. It reports a selected known-law candidate as RECOVERED; it leaves unsupported causes UNKNOWN.
* **Expected:** A historical autopsy can separate observed lifecycle failures from hypotheses about what happened before a candidate entered the trace. Ground-truth labels remain evaluator-side and are never passed to a proposer.
* **Observed:** Focused synthetic trace tests cover supported categories, recovery and invalid traces. These tests are code regressions, not a historical benchmark result; hosted CI and a separate reviewed batch autopsy are still required.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Add a pre-generation cause only when the exact grammar/representation/generator coverage is recorded against the code used in the run and independently checked. Never infer it solely because a matching candidate is absent.


## D-31 An unmapped parsed proposal is a terminal candidate lifecycle event

* **Where:** apedp_dyn/discovery_l2/search_trace.py and tests/test_miss_attribution.py.
* **Root cause:** A proposal can parse successfully but reference a symbol outside the declared inputs. The search records candidate_parse_succeeded_but_unmapped and skips the candidate; the trace auditor did not count that event as a terminal lifecycle disposition, leaving an otherwise closed trace incomplete.
* **Change (8 December 2026):** Added candidate_parse_succeeded_but_unmapped to the auditor's candidate terminal-event contract and made the focused evaluator-attribution regression require a VALID_COMPLETE trace for this path.
* **Expected:** A known, deliberately excluded unmapped proposal is auditable as a completed candidate lifecycle without being confused with an interrupted search.
* **Observed:** Covered by the focused miss-attribution test. Hosted CI must still pass before the repair is considered validated.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Any new candidate terminal event emitted by main_search must be added to the auditor contract and exercised in a trace test in the same change.


## D-32 Historical replay proposers must not retain evaluator labels

* **Where:** scripts/replay_historical_candidate_pool.py and tests/test_historical_candidate_pool_replay.py.
* **Root cause:** The historical replay proposer received dictionaries that included the benchmark evaluator's counted label, even though its proposal method did not read that field. Keeping truth labels inside the proposer object weakens the separation guarantee and makes future accidental leakage easier.
* **Change (8 December 2026):** The proposer now copies only formula and source metadata. After the search returns, an evaluator-only helper maps the separate historical labels to proposer/source candidate identities and passes those identities to the miss-attribution diagnostic. The focused MOSAIC-X workflow now runs the attribution tests as well.
* **Expected:** Historical truth labels stay outside the proposer object and are used only after search to identify which source candidates represented the known law.
* **Observed:** Unit tests cover sanitization and identity mapping. The one-case smoke replay remains a downstream candidate-pool replay, not a batch search autopsy or blind benchmark; hosted CI is pending.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Keep evaluator outcomes in a separate record. Do not pass labels, truth formulas or correctness flags into a proposer constructor, configuration, metadata or callback.


## D-33 Systematic replay cohort is a diagnostic sample, not a historical-generation reproduction

* **Where:** scripts/run_historical_candidate_pool_batch.py and scripts/replay_historical_candidate_pool.py.
* **Root cause:** A single historical candidate-pool replay verifies only one downstream path. It cannot characterize all recorded readings, and replaying saved candidates does not reproduce the original candidate generator.
* **Change (8 December 2026):** Added deterministic midpoint-spaced sampling over the 600 round-2 drawn2 readings, repeatable sharding, per-case trace/report files, aggregate candidate-label/route/attribution counts, and a source-record digest. The historical replay now caches the pinned curriculum regeneration and accepts an already-loaded record to avoid reparsing the 4.6 MB source for every case.
* **Expected:** A reproducible development screening cohort that can be expanded to all readings or partitioned across runners. Historical evaluator labels are read only after each proposer execution and do not enter proposer objects.
* **Observed:** Sampling and shard partition tests are added. The eight-reading workflow cohort is pending hosted CI; no batch result is claimed until it runs and every trace is valid/complete. This remains a downstream candidate-pool replay, not a reproduction of historical generation or blind validation.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Preserve the selected case indices, record digest, source revision, trace artifacts and explicit scope. A different sample design or full-population run must be separately recorded rather than silently replacing this cohort.


## D-34 Score the replayed final law only after the route returns

* **Where:** scripts/replay_historical_candidate_pool.py and scripts/run_historical_candidate_pool_batch.py.
* **Root cause:** A trace and candidate attribution report alone did not state whether the route's final output was the exact law, accurate beyond the table, wrong, unscored, or a refusal. A raw formula in JSON is not a measured outcome.
* **Change (8 December 2026):** The replay now calls the repository's existing run_no_switch_blind.counted evaluator after discover_law returns. The counting function uses the development problem's evaluator rows and wider-domain check; those rows and truth labels are not passed to the proposer or search route. The batch report aggregates historical candidate recall, attribution categories, current final-law labels, and refusals separately.
* **Expected:** A per-case and cohort summary with candidate recall, form recovery, accurate-but-not-law, wrong, unscored, and refusal outcomes using the existing owner counting.
* **Observed:** The code path and aggregation are implemented. The eight-reading run remains pending hosted CI; no measured outcome is claimed before artifacts are produced and reviewed.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Preserve the evaluator boundary. Any new scoring rule requires separate approval and a pinned scoring implementation; do not make a proposer or referee consume the post-search evaluator labels.


## D-35 Batch replay aggregation has an independently tested reporting contract

* **Where:** tests/test_historical_candidate_pool_replay.py and scripts/run_historical_candidate_pool_batch.py.
* **Root cause:** Deterministic sample selection alone does not test the per-case output and aggregate outcome accounting. A batch could select the right readings yet silently omit, miscount or overwrite the result categories needed for review.
* **Change (8 December 2026):** Added a controlled replay-stub test that exercises the batch runner's record digest, per-case trace/report files, historical candidate label aggregation, trace status, attribution categories, current final-law categories, refusals and completion count. Added a refusal test for records not marked development-only.
* **Expected:** The batch reporting contract is tested without executing a full symbolic search inside the unit suite.
* **Observed:** Regression tests are committed; the hosted MOSAIC-X workflow remains the runtime verification gate.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Keep test stubs restricted to reporting mechanics. Scientific outcome claims still require actual batch replay artifacts and independent review.


## D-36 Preserve historical candidate labels for failed replay cases in the batch denominator

* **Where:** scripts/run_historical_candidate_pool_batch.py and tests/test_historical_candidate_pool_replay.py.
* **Root cause:** The batch summary originally aggregated historical route and candidate labels only for successfully replayed cases. A replay error could silently remove a selected reading from the candidate-pool recall denominator, making the cohort appear better than the full selected sample.
* **Change (8 December 2026):** The batch coordinator now reads each selected reading's historical evaluator labels into a coordinator-only record before replay, never into the proposer. It preserves those labels for both successful and failed cases, and reports processed, successfully replayed and failed counts separately. Candidate-pool recall is measured against all selected readings, while current-route outcome labels remain limited to successful replays.
* **Expected:** Failed replay cases remain visible in historical candidate-pool accounting and cannot inflate recall by disappearing from the denominator.
* **Observed:** A controlled regression now injects a replay failure and checks that historical labels remain counted, current outcomes exclude the failed replay, and success/failure/trace metrics remain separate. Hosted CI is still the execution gate.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Keep cohort denominators tied to all selected readings. Never condition historical candidate recall on successful downstream replay.


## D-37 Exact-fit equivalence must also block a unique-recovery attribution

* **Where:** apedp_dyn/discovery_l2/miss_attribution.py and tests/test_miss_attribution.py.
* **Root cause:** The exact-confirmation path can select one representative with outcome selected_exact while recording another equally exact candidate as equivalent_exact. The previous miss classifier recognized the equivalent member but could incorrectly mark the selected representative as uniquely recovered because exact-confirmation equivalence is represented by search_completed.action, not contrast_completed.verdict.
* **Change (8 December 2026):** The classifier now checks the terminal search action. When the run ends in equivalent_class, selected_exact and survivor_after_contrast are classified as OBSERVATIONALLY_NON_IDENTIFIABLE, as are the equivalent members.
* **Expected:** Neither exact-confirmation nor contrast-confirmation equivalence can be reported as a unique recovery.
* **Observed:** Added exact-confirmation regression cases for selected representative and genuinely unique exact selection. The hosted CI remains the runtime gate.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Treat the run-level verdict and candidate-level dispositions together. A selected canonical representative does not establish a unique mathematical explanation when the terminal verdict is an equivalence class.


## D-38 Empty historical candidate pools are valid evidence, not replay exceptions

* **Where:** scripts/replay_historical_candidate_pool.py, scripts/run_historical_candidate_pool_batch.py and tests/test_historical_candidate_pool_replay.py.
* **Root cause:** A selected development reading with an empty recorded candidate list was rejected before the current route could be run. This would turn an observed historical no-candidate result into a batch error and risk excluding the reading from the candidate-pool denominator.
* **Change (8 December 2026):** The replay accepts an empty candidate list and supplies a proposer that returns zero proposals. The route still runs with its ordinary first-pass candidate, and the post-search evaluator scores the final result. The batch summary counts empty historical candidate pools explicitly. Missing source-candidate attribution remains UNKNOWN; no pre-generation cause is inferred.
* **Expected:** Empty, non-empty and failed historical pools are all represented in the same fixed cohort. The current route can be assessed without pretending the original search generated a candidate.
* **Observed:** Added a zero-proposal proposer test and changed the batch aggregation test to include one empty candidate pool while keeping its reading in the recall denominator.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Preserve zero-candidate observations as a first-class historical outcome. Do not silently drop them or assign a cause unsupported by trace data.


## D-39 Expose reproducible full-population replay through manual workflow inputs

* **Where:** .github/workflows/mosaic-x-smoke.yml and scripts/run_historical_candidate_pool_batch.py.
* **Root cause:** Routine pull-request regression needs a bounded sample, but the repository also needs an explicit path for a complete 600-reading development autopsy. Hard-coding the eight-reading smoke sample made the larger run less discoverable and required workflow edits to expand it.
* **Change (8 December 2026):** Added manual workflow inputs for sample_size, shard and shards, preserving the eight-reading pull-request default. Increased the focused job timeout to 120 minutes so larger shards can run without changing the source or sample design.
* **Expected:** The complete round-2 development population can be processed using sample_size=600 and non-overlapping shard indices, with source digest, fixed sample ordering and per-case evidence retained.
* **Observed:** Workflow and CLI are wired; actual workflow execution remains pending because current GitHub Actions jobs have not left queued state.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Keep pull-request smoke runs small. Full-population work must use explicit sample/shard inputs, the same source revision, and all shard artifacts must be reviewed together.


## D-40 Post-search evaluator matching includes the built-in first-pass source

* **Where:** scripts/replay_historical_candidate_pool.py and tests/test_historical_candidate_pool_replay.py.
* **Root cause:** Historical truth IDs were initially derived only from the saved candidate-pool proposer. The refined route also generates a built-in first-pass candidate, which can independently recover the known law. Omitting that source could make evaluator-side attribution report UNKNOWN or a miss despite a true first-pass candidate entering the search.
* **Change (8 December 2026):** Added a post-search evaluator pass over every candidate_received trace event. It scores the formula using the repository's existing counted evaluator only after discover_law returns, then adds proposer-qualified (proposer_id, source_candidate_id) identities for exact-law proposals. Historical saved-label matches and trace-scored matches are reported separately and combined for miss attribution.
* **Expected:** Candidate lifecycle attribution covers the built-in first-pass candidate and external proposers without leaking evaluator labels into the search.
* **Observed:** Added a test showing that a first-pass exact-law source is matched, an accurate-but-not-law source is not, and an evaluator exception is ignored rather than interpreted as a match. Hosted CI/runtime test evidence is still pending.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Keep all evaluator matching after route completion. Preserve proposer-qualified identities and do not infer a cause when a trace or evaluator fails.


## D-41 Historical replay candidate archives need bounded provenance fingerprints

* **Where:** `apedp_dyn/discovery_l2/main_search.py` (`_proposer_component_manifest`), `scripts/replay_historical_candidate_pool.py`, and `tests/test_historical_candidate_pool_replay.py`.
* **Root cause:** A historical replay proposer stores its immutable input archive in `_candidates`. The trace manifest treated that state as unknown, so a structurally valid run with completed candidate lifecycle events was marked `VALID_INCOMPLETE` and refused by the replay exit gate. The archive is genuine search input and cannot simply be ignored.
* **Change (8 December 2026):** The manifest now accepts only bounded JSON-safe candidate archives, records their item count and canonical SHA-256 digest, and does not duplicate formulas or evaluator labels in proposer configuration. Emitted candidate formulas remain in their normal candidate lifecycle events. An unsupported, malformed or oversized archive still marks provenance incomplete. Added tests for archive identity, formula non-duplication and a complete traced historical-proposer run. Also corrected the stale regression that expected exact and contrast phases to share target reads; the phases are independently measured.
* **Expected:** The historical replay trace becomes `VALID_COMPLETE` only when the archive and every other lifecycle/provenance requirement are accounted for. A changed archive changes its digest. Exact and contrast measurement phases remain independent.
* **Observed:** Source and tests are committed; hosted validation is pending. The canonical-spec trustee-manifest warning is separate and remains unresolved; no canonical spec hash or trustee signature was changed.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Preserve the archive count/digest and bounds. Do not mark an unknown state complete merely by adding its field name to an allowlist, and do not weaken the trace completeness or governance checks.


## D-42 Trace auditing distinguishes measurement operations from unique row identities

* **Where:** apedp_dyn/discovery_l2/search_trace.py, apedp_dyn/discovery_l2/main_search.py, docs/search-trace-v4.md, and tests/test_search_trace.py.
* **Root cause:** Exact-fit and contrast confirmation intentionally read independently. The auditor nevertheless rejected any contrast-phase row whose index had appeared in exact confirmation. That contradicted the documented and measured phase contract and would turn correctly restored cross-phase reads into an invalid trace.
* **Change (8 December 2026):** The auditor now rejects duplicate row requests within exact confirmation and within the contrast design, but permits the same pool index to be read once in each independent phase. It reports per-phase read counts and total row-read operations separately from the union of unique row indices, and reconciles search_completed.rows_read to the phase-read sum when present. Added a positive trace regression for a row read once in each phase.
* **Expected:** A legitimate independent-phase replay remains VALID_COMPLETE; repeated reads are counted as operations, while unique-row coverage is not inflated. Repeated reads within one phase remain invalid.
* **Observed:** Code, documentation and regression are committed; hosted validation is pending.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Preserve the boundary between per-phase duplicate detection and cross-phase overlap. Never substitute unique row count for actual read operations or weaken the measurement design's own duplicate checks.


## D-43 Bound CI execution to the current branch/PR revision

* **Where:** .github/workflows/test.yml, .github/workflows/workflow-lint.yml, .github/workflows/qec-duel.yml, .github/workflows/codeql.yml, and .github/workflows/mosaic-x-smoke.yml.
* **Root cause:** Each branch push and pull-request update created another independent workflow run. During the consolidated PR's rapid commit sequence, the branch accumulated a large queue of checks for obsolete revisions, delaying validation of the current head. At the time of this change, the current PR head had 44 queued check runs and the branch query reported 284 queued workflow runs.
* **Change (8 December 2026):** Added workflow-level concurrency groups keyed by workflow, event type and ref, with `cancel-in-progress: true`, so a newer revision supersedes older checks for the same branch or pull request. The MOSAIC-X workflow additionally keys manual dispatches by shard and shard-count inputs, preserving independent manually launched shards. Triggers, test commands, budgets, scientific acceptance rules and adjudication behaviour are unchanged.
* **Expected:** Only the newest revision for each workflow/event/ref consumes ongoing CI capacity, while distinct manual MOSAIC-X shards remain independently executable.
* **Observed:** The workflow change is committed; exact-head checks were queued at inspection time. Actionlint and the hosted APEDP/MOSAIC-X/QEC checks remain the verification gate. This change is not yet recorded as CI-validated.
* **Who:** GPT-6, 8 December 2026.
* **Corrected (14 December 2026, the owner's decision):** a newer push no longer cancels a run on `stage` or `master`. Every workflow that cancelled superseded runs now sets `cancel-in-progress: ${{ github.ref != 'refs/heads/stage' && github.ref != 'refs/heads/master' }}`: the five above, and `docker-build-check.yml`, `nnps-qphase-adapter.yml` and `sparrow-fig12-drift.yml`, which also ran on pushes to `stage` and cancelled there. Root cause of the correction: `stage` is the integration branch and `master` the released one, and a run cancelled there by the next push leaves a head that was pushed but never fully checked. Pull requests and other branches keep the cancellation. actionlint 1.7.7 (the checksum-pinned version CI uses) accepts the expression. Made by Claude Opus 5.5.
* **Follow-up (14 December 2026):** `248bb24` extends the cancellation protection to pull requests sourced from stage/master using `cancel-in-progress: ${{ github.ref != 'refs/heads/stage' && github.ref != 'refs/heads/master' && github.head_ref != 'stage' && github.head_ref != 'master' }}`. Commit `e99d561` sets Python matrix `fail-fast: false`; failure of any leg still fails the aggregate, but sibling legs are allowed to finish. Both push and pull-request APEDP CI runs on `800f70f3b681f2ea7592ac0edfd5bc8b76158609` completed successfully (49214021045, 49214025669), including all three Python jobs and the mutation battery. This does not independently exercise an intentionally failing matrix leg or establish trustee signature validity. Documentation by GPT-6.2, 14 December 2026.
* **How to change it:** Preserve separate workflow/event/ref groups and the MOSAIC-X shard dimensions. Do not remove required gates or cancel distinct manual shards. Do not let a run on `stage` or `master` be cancelled by a newer push; that needs the owner's word. Reassess the queue behaviour from actual run histories before changing the group keys.


## D-44 Composite proposer initialization must respect subclass report properties

* **Where:** `apedp_dyn/proposers/composed.py` (`CompositeProposer`), `apedp_dyn/discovery_l2/evolved_stage.py` (`SideBySide.last_run`), and `tests/test_composed_proposers.py`.
* **Root cause:** `CompositeProposer.__init__` assigned an empty dictionary to the public `self.last_run` attribute. `SideBySide` subclasses it and exposes `last_run` as a read-only computed property combining the search and generator reports. The parent initializer therefore raised `AttributeError` before the memory-augmented stage could be constructed; the full historical traced-search shards all stopped at this point, and the collectors correctly rejected the absent shard evidence.
* **Change (8 December 2026):** `CompositeProposer` stores mutable state in `_last_run` and exposes a getter-only `last_run` property, allowing subclasses such as `SideBySide` to expose their own read-only combined report. Bounded per-member runtime/proposal diagnostics are stored directly in `_last_run`, never assigned through the public property. Added regressions for `SideBySide` construction/reporting and stale member diagnostics. Composite proposals are returned as a tuple, preserving the immutable empty-sequence contract.
* **Expected:** Both plain composite proposers and subclasses with computed report properties can initialize; the memory-augmented stage starts without altering which members it composes or how their proposals are ordered. Each member's proposal count, duration, failure type and bounded run report remain available on a normal composite proposer.
* **Observed:** Hosted execution first exposed a misplacement of per-member report aggregation, which has been restored to `CompositeProposer.fit_and_propose`; `compute_score` again returns only numeric predictions. A subsequent regression showed the composite must return `()` when no candidates survive; the method now returns a tuple. The read-only property is regression-tested on `SideBySide`. Hosted full-suite and full-cohort verification remain in progress.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Parent initializers must not assign through public properties that subclasses may override. Keep mutable parent state private and expose the existing report contract via a property; preserve subclasses' right to calculate their own aggregate reports.


## D-45 Keep newly introduced array and receipt types within the pinned mypy baseline

* **Where:** `apedp_dyn/discovery_l2/search_trace.py`, `apedp_dyn/experiments/discriminating_design.py`, and the typed experiment/QEC/ODE adapters changed in this PR.
* **Root cause:** The first full-package type-baseline run after the new discovery and experiment modules were added reported 27 findings against the existing limit of 25. Four were caused by reusing the name `receipt` for two different mappings in the candidate lifecycle audit. One was an `Any` return from the Gaussian design helper despite its numeric-array contract. The other 22 findings were reported in untouched modules and were not part of this PR's type regressions.
* **Change (8 December 2026):** The candidate-pool loop now uses the distinct name `candidate_receipt_entry` for the received-proposal record, keeping it distinct from the lifecycle event dictionaries. The log-sum-exp helper uses an explicit `NDArray[np.float64]` cast after a float64 numerical computation. This follows the earlier explicit ndarray/sequence boundary annotations in Gaussian, categorical, sequential, QEC and ODE design adapters. No threshold, budget, algorithm or baseline limit was changed.
* **Expected:** The PR adds no new findings to the pinned full-package baseline; the count returns to at most 25 and remains governed by the unchanged ratchet.
* **Observed:** The hosted 3.12 type-baseline run reported 27 findings (limit 25), including five findings in PR-touched modules. The two mypy issues were corrected, but the first focused runtime rerun caught two stale `if receipt is None` guards after the candidate receipt mapping was renamed; both guards now use `candidate_receipt_entry`. A fresh hosted type-baseline and trace regression run is required to confirm the corrections. The other 22 listed findings originate in modules not changed by this correction.
* **Who:** GPT-6, 8 December 2026.
* **How to change it:** Keep candidate-receipt maps and event payloads distinct in local variable names. Preserve concrete NumPy dtype contracts through array helpers; use explicit casts only where the runtime expression has already established the declared dtype. Do not increase the baseline limit to absorb PR regressions.



## D-46 Validate feasibility masks before dtype conversion

* **Where:** apedp_dyn/experiments/categorical_batch_design.py and tests/test_categorical_batch_discriminating_design.py.
* **Root cause:** The batch designer converted the caller's `feasible` input to boolean before checking its dtype. The subsequent dtype check therefore inspected the converted array, not the supplied value, and accepted integer masks such as `[0, 1]` despite the API requiring one boolean per candidate.
* **Change (9 December 2026):** The validator now checks the original array shape and dtype kind before conversion, then makes a private boolean copy. Existing boolean-list masks remain valid; integer, string and otherwise non-boolean masks fail closed. No selection, ranking, cost, feasibility or referee rule has been changed.
* **Expected:** Only explicitly boolean feasibility masks can exclude candidates; numeric truthiness cannot be silently reinterpreted as a caller's feasibility declaration.
* **Observed:** The hosted APEDP regression run on the preceding PR head failed exactly at `test_invalid_batch_controls_fail_closed[kwargs4-feasible]`. The correction is committed with the documentation-index repair; hosted regression validation is pending.
* **Who:** GPT-6, 9 December 2026.
* **How to change it:** Preserve validation of the original dtype. Do not coerce untrusted control inputs before validating their declared type.



## D-47 A declared run budget is not an enforced search budget

* **Where:** apedp_dyn/discovery_l2/main_search.py, apedp_dyn/discovery_l2/search_trace.py, docs/search-trace-v4.md, and tests/test_search_trace.py / tests/test_main_search.py.
* **Root cause:** `main_search.discover` accepted optional CPU/wall seconds and wrote `run_budget_policy="bounded"`, but those limits were only copied into `run_started`. The path measured total CPU/wall duration for the trace but had no shared deadline or cancellation contract across the first pass, nested proposers, measurement callbacks and confirmation stages. A trace could therefore claim a bounded run without the code enforcing that claim.
* **Change (9 December 2026):** The producer now emits `declared_unenforced` whenever caller-supplied run limits are present. The auditor accepts it as structurally valid but forces `replayable=false` and `VALID_INCOMPLETE`; legacy traces with the old `bounded` label remain structurally readable but receive the same replayability downgrade until enforcement evidence exists. Added producer and auditor regressions, and corrected the SearchTrace v4 documentation. No search algorithm, route, threshold, holdout or confirmation behavior is changed.
* **Expected:** No current `main_search` trace can be mistaken for proof of enforced CPU/wall limits. A future bounded mode must supply a real enforcement mechanism covering the proposer tree and confirmation stages, and must be independently tested for normal completion, expiration and holdout-row accounting.
* **Observed:** Source and tests are committed; exact-head hosted APEDP/MOSAIC-X validation is pending. The full 600-reading MOSAIC-X experiment is still running and is not affected by this trace-policy change because its calls do not declare a run-wide CPU/wall limit.
* **Who:** GPT-6, 9 December 2026.
* **How to change it:** Do not restore `bounded` based on a configuration field or a duration measurement alone. Add the enforcement first, prove the scope and cleanup behavior, preserve pre-measurement row-request traces when interrupted, and only then allow the auditor to accept `bounded`.



## D-48 Saved-pool autopsy must re-audit persisted per-case traces after artifact collection

* **Where:** scripts/run_historical_candidate_pool_batch.py, scripts/aggregate_historical_candidate_pool_batches.py, tests/test_aggregate_historical_candidate_pool_batches.py, and .github/workflows/mosaic-x-smoke.yml.
* **Root cause:** The batch runner audited the in-memory SearchTrace before writing JSONL, and its shard report copied the audit status into each case. The 600-reading aggregator checked that reported status and reconciled all shard/case counters, but it did not reopen the uploaded per-case JSONL trace files. A trace file missing or changed after batch completion could therefore leave an otherwise consistent shard JSON summary eligible for PASS.
* **Change (9 December 2026):** The batch runner now records each successful persisted trace's basename, byte count and SHA-256 receipt alongside the original audit summary. The collector requires `--trace-dir`, verifies every expected filename/receipt, checks the downloaded bytes, parses the persisted JSONL, reruns `audit_search_trace`, and compares the audit fields and source revision before accepting the shard. The workflow passes the downloaded `mosaicx-batch` directory as both report and trace input. Added a positive end-to-end collector test and negative missing/tampered file cases.
* **Expected:** The saved-pool aggregate can pass only when all 600 cases and all 600 persisted traces are present, match their receipts and independently audit as VALID_COMPLETE against the same source revision.
* **Observed:** Source and tests are committed; the hosted focused regression and the full 600-reading run remain the execution gates. The active 600-reading run began before this collector strengthening, so its outputs cannot retroactively validate D-48; the next full run must execute the revised collector.
* **Who:** GPT-6, 9 December 2026.
* **How to change it:** Preserve the independent post-download hash and audit check. Do not equate an in-memory trace result or shard JSON summary with the persisted evidence. A collector lacking the trace directory must not return PASS.



## D-49 The saved-pool aggregate API must not pass without persisted trace files

* **Where:** scripts/aggregate_historical_candidate_pool_batches.py and tests/test_aggregate_historical_candidate_pool_batches.py.
* **Root cause:** The first D-48 implementation required `--trace-dir` at the CLI, but the callable aggregation function still permitted direct callers to omit `trace_directory` and receive `PASS` using only shard summaries and receipt metadata. That left a second entry point with weaker acceptance semantics.
* **Change (9 December 2026):** The aggregation function now fails closed when `trace_directory` is absent and can return `PASS` only after checking exactly the expected number of persisted traces. Positive unit tests now write and audit actual JSONL traces; a dedicated regression asserts that omitting the directory cannot pass.
* **Expected:** CLI and programmatic callers share one acceptance rule: shard summaries alone can never certify a saved-pool aggregate.
* **Observed:** Source and tests are committed; hosted MOSAIC-X and APEDP CI are pending.
* **Who:** GPT-6, 9 December 2026.
* **How to change it:** Keep the trace directory mandatory for every path that can return `PASS`. Do not add a summary-only bypass for tests or downstream callers.


## D-50 Historical batch replay fixtures must satisfy persisted-trace receipts

* **Where:** `tests/test_historical_candidate_pool_replay.py` and the D-48 contract in `scripts/run_historical_candidate_pool_batch.py`.
* **Root cause:** D-48 made a successful batch case carry a receipt for the exact persisted JSONL bytes and the complete audit summary. The earlier mocked replay fixture still wrote plain text and returned only `path/status/valid/complete`; the production runner correctly rejected that fixture because it could not verify the required receipt fields or re-audit the persisted trace.
* **Change (9 December 2026):** The successful fixture now writes an actual hash-chained SearchTrace with complete run provenance, a complete candidate lifecycle, a contrast outcome and terminal search event. It derives the mocked report's audit fields from `audit_search_trace`. The deliberately failed case continues to leave an unreadable partial trace, preserving coverage of the failure-report path. No production receipt or collector check is relaxed.
* **Expected:** The test distinguishes a valid successful replay from an interrupted replay using the same persisted-evidence contract as production.
* **Observed:** Focused hosted regression validation is pending on the updated PR head; no scientific or route-performance claim is made.
* **Who:** GPT-6, 9 December 2026.
* **How to change it:** Keep successful mocked traces genuinely JSONL, hash-chained and audit-complete. Do not stub the receipt validator or substitute arbitrary non-empty bytes for a trace.

## D-51 Frozen search files restored; tracing kept in copies beside them

* **Where:** `apedp_dyn/discovery_l2/main_search.py`, `contrast_confirmation.py`, `default_route.py` and `apedp_dyn/proposers/composed.py`, held byte for byte by `preregistration/DIGEST-*.json`; their traced copies `traced_main_search.py`, `traced_contrast_confirmation.py`, `traced_default_route.py`, `traced_refined_search.py` and `proposers/traced_composed.py`. Pinned by the frozen-plan guard tests and `tests/test_traced_*.py`.
* **Root cause:** Commits `5243256` and `5ad5bb2` (13 December 2026) put SearchTrace hooks and confirmation changes inside the four pinned files. Seventeen of the 36 frozen plans hold at least one of them, so those plans no longer matched the code they measured. Five guard tests failed (`test_mmlm_order_prereg`, `test_ode_additions`, `test_ode_blind`, `test_structure_memory`, `test_real_tables_blind`), and no deviation was recorded (D-4: a deviation is written beside the result, never into the frozen file). CI did not show it, because the test job stopped at the type gate before pytest ran.
* **Change (14 December 2026, the owner's decision):** Each of the 17 plans was read. They agree on one version of each file: `main_search.py` `babdc3d9dfcc…` (15 plans), `contrast_confirmation.py` `e40a2afc9d4f…` (13), `default_route.py` `7a984f9fe659…` (3) and `composed.py` `eca6edc35ea1…` (7), the bytes at `2e26983`. The four files were restored to those bytes. The hooked versions became new modules beside them, importing each other; `traced_refined_search.py` is the pinned `refined_search.py` with its imports pointed at the copies. The scripts that trace (`scripts/run_wrong_report_diagnosis.py`, `scripts/replay_historical_candidate_pool.py`) and the tests of the hooks moved to the copies, and the original tests are back at their `2e26983` versions.
* **Expected:** All 36 plans and 466 pins match, and the route in force computes what the frozen plans measured. Tracing still works through the copies, and with no trace asked for they give the pinned route's laws.
* **Observed:** The listing script of the build specification (Appendix A) reports 36 plans, 466 pins and no pinned file differing. The 27 guard test files with the original and traced search tests pass (865 passed, 6 skipped). On eight fixed problems (four laws at noise 0 and 1 %, one of them a refusal), the restored route matches `2e26983` exactly and refuses `trace=`; the copies match the hooked stage head in every result field and differ only in provenance (module names, implementation hashes, the event chain); and with no trace asked for, the copies match the pinned route in law, verdict, rows read and rejected law. Read from the diff, the copies differ from the pinned files only at refusals and in what they record: the confirmation copy returns `NO_SURVIVOR` with status `no_comparable_candidates` where the pinned one raises `ValueError` (the pinned main search catches it, and both end at `widen_search` with no law); the main-search copy refuses a `measure` that returns a different number of targets from the rows asked; and the copies record extra fields and hash row indices as little-endian int64.
* **Who:** Claude Opus 5.5, 14 December 2026, on the owner's decision.
* **How to change it:** Never edit a file a digest holds. Put new behaviour in a new module beside it, as here and as `vouching_v2.py` beside `vouching.py`. Readings taken through the traced copies are development evidence about the traced chain, not results of the frozen plans. Making tracing part of the route in force needs a new plan and the owner's word.

## D-52 The lab design kernel is built from the locked workspace and checked against NumPy in CI

* **Where:** `rust/lab-design/Cargo.toml`, the workspace members in `Cargo.toml`, `Cargo.lock`, the step "Build the lab design kernel and check it against NumPy" in `.github/workflows/test.yml`, and `tests/test_lab_design.py::test_workspace_built_kernel_parity`.
* **Root cause:** `rust/lab-design/lib.rs` (13 December 2026) was compiled only inside `test_native_kernel_parity`, with a bare `rustc`, and that test skips when no compiler is on the path. Nothing said how the library is built, `cargo` could not build it with the pinned toolchain (`rust-toolchain.toml`, 1.99.0) and the lockfile, and CI never showed that the library a user builds gives NumPy's scores.
* **Change (14 December 2026, the owner's decision):** A manifest for the crate (no dependencies, `cdylib`, `publish = false`) and a workspace entry; the lockfile gains only the `lab-design` package. The test job builds it with `cargo build --release --locked -p lab-design` and runs the parity tests with `APEDP_LAB_DESIGN_LIB` pointing at the built library. The new test fails, rather than skips, when the variable names a file that is not there, and skips only where the variable is unset, outside that step. The workspace's Clippy gate in the Rust quality job now covers the crate too.
* **Expected:** A failed build or a disagreement with NumPy fails the step.
* **Observed:** Here, with stable Rust 1.97.0 because the sandbox's proxy refuses the download of 1.99.0, the crate builds through the workspace and passes the CI's Clippy gate and `cargo fmt --check`. The workspace-built library matches NumPy for 2, 3, 32 and 127 rivals (relative tolerance: rivals times machine epsilon), with identical scores on four workers. The step first runs in CI on the commit that adds it.
* **Who:** Claude Opus 5.5, 14 December 2026.
* **How to change it:** Keep the step failing on a build error or a mismatch; do not add `continue-on-error` or a skip. A change to the kernel's arithmetic needs the parity tests to pass in CI.

## D-53 The geometric law archive is developer-generated evidence pending independent replication

* **Where:** `benchmarks/geometric_laws.zip`, its note `docs/GEOMETRIC_LAWS_ARCHIVE.md`, and `tests/test_benchmark_archive_provenance.py`, which fails when an archive in `benchmarks/` has no note or its note does not name the archive's current sha256.
* **Root cause:** The archive arrived on 13 December 2026 in the commit that added the proposer it compares (`5243256`). It was designed and run by the developer (its script names "Codex (GPT-6, validation agent)"), with no frozen plan, no review on record and no document. Its manifest reports a median NRMSE of 0.00044 against 2.56 for the baseline: the kind of figure that gets repeated as a validation.
* **Change (14 December 2026, the owner's decision):** It is classified as developer-generated evidence pending independent replication. The note records its provenance, contents and hashes, a replay, and its limits: eight of the ten laws are entries of the proposer's own feature library or differences of two; the baseline cannot represent signed laws, is unregularised and is tested at a larger scale than it was fitted on; ties count only on exact equality; there is one seed.
* **Expected:** No one cites the archive as a validation of `GeometricLawProposer`, and a change to its bytes forces the note to be revisited.
* **Observed:** The replay reproduces the geometric predictions bit for bit and every paired result; the baseline's predictions move by at most 1.4e-11 (8e-13 relative in any per-law number). The NRMSEs recomputed from the archived arrays agree with the record and the manifest.
* **Who:** Claude Opus 5.5, 14 December 2026, on the owner's decision.
* **How to change it:** Reclassify the archive only after an independent replication is on record (a party other than the developer writes the laws and the generator without reading the proposer's library, freezes a plan with its review, and adds a strong baseline) and the owner agrees. Do not weaken the provenance test to admit an archive without a note.



## Import audit ambiguity — fail closed (14 December 2026)

* **Where:** `tools/coverage_audit.py`, `tests/test_coverage_audit.py`.
* **Root cause:** The set of dotted import names silently collapsed different source paths, potentially attributing the same import to unrelated modules.
* **Change:** Retain the source paths behind each nonempty dotted name and reject duplicates with deterministic path diagnostics. Regression cases cover root versus src-layout, two src-layout projects, and module-versus-package collisions.
* **Expected:** No ambiguous name is credited with an importer; unique names retain the existing static audit behavior.
* **Observed:** Implementation and regression cases prepared; hosted exact-head verification required. No runtime import tracing, configuration-aware package discovery, namespace resolution or independent review is claimed.
* **Who:** GPT-6.2, 14 December 2026.
* **How to change it:** Do not merge ambiguous names into a shared importer record. Model package-root configuration and namespace resolution explicitly before attributing ambiguous imports.


## Counterfactual memory schema allowlist — R4.5.3-E (14 December 2026)

* **Where:** `apedp_dyn/discovery_l2/counterfactual_memory.py`, `tests/test_counterfactual_memory.py`.
* **Root cause:** Table-name and version checks did not verify DDL, implicit indexes, constraints or triggers. An unexpected BEFORE INSERT trigger using RAISE(IGNORE) could leave zero receipts but advance the chain count. The SQL-level failure was reproduced locally; see the PR #90 engineering audit comment 7698589223.
* **Change:** Compare the transaction's main schema against the runtime-generated v0/v1 allowlist, preserving SQL token boundaries and implicit index identity. Check state cardinality and types. Run the guard before initialization or migration, after initialization, before append, snapshot reads and authenticated anchor advancement. Check receipt insertion and chain update rowcounts. Reject unsupported schema variants rather than silently migrate them.
* **Expected:** Unexpected DDL and malformed chain metadata fail closed without rewriting evidence. Existing rollback tests inject a real SQL authorization failure on chain update and a failure after the second insert, instead of permitting unexpected triggers; added 11 parameterized tamper cases.
* **Observed:** Separate schema prototype previously passed 17 local cases. This integrated revision requires its own CI and compatibility tests; no claim of external authentication, archive coverage, or production trust is made.
* **Who:** GPT-6.2, 14 December 2026.
* **How to change it:** Preserve transaction-scoped validation and rollback. Review additional legitimate historical DDL against independent archive evidence; do not broaden the allowlist to admit unknown triggers or constraints. The separate anchor database and quarantine inventory require their own threat-model review.


## Existing-store access, anchor schema and process recovery — R4.5.3-B/E/I (14 December 2026)

* **Root cause:** The separate anchor store admitted unexpected DDL, unbounded body reads and unchecked updates; missing existing stores could be silently recreated by SQLite; duplicate JSON keys could be normalized away. The previous branch's Python-quality job also found a single import-block I001 error.
* **Change:** Validate anchor DDL and version within transactions, enforce exact rowcounts and bounded SQL reads, open existing stores in explicit read/write or read-only mode, reject duplicate JSON object keys, and make prefix verification fail closed on database errors. Avoid rewriting the version of an already initialized receipt store. Repair the import block. Add four subprocess exit tests covering pre/post-commit append and legacy migration.
* **Observed:** Exact Git blobs of the earlier revision were reconstructed locally and both hashes verified, then all 46 tests passed. The updated production and test blobs were tested together on Python 3.13.5 / SQLite 3.46.1: 58 passed, including 12 added cases. The new tests exercise local SQLite transaction recovery, not cross-system authority recovery, power-loss durability or distributed atomicity. Full hosted matrix, archived DDL compatibility and independent review remain mandatory.
* **Who:** GPT-6.2, 14 December 2026.
* **How to change it:** Preserve schema allowlists, no-create semantics and strict JSON decoding. Explicitly review legitimate archive variants and filesystem assumptions; never label local SQLite as independently rollback-resistant.


## Counterfactual prefix reconciliation and producer boundaries — R4.5.3-B/J/L (14 December 2026)

* **Where:** `apedp_dyn/discovery_l2/counterfactual_memory.py`, `tests/test_counterfactual_memory.py`.
* **Root cause:** Prefix verification checked the external prefix and each receipt but did not reconcile the complete chain to the stored state, allowing an internally inconsistent suffix deletion or altered chain metadata to pass. Stored JSON could decode nonfinite numbers; report validation preceded structural bounds, allowing oversized numerical values to reach numeric validation.
* **Change:** Verify prefix, complete chain and stored state in the same read transaction. Reject nonfinite decoded floats and structurally invalid input before numeric validation. Add negative suffix/head/count and nonfinite/oversized controls and actual producer-to-receipt round trips for ordinary, rank-deficient, noisy, extreme and forced nonconvergence cases.
* **Expected:** No inconsistent local suffix is accepted as internally valid. A valid externally anchored prefix does not authenticate later records. Caller-supplied costs and metadata remain unverified. Receipt encoding for previously valid inputs is unchanged.
* **Observed:** Implementation on corrective branch; exact-head hosted verification pending. No claim of independent review or archive-wide compatibility.
* **Who:** GPT-6.2, 14 December 2026.
* **How to change it:** Preserve single-snapshot checking and distinct scientific provenance status. Do not confuse local chain consistency with rollback resistance or authorize a migration using a checkpoint alone.


## Single-use authenticated migration proposal — R4.5.3-F/G/H/I/J (14 December 2026)

* **Where:** `apedp_dyn/discovery_l2/counterfactual_memory.py`, `tests/test_counterfactual_memory.py`.
* **Root cause:** A checkpoint-only migration authenticated history, not a new operation. Restoring a legacy destination could replay an old checkpoint. Cross-system crash recovery requires durable evidence and independent reservation state.
* **Proposed change (corrective branch):** Signed migration permits bind ledger, enrolled destination, checkpoint, operation ID, key identity and expiry. The authority must atomically reserve a single-use operation against its current policy and checkpoint. The v0→v2 migration writes its marker and chain state in one SQLite transaction. Existing v1 databases retain their format; v2 requires independent confirmation at reopen, and all subsequent transactions pin the marker and original signed history. The old checkpoint-only path is rejected on this branch. Authority failures after reservation leave an uncertain operation; no automatic abort or retry. A lost confirmation can be reconciled by reopening the v2 store with the same authorization.
* **Expected:** The local authority fixture rejects invalid identities, revoked/inactive keys, expired permits, replay, stale operations and wrong destination; four process-exit boundaries preserve old/new history and permit state. A marker alone never authorizes reopening. No authority-side production service is shipped; the protocol's atomic current-checkpoint check, enrollment, fencing, trusted time, authenticated transport, protected storage and request limits remain deployment obligations. Both-store rollback, malicious filesystem substitution and pre-existing v1 rollback remain outside the local guarantee. Older migrated v1 archives cannot be retroactively authenticated by this feature.
* **Observed:** Repository implementation and test cases prepared; hosted exact-head results pending. Prior separate model passed 19 tests, including a deliberate coordinated-rollback limitation. Do not equate the model with the integrated code or independent review.
* **Who:** GPT-6.2, 14 December 2026.
* **How to change it:** Preserve signed operation binding and fail-closed uncertain state. Do not enable automatic recovery/abort without externally enforced fencing. The v2 default-path change is proposed on the corrective branch, not deployed to stage in this revision; owner acceptance, independent review and exact-head checks are required.

The local authority fixture additionally keeps a separate current checkpoint, verifies it atomically during reservation, and tests stale checkpoint rejection and a lost reservation acknowledgement. Expiry is enforced on reservation; an already-reserved durable commit can still be reconciled after expiry. This fixture remains deliberately non-production.


## Historical compatibility, bounded quarantine and transaction-local audit reuse — R4.5.3-B/C/D/K/M (14 December 2026)

* **Root cause:** v2 append redundantly verified the full history twice in the same write transaction; quarantine queried arbitrary schema and materialized potentially oversized digest/schema values. Historical compatibility needed evidence from the original serializers, not just the current implementation.
* **Change:** return the complete audited state from the signed-prefix check and reuse it only within the same write transaction; no across-transaction cache or weakened audit. Quarantine allowlists v0/v1/v2 schema variants, reports unreadable databases explicitly, and still inventories receipt rows with invalid chain metadata without claiming authenticated evidence. SQL filters oversized stored digests, bodies, schema fields and chain metadata before materializing into Python; schema comparison reads at most five objects (the largest known schema has four). SQLite's own parsing and page work and caller-controlled allocations still require isolation for hostile inputs.
* **Observed:** exact 6b258e2 memory blob 1fa727cdb4b3b82fa491d35aa68b3d4bb840e31e recovered and verified locally, 21/21 migration-specific tests passed. The consolidated candidate memory blob 031bc20e57222a94fb845cab5659befbafd1b56b passed 31/31 selected local tests (21 migration cases plus audit-reuse, quarantine, and historical corpus cases). Not a full local regression suite. Historical source blobs 5126fdc aa30ea87d5d42a873e1770a6653ed5a35486ed05 and c1d8798 df4e1b58bbe22237de73568623483779d9c757ed were verified and executed: 128 synthetic valid reports (seed 108) produced identical receipt bytes/hashes under both historical encoders and current encoder; 128 rows written by the old SQLite implementation migrated with unchanged bodies/digests; one formerly accepted but now unsupported record was inventoried as hash-match/schema-rejected and migration rejected without changing bytes. Golden corpus SHA-256 c867f046532f0dc0e9a0d67ebedb4961523b736999c533dc743529baf1bff63c is in the test. Actual retained archives are still unavailable.
* **Measurement:** local Python/SQLite benchmark on exact 6b258e2 and intermediate audit-reuse-only blob 88e4dedea595bdabca35f0a75de93faae18cadda, synthetic receipts, one fresh process per case. v2 256 new records, single appends: verification calls 66048→33152; wall 7.200732→3.322734 s; CPU 6.774122→3.009748 s. v2 batches of 64: calls 1032→644; wall 0.110217→0.069341 s; CPU 0.102691→0.062710 s. RSS around 105100 KiB (whole process), destination file 217088 bytes. Not a replicated timing estimate; full audit is still O(n) per append and O(n²) for repeated single inserts. Batching amortizes, not eliminates, quadratic work. These measured times precede the final quarantine-only SQL changes. No energy measurement. Preserve full verification; an authenticated index alone cannot detect unaudited arbitrary body changes.
* **Who:** GPT-6.2, 14 December 2026. **Status:** local development evidence, exact-head hosted CI and independent review remain required. No stage adoption, scientific threshold, referee or governance change.

Ruff 0.17.5 rejected a single-element list indexing assertion (RUF015) on 821cbb3, run 49355491436, job 151888336564. Corrected by checking the full materialized inventory cardinality and its status; do not replace exhaustive iteration with a partial read. Regression jobs were skipped on that head, not passed. GPT-6.2, 14 December 2026.


## SQL literal correction and repeated local resource/concurrency evidence — 14 December 2026

* **Where:** `apedp_dyn/discovery_l2/counterfactual_memory.py`, R4 roadmap and test evidence.
* **Root cause:** Run 49357024274, job 151893775571 on 2695973 passed direct tests lint but failed the zero-debt apedp_dyn baseline on two S608 reports for SQL assembled exclusively from internal constants. Regression matrix was skipped. No actual user input was interpolated, but the static queries should be explicit.
* **Change:** Replace both assembled read queries with fixed string literals. Locally asserted exact SQL string equality before/after, verified source blob 7574f3af793b0836c2a80ef456f9aed0b7aca0ef, compiled, 31/31 selected local tests passed, and all 128 source-derived historical receipts matched and migrated without byte/hash changes. No lint suppression, altered policy, or lowered safeguards. Hosted exact-head verification required.
* **Local resource evidence:** Before this SQL-only correction, verified 2695973's exact module blob 031bc20e57222a94fb845cab5659befbafd1b56b. Twelve fresh-process measurements (three repeats per cell), Python 3.13.5, SQLite 3.46.1, same host, synthetic receipts and local authority. Prediction: batching preserves history and reduces full audits; every run checked full replay and checkpoints. For 128 appends: individual 8384 verifications, median wall 0.924996 s (0.877731–0.997505), CPU 0.817114 s; batch 64 194 verifications, wall 0.017648 s (0.017452–0.018236), CPU 0.016045 s. For 256: individual 33152 verifications, wall 3.250579 s (3.214672–3.351316), CPU 2.922163 s; batch 64 644 verifications, wall 0.063147 s (0.059093–0.073967), CPU 0.057680 s. RSS across runs 104592–105244 KiB (whole process, not incremental memory); destination sizes 122880/217088 bytes. No energy measurement, no independent replication, no change to cumulative quadratic cost for fixed-size batches.
* **Local concurrency evidence:** On the same verified 2695973 module, three fresh-store trials with separate subprocesses: two competing migration processes (exactly one success per trial); three writers and two concurrent readers (24 unique new receipts despite duplicates per trial, 25 total including original; 96 validated reader snapshots across three trials, monotonic counts per reader); two competing anchor CAS publishers (one winner per trial). Each final checkpoint matched full history. Prediction written in the executable probe before runs. 27 child processes in total. Local fixture only, not a proof of network partition, fencing, concurrent revocation, hostile filesystem, or rollback safety.
* **Who:** GPT-6.2, 14 December 2026. Local subset and probes are not the full repository suite, and no independent cold review is claimed.
* **How to change it:** Preserve SQL-side bounds, exact query semantics and the full audit in the same transaction. Do not remove historical or adversarial tests to improve performance. Require production monotonic authority and cold review before adopting the v2 migration proposal.


## Immutable snapshot isolation proposal — R4.5.3-B/D (14 December 2026)

* **Where:** `apedp_dyn/discovery_l2/counterfactual_memory_isolation.py`, `tests/test_counterfactual_memory_isolation.py`.
* **Root cause:** In-process resource checks cannot bound blocking parsers, and the earlier local isolation probe checked an input path before opening it, exposing a file substitution race. Live database copying is also unsafe.
* **Change:** An opt-in Linux worker accepts only immutable bounded bytes, not a caller path or command; runs a fixed trusted interpreter and sibling parser under isolated startup, CPU (1/2 s), address-space (128 MiB), file-size (8 MiB), descriptor (32), core (0) limits, private temporary directory and a 3 s wall deadline. Receipt cap 16 KiB, offline snapshot cap 8 MiB, inventory cap 512 rows; no partial inventory returned. Reject unsupported platforms, invalid/WAL headers and invalid worker responses. Parent explicitly checks counts, duplicate response keys and exact boolean success; worker stdout/stderr are file-backed, parent reads at most 4097/1 bytes respectively, and worker file-size limits constrain ordinary output. The S603 annotation is specific to the fixed trusted subprocess command; no lint configuration or baseline is loosened. These are experimental engineering limits, not scientific thresholds or defaults.
* **Expected/observed:** 32 isolation tests, 31 existing selected migration/quarantine tests, and five actual-producer round-trip tests passed locally (68 total) on Python 3.13.5 against exact parent memory blob 7574f3af793b0836c2a80ef456f9aed0b7aca0ef. Local new module blob 5ea331130ab6ca4cdea44609c2ecaab2e43b02c6 and test blob bddd89ca164e7b73c099d27b2d4c74cd7e654803. A real subprocess verifies limits before input reads and rejects over-limit allocation; boundary, malformed, incomplete, output-schema and timeout/signal response tests cover failure handling. Earlier 18-case local probe separately forced CPU and wall failures. Hosted exact-head verification is still required; no full local checkout or pinned Ruff/mypy available.
* **Limits:** Callers must acquire a consistent offline snapshot; bytes alone cannot prove absence of a pending rollback journal or establish provenance. Parent allocations, hostile native code, arbitrary code execution, malicious interpreter/install, OS/filesystem compromise, aggregate concurrent workers, aggregate disk use and arbitrary native-code behavior remain outside the guarantee. No network or syscall sandbox is claimed. Non-Linux fails closed. No migration or promotion performed by this interface.
* **Who:** GPT-6.2. Candidate is not adopted into stage; exact-head testing and owner adoption remain required.
* **How to change it:** Preserve immutable input, fixed worker, fail-closed complete inventory, strict response checks, no provenance claim. For hostile native code or multi-tenant use require an independently reviewed OS/container sandbox and aggregate quotas; do not broaden to arbitrary code execution or live storage inspection.

Producer round-trip evidence: recovered exact conditioning/representation blobs 0ca2a616e4944768af4af804deff869793e6e7ff and 7c93fe228582054af8cf6852969dcdde53ee6992. All five existing producer tests (ordinary, rank deficient, noisy, extreme, injected nonconvergence) passed locally with the exact current memory source; ten receipts passed round-trip and checkpoint validation without promotion or authenticated provenance. Historical-archive search of default-branch code for receipt/SQLite/archive terms returned no matches and the inspected run artifact lists (48935852214, 49295124969, 49346773239, 49357854133) contained only mutation reports and kernel wheels. This limited search does not establish that no archives exist elsewhere; real retained archives remain an external evidence dependency.


## Migration reservation lock separation — R4.5.3-H/J (14 December 2026)

* **Root cause:** The prior v0→v2 migration called the external reservation authority while holding BEGIN IMMEDIATE on the destination. An authority that needs exclusive inspection can fail or deadlock; an unresponsive authority holds a destination write lock. The new exclusive-lock control on the exact ce0b2f3 module (blob 7574f3af793b0836c2a80ef456f9aed0b7aca0ef) failed with SQLite "database is locked" (expected negative control).
* **Correction proposal:** Complete read-transaction preflight of legacy schema/history, release SQLite transaction before authority reservation, then BEGIN IMMEDIATE and re-audit schema and complete history against the same signed permit before any mutation. Ordinary device/inode changes or missing destination are rejected before writes and checked again before commit. Preserve atomic v2 marker and chain state. Authority confirmation remains outside the write transaction. A successful reservation followed by local failure is still PREPARED/uncertain; never automatically release or retry.
* **Expected/observed:** Exact proposed memory blob 4a55e72d98a924f98537781dc055c9c2f0e07bc7. All 73 selected local tests passed (32 isolation, 36 selected memory/migration and five producer cases) on Python 3.13.5. New controls: authority can acquire an exclusive destination lock before reservation and confirmation; changed receipt history, schema, same-content replacement and removal after reservation are rejected without further migration writes, state remains PREPARED. The old-lock control failed on the previous exact module and passed on this candidate. Repeated the three multiprocess trials (27 children): one migration per trial, 24 new distinct receipts, 96 consistent reader snapshots, one successful anchor CAS per trial and all final histories/checkpoints valid. These are local test doubles, not an external authority or proof of network behavior.
* **Costs/limits:** Migration now audits twice before mutation (one read, one write transaction); this is a deliberate safety tradeoff in a one-off operation. The stat identity check is best-effort local replacement detection, not a race-free filesystem security boundary, trusted enrollment or fencing. External calls still require authenticated, bounded, independently protected authority adapters; no automatic timeout/retry or asynchronous thread workaround. Production identity, key rotation/revocation during in-flight operations, durable external fencing and coordinated rollback remain open. No claim of independent review or complete hosted CI.
* **Who:** GPT-6.2. Candidate only, with isolation proposal as parent; preserve current regression matrix until terminal, then consolidate into the same corrective branch.


## Combined authenticated prefix audit — R4.5.3-K (14 December 2026)

* **Root cause:** v2 prefix verification and anchor advancement separately audited the mandatory migration prefix and the requested anchor, scanning and verifying all receipts twice within the same snapshot.
* **Correction proposal:** Validate schema and migration marker first, then require both checkpoints in one ordered full-history scan. Reject invalid checkpoint shape, conflicting heads at the same count, wrong or future prefix, corrupt receipt, or inconsistent stored head/count. No audited state is cached across transactions; original migration prefix remains mandatory. This does not authenticate receipts beyond the requested trusted prefix.
* **Observed:** Proposed memory blob 9e6867d1216d6104729351b2046e8b1b884074a0, 80/80 selected local tests passed (32 isolation, 43 memory/migration, five actual-producer). New count instrumentation checks exactly nine receipt verifications rather than two scans on a nine-receipt v2 store for both prefix and anchor advancement. Six negative controls reject coordinated migration-prefix rewrite, suffix corruption, wrong count/head, incorrect requested prefix and future prefix, with unchanged file bytes.
* **Complexity boundary:** If arbitrary local receipt-body corruption is allowed and all other stored metadata can remain unchanged, an exact verifier that never reads a particular body cannot distinguish a valid store from one with only that body changed. Therefore detection of arbitrary such corruption in a successful verification requires reading every body in the worst case, i.e. Omega(n) body reads (and corresponding bytes); this is a conditional indistinguishability argument, not a universal storage lower bound. Independently protected storage or authenticated read proofs can change the trust/query model, but a locally cached root alone does not establish untouched body integrity. Fixed-size repeated full-audit appends remain quadratic. No threat-model or acceptance relaxation to claim sublinear full verification.
* **Who:** GPT-6.2. Candidate only, no full hosted test or independent review claimed.


## Strict anchor publication acknowledgement — R4.5.3-F/H/J (14 December 2026)

* **Root cause:** Both monotonic-authority publication helpers accepted truthy values rather than the protocol's exact boolean acknowledgement; mutable argument aliases also allowed an adapter to inadvertently change the returned signed envelope (and, in the unkeyed path, the original read envelope).
* **Correction proposal:** Canonical snapshot of read response in both paths; pass detached canonical snapshots of expected and updated envelopes to CAS; require `is True` exactly. Return the locally verified original candidate envelope. No receipt integrity, key policy or audit relaxation.
* **Observed:** Against exact da74f17 memory blob 9e6867d1216d6104729351b2046e8b1b884074a0, the 12 new tests yielded 8 failures and 4 passes. On corrected blob fc2116b5391a5c069baa6b80eea0b12938013abe, all 92 selected local tests passed in 5.21 s (55 memory/migration, 32 isolation, five actual-producer). Controls reject False, None, 1, a nonempty string and a nonempty dict for both paths; mutation controls check unchanged original read and returned signed envelope. This protects the local API boundary, not a dishonest authority that falsely acknowledges durable publication. Lost-ack reconciliation, independent monotonic storage, transport and production fencing remain deployment requirements.
* **Who:** GPT-6.2. Candidate only until exact-head hosted verification; no frozen changes or new branch.


## Destination revalidation after authority confirmation — R4.5.3-H/J (14 December 2026)

* **Root cause:** The v2 constructor audited before confirmation, but returned a handle after the external call even if receipt bodies, migration marker, schema or file identity changed during that call.
* **Correction proposal:** Capture ordinary device/inode identity, audit schema, signed prefix, full history and marker in a read-only snapshot before and after the authority confirmation; check path identity around both snapshots. No destination lock spans the external call. A valid appended extension remains acceptable. Rejected confirmation or changed evidence does not trigger an automatic abort, retry or rewrite.
* **Observed:** Exact ecbb9c0 memory blob fc2116b5391a5c069baa6b80eea0b12938013abe: five new negative tests failed because the constructor returned a handle; one valid concurrent append control passed. Corrected memory blob 54702a4d87a2f8e32dfd866b4bb76a2a8a322f42: all 98 selected tests passed locally in 4.68 s (61 memory/migration, 32 isolation, five producer cases). The five negative controls cover corrupted body, altered marker, unexpected schema, same-content replacement, removal; durable local fixture remains COMMITTED and destination bytes unchanged by post-confirmation rejection. Positive concurrent append preserves both receipts.
* **Limits:** Adds one complete audit per v2 open/confirmation (not per existing-handle append). The identity check is best-effort, not a race-free filesystem security primitive or external fencing. A destination can change after the final check; subsequent operations still audit. COMMITTED is not automatically reverted after local damage. Independent authority, key protection, recovery policy and cold review remain required.
* **Who:** GPT-6.2. Candidate only, no full hosted verification or scientific default change.


## Read-only anchor publication observation — R4.5.3-H (14 December 2026)

* **Root cause:** A lost CAS acknowledgement leaves publication outcome uncertain. Retrying or treating a matching checkpoint as proof that a particular operation committed is unsound.
* **Proposal:** `inspect_anchor_publication` accepts a previously retained signed candidate, a read-only observation of the external authority, and exactly one verification policy (keyed or unkeyed). Both signed checkpoints and any mandatory migration prefix are checked in one complete local snapshot. Return exact envelope, same checkpoint, later checkpoint or earlier checkpoint observed; do not retry, perform CAS, or infer publisher identity/operation outcome. A retained proposal is a prerequisite; existing convenience publication helpers do not automatically persist one.
* **Observed:** 113 selected local tests passed in 4.82 seconds on Python 3.13, including 15 added controls, on exact memory blob 012ad08f1e33e58f556f4b1beadc32c18457af1c. Invalid dual/missing verification policy is rejected before contacting the authority; the v2 migration prefix remains mandatory even when both signed envelopes agree with a self-consistent rewritten history. Four local SQLite authority scenarios simulate acknowledgement loss before/after durable publication for keyed and unkeyed envelopes. Rotation and extension observed; invalid MAC, wrong ledger, revoked key, future checkpoint, corrupt suffix and conflicting history rejected. Both local databases unchanged by observation, no additional CAS. These are local fixtures, not independent authority deployment.
* **Limits:** Observation is conditional on independently authenticated, fresh, monotonic reads; not proof that the original caller committed, no durable operation ID, no safe automatic retry, no abort/fencing for uncertain migration reservations. External protection and independent review remain required. No scientific defaults changed.
* **Who:** GPT-6.2. Candidate only until hosted exact-head verification.


## Dependency-scoped research sequencing and audit regeneration evidence — 14 December 2026

* **Root cause:** Treating the incomplete R4.5.3 memory acceptance gate as a universal research dependency delayed mathematical development not consuming that memory. Owner asked to address the bottleneck after the proposed four-track approach. Preserve all prior release and scientific safeguards; only independent opt-in development is unblocked.
* **Decision:** Adopt the dependency-scoped roadmap. Actual correctness and integrity prerequisites block their consumers, and external blockers remain explicit. No referee, frozen plan, thresholds, default route, signature or master approval changed. Candidate CI 49376830551 failed RUF059 in post-confirmation test and the generated module register (564 recorded vs 565 rebuilt; 514 vs 515 referenced). Rename the unused test binding, preserve all assertions. A failure-only CI diagnostic runs the original register generator on the checkout and emits the result for review; the original strict drift step and aggregate failure remain unchanged, no auto-commit or hand-edit of measured counts. New R7 module will also be included in the regenerated register. Regeneration is still required before green integration.
* **Independent development:** R7.1 exact fixed-design linear nullspace diagnostic, bounded integer matrices, rational Gauss-Jordan elimination, coordinate and functional identifiability; no memory imports or I/O, no promotion. Prediction: known rank and nullspace, invariance under row operations, malformed inputs rejected. 27/27 local tests passed in 0.09 s (Python 3.13.5, pytest 9.0.2); implementation blob 95a6175c5ad8bfeaa326044554a9973c3b365ed4 and tests blob fff53920a1dfaa4153b2efcc31092c9a514b0340. Development only, not a cold-reviewed result. Full hosted matrix, drift regeneration and independent review remain required. No claim of nonlinear or practical identifiability.
* **Who:** GPT-6.2. Keep the existing corrective branch and PR #90. Do not mark R4.5.3 complete or certify new research to bypass external gates.


## Exact rational identifiability and rank witnesses — R7.1 (14 December 2026)

* **Root cause:** Integer-only design coefficients excluded exact rational models; rank and kernel reports lacked a separately checkable lower-rank witness.
* **Correction:** Accept bounded built-in int or Fraction coefficients; reject floats, bools and oversized rational numerators/denominators. Record original pivot rows. The verifier checks the nonzero pivot minor via fraction-free Bareiss determinant, and rank-nullity using independent kernel vectors with identity free-coordinate block. The witness size limit derives from row denominator clearing and determinant bounds. No numerical rank threshold, memory dependency, referee access or promotion.
* **Observed:** 43/43 local tests passed, including 16 added controls (rational values, malformed inputs, forged certificates, pivot swaps). Seed 20261215 reference comparison predicted rank and canonical nullspace agreement; 242/242 cases matched SymPy 1.14.0, all certificates verified (0.871 s total reference run on Python 3.13.5). Exact local implementation blob 988a7f12d4e80175e96090f1aba6b0b00198d8ed; test blob 0e577b6558062c60ac8df31f1695fe079f3171fc. Same builder ran development controls; no independent scientific review.
* **Audit repair:** Captured actual original generator output from 49382335989 job 151984080891, not hand-edited counts: 566 total, 516 referenced, 50 unreferenced, unchanged ceiling and paths. No new module added here; strict drift verification on successor still necessary. Prior Python quality passed; remaining active matrix and mutation run preserved.
* **Limits:** Fixed, exact, bounded rational linear design. Untrusted arbitrary Python execution and hostile mutation of caller objects are outside scope. No claim about physical model validity, practical/noisy or nonlinear identifiability; separate milestones require dedicated algorithms and controls. Verify any externally constructed certificate against its intended design before using it. No independent review or adoption of a default route.
* **Who:** GPT-6.2. Candidate only until hosted exact-head verification; no frozen changes.


## Exact bounded rank-extension planning — R7.2 (14 December 2026)

* **Root cause/next capability:** Identifying confounding directions alone does not propose additional observations to reduce them. Independent pure development is permitted under the revised dependency policy.
* **Implementation:** Project each supplied measurement row onto the original nullspace. Independent projected rows form a representable matroid; cost-ordered greedy yields minimum-cost independent sets of each cardinality. Positive costs ensure the maximum affordable basis prefix also maximizes rank within stated budget. Continue counting attainable rank regardless of budget. Reject invalid candidates, cost/budget/width violations. No actual experiment or database access.
* **Prediction and observed:** Before running, predicted exhaustive subset reference agreement on attainable rank, maximal affordable rank and minimal cost at that rank. 120/120 seeded cases (seed 20261216; 5,007 subsets; SymPy 1.14.0) matched in 2.777 s. Final local implementation blob 8fe71a69691c2634eac976935c4a709039c37a49, tests blob da8bbf8cae3402b0415e09863eec4051601581b1; 56/56 R7 tests passed in 0.17 s (13 new) after whitespace normalization and exact blob reconciliation. Rational rank/certificate reference repeated on final blob: 242/242 matched. Python 3.13.5, same developer synthetic controls; not independent scientific review.
* **Limits:** Exact rational linear design, bounded row/column and coefficient sizes, positive additive stated costs and freely combinable feasible supplied candidates. No claim of physical intervention feasibility, measured costs, noisy/nonlinear models, non-additive or mutually exclusive experiments, or proof of model truth. Generalized experiment design is a separate capability; do not broaden guarantees beyond these assumptions.
* **Who:** GPT-6.2. Candidate only, no frozen/default/referee changes, no new branch; preserve active hosted regressions.


Hosted compatibility follow-up: Python 3.10 and 3.11 in run 49382335989 both stopped with 862 passed, 10 skipped, two failures: generated module register drift and orphan-module detection. The exact generated register is already captured in parent 3b38bac; the documentation used dotted import names rather than full repository-relative file paths. Added full-path links for both named modules, preserving zero orphan debt and strict original tests. No changes to the test gate, ceiling, thresholds or frozen files. Success of the successor still requires its own CI.

## R7.2 zero-cost observations and cost-prefix verification (14 December 2026)

* **Root cause:** Positive-only costs unnecessarily excluded legitimate free observations, and planner outputs lacked a separate optimality check. Correctable limitations, not external blockers.
* **Correction:** Permit bounded nonnegative integer costs, preserve rejection of negative/bool costs. Verify proposed plan with a distinct integer rank algorithm (denominator clearing, cross-multiplication, gcd reduction), compute whole cost-prefix ranks to derive optimum rank and minimum cost, and check selected rows, indices, stated cost and budget. Accept optimal ties. This uses the linear matroid rank theorem, not a second invocation of the producer. No new scientific acceptance threshold.
* **Observed:** 71/71 local tests in 0.20 s, 15 new controls (zero budget/free rows, 12 forged-plan cases, verifier with producer disabled, invalid problems). Exact final local source blob ee13b826e631d6eb068e2de323bc06f0e747ac85 and test blob b73e52b3a29ad88d348d2dfa716453dee2f0a827. Seed 20261217 predicted exhaustive optimum and verification agreement: 160/160 matched, 4,972 subsets, 2.238 s; seed 20261215 repeated exact rank/kernel comparison 242/242, 0.902 s. Python 3.13.5, SymPy 1.14.0. Seed 20261218 maximum-size known-optimum design predicted and observed rank/cost (9,0), (12,6), (16,28), (16,28) at budgets 0,6,28,None. Four checks passed, verifier wall time 0.0504–0.0593 s on this local host; no general latency guarantee. Same developer controls, not independent review.
* **Limits and dependency classification:** Exact bounded rational linear design, nonnegative additive integer stated costs, independent/free combination assumptions. Verify mathematical feasibility only; no physical feasibility, real measured cost, nonlinear/noisy or general constrained optimization claim. Separate future capabilities, not defects within the explicit model. No full local repository or pinned quality tools. External review and hosted checks are blockers for integration/certification, not a ban on independent research.
* **Who:** GPT-6.2. Existing corrective branch now f90de69; this new proposal remains a successor candidate while CI runs. No frozen changes, new branch, scientific default or master merge.


## R7.3 shared setup costs and incompatible measurements (14 December 2026)

* **Reason:** The R7.2 additive/free-combination model cannot handle shared setup costs or mutually exclusive experiments; ordinary matroid greedy can be suboptimal with conflicts. The owner directed correction of implementation limitations before dependent extensions, not universal blocking by external prerequisites. The exact R7.2 source and test blobs matched fc7a460, 71/71 rerun in 0.18 s, no new defect found within its declared scope.
* **Implementation:** Bounded depth-first exact independent-subset search on rational projected measurements with one optional setup ID per row, one-time group charge and undirected conflict pairs. Rank maximization, then minimum total cost, minimum row count and lexicographic tie break. Feasible achievable rank ignores budget only. Nonnegative costs and downward-closed pair-conflict feasibility justify skipping dependent rows. Verify by enumerating all conflict-free subsets and independent integer rank on original augmented designs; no producer call. Validate group indices, bounds, duplicate/self conflicts, types and budget. No new scientific acceptance threshold or default route.
* **Prediction and observed:** Expected complete objective/rank agreement with exhaustive SymPy reference. 94/94 focused tests passed in 0.24 s on Python 3.13 (23 added). Seed 20261219: 120/120 reference cases matched in 0.9184 s with SymPy 1.14.0; 3,392 possible subsets, 1,822 feasible. Structured maximum-dimension case 32x16 base, 10 candidates, five shared setup groups: predicted and observed affordable rank 10, cost 6, feasible rank 16; plan 0.0116 s, verify 0.1694 s, same local host only. Exact source blob 1570cb07939ed2813cbc936879baf23ec418c3d0, tests blob 8794089969740e1daa17a020317cfd9072da0fa5. Same-developer development evidence, not independent review.
* **Scope:** Ten candidates cap bounds enumeration to 1,024 subsets; general constraints, large-scale search, multiple setup groups per measurement, arbitrary nonmonotone costs, physical feasibility and noisy/nonlinear models are not supported. No general timing or bug-free claim. Prior f90de69 active CI preserved; hosted verification and independent review remain blockers for integration/certification. No new branch or frozen changes.
* **Who:** GPT-6.2.


## R7.3 resource-constrained branch-and-bound and capacity bounds (14 December 2026)

* **Root cause:** Ten-candidate enumeration, one setup per row, and pairwise conflicts alone were unnecessarily restrictive. A subsequent local expansion exhausted its 1,024-node allowance on tight capacity despite simple known optimum. The prior turn's repository publication did not complete; recover exact tested bytes rather than asserting a prior commit exists.
* **Correction:** New opt-in plan_resource_rank_extension and verify_resource_rank_extension, up to 32 candidates/setup groups/resources, multiple setup IDs and additive capacity restrictions, exact rational projected producer and integer original-matrix verifier. Rank upper bound relaxes conflicts; a further valid bound counts how many cheapest resource usages fit each remaining capacity. Optimistic cost and index bounds preserve objective. Nonnegative costs, nonnegative usage, and downward-closed feasibility justify independent-subset search. Node exhaustion raises explicit RankSearchLimitError, not an optimal result. The old constrained API remains intact. No loosened checks or default changes.
* **Observed:** Recovered local source f3036f96b009e8e685568918c6e27f3b9968b720 and tests 185309977f7dfe509358f0f661ca0e6c33081f9d, uploaded both blobs and verified byte-exact Git identity. Actual rerun 118/118 passed in 0.36 s on local Python 3.13 (24 more than d855e4b). Prior reference record seed 20261220, 240/240 agreement, 7933 possible subsets, 2076 feasible, SymPy 1.14.0. Tests explicitly include resource capacities 0/3/8/16 and 32 rows/candidates, 16 columns, zero budget and 1024 nodes, free usage, forged plans, invalid inputs, solver-disabled verification and exhaustion. Same developer controls, not independent review. This is not a complete hosted suite.
* **Remaining scope:** Bounded combinatorial search can still exhaust even on valid inputs; no universal scalability claim. General prerequisites/minimum-resource or nonmonotone costs violate downward closure and are not supported. Shared pruning means the verifier is algorithmically distinct, not fully independent. Resource measurements and physical feasibility are supplied assumptions. No scientific or production certification. CI, owner adoption and independent review remain separate blockers.
* **Who:** GPT-6.2. Candidate only until exact-head CI; keep existing corrective branch and PR #90.


## Conflict-clique bound for R7.3 — 14 December 2026

* **Root cause:** Rank and resource bounds alone ignore joint conflicts among future candidates. Actual producer exhausted 1,024 nodes on structured 32-candidate cases with four and eight disjoint cliques; two-clique case completed.
* **Correction:** Greedily partition the available graph into genuine cliques (each new vertex must conflict with every member); each clique permits at most one additional row, hence an admissible rank upper bound. Intersect with existing bounds in both producer and verifier. A path is not a clique. Preserve hard node limits and explicit exhaustion. The former one-node verifier exhaustion fixture now validly proves the optimum at the root; retain a positive test for that behavior and replace the exhaustion fixture with a zero-budget two-independent-row case requiring discovery of feasible rank beyond the supplied plan.
* **Observed:** 123/123 tests passed in 0.58s, five added cases; 240/240 exhaustive reference comparisons repeated on the final solver (seed 20261220, SymPy 1.14.0, 7,933 possible subsets, 2,076 feasible, 1.067s). Three structured 32-candidate clique partitions verified correct optimum under 1,024 nodes. Exact source blob 91490285179d81728215c8c5bf7d91f9717d37c4 and test blob 9cd8eec83d92fef43db3520d85ae5978bbebac20 match local files. Same developer evidence, not independent review. No blanket scalability, physical feasibility or general constraint guarantee.
* **Limits:** Worst-case combinatorial search, non-downward-closed feasibility, resource scheduling and unmeasured costs remain outside the bounded model. Shared bounds are not independently validated by running the producer and verifier alone; small exhaustive references provide additional checks. No change to frozen safeguards, defaults, thresholds or promotion.
* **Who:** GPT-6.2.


## R7.3 common-mode pruning verification correction (14 December 2026)

* **Root cause:** Producer and verifier shared three pruning helpers. Injecting invalid capacity/conflict upper bounds or suppressing objective improvement caused old verifier 754c101 to certify the producer's incorrect plan: all three negative tests failed with false acceptance. This demonstrates a common-mode fault hazard, not a naturally occurring wrong result from the unmodified bounds.
* **Correction:** Implement verifier-specific clique extraction (reverse-order maximal-clique extraction), cumulative capacity bounds and per-cardinality optimistic objective scores. Preserve original-matrix integer rank and feasibility/cost recomputation. Share input validation, not producer pruning functions. Explicit exhaustion remains. No default change.
* **Observed:** 158/158 local tests passed in 0.69 s on Python 3.13.5, including 35 additions: three deliberate producer-bound mutations (previous verifier false acceptance; new verifier rejects all, even with all producer helpers forbidden) and 32 seeded exhaustive six-candidate two-column determinant-oracle cases. 240/240 SymPy comparisons repeated in 0.982 s, 7,933 possible subsets, 2,076 feasible. Exact implementation blob 5dc59d3c9fc926ecfff24cccec1e19ee391cff21 and test blob 589acbbaabc94dbc2606d38aa38e532a1225df52 match local files. Same developer tests; no independent scientific certification. Algorithmically separated implementations still rely on the same mathematical assumptions.
* **Remaining:** Explicit 32-candidate/node bounds, unsupported general prerequisites/scheduling and nonmonotone costs, physical feasibility and measured costs. Do not equate correctness in tested scope with absence of all limitations. Hosted CI and external review are separate blockers. Keep existing corrective branch; no frozen, scientific threshold, referee or master changes.
* **Who:** GPT-6.2.


## R7.3 — prerequisite verifier search budget and propagation (14 December 2026)

* **Root cause:** Raw subset-count preflight rejects structurally tractable dependency chains before examining feasibility.
* **Correction and evidence:** R7.3 prerequisite-verifier closure propagation (2026-12-14): replace the preflight raw subset-count refusal with independent bitset transitive-closure branching. Including a candidate forces all ancestors; excluding it forces all descendants. The branches partition feasible closed subsets; monotone conflict and nonnegative capacity violations are safely rejected. The verifier retains original-matrix integer rank, budget-independent achievable rank and exact cost/cardinality/index objective, without invoking producer ordering or pruning (input graph validation remains shared). Count each visited decision node against the existing explicit bound; exhaustion still raises. Prediction before the isolated test: enumeration matches brute-force masks and both 32-candidate dependency chains fit 65 nodes but exhaust at 64. Observed: 1,000/1,000 randomized exhaustive set comparisons, 196,630 raw masks, both chains with 33 closed subsets at 65 nodes and explicit exhaustion at 64. These are isolated same-developer helper tests, not a full checkout or independent review. Added 42 repository regression cases pending hosted execution. Worst-case exponential complexity remains, particularly for sparse prerequisites; node counts are not directly comparable with the former theoretical subset bound. No defaults, frozen files, scientific thresholds or promotion changes.
* **Who:** GPT-6.2.

## R7.3 — generalized selection and explicit infeasibility (14 December 2026)

* **Root cause:** Positive DAG prerequisites and upper resource capacities alone cannot represent disjunction, negative conditions, mandatory rows or minimum usage.
* **Correction and evidence:** R7.3 generalized Boolean selection and minimum resource usage (2026-12-14): experimental additive APIs plan_logic_rank_extension and verify_logic_rank_extension, using CNF signed literals +/-k (candidate k-1). They support conjunction, alternatives, conditional exclusion, mandatory choices, resource lower and upper bounds, shared setup costs and budgets; zero-rank rows are retained when required. An empty clause is malformed; contradictory valid clauses and budget-infeasible problems raise RankConstraintInfeasibleError in the planner, and the verifier rejects any claimed plan. The forward producer uses prefix feasibility and rational basis rank; the reverse verifier uses bitmask conditions, original integer-matrix rank and recomputed cost. Input validation is shared. The exact existing objective and explicit exhaustion are preserved. Local isolated tests: 97/97 passed, including 80 seeded exhaustive determinant-oracle problems (11,840 raw masks), malformed and infeasible inputs, tampering, a producer fault-injection control and 32 mandatory measurements solved at 65 visited nodes but exhausted at 64. Tested source and regression body FNV-1a fingerprints: 16989189d103a5c1 and ad148d33edbb8b8b. Ten reconstructed existing helper definitions matched fingerprints of the pinned parent. Direct full-checkout clone failed due to DNS; full hosted lint, type and regression tests remain unverified. Worst-case exponential complexity, physical/temporal scheduling, nonmonotone costs and measured-resource calibration remain out of scope. CNF expresses selection, not execution order. No frozen files, scientific defaults, acceptance thresholds or governance changes.
* **Who:** GPT-6.2.

## R7.3 — separate existing and optional pivot variables (15 December 2026)

Exact-head hosted run 49401005231 on f2c484a: Python 3.10 and 3.11 test jobs passed; 3.12 stopped at the full-package mypy baseline (apedp_dyn 27 findings, limit 25). Three findings in identifiability_geometry.py at lines 237, 398 and 504 arose from reusing an integer loop variable for an optional pivot lookup. Rename only the existing-basis loop index in all three functions; retain the pivot lookup and None guards unchanged. Prediction: remove the three assignment findings without altering rank or selection results; hosted confirmation pending. No baseline increase, suppression, scientific default, frozen plan or governance change. GPT-6.2.

## R7.3 — forced Boolean and resource assignment propagation (15 December 2026)

R7.3 Boolean-search forced assignment propagation (2026-12-15): the prefix/reverse enumerators previously branched even when clauses, conflicts or resource bounds forced a choice. Producer now propagates unit clauses, conflicts and per-variable lower/upper resource implications to a fixed point using sets. The independent verifier probes both tentative assignments against its bitmask feasibility predicates; rejects contradictory branches and forces the only possible assignment. Both preserve the complete feasible selection set (including dependent rows), exact objective, and explicit node-limit failure; a node now counts a propagated decision state, not each forced assignment. Prediction before isolated reference run: both enumerators match brute force and six structured 32-candidate cases resolve at one node; genuine branching at limit one raises. Observed: 1,500/1,500 exhaustive selection-set comparisons over 153,450 masks, no duplicates, six root-only cases (mandatory, reverse chain, minimum, maximum, conflict and contradiction), and both exhaustion controls passed. Exact replacement helper source FNV-1a 86150247cc1e2c40, SHA-256 97f4da63e3b393cb76edf292c1bb06a0f19388da4a89e1d9a912cafc05adc1e0. Five new parametrized repository controls plus revised mandatory/exhaustion control, pending hosted execution. Local tests exercised the two helpers, not the full repository; clone remains unavailable (DNS). Worst-case exponential feasible-set enumeration and extra work per propagated node remain limitations; no general speed guarantee. No scientific defaults, frozen files, thresholds or governance changes. GPT-6.2.

## Stage consolidation — preserve both validated development histories (16 December 2026)

Consolidation candidate (2026-12-16, GPT-6.2): owner directed reconciliation into stage. Preserve all history of corrective head 975c09a (34 commits beyond stage 393cbf5) and integration head 5d79c47 (PR #92, three commits beyond the same stage). Use the exact newer identifiability source blob 85908b98aa906eb5f89967c1f7c49842c8e2712b and test blob 7495c715b3e431618698a4ddcccd7d0961f70ef3, which retain all 33 previously named function/class definitions detected and all 60 previous named test/helper definitions, with nine additional named tests; this inventory check is not semantic equivalence or independent review. Preserve the older counterfactual memory, isolated parser, workflow failure diagnostics and their tests, both documentation histories, and the previously generated 566-module register (516 referenced, 50 unreferenced) because both modules are retained; add the newer canonical documentation row. New R7.3 objective/budget bounds, traversal and duplicate pruning are experimental. PR #92 reports 365 targeted tests and all four workflows passed on its validation branch; the old corrective head passed its four workflows and all three Python legs. These are parent-specific results, not validation of the combined tree. Prediction: combined hosted gates pass without weakening any safeguard; pending exact-head CI and review. Temporal scheduling, nonmonotone costs, measured cost calibration, general combinatorial scaling and external scientific/governance requirements remain open. No default route, scientific threshold, frozen file, trustee signature or master change authorized. Do not merge validation-only run branches or delete any refs until preservation and integration are verified.


## D-54 Harden unfrozen safety, referee, governance, QAOA, and Rust kernel safeguards (audit remediation)

* **Where:** eleven unfrozen source files remediated (reconciled cleanly onto `origin/stage` `bb64fe8e` on 21 December 2026 with zero source-file overlap), pinned by three new regression suites (`tests/test_audit_referee_security_fixes.py`, `tests/test_audit_physics_pde_ode_fixes.py`, `tests/test_audit_quantum_rust_video_fixes.py`) and updated Rust unit tests:
  * `apedp_dyn/robotics/cbf_certificate.py` (`CBFQPCertificateAssumptions`, `_project_norm_ball`, `solve_cbf_qp`)
  * `apedp_dyn/biophysics/alchemical_fep_gateway.py` (`zwanzig_free_energy`, `bennett_acceptance_ratio`)
  * `apedp_dyn/epistemic/lean_universal_bridge.py` (`_ast_symbol_locals`, `_liberal_parse_formula`)
  * `apedp_mmlm/quantum_discovery.py` (`MMLMQEDProposer`, `ZXDiagram.extract_circuit`)
  * `apedp_dyn/pde/referee.py` (`PdeReferee`, `_compute_holdout_diagnostics`, `_check_thermodynamic_arrow`)
  * `apedp_dyn/epistemic/high_dim_pde.py` (`_build_result_from_rust_json`, `_validate_holdout_ratio`, `_split_and_smooth_snapshots`, `tikhonov_smooth_trajectory`, `adjudicate_high_dim_pde_discovery`)
  * `apedp_dyn/ode/referee.py` (`OdeReferee`, `_no_looser_floor`)
  * `apedp_referee/trial_ledger.py` (`CandidateTrialLedger`, `compute_deflated_sharpe_ratio`)
  * `apedp_referee/universe.py` (`_find_stale_runs_indexed`, `_asset_columns_map`, `panel_assets`, `_assert_no_duplicate_columns`, `mask_stale_bars`)
  * `apedp_dyn/epistemic/governance.py` (`GovernanceVerificationResult.has_quorum`, `verify_governance_manifest`, `enforce_preregistration_governance`)
  * `rust/apedp-kernel/src/rime/high_dim_pde.rs` (`eval_jet2_neural_pde_operator`, `eval_fokker_planck_ou_operator`, `compute_jet3_pde_loss_and_grads`)
* **Root cause:** a repository-wide audit (9 December 2026) found fail-open, biased, or panic-prone paths across unfrozen modules: IEEE-754 `NaN`/`Inf`/overflow bypassing CBF checks and single-agent box clipping exceeding `v_max`; BAR double-counting `ln(n_f / n_r)` when `n_f != n_r`; raw `sp.sympify()` executing Python attribute/method calls in the Lean bridge; `MMLMQEDProposer` prepending classical brute-force HUBO optima / top-8 masks and running 1-bit classical hill-climbing while `ZXDiagram.extract_circuit` assumed `len(cross) == 1`; PDE/ODE referees fabricating diagnostics (`0.0`/`10.0`), accepting loosened floors, skipping holdout burns, misclassifying negative `worst_r2`, rejecting stabilized 4th-order Kuramoto-Sivashinsky PDEs alongside backward-heat equations, silently falling back `frozen_holdout_r2` to `r2_dev`, dropping `holdout_ratio`, and applying two-sided Tikhonov smoothing across train/holdout boundaries; `CandidateTrialLedger` lacking a tamper-evident chain / `fcntl.flock` disk reload / scale-invariant `min_var` / positive `annualization_factor` validation and counting `equation_discovery` trials in strategy DSR; `mask_stale_bars` colliding on asset prefixes (`ETH` vs `ETH_PERP`) and duplicate bar/column labels; governance accepting `quorum_threshold <= 0`, Sybil duplicate public keys, empty transparency logs as verified, unregistered log trustees, and mismatched `spec_id`; and Rust Jet2/FP/Jet3 operators panicking on `h == 0`, overflowed sizes, or mismatched parameter slice lengths.
* **What was done and why:** hardened all 11 unfrozen files to fail closed, removed the unequal-sample BAR bias and QAOA brute-force smuggling, preserved zero-dependency `apedp_referee` isolation and exception/line ceilings, and left all 11 byte-pinned frozen files untouched (`apedp_dyn/qed/qaoa.py`, `claim_ladder.py`, `trading_signals_sandbox.py`, `rust/apedp-vqc/src/lib.rs`, `jetflow_video/model.py`, `novelty_adjudication.py`, `llm_proposer.py`, `smt.py`, `contrast_confirmation.py`, `vouching_v2.py`, `vouched_route_v2.py`) per D-4 / `AGENTS.md §1.5`.
* **Expected:** every fixed path fails closed on adversarial/degenerate inputs, preserves all 466 frozen-plan pins across 36 plans and referee boundary isolation, and passes Ruff/mypy/Rust/Python regression suites.
* **Observed:** reconciled onto `bb64fe8e` on 21 December 2026; verified alongside D-55 below.
* **Who:** Antigravity remediation swarm (9 December 2026), reconciled onto `origin/stage` by Gemini Neon (XHigh) (21 December 2026).
* **How to change it:** do not reintroduce raw `sp.sympify`, classical brute-force HUBO/argmin prepending or 1-bit hill-climbing in QAOA arms, `NaN`/overflow fail-open CBF paths, the `ln(n_f / n_r)` BAR bias, acausal smoothing across train/holdout splits, or loosening of canonical thresholds. Addressing any of the 11 byte-pinned frozen files requires a new unpinned v2 module, a new preregistered plan, or an explicit re-measurement with its record per D-4 / `AGENTS.md §1.5`.


## D-55 Close PR #90 CodeQL ReDoS and stack-trace exposure alerts without touching frozen files

* **Where:** `apedp_dyn/safety.py` (`_is_plain_name`, `plain_names`, `_scan_pde_identifiers`, `safe_parse_pde`), `apedp_dyn/ui/route_endpoint.py` (`_confirmation`, `route_reading`, `series_reading`, `confirm_request`), and `tests/test_audit_referee_security_fixes.py`.
* **Root cause:** GitHub CodeQL on PR #90 (`bb64fe8e`, check run `155466497327`) failed on 3 open alerts: two high-severity `py/polynomial-redos` alerts in `apedp_dyn/safety.py` (`line 361`: `_PLAIN_NAME.match(name)` evaluated before `len(name) > MAX_NAME_LENGTH`; `line 900`: `re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", s)` backtracking quadratically on repeated ASCII letters with no `(`), and one medium-severity `py/stack-trace-exposure` alert flowing from `apedp_dyn/ui/route_endpoint.py:194` through `physics_endpoint.py` to `apedp_dyn/ui/server.py:295` (returning `f"{type(exc).__name__}: {exc}"` in an HTTP response). `apedp_dyn/ui/server.py` is pinned by the v1.18 freeze record, whereas `safety.py` and `route_endpoint.py` are not pinned by any frozen digest.
* **What was done and why (21 December 2026):** replaced `_PLAIN_NAME.match()` with an O(n) length-first ASCII helper `_is_plain_name()` and replaced the two `re.findall()` calls in `safe_parse_pde()` with a single-pass O(n) scanner `_scan_pde_identifiers()` with identical identifier semantics and zero regex backtracking. In `route_endpoint.py`, logged exception details server-side via `logging.getLogger(__name__).warning(..., exc_info=True)` and returned static user-safe error messages in `_confirmation`, `route_reading`, `series_reading`, and `confirm_request`, keeping `apedp_dyn/ui/server.py` and `exception_hygiene_baseline.json` counts unchanged.
* **Expected:** linear-time rejection of 100k-character `'A'` inputs in `plain_names` and `_scan_pde_identifiers`, zero raw exception text in UI endpoint responses, all existing safety and UI tests passing, and zero frozen-plan digest mismatches.
* **Observed:** verified locally on `bb64fe8e` via `test_formula_and_name_safety.py`, `test_dyn_ui_route_endpoint.py`, `test_proposed_evidence_route.py`, `test_audit_referee_security_fixes.py`, `test_dyn_exception_hygiene.py`, and full quality/regression suites; hosted CodeQL rerun pending push to `stage`.
* **Who:** Gemini Neon (XHigh), 21 December 2026.
* **How to change it:** never reintroduce unanchored or overlapping quantifier regexes on caller-supplied strings in `safety.py`, and never interpolate raw `exc` strings or tracebacks into HTTP response dictionaries in `apedp_dyn/ui/`.


## D-56 Wick-renormalized nonlinear stabilizers, fault-tolerant adaptive e-processes, and zero-axiom Lean 4 proofs (experimental, not in force)

* **Where:** `apedp_dyn/proposers/wick_stabilizer.py`, `apedp_dyn/epistemic/fault_tolerant_eprocess.py`, `lean_checked/ApedpChecked/WickStabilizerThreshold.lean` (plus `lean_checked/ApedpChecked.lean`, `lean_checked/Audit.lean`, `lean_checked/axiom_audit.json`), `scripts/study_wick_and_real_data.py`, and `tests/test_wick_stabilizer_and_eprocess.py`.
* **Root cause:** Linear weak-form differential discovery (`differential_form.py`) cannot express nonlinear OOV ODEs such as `tanh`, logistic, Langmuir, or `sech`/`sech^2` solitons, while naive nonlinear weak-form substitution `Y^k` introduces both systematic `O(sigma^2)` bias (`E[Y^2] = f^2 + sigma^2`) and heteroscedastic Gram-matrix bias (`Var(W_3) >> Var(W_1)`). Separately, adaptive sequential experimentation using fixed-sample p-values inflates Type-I error well above `alpha` under peeking/early stopping (reproduced at 37.1% for nominal 5% and 10.5% for nominal 1%).
* **What was built and why (21 December 2026):**
  * **Wick-TLS (`wick_stabilizer.py`):** pointwise Wick-Hermite/Appell monomials `W_k(Y)` + exact 6-point Gauss-Legendre linear/not-a-knot cubic-spline quadrature projected linearly back to sample weights (preserving pointwise Wick unbiasedness and exact Gaussian PSD analytical Wick covariance `Sigma_M`), whitened generalized eigenvalue solve `(M^T M) c = lam * Sigma_M c`, noise-floor clamping (`max(lam, 1.0)` when `sigma > 0` so overfitting below noise yields zero reward), multi-scale Renormalization-Group drift penalty (`rg_scale_drift`), and a degenerate-factor guard rejecting trivial mean-offset cancellations `(a + b*y)*y' = 0`.
  * **Fault-Tolerant Adaptive E-Process (`fault_tolerant_eprocess.py`):** anytime-valid Gaussian LR (preserving exact unclamped `log_wealth` via `gaussian_lr_log_evalue` with float64-only upper cap `exp(700)` and no `-700` lower floor) and Hoeffding bounded-loss e-processes (`paired_loss_evalue`, failing closed with `ValueError` when `|d| > scale_bound`) with a SHA-256 fresh-ancilla firewall refusing development or duplicate confirmation observations, exact Gaussian minimax code-distance and logarithmic depth-`D` round bounds under correlated systematics `rho` and offset drift (rejecting non-finite `delta`/`rho`/`offset_sd`), expected-log-growth point selection (validating shapes and `sigma > 0`), and a `ThresholdoutSyndrome` channel (DP-bounded leakage `|dev - hold| <= T + gamma + xi`; requires caller sensitivity calibration).
  * **Formal Lean 4.24.0 kernel-checked proofs (`lean_checked/ApedpChecked/WickStabilizerThreshold.lean`):** 45 new theorems added to the repository's official `lean_checked/` core (expanding it from 39 to 84 kernel-checked theorems, audited by `scripts/check_lean_checked.py --check --require-lean` with Lean 4.24.0 after fixing its `cwd=PROJECT` toolchain lookup, ZERO custom axioms, ZERO warnings, **4 new / 16 total** axiom-free theorems — 12 pre-existing in `Dim`/`Tracker`), including `wick0..4_unbiased`, `naive_sq_strictly_biased`, `cross_split_unbiased`, `wick_stabilizer_vanishes`, scalar second-moment `whitened_gram_strict_min` (not matrix whitening or rank-3 PSD covariance), `adaptive_opt_stopping`, `adaptive_ville_ineq`, union-bound `ft_threshold_suppression` (assuming `stepErrs[i] <= r^m` and `D * r^m <= alpha`, not Chernoff decay), and `more_rounds_preserves_threshold`.
* **Observed:** On 10%-15% noisy OOV nonlinear laws (`langmuir`, `sech2_soliton`, `sech_soliton`, `logistic`; 5 seeds/level, **oracle true support** via `_solve_subset`), `wick_tls` cut median relative coefficient error by `3.29x-85.2x` vs `naive` and `2.22x-83.2x` vs unwhitened `wick_svd` (Langmuir 10%: `3.23174` / `3.15477` -> `0.03794`; `sech_soliton` 15%: `0.32659` -> `0.02739`; `sech2_soliton` 10%: `0.08717` -> `0.0092`; `logistic` 10%: `0.04814` naive / `0.03248` `wick_svd` -> `0.01464`, i.e. `2.22x` vs `wick_svd`, `2.63x` at 15%), while returning `1*y' = 0` (`lam = 0.6827`, `gap_ratio = null` JSON-safe) on pure noise. Honest limits: on `tanh` (`0.02493`/`0.04148` at 10%/15%), `wick_tls` is comparable to `naive` (`0.01637`/`0.04329`) and slightly worse at 1% noise on `tanh`/`logistic`/`sech2`/`sech`; blind top-3 support recovery is poor on several laws (`langmuir`: **`0/5` top-1 and `0/5` top-3 at every noise level including 0% noise**, vs `naive` `5/5` top-3 at 0%; `tanh` 1%/5%: `1/5` vs `5/5`, `1/5` vs `4/5`; `logistic` 10%/15%: `1/5` vs `4/5`, `0/5` vs `3/5`), beating `naive` on blind support only on `sech2`/`sech` (5%-15%). `cross_split` mode flags covariance diagnostics (`whitened_eigenvalue`, `gap_ratio`, `window_z_scores`, `max_abs_z`) as `None` (`covariance_valid=False`) rather than emitting invalid diagonal-covariance values. Under 1,000-trial adaptive peeking (`T=200`), fixed Z-tests failed at `37.1%` (`alpha=0.05`) and `10.5%` (`alpha=0.01`) while `AdaptiveEProcess` held `2.6%` and `0.5%`, achieving `100%` power in median `2.0` adaptive queries vs `9.0` random queries. On real experimental physics datasets (in-distribution development data): Kepler's 8 planets (homoscedastic `sigma=0.005`, `max_terms=2`) recovered `#1 power_law` `0.364294*x**(1.49904)` (`RMSE=0.01603`, `lam=2.2223`); Leavitt's 26 Cepheids (`max_terms=2`) recovered `#1 1*x*y'' = 0` (`lam=1.3123`); Bertozzi (1964) rejected Newtonian kinematics (`d^2=23250.58`; exact unclamped Gaussian log-LR sum `~+11,650`, previously reported as `+2112.72` due to `+700`/step clamping on Runs 4 and 5). **Pre-run prediction P3 misses:** (1) Langmuir (1918, `discover_wick_stabilizers` run with `sigma=0.5` vs `~2.58` scatter) did **not** place rational Langmuir in top-3 (`#1 -13.96 + 1*x*y' = 0` Temkin `RMSE=2.5935`, `#2 -1270 + 1*x*y*y' = 0`, `#3 -31.58 + 0.1933*y + 1*x*y' = 0`; in-sample Langmuir reference fit `RMSE=2.5836` now emitted explicitly; `d^2=24.327` passive -> `157.30` with `p=500`); (2) AME2020 real experimental nuclear binding energies (`2,550` nuclides, `sigma=None` so odd-even staggering inflates noise): valley of stability (`256` pts, `lam=0.619`) peaks at `A=19.1` (`z=+3.366`), predicted `A~56` absent from top-5; Sn `Z=50` (`35` isotopes, `lam=1.529`) puts `N=82.8` at **`#4` of 4** (`z=+1.666 < 2σ`; `#1` is `N=56.6, z=+2.226`); Pb `Z=82` (`38` isotopes, `lam=0.431`) puts `N=126.8` at `#1` only at **`z=-1.392 < 1.4σ`** (noise-level).
* **Limits & governance:** Experimental development work only (in-distribution `development/` tables + 11 hardcoded ODE families; module `alpha=0.01` defaults must move to a named spec entry before promotion); no default discovery route, referee threshold, or frozen file was modified (`AGENTS.md §1.5`). Scalar 1D differential stabilizers remain limited to the 13-term exact-divergence library; promotion to any route in force requires an independent cold-reviewed blind preregistration with OOD/red-team arms (`AGENTS.md §1.6`).
* **Who:** Gemini Neon (XHigh), 21 December 2026; audit-remediated by `d56-fixer` / Gemini Helium (XHigh), 21 December 2026.
* **How to change it:** Preserve zero-axiom Lean 4 verification (`classify() == "checked"`), linear projection of quadrature weights onto pointwise Wick monomials (never apply nonlinear splines before squaring), noise-floor clamping (`lam >= 1`), and fresh-ancilla observation refusal.


## D-57 Operational discovery package (`apedp_dyn/operational_discovery/`) and 67-theorem Lean 4 `OpDisc` proofs (experimental, not in force)

* **Where:** `apedp_dyn/operational_discovery/{__init__,protocol,profiler,contextuality,steering,referee,worlds}.py`, `tests/test_operational_discovery.py`, and `lean_checked/ApedpChecked/OperationalDiscovery.lean` (plus `lean_checked/ApedpChecked.lean`, `lean_checked/Audit.lean`, `lean_checked/axiom_audit.json`).
* **Root cause:** Testing whether an opaque symbol-equality agent (no `reset()`, no arithmetic priors, invariant to S-box bijections and action permutations) can separate projective quantum contextuality, reflexive finite-state steering, classical adaptive hidden-variable fakes, event-clocked/chaotic decoys, and irreversible sinks behind a strict SHA-256 proposer/referee boundary.
* **What was built and why (21 December 2026):**
  * **Recovered & repaired base (`protocol.py`, `profiler.py`, `contextuality.py`):** based on `python-builder`'s draft (not the weaker `8131d01c` step 532 draft). Fixed self-repeat burst exclusion from `trans_for_profile`, raised `bursts_per_action=12`, added `fresh_round_emitter` round isolation, removed `rhs_b[i] ^= 1` witness fabrication (`witness=None` when consistent classical data lacks violation margin), and added strict non-ruin Kelly stake cap `0 < lam < s/(s-1)` (`max_stake_ratio=0.95`).
  * **New modules (`__init__.py`, `steering.py`, `referee.py`, `worlds.py`) & Arm 1a–3d tests:** `referee.py` imports only `protocol.py` (strict `AGENTS.md §1.1` separation, zero `apedp_referee` imports), binds `symbol_map` bijectively onto `{0, 1}`, binds `matrix_a` incidence exactly to `cliques`/`variables`, binds `SteeringPlanner.fingerprint()` (hashing sorted `action_tables` and `mode_automata`) to the SHA-256 contract, and rejects Arm 3d context-signaling fakers via fresh post-commitment no-disturbance / boundary-persistence checks. `steering.py` enforces `max_modes` -> `STOCHASTIC_UNSTEERABLE`.
  * **Lean 4.24.0 `OpDisc` (`lean_checked/ApedpChecked/OperationalDiscovery.lean`):** 67 new pure Core theorems (total `lean_checked/` core: `84 -> 151` theorems, `16 -> 33` axiom-free = 12 original + 4 D-56 + **17 new `OpDisc`**, zero `sorry`, zero warnings, zero custom axioms) covering `F_2` dual-witness unsatisfiability, rational Farkas HV lower bounds, adaptive finite-horizon `AdaptiveHV` betting supermartingale & Ville soundness, passive blindness, and open-loop blind-plan null bounds.
* **Observed (independent verification by `opdisc-verify`, `AGENTS.md §1.6`):** `pytest tests/test_operational_discovery.py -v` **11/11 passed**, `ruff` 0 errors, `mypy` 0 errors, `check_lean_checked.py --check --require-lean` exit `0` (`151` theorems, `33` axiom-free). Measured arms: Arm 1a (`StabilizerState` Mermin-Peres, `alpha=0.001`) certified in `45` trials (`wealth=1022.85`, `viol=0.0`); Arm 1b (`fresh_round_emitter` CHSH `p=0.02`, `alpha=0.005`) certified in `180` trials (`wealth=211.87`, `viol=0.15`); Arm 1c (noisy Mermin-Peres `p=0.02`, `alpha=0.005`) certified in `55` trials (`wealth=216.90`, `viol=0.018`); Arm 2 (5 un-cherry-picked seeds) `main` = `39/40 = 97.5%` vs `enable_mode_tracking=False` ablation `26/40 = 65.0%` (`8/8` on seeds 13 & 15, `3/8`–`4/8` on seeds 11, 12, 14; random open-loop `0/8`); Arm 3a `0/50` false certs & `witness=None` at `eps=0.0`; Arm 3b `4/4` `UNCONTROLLABLE_CHANNEL`; Arm 3c (`seed=1`, `require_unseen=False`) `1/1` reachable & `2/2` `IRREVERSIBLE_UNREACHABLE`; Arm 3d `0/50` false certs on both `biased` and `uniform` fakers.
* **Limits & governance:** Experimental only; no default route, canonical spec, or frozen file touched (`AGENTS.md §1.5`). Remaining non-blocking notes: `audit_contextuality_contract` does not yet reject unlisted clique actions outside `set(witness.variables)`; `fresh_round_emitter` signaling loophole disclosed in `referee.py`; `contextuality.py` truncates nullity `> 14`; `AdaptiveHV` covers finite horizons and finite-support rational HV distributions; `bandit` was unavailable locally (run in CI). Promotion out of experimental requires a cold-reviewed `PREREG-*` and owner sign-off (`AGENTS.md §1.6`).
* **Who:** Recovered/authored by `opdisc-author` (with `opdisc-lean` static Lean check) and independently verified by `opdisc-verify`, integrated in main session by Gemini Helium (XHigh), 21 December 2026.
* **How to change it:** Preserve strict `referee.py` isolation (import only `protocol.py`), bijective `symbol_map` / exact `matrix_a` incidence checks, sorted-table `SteeringPlanner` fingerprinting, non-ruin Kelly cap, and zero-axiom Lean 4.24.0 verification (`151/151`).


## D-58 Step-0 distribution-free residue-stagger and cliff hunter (`apedp_dyn/structure_hunter/`) (experimental, not in force)

* **Where:** `apedp_dyn/structure_hunter/{__init__,contract,cliff_stagger,cliff_referee}.py` and `tests/test_cliff_stagger_blind.py`.
* **Root cause:** Smooth-curve + homoscedastic-Gaussian discovery (`wick_stabilizer.py`, `vouching_v2.py`) treats discrete lattice staggering and sharp structural breaks as noise, burying AME2020 nuclear magic shells (D-56: valley `A=19.1`, Sn `N=82.8` `#4/4` `z=+1.666`, Pb `N=126.8` `z=-1.392`) and forcing `M-34` extreme-residual checks to be dropped under non-Gaussian errors (`157 -> 28` kept laws). The first-principles redesign swarm (`#31`, `#32`, `#34`) audited and killed continuous operational quotients, passive causal-scar graphs, and premature nameless macros, selecting Step-0 stagger + cliff discovery ahead of curve fitting as Phase 1.
* **What was built and why (22 December 2026):**
  * **Strict `AGENTS.md §1.1` separation:** `contract.py` (stdlib only, SHA-256-sealed immutable contract + IEEE-754 row/coord hashes), `cliff_stagger.py` (Split-A proposer; zero `sigma`, zero physics/formula words), `cliff_referee.py` (isolated Split-B auditor importing only `contract.py`; enforces SHA-256, `config_digest`, distinct/non-overlapping axes, row+coord disjointness, and `min_side_n`).
  * **Statistical fixes from independent audit (`hunter-verify`, `#41`):** replaced odd/even splitting with seeded randomized 50/50 unique-coordinate splitting; replaced overlapping residuals (`lag-1 corr = -2/3`) and 2D double-counting with **disjoint stride-3 triple residuals** (exact i.i.d. exchangeability under white noise); replaced fixed `0.5`/`2/3` thinning factors with an **exact linear-design IRLS `_destagger_slice`** adapting to missing sites and slice-varying amplitude; matched `4 vs 4` dof (`smooth_cubic` vs `quad+hinge`/`quad+step`, fast convex `soft_l1` IRLS); treated skipped walk permutations conservatively (`ge += 1`, `eff_perm = 499`); unified `is_multi` handling (returning `INSUFFICIENT_POWER` instead of dropping slices or pooling into 1D); explicitly documented that certification uses exact Bonferroni `p <= alpha / M` (reported Vovk-Wang `e_value = 0.25 * p^{-0.75}` is informational).
* **Pre-run predictions (`#34`, `AGENTS.md §1.8`) vs Observed (hardened disjoint-triple build):**
  * **P-A (Full AME2020, 2,550 nuclides, opaque swapped/sign-flipped/shifted axes):** predicted certified 2D `(2, 2)` stagger (`E >= 100`) AND `>= 2` magic closures in top-5 `SLOPE_KINK` (`precision@5 >= 0.6`). **Observed (PARTIAL MISS):** 2D `(2, 2)` stagger **certified** at `p=0.00025`, `E=125.74`, `n=387` strictly independent triples; top-5 certified `SLOPE_KINK`s = `[('N', 80.0, p=0.00369, E=16.69)]` -> **`1/1` (`precision@5=1.00`)** (`1` closure, not `>= 2`; `0` certified `DISPERSION_SHIFT` flags).
  * **P-B / P-C (Honest abstention):** `Sn Z=50` (`n=35`), `Pb Z=82` (`n=38`), and `langmuir_table_ix.dat` (`n=10`) all returned **`INSUFFICIENT_POWER`** via general `2 * min_side_n = 24` floor (**PASS**).
  * **P-D (10 red-team null arms, `n=30` deterministic seeds each: `steep_tanh`, `steep_exp`, `smooth_x3`, `heteroscedastic`, `random_walk`, `ar1_0.7`, `missing_gap`, `chirp`, `white_noise_lat`, `smooth_2d`):** **`0/300` (`0.0%`) false `LEVEL`/`SLOPE_KINK`**, **`0/300` (`0.0%`) false `STAGGER`**, every arm **`CP95 = 0.095 <= 0.10`** (`report_share.py`: `HELD`), and **`25/30` (`83.3%`) `DISPERSION_SHIFT`-only hits** on pure heteroscedasticity (**PASS**).
  * **P-E (10% Cauchy corruption, 10 seeds):** **Honest misses recorded:** at `n=180` (~30 disjoint Split-B triples), `mod3 = 7/10`, `mod5 = 0/10` (`INSUFFICIENT_POWER`, `< 6` sites/residue); at `n=360` (~60 triples), `mod3 = 10/10`, `mod5 = 7/10` (3/10 cleanly abstained). `warped_step = 0/10` (10% Cauchy injects ~2.2 random jumps `> 2.0` into Split B, so increment-block shuffling becomes conservative; block boundaries also split `(+C, -C)` spike pairs) and `multislice_kink = 0/10` on `18×28` (`half_win=5.0` yields `~5.9` qualifying Split-B slices `< min_side_n=12`).
* **Limits & governance:** Experimental only; zero edits to `apedp_referee/`, canonical specs, or default routes (`AGENTS.md §1.5`). Remaining known limits: `split_records` hashes raw coords (relabeling changes split assignment); 1D `SLOPE_KINK` sign-flip assumes symmetric null errors; exact IEEE-754 hash prevents `-0.0` evasion (not `1e-15` perturbations); `alpha=0.05` stays caller-supplied until a cold-reviewed `PREREG-*` moves it into `specifications/discovery_checks_additions_v1.json` (`AGENTS.md §1.3, §1.6`).
* **Who:** Designed by `paradigm-auditor` / `first-principles` / `radical-skeptic`, built in main session (after `hunter-author` timed out on CLI prompts), independently audited by `hunter-verify` — Gemini Helium (XHigh), 22 December 2026.
* **How to change it:** Preserve strict `cliff_referee.py` isolation (import only `contract.py`), randomized unique-coordinate splitting (never odd/even), disjoint stride-3 triple exchangeability, matched-dof smooth-cubic baseline subtraction, and separate `DISPERSION_SHIFT` reporting.

## D-59 Target-agnostic `OBSERVATIONALLY_EMPTY` negative-space atlas and `ActiveProbeBridge` (`apedp_dyn/empty_space/`) (experimental, not in force)

* **Where:** `apedp_dyn/empty_space/{__init__,contract,atlas,atlas_referee}.py` and `tests/test_empty_space_atlas_blind.py`.
* **Root cause:** Curve-fitting discovery routes require a target column `y` and treat missing combinations as unlabeled gaps rather than structured exclusions, yet naive passive negative-space finders conflate sampling bias/correlation tails with physical forbiddenness (emitting false hard prohibitions on correlated variables such as AME2020 `(Z, N)` or censored observation quadrants). The first-principles redesign swarm (`#31`, `#32`, `#34`, `#47`) selected a target-agnostic passive atlas restricted to `OBSERVATIONALLY_EMPTY` / `DEPLETED_SOFT` / `UNCOVERED` / `ALLOWED` (never passive `FORBIDDEN_HARD`), paired with a fresh-ancilla `ActiveProbeBridge` for interventional disambiguation.
* **What was built and why (24 December 2026):**
  * **Strict `AGENTS.md §1.1` separation:** `contract.py` (stdlib + NumPy only, SHA-256-sealed immutable contract, typed tags `b:`/`i:`/`f:`/`s:`, canonical ordinal float normalization `normalize_record`), `atlas.py` (Split-A proposer + `query_region`, importing only `contract.py`), `atlas_referee.py` (isolated Split-B auditor + `ActiveProbeBridge`, importing only `contract.py`, `apedp_dyn.discovery_l2.report_share.upper_bound`, and `apedp_dyn.epistemic.fault_tolerant_eprocess.AdaptiveEProcess`; zero `atlas.py` or `apedp_referee` imports).
  * **Hardening from independent cold audit (`phase2-verify`, `#51`, Gemini Neon (XHigh)):** closed ordinal `int`-vs-`float` firewall bypass via `normalize_record` and distinct `bool` tags (`b:0`/`b:1`); fixed exact Clopper-Pearson lower bound at `k == n` (`1 - cp_upper_bound(0, n, c) < 1.0`, not `1.0`); sealed `AtlasConfig.alpha` into `config_hash`; applied Pearson's exact `rho_G = 2 * sin(pi * rho_S / 6)` Gaussian-copula mapping; hardened `query_region` (SHA-256/`REFUSED` guard, max-severity precedence, `REJECTED` ordinal fall-through to `ALLOWED`); returned `REFUSED (INVALID_CONTRACT)` on non-numeric/bool Split-B ordinals; populated Split-B `tail_diagnostics` even when `total_hyps == 0`; computed true `k_b` under low ordinal support; enforced `allow_repeat_coord=False` (including batch duplicates) and unknown-`region_id` `KeyError` before any probe invocation; and keyed discrete cells/region IDs by `canonical_value_tag`.
* **Pre-run predictions (`#47`, `AGENTS.md §1.8`) vs Observed (hardened build, `7/7` pytest, `ruff` 0, strict `mypy` 0):**
  * **P2-A (Permuted-label discrete parity & soft leak, `n=2000`):** 3-bit XOR **PASS**: `hard_empty=2/2`, `leak_soft=2/2`, `leak_empty=0/2`, `allowed_fp=0/4`. 2D 4×4 **PARTIAL MISS (honest power floor)**: `hard_empty=2/2`, `leak_soft=0/2`, `leak_empty=0/2`, `allowed_fp=0/12` (a 2% leak cell out of 16 cells has Split-B `19/245`, exact CP UB `0.1281 > 0.50 * L_base = 0.1127`, properly abstaining `UNCOVERED` rather than faking `DEPLETED_SOFT`).
  * **P2-B (Warped closed loop & two islands, `n=1200`):** Annulus **PASS**: `INTERIOR_HOLE=1` (`o2:interior_hole:0[0.30,0.70],1[0.30,0.70]`, `k_B=0`, `exp_lo=96.0`), `query_region(center) == "OBSERVATIONALLY_EMPTY"`. Two islands **PARTIAL MISS (copula rank-collapse geometry limit)**: `certified empty=2` (`0[0.00,0.50],1[0.60,1.00]` and `0[0.60,1.00],1[0.00,0.50]`, `k_B=0`, `exp_lo=34.2`), `ISLAND_GAP=0` because monotone empirical-CDF mapping collapses the metric gap between positively ordered clusters onto `(0.5, 0.5)` and merges 8-connected occupied bins into 1 component.
  * **P2-C (Red-team Gaussian copula `rho=0.9`, 30 seeds & censored quadrant, 20 seeds):** **PASS**: copula `false_empty_or_depleted=0/30` (`CP95=0.095 <= 0.10`), `tail_uncovered_seeds=30/30`; censored quadrant `EXTERIOR_COPULA_VOID=20/20`, `wrong_INTERIOR_HOLE=0/20`.
  * **P2-D (`ActiveProbeBridge` firewall, refutation, confirmation, null FPR):** **PASS**: `CONTRACT_TAMPERED` and `SPLIT_CONTAMINATION` (including `int`-vs-`float` ordinal equivalence and `allow_repeat_coord=False` batch duplicates) raised before any probe call (`calls == 0`); censored quadrant refuted in `12` fresh probes (`INTERVENTIONALLY_REFUTED`, `log_w=5.22`); empty discrete void and ordinal annulus hole both confirmed (`PROBE_CONFIRMED_EMPTY`, `50` probes, `hits=0`, `ub=0.0965 <= 0.10`); Bernoulli(0.05) null oracle `0/20` false refutations.
  * **P2-E (Real anonymized AME2020 `(u, v)`, 2,550 nuclides, zero target `y`):** **PASS**: `verdict=NO_EMPTY_SPACE_FOUND`, `INTERIOR_HOLE=0`, `EXTERIOR_COPULA_VOID=0`, `tail_diagnostics(UNCOVERED)=12` (`split_b=0`, `marg_exp=204.0/76.5`, `cop_exp_hi=0.45/3.12`).
* **Limits & governance:** Experimental only; zero edits to `apedp_referee/`, canonical specs, or default routes (`AGENTS.md §1.5`). Known limits: `max_ordinal_arity == 2`; ordinal proposer scans `k_A == 0` voids only (no `k_A > 0` soft ordinal scan yet); `suggest_probe_coords` pads inactive slots with `0`/`0.0` in mixed-column tables; pure rank-CDF mapping is blind to purely metric inter-cluster gaps along the diagonal.
* **Who:** Designed by `phase2-designer` (Gemini Helium (XHigh), `#47`), implemented & hardened in main session, independently cold-audited by `phase2-verify` (Gemini Neon (XHigh), `#51`), 24 December 2026.
* **How to change it:** Never add `FORBIDDEN_HARD` to passive verdicts; preserve strict `atlas_referee.py` isolation (no `atlas.py` or `apedp_referee` imports), `normalize_record` ordinal canonicalization before all hashing/firewall checks, exact Clopper-Pearson bounds (including `k == n`), `alpha` in `config_hash`, Pearson Gaussian-copula transform, and pre-probe firewall enforcement in `ActiveProbeBridge`.


## D-60 Generic symbolic-ODE interval Taylor-Picard compiler and calibrated minimax experiment planner (`apedp_dyn/interval_ode/`) (experimental, not in force)

* **Where:** `apedp_dyn/interval_ode/{__init__,interval_math,compiler,experiment_compiler}.py` and `tests/test_interval_ode_compiler.py`.
* **Root cause:** Rigorous validated ODE enclosures existed only for hand-coded physical systems (such as the diamagnetic pendulum in sibling `mag-grav`), while symbolic ODE candidate generators in `science` relied on floating-point RK4 point estimates that ignore continuous parameter uncertainty, wrapping blowup, and persistent sensor bias. Separately, exact minimax calibrated experiment design (`axiom_gtc.continuous_design`) had no automatic symbolic-ODE compiler bridge.
* **What was built and why (24 December 2026):**
  * **Directed-rounding interval arithmetic (`interval_math.py`):** fixed-point `S = 10**30` arbitrary-precision outward rounding with strictly outward IEEE-754 `to_float_bounds` (`math.nextafter`), fail-closed `inv`/`div`/`sqrt_iv`/`log_iv`, elementary `exp_iv`/`sin_iv`/`cos_iv`, and Taylor automatic differentiation (`series_mul`, `series_inv`, `series_sqrt`, `series_exp`, `series_log`, `series_sincos`).
  * **Generic symbolic-ODE compiler (`compiler.py`):** parses arbitrary symbolic RHS strings through `apedp_dyn.safety.safe_parse_expr` (`extra_symbols`), lowers both RHS and symbolic state Jacobian into DAGs, verifies Picard inclusion tubes, intersects naive Taylor enclosures with a rigorous **order-3 iterated-integral Lohner variational matrix enclosure** $M(h) \in I + h J_{\text{box}} + \frac{h^2}{2} J_{\text{box}}^2 + \frac{h^3}{6} J_{\text{box}}^3 M_{\text{tube}}$ (eliminating dissipative/oscillatory interval wrapping blowup that previously failed naive Picard covering on $x' = -k x$), and adaptively bisects continuous parameter boxes with exact non-overlap and volume-completeness checks (`enclose_parameter_box`).
  * **Calibrated minimax experiment compiler (`experiment_compiler.py`):** converts rigorous parameter-box trajectory hulls plus channel noise and persistent sensor bias bounds into integer-tick world tables, delegates to `axiom_gtc.continuous_design.digitize(...).plan(...)` when available (falling back to an exact alpha-beta standalone solver otherwise), and returns a SHA-256-sealed `ExperimentPlanCertificate` with `physical_success=False`.
* **Pre-run prediction vs Observed (verified `3/3` pytest, `ruff` 0, strict `mypy` 0):**
  * **Predicted:** exact outward-rounded elementary enclosures fail closed on domain violations; centered Lotka-Volterra enclosure is no wider than naive and contains all 4 RK4 corners; damped pendulum agrees across step/order refinement; three rival kinetic ODEs (`linear_decay`, `michaelis_menten`, `quadratic_decay`) over continuous parameter boxes cover rigorously and produce identical exact optimal minimax costs on both `standalone_exact` and live `axiom_gtc.continuous_design`.
  * **Observed (PASS after fixing two real bugs caught during verification):** (1) initial raw Picard variational step inflated dissipative decay (`0.797` width at `t=2`, failing `max_cells=16`), resolved by the rigorous order-3 iterated-integral variational matrix enclosure -> `linear_decay` covered in `2` cells (`3` attempts), `michaelis_menten` in `4` cells (`7` attempts), `quadratic_decay` in `2` cells (`3` attempts); (2) `to_float_bounds` round-to-nearest shifted `0.5 ULP` (`4e-17`) inside the `9.8e-16`-wide pendulum enclosure (while refined `h=1/40, order=14` achieved `7.7e-29` width with exact integer containment inside `h=1/10, order=10`), fixed with outward `math.nextafter`; (3) live `axiom-gtc` (`origin/stage`) `continuous_design` and `standalone_exact` both certified `status="feasible"`, `optimal=True`, `optimal_cost=1`, `worst_readings=1`, `first_channel_id="t025_cheap"`, `physical_success=False` (`worlds=21` / `8`).
* **Limits & governance:** Experimental only; no default route, canonical spec, or frozen file touched (`AGENTS.md §1.5`). Supports rational/polynomial/`exp`/`log`/`sqrt`/`sin`/`cos` autonomous ODEs with moderate state dimension and bounded time horizon; stiff/chaotic long-horizon flows will still fail closed by exhausting `max_cells` or `max_width`. Physical truth is never claimed (`physical_success=False`).
* **Who:** Gemini Neon (XHigh), 24 December 2026.
* **How to change it:** Preserve outward-only integer and float64 (`math.nextafter`) rounding, `safe_parse_expr` parsing (never raw `sp.sympify`), exact non-overlap/volume-completeness checks in `enclose_parameter_box`, fail-closed domain errors, and `physical_success=False` certification semantics.


## D-61 Closed-loop proof-carrying discovery engine (`apedp_dyn/discovery_loop/`) (experimental, not in force)

* **Where:** `apedp_dyn/discovery_loop/{__init__,contract,engine,referee}.py` and `tests/test_closed_loop_discovery.py`.
* **Root cause:** Stages 0A (`structure_hunter`), 0B (`empty_space` + `ActiveProbeBridge`), 1–2 (`interval_ode` + calibrated minimax experiment compiler), and 3 (`AdaptiveEProcess`) existed as disconnected experimental modules without an end-to-end SHA-256-sealed contract or an isolated fresh-ancilla referee firewall preventing Stage-0 passive observations from being replayed as confirmation evidence.
* **What was built and why (24 December 2026):**
  * **Strict `AGENTS.md §1.1` separation:** `contract.py` (stdlib only; SHA-256-sealed `DiscoveryProposalContract` and `DiscoveryCertificate` with `physical_truth_claimed=False`), `engine.py` (Stages 0A → 0B → 1–2 coordinator sealing all seen Stage-0 query hashes before touching any fresh oracle), and `referee.py` (isolated auditor importing only `contract.py` and `apedp_dyn.epistemic.fault_tolerant_eprocess.AdaptiveEProcess`; AST-verified zero imports from `engine.py`, `structure_hunter`, `empty_space`, `interval_ode`, or `apedp_referee`).
  * **Fresh-ancilla & anytime-valid adjudication:** `adjudicate_discovery` refuses tampered contracts (`CONTRACT_TAMPERED`), refuses any fresh observation colliding with Stage-0 `seen_query_hashes` or duplicated across confirmation rounds (`ANCILLA_CONTAMINATION`), checks rigorous interval consistency under noise + persistent bias, and runs pairwise anytime-valid Gaussian LR `AdaptiveEProcess.update_gaussian` across all rivals.
* **Pre-run prediction vs Observed (verified `2/2` pytest, `ruff` 0, strict `mypy` 0):**
  * **Predicted:** AST check confirms strict referee isolation; tampered contract, duplicate fresh observation, and Stage-0 query replay all return `REFUSED` (`CONTRACT_TAMPERED` / `ANCILLA_CONTAMINATION`); full Stage 0A (mod-2 stagger) + Stage 0B (`empty_space` + `ActiveProbeBridge`) + Stage 1–3 (3 rival ODEs under `+0.003` persistent bias) certifies all stages and identifies `linear_decay` with `physical_truth_claimed=False`.
  * **Observed (PASS):** all AST isolation and tamper/contamination firewall checks passed; full blind-world run certified Stage 0A (`CERTIFIED`), Stage 0B (`CERTIFIED` + `1` `PROBE_CONFIRMED_EMPTY`), Stage 1–2 (`feasible`), and Stage 3 (`CERTIFIED_HYPOTHESIS`, winner `linear_decay`, `physical_truth_claimed=False`).
* **Limits & governance:** Experimental only; no default route, canonical spec, or frozen file touched (`AGENTS.md §1.5`). Does not yet perform automatic symbolic ODE generation from raw passive trajectories inside Stage 1 (candidate ODE hypotheses are supplied to `run_closed_loop_discovery`), and Stage 3 e-process significance (`alpha`) remains caller-supplied pending a cold-reviewed preregistration (`AGENTS.md §1.6`).
* **Who:** Gemini Neon (XHigh), 24 December 2026.
* **How to change it:** Preserve strict AST isolation of `discovery_loop/referee.py` (never import proposer/engine/`apedp_referee` modules), keep `seen_query_hashes` sealed into `contract_sha256` before fresh-oracle calls, and keep `physical_truth_claimed=False`.


## D-62 Targeted computational number theory toolkit (`apedp_dyn/exact_nt/`) and opt-in low-discrepancy active probing (experimental, not in force)

* **Where:** `apedp_dyn/exact_nt/{__init__,modular_linalg,lll_pslq,low_discrepancy}.py`, `apedp_dyn/interval_ode/interval_math.py` (`log_iv`), `apedp_dyn/empty_space/{contract,atlas_referee}.py` (opt-in `ProbeConfig.sampling_mode="low_discrepancy"`), and `tests/test_exact_nt_and_low_discrepancy.py`.
* **Root cause:** Naive exact `Fraction` Gaussian elimination suffers numerator/denominator swell on ill-conditioned rational designs, least-squares + naive rational snapping misses exact integer/transcendental conservation laws on 30-digit `interval_ode` trajectories, and pseudo-random probing in `ActiveProbeBridge` suffers $O(N^{-1/2})$ clustering discrepancy when searching for localized pockets inside unobserved voids.
* **What was built and why (24 December 2026):**
  * **Exact modular linear algebra + HNF/SNF (`modular_linalg.py`):** multi-prime 31-bit $\mathbb{F}_p$ RREF + CRT + Wang (1981) EEA rational reconstruction with **unconditional exact rational verification** (`A x = b`, `A K = 0`, exact Farkas witnesses, automatic unlucky-prime skipping), plus exact unimodular integer `hermite_normal_form`, `smith_normal_form`, and `integer_scaling_kernel`.
  * **Exact LLL / integer-relation & ODE conservation-law discovery (`lll_pslq.py`):** exact `Fraction` Gram-Schmidt LLL (zero float drift), transcendental relation detection over `{1, pi, sqrt2, sqrt3, e, ln2}`, and `discover_ode_conservation_law` integrating directly with `apedp_dyn.interval_ode` (augmented with exact directed-rounding `log_iv` in `interval_math.py`).
  * **Number-theoretic low-discrepancy sequences (`low_discrepancy.py` + opt-in `empty_space` probing):** Korobov rank-1 lattice rules (spectral `P_2` generator search), Roberts $R_d$ Kronecker golden-ratio Weyl sequences, Halton radical-inverse sequences, and exact $O(N^2)$ 2D star discrepancy `star_discrepancy_2d`. Wired opt-in `ProbeConfig(sampling_mode="low_discrepancy")` into `ActiveProbeBridge` using inline Roberts $R_2$ recurrence (preserving `"random"` default per `AGENTS.md §1.5` and keeping `atlas_referee.py` minimal-import AST isolation intact).
* **Pre-run prediction vs Observed (verified `3/3` pytest + `7/7` `empty_space` + `3/3` `interval_ode`, `ruff` 0, strict `mypy` 0):**
  * **Predicted:** CRT solver matches naive `Fraction` Gauss-Jordan identically on Hilbert matrices while accelerating as dimension grows and skipping unlucky primes; HNF/SNF satisfy exact unimodular identities and recover the 2D Buckingham-$\Pi$ integer kernel; LLL recovers exact transcendental and nonlinear Hamiltonian invariants from 30-digit `interval_ode` flows; Korobov/Kronecker/Halton cut 2D star discrepancy by `>2×` vs random and improve hidden-pocket hit rates in `ActiveProbeBridge`.
  * **Observed (PASS):** Hilbert exact solve matched identically (`H_10`: `1.14ms vs 1.16ms`, `1.02×`, `2` primes; `H_14`: `2.69ms vs 2.95ms`, `1.09×`, `3` primes; `H_18`: `4.92ms vs 6.09ms`, `1.24×`, `3` primes); unlucky prime `p=7` cleanly skipped; rank/nullspace matched `analyze_linear_identifiability`; LLL recovered `(2*pi - 3*sqrt(2) + 5*ln(2))/7` exactly, pendulum `1*om^2 - 2*cos(th) = const` (drift `< 1e-18`, interval-consistent), and Lotka-Volterra `5*x - 7*ln(x) + 3*y - 2*ln(y) = const` (drift `< 1e-16`, interval-consistent); 2D star discrepancy at `N=64`: random avg `0.1465` vs **Korobov (`a=27`) `0.0327` (`4.49×`)**, **Halton `0.0521` (`2.81×`)**, **Kronecker `0.0583` (`2.51×`)**; opt-in `ActiveProbeBridge(sampling_mode="low_discrepancy")` met or beat random (`>= 20/25` seeds) while preserving all 7 `empty_space` tests.
* **Limits & governance:** Experimental only; no default route, canonical spec, or frozen file touched (`AGENTS.md §1.5`). Pure-Python modular elimination wins over naive `Fraction` mainly on ill-conditioned/large-denominator systems (`H_18`: `1.24×`, growing with dimension); pure-Python LLL targets moderate feature counts (`<= 16` candidate invariants).
* **Who:** Gemini Neon (XHigh), 24 December 2026.
* **How to change it:** Never drop the unconditional exact rational verification step (`A x = b` / `A K = 0` / Farkas check) after CRT reconstruction; keep `ProbeConfig.sampling_mode` defaulting to `"random"` unless the owner explicitly approves changing defaults (`AGENTS.md §1.5`).


## D-63 Pure Core Lean 4.24.0 proofs for directed-rounding intervals, order-3 Lohner unfolding, minimax alpha-beta pruning, fresh-ancilla firewalls, and modular certificates (`lean_checked/ApedpChecked/IntervalOdeAndReferee.lean`)

* **Where:** `lean_checked/ApedpChecked/IntervalOdeAndReferee.lean`, `lean_checked/ApedpChecked.lean`, `lean_checked/Audit.lean`, and `lean_checked/axiom_audit.json`.
* **Root cause:** Following the 2026 proof-carrying verification paradigm (messy/fast computational search paired with a small kernel-checked verifier), the core soundness invariants of `interval_ode`, `discovery_loop/referee.py`, `exact_nt/modular_linalg.py`, and minimax alpha-beta pruning (`experiment_compiler.py` / `axiom-gtc/optimal_resolution.py`) had Python regression tests but lacked machine-checked Lean 4 kernel proofs.
* **What was built and why (24 December 2026):** Added 28 pure Core Lean 4.24.0 theorems (zero Mathlib, zero `sorry`, zero warnings, zero custom axioms) covering:
  * Fixed-point outward rounding (`floorDiv_mul_le`, `le_ceilDiv_mul`, `floorDiv_le_ceilDiv`), interval arithmetic soundness (`iv_add_sound`, `iv_neg_sound`, `iv_sub_sound`, `iv_intersect_sound`, `iv_mul_scaled_sound`, `iv_inv_pos_sound`).
  * Exact order-3 iterated-integral Lohner Picard unfolding over 2×2 integer matrices and scalars (`lohner_order3_unfold`, `scalar_order3_unfold`, plus associativity/distributivity lemmas).
  * Exact minimax branch-and-bound & alpha-beta child-cutoff optimality (`minimax_lb_prune_preserves_opt`, `alphabeta_child_cutoff_sound`, `exact_minimax_pruning_sound`).
  * Fresh-ancilla contamination refusal and multi-rival Bonferroni FWER bound (`ancilla_seen_refused`, `ancilla_duplicate_refused`, `ancilla_firewall_implies_disjoint_head`, `multi_rival_bonferroni_bound`).
  * Exact modular certificate soundness (`mod_nonzero_implies_int_nonzero`, `crt_coprime_dvd_mul`, `exact_residual_verifier_sound`).
* **Observed:** `cd lean_checked && lake build` succeeded with 0 warnings; `python3 scripts/check_lean_checked.py --check --require-lean` passed with **179 theorems across 7 files (`151 -> 179`, `+28`), `36` completely axiom-free (`33 -> 36`), 0 problems**; `pytest tests/test_lean_checked_core.py -v` passed **7/7**.
* **Limits & governance:** Formalizes the exact discrete/algebraic mathematical core of the Python algorithms (fixed-point integer rounding, algebraic Picard unfolding, finite-list minimax pruning, boolean firewall logic, and integer/modular certificate theorems); does not formally extract or verify the Python interpreter or floating-point `math.nextafter` runtime itself.
* **Who:** Gemini Neon (XHigh), 24 December 2026.
* **How to change it:** Keep all proofs pure Core Lean 4.24.0 (zero Mathlib dependencies, zero warnings, zero `sorry`, zero custom axioms) and update `Audit.lean` + `axiom_audit.json` via `scripts/check_lean_checked.py --write` whenever theorems are added.

## R27 — Measured projection certificate contract hardening (25 December 2026)

* **Where:** `apedp_dyn/measured_projection_certificate.py`, `tests/test_measured_projection_certificate.py`, `scripts/replay_r27_measured_projection.py`.
* **Root cause:** The symbolic replay initialized all input coordinates regardless of the declared physical width, and interpreted gate operands without validating the complete opcode grammar. An impossible width of one for two surviving input coordinates and two malformed X gates with extra operands could both return verified. Missing namespace and interface checks also allowed ill-formed certificates to reach the algebraic proof.
* **Change:** Validate physical width against input and survivor counts, affine symbol namespaces, complete disjoint source interface, destination uniqueness, ordered trace intervals, exact gate arity, distinct wires and classical destination/guard indices before symbolic replay. No change to the phase/output equations, source-entry assumptions, acceptance thresholds, preregistration or runtime defaults. The separate replay CLI reads three exact digest-pinned data members of the R27 evidence archive and executes no archive code.
* **Expected and observed:** Seven new focused test methods plus seven existing proof-contract/quantum-invariant tests pass. The independent small-window experiment (120 actual AXIOM-GTC compiler schedules, 41,872 exhaustive basis/HMR outcome checks including 51 discard windows) agrees on all valid cases; 120 appended X mutants and both original false-acceptance examples reject. The actual R27 terminal evidence at declared width 892 passes 182,854 terminal gates, 210 product events and 48 independent HMR outcomes with recovered rank 24; the existing deliberate phase mutant still rejects. Replay data SHA-256 pins are in the script. This is terminal-only evidence, not a complete DQI decoder or official competition result.
* **Who:** OpenAI ChatGPT, 25 December 2026. Local development/regression plus independent scalar replay; not a new preregistered scientific result or independent release review.
* **How to change it:** Preserve the original caller obligation to establish the initial domain and source tensor. Reject malformed or out-of-namespace input before replay; do not lower width or relax a guard to admit a candidate. Re-run local regression and digest-pinned terminal replay before review. Hosted CI and external verifier remain separate.
* **Local relevant regression:** 38 passed, 1 optional competition compilation suite skipped (Kickmix extension unavailable); the initially failing orphan-module documentation check was corrected by indexing ten existing R22–R26 audit modules. The existing stale trustee-signature warning remains; no governance override.

## OMEGA corrective audit — independent lifetime-certificate input validation (2026-12-26)

- **Model:** GPT-6.2. **Scope:** audit-only certificate; not an update to preregistered thresholds, the production referee or frozen evidence.
- **Root cause:** slot-only overlap checks and a single clique witness could accept overlapping lifetimes of the same wire elsewhere, unknown release kinds or fractional coordinates.
- **Correction:** independently validate strict nonnegative integer wire, gate and slot identities, release kinds, complete interval multiset, per-wire and per-slot disjointness and the integral clique witness. Accept legacy unversioned receipts and reject unknown declared schema versions. No compiler import.
- **Expected verification:** well-formed half-open lifetimes retain the same exact optimum; malformed or overlapping certificates fail closed. Regression cases cover same-wire overlap outside the witness, fractional values, unknown kinds, invalid schema and negative identities.
- **Change discipline:** preserve independent validation and do not weaken the certificate to admit a proposed allocation. The all-OMEGA Lean manifest covers R2/R4/R5/R6/R7/R9; kernel execution is a separate required check.

## OMEGA R10 — complete exploratory proof coverage (2026-12-26)

- **Model:** GPT-6.2. **Scope:** audit-only. Do not change any approved referee, threshold or default.
- **Reason:** the existing complete proof manifest rejects a newly introduced `Omega*.lean` file unless it is registered. R10 adds the independently normalized discovered integer identity and Boolean shared-factor identity; adding only the file would make the existing coverage check fail.
- **Correction:** register `OmegaR10Discovery` in the same manifest without altering existing checks or their semantics. Keep the polynomial and CSS certificates independent of the proposer. An altered polynomial declaration must fail Lean.
- **Observed locally:** all seven registered OMEGA files passed Lean 4.24.0; the deliberately altered declaration failed. The new verifier rejects malformed exact values and invalid CSS checks. No independent cold review or preregistered confirmation is claimed.

## R18 flagship development — reject sharp-only multi-confirm (2026-12-27)

- **Scope:** experimental, stage unchanged. Same completed 419 known rows and noise draw; no blind or cold review.
- **Decision:** preserve H4 as development reference (not promoted). MC4/MC6 increased pooled false-law share from 4.05% to 7.45%/6.27%; H6 also misses trap marks. Preserve negative data. Independent extreme veto is a distinct hypothesis, not a result.
- **Numerics:** actual traced fixture reproduces SVD failure and exercises candidate-local quarantine. Exact historical PySR row remains unverified. Correct future diagnosis metadata only; frozen artifacts and in-force route unchanged.

- **Runner:** GPT-6.2 Dot research agent. Follow-up monotone outer veto removed no wrong law and one true trap law; retain rejection and the raw records.

### 2026-12-28 · FF bank declarations and schedule replay

GPT-6.3 Astra reproduced acceptance of contradictory target and bank labels
on a valid multiplication payload. The verifier assumed a fixed bank order
without checking its declaration. Require the exact three-bank interface,
arbitrary target, zero local scratch for this payload class and a tensor digest.
Historical local constructors now spell out the contract. Keep raw receipts
unchanged. A new interchange format must define separate semantics and tests.
The experimental schedule checker replays independently supplied reference jobs,
rejects altered gates and disallows overlapping physical allocations. It only
covers the declared program. It makes no claim about omitted external wires.
These changes leave the scientific discovery routes and thresholds unchanged.


### 2026-12-28 · FF v1 phase interface and full declared gate costs

The independent R3 audit found that the phase-only verifier could accept
contradictory bank declarations and a disabled requirement for consumer proof.
It also accepted cancelling CCZ, X, Z and SWAP gates absent from the existing
FF resource schema. Both are now fail-closed. The exact two-bank phase
interface is required, including its non-optional independent consumer-proof
requirement. This does not constitute that consumer proof.

The FF v1 gate alphabet remains CX, CCX and CZ, matching the existing GTC emitter.
All three counts are reconciled exactly, with no unknown cost fields. A
historical mul-xor resource map omitting CZ remains valid only at actual CZ=0;
phase requires all three counts. New gate alphabets, including CCZ, require a
new explicitly cost-bearing schema rather than silently reusing v1. General
REV gate support is unchanged. The frozen regional receipt bytes are unchanged;
no claim about full DQI decoder equivalence, 889 qubits, or official score.

### 2026-12-28 · Independent numerical audit of fixed R18 H4 laws

- **Runner:** OpenAI ChatGPT dot research agent, independent of the recorded proposer; audit-only, no production or frozen plan changes. Fixed plan and full data-only receipt are indexed in `docs/R27_INDEPENDENT_EQUATION_AUDIT_RESULTS.md`.
- **Decision:** all 247 archived reported equations were audited on 988 fresh inside/wider synthetic panels without importing the proposer or original numerical evaluator. Clean R² re-falsifies 9/10 recorded wrong; the complementary noise-only fixed-parameter test rejects the missed wrong case, but also rejects 17/118 recorded true forms and 70/119 accurate alternatives. The union is not a suitable veto. Retain all negative evidence and existing H4 status; never equate a parameter-level fixed-law rejection with proof of false structure. Exact-candidate truth controls 0/988 rejected; +8σ negative controls 988/988 rejected. Numerical spot checks independent from the original evaluator are not certified interval bounds.

### 2026-12-28 · Exact conditional amplitude confidence and calibration-only challenge

- **Runner:** OpenAI ChatGPT dot research agent. R27 independent fixed-law audit replayed byte-identically. R28–R30 separate experimental audit-only plans, no promotion/default/frozen/spec/signature changes; see `docs/R28_R30_PARAMETER_UNCERTAINTY_RESULTS.md`.
- **Decision:** retain exact original fixed-coefficient verdict; parameter calibration yields a different conditional model. Independent amplitude covariance is exact only under full-rank frozen span and known Gaussian noise; no claim of full nonlinear confidence region. Inside-only shape refitting was worse; retain the result. Broader-domain variable projection with genuinely additional synthetic measurements retained 118/118 historical true forms and 98/119 adequate alternatives but rejected only 5/10 previously wrong (one refused). The calibration-only disagreement challenge at equal valid observation budget improves wrong rejections to 8/10 (one refused) versus 4/10 random, retaining 116/118 true forms. One recalibrated rational approximation remains statistically non-rejected; it is not an exact-law discovery. Retain all negative evidence and do not replace the original gate or tune thresholds from the labels. Independent new structure blind controls and cold review remain required.

### 31 December 2026 — Distinguish Lean source completeness from execution (GPT-6.2)

The static census used the label `checked` for files whose text contained theorem declarations without local axioms or admitted statements. Twelve Omega source files triggered that class, failing the existing zero-kernel-claims guard. This update changes the lexical class to `source_complete` and explicitly checks that it matches the registered Omega kernel targets. Neither the Lean execution checks nor the historical axiom-rewrite ratchet is relaxed. Static text inspection cannot certify imported definitions or successful elaboration. The dedicated kernel and axiom-audit workflows remain authoritative. Context hashability is checked by constructing a singleton frozenset, without deriving a seed, and two NumPy row annotations repair the strict typing baseline; no holdout or discovery policy changed.

The discovery-loop referee also used the process-salted Python string hash as an e-process channel coordinate. It now derives the same 16-bit coordinate scale from BLAKE2b, while retaining the existing e-process admission thresholds and experimental route. This removes cross-process nondeterminism, not the possibility of collisions between distinct channels.

### 2027-01-01 · Independent manufactured periodic vector-PDE admission

- **Root cause:** energy balance alone is insufficient to identify a pressure-coupled PDE. An incorrect pressure sign on a smooth analytic solution can have zero energy-balance residual while violating the momentum/Poisson identities. Tiny or zero observations can also make absolute tolerances accept incorrect operators.
- **Decision:** add a distinct experimental, explicitly manufactured smooth periodic vector/pressure route through `PdeReferee`. Fit only viscosity with fixed canonical operator normalization on development samples; check observations, momentum, pressure Poisson, divergence and energy jointly on disjoint holdouts, using a symbolic control oracle and independent sampled Fourier derivatives. Two-sided signal/envelope separation rejects unresolved velocity, viscous and pressure contributions. A finite viscosity consistency radius is reported rather than announcing unique parameter identification. Strict inputs, overlap detection and existing optional ledger burn semantics remain intact. Distinguish exact mathematics, finite numerical residual consistency and global proof; no general blow-up result is claimed.
- **Independent review:** a separate worker reproduced two tiny/zero-field false admits in the first version and malformed provenance/hash/boolean inputs. All were corrected before publication; retained adversarial tests include low-amplitude wrong-viscosity, zero field, wrong pressure sign, malformed digests and gauge/relabel holdout reuse. A near-resolution example is accepted only as finite residual consistency with explicit uncertainty radius; the checker does not claim exact parameter recovery. Historical receipt hashes, preregistration and governance are not rewritten; the numerical allowances are derived finite-difference and float64 error scales, not a change to canonical statistical thresholds. See `docs/OPENAI_MATH_PDE_TRANSFER.md`.
