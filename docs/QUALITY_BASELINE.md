# Quality baseline (ruff + mypy)

**Measured:** 2026-11-07, on the working tree that produced this file;
re-measured 2026-11-16 on the hosted runner (see History), which is the
reference environment from that date.
**Gate:** `python scripts/check_quality_baseline.py` (run by `make lint` and
`make typecheck`); pinned in `quality_baseline.json`.

## Why a baseline instead of "all green"

The previous quality gate did not measure what the documentation claimed:

- `make lint` ran `ruff check apedp/ apedp_dyn/ tests/ --select E9,F`. That
  rule set (syntax errors and undefined names only) is narrow enough that the
  repository's own configured ruleset — `E,F,W,I,UP,B,C4,RUF,BLE,S` — could
  accumulate findings with the gate still green.
- `make typecheck` ran bare `mypy`, which `pyproject.toml` confines to
  `apedp_dyn/conf/paths.py` and `apedp_dyn/conf/canonical_spec.py`. A green
  type gate therefore said nothing about the rest of the tree.

Measured on this tree with the full configured ruleset and a full package type
pass:

| Path | ruff findings | mypy errors | Status |
|---|---:|---:|---|
| `apedp/` | **0** | 897 | ruff clean; types pinned |
| `tests/` | **0** | — | ruff clean |
| `apedp_dyn/` | **0** | 25 | ruff clean; types burned down 2026-11-08, re-pinned from CI 2026-11-16 |
| `scripts/` | 603 | — | pinned |
| `benchmarks/` | 202 | — | pinned |

`apedp/` and `tests/` are held at **zero**. The other three trees are pinned at
their measured counts because clearing the remaining findings is a long, separate
refactor; the gate's job today is to stop the debt growing while that work happens.

## Provenance exclusions (2026-11-08)

`apedp_dyn/sandbox/google-verifiable-quantum-circuit-compilation/kickmix/_qualtran_src`
is a **vendored upstream Qualtran checkout** shipped alongside the prebuilt
`kickmix.so`, not repository code. It carried 12,186 of the package's 14,486 mypy
errors and thousands of `S101`-class lint findings. Excluding it by provenance
(`[tool.ruff] extend-exclude`, `[tool.mypy] exclude`) is a scope correction, not a
suppression of repository findings: editing that tree would also invalidate the
pinned extension build.

## Risk-first burn-down (2026-11-08)

Rule families were cleared in risk order rather than by count:

| Family | What it catches | Findings cleared |
|---|---|---:|
| `F` | undefined names, unused imports, missing f-string placeholders | 22 |
| `B` | loop-variable closures (`B023`), `zip` without `strict`, unused loop vars, mutable defaults | 35 |
| `S`/`BLE` | blind excepts, scheme-unchecked URL opens, temp-file and password heuristics | 14 |
| `UP`/`RUF`/`C4`/`I`/`E7`/`E4` | dead code, stale `noqa` directives, modern syntax, import order | 81 |

The last two families, `E702` (112) and `E701` (87), were cleared with the
repository's own formatter (`ruff format`, the same command `make format` runs) on
`invsqrt_signed_digit.py` (187 findings) and `run_official_receipts.py`. Formatting
is what exposed three real typing gaps that are now fixed at the source: an untyped
`f` helper, an untyped `C` closure, and the `Bits` truth-table harness. One
semicolon was split by hand in `sweep_dqi_eea_bound.py`, because
`docs/pddd_receipt_recording.txt` records that file as restored to patch-provided
content and a formatter pass would have rewritten it wholesale.

On the type side the high-risk codes were the 1,010-file `attr-defined` pile;
12,186 of those errors were the vendored tree above. The remaining 2,250 are
dominated by annotation debt (`no-untyped-def` 571, `no-untyped-call` 501,
`no-any-return` 392), plus real-type codes now counted honestly rather than
hidden by the vendored noise: `index` 28, `operator` 22, `union-attr` 65,
`assignment` 44. Two `valid-type` (`callable` used as a type) and one `no-redef`
were fixed in this pass.

The `no-untyped-def` programme has started: every `apedp_dyn/gates` entry point
(`run_all_gates`, the five gate functions, the two `_dao_*` helpers and
`ScalingInvarianceGate.add_regime`) is annotated with the real `PhysicalModel` /
`DynProblem` / `Callable[[float], np.ndarray]` types, along with the `Bits`
truth-table harness in `invsqrt_signed_digit.py`, two dataclass dunders, and
`two_region_probe`'s `Callable` annotations. It is 571 sites and 257 of them are in
`apedp_dyn/sandbox`; it needs annotating function by function from each body, not
a bulk edit, so it stays pinned here between passes.

## Rule

**Counts may only move down.** The check fails when any path reports more
findings than its pinned limit. Removing findings is always allowed, and
`--update` re-pins lower counts.

Raising a limit is a deliberate act, not a fix: edit `quality_baseline.json`
*after* recording here what grew, why it is acceptable, and what would remove
it. A baseline raised without that note is the same failure mode this file
exists to prevent — a documented gate that does not gate.

## Commands

```bash
make lint        # ruff check apedp/ tests/ (zero) + baseline check
make typecheck   # strict mypy on conf/ + baseline check
python scripts/check_quality_baseline.py --ruff-only
python scripts/check_quality_baseline.py --mypy-only
python scripts/check_quality_baseline.py --update   # re-pin downward counts
```

## What this baseline does not claim

- It does not claim the pinned findings are acceptable engineering — they are
  recorded debt, not a quality standard.
- It does not type-check `apedp_dyn/` strictly: the 2,302 errors are counted
  non-strictly (`--ignore-missing-imports`), and `scripts/` remains unmeasured
  by any type gate.
- It does not lint the vendored `_qualtran_src` tree at all (see Provenance
  exclusions); its quality is upstream's to certify.
- A count is not a severity ranking: the `apedp_dyn/` total includes rule
  families (blind-except, security heuristics on sandbox harnesses) whose
  triage matters more than their number.

## History

| Date | Change |
|---|---|
| 2026-11-07 | Baseline introduced: `apedp/` and `tests/` brought to 0 ruff findings (175 cleared); other trees pinned at measured counts; `make lint`/`make typecheck` re-pointed at the real ruleset and the baseline check. |
| 2026-11-07 | Re-pinned downward after the same pass: `scripts/` 610→604, `apedp/` mypy 942→938. No limit was raised. |
| 2026-11-08 | Vendored Qualtran tree excluded by provenance (`_qualtran_src`). Risk-first burn-down: `apedp_dyn/` ruff 351→199, mypy 14,486→2,302. Remaining findings are `E701`/`E702` only. No limit was raised. |
| 2026-11-08 | `apedp_dyn/` ruff 199→**0** via `ruff format` (plus one hand split in the patch-provided sweep script). mypy 2,302→2,250 after fixing the typing gaps the formatter exposed and annotating the `gates/` entry points. A transient `--update` that raised the mypy pin to 2,311 was reverted by fixing the cause. |
| 2026-11-16 | First measurement on a hosted runner; the workflow had started no job before (`docs/SYSTEM_FLAWS_AUDIT.md`, E-07). `apedp_dyn/` mypy read 32 there against the pin of 29. The pin had been taken in an environment CI does not have (the same tool with CI's dependencies gives 31 at the pin commit) and one error entered on 2026-11-10. Seven errors removed by annotation; 25 measured locally with and without torch. The limit stays at 29 until CI reports its own count and should then be lowered to it: the reference environment for this gate is the CI job that runs it. `BLE001` is declared `external` to ruff so the exception-hygiene marker is not reported as an unused suppression. The gate now lists its findings when a path regresses. No limit was raised. |
| 2026-11-16 | Re-pinned downward to the counts the hosted runner measured once the gate first passed there (run 43813711672): `apedp_dyn/` mypy 29→25, `apedp/` mypy 938→897, `scripts/` ruff 604→603, `benchmarks/` ruff 217→202. The environment is now recorded in `quality_baseline.json` (`measured_in`). No limit was raised. |
| 2026-11-16 | Vendored verifier tree excluded by provenance (`apedp_dyn/sandbox/google-verifiable-quantum-circuit-compilation/verifiers`): a lint pass had reformatted ten of its files, which a research record pins byte for byte (`docs/SYSTEM_FLAWS_AUDIT.md`, J-05). The files are restored and ruff and mypy no longer read the directory. `apedp_dyn/` mypy reads 20 locally against the pin of 25; the pin is not lowered until the hosted runner has measured it. No limit was raised. |

## Stage corrective increment (2026-12-31)

The stage CI run [52814768009](https://github.com/psalmprax/science/actions/runs/52814768009)
at `c21bfb37d480104425bac447fd7571a894779f3b` found two deterministic
regression failures and 1,647 dynamic-package mypy findings (limit 25).
The previous stage `834056b` has the same quality baseline, checker and mypy
configuration; accumulated research-module type debt, rather than a relaxed
or newly expanded gate, is the cause of the ratchet failure.

This corrective branch removes process-salted observation fingerprints,
validates immutable chart contexts without using bare hash(), and replaces
an obsolete zero-checked-file assumption with an exact OMEGA source/target
coverage check. Historical transcription scope, the separately audited
`lean_checked` tree and the kernel verifier are retained. The successful
OMEGA kernel build on the base commit is not a new local kernel execution.

Exact VQC, ANF, equation-compression, Frobenius/isotopy, adelic, schedule
receipt and measured-projection checker types were strengthened using explicit
polynomials, typed gate operands, receipts and schema boundaries. Receipt
algorithms, numerical acceptance limits, verifier independence, and the
quality baseline remain unchanged.

Measured with Python 3.12.16 and mypy 2.5.0, using the same dependency
environment and independent clean checkout of the base commit:

| Local dynamic package measure | Base | Corrective branch |
|---|---:|---:|
| Mypy findings | 1,563 | 883 |
| Source files with findings | 120 | 107 |
| Source files checked | 664 | 664 |

This is a 680-finding (43.5%) reduction, **not** a closed type gate.
The exact full ratchet invocation still fails: core package 844/897;
dynamic package 883/25; referee 0/0 (actual/limit). Remaining high-count
areas include the QDC measurement, scalable, unitary, angle, virtual and
trace implementations. No finding was suppressed and no limit raised.
The local strict-core run also reported a pre-existing, dependency-sensitive
NumPy return annotation in the frozen confinement benchmark; the separate
hosted strict-core job passed on the base commit.

Local regression: 186 passed, one skipped in the combined hygiene, Lean
audit, chart, discovery, VQC, compression, quantum-invariant, research
certificate, referee and integrity tests. A further 38 certificate, IR,
schedule and adelic tests passed. The repository lint gate and four generated
audit-artifact checks passed. The pinned equation-compression receipt
replayed 247/247 exact equations, 73 accepted rewrites and 6,669 numerical
comparisons with zero domain disagreements.

The signed trustee manifest remains outside this correction; the warning
about the existing spec revision is retained. The draft must not be treated
as a full hosted regression pass, official verifier run, or scientific
certification.

## Stage reconciliation (2027-01-01)

The corrective branch incorporates stage `5816c658` (R6–R14 research) and
preserves the original PR `21e5af5` changes. The new stage's 20 test lint
findings and canonical module-register drift were corrected with the existing
formatter, lint rules and canonical generator. The formal-source audit
continues to distinguish source completeness from independent kernel checking.

Python 3.10 compatibility now uses bounded streaming SHA-256 rather than
`hashlib.file_digest`, and the default-target audit reads the exact TOML array
with a minimal standard-library parser compatible with Python 3.10. The
verification scripts retain their SHA-256 algorithm and source pins.

Focused local regression on CPython 3.10.22 passed **36/36** tests (minimum
version, KMB inspection, OMEGA corrective and NEXUS research tests). The
integrated local Python 3.12.16 regression passed **114/114** tests (including
OMEGA, NEXUS, research-certificate, quantum-invariant, equation compression,
minimum-version, closed-loop, formal-source and chart-admission checks).
Independent targeted static checks cleared substantial dynamic-package debt
using explicit typed operands, structures, polynomial domains, schemas and
validated external-input boundaries, without increasing the ratchet limits.
These checks do **not** establish the full-package gate, a new hosted workflow
pass, physical fault tolerance or a new mathematical theorem.

The existing governance manifest is sealed to a different canonical-spec
revision. The unchanged spec and manifest were not re-signed: independent
registered trustee authorization remains necessary, and the warning is not
silenced.

At freeze, all **28 changed dynamic source modules** passed one strict,
focused mypy invocation; the phase-contract tests separately passed 5/5.
The full Ruff ratchet passed unchanged: 0 findings in `apedp`, `apedp_dyn`,
`apedp_referee`, and `tests`, 419/603 in `scripts`, and 164/202 in `benchmarks`.
The canonical audit generator matched all four registered artefacts. Full
package type-checking still has findings outside the focused tranche and the
25-finding dynamic ratchet is therefore not satisfied.

### Second corrective tranche (2027-01-01)

The follow-up addresses the remaining type debt across mathematical
certificates, discovery/ranking, numerical array boundaries, algebraic
expression trees and finite simulation helpers. Types represent the admitted
inputs rather than broadening the verifier, and ndarray boundaries validate
runtime types. Scope, evidence files, governance signatures and baseline limits
are preserved. One cryptographically pinned historical `law_audit.py` source
remains byte-identical; its three typing diagnostics are deliberately retained.

Local focused verification: 114/114 integrated research and certificate tests,
54/54 OMEGA and research-certificate tests, 117/117 sandbox/market/epistemic
checks, 89 passed plus 5 native skips in the independent-audit, certificate,
Rust-dispatch and FAROS panel, and 226 passed/3 skipped/4 failures in the
proposer/L2 panel. The four failures were independently reproduced against the
original implementation with the native kernel absent. Two separate RIME AD
controls likewise failed against the original implementation. The updated
Rust-dispatch regression reads the actual conditional conformance marker and
requires the precise native-build explanation; it no longer searches for an
obsolete string. It does not claim that locally skipped native numerics ran.
The full Ruff ratchet and four canonical generated-audit checks pass unchanged.

An additional source-pin audit found nine modified files whose prior bytes
matched a recorded `preregistration/DIGEST*.json` SHA-256. Those nine files were
restored byte-for-byte before publication: discovery-L2 contrast resolution,
exhaustive search, main search, refined search, small table; ODE weak form;
video evaluation gate, jet flow stepper and physics knobs. Their diagnostics
remain as evidence-preserving debt. An ODE discovery regression's local
`StopIteration` was reproduced with the original proposer in the same
native-kernel-free environment. No digest or historical result was regenerated.

The completed extra source-pin panel also identified the QED QAOA and VQC
synthesis source hashes pinned in their historical benchmark receipts. Both
modules are restored to byte-identical prior source. This preserves the receipt
contract rather than changing the recorded evidence; their type findings remain.

Repository-wide prior-SHA searching additionally matched four historical
APEDPX_FROZEN sandbox `file_hashes_sha256` entries. These source files also
remain byte-identical to their prior state. Historical runtime `loaded`
inventories remain archived as original provenance, not rewritten to describe
the new implementation.
