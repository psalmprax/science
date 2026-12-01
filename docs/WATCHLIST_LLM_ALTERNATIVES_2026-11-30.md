# Watch-List Bookmarks: LLM Alternatives Evaluated Against APEDP-X (2026-11-30)

**Status:** `experimental` (watch-list bookmark only; nothing built, nothing in force, not a preregistration — `AGENTS.md` §1.5).

Owner request (2026-11-30): bookmark the parts of a field guide to four non-standard LLM alternatives (*Linear Attention Hybrids*, *Text Diffusion*, *Code World Models*, *Small Recursive Transformers*) that are worth revisiting later for APEDP-X, while keeping them out of the way of current priorities.

---

## 1. Bookmarked for Later

### B-1. Execution-State-Guided Synthesis (the "Code World Model" Principle)
- **Core idea:** Replace blind token/syntax generation with transitions conditioned on **verifiable intermediate execution states**.
- **Where it fits APEDP-X:**
  1. **Stage 1 Lean 4 formal proving (highest direct fit):** If `apedp_dyn/epistemic/lean_universal_bridge.py` is later expanded beyond fixed proof templates, conditioning proof search on live Lean kernel tactic/goal-state transitions (the theorem-proving equivalent of a Code World Model) is the right paradigm rather than blind text generation.
  2. **Tabular symbolic discovery (algorithmic principle, not a neural LLM):** Guide sub-expression search by intermediate execution semantics (values, residuals, singularities, subspace projections on the actual table rows) rather than blind syntax trees.
- **When to revisit:** Only if Lean 4 proof coverage becomes a bottleneck for Stage 1 promotion, or when building a clean-slate execution-guided search core.
- **Kill-test bar if ever tried:** Paired blind test showing higher Stage 1 kernel-verified P2 proof rate (with zero `sorry`/axiom/compiler-trust shortcuts) or statistically significant exact-law gain at equal CPU over the route in force with wrong-report share held under `specifications/discovery_checks_v1.json`.

### B-2. Small Recursive Transformers (HRM / TRM — Iterative Latent Refinement)
- **Core idea:** Very small parameter-count recursive architectures that refine an answer iteratively in latent space on structured algorithmic puzzles (related to idea `A5` in [IDEAS_FROM_OUTSIDE_2026-11-25.md](IDEAS_FROM_OUTSIDE_2026-11-25.md)).
- **Where it *might* fit APEDP-X:** Compact discrete **skeleton** proposal (predicting operator structure only from tabular/subspace features, always handing continuous constants to VarPro / nonlinear optimization), which matches APEDP-X's modest compute profile far better than frontier LLMs.
- **Why deferred (do NOT build now):**
  - Current HRM/TRM results are on discrete fixed-grid puzzles, not noisy continuous real-valued laws with variable input count and floating-point constants.
  - Published SRBench comparisons and APEDP-X's own neural-SR audit show pretrained neural proposers still trail PySR on genuinely out-of-distribution laws.
  - Does not address APEDP-X's #1 measured failure mode (smooth in-box approximations with `R² ≥ 0.999` failing beyond the box).
- **When to revisit:** Only after higher-leverage identifiability work (out-of-box active querying / multi-regime discovery and high-dimensional unmixing) is settled, and only if public recursive-reasoning architectures mature beyond fixed-grid puzzles.
- **Kill-test bar if ever tried:** Paired equal-CPU blind test on freshly drawn OOD laws (not from the training generator) against PySR, judged by exact symbolic law recovery (`the_law`) with wrong-report share held under `specifications/discovery_checks_v1.json` and `specifications/discovery_checks_additions_v1.json`.

---

## 2. Evaluated and Skipped

| Architecture | Why skipped for APEDP-X |
| :--- | :--- |
| **Linear Attention Hybrids** (`Qwen3-Next`, `Kimi Linear`) | Optimizes long-context (100k+ token) KV-cache/FLOPs; APEDP-X operates on compact numeric tables (700 rows × 1–5 inputs), not long text prompts, and LLM proposers are not in force. |
| **Text Diffusion Models** | Optimizes parallel text-token throughput while weakening chain-of-thought and tool use; symbolic law discovery requires exact algebraic structure, where deterministic e-graphs and local rewrites outperform learned token denoising. |

---

## 3. Standing Priorities Ahead of These Bookmarks

Do not pull either bookmark ahead of:
1. Completing the `PREREG-NO-SWITCH-2026-11` blind test and resolving the remaining `safety.py` / `proof_evidence.py` / `/repair/anomalies` security items on `stage`.
2. Addressing the smooth in-box counterfeit wall (active measurement outside the fit range where experiments permit, or multi-regime tables) and high-dimensional ($d \ge 4$) discovery.
