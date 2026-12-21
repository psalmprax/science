"""Independent epistemic referee for operational discovery contracts.

Status: experimental

Enforces strict proposer-vs-referee separation (``AGENTS.md §1.1``):

* Never imports proposers (``profiler``, ``contextuality``, or ``steering``
  internals); verifies SHA-256 contract integrity and re-implements exact
  algebraic ``verify_f2_dual(A, b, y)`` independently.
* **Contextuality adjudication:** verifies ``emitter_mode`` honesty, strict
  non-ruin rational betting stake ``0 < lambda < s/(s-1)``, fresh
  post-commitment no-disturbance checks (Bonferroni Hoeffding marginal
  invariance across overlapping cliques AND cross-context projective boundary
  persistence on ``persistent_zero_reset`` substrates to catch uniform-marginal
  context-signaling fakers), and an exact ``Fraction`` Ville betting
  supermartingale ``M_n = M_{n-1} * (1 + lambda * (1/s - Z_n))``.
* **Steering adjudication:** verifies unseen target novelty
  (``tau not in seen_states``), strict open-loop plan cap
  ``len(plan) <= max_steps``, zero retries / zero mid-plan feedback on the
  continuing scarred substrate, and explicit decoy / irreversibility refusals.

Honest loophole note: on a ``fresh_round_emitter`` without spacelike
separation, a stateful context-aware faker that matches every single-observable
marginal across overlapping contexts cannot be ruled out by single-observable
marginals alone (the standard signaling loophole).

All statistical thresholds and trial caps are explicit caller arguments.
"""
from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, Protocol

import numpy as np

from apedp_dyn.operational_discovery.protocol import (
    FreshRoundSubstrate,
    OpaqueSubstrate,
    OperationalLawContract,
    Refusal,
    RefusalReason,
    SteeringPlan,
    substrate_emitter_mode,
    verify_contract_sha256,
)

__all__ = [
    "ContextualityAuditConfig",
    "ContextualityAuditResult",
    "SteeringAuditConfig",
    "SteeringAuditResult",
    "SteeringPlanner",
    "audit_contextuality_contract",
    "audit_steering_contract",
    "verify_f2_dual",
]


class SteeringPlanner(Protocol):
    """Minimal frozen planner interface accepted by the steering referee."""

    seen_joint_states: frozenset[tuple[int, ...]]

    def fingerprint(self) -> str:  # pragma: no cover - protocol
        ...

    def compile_open_loop_plan(
        self,
        current_obs: Sequence[int],
        target: Sequence[tuple[int, int]],
        *,
        max_steps: int,
    ) -> SteeringPlan | Refusal:  # pragma: no cover - protocol
        ...

    def advance_after_plan(
        self,
        start_obs: Sequence[int],
        actions: Sequence[int],
    ) -> None:  # pragma: no cover - protocol
        ...


@dataclasses.dataclass(frozen=True)
class ContextualityAuditConfig:
    """Explicit caller-provided knobs for post-commitment contextuality auditing."""

    alpha: float = 0.005
    max_trials: int = 300
    disturb_rounds_per_clique: int = 32
    disturb_alpha: float = 0.001
    boundary_pairs_per_edge: int = 12
    boundary_flip_threshold: float = 0.25
    seed: int = 1001


@dataclasses.dataclass(frozen=True)
class ContextualityAuditResult:
    """Verdict returned by the independent contextuality referee."""

    certified: bool
    trials_used: int
    final_wealth: Fraction
    threshold: Fraction
    max_marginal_diff: float
    hoeffding_cutoff: float
    max_boundary_flip_rate: float
    disturbance_passed: bool
    refusal: Refusal | None = None
    observed_violation_rate: float = 0.0


@dataclasses.dataclass(frozen=True)
class SteeringAuditConfig:
    """Explicit caller-provided knobs for open-loop unseen-target steering audits."""

    max_steps: int = 20
    require_unseen: bool = True


@dataclasses.dataclass(frozen=True)
class SteeringAuditResult:
    """Verdict returned by the independent open-loop steering referee."""

    hits: int
    total_targets: int
    target_outcomes: tuple[tuple[tuple[tuple[int, int], ...], bool, int, str], ...]
    decoy_refusals: int
    total_decoys: int
    unreachable_refusals: int
    total_unreachable: int
    refusal: Refusal | None = None


def verify_f2_dual(
    matrix_a: Sequence[Sequence[int]],
    rhs_b: Sequence[int],
    dual_y: Sequence[int],
) -> bool:
    """Independent algebraic verifier: ``y^T A = 0 (mod 2)``, ``y^T b = 1 (mod 2)``."""
    n_rows = len(matrix_a)
    if n_rows == 0 or len(rhs_b) != n_rows or len(dual_y) != n_rows:
        return False
    n_cols = len(matrix_a[0])
    if n_cols == 0:
        return False
    for row in matrix_a:
        if len(row) != n_cols or any(entry not in (0, 1) for entry in row):
            return False
    if any(b not in (0, 1) for b in rhs_b):
        return False
    if any(y not in (0, 1) for y in dual_y):
        return False
    if sum(dual_y) < 2:
        return False
    for col in range(n_cols):
        acc = 0
        for r_idx in range(n_rows):
            if dual_y[r_idx]:
                acc ^= matrix_a[r_idx][col]
        if acc != 0:
            return False
    rhs_acc = 0
    for r_idx in range(n_rows):
        if dual_y[r_idx]:
            rhs_acc ^= rhs_b[r_idx]
    return rhs_acc == 1


def _run_clique_fresh(
    substrate: OpaqueSubstrate,
    channel: int,
    actions: Sequence[int],
    *,
    is_fresh_round: bool,
) -> list[int]:
    if is_fresh_round and isinstance(substrate, FreshRoundSubstrate):
        substrate.new_round()
    return [substrate.step(act)[channel] for act in actions]


def _check_no_disturbance(
    substrate: OpaqueSubstrate,
    channel: int,
    cliques: Sequence[tuple[int, ...]],
    support: Sequence[int],
    sym_to_bit: dict[int, int],
    *,
    is_fresh_round: bool,
    config: ContextualityAuditConfig,
    rng: np.random.Generator,
) -> tuple[bool, float, float, float, Refusal | None]:
    """Fresh post-commitment marginal invariance + boundary persistence checks."""
    # Map each observable in supp(y) to the support cliques containing it.
    var_to_cliques: dict[int, list[int]] = defaultdict(list)
    for c_idx in support:
        for act in cliques[c_idx]:
            var_to_cliques[act].append(c_idx)
    overlapping = {v: cs for v, cs in var_to_cliques.items() if len(cs) >= 2}
    if not overlapping:
        return True, 0.0, 1.0, 0.0, None

    # 1. Marginal invariance across overlapping contexts (Bonferroni Hoeffding).
    ones: dict[tuple[int, int], int] = defaultdict(int)
    counts: dict[tuple[int, int], int] = defaultdict(int)
    schedule = [
        c_idx
        for _ in range(config.disturb_rounds_per_clique)
        for c_idx in support
    ]
    rng.shuffle(schedule)
    for c_idx in schedule:
        clique = cliques[c_idx]
        order = [clique[int(i)] for i in rng.permutation(len(clique))]
        outcomes = _run_clique_fresh(
            substrate, channel, order, is_fresh_round=is_fresh_round
        )
        for act, sym in zip(order, outcomes, strict=True):
            if sym not in sym_to_bit:
                return (
                    False,
                    1.0,
                    0.0,
                    0.0,
                    Refusal(
                        reason="WITNESS_INVALID",
                        detail=f"unexpected symbol {sym!r} during disturbance check",
                    ),
                )
            ones[(act, c_idx)] += sym_to_bit[sym]
            counts[(act, c_idx)] += 1

    pair_tests: list[tuple[int, int, int]] = []
    for var, cs in sorted(overlapping.items()):
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                pair_tests.append((var, cs[i], cs[j]))

    n_tests = max(1, len(pair_tests))
    max_diff = 0.0
    worst_cutoff = 1.0
    for var, c1, c2 in pair_tests:
        n1 = counts[(var, c1)]
        n2 = counts[(var, c2)]
        if n1 == 0 or n2 == 0:
            continue
        p1 = ones[(var, c1)] / n1
        p2 = ones[(var, c2)] / n2
        diff = abs(p1 - p2)
        cutoff = math.sqrt(
            math.log(2.0 * n_tests / config.disturb_alpha)
            * (0.5 / n1 + 0.5 / n2)
        )
        if diff > max_diff:
            max_diff = diff
            worst_cutoff = cutoff
        if diff > cutoff:
            return (
                False,
                max_diff,
                cutoff,
                0.0,
                Refusal(
                    reason="DISTURBANCE_VIOLATION",
                    detail=(
                        f"marginal mismatch on observable {var} between cliques "
                        f"{c1} and {c2}: |{p1:.3f}-{p2:.3f}|={diff:.3f} > {cutoff:.3f}"
                    ),
                ),
            )

    # 2. Cross-context projective boundary persistence (persistent_zero_reset only):
    #    measure `var` in clique c1, then execute c2 with commuting partner(s) BEFORE
    #    re-measuring `var`. On any non-disturbing projective system, `var` must keep
    #    its outcome (up to physical noise), defeating both uniform-marginal AND
    #    last-action-caching context-signaling classical fakers.
    max_flip_rate = 0.0
    if not is_fresh_round and config.boundary_pairs_per_edge > 0:
        for var, c1, c2 in pair_tests:
            c1_rest = [a for a in cliques[c1] if a != var]
            c2_rest = [a for a in cliques[c2] if a != var]
            flips = 0
            total = config.boundary_pairs_per_edge
            for _ in range(total):
                order1 = [c1_rest[int(i)] for i in rng.permutation(len(c1_rest))] + [var]
                c2_perm = [c2_rest[int(i)] for i in rng.permutation(len(c2_rest))]
                # Place `var` after the commuting partners in c2 so a last-action-caching
                # signaling faker cannot trivially echo its previous output.
                order2 = [*c2_perm, var]
                out1 = _run_clique_fresh(
                    substrate, channel, order1, is_fresh_round=False
                )
                out2 = _run_clique_fresh(
                    substrate, channel, order2, is_fresh_round=False
                )
                if out1[-1] != out2[-1]:
                    flips += 1
            flip_rate = flips / total
            if flip_rate > max_flip_rate:
                max_flip_rate = flip_rate
            if flip_rate > config.boundary_flip_threshold:
                return (
                    False,
                    max_diff,
                    worst_cutoff,
                    max_flip_rate,
                    Refusal(
                        reason="DISTURBANCE_VIOLATION",
                        detail=(
                            f"cross-context boundary persistence failed for observable "
                            f"{var} across cliques ({c1}, {c2}): flip_rate="
                            f"{flip_rate:.3f} > {config.boundary_flip_threshold:.3f}"
                        ),
                    ),
                )

    return True, max_diff, worst_cutoff, max_flip_rate, None


def audit_contextuality_contract(
    substrate: OpaqueSubstrate,
    contract: OperationalLawContract,
    config: ContextualityAuditConfig,
) -> ContextualityAuditResult:
    """Independently certify or refuse a SHA-256-committed contextuality contract."""
    if not (0.0 < config.alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {config.alpha}")
    if config.max_trials < 1:
        raise ValueError(f"max_trials must be >= 1, got {config.max_trials}")
    threshold = Fraction(1) / Fraction(str(config.alpha))

    if not verify_contract_sha256(contract):
        return ContextualityAuditResult(
            certified=False,
            trials_used=0,
            final_wealth=Fraction(1),
            threshold=threshold,
            max_marginal_diff=0.0,
            hoeffding_cutoff=0.0,
            max_boundary_flip_rate=0.0,
            disturbance_passed=False,
            refusal=Refusal("CONTRACT_TAMPERED", "contract SHA-256 digest mismatch"),
        )

    actual_mode = substrate_emitter_mode(substrate)
    if actual_mode != contract.emitter_mode:
        return ContextualityAuditResult(
            certified=False,
            trials_used=0,
            final_wealth=Fraction(1),
            threshold=threshold,
            max_marginal_diff=0.0,
            hoeffding_cutoff=0.0,
            max_boundary_flip_rate=0.0,
            disturbance_passed=False,
            refusal=Refusal(
                "WITNESS_INVALID",
                f"emitter_mode mismatch: contract={contract.emitter_mode}, "
                f"substrate={actual_mode}",
            ),
        )

    def _invalid(reason: RefusalReason, detail: str) -> ContextualityAuditResult:
        return ContextualityAuditResult(
            certified=False,
            trials_used=0,
            final_wealth=Fraction(1),
            threshold=threshold,
            max_marginal_diff=0.0,
            hoeffding_cutoff=0.0,
            max_boundary_flip_rate=0.0,
            disturbance_passed=False,
            refusal=Refusal(reason, detail),
        )

    if contract.kind != "CONTEXTUALITY":
        return _invalid(
            "WITNESS_INVALID",
            f"expected CONTEXTUALITY contract, got {contract.kind}",
        )
    if (
        contract.n_actions != substrate.n_actions
        or contract.n_channels != substrate.n_channels
    ):
        return _invalid(
            "WITNESS_INVALID",
            "contract dimensions do not match substrate",
        )

    witness = contract.witness
    if witness is None:
        return _invalid(
            "NO_OBSTRUCTION_FOUND",
            "contract carries no contextuality obstruction witness",
        )

    if witness.emitter_mode != contract.emitter_mode:
        return _invalid(
            "WITNESS_INVALID",
            f"witness emitter_mode {witness.emitter_mode} != contract {contract.emitter_mode}",
        )
    if not (0 <= witness.channel < contract.n_channels):
        return _invalid(
            "WITNESS_INVALID",
            f"witness channel {witness.channel} out of range 0..{contract.n_channels - 1}",
        )

    sym_to_bit = dict(witness.symbol_map)
    if (
        len(witness.symbol_map) != 2
        or len(sym_to_bit) != 2
        or set(sym_to_bit.values()) != {0, 1}
    ):
        return _invalid(
            "WITNESS_INVALID",
            "symbol_map must be a bijection from 2 distinct raw symbols onto {0, 1}",
        )

    if len(witness.variables) != len(set(witness.variables)) or any(
        not (0 <= v < contract.n_actions) for v in witness.variables
    ):
        return _invalid(
            "WITNESS_INVALID",
            "witness variables must be distinct action indices within contract.n_actions",
        )
    if len(witness.cliques) != len(witness.matrix_a):
        return _invalid(
            "WITNESS_INVALID",
            "witness cliques length does not match matrix_a row count",
        )
    for clique in witness.cliques:
        if len(clique) != len(set(clique)) or any(
            not (0 <= a < contract.n_actions) for a in clique
        ):
            return _invalid(
                "WITNESS_INVALID",
                "each clique must contain distinct action indices within contract.n_actions",
            )
    expected_matrix = tuple(
        tuple(1 if v in clique else 0 for v in witness.variables)
        for clique in witness.cliques
    )
    if tuple(tuple(row) for row in witness.matrix_a) != expected_matrix:
        return _invalid(
            "WITNESS_INVALID",
            "matrix_a incidence entries do not match committed cliques and variables",
        )

    if not verify_f2_dual(witness.matrix_a, witness.rhs_b, witness.dual_y):
        return _invalid(
            "WITNESS_INVALID",
            "dual witness fails exact y^T A = 0, y^T b = 1 (mod 2) check",
        )

    support = witness.support_indices
    s = len(support)
    lam = witness.stake
    if not (Fraction(0) < lam < Fraction(s, s - 1)):
        return _invalid(
            "WITNESS_INVALID",
            f"committed stake {lam} not strictly inside (0, {s}/{s - 1})",
        )

    is_fresh_round = actual_mode == "fresh_round_emitter"
    rng = np.random.default_rng(config.seed)

    # Fresh post-commitment no-disturbance check (rejects Arm 3d signaling fakers).
    ok_dist, max_diff, cutoff, max_flip, dist_refusal = _check_no_disturbance(
        substrate,
        witness.channel,
        witness.cliques,
        support,
        sym_to_bit,
        is_fresh_round=is_fresh_round,
        config=config,
        rng=rng,
    )
    if not ok_dist:
        return ContextualityAuditResult(
            certified=False,
            trials_used=0,
            final_wealth=Fraction(1),
            threshold=threshold,
            max_marginal_diff=max_diff,
            hoeffding_cutoff=cutoff,
            max_boundary_flip_rate=max_flip,
            disturbance_passed=False,
            refusal=dist_refusal,
        )

    # Fresh post-commitment exact Fraction Ville betting supermartingale.
    inv_s = Fraction(1, s)
    win_mult = Fraction(1) + lam * inv_s
    lose_mult = Fraction(1) + lam * (inv_s - Fraction(1))
    wealth = Fraction(1)
    violations = 0

    for t in range(1, config.max_trials + 1):
        c_idx = support[int(rng.integers(0, s))]
        clique = witness.cliques[c_idx]
        order = [clique[int(i)] for i in rng.permutation(len(clique))]
        outcomes = _run_clique_fresh(
            substrate, witness.channel, order, is_fresh_round=is_fresh_round
        )
        parity = 0
        for sym in outcomes:
            if sym not in sym_to_bit:
                return ContextualityAuditResult(
                    certified=False,
                    trials_used=t,
                    final_wealth=wealth,
                    threshold=threshold,
                    max_marginal_diff=max_diff,
                    hoeffding_cutoff=cutoff,
                    max_boundary_flip_rate=max_flip,
                    disturbance_passed=True,
                    refusal=Refusal(
                        "WITNESS_INVALID",
                        f"unexpected symbol {sym!r} during betting trial",
                    ),
                    observed_violation_rate=violations / t,
                )
            parity ^= sym_to_bit[sym]
        violated = parity != witness.rhs_b[c_idx]
        if violated:
            violations += 1
            wealth *= lose_mult
        else:
            wealth *= win_mult
        if wealth >= threshold:
            return ContextualityAuditResult(
                certified=True,
                trials_used=t,
                final_wealth=wealth,
                threshold=threshold,
                max_marginal_diff=max_diff,
                hoeffding_cutoff=cutoff,
                max_boundary_flip_rate=max_flip,
                disturbance_passed=True,
                observed_violation_rate=violations / t,
            )

    return ContextualityAuditResult(
        certified=False,
        trials_used=config.max_trials,
        final_wealth=wealth,
        threshold=threshold,
        max_marginal_diff=max_diff,
        hoeffding_cutoff=cutoff,
        max_boundary_flip_rate=max_flip,
        disturbance_passed=True,
        refusal=Refusal(
            "NO_OBSTRUCTION_FOUND",
            f"supermartingale did not cross threshold {threshold} in {config.max_trials} trials",
        ),
        observed_violation_rate=violations / config.max_trials,
    )


def audit_steering_contract(
    substrate: OpaqueSubstrate,
    contract: OperationalLawContract,
    planner: SteeringPlanner,
    *,
    current_obs: Sequence[int],
    targets: Sequence[Sequence[tuple[int, int]]],
    decoy_targets: Sequence[Sequence[tuple[int, int]]] = (),
    unreachable_targets: Sequence[Sequence[tuple[int, int]]] = (),
    config: SteeringAuditConfig,
) -> SteeringAuditResult:
    """Independently adjudicate unseen open-loop steering targets and refusals."""
    def _tampered(detail: str) -> SteeringAuditResult:
        return SteeringAuditResult(
            hits=0,
            total_targets=len(targets),
            target_outcomes=(),
            decoy_refusals=0,
            total_decoys=len(decoy_targets),
            unreachable_refusals=0,
            total_unreachable=len(unreachable_targets),
            refusal=Refusal("CONTRACT_TAMPERED", detail),
        )

    if not verify_contract_sha256(contract):
        return _tampered("contract SHA-256 digest mismatch")
    if contract.kind != "STEERING" or contract.steering_summary is None:
        return _tampered("contract is not a valid STEERING contract with summary")
    if (
        contract.n_actions != substrate.n_actions
        or contract.n_channels != substrate.n_channels
        or substrate_emitter_mode(substrate) != contract.emitter_mode
    ):
        return _tampered("contract dimensions or emitter_mode do not match substrate")
    summary = contract.steering_summary
    if planner.fingerprint() != summary.model_fingerprint:
        return _tampered("planner fingerprint does not match committed contract")
    if len(planner.seen_joint_states) != summary.seen_joint_states_count:
        return _tampered(
            "planner seen_joint_states count does not match committed contract"
        )

    obs: tuple[int, ...] = tuple(current_obs)
    seen = planner.seen_joint_states
    active_set = set(summary.active_channels)

    hits = 0
    outcomes: list[tuple[tuple[tuple[int, int], ...], bool, int, str]] = []

    for raw_target in targets:
        target = tuple(sorted((int(c), int(v)) for c, v in raw_target))
        target_map = dict(target)
        # Ensure the target joint state was never seen during exploration when full
        # and require_unseen is enabled (default True).
        if config.require_unseen and active_set and active_set.issubset(target_map.keys()):
            if any(tuple(s[c] for c in sorted(active_set)) == tuple(target_map[c] for c in sorted(active_set)) for s in seen):
                outcomes.append((target, False, 0, "TARGET_ALREADY_SEEN"))
                continue

        decision: Any = planner.compile_open_loop_plan(
            obs, target, max_steps=config.max_steps
        )
        if isinstance(decision, Refusal):
            outcomes.append((target, False, 0, decision.reason))
            continue

        if len(decision.actions) > config.max_steps:
            outcomes.append((target, False, len(decision.actions), "BUDGET_EXCEEDED"))
            continue

        # Execute strictly open-loop with zero mid-plan feedback and zero retries.
        start_obs = obs
        for act in decision.actions:
            obs = substrate.step(act)
        planner.advance_after_plan(start_obs, decision.actions)

        hit = all(obs[c] == v for c, v in target)
        if hit:
            hits += 1
        outcomes.append((target, hit, len(decision.actions), "HIT" if hit else "MISS"))

    decoy_refusals = 0
    for raw_decoy in decoy_targets:
        d_target = tuple(sorted((int(c), int(v)) for c, v in raw_decoy))
        decision = planner.compile_open_loop_plan(
            obs, d_target, max_steps=config.max_steps
        )
        if isinstance(decision, Refusal) and decision.reason == "UNCONTROLLABLE_CHANNEL":
            decoy_refusals += 1

    unreachable_refusals = 0
    for raw_unreach in unreachable_targets:
        u_target = tuple(sorted((int(c), int(v)) for c, v in raw_unreach))
        decision = planner.compile_open_loop_plan(
            obs, u_target, max_steps=config.max_steps
        )
        if isinstance(decision, Refusal) and decision.reason == "IRREVERSIBLE_UNREACHABLE":
            unreachable_refusals += 1

    return SteeringAuditResult(
        hits=hits,
        total_targets=len(targets),
        target_outcomes=tuple(outcomes),
        decoy_refusals=decoy_refusals,
        total_decoys=len(decoy_targets),
        unreachable_refusals=unreachable_refusals,
        total_unreachable=len(unreachable_targets),
    )
