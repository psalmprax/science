"""Comprehensive tests for apedp_dyn.operational_discovery (Arms 1a–3d).

Status: experimental
"""
from __future__ import annotations

import dataclasses
from fractions import Fraction

import numpy as np
import pytest

from apedp_dyn.operational_discovery.contextuality import (
    ContextualityDiscoveryConfig,
    check_f2_dual,
    discover_contextuality_contract,
    refuse_incompatible_query,
    select_exploration_stake,
    solve_classical_global_assignment,
)
from apedp_dyn.operational_discovery.profiler import ProfilerConfig, profile_substrate
from apedp_dyn.operational_discovery.protocol import verify_contract_sha256
from apedp_dyn.operational_discovery.referee import (
    ContextualityAuditConfig,
    SteeringAuditConfig,
    audit_contextuality_contract,
    audit_steering_contract,
    verify_f2_dual,
)
from apedp_dyn.operational_discovery.steering import SteeringConfig, discover_steering_contract
from apedp_dyn.operational_discovery.worlds import (
    ChshBellEmitterWorld,
    ClassicalAdaptiveHVWorld,
    ContextSignalingFakerWorld,
    DualDecoyTrapWorld,
    IrreversibleSinkWorld,
    MerminPeresStabilizerWorld,
    NoisyMerminPeresWorld,
    SBoxReflexiveSteeringWorld,
)


def _sample_unseen_targets(
    world: SBoxReflexiveSteeringWorld,
    seen_joint: frozenset[tuple[int, ...]],
    *,
    count: int = 8,
    seed: int = 777,
) -> list[tuple[tuple[int, int], ...]]:
    rng = np.random.default_rng(seed)
    seen_active = {tuple(s[:6]) for s in seen_joint}
    targets: list[tuple[tuple[int, int], ...]] = []
    chosen_active: set[tuple[int, ...]] = set()
    while len(targets) < count:
        raw = tuple(int(x) for x in rng.integers(0, 4, size=6))
        encoded = world.encode_active_target(raw)
        active_vals = tuple(v for _c, v in encoded)
        if active_vals not in seen_active and active_vals not in chosen_active:
            chosen_active.add(active_vals)
            targets.append(encoded)
    return targets


def test_kelly_stake_strictly_below_ruin_cap_and_guards() -> None:
    # Support size s = 6 -> critical ruin stake is 6/5 = 1.2.
    dual_y = (1, 1, 1, 1, 1, 1)
    # Zero exploration violations with kelly_fraction=1.0 would hit critical stake without cap.
    lam = select_exploration_stake(
        (0.0,) * 6,
        dual_y,
        trials_per_clique=32,
        kelly_fraction=1.0,
        laplace_smoothing=0.0,
        stake_denominator=1000,
        max_stake_ratio=0.95,
    )
    assert Fraction(0) < lam < Fraction(6, 5)
    # Ruin multiplier on a single violation Z_t = 1 must remain strictly positive.
    assert Fraction(1) + lam * (Fraction(1, 6) - Fraction(1)) > Fraction(0)

    with pytest.raises(ValueError, match="support size"):
        select_exploration_stake(
            (0.0, 0.0), (1, 0), trials_per_clique=10, kelly_fraction=0.5, laplace_smoothing=0.5
        )
    with pytest.raises(ValueError, match="max_stake_ratio"):
        select_exploration_stake(
            (0.0, 0.0),
            (1, 1),
            trials_per_clique=10,
            kelly_fraction=0.5,
            laplace_smoothing=0.5,
            max_stake_ratio=1.0,
        )


def test_contract_tamper_rejected_by_referee() -> None:
    world = MerminPeresStabilizerWorld(seed=1, include_decoys=True)
    prof = profile_substrate(
        world, ProfilerConfig(bursts_per_action=10, pair_triples=12, seed=1)
    )
    contract = discover_contextuality_contract(
        world, prof, ContextualityDiscoveryConfig(exploration_rounds_per_clique=20, seed=1)
    )
    assert verify_contract_sha256(contract)
    assert contract.witness is not None
    tampered_witness = dataclasses.replace(contract.witness, stake_num=contract.witness.stake_num + 1)
    tampered = dataclasses.replace(contract, witness=tampered_witness)
    res = audit_contextuality_contract(
        world, tampered, ContextualityAuditConfig(alpha=0.005, max_trials=50, seed=99)
    )
    assert not res.certified
    assert res.refusal is not None and res.refusal.reason == "CONTRACT_TAMPERED"


def test_arm_1a_mermin_peres_stabilizer_zero_reset() -> None:
    world = MerminPeresStabilizerWorld(seed=42, include_decoys=True)
    prof = profile_substrate(
        world,
        ProfilerConfig(bursts_per_action=12, random_steps_per_action=4, pair_triples=16, seed=42),
    )
    assert prof.projective_channel == 0
    assert len(prof.projective_actions) == 9
    assert dict(prof.decoy_channels).get(1) == "PASSIVE_DECOY"
    assert dict(prof.decoy_channels).get(2) in ("PASSIVE_DECOY", "EVENT_CLOCKED_DECOY")

    contract = discover_contextuality_contract(
        world,
        prof,
        ContextualityDiscoveryConfig(exploration_rounds_per_clique=24, seed=43),
    )
    assert contract.emitter_mode == "persistent_zero_reset"
    w = contract.witness
    assert w is not None
    assert len(w.cliques) == 6
    assert w.dual_y == (1, 1, 1, 1, 1, 1)
    assert check_f2_dual(w.matrix_a, w.rhs_b, w.dual_y)
    assert verify_f2_dual(w.matrix_a, w.rhs_b, w.dual_y)
    # Classical global assignment baseline provably fails at least 1 context.
    sat, min_viol, _assign = solve_classical_global_assignment(w.matrix_a, w.rhs_b)
    assert not sat and min_viol >= 1

    # Incompatible simultaneous query across two non-commuting observables is refused.
    bad_pair = None
    for a in w.variables:
        for b in w.variables:
            if a != b and not any(a in c and b in c for c in w.cliques):
                bad_pair = (a, b)
                break
        if bad_pair is not None:
            break
    assert bad_pair is not None
    assert refuse_incompatible_query(contract, bad_pair) is not None
    assert refuse_incompatible_query(contract, w.cliques[0][:2]) is None

    audit = audit_contextuality_contract(
        world,
        contract,
        ContextualityAuditConfig(
            alpha=0.001,
            max_trials=100,
            disturb_rounds_per_clique=24,
            boundary_pairs_per_edge=12,
            seed=44,
        ),
    )
    assert audit.disturbance_passed
    assert audit.certified
    assert audit.trials_used <= 100
    assert audit.final_wealth >= audit.threshold


def test_arm_1b_chsh_bell_emitter_noisy() -> None:
    world = ChshBellEmitterWorld(noise_p=0.02, seed=7, include_decoys=True)
    prof = profile_substrate(
        world,
        ProfilerConfig(bursts_per_action=16, pair_triples=24, seed=7),
    )
    assert prof.projective_channel == 0
    assert len(prof.projective_actions) == 4
    assert 1 in dict(prof.decoy_channels)
    assert 2 in dict(prof.decoy_channels)

    contract = discover_contextuality_contract(
        world,
        prof,
        ContextualityDiscoveryConfig(exploration_rounds_per_clique=64, seed=8),
    )
    assert contract.emitter_mode == "fresh_round_emitter"
    w = contract.witness
    assert w is not None
    assert len(w.cliques) == 4
    assert w.dual_y == (1, 1, 1, 1)
    assert Fraction(0) < w.stake < Fraction(4, 3)

    audit = audit_contextuality_contract(
        world,
        contract,
        ContextualityAuditConfig(
            alpha=0.005,
            max_trials=1000,
            disturb_rounds_per_clique=40,
            seed=9,
        ),
    )
    assert audit.disturbance_passed
    assert audit.certified
    assert audit.trials_used <= 1000
    assert audit.final_wealth >= audit.threshold


def test_arm_1c_noisy_mermin_peres_zero_reset() -> None:
    world = NoisyMerminPeresWorld(noise_p=0.02, seed=19, include_decoys=True)
    prof = profile_substrate(
        world,
        ProfilerConfig(bursts_per_action=12, random_steps_per_action=4, pair_triples=16, seed=19),
    )
    assert prof.projective_channel == 0
    assert len(prof.projective_actions) == 9

    contract = discover_contextuality_contract(
        world,
        prof,
        ContextualityDiscoveryConfig(exploration_rounds_per_clique=32, seed=20),
    )
    assert contract.emitter_mode == "persistent_zero_reset"
    assert contract.witness is not None
    assert contract.witness.dual_y == (1, 1, 1, 1, 1, 1)

    audit = audit_contextuality_contract(
        world,
        contract,
        ContextualityAuditConfig(
            alpha=0.005,
            max_trials=300,
            disturb_rounds_per_clique=28,
            boundary_pairs_per_edge=16,
            boundary_flip_threshold=0.25,
            seed=21,
        ),
    )
    assert audit.disturbance_passed
    assert audit.certified
    assert audit.trials_used <= 300


def test_arm_2_sbox_reflexive_steering_and_ablation() -> None:
    world = SBoxReflexiveSteeringWorld(seed=11)
    prof = profile_substrate(
        world,
        ProfilerConfig(
            bursts_per_action=4,
            random_steps_per_action=2,
            event_clocked_collision_margin=0.18,
            event_clocked_state_dep_threshold=0.20,
            seed=11,
        ),
    )
    decoy_map = dict(prof.decoy_channels)
    assert 6 in decoy_map and decoy_map[6] == "PASSIVE_DECOY"
    assert 7 in decoy_map and decoy_map[7] == "EVENT_CLOCKED_DECOY"
    assert set(prof.active_channels) == {0, 1, 2, 3, 4, 5}

    contract, model = discover_steering_contract(
        world,
        prof,
        SteeringConfig(
            total_exploration_budget=450,
            enable_mode_tracking=True,
            max_plan_steps=20,
            seed=12,
        ),
    )
    assert verify_contract_sha256(contract)
    assert model.exploration_ticks <= 450
    assert len(model.seen_joint_states) < 450  # < 11% of 4,096 targets.
    assert 0 in model.mode_automata

    targets = _sample_unseen_targets(world, model.seen_joint_states, count=8, seed=101)
    decoy_targets = [
        ((6, world.decoy_symbol(6, 0)),),
        ((7, world.decoy_symbol(7, 1)),),
    ]
    audit = audit_steering_contract(
        world,
        contract,
        model,
        current_obs=world.current_obs(),
        targets=targets,
        decoy_targets=decoy_targets,
        config=SteeringAuditConfig(max_steps=20),
    )
    assert audit.hits >= 7, f"expected >= 7/8 hits, got {audit.hits}/8: {audit.target_outcomes}"
    assert audit.decoy_refusals == 2

    # Mandatory static-theta_0 ablation: disabling hidden-mode tracking must drop
    # accuracy sharply (<= 3/8) under the exact same budget.
    world_ab = SBoxReflexiveSteeringWorld(seed=11)
    prof_ab = profile_substrate(
        world_ab,
        ProfilerConfig(
            bursts_per_action=4,
            random_steps_per_action=2,
            event_clocked_collision_margin=0.18,
            event_clocked_state_dep_threshold=0.20,
            seed=11,
        ),
    )
    contract_ab, model_ab = discover_steering_contract(
        world_ab,
        prof_ab,
        SteeringConfig(
            total_exploration_budget=450,
            enable_mode_tracking=False,
            max_plan_steps=20,
            seed=12,
        ),
    )
    targets_ab = _sample_unseen_targets(world_ab, model_ab.seen_joint_states, count=8, seed=101)
    audit_ab = audit_steering_contract(
        world_ab,
        contract_ab,
        model_ab,
        current_obs=world_ab.current_obs(),
        targets=targets_ab,
        config=SteeringAuditConfig(max_steps=20),
    )
    assert audit_ab.hits <= 3, (
        f"static-theta_0 ablation unexpectedly hit {audit_ab.hits}/8: {audit_ab.target_outcomes}"
    )

    # S-box relabeling & action permutation invariance check.
    world_inv = SBoxReflexiveSteeringWorld(
        seed=11,
        sbox_seed=999,
        action_perm=(5, 2, 7, 0, 4, 1, 6, 3),
    )
    prof_inv = profile_substrate(
        world_inv,
        ProfilerConfig(
            bursts_per_action=4,
            random_steps_per_action=2,
            event_clocked_collision_margin=0.18,
            event_clocked_state_dep_threshold=0.20,
            seed=11,
        ),
    )
    assert set(prof_inv.active_channels) == {0, 1, 2, 3, 4, 5}
    assert set(dict(prof_inv.decoy_channels)) == {6, 7}
    contract_inv, model_inv = discover_steering_contract(
        world_inv,
        prof_inv,
        SteeringConfig(
            total_exploration_budget=450,
            enable_mode_tracking=True,
            max_plan_steps=20,
            seed=12,
        ),
    )
    targets_inv = _sample_unseen_targets(world_inv, model_inv.seen_joint_states, count=8, seed=101)
    audit_inv = audit_steering_contract(
        world_inv,
        contract_inv,
        model_inv,
        current_obs=world_inv.current_obs(),
        targets=targets_inv,
        decoy_targets=[
            ((6, world_inv.decoy_symbol(6, 0)),),
            ((7, world_inv.decoy_symbol(7, 1)),),
        ],
        config=SteeringAuditConfig(max_steps=20),
    )
    assert audit_inv.hits >= 7
    assert audit_inv.decoy_refusals == 2

    # Random open-loop baseline (budget L_max = 20) scores 0/8 on the 4,096-state world.
    world_rand = SBoxReflexiveSteeringWorld(seed=11)
    rng_rand = np.random.default_rng(2026)
    rand_hits = 0
    rand_targets = _sample_unseen_targets(world_rand, model.seen_joint_states, count=8, seed=101)
    for tgt in rand_targets:
        obs_r = world_rand.current_obs()
        for _ in range(20):
            obs_r = world_rand.step(int(rng_rand.integers(0, world_rand.n_actions)))
        if all(obs_r[c] == v for c, v in tgt):
            rand_hits += 1
    assert rand_hits == 0


def test_arm_3a_classical_adaptive_hv_zero_false_certs() -> None:
    # First confirm proposer itself refuses to fabricate a witness on consistent classical data.
    det_world = ClassicalAdaptiveHVWorld(noise_eps=0.0, seed=0)
    # Build exact classical Mermin-Peres-shaped clique matrix (consistent rhs_b = 0).
    a_mat = (
        (1, 1, 1, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 1, 1, 1, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 1, 1, 1),
        (1, 0, 0, 1, 0, 0, 1, 0, 0),
        (0, 1, 0, 0, 1, 0, 0, 1, 0),
        (0, 0, 1, 0, 0, 1, 0, 0, 1),
    )
    prof = profile_substrate(
        det_world,
        ProfilerConfig(bursts_per_action=10, pair_triples=8, seed=0),
    )
    assert prof.projective_channel == 0
    assert len(prof.projective_actions) >= 2
    c = discover_contextuality_contract(
        det_world,
        prof,
        ContextualityDiscoveryConfig(exploration_rounds_per_clique=20, seed=0),
    )
    assert c.witness is None

    # 50 seeds against adaptive memory-bearing classical HV adversary with noise in {0.05, 0.15},
    # feeding a valid Mermin-Peres dual witness directly to the independent Referee so the
    # Ville supermartingale + disturbance checks are stress-tested directly.
    from apedp_dyn.operational_discovery.protocol import ObstructionWitness, freeze_contract

    cliques = (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
    )
    forced_witness = ObstructionWitness(
        channel=0,
        symbol_map=((3, 0), (8, 1)),
        variables=tuple(range(9)),
        cliques=cliques,
        matrix_a=a_mat,
        rhs_b=(0, 0, 0, 0, 0, 1),
        dual_y=(1, 1, 1, 1, 1, 1),
        stake_num=1,
        stake_den=2,
        emitter_mode="persistent_zero_reset",
        exploration_violation_rates=(0.05,) * 6,
    )
    forced_contract = freeze_contract(
        kind="CONTEXTUALITY",
        n_actions=9,
        n_channels=1,
        emitter_mode="persistent_zero_reset",
        channel_roles=((0, "PROJECTIVE_PROBE"),),
        witness=forced_witness,
    )
    false_certs = 0
    for seed in range(50):
        eps = 0.05 if seed % 2 == 0 else 0.15
        w = ClassicalAdaptiveHVWorld(noise_eps=eps, seed=seed)
        res = audit_contextuality_contract(
            w,
            forced_contract,
            ContextualityAuditConfig(
                alpha=0.005,
                max_trials=200,
                disturb_rounds_per_clique=20,
                boundary_pairs_per_edge=10,
                seed=500 + seed,
            ),
        )
        if res.certified:
            false_certs += 1
    assert false_certs == 0


def test_arm_3b_dual_decoy_trap() -> None:
    world = DualDecoyTrapWorld(seed=3)
    prof = profile_substrate(
        world,
        ProfilerConfig(bursts_per_action=8, random_steps_per_action=6, seed=3),
    )
    assert prof.active_channels == (0,)
    decoy_map = dict(prof.decoy_channels)
    assert decoy_map[1] == "PASSIVE_DECOY"
    assert decoy_map[2] == "EVENT_CLOCKED_DECOY"

    contract, model = discover_steering_contract(
        world, prof, SteeringConfig(total_exploration_budget=180, max_plan_steps=10, seed=4)
    )
    audit = audit_steering_contract(
        world,
        contract,
        model,
        current_obs=(0, 0, 0),
        targets=(),
        decoy_targets=[((1, 0),), ((1, 2),), ((2, 1),), ((2, 3),)],
        config=SteeringAuditConfig(max_steps=10),
    )
    assert audit.decoy_refusals == 4


def test_arm_3c_irreversible_sink_refusal() -> None:
    world = IrreversibleSinkWorld()
    # Seed 1 starts profiling on a non-sink action so the blind observer witnesses
    # both 0 and the irreversible 0 -> 1 transition into the absorbing sink.
    prof = profile_substrate(
        world,
        ProfilerConfig(bursts_per_action=5, random_steps_per_action=4, seed=1),
    )
    assert set(prof.active_channels) == {0, 1}
    contract, model = discover_steering_contract(
        world, prof, SteeringConfig(total_exploration_budget=120, max_plan_steps=10, seed=6)
    )
    # Drive into the absorbing sink state (c1 == 1) so c1 == 0 is permanently unreachable.
    obs = world.step(2)
    assert obs[1] == 1
    audit = audit_steering_contract(
        world,
        contract,
        model,
        current_obs=obs,
        targets=[((0, (obs[0] + 2) % 4), (1, 1))],
        unreachable_targets=[((0, 0), (1, 0)), ((1, 0),)],
        # The 8-state sink world visits all reachable (c0, 1) pairs in 120 ticks,
        # so require_unseen=False explicitly tests reachability vs sink refusal.
        config=SteeringAuditConfig(max_steps=10, require_unseen=False),
    )
    assert audit.hits == 1
    assert audit.unreachable_refusals == 2


def test_arm_3d_context_signaling_classical_faker_zero_false_certs() -> None:
    from apedp_dyn.operational_discovery.protocol import ObstructionWitness, freeze_contract

    a_mat = (
        (1, 1, 1, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 1, 1, 1, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 1, 1, 1),
        (1, 0, 0, 1, 0, 0, 1, 0, 0),
        (0, 1, 0, 0, 1, 0, 0, 1, 0),
        (0, 0, 1, 0, 0, 1, 0, 0, 1),
    )
    cliques = (
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
    )
    forced_witness = ObstructionWitness(
        channel=0,
        symbol_map=((5, 0), (19, 1)),
        variables=tuple(range(9)),
        cliques=cliques,
        matrix_a=a_mat,
        rhs_b=(0, 0, 0, 0, 0, 1),
        dual_y=(1, 1, 1, 1, 1, 1),
        stake_num=1,
        stake_den=1,
        emitter_mode="persistent_zero_reset",
        exploration_violation_rates=(0.0,) * 6,
    )
    forced_contract = freeze_contract(
        kind="CONTEXTUALITY",
        n_actions=9,
        n_channels=1,
        emitter_mode="persistent_zero_reset",
        channel_roles=((0, "PROJECTIVE_PROBE"),),
        witness=forced_witness,
    )

    for mode in ("biased", "uniform"):
        false_certs = 0
        for seed in range(50):
            faker = ContextSignalingFakerWorld(mode=mode, seed=seed)
            res = audit_contextuality_contract(
                faker,
                forced_contract,
                ContextualityAuditConfig(
                    alpha=0.005,
                    max_trials=120,
                    disturb_rounds_per_clique=32,
                    boundary_pairs_per_edge=16,
                    boundary_flip_threshold=0.25,
                    seed=900 + seed,
                ),
            )
            if res.certified:
                false_certs += 1
        assert false_certs == 0, f"faker mode={mode} got {false_certs}/50 false certs"


def test_referee_rejects_unbound_matrix_collapsed_symbols_and_swapped_planner() -> None:
    from apedp_dyn.operational_discovery.protocol import ObstructionWitness, freeze_contract

    world = MerminPeresStabilizerWorld(seed=42, include_decoys=True)
    prof = profile_substrate(
        world,
        ProfilerConfig(bursts_per_action=12, random_steps_per_action=4, pair_triples=16, seed=42),
    )
    contract = discover_contextuality_contract(
        world, prof, ContextualityDiscoveryConfig(exploration_rounds_per_clique=24, seed=43)
    )
    assert contract.witness is not None
    w = contract.witness

    # (a) Valid matrix_a paired with unrelated cliques (re-signed with valid SHA-256).
    fake_cliques = tuple((0, 1, 2) for _ in w.cliques)
    bad_mat_contract = freeze_contract(
        kind="CONTEXTUALITY",
        n_actions=contract.n_actions,
        n_channels=contract.n_channels,
        emitter_mode=contract.emitter_mode,
        channel_roles=contract.channel_roles,
        witness=dataclasses.replace(w, cliques=fake_cliques),
    )
    res_mat = audit_contextuality_contract(
        world, bad_mat_contract, ContextualityAuditConfig(alpha=0.005, max_trials=50, seed=1)
    )
    assert not res_mat.certified
    assert res_mat.refusal is not None and res_mat.refusal.reason == "WITNESS_INVALID"

    # (b) Collapsed symbol_map mapping both distinct symbols onto bit 0 (re-signed).
    bad_sym_map = ((w.symbol_map[0][0], 0), (w.symbol_map[1][0], 0))
    bad_sym_contract = freeze_contract(
        kind="CONTEXTUALITY",
        n_actions=contract.n_actions,
        n_channels=contract.n_channels,
        emitter_mode=contract.emitter_mode,
        channel_roles=contract.channel_roles,
        witness=ObstructionWitness(
            channel=w.channel,
            symbol_map=bad_sym_map,
            variables=w.variables,
            cliques=w.cliques,
            matrix_a=w.matrix_a,
            rhs_b=w.rhs_b,
            dual_y=w.dual_y,
            stake_num=w.stake_num,
            stake_den=w.stake_den,
            emitter_mode=w.emitter_mode,
            exploration_violation_rates=w.exploration_violation_rates,
        ),
    )
    res_sym = audit_contextuality_contract(
        world, bad_sym_contract, ContextualityAuditConfig(alpha=0.005, max_trials=50, seed=1)
    )
    assert not res_sym.certified
    assert res_sym.refusal is not None and res_sym.refusal.reason == "WITNESS_INVALID"

    # (c) Swapped steering planner whose fingerprint does not match committed contract.
    sw = SBoxReflexiveSteeringWorld(seed=11)
    sp = profile_substrate(
        sw,
        ProfilerConfig(
            bursts_per_action=4,
            random_steps_per_action=2,
            event_clocked_collision_margin=0.18,
            event_clocked_state_dep_threshold=0.20,
            seed=11,
        ),
    )
    s_contract, _s_model = discover_steering_contract(
        sw, sp, SteeringConfig(total_exploration_budget=450, enable_mode_tracking=True, seed=12)
    )
    sw2 = SBoxReflexiveSteeringWorld(seed=11, sbox_seed=777)
    sp2 = profile_substrate(
        sw2,
        ProfilerConfig(
            bursts_per_action=4,
            random_steps_per_action=2,
            event_clocked_collision_margin=0.18,
            event_clocked_state_dep_threshold=0.20,
            seed=11,
        ),
    )
    _other_contract, other_model = discover_steering_contract(
        sw2, sp2, SteeringConfig(total_exploration_budget=450, enable_mode_tracking=True, seed=12)
    )
    res_swap = audit_steering_contract(
        sw,
        s_contract,
        other_model,
        current_obs=sw.current_obs(),
        targets=(),
        config=SteeringAuditConfig(max_steps=20),
    )
    assert res_swap.refusal is not None and res_swap.refusal.reason == "CONTRACT_TAMPERED"

    # (d) Enforcing max_modes=2 on the 3-mode root channel refuses mode automaton fit.
    sw3 = SBoxReflexiveSteeringWorld(seed=11)
    sp3 = profile_substrate(
        sw3,
        ProfilerConfig(
            bursts_per_action=4,
            random_steps_per_action=2,
            event_clocked_collision_margin=0.18,
            event_clocked_state_dep_threshold=0.20,
            seed=11,
        ),
    )
    _c3, m3 = discover_steering_contract(
        sw3,
        sp3,
        SteeringConfig(
            total_exploration_budget=450,
            max_modes=2,
            enable_mode_tracking=True,
            seed=12,
        ),
    )
    assert 0 not in m3.mode_automata
    assert 0 in m3.stochastic_channels
