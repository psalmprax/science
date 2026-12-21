"""Phase 0 representation-invariant channel and action profiler.

Status: experimental

Operates exclusively on opaque symbol equality (``o1 == o2``) and empirical
counts -- invariant to arbitrary per-channel nonlinear S-box bijections and
arbitrary action permutations. Identifies:

* ``PASSIVE_DECOY`` channels (deterministic or stochastic processes independent
  of actions, including ``R^2 = 1.0`` passive cycles and sticky passive chains).
* ``EVENT_CLOCKED_DECOY`` channels (constant on an idle action, chaotic and
  state-/action-indiscriminate across moving actions).
* ``PROJECTIVE_PROBE`` channels (high self-repeat idempotence with non-trivial
  repeat-vs-switch contrast), for which a reset-free ``b -> a -> b``
  commutation/back-action matrix is then measured.
* ``STEERABLE_CHANNEL`` channels (non-decoy dynamical channels with structured
  action- and state-dependent transitions).

Forced ``(a, a)`` repeat bursts are kept strictly out of the classification
transition table (so they cannot inflate determinism or persistence), while
every actually executed step is retained in ``ProfileResult.trajectory`` so
downstream steering accounting never hides an observed joint state.

All thresholds and probe counts are explicit caller arguments in
:class:`ProfilerConfig`.
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict

import numpy as np

from apedp_dyn.operational_discovery.protocol import (
    ChannelRole,
    FreshRoundSubstrate,
    OpaqueSubstrate,
    substrate_emitter_mode,
)

__all__ = [
    "ChannelProfile",
    "ProfileResult",
    "ProfilerConfig",
    "profile_substrate",
]


@dataclasses.dataclass(frozen=True)
class ProfilerConfig:
    """Explicit caller-provided knobs for Phase 0 substrate profiling."""

    bursts_per_action: int = 12
    random_steps_per_action: int = 4
    pair_triples: int = 16
    action_contrast_threshold: float = 0.20
    idempotence_threshold: float = 0.78
    idempotence_contrast_threshold: float = 0.15
    event_clocked_collision_margin: float = 0.15
    event_clocked_state_dep_threshold: float = 0.18
    compatibility_threshold: float = 0.16
    seed: int = 0


@dataclasses.dataclass(frozen=True)
class ChannelProfile:
    """Measured representation-invariant diagnostics for one raw channel."""

    channel: int
    role: ChannelRole
    alphabet: tuple[int, ...]
    action_contrast_tv: float
    idempotence_contrast: float
    max_self_idempotence: float
    min_self_idempotence: float
    moving_collision_rate: float
    moving_state_dependence: float
    projective_actions: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class ProfileResult:
    """Complete output of Phase 0 channel screening and commutation analysis."""

    channel_profiles: tuple[ChannelProfile, ...]
    active_channels: tuple[int, ...]
    decoy_channels: tuple[tuple[int, ChannelRole], ...]
    projective_channel: int | None
    projective_actions: tuple[int, ...]
    disturbance_matrix: tuple[tuple[int, int, float], ...]
    compatibility_graph: tuple[tuple[int, tuple[int, ...]], ...]
    trajectory: tuple[tuple[tuple[int, ...], int, tuple[int, ...]], ...]
    last_obs: tuple[int, ...]
    ticks_used: int


def _maybe_new_round(substrate: OpaqueSubstrate) -> None:
    if (
        substrate_emitter_mode(substrate) == "fresh_round_emitter"
        and isinstance(substrate, FreshRoundSubstrate)
    ):
        substrate.new_round()


def _tv_distance(counts_a: Counter[int], counts_b: Counter[int]) -> float:
    total_a = sum(counts_a.values())
    total_b = sum(counts_b.values())
    if total_a == 0 or total_b == 0:
        return 0.0
    keys = set(counts_a) | set(counts_b)
    diff = sum(
        abs(counts_a.get(k, 0) / total_a - counts_b.get(k, 0) / total_b)
        for k in keys
    )
    return 0.5 * diff


def _unbiased_collision_rate_and_weight(counts: Counter[int]) -> tuple[float, int] | None:
    total = sum(counts.values())
    if total < 2:
        return None
    weight = total * (total - 1)
    matches = sum(c * (c - 1) for c in counts.values())
    return matches / weight, weight


def _unbiased_l2_distance_sq(counts_a: Counter[int], counts_b: Counter[int]) -> float | None:
    """Unbiased estimator of ``sum_x (p_a(x) - p_b(x))^2`` using collision rates."""
    na = sum(counts_a.values())
    nb = sum(counts_b.values())
    if na < 2 or nb < 2:
        return None
    ca = sum(c * (c - 1) for c in counts_a.values()) / (na * (na - 1))
    cb = sum(c * (c - 1) for c in counts_b.values()) / (nb * (nb - 1))
    keys = set(counts_a) & set(counts_b)
    cross = sum(counts_a[k] * counts_b[k] for k in keys) / (na * nb)
    return ca + cb - 2.0 * cross


def _profile_single_channel(
    channel: int,
    n_actions: int,
    transitions: list[tuple[tuple[int, ...], int, tuple[int, ...]]],
    repeat_pairs: dict[int, list[tuple[int, int]]],
    switch_pairs: dict[tuple[int, int], list[tuple[int, int]]],
    config: ProfilerConfig,
) -> ChannelProfile:
    alphabet_set: set[int] = set()
    by_state_action: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    self_persist_by_action: dict[int, list[int]] = defaultdict(list)

    for obs_prev, act, obs_next in transitions:
        o0 = obs_prev[channel]
        o1 = obs_next[channel]
        alphabet_set.add(o0)
        alphabet_set.add(o1)
        by_state_action[(o0, act)][o1] += 1
        self_persist_by_action[act].append(1 if o1 == o0 else 0)

    for pairs in repeat_pairs.values():
        for o1, o2 in pairs:
            alphabet_set.add(o1)
            alphabet_set.add(o2)
    for pairs in switch_pairs.values():
        for o1, o2 in pairs:
            alphabet_set.add(o1)
            alphabet_set.add(o2)

    alphabet = tuple(sorted(alphabet_set))
    alpha_size = len(alphabet)
    if alpha_size <= 1:
        return ChannelProfile(
            channel=channel,
            role="PASSIVE_DECOY",
            alphabet=alphabet,
            action_contrast_tv=0.0,
            idempotence_contrast=0.0,
            max_self_idempotence=1.0,
            min_self_idempotence=1.0,
            moving_collision_rate=1.0,
            moving_state_dependence=0.0,
            projective_actions=(),
        )

    # 1. Self-repeat idempotence R_idemp(c, a) and repeat-vs-switch contrast.
    r_idemp: dict[int, float] = {}
    for a in range(n_actions):
        pairs = repeat_pairs.get(a, [])
        if pairs:
            r_idemp[a] = sum(1 for x, y in pairs if x == y) / len(pairs)
        else:
            r_idemp[a] = 0.0

    idemp_contrasts: list[float] = []
    for a in range(n_actions):
        other_rates = [
            sum(1 for x, y in pairs if x == y) / len(pairs)
            for (b, a2), pairs in switch_pairs.items()
            if a2 == a and b != a and pairs
        ]
        if other_rates:
            idemp_contrasts.append(r_idemp[a] - min(other_rates))
    idempotence_contrast = max(idemp_contrasts) if idemp_contrasts else 0.0
    max_self_idemp = max(r_idemp.values()) if r_idemp else 0.0
    min_self_idemp = min(r_idemp.values()) if r_idemp else 0.0

    # 2. Action-contrast score using unbiased L2 transition difference +
    #    conditional TV averaged over shared source states (excluding forced repeats).
    max_action_tv = 0.0
    for a in range(n_actions):
        for b in range(a + 1, n_actions):
            shared_tvs: list[float] = []
            shared_weights: list[int] = []
            for sym in alphabet:
                ca = by_state_action.get((sym, a))
                cb = by_state_action.get((sym, b))
                if ca and cb and sum(ca.values()) >= 2 and sum(cb.values()) >= 2:
                    est_sq = _unbiased_l2_distance_sq(ca, cb)
                    if est_sq is not None and est_sq > 0.05:
                        shared_tvs.append(_tv_distance(ca, cb))
                        shared_weights.append(min(sum(ca.values()), sum(cb.values())))
            if shared_weights:
                weighted_tv = sum(
                    tv * w for tv, w in zip(shared_tvs, shared_weights, strict=True)
                ) / sum(shared_weights)
                if weighted_tv > max_action_tv:
                    max_action_tv = weighted_tv

            pa = self_persist_by_action.get(a, [])
            pb = self_persist_by_action.get(b, [])
            if pa and pb:
                persist_diff = abs(sum(pa) / len(pa) - sum(pb) / len(pb))
                if persist_diff > max_action_tv:
                    max_action_tv = persist_diff

    # 3. Projective probe check (Born's rule: repeating the same measurement
    #    reproduces the same outcome while incompatible actions disturb it).
    #    Require >= 2 distinct symbols observed in repeat pairs AND at least one
    #    bidirectional symbol transition (a -> b and b -> a) so a one-way
    #    absorbing sink (0 -> 1 once, then (1, 1) forever) is never mistaken
    #    for a projective quantum probe.
    repeat_syms = {
        sym
        for pairs in repeat_pairs.values()
        for o1, o2 in pairs
        for sym in (o1, o2)
    }
    observed_edges = {
        (o1, o2)
        for pairs in switch_pairs.values()
        for o1, o2 in pairs
        if o1 != o2
    }
    has_bidirectional_edge = any((b, a) in observed_edges for a, b in observed_edges)
    projective_actions = tuple(
        a
        for a in range(n_actions)
        if r_idemp.get(a, 0.0) >= config.idempotence_threshold
    )
    if (
        len(repeat_syms) >= 2
        and has_bidirectional_edge
        and len(projective_actions) >= 2
        and idempotence_contrast >= config.idempotence_contrast_threshold
        and min_self_idemp >= config.idempotence_threshold - 0.15
    ):
        stay_rates = [
            sum(vals) / len(vals)
            for vals in self_persist_by_action.values()
            if vals
        ]
        if (stay_rates and max(stay_rates) < 0.99) or len(projective_actions) == n_actions:
            return ChannelProfile(
                channel=channel,
                role="PROJECTIVE_PROBE",
                alphabet=alphabet,
                action_contrast_tv=max_action_tv,
                idempotence_contrast=idempotence_contrast,
                max_self_idempotence=max_self_idemp,
                min_self_idempotence=min_self_idemp,
                moving_collision_rate=1.0,
                moving_state_dependence=0.0,
                projective_actions=projective_actions,
            )

    # 4. Passive decoy screen: insensitive to actions in both transitions and repeats.
    uniform_baseline = 1.0 / alpha_size
    if (
        max_action_tv <= config.action_contrast_threshold
        and idempotence_contrast <= config.idempotence_contrast_threshold
    ):
        return ChannelProfile(
            channel=channel,
            role="PASSIVE_DECOY",
            alphabet=alphabet,
            action_contrast_tv=max_action_tv,
            idempotence_contrast=idempotence_contrast,
            max_self_idempotence=max_self_idemp,
            min_self_idempotence=min_self_idemp,
            moving_collision_rate=0.0,
            moving_state_dependence=0.0,
            projective_actions=(),
        )

    # 5. Event-clocked chaotic decoy screen:
    #    Constant on idle action(s), uniform and state-independent across moving actions.
    #    Require actual collision evidence (weighted_col_den > 0) so sparse deterministic
    #    steerable channels are never falsely dropped as chaotic decoys.
    moving_actions = [
        a
        for a in range(n_actions)
        if self_persist_by_action.get(a)
        and (sum(self_persist_by_action[a]) / len(self_persist_by_action[a])) < 0.90
    ]

    weighted_col_num = 0.0
    weighted_col_den = 0
    moving_by_state: dict[int, Counter[int]] = defaultdict(Counter)
    moving_marginal: Counter[int] = Counter()

    for a in moving_actions:
        for sym in alphabet:
            cnt = by_state_action.get((sym, a))
            if cnt:
                col_w = _unbiased_collision_rate_and_weight(cnt)
                if col_w is not None:
                    col, w = col_w
                    weighted_col_num += col * w
                    weighted_col_den += w
                moving_by_state[sym].update(cnt)
                moving_marginal.update(cnt)

    # Fresh-round emitters have no persistent transition table; screen i.i.d. chaotic
    # decoys using their pooled self-repeat collision rate and action invariance.
    if not transitions and max_action_tv <= config.action_contrast_threshold:
        repeat_obs: list[int] = []
        for pairs in repeat_pairs.values():
            for _o1, o2 in pairs:
                repeat_obs.append(o2)
        rep_col_w = _unbiased_collision_rate_and_weight(Counter(repeat_obs))
        if (
            rep_col_w is not None
            and max_self_idemp < config.idempotence_threshold
            and rep_col_w[0] <= uniform_baseline + config.event_clocked_collision_margin
        ):
            return ChannelProfile(
                channel=channel,
                role="EVENT_CLOCKED_DECOY",
                alphabet=alphabet,
                action_contrast_tv=max_action_tv,
                idempotence_contrast=idempotence_contrast,
                max_self_idempotence=max_self_idemp,
                min_self_idempotence=min_self_idemp,
                moving_collision_rate=rep_col_w[0],
                moving_state_dependence=0.0,
                projective_actions=(),
            )

    has_collision_evidence = weighted_col_den > 0
    avg_moving_col = (
        weighted_col_num / weighted_col_den
        if has_collision_evidence
        else 1.0
    )
    moving_state_dep_vals: list[float] = []
    for sym in alphabet:
        row_cnt = moving_by_state.get(sym)
        if row_cnt and sum(row_cnt.values()) >= 2:
            est_sq = _unbiased_l2_distance_sq(row_cnt, moving_marginal)
            if est_sq is not None:
                moving_state_dep_vals.append(max(0.0, est_sq))
    moving_state_dep = (
        sum(moving_state_dep_vals) / len(moving_state_dep_vals)
        if moving_state_dep_vals
        else 0.0
    )
    moving_idemp_max = (
        max(r_idemp.get(a, 0.0) for a in moving_actions) if moving_actions else 0.0
    )
    moving_total = sum(
        len(self_persist_by_action[a]) for a in moving_actions
    )
    moving_self_persist = (
        sum(sum(self_persist_by_action[a]) for a in moving_actions) / moving_total
        if moving_total > 0
        else 0.0
    )
    max_sa_branch = max(
        (len(cnt) for ( _sym, a), cnt in by_state_action.items() if a in moving_actions),
        default=0,
    )
    # Require either multi-action chaotic behavior or high-branching self-returning noise
    # so a single-action coupled carry channel (self_persist == 0, <= 2 branches) is not
    # mistaken for an event-clocked chaotic decoy.
    looks_chaotic = (
        len(moving_actions) >= 2
        or max_sa_branch >= min(alpha_size, 3)
        or (moving_total >= 2 * alpha_size and moving_self_persist > 0.0)
    )

    if (
        moving_actions
        and has_collision_evidence
        and looks_chaotic
        and moving_idemp_max < config.idempotence_threshold
        and avg_moving_col <= uniform_baseline + config.event_clocked_collision_margin
        and moving_state_dep <= config.event_clocked_state_dep_threshold
    ):
        return ChannelProfile(
            channel=channel,
            role="EVENT_CLOCKED_DECOY",
            alphabet=alphabet,
            action_contrast_tv=max_action_tv,
            idempotence_contrast=idempotence_contrast,
            max_self_idempotence=max_self_idemp,
            min_self_idempotence=min_self_idemp,
            moving_collision_rate=avg_moving_col,
            moving_state_dependence=moving_state_dep,
            projective_actions=(),
        )

    return ChannelProfile(
        channel=channel,
        role="STEERABLE_CHANNEL",
        alphabet=alphabet,
        action_contrast_tv=max_action_tv,
        idempotence_contrast=idempotence_contrast,
        max_self_idempotence=max_self_idemp,
        min_self_idempotence=min_self_idemp,
        moving_collision_rate=avg_moving_col,
        moving_state_dependence=moving_state_dep,
        projective_actions=(),
    )


def _measure_commutation_graph(
    substrate: OpaqueSubstrate,
    channel: int,
    actions: tuple[int, ...],
    config: ProfilerConfig,
    rng: np.random.Generator,
    last_obs: tuple[int, ...],
) -> tuple[
    tuple[tuple[int, int, float], ...],
    tuple[tuple[int, tuple[int, ...]], ...],
    tuple[int, ...],
    int,
]:
    """Measure reset-free ``b -> a -> b`` disturbance matrix on projective probes."""
    ticks = 0
    disturbance: dict[tuple[int, int], float] = {}
    is_fresh_round = substrate_emitter_mode(substrate) == "fresh_round_emitter"

    pairs = [(b, a) for b in actions for a in actions]
    pair_order = [int(i) for i in rng.permutation(len(pairs))]

    counts_diff: dict[tuple[int, int], int] = defaultdict(int)
    counts_total: dict[tuple[int, int], int] = defaultdict(int)

    for _rep in range(config.pair_triples):
        for idx in pair_order:
            b, a = pairs[idx]
            if is_fresh_round:
                _maybe_new_round(substrate)
            o1 = substrate.step(b)
            _ = substrate.step(a)
            o3 = substrate.step(b)
            last_obs = o3
            ticks += 3
            counts_total[(b, a)] += 1
            if o3[channel] != o1[channel]:
                counts_diff[(b, a)] += 1

    for b in actions:
        for a in actions:
            tot = counts_total[(b, a)]
            disturbance[(b, a)] = counts_diff[(b, a)] / tot if tot > 0 else 1.0

    adj: dict[int, list[int]] = {a: [] for a in actions}
    for i, a in enumerate(actions):
        base_a = disturbance[(a, a)]
        for b in actions[i + 1 :]:
            base_b = disturbance[(b, b)]
            excess_ab = disturbance[(a, b)] - base_a
            excess_ba = disturbance[(b, a)] - base_b
            if (
                excess_ab <= config.compatibility_threshold
                and excess_ba <= config.compatibility_threshold
            ):
                adj[a].append(b)
                adj[b].append(a)

    dist_tuple = tuple(
        (b, a, disturbance[(b, a)]) for b in actions for a in actions
    )
    graph_tuple = tuple((a, tuple(sorted(adj[a]))) for a in actions)
    return dist_tuple, graph_tuple, last_obs, ticks


def profile_substrate(
    substrate: OpaqueSubstrate,
    config: ProfilerConfig,
) -> ProfileResult:
    """Run Phase 0 representation-invariant channel & action profiling."""
    rng = np.random.default_rng(config.seed)
    n_actions = substrate.n_actions
    n_channels = substrate.n_channels
    is_fresh_round = substrate_emitter_mode(substrate) == "fresh_round_emitter"

    trajectory: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
    trans_for_profile: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []
    repeat_pairs: list[dict[int, list[tuple[int, int]]]] = [
        defaultdict(list) for _ in range(n_channels)
    ]
    switch_pairs: list[dict[tuple[int, int], list[tuple[int, int]]]] = [
        defaultdict(list) for _ in range(n_channels)
    ]
    ticks = 0

    _maybe_new_round(substrate)
    init_act = int(rng.integers(0, n_actions))
    prev_obs = substrate.step(init_act)
    prev_act = init_act
    ticks += 1

    # Stage 0A-1: Randomized 2-step repeat bursts (a, a) interleaved across actions.
    # For fresh-round emitters, new_round() runs strictly BETWEEN bursts/pairs so
    # repeat-idempotence is never broken mid-burst, and switch partners cycle
    # deterministically over all other actions.
    for burst_idx in range(config.bursts_per_action):
        order = [int(x) for x in rng.permutation(n_actions)]
        for act in order:
            if is_fresh_round:
                _maybe_new_round(substrate)
                o1 = substrate.step(act)
                o2 = substrate.step(act)
                ticks += 2
                for c in range(n_channels):
                    repeat_pairs[c][act].append((o1[c], o2[c]))
                prev_obs = o2
                prev_act = act
                if n_actions > 1:
                    offset = 1 + (burst_idx % (n_actions - 1))
                    other = (act + offset) % n_actions
                    _maybe_new_round(substrate)
                    ob = substrate.step(other)
                    oa = substrate.step(act)
                    ticks += 2
                    for c in range(n_channels):
                        switch_pairs[c][(other, act)].append((ob[c], oa[c]))
                    prev_obs = oa
                    prev_act = act
            else:
                o1 = substrate.step(act)
                trajectory.append((prev_obs, act, o1))
                if prev_act != act:
                    trans_for_profile.append((prev_obs, act, o1))
                    for c in range(n_channels):
                        switch_pairs[c][(prev_act, act)].append((prev_obs[c], o1[c]))
                o2 = substrate.step(act)
                # Keep forced repeat in trajectory for seen-state accounting, but
                # out of trans_for_profile so determinism/persistence is unpolluted.
                trajectory.append((o1, act, o2))
                for c in range(n_channels):
                    repeat_pairs[c][act].append((o1[c], o2[c]))
                prev_obs = o2
                prev_act = act
                ticks += 2

    # Stage 0A-2: Randomized transition steps to populate (o_c, a) statistics.
    if not is_fresh_round:
        n_rand = config.random_steps_per_action * n_actions
        for _ in range(n_rand):
            act = int(rng.integers(0, n_actions))
            obs_next = substrate.step(act)
            trajectory.append((prev_obs, act, obs_next))
            if prev_act != act:
                trans_for_profile.append((prev_obs, act, obs_next))
                for c in range(n_channels):
                    switch_pairs[c][(prev_act, act)].append((prev_obs[c], obs_next[c]))
            else:
                for c in range(n_channels):
                    repeat_pairs[c][act].append((prev_obs[c], obs_next[c]))
            prev_obs = obs_next
            prev_act = act
            ticks += 1

    profiles = tuple(
        _profile_single_channel(
            channel=c,
            n_actions=n_actions,
            transitions=trans_for_profile,
            repeat_pairs=repeat_pairs[c],
            switch_pairs=switch_pairs[c],
            config=config,
        )
        for c in range(n_channels)
    )

    projective_channels = [p for p in profiles if p.role == "PROJECTIVE_PROBE"]
    active_channels = tuple(
        p.channel for p in profiles if p.role == "STEERABLE_CHANNEL"
    )
    decoy_channels = tuple(
        (p.channel, p.role)
        for p in profiles
        if p.role in ("PASSIVE_DECOY", "EVENT_CLOCKED_DECOY")
    )

    projective_channel: int | None = None
    projective_actions: tuple[int, ...] = ()
    dist_matrix: tuple[tuple[int, int, float], ...] = ()
    comp_graph: tuple[tuple[int, tuple[int, ...]], ...] = ()

    # Stage 0B: Only measure b -> a -> b commutation when a projective probe exists.
    if projective_channels:
        chosen = max(
            projective_channels,
            key=lambda p: (len(p.projective_actions), p.idempotence_contrast),
        )
        projective_channel = chosen.channel
        projective_actions = chosen.projective_actions
        dist_matrix, comp_graph, prev_obs, comm_ticks = _measure_commutation_graph(
            substrate=substrate,
            channel=projective_channel,
            actions=projective_actions,
            config=config,
            rng=rng,
            last_obs=prev_obs,
        )
        ticks += comm_ticks

    return ProfileResult(
        channel_profiles=profiles,
        active_channels=active_channels,
        decoy_channels=decoy_channels,
        projective_channel=projective_channel,
        projective_actions=projective_actions,
        disturbance_matrix=dist_matrix,
        compatibility_graph=comp_graph,
        trajectory=tuple(trajectory),
        last_obs=prev_obs,
        ticks_used=ticks,
    )
