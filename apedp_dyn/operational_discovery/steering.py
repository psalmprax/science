"""Phase 1B representation-invariant factored steering and mode compilation.

Status: experimental

Operates exclusively on opaque symbol equality (``o1 == o2``) and empirical
counts -- zero arithmetic on symbols or action IDs, zero ``F2``-linearity
assumption, zero resets during exploration:

1. **Frontier-directed parallel exploration** inside a caller-supplied tick
   budget ``total_exploration_budget`` (accounting honestly for Phase 0 ticks).
   Every actually observed joint state is recorded in ``seen_joint_states``.
2. **Per-(channel, action) parent discovery** (``|P| <= max_parent_arity``)
   handling arbitrary nonlinear modular carries and secret per-channel S-box
   bijections without knowing variable or action names.
3. **Blind Rivest-Schapire distinguishing-action hidden-mode splitting** for
   channels exhibiting unexplained repeatability breakdowns (e.g. a latent
   back-action gear mode ``theta``). When ``enable_mode_tracking=False``, mode
   splitting is bypassed so callers can run the static-``theta_0`` ablation on
   the same exploration budget.
4. **Tarjan SCC irreversibility analysis** identifying absorbing sinks /
   one-way transitions so permanently unreachable targets emit
   ``Refusal("IRREVERSIBLE_UNREACHABLE")``.
5. **Frozen offline BFS macro-operator compilation** emitting complete
   open-loop plans ``len(plan) <= max_plan_steps`` in topological order with
   zero mid-plan feedback and zero retries.

Strictly separated from :mod:`apedp_dyn.operational_discovery.referee`.
"""
from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence

import numpy as np

from apedp_dyn.operational_discovery.profiler import ProfileResult
from apedp_dyn.operational_discovery.protocol import (
    ChannelRole,
    OpaqueSubstrate,
    OperationalLawContract,
    Refusal,
    SteeringModelContract,
    SteeringPlan,
    compute_contract_sha256,
    freeze_contract,
    substrate_emitter_mode,
)

__all__ = [
    "ModeAutomaton",
    "SteeringConfig",
    "SteeringModel",
    "discover_steering_contract",
    "tarjan_scc",
]


@dataclasses.dataclass(frozen=True)
class SteeringConfig:
    """Explicit caller-provided knobs for Phase 1B steering discovery."""

    total_exploration_budget: int = 450
    max_parent_arity: int = 1
    max_modes: int = 4
    enable_mode_tracking: bool = True
    max_plan_steps: int = 20
    noop_confirm_states: int = 2
    epsilon_random: float = 0.08
    seed: int = 0


@dataclasses.dataclass(frozen=True)
class ModeAutomaton:
    """Learned blind distinguishing-action automaton for one hidden-mode channel.

    Each latent state is ``(obs_c, d)`` where ``d`` is the next symbol produced
    by ``split_action`` from that latent state (Rivest-Schapire signature).
    """

    channel: int
    split_action: int
    split_next: tuple[tuple[tuple[int, int], int], ...]
    transitions: tuple[tuple[tuple[tuple[int, int], int], tuple[int, int]], ...]
    noop_actions: tuple[int, ...]
    initial_state: tuple[int, int] | None

    def to_dicts(
        self,
    ) -> tuple[
        dict[tuple[int, int], int],
        dict[tuple[tuple[int, int], int], tuple[int, int]],
        frozenset[int],
    ]:
        return (
            dict(self.split_next),
            dict(self.transitions),
            frozenset(self.noop_actions),
        )


def tarjan_scc(
    nodes: Sequence[int],
    edges: Mapping[int, Sequence[int]],
) -> list[list[int]]:
    """Iterative Tarjan strongly connected components algorithm."""
    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    components: list[list[int]] = []

    for root in nodes:
        if root in indices:
            continue
        call_stack: list[tuple[int, int]] = [(root, 0)]
        indices[root] = lowlink[root] = index_counter
        index_counter += 1
        stack.append(root)
        on_stack.add(root)

        while call_stack:
            v, next_idx = call_stack[-1]
            nbrs = edges.get(v, ())
            if next_idx < len(nbrs):
                call_stack[-1] = (v, next_idx + 1)
                w = nbrs[next_idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    components.append(sorted(comp))
    return components


class SteeringModel:
    """Frozen factored operational steering model (strictly offline at test time)."""

    def __init__(
        self,
        *,
        n_actions: int,
        active_channels: tuple[int, ...],
        decoy_channels: tuple[tuple[int, ChannelRole], ...],
        channel_parents: Mapping[int, tuple[int, ...]],
        topological_order: tuple[int, ...],
        action_parents: Mapping[tuple[int, int], tuple[int, ...]],
        action_tables: Mapping[tuple[int, int], Mapping[tuple[int, ...], int]],
        majority_tables: Mapping[tuple[int, int, int], int],
        noop_channel_actions: frozenset[tuple[int, int]],
        mode_automata: Mapping[int, ModeAutomaton],
        current_mode_states: Mapping[int, tuple[int, int] | None],
        seen_joint_states: frozenset[tuple[int, ...]],
        stochastic_channels: frozenset[int],
        exploration_ticks: int,
    ) -> None:
        self.n_actions = n_actions
        self.active_channels = active_channels
        self.decoy_channels = decoy_channels
        self._decoy_map: dict[int, ChannelRole] = dict(decoy_channels)
        self.channel_parents: dict[int, tuple[int, ...]] = dict(channel_parents)
        self.topological_order = topological_order
        self._action_parents: dict[tuple[int, int], tuple[int, ...]] = dict(action_parents)
        self._action_tables: dict[tuple[int, int], dict[tuple[int, ...], int]] = {
            k: dict(v) for k, v in action_tables.items()
        }
        self._majority_tables: dict[tuple[int, int, int], int] = dict(majority_tables)
        self._noop_channel_actions = noop_channel_actions
        self.mode_automata: dict[int, ModeAutomaton] = dict(mode_automata)
        self._mode_dicts = {ch: aut.to_dicts() for ch, aut in mode_automata.items()}
        self._current_mode_states: dict[int, tuple[int, int] | None] = dict(
            current_mode_states
        )
        self.seen_joint_states = seen_joint_states
        self.stochastic_channels = stochastic_channels
        self.exploration_ticks = exploration_ticks

    def get_mode_state(self, channel: int) -> tuple[int, int] | None:
        return self._current_mode_states.get(channel)

    def _predict_channel(
        self,
        channel: int,
        state: Mapping[int, int],
        modes: Mapping[int, tuple[int, int] | None],
        action: int,
    ) -> tuple[int | None, tuple[int, int] | None]:
        """Predict next symbol (and optional next mode state) for ``channel``."""
        if (channel, action) in self._noop_channel_actions:
            return state[channel], modes.get(channel)

        if channel in self._mode_dicts:
            split_next, trans, noops = self._mode_dicts[channel]
            if action in noops:
                return state[channel], modes.get(channel)
            cur_mode = modes.get(channel)
            if cur_mode is None or cur_mode[0] != state[channel]:
                return None, None
            aut = self.mode_automata[channel]
            if action == aut.split_action:
                o_next = cur_mode[1]
                d_next = split_next.get((cur_mode[0], o_next))
                if d_next is None:
                    return o_next, None
                return o_next, (o_next, d_next)
            nxt = trans.get((cur_mode, action))
            if nxt is None:
                return None, None
            return nxt[0], nxt

        parents = self._action_parents.get((channel, action), ())
        key = (state[channel], *(state[p] for p in parents))
        tbl = self._action_tables.get((channel, action))
        if tbl is not None and key in tbl:
            return tbl[key], modes.get(channel)
        # Fallback for static-theta_0 ablation when mode tracking is disabled.
        if (channel, action, state[channel]) in self._majority_tables:
            return self._majority_tables[(channel, action, state[channel])], modes.get(channel)
        return None, None

    def _predict_joint(
        self,
        state: Mapping[int, int],
        modes: Mapping[int, tuple[int, int] | None],
        action: int,
    ) -> tuple[dict[int, int], dict[int, tuple[int, int] | None]] | None:
        next_state: dict[int, int] = {}
        next_modes: dict[int, tuple[int, int] | None] = dict(modes)
        for ch in self.active_channels:
            val, m_val = self._predict_channel(ch, state, modes, action)
            if val is None:
                return None
            next_state[ch] = val
            if ch in self.mode_automata:
                next_modes[ch] = m_val
        return next_state, next_modes

    def _channel_reachable(
        self,
        channel: int,
        start_val: int,
        target_val: int,
        start_mode: tuple[int, int] | None,
    ) -> bool:
        """Conservative reachability check using learned graph + Tarjan SCCs."""
        if start_val == target_val:
            return True

        if channel in self._mode_dicts:
            aut = self.mode_automata[channel]
            split_next, trans, noops = self._mode_dicts[channel]
            if start_mode is None:
                return False
            visited: set[tuple[int, int]] = {start_mode}
            q: deque[tuple[int, int]] = deque([start_mode])
            while q:
                cur = q.popleft()
                if cur[0] == target_val:
                    return True
                for act in range(self.n_actions):
                    if act in noops:
                        continue
                    if act == aut.split_action:
                        d_nxt = split_next.get(cur)
                        if d_nxt is not None:
                            nxt = (cur[1], d_nxt)
                            if nxt not in visited:
                                visited.add(nxt)
                                q.append(nxt)
                    else:
                        nxt_opt = trans.get((cur, act))
                        if nxt_opt is not None and nxt_opt not in visited:
                            visited.add(nxt_opt)
                            q.append(nxt_opt)
            return False

        # Build over-approximated symbol transition graph across all observed parent contexts.
        adj: dict[int, set[int]] = defaultdict(set)
        nodes_set: set[int] = {start_val}
        for act in range(self.n_actions):
            if (channel, act) in self._noop_channel_actions:
                continue
            tbl = self._action_tables.get((channel, act), {})
            for key, dst in tbl.items():
                src = key[0]
                nodes_set.add(src)
                nodes_set.add(dst)
                adj[src].add(dst)

        nodes = sorted(nodes_set)
        edge_lists = {u: sorted(vs) for u, vs in adj.items()}
        sccs = tarjan_scc(nodes, edge_lists)
        node_to_scc = {u: idx for idx, comp in enumerate(sccs) for u in comp}
        if target_val not in node_to_scc:
            return False
        start_scc = node_to_scc[start_val]
        target_scc = node_to_scc[target_val]
        if start_scc == target_scc:
            return True

        scc_adj: dict[int, set[int]] = defaultdict(set)
        for u, vs in edge_lists.items():
            su = node_to_scc[u]
            for v in vs:
                sv = node_to_scc[v]
                if su != sv:
                    scc_adj[su].add(sv)

        seen_scc: set[int] = {start_scc}
        sq: deque[int] = deque([start_scc])
        while sq:
            cur_s = sq.popleft()
            if cur_s == target_scc:
                return True
            for nxt_s in scc_adj.get(cur_s, ()):
                if nxt_s not in seen_scc:
                    seen_scc.add(nxt_s)
                    sq.append(nxt_s)
        return False

    def compile_open_loop_plan(
        self,
        current_obs: Sequence[int],
        target: Mapping[int, int] | Sequence[tuple[int, int]],
        *,
        max_steps: int,
    ) -> SteeringPlan | Refusal:
        """Emit a complete open-loop action sequence BEFORE any test tick runs."""
        target_items = (
            tuple(sorted(target.items()))
            if isinstance(target, Mapping)
            else tuple(sorted(target))
        )
        for ch, _val in target_items:
            if ch in self._decoy_map:
                return Refusal(
                    reason="UNCONTROLLABLE_CHANNEL",
                    detail=f"channel {ch} rejected as {self._decoy_map[ch]}",
                    target=target_items,
                )
            if ch not in self.active_channels:
                return Refusal(
                    reason="UNCONTROLLABLE_CHANNEL",
                    detail=f"channel {ch} is not a steerable active channel",
                    target=target_items,
                )
            if ch in self.stochastic_channels:
                return Refusal(
                    reason="STOCHASTIC_UNSTEERABLE",
                    detail=f"channel {ch} remains stochastic beyond max_modes",
                    target=target_items,
                )

        target_map = dict(target_items)
        state = {ch: current_obs[ch] for ch in self.active_channels}
        modes: dict[int, tuple[int, int] | None] = dict(self._current_mode_states)

        # Upfront irreversibility check via Tarjan SCC reachability.
        for ch in self.topological_order:
            if ch in target_map:
                if not self._channel_reachable(
                    ch,
                    state[ch],
                    target_map[ch],
                    modes.get(ch),
                ):
                    return Refusal(
                        reason="IRREVERSIBLE_UNREACHABLE",
                        detail=(
                            f"channel {ch} value {target_map[ch]} is unreachable "
                            f"from {state[ch]} in learned SCC graph"
                        ),
                        target=target_items,
                    )

        plan: list[int] = []
        locked: set[int] = set()

        for ch in self.topological_order:
            if ch not in target_map:
                continue
            goal = target_map[ch]
            if state[ch] == goal:
                locked.add(ch)
                continue

            rem_budget = max_steps - len(plan)
            if rem_budget <= 0:
                return Refusal(
                    reason="BUDGET_EXCEEDED",
                    detail=f"open-loop plan exceeded max_steps={max_steps}",
                    target=target_items,
                )

            macro = self._bfs_channel_macro(
                channel=ch,
                goal=goal,
                state=state,
                modes=modes,
                locked=locked,
                max_len=rem_budget,
            )
            if macro is None:
                return Refusal(
                    reason="IRREVERSIBLE_UNREACHABLE",
                    detail=(
                        f"no open-loop macro found for channel {ch}: "
                        f"{state[ch]} -> {goal} within {rem_budget} steps"
                    ),
                    target=target_items,
                )

            macro_actions, state, modes = macro
            plan.extend(macro_actions)
            locked.add(ch)

        if len(plan) > max_steps:
            return Refusal(
                reason="BUDGET_EXCEEDED",
                detail=f"open-loop plan length {len(plan)} > max_steps={max_steps}",
                target=target_items,
            )

        pred_modes = tuple(
            (ch, m[1])
            for ch, m in sorted(modes.items())
            if m is not None
        )
        return SteeringPlan(
            actions=tuple(plan),
            target=target_items,
            predicted_final_modes=pred_modes,
        )

    def _bfs_channel_macro(
        self,
        *,
        channel: int,
        goal: int,
        state: dict[int, int],
        modes: dict[int, tuple[int, int] | None],
        locked: set[int],
        max_len: int,
    ) -> tuple[list[int], dict[int, int], dict[int, tuple[int, int] | None]] | None:
        """Shortest open-loop macro moving ``channel`` to ``goal`` keeping ``locked`` fixed."""
        if channel in self._mode_dicts:
            start_mode = modes.get(channel)
            if start_mode is None or start_mode[0] != state[channel]:
                # Without a tracked mode state (e.g. mode tracking disabled), fall back
                # to single-channel symbol BFS over majority transitions.
                return self._bfs_symbol_macro(
                    channel=channel,
                    goal=goal,
                    state=state,
                    modes=modes,
                    locked=locked,
                    max_len=max_len,
                )
            start_key: tuple[int, int] = start_mode
            q_mode: deque[tuple[tuple[int, int], list[int], dict[int, int], dict[int, tuple[int, int] | None]]] = deque(
                [(start_key, [], dict(state), dict(modes))]
            )
            seen_mode: set[tuple[int, int]] = {start_key}
            while q_mode:
                _cur_m, path, cur_s, cur_modes = q_mode.popleft()
                if cur_s[channel] == goal:
                    return path, cur_s, cur_modes
                if len(path) >= max_len:
                    continue
                for act in range(self.n_actions):
                    if (channel, act) in self._noop_channel_actions:
                        continue
                    if act in self._mode_dicts[channel][2]:
                        continue
                    val, nxt_m = self._predict_channel(channel, cur_s, cur_modes, act)
                    if val is None or nxt_m is None:
                        continue
                    # Ensure locked upstream channels remain untouched.
                    ok = True
                    nxt_s = dict(cur_s)
                    nxt_s[channel] = val
                    nxt_modes = dict(cur_modes)
                    nxt_modes[channel] = nxt_m
                    for other in self.active_channels:
                        if other == channel:
                            continue
                        ov, om = self._predict_channel(other, cur_s, cur_modes, act)
                        if ov is None:
                            if other in locked:
                                ok = False
                                break
                            continue
                        if other in locked and ov != cur_s[other]:
                            ok = False
                            break
                        nxt_s[other] = ov
                        if other in self.mode_automata:
                            nxt_modes[other] = om
                    if ok and nxt_m not in seen_mode:
                        seen_mode.add(nxt_m)
                        q_mode.append((nxt_m, [*path, act], nxt_s, nxt_modes))
            return None

        return self._bfs_symbol_macro(
            channel=channel,
            goal=goal,
            state=state,
            modes=modes,
            locked=locked,
            max_len=max_len,
        )

    def _bfs_symbol_macro(
        self,
        *,
        channel: int,
        goal: int,
        state: dict[int, int],
        modes: dict[int, tuple[int, int] | None],
        locked: set[int],
        max_len: int,
    ) -> tuple[list[int], dict[int, int], dict[int, tuple[int, int] | None]] | None:
        start_val = state[channel]
        q: deque[tuple[int, list[int], dict[int, int], dict[int, tuple[int, int] | None]]] = deque(
            [(start_val, [], dict(state), dict(modes))]
        )
        seen: set[int] = {start_val}
        while q:
            cur_val, path, cur_s, cur_modes = q.popleft()
            if cur_val == goal:
                return path, cur_s, cur_modes
            if len(path) >= max_len:
                continue
            for act in range(self.n_actions):
                if (channel, act) in self._noop_channel_actions:
                    continue
                val, nxt_m = self._predict_channel(channel, cur_s, cur_modes, act)
                if val is None or val == cur_val:
                    continue
                ok = True
                nxt_s = dict(cur_s)
                nxt_s[channel] = val
                nxt_modes = dict(cur_modes)
                if channel in self.mode_automata:
                    nxt_modes[channel] = nxt_m
                for other in self.active_channels:
                    if other == channel:
                        continue
                    ov, om = self._predict_channel(other, cur_s, cur_modes, act)
                    if ov is None:
                        if other in locked:
                            ok = False
                            break
                        continue
                    if other in locked and ov != cur_s[other]:
                        ok = False
                        break
                    nxt_s[other] = ov
                    if other in self.mode_automata:
                        nxt_modes[other] = om
                if ok and val not in seen:
                    seen.add(val)
                    q.append((val, [*path, act], nxt_s, nxt_modes))
        return None

    def advance_after_plan(
        self,
        start_obs: Sequence[int],
        actions: Sequence[int],
    ) -> None:
        """Advance tracked hidden mode states strictly AFTER an open-loop plan ran."""
        if not self.mode_automata:
            return
        state = {ch: start_obs[ch] for ch in self.active_channels}
        modes = dict(self._current_mode_states)
        for act in actions:
            next_state: dict[int, int] = {}
            next_modes = dict(modes)
            for ch in self.active_channels:
                val, m_val = self._predict_channel(ch, state, modes, act)
                next_state[ch] = state[ch] if val is None else val
                if ch in self.mode_automata:
                    next_modes[ch] = m_val
            state = next_state
            modes = next_modes
        self._current_mode_states = modes

    def fingerprint(self) -> str:
        payload = {
            "active_channels": list(self.active_channels),
            "channel_parents": [
                [ch, list(self.channel_parents.get(ch, ()))]
                for ch in self.active_channels
            ],
            "topological_order": list(self.topological_order),
            "mode_channels": sorted(self.mode_automata.keys()),
            "noop_pairs": sorted([list(p) for p in self._noop_channel_actions]),
            "action_tables": [
                [
                    ch,
                    act,
                    [[list(k), v] for k, v in sorted(tbl.items())],
                ]
                for (ch, act), tbl in sorted(self._action_tables.items())
            ],
            "mode_automata": [
                [
                    ch,
                    aut.split_action,
                    [[list(k), v] for k, v in aut.split_next],
                    [[list(src), act, list(dst)] for (src, act), dst in aut.transitions],
                    list(aut.noop_actions),
                ]
                for ch, aut in sorted(self.mode_automata.items())
            ],
        }
        return compute_contract_sha256(payload)


def _find_action_parent(
    channel: int,
    action: int,
    active_channels: Sequence[int],
    transitions: Sequence[tuple[tuple[int, ...], int, tuple[int, ...]]],
    max_parent_arity: int,
) -> tuple[bool, tuple[int, ...], dict[tuple[int, ...], int]]:
    """Find minimal parent set making ``(o_c, o_P, action) -> o'_c`` deterministic."""
    by_self: dict[tuple[int, ...], set[int]] = defaultdict(set)
    relevant: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for obs0, act, obs1 in transitions:
        if act != action:
            continue
        relevant.append((obs0, obs1))
        by_self[(obs0[channel],)].add(obs1[channel])

    if not relevant:
        return True, (), {}

    if all(len(outs) == 1 for outs in by_self.values()):
        tbl = {k: next(iter(v)) for k, v in by_self.items()}
        return True, (), tbl

    if max_parent_arity >= 1:
        best_parent: int | None = None
        best_conflicts = len(relevant) + 1
        best_tbl: dict[tuple[int, ...], int] = {}
        for p in active_channels:
            if p == channel:
                continue
            by_pair: dict[tuple[int, ...], set[int]] = defaultdict(set)
            for obs0, obs1 in relevant:
                by_pair[(obs0[channel], obs0[p])].add(obs1[channel])
            conflicts = sum(len(outs) - 1 for outs in by_pair.values() if len(outs) > 1)
            if conflicts == 0:
                tbl = {k: next(iter(v)) for k, v in by_pair.items()}
                return True, (p,), tbl
            if conflicts < best_conflicts:
                best_conflicts = conflicts
                best_parent = p
                best_tbl = {k: next(iter(v)) for k, v in by_pair.items()}
        if best_parent is not None and best_conflicts == 0:
            return True, (best_parent,), best_tbl

    return False, (), {}


def _detect_unexplained_mode_channel(
    candidate_channels: Sequence[int],
    parent_channels: Sequence[int],
    n_actions: int,
    transitions: Sequence[tuple[tuple[int, ...], int, tuple[int, ...]]],
    max_parent_arity: int,
) -> tuple[int, int] | None:
    """Return ``(channel, split_action)`` if an unexplained multi-valued action exists."""
    best: tuple[int, int, int] | None = None
    for ch in candidate_channels:
        for act in range(n_actions):
            det, _parents, _tbl = _find_action_parent(
                ch, act, parent_channels, transitions, max_parent_arity
            )
            if det:
                continue
            by_o: dict[int, set[int]] = defaultdict(set)
            for obs0, a, obs1 in transitions:
                if a == act:
                    by_o[obs0[ch]].add(obs1[ch])
            max_branch = max((len(v) for v in by_o.values()), default=0)
            if max_branch >= 2:
                # Prefer highest branching factor, then lowest channel/action index.
                key = (max_branch, -ch, -act)
                if best is None or key > best:
                    best = (max_branch, -ch, -act)
    if best is None:
        return None
    return -best[1], -best[2]


def _run_blind_mode_discovery(
    substrate: OpaqueSubstrate,
    *,
    channel: int,
    split_action: int,
    active_channels: Sequence[int],
    transitions: list[tuple[tuple[int, ...], int, tuple[int, ...]]],
    seen_joint: set[tuple[int, ...]],
    prev_obs: tuple[int, ...],
    ticks_left: int,
    config: SteeringConfig,
    rng: np.random.Generator,
) -> tuple[ModeAutomaton | None, tuple[int, ...], int]:
    """Blind Rivest-Schapire distinguishing-action mode inference (zero reset).

    Infers ``split_next[(o, o')] = o''`` from consecutive ``split_action`` runs,
    then probes every other action ``a`` from known latent states ``(o, d)``
    followed by ``split_action`` to record ``trans[(o, d), a] = (o', o'')``.
    """
    n_actions = substrate.n_actions
    ticks_used = 0
    split_next: dict[tuple[int, int], int] = {}
    mode_trans: dict[tuple[tuple[int, int], int], tuple[int, int]] = {}
    noop_confirm: dict[int, set[tuple[int, int]]] = defaultdict(set)
    non_noop_actions: set[int] = set()

    def _exceeds_max_modes() -> bool:
        sigs_by_obs: dict[int, set[int]] = defaultdict(set)
        for o_val, d_val in split_next:
            sigs_by_obs[o_val].add(d_val)
        for (_src, _a), (o_val, d_val) in mode_trans.items():
            sigs_by_obs[o_val].add(d_val)
        return any(len(ds) > config.max_modes for ds in sigs_by_obs.values())

    # Seed split_next from already-recorded consecutive split_action steps in transitions.
    for i in range(len(transitions) - 1):
        obs0, a0, obs1 = transitions[i]
        obs1b, a1, obs2 = transitions[i + 1]
        if a0 == split_action and a1 == split_action and obs1 == obs1b:
            pair = (obs0[channel], obs1[channel])
            o2 = obs2[channel]
            if pair in split_next and split_next[pair] != o2:
                return None, prev_obs, ticks_used
            split_next[pair] = o2
    if _exceeds_max_modes():
        return None, prev_obs, ticks_used

    def _step(act: int) -> tuple[int, ...]:
        nonlocal prev_obs, ticks_used
        nxt = substrate.step(act)
        transitions.append((prev_obs, act, nxt))
        seen_joint.add(nxt)
        prev_obs = nxt
        ticks_used += 1
        return nxt

    cur_mode: tuple[int, int] | None = None

    def _resync_with_split() -> bool:
        nonlocal cur_mode
        if ticks_used >= ticks_left:
            return False
        o0 = prev_obs[channel]
        nxt1 = _step(split_action)
        o1 = nxt1[channel]
        if (o0, o1) in split_next:
            d1 = split_next[(o0, o1)]
            cur_mode = (o1, d1)
            return True
        if ticks_used >= ticks_left:
            cur_mode = None
            return False
        nxt2 = _step(split_action)
        o2 = nxt2[channel]
        if (o0, o1) in split_next and split_next[(o0, o1)] != o2:
            cur_mode = None
            return False
        split_next[(o0, o1)] = o2
        if (o1, o2) in split_next:
            cur_mode = (o2, split_next[(o1, o2)])
            return True
        cur_mode = None
        return False

    # Step 1: Run a short burst of split_action to seed one full orbit.
    for _ in range(min(config.max_modes + 2, 5)):
        if ticks_used + 1 > ticks_left:
            break
        o0 = prev_obs[channel]
        nxt1 = _step(split_action)
        o1 = nxt1[channel]
        if (o0, o1) in split_next:
            cur_mode = (o1, split_next[(o0, o1)])
        elif ticks_used + 1 <= ticks_left:
            nxt2 = _step(split_action)
            o2 = nxt2[channel]
            split_next[(o0, o1)] = o2
            if (o1, o2) in split_next:
                cur_mode = (o2, split_next[(o1, o2)])

    def _known_states() -> set[tuple[int, int]]:
        ks: set[tuple[int, int]] = set(split_next.keys())
        for (src, _a), dst in mode_trans.items():
            ks.add(src)
            ks.add(dst)
        return ks

    def _active_mode_actions() -> list[int]:
        out: list[int] = []
        for a in range(n_actions):
            if a == split_action:
                continue
            if a in non_noop_actions or len(noop_confirm[a]) < config.noop_confirm_states:
                out.append(a)
        return out

    # Step 2: Actively probe all candidate actions from known latent states.
    # Stay compact: stop once every active non-noop action has transitions from
    # every discovered latent state and split_next is closed on them.
    max_probe_ticks = min(ticks_left, max(120, ticks_left // 2 + 40))
    while ticks_used + 2 <= max_probe_ticks:
        if cur_mode is None or cur_mode not in split_next:
            if not _resync_with_split():
                if cur_mode is None:
                    # One more step if we just recorded split_next[(o0,o1)] = o2
                    if ticks_used + 1 <= max_probe_ticks:
                        o_last = prev_obs[channel]
                        nxt = _step(split_action)
                        o_new = nxt[channel]
                        if (o_last, o_new) in split_next:
                            cur_mode = (o_new, split_next[(o_last, o_new)])
                    continue
        if cur_mode is None:
            continue

        # Identify actions needing testing from cur_mode.
        needed_here = [
            a
            for a in _active_mode_actions()
            if (cur_mode, a) not in mode_trans
        ]
        # Prefer testing unconfirmed actions first so no-ops are pruned in 2 probes.
        unconfirmed = [
            a
            for a in needed_here
            if a not in non_noop_actions and len(noop_confirm[a]) < config.noop_confirm_states
        ]
        chosen_act: int | None = None
        if unconfirmed:
            chosen_act = int(unconfirmed[int(rng.integers(0, len(unconfirmed)))])
        elif needed_here:
            chosen_act = int(needed_here[int(rng.integers(0, len(needed_here)))])
        else:
            # Check if we are globally complete on known latent states.
            known = _known_states()
            active_acts = _active_mode_actions()
            missing_split = any(st not in split_next for st in known)
            missing_trans = any(
                (st, a) not in mode_trans for st in known for a in active_acts
            )
            if not missing_split and not missing_trans:
                break
            # Navigate via split_action (or a known non-noop transition) to a state needing work.
            candidates: list[tuple[int, int]] = []
            # Score split_action:
            if cur_mode in split_next:
                nxt_s = (cur_mode[1], split_next[cur_mode])
                score = sum(1 for a in active_acts if (nxt_s, a) not in mode_trans)
                if nxt_s not in split_next:
                    score += 5
                candidates.append((score, split_action))
            for a in active_acts:
                nxt_opt = mode_trans.get((cur_mode, a))
                if nxt_opt is not None:
                    score = sum(1 for a2 in active_acts if (nxt_opt, a2) not in mode_trans)
                    if nxt_opt not in split_next:
                        score += 5
                    candidates.append((score, a))
            best_score = max((s for s, _a in candidates), default=-1)
            if best_score > 0:
                best_acts = [a for s, a in candidates if s == best_score]
                nav_act = best_acts[int(rng.integers(0, len(best_acts)))]
                if nav_act == split_action:
                    old_m = cur_mode
                    _step(split_action)
                    cur_mode = (
                        (old_m[1], split_next[old_m])
                        if old_m in split_next
                        else None
                    )
                else:
                    nxt_m = mode_trans[(cur_mode, nav_act)]
                    _step(nav_act)
                    cur_mode = nxt_m
                continue
            # Fallback: step split_action to explore.
            old_m = cur_mode
            _step(split_action)
            if old_m in split_next:
                cur_mode = (old_m[1], split_next[old_m])
            else:
                cur_mode = None
            continue

        # Execute chosen_act from cur_mode, then split_action to read exact post-state!
        start_m = cur_mode
        nxt_after_a = _step(chosen_act)
        o_after = nxt_after_a[channel]
        nxt_after_split = _step(split_action)
        d_after = nxt_after_split[channel]
        dst_m = (o_after, d_after)

        prev_rec = mode_trans.get((start_m, chosen_act))
        if prev_rec is not None and prev_rec != dst_m:
            # Nondeterministic even after distinguishing action -> exceeds mode model.
            return None, prev_obs, ticks_used
        mode_trans[(start_m, chosen_act)] = dst_m
        if _exceeds_max_modes():
            return None, prev_obs, ticks_used
        if dst_m == start_m:
            noop_confirm[chosen_act].add(start_m)
        else:
            non_noop_actions.add(chosen_act)

        if dst_m in split_next:
            cur_mode = (d_after, split_next[dst_m])
        elif ticks_used + 1 <= max_probe_ticks:
            nxt_orbit = _step(split_action)
            o_orbit = nxt_orbit[channel]
            if dst_m in split_next and split_next[dst_m] != o_orbit:
                return None, prev_obs, ticks_used
            split_next[dst_m] = o_orbit
            if _exceeds_max_modes():
                return None, prev_obs, ticks_used
            if (d_after, o_orbit) in split_next:
                cur_mode = (o_orbit, split_next[(d_after, o_orbit)])
            else:
                cur_mode = None
        else:
            cur_mode = None

    # Confirm no-op actions (seen unchanged on >= noop_confirm_states distinct modes and never changed).
    noop_actions = tuple(
        sorted(
            a
            for a in range(n_actions)
            if a != split_action
            and a not in non_noop_actions
            and len(noop_confirm[a]) >= config.noop_confirm_states
        )
    )
    if len(split_next) < 2 or _exceeds_max_modes():
        return None, prev_obs, ticks_used

    aut = ModeAutomaton(
        channel=channel,
        split_action=split_action,
        split_next=tuple(sorted(split_next.items())),
        transitions=tuple(sorted(mode_trans.items())),
        noop_actions=noop_actions,
        initial_state=cur_mode,
    )
    return aut, prev_obs, ticks_used


def _topological_order(
    active_channels: Sequence[int],
    channel_parents: Mapping[int, tuple[int, ...]],
) -> tuple[int, ...]:
    indeg: dict[int, int] = dict.fromkeys(active_channels, 0)
    children: dict[int, list[int]] = defaultdict(list)
    active_set = set(active_channels)
    for ch in active_channels:
        for p in channel_parents.get(ch, ()):
            if p in active_set and p != ch:
                indeg[ch] += 1
                children[p].append(ch)
    ready = sorted(ch for ch, d in indeg.items() if d == 0)
    order: list[int] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in sorted(children[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort()
    if len(order) < len(active_channels):
        for ch in active_channels:
            if ch not in order:
                order.append(ch)
    return tuple(order)


def _advance_mode_live(
    aut: ModeAutomaton,
    split_dict: Mapping[tuple[int, int], int],
    trans_dict: Mapping[tuple[tuple[int, int], int], tuple[int, int]],
    noop_set: frozenset[int],
    cur_mode: tuple[int, int] | None,
    action: int,
    obs_prev_c: int,
    obs_next_c: int,
) -> tuple[int, int] | None:
    if action in noop_set:
        if cur_mode is not None and cur_mode[0] == obs_next_c:
            return cur_mode
        return None
    if action == aut.split_action:
        d_nxt = split_dict.get((obs_prev_c, obs_next_c))
        if d_nxt is not None:
            return (obs_next_c, d_nxt)
        return None
    if cur_mode is not None:
        nxt = trans_dict.get((cur_mode, action))
        if nxt is not None and nxt[0] == obs_next_c:
            return nxt
    return None


def discover_steering_contract(
    substrate: OpaqueSubstrate,
    profile: ProfileResult,
    config: SteeringConfig,
) -> tuple[OperationalLawContract, SteeringModel]:
    """Quarantined Phase 1B exploration, factored + mode learning, and SHA-256 freeze."""
    rng = np.random.default_rng(config.seed)
    n_actions = substrate.n_actions
    active_channels = profile.active_channels
    transitions: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = list(
        profile.trajectory
    )
    seen_joint: set[tuple[int, ...]] = set()
    for obs0, _a, obs1 in transitions:
        seen_joint.add(obs0)
        seen_joint.add(obs1)
    prev_obs = profile.last_obs
    seen_joint.add(prev_obs)
    ticks_used = profile.ticks_used

    mode_automata: dict[int, ModeAutomaton] = {}
    current_mode_states: dict[int, tuple[int, int] | None] = {}
    mode_live_dicts: dict[
        int,
        tuple[
            dict[tuple[int, int], int],
            dict[tuple[tuple[int, int], int], tuple[int, int]],
            frozenset[int],
        ],
    ] = {}
    mode_discovery_attempted: set[int] = set()

    # Tracking counters for frontier-directed exploration.
    sa_counts: dict[tuple[int, int], Counter[int]] = defaultdict(Counter)
    sa_outcomes: dict[tuple[int, int, int], set[int]] = defaultdict(set)
    spa_counts: dict[tuple[int, int, int], Counter[tuple[int, int]]] = defaultdict(Counter)
    channel_changes_on: dict[tuple[int, int], bool] = defaultdict(bool)
    for obs0, act, obs1 in transitions:
        for ch in active_channels:
            o0 = obs0[ch]
            o1 = obs1[ch]
            sa_counts[(ch, act)][o0] += 1
            sa_outcomes[(ch, act, o0)].add(o1)
            if o1 != o0:
                channel_changes_on[(ch, act)] = True
            for p in active_channels:
                if p != ch:
                    spa_counts[(ch, p, act)][(o0, obs0[p])] += 1

    # Step 1: Small initial balanced warm-up + blind mode discovery if triggered.
    warmup_target = min(config.total_exploration_budget, ticks_used + 3 * n_actions)
    while ticks_used < warmup_target:
        # Score by fewest visits to (obs[ch], a) across active channels.
        scores = []
        for act in range(n_actions):
            sc = sum(
                100.0 if sa_counts[(ch, act)][prev_obs[ch]] == 0 else 1.0 / (1.0 + sa_counts[(ch, act)][prev_obs[ch]])
                for ch in active_channels
            )
            scores.append(sc)
        max_sc = max(scores) if scores else 0.0
        best_acts = [a for a, s in enumerate(scores) if abs(s - max_sc) <= 1e-9]
        act = best_acts[int(rng.integers(0, len(best_acts)))]
        nxt = substrate.step(act)
        transitions.append((prev_obs, act, nxt))
        seen_joint.add(nxt)
        for ch in active_channels:
            o0, o1 = prev_obs[ch], nxt[ch]
            sa_counts[(ch, act)][o0] += 1
            sa_outcomes[(ch, act, o0)].add(o1)
            if o1 != o0:
                channel_changes_on[(ch, act)] = True
            for p in active_channels:
                if p != ch:
                    spa_counts[(ch, p, act)][(o0, prev_obs[p])] += 1
        prev_obs = nxt
        ticks_used += 1

    # Check for hidden-mode breakdown once before main frontier loop (and again if seen).
    def _maybe_run_mode_discovery() -> None:
        nonlocal prev_obs, ticks_used
        if not config.enable_mode_tracking:
            return
        if ticks_used + 10 >= config.total_exploration_budget:
            return
        det_info = _detect_unexplained_mode_channel(
            [ch for ch in active_channels if ch not in mode_discovery_attempted],
            active_channels,
            n_actions,
            transitions,
            config.max_parent_arity,
        )
        if det_info is None:
            return
        m_ch, m_split = det_info
        mode_discovery_attempted.add(m_ch)
        start_len = len(transitions)
        aut, new_prev, used = _run_blind_mode_discovery(
            substrate,
            channel=m_ch,
            split_action=m_split,
            active_channels=active_channels,
            transitions=transitions,
            seen_joint=seen_joint,
            prev_obs=prev_obs,
            ticks_left=config.total_exploration_budget - ticks_used,
            config=config,
            rng=rng,
        )
        prev_obs = new_prev
        ticks_used += used
        for obs0, act, obs1 in transitions[start_len:]:
            for ch in active_channels:
                o0, o1 = obs0[ch], obs1[ch]
                sa_counts[(ch, act)][o0] += 1
                sa_outcomes[(ch, act, o0)].add(o1)
                if o1 != o0:
                    channel_changes_on[(ch, act)] = True
                for p in active_channels:
                    if p != ch:
                        spa_counts[(ch, p, act)][(o0, obs0[p])] += 1
        if aut is not None:
            mode_automata[m_ch] = aut
            mode_live_dicts[m_ch] = aut.to_dicts()
            current_mode_states[m_ch] = aut.initial_state

    _maybe_run_mode_discovery()

    # Step 2: Frontier-directed exploration for remaining budget (parallel across all channels).
    while ticks_used < config.total_exploration_budget:
        if (
            config.enable_mode_tracking
            and ticks_used % 40 == 0
            and len(mode_discovery_attempted) < len(active_channels)
        ):
            _maybe_run_mode_discovery()
            if ticks_used >= config.total_exploration_budget:
                break

        if rng.random() < config.epsilon_random:
            act = int(rng.integers(0, n_actions))
        else:
            # Score actions by missing (o_c, a) and missing (o_c, o_p, a) cells
            # for parent-dependent (conflicting) channel-action pairs.
            conflicting_pairs = [
                (ch, a)
                for ch in active_channels
                if ch not in mode_automata
                for a in range(n_actions)
                if any(len(outs) > 1 for (c2, a2, _o), outs in sa_outcomes.items() if c2 == ch and a2 == a)
            ]
            conflicting_set = set(conflicting_pairs)
            # Determine best candidate parent per conflicting (ch, a) so frontier focuses cleanly.
            cand_parent: dict[tuple[int, int], int] = {}
            for ch, a in conflicting_pairs:
                best_p = None
                best_conf = 10**9
                for p in active_channels:
                    if p == ch:
                        continue
                    pair_outs: dict[tuple[int, int], set[int]] = defaultdict(set)
                    for obs0, a0, obs1 in transitions:
                        if a0 == a:
                            pair_outs[(obs0[ch], obs0[p])].add(obs1[ch])
                    c_cnt = sum(len(v) - 1 for v in pair_outs.values() if len(v) > 1)
                    if c_cnt < best_conf:
                        best_conf = c_cnt
                        best_p = p
                if best_p is not None:
                    cand_parent[(ch, a)] = best_p

            # Identify parent values that still have unvisited (o_c, o_p, a) cells.
            parent_need: Counter[int] = Counter()
            for (ch, a), p in cand_parent.items():
                if len(spa_counts[(ch, p, a)]) < 16:
                    parent_need[p] += 1

            scores = []
            for a in range(n_actions):
                sc = 0.0
                for ch in active_channels:
                    if ch in mode_automata:
                        continue
                    o_c = prev_obs[ch]
                    c_sa = sa_counts[(ch, a)][o_c]
                    if c_sa == 0:
                        sc += 40.0
                    if (ch, a) in conflicting_set and (ch, a) in cand_parent:
                        p = cand_parent[(ch, a)]
                        c_spa = spa_counts[(ch, p, a)][(o_c, prev_obs[p])]
                        if c_spa == 0:
                            sc += 120.0
                        else:
                            sc += 8.0 / (1.0 + c_spa)
                    # Bonus for steering a parent channel whose child needs diverse parent values.
                    if channel_changes_on[(ch, a)] and parent_need[ch] > 0:
                        sc += 2.5 * parent_need[ch]
                    sc += 0.5 / (1.0 + c_sa)
                # Keep mode-channel tracking sharp if mode state is momentarily unknown.
                for m_ch, aut in mode_automata.items():
                    if current_mode_states.get(m_ch) is None and a == aut.split_action:
                        sc += 60.0
                scores.append(sc)
            max_sc = max(scores) if scores else 0.0
            best_acts = [a for a, s in enumerate(scores) if s >= max_sc - 1e-9]
            act = best_acts[int(rng.integers(0, len(best_acts)))]

        nxt = substrate.step(act)
        transitions.append((prev_obs, act, nxt))
        seen_joint.add(nxt)
        for ch in active_channels:
            o0, o1 = prev_obs[ch], nxt[ch]
            sa_counts[(ch, act)][o0] += 1
            sa_outcomes[(ch, act, o0)].add(o1)
            if o1 != o0:
                channel_changes_on[(ch, act)] = True
            for p in active_channels:
                if p != ch:
                    spa_counts[(ch, p, act)][(o0, prev_obs[p])] += 1
            if ch in mode_automata:
                s_dict, t_dict, n_set = mode_live_dicts[ch]
                current_mode_states[ch] = _advance_mode_live(
                    mode_automata[ch],
                    s_dict,
                    t_dict,
                    n_set,
                    current_mode_states.get(ch),
                    act,
                    o0,
                    o1,
                )
        prev_obs = nxt
        ticks_used += 1

    # Step 3: Fit factored per-(channel, action) transition tables strictly offline.
    action_parents: dict[tuple[int, int], tuple[int, ...]] = {}
    action_tables: dict[tuple[int, int], dict[tuple[int, ...], int]] = {}
    majority_tables: dict[tuple[int, int, int], int] = {}
    noop_pairs: set[tuple[int, int]] = set()
    channel_parents: dict[int, tuple[int, ...]] = dict.fromkeys(active_channels, ())
    stochastic_channels: set[int] = set()

    for ch in active_channels:
        if ch in mode_automata:
            aut = mode_automata[ch]
            for a in aut.noop_actions:
                noop_pairs.add((ch, a))
            continue

        parents_union: set[int] = set()
        ch_stochastic = False
        for act in range(n_actions):
            by_o_counts: dict[int, Counter[int]] = defaultdict(Counter)
            always_same = True
            saw_any = False
            for obs0, a, obs1 in transitions:
                if a != act:
                    continue
                saw_any = True
                by_o_counts[obs0[ch]][obs1[ch]] += 1
                if obs1[ch] != obs0[ch]:
                    always_same = False
            for o_val, cnt in by_o_counts.items():
                majority_tables[(ch, act, o_val)] = cnt.most_common(1)[0][0]
            if saw_any and always_same:
                noop_pairs.add((ch, act))
                action_parents[(ch, act)] = ()
                action_tables[(ch, act)] = {
                    (o_val,): o_val for o_val in by_o_counts
                }
                continue

            det, p_tuple, tbl = _find_action_parent(
                ch, act, active_channels, transitions, config.max_parent_arity
            )
            if det:
                action_parents[(ch, act)] = p_tuple
                action_tables[(ch, act)] = tbl
                parents_union.update(p_tuple)
            else:
                # When mode tracking is disabled (ablation), use majority transitions
                # instead of flagging stochastic so static-theta_0 steering is tested fairly.
                if not config.enable_mode_tracking:
                    action_parents[(ch, act)] = ()
                    action_tables[(ch, act)] = {
                        (o_val,): cnt.most_common(1)[0][0]
                        for o_val, cnt in by_o_counts.items()
                    }
                else:
                    ch_stochastic = True
        if ch_stochastic:
            stochastic_channels.add(ch)
        channel_parents[ch] = tuple(sorted(parents_union))

    topo = _topological_order(active_channels, channel_parents)

    model = SteeringModel(
        n_actions=n_actions,
        active_channels=active_channels,
        decoy_channels=profile.decoy_channels,
        channel_parents=channel_parents,
        topological_order=topo,
        action_parents=action_parents,
        action_tables=action_tables,
        majority_tables=majority_tables,
        noop_channel_actions=frozenset(noop_pairs),
        mode_automata=mode_automata,
        current_mode_states=current_mode_states,
        seen_joint_states=frozenset(seen_joint),
        stochastic_channels=frozenset(stochastic_channels),
        exploration_ticks=ticks_used,
    )

    n_modes_per_ch = tuple(
        (ch, len(mode_automata[ch].split_next))
        for ch in sorted(mode_automata)
    )
    summary = SteeringModelContract(
        active_channels=active_channels,
        decoy_channels=profile.decoy_channels,
        channel_parents=tuple(
            (ch, channel_parents[ch]) for ch in active_channels
        ),
        topological_order=topo,
        mode_channels=tuple(sorted(mode_automata)),
        n_modes_per_channel=n_modes_per_ch,
        exploration_ticks=ticks_used,
        seen_joint_states_count=len(model.seen_joint_states),
        model_fingerprint=model.fingerprint(),
    )
    channel_roles = tuple((p.channel, p.role) for p in profile.channel_profiles)
    contract = freeze_contract(
        kind="STEERING",
        n_actions=n_actions,
        n_channels=substrate.n_channels,
        emitter_mode=substrate_emitter_mode(substrate),
        channel_roles=channel_roles,
        steering_summary=summary,
    )
    return contract, model
