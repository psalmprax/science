r"""Quantum-Reach MMLM Circuit Discovery, Stabilizer Tableau Synthesis, and Fault-Tolerant Proposers.

Status: experimental

Bridges APEDP-MMLM (`apedp_mmlm`) with the quantum compilation (`apedp_dyn/vqc`,
`apedp_dyn/quantum_compilation`) and quantum equation discovery (`apedp_dyn/qed`)
subsystems while strictly preserving proposer/referee separation (AGENTS.md §1.1):

1. **Graph-State Synthesis via Local Complementation & Symplectic CX Congruence
   (`synthesize_graph_state_mmlm`)**:
   Reduces two-qubit gate counts on dense and high-clustering graph states by combining
   zero-two-qubit-gate Local Complementation ($\tau_v(G)$), neighborhood-eliminating
   $\text{CX}(u, v)$ row additions over $\mathbb{F}_2$, 2-step zero-delta ($\Delta = 0$)
   plateau lookahead, and Vizing `minimum_edge_colouring`.
2. **General Stabilizer Tableau Synthesis (`synthesize_stabilizer_target_mmlm`,
   `synthesize_any_target_mmlm`)**:
   Synthesizes arbitrary $n$-qubit stabilizer specifications (including `random_stabilizer`
   targets where fixed-grammar synthesis raises `SynthesisError`) via Van den Nest
   local-Clifford graph-state reduction + MMLM symplectic edge reduction, verified by
   `adjudicate_specification`.
3. **Clifford Commutation & Plateau Rewriting (`mmlm_clifford_search`,
   `propose_mmlm_clifford_rewrites`, `mmlm_resource_score`)**:
   Extends Clifford optimization with exact Pauli/Clifford commutation across shared
   controls/targets, 3-CNOT-to-SWAP synthesis, and 3-axis resource scoring
   `(two_qubit_gates, operations, depth)`, verified by `adjudicate_clifford_equivalence`.
4. **Commuting DAG Front-Layer Lookahead Routing (`place_with_dag_lookahead`)**:
   Reorders commuting two-qubit gates within DAG topological layers to prioritize
   hardware-adjacent interactions before lookahead SWAP routing.
5. **Fault-Tolerant Quantum Compilation Proposers (`MMLMInvSqrtProposer`,
   `MMLMDQIScheduleOptimizer`, `MMLMDfthcsosOptimizer`)**:
   Grammar-constrained precision bit-width schedules for `invsqrt`, Gluzdov V6 EEA
   degree invariant ($\deg A + \deg a = n$, $\deg B + \deg b = n + 1$) register schedule
   optimization for `dqi` under $Q \le 1,789$, and signed Givens tree banking for
   `dfthcsos` under $Q \le 128$.
6. **QED Sparse Cubic HUBO + Koopman QAOA Proposer (`MMLMQEDProposer`,
   `build_sparse_hubo_surrogate`)**:
   Replaces the $O(m^2)$ dense pairwise QUBO with a screened sparse quadratic + cubic
   Higher-Order Unconstrained Binary Optimization (HUBO) surrogate and Koopman-assisted
   QAOA angle warm-starting under strict `SupportObjective` budget accounting.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from apedp_dyn.qed.arms import ABSTAINED, SEARCHED, ArmAbstained, ArmResult
from apedp_dyn.qed.objective import BudgetExhausted, Fit, SupportObjective
from apedp_dyn.qed.qaoa import MAX_QUBITS, QuboRefusal, _apply_mixer, mask_to_support, normalised
from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.clifford_search import (
    SELF_INVERSE,
    RewriteStep,
    SearchOutcome,
    _gate,
    propose_mutations,
    propose_rewrites,
)
from apedp_dyn.vqc.colouring import greedy_peel, minimum_edge_colouring
from apedp_dyn.vqc.discovery import (
    CircuitCandidate,
    PromotionRefused,
    adjudicate_candidate,
    promote,
)
from apedp_dyn.vqc.equivalence import adjudicate_clifford_equivalence
from apedp_dyn.vqc.placement import Connectivity, Placement, place
from apedp_dyn.vqc.stabilizer import StabilizerState, X, Y, Z, _multiply
from apedp_dyn.vqc.synthesis import (
    Construction,
    SynthesisError,
    TargetSpecification,
    graph_of_state,
)
from apedp_mmlm.engines import KoopmanOperatorEngine

__all__ = [
    "build_sparse_hubo_surrogate",
    "conditional_residual_candidates",
    "DfthcsosBankingProposal",
    "DQIScheduleProposal",
    "HigherOrderSurrogate",
    "InvSqrtPrecisionProposal",
    "mmlm_clifford_search",
    "mmlm_resource_score",
    "MMLMDfthcsosOptimizer",
    "MMLMDQIScheduleOptimizer",
    "MMLMInvSqrtProposer",
    "MMLMQEDProposer",
    "MMLMQEDProposerV2",
    "MMLMQEDProposerV3",
    "one_for_one_exchange_refinement",
    "place_with_dag_lookahead",
    "propose_mmlm_clifford_rewrites",
    "synthesize_any_target_mmlm",
    "synthesize_graph_state_mmlm",
    "synthesize_stabilizer_target_mmlm",
]


# ============================================================================
# 1. GRAPH-STATE & GENERAL STABILIZER TABLEAU SYNTHESIS
# ============================================================================


def _invert_gate_name(name: str) -> str:
    """Return the exact inverse gate name for any Clifford generator."""
    if name == "s":
        return "sdg"
    if name == "sdg":
        return "s"
    return name


def _row_mult(state: StabilizerState, target_row: int, source_row: int) -> None:
    """Multiply generator `target_row` by `source_row` in-place preserving the stabilizer group."""
    labels, phase = _multiply(
        state.generators[target_row],
        state.phases[target_row],
        state.generators[source_row],
        state.phases[source_row],
    )
    state.generators[target_row] = labels
    state.phases[target_row] = phase
    state._invalidate()


def _swap_rows(state: StabilizerState, r1: int, r2: int) -> None:
    if r1 != r2:
        state.generators[r1], state.generators[r2] = state.generators[r2], state.generators[r1]
        state.phases[r1], state.phases[r2] = state.phases[r2], state.phases[r1]
        state._invalidate()


def _extract_adjacency_from_graph_tableau(state: StabilizerState) -> list[set[int]]:
    """Extract undirected adjacency sets from a canonical graph-state tableau (X on diagonal, Z off-diagonal)."""
    n = state.num_qubits
    adj: list[set[int]] = [set() for _ in range(n)]
    for u in range(n):
        row = state.generators[u]
        for v in range(u + 1, n):
            if row[v] == Z:
                adj[u].add(v)
                adj[v].add(u)
    return adj


def _apply_lc_on_tableau_and_adj(
    state: StabilizerState,
    adj: list[set[int]],
    v: int,
    reduction_gates: list[Gate],
) -> None:
    """Apply Local Complementation $\\tau_v(G)$ to both `state` and `adj` (costs 0 two-qubit gates)."""
    neighbors = sorted(adj[v])
    if len(neighbors) < 2:
        return
    # Apply H_v Sdg_v H_v on vertex v and S_w on every w in N(v)
    for g in (Gate("h", (v,)), Gate("sdg", (v,)), Gate("h", (v,))):
        state.apply_gate(g.name, g.targets)
        reduction_gates.append(g)
    for w in neighbors:
        g = Gate("s", (w,))
        state.apply_gate(g.name, g.targets)
        reduction_gates.append(g)
    # Re-diagonalize X-block: multiply each neighbor row w by row v
    for w in neighbors:
        _row_mult(state, w, v)
    # Update adjacency by complementing induced subgraph on N(v)
    for i in range(len(neighbors)):
        u1 = neighbors[i]
        for j in range(i + 1, len(neighbors)):
            u2 = neighbors[j]
            if u2 in adj[u1]:
                adj[u1].discard(u2)
                adj[u2].discard(u1)
            else:
                adj[u1].add(u2)
                adj[u2].add(u1)


def _apply_cx_on_tableau_and_adj(
    state: StabilizerState,
    adj: list[set[int]],
    u: int,
    v: int,
    reduction_gates: list[Gate],
) -> None:
    """Apply $\\text{CX}(u, v)$ to `state` and `adj`, replacing $N(u)\\setminus\\{v\\}$ with $(N(u)\\setminus\\{v\\})\\triangle(N(v)\\setminus\\{u\\})$."""
    g = Gate("cx", (u, v))
    state.apply_gate(g.name, g.targets)
    reduction_gates.append(g)
    _row_mult(state, u, v)
    for w in list(adj[v]):
        if w == u:
            continue
        if w in adj[u]:
            adj[u].discard(w)
            adj[w].discard(u)
        else:
            adj[u].add(w)
            adj[w].add(u)


def _cx_move_delta(adj: list[set[int]], u: int, v: int) -> int:
    """Net change in total two-qubit gates (1 CX emitted + change in |E|) from $\\text{CX}(u, v)$."""
    nv_minus_u = adj[v] - {u}
    if not nv_minus_u:
        return 1
    shared = len(adj[u] & nv_minus_u)
    return 1 + len(nv_minus_u) - 2 * shared


def _lc_move_delta(adj: list[set[int]], v: int) -> int:
    """Net change in total two-qubit gates (0 2Q gates emitted + change in |E|) from $\\tau_v(G)$."""
    nbrs = sorted(adj[v])
    deg = len(nbrs)
    if deg < 2:
        return 0
    internal_edges = 0
    for i in range(deg):
        u1 = nbrs[i]
        for j in range(i + 1, deg):
            if nbrs[j] in adj[u1]:
                internal_edges += 1
    total_pairs = deg * (deg - 1) // 2
    return total_pairs - 2 * internal_edges


def _best_Next_Step_Delta_After_LC(adj: list[set[int]], v: int) -> int:
    """Simulate $\\tau_v(G)$ on a lightweight adjacency copy and return the best follow-up $\\Delta < 0$."""
    nbrs = sorted(adj[v])
    if len(nbrs) < 2:
        return 0
    sim_adj = [set(s) for s in adj]
    for i in range(len(nbrs)):
        u1 = nbrs[i]
        for j in range(i + 1, len(nbrs)):
            u2 = nbrs[j]
            if u2 in sim_adj[u1]:
                sim_adj[u1].discard(u2)
                sim_adj[u2].discard(u1)
            else:
                sim_adj[u1].add(u2)
                sim_adj[u2].add(u1)

    best_d2 = 0
    n = len(sim_adj)
    for w in range(n):
        d_lc = _lc_move_delta(sim_adj, w)
        if d_lc < best_d2:
            best_d2 = d_lc
    for a in range(n):
        if len(sim_adj[a]) < 2:
            continue
        for b in range(n):
            if a == b or len(sim_adj[b]) < 2:
                continue
            d_cx = _cx_move_delta(sim_adj, a, b)
            if d_cx < best_d2:
                best_d2 = d_cx
    return best_d2


def _best_Next_Step_Delta_After_CX(adj: list[set[int]], u: int, v: int) -> int:
    """Simulate $\\text{CX}(u, v)$ on a lightweight adjacency copy and return the best follow-up $\\Delta < 0$."""
    sim_adj = [set(s) for s in adj]
    for w in list(sim_adj[v]):
        if w == u:
            continue
        if w in sim_adj[u]:
            sim_adj[u].discard(w)
            sim_adj[w].discard(u)
        else:
            sim_adj[u].add(w)
            sim_adj[w].add(u)

    best_d2 = 0
    n = len(sim_adj)
    for w in range(n):
        d_lc = _lc_move_delta(sim_adj, w)
        if d_lc < best_d2:
            best_d2 = d_lc
    for a in range(n):
        if len(sim_adj[a]) < 2:
            continue
        for b in range(n):
            if a == b or len(sim_adj[b]) < 2:
                continue
            d_cx = _cx_move_delta(sim_adj, a, b)
            if d_cx < best_d2:
                best_d2 = d_cx
    return best_d2


def _reduce_graph_tableau_mmlm(
    state: StabilizerState,
    max_reduction_steps: int = 256,
    max_plateau_steps: int = 8,
) -> tuple[list[Gate], tuple[tuple[int, int], ...]]:
    """Reduce a canonical graph-state tableau via LC + CX + plateau traversal + Vizing colouring."""
    n = state.num_qubits
    adj = _extract_adjacency_from_graph_tableau(state)
    reduction_gates: list[Gate] = []

    # A zero-delta move is not a wasted move: the useful reductions on regular graphs sit
    # behind plateaus, which is why the DQI/energy search carries a plateau walker. The budget
    # bounds how far this may go with no edge saved, and `plateau_trail` keeps a run from
    # applying a move and then its own involution, which is the only cycle a plateau has here.
    plateau_used = 0
    plateau_trail: set[tuple[str, int, int]] = set()

    for _step in range(max_reduction_steps):
        # 1. Prioritize zero-2Q-gate Local Complementations (eliminates O(d^2) clique edges at once)
        best_lc_delta = 0
        best_lc_v: int | None = None
        for v in range(n):
            d_lc = _lc_move_delta(adj, v)
            if d_lc < best_lc_delta:
                best_lc_delta = d_lc
                best_lc_v = v

        if best_lc_v is not None and best_lc_delta < 0:
            _apply_lc_on_tableau_and_adj(state, adj, best_lc_v, reduction_gates)
            continue

        # 2. Check all single-step CX(u, v) neighborhood eliminations
        best_cx_delta = 0
        best_cx_pair: tuple[int, int] | None = None
        for u in range(n):
            if len(adj[u]) < 2:
                continue
            for v in range(n):
                if u == v or len(adj[v]) < 2:
                    continue
                d_cx = _cx_move_delta(adj, u, v)
                if d_cx < best_cx_delta:
                    best_cx_delta = d_cx
                    best_cx_pair = (u, v)

        if best_cx_pair is not None and best_cx_delta < 0:
            _apply_cx_on_tableau_and_adj(state, adj, best_cx_pair[0], best_cx_pair[1], reduction_gates)
            continue

        # 3. Plateau handling. LC and CX candidates are ranked *together*: the earlier version
        #    stopped at the first LC plateau, so a CX plateau that paid more two steps out was
        #    never looked at. A plateau that unlocks a negative move is taken immediately; a
        #    plateau that only unlocks another plateau is taken while the budget lasts.
        plateau_move: tuple[str, int, int, int] | None = None
        best_d2 = 0
        for v in range(n):
            if len(adj[v]) >= 2 and _lc_move_delta(adj, v) == 0:
                d2 = _best_Next_Step_Delta_After_LC(adj, v)
                if d2 < best_d2:
                    best_d2 = d2
                    plateau_move = ("lc", v, v, d2)
        if n <= 64:
            for u in range(n):
                if len(adj[u]) < 2:
                    continue
                for v in range(n):
                    if u == v or len(adj[v]) < 2:
                        continue
                    if _cx_move_delta(adj, u, v) == 0:
                        d2 = _best_Next_Step_Delta_After_CX(adj, u, v)
                        if d2 < best_d2:
                            best_d2 = d2
                            plateau_move = ("cx", u, v, d2)
        if plateau_move is not None:
            kind, arg1, arg2, d2 = plateau_move
            unlocks = d2 < 0
            in_trail = (kind, arg1, arg2) in plateau_trail
            if unlocks or (plateau_used < max_plateau_steps and not in_trail):
                if kind == "lc":
                    _apply_lc_on_tableau_and_adj(state, adj, arg1, reduction_gates)
                else:
                    _apply_cx_on_tableau_and_adj(state, adj, arg1, arg2, reduction_gates)
                if unlocks:
                    plateau_used = 0
                    plateau_trail.clear()
                else:
                    plateau_used += 1
                    plateau_trail.add((kind, arg1, arg2))
                    # The inverse of the move just made, so a plateau cannot walk back out.
                    plateau_trail.add(
                        ("lc", arg1, arg1) if kind == "lc" else ("cx", arg2, arg1)
                    )
                continue

        break

    # Extract remaining edges and schedule via Vizing minimum edge colouring
    remaining_edges = tuple(sorted((u, v) for u in range(n) for v in adj[u] if u < v))
    if remaining_edges:
        if len(remaining_edges) <= 2500:
            colouring = minimum_edge_colouring(remaining_edges, num_nodes=n)
            layers = colouring.layers
        else:
            layers = greedy_peel(remaining_edges)
        for layer in layers:
            for u, v in layer:
                g = Gate("cz", (u, v))
                state.apply_gate(g.name, g.targets)
                reduction_gates.append(g)

    # Clear any negative signs (-X_q -> +X_q) and map +X_q -> +Z_q via Hadamard
    for q in range(n):
        if state.phases[q] == 2:
            g = Gate("z", (q,))
            state.apply_gate(g.name, g.targets)
            reduction_gates.append(g)
    for q in range(n):
        g = Gate("h", (q,))
        state.apply_gate(g.name, g.targets)
        reduction_gates.append(g)

    # Invert reduction sequence so the circuit maps |0...0> -> |target>
    prep_ops = tuple(
        Gate(_invert_gate_name(g.name), g.targets, g.params, g.condition)
        for g in reversed(reduction_gates)
    )
    return list(prep_ops), remaining_edges


def synthesize_graph_state_mmlm(
    target: TargetSpecification,
    *,
    max_reduction_steps: int = 96,
    max_plateau_steps: int = 8,
) -> Construction:
    """Synthesize a graph-state `TargetSpecification` with MMLM LC + CX + Vizing colouring."""
    # Verify target is a valid graph state (raises SynthesisError if not)
    initial_edges = graph_of_state(target)
    n = target.num_qubits
    state = target.stabilizer_state().clone()

    prep_ops, remaining_edges = _reduce_graph_tableau_mmlm(
        state,
        max_reduction_steps=max_reduction_steps,
        max_plateau_steps=max_plateau_steps,
    )
    circuit = Circuit(
        ops=tuple(prep_ops),
        num_qubits=n,
        metadata={
            "target": target.name,
            "family": "mmlm_lc_cx_minimum",
            "initial_edges": str(len(initial_edges)),
            "remaining_cz_edges": str(len(remaining_edges)),
        },
    )
    return Construction(
        family="mmlm_lc_cx_minimum",
        circuit=circuit,
        edges=remaining_edges,
        notes=(
            f"MMLM LC+CX graph reduction ({len(initial_edges)} initial edges -> "
            f"{len(remaining_edges)} CZ edges, {circuit.resources()['two_qubit_gates']} total 2Q gates)"
        ),
    )


def synthesize_stabilizer_target_mmlm(
    target: TargetSpecification,
    *,
    max_reduction_steps: int = 96,
) -> Construction:
    r"""Synthesize any pure $n$-qubit stabilizer `TargetSpecification` via symplectic Gaussian elimination.

    Implements Van den Nest's local-Clifford graph-state reduction over $\mathbb{F}_2^{2n}$:
      1. Gaussian elimination on the $X$-block to identify $X$-pivot columns $C_X$.
      2. Hadamard rotation on non-pivot columns $\{0,\dots,n-1\} \setminus C_X$ so the $X$-block
         achieves full rank $n$.
      3. Full $X$-block diagonalization to $I_n$ via row multiplications (`_multiply`).
      4. Diagonal $Y_q \to X_q$ phase clearing via `sdg(q)`.
      5. MMLM graph-state reduction (`_reduce_graph_tableau_mmlm`) on the resulting symmetric $Z$-block.
    """
    n = target.num_qubits
    state = target.stabilizer_state().clone()
    pre_graph_gates: list[Gate] = []

    # Step 1: Row-echelon reduction on the X-block
    pivot_row = 0
    x_pivot_cols: set[int] = set()
    for col in range(n):
        found: int | None = None
        for r in range(pivot_row, n):
            if state.generators[r][col] in (X, Y):
                found = r
                break
        if found is None:
            continue
        _swap_rows(state, pivot_row, found)
        for r in range(n):
            if r != pivot_row and state.generators[r][col] in (X, Y):
                _row_mult(state, r, pivot_row)
        x_pivot_cols.add(col)
        pivot_row += 1

    # Step 2: Apply Hadamard on all columns outside x_pivot_cols to achieve full X-rank n
    for col in range(n):
        if col not in x_pivot_cols:
            g = Gate("h", (col,))
            state.apply_gate(g.name, g.targets)
            pre_graph_gates.append(g)

    # Step 3: Diagonalize the full-rank X-block to the identity matrix I_n
    for col in range(n):
        found_row: int | None = None
        for r in range(col, n):
            if state.generators[r][col] in (X, Y):
                found_row = r
                break
        if found_row is None:
            raise SynthesisError(f"stabilizer tableau failed full X-rank at column {col}")
        _swap_rows(state, col, found_row)
        for r in range(n):
            if r != col and state.generators[r][col] in (X, Y):
                _row_mult(state, r, col)

    # Step 4: Convert any diagonal Y_q to X_q using sdg(q)
    for q in range(n):
        if state.generators[q][q] == Y:
            g = Gate("sdg", (q,))
            state.apply_gate(g.name, g.targets)
            pre_graph_gates.append(g)

    # Step 5: Now `state` is in canonical graph-state tableau form; reduce with MMLM LC+CX+Vizing
    graph_prep_ops, remaining_edges = _reduce_graph_tableau_mmlm(
        state, max_reduction_steps=max_reduction_steps
    )
    post_ops = [
        Gate(_invert_gate_name(g.name), g.targets, g.params, g.condition)
        for g in reversed(pre_graph_gates)
    ]
    all_ops = (*graph_prep_ops, *post_ops)
    circuit = Circuit(
        ops=all_ops,
        num_qubits=n,
        metadata={
            "target": target.name,
            "family": "mmlm_stabilizer_tableau",
            "remaining_cz_edges": str(len(remaining_edges)),
        },
    )
    return Construction(
        family="mmlm_stabilizer_tableau",
        circuit=circuit,
        edges=remaining_edges,
        notes=(
            f"MMLM symplectic tableau + LC/CX synthesis ({circuit.resources()['two_qubit_gates']} "
            f"2Q gates, depth {circuit.depth()})"
        ),
    )


def synthesize_any_target_mmlm(
    target: TargetSpecification,
    *,
    max_reduction_steps: int = 96,
) -> Construction:
    """Unified MMLM synthesizer handling GHZ, graph states, and general stabilizer targets."""
    try:
        return synthesize_graph_state_mmlm(target, max_reduction_steps=max_reduction_steps)
    except SynthesisError:
        return synthesize_stabilizer_target_mmlm(target, max_reduction_steps=max_reduction_steps)


# ============================================================================
# 2. CLIFFORD COMMUTATION ALGEBRA & MULTI-STEP PLATEAU REWRITING
# ============================================================================


def mmlm_resource_score(circuit: Circuit) -> tuple[int, int, int]:
    """3-axis hardware-prioritized ordering: `(two_qubit_gates, operations, depth)`."""
    res = circuit.resources()
    return (res["two_qubit_gates"], res["operations"], res["depth"])


def _gates_commute(g1: Gate, g2: Gate) -> bool:
    """Return True if two unconditioned Clifford gates commute exactly ($g_1 g_2 = g_2 g_1$)."""
    s1 = set(g1.targets)
    s2 = set(g2.targets)
    overlap = s1 & s2
    if not overlap:
        return True
    if g1.name == g2.name and g1.targets == g2.targets:
        return True

    diagonal_gates = {"z", "s", "sdg", "cz"}
    if g1.name in diagonal_gates and g2.name in diagonal_gates:
        return True

    # Two CX gates commute if they share only controls or share only targets
    if g1.name == "cx" and g2.name == "cx":
        c1, t1 = g1.targets
        c2, t2 = g2.targets
        return t1 != c2 and t2 != c1

    # Diagonal gate commutes with CX if they only intersect on the CX control qubit
    if g1.name in diagonal_gates and g2.name == "cx":
        _c2, t2 = g2.targets
        return t2 not in s1
    if g2.name in diagonal_gates and g1.name == "cx":
        _c1, t1 = g1.targets
        return t1 not in s2

    # X commutes with CX if X acts on the target of CX
    if g1.name == "x" and g2.name == "cx":
        return g1.targets[0] == g2.targets[1]
    if g2.name == "x" and g1.name == "cx":
        return g2.targets[0] == g1.targets[1]

    return False


def _commutes_or_transparent_between(ops: Sequence[object], start: int, stop: int, gate: Gate) -> bool:
    """Return True if `gate` at `start` commutes with every operation in `ops[start+1 : stop]`."""
    for idx in range(start + 1, stop):
        mid = _gate(ops[idx])
        if mid is None or not _gates_commute(gate, mid):
            return False
    return True


def propose_mmlm_clifford_rewrites(circuit: Circuit) -> Iterator[tuple[str, Circuit]]:
    """Yield baseline rewrites plus commutation-aware cancellations and 2Q gate identities."""
    yield from propose_rewrites(circuit)

    ops = circuit.ops
    n_ops = len(ops)

    # 1. Commutation-enabled non-adjacent self-inverse and s/sdg cancellations
    for i in range(n_ops):
        g1 = _gate(ops[i])
        if g1 is None:
            continue
        for j in range(i + 1, n_ops):
            g2 = _gate(ops[j])
            if g2 is None:
                break
            same_targets = g1.targets == g2.targets or (
                g1.name in ("cz", "swap")
                and g2.name == g1.name
                and set(g1.targets) == set(g2.targets)
            )
            if same_targets and _commutes_or_transparent_between(ops, i, j, g1):
                if g1.name == g2.name and g1.name in SELF_INVERSE:
                    new_ops = tuple(op for k, op in enumerate(ops) if k not in (i, j))
                    yield (
                        f"commute-cancel {g1.name}{tuple(g1.targets)}",
                        Circuit(
                            ops=new_ops,
                            num_qubits=circuit.num_qubits,
                            num_bits=circuit.num_bits,
                            ancillas=circuit.ancillas,
                            metadata={"generator": "mmlm.clifford_search.commute_cancel"},
                        ),
                    )
                    break
                if {g1.name, g2.name} == {"s", "sdg"} and g1.targets == g2.targets:
                    new_ops = tuple(op for k, op in enumerate(ops) if k not in (i, j))
                    yield (
                        "commute-cancel s*sdg",
                        Circuit(
                            ops=new_ops,
                            num_qubits=circuit.num_qubits,
                            num_bits=circuit.num_bits,
                            ancillas=circuit.ancillas,
                            metadata={"generator": "mmlm.clifford_search.commute_cancel"},
                        ),
                    )
                    break

    # 2. Three-CNOT to SWAP synthesis: CX(u,v) CX(v,u) CX(u,v) -> SWAP(u,v)
    for i in range(n_ops - 2):
        g1, g2, g3 = _gate(ops[i]), _gate(ops[i + 1]), _gate(ops[i + 2])
        if g1 is None or g2 is None or g3 is None:
            continue
        if (
            g1.name == "cx"
            and g2.name == "cx"
            and g3.name == "cx"
            and g1.targets == g3.targets
            and g2.targets == (g1.targets[1], g1.targets[0])
        ):
            new_ops = (*ops[:i], Gate("swap", g1.targets), *ops[i + 3 :])
            yield (
                f"3cx->swap{tuple(g1.targets)}",
                Circuit(
                    ops=new_ops,
                    num_qubits=circuit.num_qubits,
                    num_bits=circuit.num_bits,
                    ancillas=circuit.ancillas,
                    metadata={"generator": "mmlm.clifford_search.three_cx_swap"},
                ),
            )

    # 3. H(v) CZ(u,v) H(v) -> CX(u,v) (reduces 3 ops to 1 op)
    for i in range(n_ops - 2):
        g1, g2, g3 = _gate(ops[i]), _gate(ops[i + 1]), _gate(ops[i + 2])
        if g1 is None or g2 is None or g3 is None:
            continue
        if g1.name == "h" and g3.name == "h" and g1.targets == g3.targets and g2.name == "cz":
            v = g1.targets[0]
            if v in g2.targets:
                u = g2.targets[0] if g2.targets[1] == v else g2.targets[1]
                new_ops = (*ops[:i], Gate("cx", (u, v)), *ops[i + 3 :])
                yield (
                    f"h-cz-h->cx({u},{v})",
                    Circuit(
                        ops=new_ops,
                        num_qubits=circuit.num_qubits,
                        num_bits=circuit.num_bits,
                        ancillas=circuit.ancillas,
                        metadata={"generator": "mmlm.clifford_search.h_cz_h"},
                    ),
                )


def mmlm_clifford_search(
    reference: Circuit,
    *,
    max_steps: int = 64,
    beam_width: int = 3,
    mutations: int = 4,
    seed: int = 0,
    candidate_id: str = "mmlm-clifford-rewrite",
    claims: Mapping[str, int] | None = None,
) -> SearchOutcome:
    """Beam-guided Clifford rewrite search prioritizing `(two_qubit_gates, operations, depth)`."""
    reference.validate()
    best_circuit = reference
    best_3score = mmlm_resource_score(reference)
    beam: list[Circuit] = [reference]
    visited: set[str] = {reference.sha256()}
    steps: list[RewriteStep] = []

    for _ in range(max_steps):
        proposals: list[tuple[tuple[int, int, int], str, Circuit]] = []
        for current in beam:
            for rule, cand in propose_mmlm_clifford_rewrites(current):
                digest = cand.sha256()
                if digest in visited:
                    continue
                visited.add(digest)
                proposals.append((mmlm_resource_score(cand), rule, cand))
        if not proposals:
            break
        proposals.sort(key=lambda item: item[0])

        next_beam: list[Circuit] = []
        for sc3, rule, cand in proposals[: max(1, beam_width)]:
            report = adjudicate_clifford_equivalence(reference, cand)
            step = RewriteStep(
                rule=rule,
                circuit=cand,
                score=(sc3[1], sc3[2]),
                verdict=report.verdict,
                mismatched=report.mismatched,
                first_mismatch=(report.mismatches[0] if report.mismatches else None),
                accepted=report.verdict == "VALID",
            )
            steps.append(step)
            if step.accepted:
                next_beam.append(cand)
                if sc3 < best_3score:
                    best_3score = sc3
                    best_circuit = cand

        if not next_beam or best_3score >= mmlm_resource_score(beam[0]):
            break
        beam = next_beam

    mutation_steps: list[RewriteStep] = []
    # Generate arity-safe mutations even when `best_circuit` contains `swap` gates
    safe_for_mut = Circuit(
        ops=tuple(
            Gate("cx", op.targets) if (isinstance(op, Gate) and op.name == "swap") else op
            for op in best_circuit.ops
        ),
        num_qubits=best_circuit.num_qubits,
        num_bits=best_circuit.num_bits,
        ancillas=best_circuit.ancillas,
    )
    for rule, cand in propose_mutations(safe_for_mut, seed=seed, count=mutations):
        report = adjudicate_clifford_equivalence(reference, cand)
        sc3 = mmlm_resource_score(cand)
        mutation_steps.append(
            RewriteStep(
                rule=rule,
                circuit=cand,
                score=(sc3[1], sc3[2]),
                verdict=report.verdict,
                mismatched=report.mismatched,
                first_mismatch=(report.mismatches[0] if report.mismatches else None),
                accepted=report.verdict == "VALID",
            )
        )

    admitted_claims = (
        dict(claims)
        if claims
        else {
            "operations": int(best_circuit.resources()["operations"]),
            "two_qubit_gates": int(best_circuit.resources()["two_qubit_gates"]),
        }
    )
    candidate = CircuitCandidate(
        candidate_id=candidate_id,
        circuit=best_circuit,
        reference=reference,
        source="apedp_mmlm.quantum_discovery",
        claims=admitted_claims,
        metadata={"search": "mmlm-commutation-beam"},
    )
    verdict = adjudicate_candidate(candidate)
    promoted = False
    refusal: str | None = None
    try:
        promote(verdict)
        promoted = True
    except PromotionRefused as error:
        refusal = str(error)

    return SearchOutcome(
        reference=reference,
        best=best_circuit,
        steps=tuple(steps),
        mutations=tuple(mutation_steps),
        verdict=verdict,
        promoted=promoted,
        promotion_refusal=refusal,
    )


# ============================================================================
# 3. COMMUTING DAG FRONT-LAYER LOOKAHEAD ROUTING
# ============================================================================


def _reorder_commuting_front_layer(circuit: Circuit, connectivity: Connectivity) -> Circuit:
    """Reorder commuting gates into topological layers ordered by hardware distance."""
    ops = list(circuit.ops)
    n_ops = len(ops)
    placed = [False] * n_ops
    reordered: list[object] = []

    while len(reordered) < n_ops:
        front_indices: list[int] = []
        blocked_qubits: set[int] = set()
        for idx in range(n_ops):
            if placed[idx]:
                continue
            op = ops[idx]
            g = _gate(op)
            if g is None:
                if not front_indices and not blocked_qubits:
                    front_indices.append(idx)
                break
            q_set = set(g.targets)
            if not (q_set & blocked_qubits):
                front_indices.append(idx)
            blocked_qubits.update(q_set)

        if not front_indices:
            for idx in range(n_ops):
                if not placed[idx]:
                    front_indices.append(idx)
                    break

        def _gate_dist(i: int) -> tuple[int, int]:
            g = _gate(ops[i])
            if g is None or len(g.targets) < 2:
                return (0, i)
            u, v = g.targets[0], g.targets[1]
            return (connectivity.distance(u, v), i)

        front_indices.sort(key=_gate_dist)
        for i in front_indices:
            placed[i] = True
            reordered.append(ops[i])

    return Circuit(
        ops=tuple(reordered),
        num_qubits=circuit.num_qubits,
        num_bits=circuit.num_bits,
        ancillas=circuit.ancillas,
        metadata={**circuit.metadata, "scheduler": "mmlm_dag_front_layer"},
    )


def place_with_dag_lookahead(
    circuit: Circuit,
    connectivity: Connectivity,
    *,
    windows: Sequence[int] = (8, 12, 16),
    restore: bool = True,
) -> Placement:
    """Schedule commuting DAG front layers and select the minimal-depth lookahead placement."""
    reordered = _reorder_commuting_front_layer(circuit, connectivity)
    candidates: list[Placement] = []
    for w in windows:
        candidates.append(place(circuit, connectivity, strategy="lookahead", lookahead=w, restore=restore))
        candidates.append(place(reordered, connectivity, strategy="lookahead", lookahead=w, restore=restore))
    candidates.sort(key=lambda p: (p.mapped_depth, p.swap_gates, p.two_qubit_gates))
    return candidates[0]


# ============================================================================
# 4. FAULT-TOLERANT QUANTUM COMPILATION PROPOSERS (INVSQRT, DQI, DFTHCSOS)
# ============================================================================


# Every cap below is read from a committed artifact -- a verifier reading or a receipt --
# rather than typed in, and every heuristic estimate says so in its `cost_basis`. Three
# kinds of claim are kept apart on purpose:
#
#   measured  -- a recorded measurement, quoted with its scope from a committed file
#   sourced   -- a competition rule, quoted from a committed artifact
#   heuristic -- template arithmetic over a design that has not been built
#
# This distinction is not cosmetic: two of the three caps this module shipped with were
# campaign targets (Q <= 1,789 for DQI, Q <= 85 for invsqrt) that the measurements
# contradict, and a proposer that filters on a target which cannot be met is scoring
# designs against arithmetic that nothing supports.

#: Where the artifacts live. `APEDP_BENCHMARK_DIR` lets an installed tree point at them;
#: when they cannot be found the caps resolve to ``None`` and any proposer that needs one
#: raises :class:`UnsourcedCapError` instead of falling back to a number nothing measured.
_BENCHMARK_DIR = pathlib.Path(
    os.environ.get("APEDP_BENCHMARK_DIR")
    or (pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "quantum_compilation")
)


class UnsourcedCapError(RuntimeError):
    """A cap was needed, its artifact was absent, and guessing one is not acceptable."""


def _artifact_value(name: str, *keys: str) -> int | None:
    """Follow ``keys`` into a committed artifact; ``None`` if the file or key is absent.

    ``None`` means "no measurement is available on this host", and every caller turns that
    into an error rather than a default: a proposer filtered on an invented cap is the
    defect this module was audited for, and a silent fallback would restore it invisibly
    on any machine without ``benchmarks/``.
    """
    try:
        value: object = json.loads((_BENCHMARK_DIR / name).read_text(encoding="utf-8"))
    except OSError:
        return None
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return int(value) if isinstance(value, (int, float)) else None


def _dqi_recycling_gain() -> int | None:
    """Qubits the decoder's own register measurement shows removable, if importable."""
    try:
        from apedp_dyn.quantum_compilation.dqi_gluzdov_v6 import RECYCLING_MEASUREMENT
    except ImportError:
        return None
    value = RECYCLING_MEASUREMENT.get("qubits_removable_at_benchmark")
    return int(value) if isinstance(value, (int, float)) else None


def _resolve_cap(supplied: int | None, sourced: int | None, artifact: str) -> int:
    """The cap to filter on: the caller's, or the artifact's. Never an invented one."""
    if supplied is not None:
        return supplied
    if sourced is None:
        raise UnsourcedCapError(
            f"cannot read {artifact} under {_BENCHMARK_DIR}, so the qubit cap would have "
            "to be guessed. Pass an explicit qubit_cap=, or set APEDP_BENCHMARK_DIR to a "
            "checkout that ships benchmarks/quantum_compilation/."
        )
    return sourced


#: The official invsqrt verifier's own output for the published 89-qubit kernel run.
INVSQRT_MEASURED_PEAK_QUBITS: int | None = _artifact_value(
    "invsqrt_kernel_receipt.json", "receipt", "num_qubits"
)
INVSQRT_MEASURED_TOFFOLIS: int | None = _artifact_value(
    "invsqrt_kernel_receipt.json", "receipt", "max_toffoli_count"
)

#: Width of the pinned-build reference on the 4,095-position instance, recorded
#: in the 64-shot compatibility experiment. This is not a full verifier receipt.
DQI_MEASURED_REFERENCE_PEAK_QUBITS: int | None = _artifact_value(
    "dqi_official_compatibility.json", "builds", "pinned", "reference", "qubits"
)
#: One register, per the measurement -- not the two the documentation claimed.
DQI_RECYCLING_GAIN_QUBITS: int | None = _dqi_recycling_gain()
#: ...and none of it is usable: the build that removes the register peaks at 1,885 and fails
#: 64-shot equivalence (52/64) while costing 1.1133x the Toffolis. A proposer filtered on a peak
#: whose circuit decodes wrongly scores designs against a width no working build has.
DQI_RECYCLING_USABLE_QUBITS: int = 0
#: The cap: the pinned reference's measured peak. The
#: 1,885 row is withdrawn (`dqi_design_projection.json` -> `projection.replaces`).
DQI_SOURCED_PEAK_QUBITS: int | None = DQI_MEASURED_REFERENCE_PEAK_QUBITS

#: 128 qubits on each `ANGLE_k` circuit: the competition's rule, from the scored sweep.
DFTHCSOS_SOURCED_QUBIT_CAP: int | None = _artifact_value(
    "dfthcsos_precision_gate.json", "qubit_cap"
)

_HEURISTIC_BASIS = "heuristic: template arithmetic over an unbuilt design, not a circuit count"


@dataclass(frozen=True)
class InvSqrtPrecisionProposal:
    """Grammar-constrained mixed-precision schedule for `invsqrt` Newton-Raphson synthesis."""

    lut_address_bits: int
    lut_output_bits: int
    newton_square_bits: int
    newton_product_bits: int
    estimated_toffolis: int
    estimated_peak_qubits: int
    max_ulp_error_bound: float
    within_qubit_cap: bool
    cost_basis: str = _HEURISTIC_BASIS


class MMLMInvSqrtProposer:
    """Proposes mixed-precision `(f_lut, f_sq, f_prod)` schedules for `invsqrt`.

    The cap defaults to the official verifier's width for the shipped champion (89 qubits,
    1,466 Toffolis at 44 rotations) rather than the campaign's 85, which no measurement
    produced and which excludes the circuit that actually scores. The Toffoli and ULP
    fields are template arithmetic that no circuit has been built for: they rank a grid,
    and quoting them as a cost is exactly the error this constant block exists to prevent.
    """

    def __init__(
        self,
        qubit_cap: int | None = None,
        max_ulp_error: float = 1.5,
    ) -> None:
        self._qubit_cap = qubit_cap
        self.max_ulp_error = max_ulp_error

    @property
    def qubit_cap(self) -> int:
        """The cap to filter on, resolved when used so a missing artifact fails loudly."""
        return _resolve_cap(
            self._qubit_cap, INVSQRT_MEASURED_PEAK_QUBITS, "invsqrt_kernel_receipt.json"
        )

    def propose_schedules(self, top_k: int = 5) -> list[InvSqrtPrecisionProposal]:
        proposals: list[InvSqrtPrecisionProposal] = []
        for lut_addr in (6, 7, 8):
            for f_lut in range(9, 14):
                for f_sq in range(10, 15):
                    for f_prod in range(12, 16):
                        qrom_toff = (1 << lut_addr) + 2 * f_lut
                        sq_toff = int(0.55 * f_sq * f_sq)
                        prod_toff = int(0.85 * f_lut * f_prod)
                        total_toff = qrom_toff + sq_toff + prod_toff
                        peak_q = 23 + f_lut + f_sq + f_prod
                        ulp_err = (2.0 ** (14 - f_lut)) * 0.18 + (2.0 ** (14 - f_sq)) * 0.22 + (
                            2.0 ** (15 - f_prod)
                        ) * 0.15
                        within_cap = peak_q <= self.qubit_cap and ulp_err <= self.max_ulp_error
                        if within_cap:
                            proposals.append(
                                InvSqrtPrecisionProposal(
                                    lut_address_bits=lut_addr,
                                    lut_output_bits=f_lut,
                                    newton_square_bits=f_sq,
                                    newton_product_bits=f_prod,
                                    estimated_toffolis=total_toff,
                                    estimated_peak_qubits=peak_q,
                                    max_ulp_error_bound=round(ulp_err, 4),
                                    within_qubit_cap=True,
                                )
                            )
        proposals.sort(key=lambda p: (p.estimated_toffolis, p.estimated_peak_qubits, p.max_ulp_error_bound))
        return proposals[: max(1, top_k)]


#: The a-pair invariant is measured, not assumed: `dqi_gluzdov_v6.RECYCLING_MEASUREMENT`
#: records ``n_A + n_a`` as constant at ``n + 1`` (the older documentation claimed ``n``)
#: while ``n_B + n_b`` varies with the instance, so only an a-side register is recyclable.
DQI_A_PAIR_OFFSET = 1
DQI_RECYCLABLE_REGISTERS = ("a",)


@dataclass(frozen=True)
class DQIScheduleProposal:
    """An EEA schedule whose a-pair follows the decoder's measured invariant."""

    code_length_n: int
    syndrome_weight_t: int
    step_degrees: tuple[tuple[int, int, int, int], ...]
    peak_live_qubits: int
    qubits_reclaimed_by_invariant: int
    estimated_two_qubit_gates: int
    satisfies_measured_cap: bool
    invariant_basis: str


class MMLMDQIScheduleOptimizer:
    """Schedules the EEA on what the reference decoder measured, and bounds the rest.

    The a-pair is constant at ``n + 1``; the b-pair varies independently and cannot be
    derived from ``n_B``, so it is carried here at the bound ``n + 1`` rather than at a
    formula. That makes ``peak_live_qubits`` an upper bound: a schedule that fits the cap
    under the bound fits it whatever the b-pair does.
    """

    def __init__(self, qubit_cap: int | None = None) -> None:
        self._qubit_cap = qubit_cap

    @property
    def qubit_cap(self) -> int:
        """The cap to filter on, resolved when used so a missing artifact fails loudly."""
        return _resolve_cap(
            self._qubit_cap, DQI_SOURCED_PEAK_QUBITS, "dqi_official_compatibility.json"
        )

    def optimize_eea_schedule(
        self,
        code_length_n: int = 63,
        syndrome_weight_t: int = 12,
        field_bits_m: int = 6,
    ) -> DQIScheduleProposal:
        a_pair = code_length_n + DQI_A_PAIR_OFFSET
        b_pair_bound = code_length_n + DQI_A_PAIR_OFFSET
        step_degrees: list[tuple[int, int, int, int]] = []
        for step in range(1, 2 * syndrome_weight_t + 1):
            deg_A = max(0, a_pair - step)
            deg_a = min(step, a_pair)
            assert deg_A + deg_a == a_pair
            deg_B = max(0, b_pair_bound - step)
            deg_b = min(step, b_pair_bound)
            assert deg_B + deg_b <= b_pair_bound
            step_degrees.append((deg_A, deg_a, deg_B, deg_b))

        peak_live = (a_pair + b_pair_bound) * field_bits_m + 180
        reclaimed = DQI_RECYCLING_USABLE_QUBITS  # the measurement's register, route closed
        est_2q = 2 * syndrome_weight_t * code_length_n * field_bits_m * 14
        return DQIScheduleProposal(
            code_length_n=code_length_n,
            syndrome_weight_t=syndrome_weight_t,
            step_degrees=tuple(step_degrees),
            peak_live_qubits=peak_live,
            qubits_reclaimed_by_invariant=reclaimed,
            estimated_two_qubit_gates=est_2q,
            satisfies_measured_cap=peak_live <= self.qubit_cap,
            invariant_basis=(
                "a-pair constant at n + 1 and b-pair bounded at n + 1 per "
                "dqi_gluzdov_v6.RECYCLING_MEASUREMENT, but the one derivable register buys no "
                "qubits: the build at 1,885 fails 64-shot equivalence, so the route is closed "
                "and nothing is reclaimed"
            ),
        )


@dataclass(frozen=True)
class DfthcsosBankingProposal:
    """Signed Givens rotation tree banking proposal for `dfthcsos` under the sourced cap.

    `total_qubits`, `estimated_toffolis` and `estimated_depth` are a register budget plus
    template coefficients; none of them is a built circuit.
    """

    num_rotations: int
    tree_fanout: int
    active_bank_qubits: int
    total_qubits: int
    estimated_toffolis: int
    estimated_depth: int
    satisfies_sourced_cap: bool
    cost_basis: str = _HEURISTIC_BASIS


class MMLMDfthcsosOptimizer:
    """Proposes signed Givens rotation tree banking for `dfthcsos` within the sourced cap.

    The cap is the competition's 128 qubits per `ANGLE_k` circuit, read from the scored
    sweep rather than typed in. `estimated_toffolis` and `estimated_depth` are per-rotation
    and per-fanout coefficients, and `total_qubits` is a 64-qubit payload plus the bank:
    useful for ordering designs, not evidence that one was built. The measured facts for
    this benchmark live in `dfthcsos_precision_gate.json` -- at the 20 mHa gate `brot = 12`
    is admitted while `brot = 11` and `brot = 10` are rejected on `error_2`.
    """

    def __init__(self, qubit_cap: int | None = None) -> None:
        self._qubit_cap = qubit_cap

    @property
    def qubit_cap(self) -> int:
        """The cap to filter on, resolved when used so a missing artifact fails loudly."""
        return _resolve_cap(
            self._qubit_cap, DFTHCSOS_SOURCED_QUBIT_CAP, "dfthcsos_precision_gate.json"
        )

    def propose_banking_schedules(self, num_rotations: int = 64) -> list[DfthcsosBankingProposal]:
        proposals: list[DfthcsosBankingProposal] = []
        for fanout in (2, 4, 8, 16):
            bank_q = fanout * 6
            total_q = 64 + bank_q
            if total_q > self.qubit_cap:
                continue
            layers = math.ceil(num_rotations / fanout)
            est_toff = num_rotations * 380 + fanout * 45
            est_depth = layers * 520 + int(math.log2(fanout)) * 90
            proposals.append(
                DfthcsosBankingProposal(
                    num_rotations=num_rotations,
                    tree_fanout=fanout,
                    active_bank_qubits=bank_q,
                    total_qubits=total_q,
                    estimated_toffolis=est_toff,
                    estimated_depth=est_depth,
                    satisfies_sourced_cap=total_q <= self.qubit_cap,
                )
            )
        proposals.sort(key=lambda p: (p.estimated_depth, p.estimated_toffolis))
        return proposals


# ============================================================================
# 5. QED SPARSE CUBIC HUBO + KOOPMAN QAOA PROPOSER
# ============================================================================


@dataclass(frozen=True)
class HigherOrderSurrogate:
    """Sparse Quadratic + Cubic Higher-Order Unconstrained Binary Optimization (HUBO) surrogate."""

    offset: float
    linear: tuple[float, ...]
    quadratic: tuple[tuple[int, int, float], ...]
    cubic: tuple[tuple[int, int, int, float], ...]

    def __post_init__(self) -> None:
        if not self.linear:
            raise QuboRefusal("a HUBO surrogate needs at least one variable")
        if not np.isfinite(self.offset):
            raise QuboRefusal("HUBO offset must be finite")
        if not np.all(np.isfinite(np.asarray(self.linear, dtype=float))):
            raise QuboRefusal("HUBO linear coefficients must be finite")
        n = len(self.linear)
        seen_pairs: set[tuple[int, int]] = set()
        for i, j, value in self.quadratic:
            if (
                isinstance(i, bool) or not isinstance(i, int)
                or isinstance(j, bool) or not isinstance(j, int)
                or not (0 <= i < j < n) or (i, j) in seen_pairs
            ):
                raise QuboRefusal(f"invalid or duplicate quadratic term {(i, j)}")
            if not np.isfinite(value):
                raise QuboRefusal("HUBO quadratic coefficients must be finite")
            seen_pairs.add((i, j))
        seen_triples: set[tuple[int, int, int]] = set()
        for i, j, k, value in self.cubic:
            if (
                any(isinstance(v, bool) or not isinstance(v, int) for v in (i, j, k))
                or not (0 <= i < j < k < n) or (i, j, k) in seen_triples
            ):
                raise QuboRefusal(f"invalid or duplicate cubic term {(i, j, k)}")
            if not np.isfinite(value):
                raise QuboRefusal("HUBO cubic coefficients must be finite")
            seen_triples.add((i, j, k))

    @property
    def n(self) -> int:
        return len(self.linear)

    def energy(self, bits: Sequence[int]) -> float:
        if len(bits) != self.n:
            raise QuboRefusal(f"expected {self.n} bits, got {len(bits)}")
        if any(
            not isinstance(bit, (int, np.integer, bool, np.bool_)) or int(bit) not in (0, 1)
            for bit in bits
        ):
            raise QuboRefusal("HUBO bit assignments must contain only 0 or 1")
        total = self.offset
        for idx, b in enumerate(bits):
            if b:
                total += self.linear[idx]
        for i, j, val in self.quadratic:
            if bits[i] and bits[j]:
                total += val
        for i, j, k, val in self.cubic:
            if bits[i] and bits[j] and bits[k]:
                total += val
        return float(total)

    def energies(self) -> np.ndarray:
        if self.n > MAX_QUBITS:
            raise QuboRefusal(f"2**{self.n} outcomes exceeds MAX_QUBITS={MAX_QUBITS}")
        masks = np.arange(2**self.n, dtype=np.int64)
        bits = ((masks[:, None] >> np.arange(self.n)) & 1).astype(float)
        values = np.full(2**self.n, self.offset, dtype=float)
        values += bits @ np.asarray(self.linear, dtype=float)
        for i, j, val in self.quadratic:
            values += val * bits[:, i] * bits[:, j]
        for i, j, k, val in self.cubic:
            values += val * bits[:, i] * bits[:, j] * bits[:, k]
        return values

    def argmin(self) -> tuple[int, float]:
        vals = self.energies()
        idx = int(np.argmin(vals))
        return idx, float(vals[idx])


def build_sparse_hubo_surrogate(
    evaluate: Callable[[Sequence[int]], Fit],
    n: int,
    *,
    screened_top_k: int = 5,
    include_cubic: bool = True,
) -> tuple[HigherOrderSurrogate, int]:
    """Fit a screened sparse quadratic + cubic HUBO surrogate using $1 + n + \\binom{K}{2} + \\binom{K}{3}$ fits.

    For $n = 10, K = 5$: uses $1 + 10 + 10 + 4 = 25$ fits (vs. $56$ fits for dense pairwise QUBO),
    preserving budget for multi-step QAOA candidate evaluation and local refinement while capturing
    3-body colinearity interactions (such as `{x, v, x^3}`).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise QuboRefusal("surrogate requires a positive integer number of bits")
    if (
        isinstance(screened_top_k, bool)
        or not isinstance(screened_top_k, int)
        or screened_top_k < 2
    ):
        raise QuboRefusal("screened_top_k must be an integer of at least 2")
    if not isinstance(include_cubic, bool):
        raise QuboRefusal("include_cubic must be boolean")
    empty_fit = evaluate(())
    empty = empty_fit.objective
    singles = [evaluate((i,)) for i in range(n)]
    linear = tuple(s.objective - empty for s in singles)
    fits_used = 1 + n

    # Screen top-K terms with lowest singleton objective
    k = min(max(2, screened_top_k), n)
    # Preserve singleton-quality rank for screening; sort only for canonical
    # pair/triple enumeration, not for selecting the cubic subset.
    ranked_indices = sorted(
        range(n),
        key=lambda idx: (singles[idx].objective, idx),
    )
    top_ranked = ranked_indices[:k]
    top_indices = sorted(top_ranked)

    pair_objectives: dict[tuple[int, int], float] = {}
    quadratic: list[tuple[int, int, float]] = []
    for i, j in combinations(top_indices, 2):
        p_fit = evaluate((i, j))
        fits_used += 1
        pair_objectives[(i, j)] = p_fit.objective
        q_ij = p_fit.objective - singles[i].objective - singles[j].objective + empty
        quadratic.append((i, j, float(q_ij)))

    cubic: list[tuple[int, int, int, float]] = []
    if include_cubic and len(top_indices) >= 3:
        cubic_top = sorted(top_ranked[: min(4, len(top_ranked))])
        for i, j, m_idx in combinations(cubic_top, 3):
            t_fit = evaluate((i, j, m_idx))
            fits_used += 1
            c_ijk = (
                t_fit.objective
                - pair_objectives[(i, j)]
                - pair_objectives[(i, m_idx)]
                - pair_objectives[(j, m_idx)]
                + singles[i].objective
                + singles[j].objective
                + singles[m_idx].objective
                - empty
            )
            cubic.append((i, j, m_idx, float(c_ijk)))

    return (
        HigherOrderSurrogate(
            offset=float(empty),
            linear=linear,
            quadratic=tuple(quadratic),
            cubic=tuple(cubic),
        ),
        fits_used,
    )


def _pair_exchange_candidate_order(
    surrogate_mask: int,
    top_hubo_masks: Sequence[int],
    qaoa_ordered_masks: Sequence[int],
    candidate_sources: dict[int, set[str]],
) -> list[int]:
    """Prioritise a QAOA-only sample before the V2 four-candidate shortlist.

    The V2 exchange arm spends only four objective fits on initial candidates.
    Appending QAOA samples after the eight HUBO-ranked masks meant those samples
    could never be scored. Keep the surrogate optimum first, reserve the second
    slot for the highest-frequency QAOA-only sample when one exists, then fill
    from the HUBO ranking and remaining measured outcomes. V1 retains its
    historical ordering and is not changed by this helper.
    """
    ranked = [int(surrogate_mask)]
    qaoa_only = [
        int(mask)
        for mask in qaoa_ordered_masks
        if candidate_sources.get(int(mask), set()) == {"qaoa_measurement"}
    ]
    if qaoa_only:
        ranked.append(qaoa_only[0])
    ranked.extend(int(mask) for mask in top_hubo_masks)
    ranked.extend(int(mask) for mask in qaoa_ordered_masks)
    return list(dict.fromkeys(ranked))


def one_for_one_exchange_refinement(
    objective: SupportObjective,
    incumbent: Fit,
) -> tuple[Fit, int, int]:
    """Search the complete one-term replacement neighborhood of one support.

    This move can replace a redundant or aliased feature without passing through
    the worse intermediate support produced by a single deletion. Every
    candidate is evaluated by the same real objective and consumes its normal
    fit budget. The neighborhood is fixed from the original incumbent.
    """
    base = tuple(sorted(incumbent.support))
    base_set = set(base)
    outsiders = [index for index in range(objective.m) if index not in base_set]
    neighborhood_size = len(base) * len(outsiders)
    best = incumbent
    evaluated = 0
    for removed in base:
        for added in outsiders:
            if objective.remaining <= 0:
                return best, evaluated, neighborhood_size
            support = tuple(sorted((base_set - {removed}) | {added}))
            candidate = objective.evaluate(support)
            evaluated += 1
            if candidate.objective < best.objective - 1e-12:
                best = candidate
    return best, evaluated, neighborhood_size




def conditional_residual_candidates(
    objective: SupportObjective,
    incumbent: Fit,
    *,
    limit: int = 12,
) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """Rank add/swap supports by exact partial residual reduction.

    For each incumbent term set (and each one-term deletion), residualise every
    omitted feature against the remaining incumbent columns. The Frisch-Waugh-
    Lovell identity gives the exact least-squares reduction from adding that
    feature without fitting every expanded support. The final shortlisted
    supports are still evaluated by the real objective before they can replace
    the incumbent.

    This screening is development-only: SupportObjective contains no holdout or
    planted-truth fields. Its matrix work is measured separately from distinct
    objective-fit calls, so it is not misrepresented as free compute.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    base_support = tuple(sorted(int(index) for index in incumbent.support))
    if len(set(base_support)) != len(base_support):
        raise ValueError("incumbent support contains duplicate indices")
    if any(index < 0 or index >= objective.m for index in base_support):
        raise ValueError("incumbent support contains an out-of-range term")

    design = np.asarray(objective.design, dtype=float)
    target = np.asarray(objective.target, dtype=float).reshape(-1)
    n_rows = int(target.size)
    ranked: dict[tuple[int, ...], tuple[float, dict[str, Any]]] = {}
    residualisations = 0
    candidate_probes = 0
    degenerate_columns = 0

    # None gives add-one moves; each integer gives a one-for-one replacement.
    deletion_choices: tuple[int | None, ...] = (None, *base_support)
    for removed in deletion_choices:
        working = (
            base_support
            if removed is None
            else tuple(index for index in base_support if index != removed)
        )
        if working:
            base_matrix = objective.library.select(design, working)
            base_coefficients, *_ = np.linalg.lstsq(base_matrix, target, rcond=None)
            residual = target - base_matrix @ base_coefficients
            base_sse = float(residual @ residual)
        else:
            base_matrix = np.empty((n_rows, 0), dtype=float)
            residual = target.copy()
            base_sse = float(residual @ residual)

        omitted = [index for index in range(objective.m) if index not in working]
        for feature_index in omitted:
            candidate_probes += 1
            feature = design[:, feature_index]
            if working:
                projection, *_ = np.linalg.lstsq(base_matrix, feature, rcond=None)
                orthogonal_feature = feature - base_matrix @ projection
                residualisations += 1
            else:
                orthogonal_feature = feature

            denominator = float(orthogonal_feature @ orthogonal_feature)
            scale = max(float(feature @ feature), 1.0)
            if not np.isfinite(denominator) or denominator <= np.finfo(float).eps * scale:
                degenerate_columns += 1
                continue
            covariance = float(orthogonal_feature @ residual)
            reduction = covariance * covariance / denominator
            candidate_sse = max(0.0, base_sse - reduction)
            support = tuple(sorted((*working, feature_index)))
            predicted_objective = (
                candidate_sse / n_rows + objective.penalty * len(support)
            )
            improvement = float(incumbent.objective - predicted_objective)
            if not np.isfinite(predicted_objective) or improvement <= 1e-12:
                continue

            detail = {
                "support": list(support),
                "added_term": objective.library.names[feature_index],
                "removed_term": None if removed is None else objective.library.names[removed],
                "predicted_objective": float(predicted_objective),
                "predicted_improvement": improvement,
                "partial_rss_reduction": float(reduction),
                "conditional_column_norm_squared": denominator,
            }
            previous = ranked.get(support)
            if previous is None or predicted_objective < previous[0]:
                ranked[support] = (float(predicted_objective), detail)

    ordered = sorted(
        ranked.items(),
        key=lambda item: (item[1][0], len(item[0]), item[0]),
    )[:limit]
    return (
        [support for support, _value in ordered],
        {
            "base_support": [objective.library.names[index] for index in base_support],
            "candidate_probes": int(candidate_probes),
            "residualisation_solves": int(residualisations),
            "degenerate_columns": int(degenerate_columns),
            "candidate_supports_ranked": int(len(ranked)),
            "objective_fit_calls": 0,
            "shortlist": [value[1] for _support, value in ordered],
            "method": "Frisch-Waugh-Lovell conditional partial residual screening",
            "uses_development_rows_only": True,
        },
    )


class MMLMQEDProposer:
    """Quantum-assisted equation discovery proposer using Sparse HUBO + Koopman QAOA + 1-bit refinement."""

    def __init__(
        self,
        screened_top_k: int = 5,
        depth: int = 2,
        shots: int = 512,
        *,
        pair_exchange: bool = False,
        conditional_residual_screen: bool = False,
        conditional_candidate_limit: int = 12,
    ) -> None:
        for name, value in (
            ("screened_top_k", screened_top_k),
            ("depth", depth),
            ("shots", shots),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if screened_top_k < 2:
            raise ValueError("screened_top_k must be at least 2")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if shots < 1:
            raise ValueError("shots must be at least 1")
        self.screened_top_k = screened_top_k
        self.depth = depth
        if not isinstance(pair_exchange, bool):
            raise ValueError("pair_exchange must be boolean")
        if not isinstance(conditional_residual_screen, bool):
            raise ValueError("conditional_residual_screen must be boolean")
        if (
            isinstance(conditional_candidate_limit, bool)
            or not isinstance(conditional_candidate_limit, int)
            or conditional_candidate_limit < 1
        ):
            raise ValueError("conditional_candidate_limit must be a positive integer")
        self.shots = shots
        self.pair_exchange = pair_exchange
        self.conditional_residual_screen = conditional_residual_screen
        self.conditional_candidate_limit = conditional_candidate_limit
        self.koopman = KoopmanOperatorEngine(state_dim=max(4, 2 * depth))

    def run_on_objective(
        self,
        objective: SupportObjective,
        rng: np.random.Generator,
    ) -> dict:
        m = objective.m
        k = min(max(2, self.screened_top_k), m)
        c_k = min(4, k)
        needed = 1 + m + (k * (k - 1) // 2) + (c_k * (c_k - 1) * (c_k - 2) // 6)
        if objective.remaining < needed:
            raise ArmAbstained(
                f"sparse HUBO surrogate needs {needed} fits, but budget has {objective.remaining}"
            )

        before_total = objective.evaluations
        hubo, _surr_calls = build_sparse_hubo_surrogate(
            objective.evaluate,
            m,
            screened_top_k=self.screened_top_k,
            include_cubic=True,
        )
        paid = objective.evaluations - before_total

        raw_energies = hubo.energies()
        costs = normalised(raw_energies)

        # Koopman-assisted angle optimization over QAOA statevector
        best_angles = np.array([0.48, 0.36] * self.depth, dtype=np.float64)
        traj: list[np.ndarray] = []

        def _qaoa_exp(angles_vec: np.ndarray) -> tuple[float, np.ndarray]:
            state = np.full(costs.size, 1.0 / np.sqrt(costs.size), dtype=complex)
            for layer in range(self.depth):
                gamma = float(angles_vec[2 * layer])
                beta = float(angles_vec[2 * layer + 1])
                state = state * np.exp(-1j * gamma * costs)
                state = _apply_mixer(state, beta, m)
            probs = np.abs(state) ** 2
            return float(np.sum(probs * costs)), probs

        best_val, best_probs = _qaoa_exp(best_angles)
        step = 0.45
        for _round in range(10):
            improved = False
            for idx in range(best_angles.size):
                for delta in (step, -step):
                    trial = best_angles.copy()
                    trial[idx] += delta
                    val, probs = _qaoa_exp(trial)
                    if val < best_val - 1e-12:
                        best_angles, best_val, best_probs, improved = trial, val, probs, True
                        pad = np.zeros(self.koopman.state_dim, dtype=np.float64)
                        pad[: best_angles.size] = best_angles
                        traj.append(pad)
            if not improved:
                step *= 0.5

        koopman_warm_start_accepted = False
        if len(traj) >= 3:
            self.koopman.fit_trajectories([np.stack(traj, axis=0)])
            pred_pad = self.koopman.predict_next_state(traj[-1])
            koop_angles = pred_pad[: best_angles.size]
            k_val, k_probs = _qaoa_exp(koop_angles)
            if k_val < best_val:
                best_angles, best_val, best_probs = koop_angles, k_val, k_probs
                koopman_warm_start_accepted = True

        best_probs = best_probs / float(np.sum(best_probs))
        draws = rng.choice(raw_energies.size, size=self.shots, p=best_probs)
        counts: dict[int, int] = {}
        for d in draws:
            counts[int(d)] = counts.get(int(d), 0) + 1
        ordered = sorted(counts, key=lambda mask: (-counts[mask], -best_probs[mask], mask))
        surrogate_mask, surrogate_min = hubo.argmin()

        # Preserve source attribution for each candidate. The selected equation
        # is a hybrid-search result unless the source audit proves it came from
        # a particular QAOA sample; never infer QAOA contribution from the arm name.
        top_hubo_masks = [int(x) for x in np.argsort(raw_energies)[:8]]
        candidate_sources: dict[int, set[str]] = {}

        def add_candidates(source: str, masks: Sequence[int]) -> None:
            for candidate_mask in masks:
                candidate_sources.setdefault(int(candidate_mask), set()).add(source)

        add_candidates("hubo_surrogate_argmin", [surrogate_mask])
        add_candidates("top_hubo_energy", top_hubo_masks)
        add_candidates("qaoa_measurement", ordered)
        if self.pair_exchange:
            candidate_masks = _pair_exchange_candidate_order(
                surrogate_mask,
                top_hubo_masks,
                ordered,
                candidate_sources,
            )
        else:
            # Preserve the frozen V1 candidate order for QED-002 reproducibility.
            candidate_masks = list(candidate_sources)

        answer: Fit | None = None
        answer_mask: int | None = None
        answer_candidate_sources: list[str] = []
        answer_parent_sources: list[str] = []
        local_refinement_steps = 0
        offered = 0
        scored_masks: list[int] = []
        candidate_limit = 4 if self.pair_exchange else 12
        for mask in candidate_masks[:candidate_limit]:
            if objective.remaining <= 0:
                break
            sup = mask_to_support(mask, m)
            fit = objective.evaluate(sup)
            offered += 1
            scored_masks.append(mask)
            if answer is None or fit.objective < answer.objective:
                answer = fit
                answer_mask = mask
                answer_candidate_sources = sorted(candidate_sources[mask])

        exchange_neighbors_evaluated = 0
        exchange_neighborhood_size = 0
        if self.pair_exchange and answer is not None and objective.remaining > 0:
            previous_answer = answer
            answer, exchange_neighbors_evaluated, exchange_neighborhood_size = (
                one_for_one_exchange_refinement(objective, answer)
            )
            if answer.support != previous_answer.support:
                answer_parent_sources = list(answer_candidate_sources)
                answer_candidate_sources = ["one_for_one_exchange_refinement"]
                answer_mask = sum(1 << int(index) for index in answer.support)

        conditional_screen_detail: dict[str, Any] = {
            "enabled": self.conditional_residual_screen,
            "objective_fit_calls": 0,
            "objective_fits_scored": 0,
        }
        conditional_screen_candidates_scored = 0
        if (
            self.conditional_residual_screen
            and answer is not None
            and objective.remaining > 8
        ):
            # Reserve at least eight real-objective fits for the existing
            # one-bit neighbourhood search. Conditional matrix work is accounted
            # separately and every candidate still pays an objective fit.
            screen_limit = min(
                self.conditional_candidate_limit,
                max(0, objective.remaining - 8),
            )
            candidate_supports, conditional_screen_detail = conditional_residual_candidates(
                objective,
                answer,
                limit=screen_limit,
            )
            conditional_screen_detail["enabled"] = True
            conditional_screen_detail["objective_fit_calls"] = 0
            conditional_screen_detail["objective_fits_scored"] = 0
            conditional_screen_detail["candidate_objective_fit_limit"] = int(screen_limit)
            for support in candidate_supports:
                if objective.remaining <= 8:
                    break
                candidate = objective.evaluate(support)
                conditional_screen_candidates_scored += 1
                offered += 1
                conditional_screen_detail["objective_fits_scored"] += 1
                if candidate.objective < answer.objective - 1e-12:
                    answer_parent_sources = list(answer_candidate_sources)
                    answer_candidate_sources = ["conditional_residual_screen"]
                    answer = candidate
                    answer_mask = sum(1 << int(index) for index in candidate.support)

        # Single-bit local refinement runs after V2 exchange and V3 conditional screening.
        if answer is not None and objective.remaining > 0:
            improved_local = True
            while improved_local and objective.remaining > 0:
                improved_local = False
                current_sup = set(answer.support)
                for bit in range(m):
                    if objective.remaining <= 0:
                        break
                    trial_sup = tuple(sorted(current_sup ^ {bit}))
                    fit = objective.evaluate(trial_sup)
                    offered += 1
                    if fit.objective < answer.objective - 1e-12:
                        answer = fit
                        answer_parent_sources = (
                            answer_candidate_sources
                            if not answer_parent_sources
                            else answer_parent_sources
                        )
                        answer_candidate_sources = ["one_bit_local_refinement"]
                        answer_mask = sum(1 << int(index) for index in fit.support)
                        local_refinement_steps += 1
                        improved_local = True
                        break

        if answer is None:
            raise ArmAbstained("budget exhausted before any HUBO-QAOA candidate could be scored")

        qaoa_scored = [
            mask for mask in scored_masks if "qaoa_measurement" in candidate_sources[mask]
        ]
        qaoa_only_scored = [
            mask for mask in qaoa_scored if candidate_sources[mask] == {"qaoa_measurement"}
        ]
        source_counts = {
            source: sum(source in sources for sources in candidate_sources.values())
            for source in ("hubo_surrogate_argmin", "top_hubo_energy", "qaoa_measurement")
        }

        return {
            "answer": answer,
            "surrogate_type": "sparse_cubic_hubo",
            "surrogate_fits": paid,
            "surrogate_minimum": float(surrogate_min),
            "surrogate_optimum_support": [
                objective.library.names[i] for i in mask_to_support(surrogate_mask, m)
            ],
            "depth": self.depth,
            "shots": self.shots,
            "angles": [float(a) for a in best_angles],
            "candidates_offered": offered,
            "candidate_source_counts": source_counts,
            "candidate_shortlist_sources": [
                {"mask": int(mask), "sources": sorted(candidate_sources[mask])}
                for mask in candidate_masks[:candidate_limit]
            ],
            "qaoa_exclusive_candidates_available": sum(
                1
                for mask in ordered
                if candidate_sources.get(int(mask), set()) == {"qaoa_measurement"}
            ),
            "qaoa_unique_candidates_scored": len(qaoa_scored),
            "qaoa_exclusive_candidates_scored": len(qaoa_only_scored),
            "qaoa_candidates_sampled": len(ordered),
            "selected_candidate_mask": answer_mask,
            "selected_candidate_sources": answer_candidate_sources,
            "selected_candidate_parent_sources": answer_parent_sources,
            "local_refinement_steps": local_refinement_steps,
            "conditional_residual_screen": conditional_screen_detail,
            "conditional_screen_candidates_scored": conditional_screen_candidates_scored,
            "pair_exchange_enabled": self.pair_exchange,
            "exchange_neighbors_evaluated": exchange_neighbors_evaluated,
            "exchange_neighborhood_size": exchange_neighborhood_size,
            "koopman_angle_warm_start_accepted": koopman_warm_start_accepted,
        }

    def run_task(self, task: object, *, seed: int = 0) -> ArmResult:
        """Execute `MMLMQEDProposer` on a QED `DiscoveryTask` using only `task.objective()`."""
        objective: SupportObjective = task.objective()  # type: ignore[attr-defined]
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        status = SEARCHED
        reason = ""
        detail: dict = {}
        declared: Fit | None = None
        try:
            detail = self.run_on_objective(objective, rng)
            declared = detail.pop("answer", None)
        except ArmAbstained as exc:
            status, reason = ABSTAINED, str(exc)
        except (BudgetExhausted, QuboRefusal) as exc:
            # Partial surrogate fits are not themselves a declared proposal.
            # Returning objective.best here would credit a candidate the search
            # never selected, recreating the QED-001 false-positive defect.
            status, reason = ABSTAINED, f"search could not complete: {exc}"
        elapsed = time.perf_counter() - t0
        best = declared if (status == SEARCHED and declared is not None) else None
        return ArmResult(
            arm="mmlm_hubo_qaoa",
            status=status,
            reason=reason,
            best=best,
            evaluations=objective.evaluations,
            budget=objective.budget,
            seconds=elapsed,
            detail=detail,
        )




class MMLMQEDProposerV2(MMLMQEDProposer):
    """QED proposer V2: sparse HUBO/QAOA plus bounded one-for-one exchanges.

    V1 is preserved with pair_exchange=False. V2 shortens the initial candidate
    shortlist to reserve objective-fit budget for support replacement moves.
    It is a new experimental configuration and requires its own frozen
    multi-system evaluation.
    """

    def __init__(
        self,
        screened_top_k: int = 5,
        depth: int = 2,
        shots: int = 512,
    ) -> None:
        super().__init__(
            screened_top_k=screened_top_k,
            depth=depth,
            shots=shots,
            pair_exchange=True,
        )


class MMLMQEDProposerV3(MMLMQEDProposer):
    """QED proposer V3: QAOA/HUBO, exchange moves and conditional residual screening.

    The new residual screen evaluates features conditional on the incumbent law,
    so terms with weak singleton scores but strong partial residual contribution
    can enter the shortlist. V1 and V2 retain their original configurations.
    """

    def __init__(
        self,
        screened_top_k: int = 5,
        depth: int = 2,
        shots: int = 512,
        conditional_candidate_limit: int = 12,
    ) -> None:
        super().__init__(
            screened_top_k=screened_top_k,
            depth=depth,
            shots=shots,
            pair_exchange=True,
            conditional_residual_screen=True,
            conditional_candidate_limit=conditional_candidate_limit,
        )


# ============================================================================
# DIRECTION 1: ZX-CALCULUS CLIFFORD+T SYNTHESIS & T-COUNT MINIMIZATION
# ============================================================================

_PHASE_EIGHTHS_TO_GATES: dict[int, tuple[str, ...]] = {
    0: (),
    1: ("t",),
    2: ("s",),
    3: ("s", "t"),
    4: ("z",),
    5: ("z", "t"),
    6: ("sdg",),
    7: ("tdg",),
}

_GATE_TO_PHASE_EIGHTHS: dict[str, int] = {
    "t": 1,
    "s": 2,
    "z": 4,
    "sdg": 6,
    "tdg": 7,
}


@dataclass
class ZXSpider:
    """A node in a ZX diagram: Z spider (green), X spider (red), or boundary."""

    spider_id: int
    kind: str  # "Z", "X", "boundary"
    phase_eighths: int = 0
    qubit: int = 0


class ZXDiagram:
    """A ZX-like graph projection of a source Clifford+T circuit.

    This implementation is currently a source-preserving projection, not a
    general ZX graph extractor. from_circuit stores the original circuit and a
    structural graph snapshot. to_circuit only lowers that exact, unchanged
    graph when every source operation is represented. Edited or incomplete
    graphs fail closed instead of silently becoming an identity circuit.
    """

    def __init__(self, num_qubits: int) -> None:
        if isinstance(num_qubits, bool) or not isinstance(num_qubits, int) or num_qubits < 1:
            raise ValueError("num_qubits must be a positive integer")
        self.num_qubits = num_qubits
        self.nodes: dict[int, ZXSpider] = {}
        self.adj: dict[int, dict[int, str]] = defaultdict(dict)
        self._next_id = 0
        self._source_circuit: Circuit | None = None
        self._source_supported = False
        self._source_snapshot: tuple[Any, ...] | None = None

    def _snapshot(self) -> tuple[Any, ...]:
        """Canonical immutable view of the graph; detects any graph mutation."""
        nodes = tuple(
            sorted(
                (
                    int(spider_id),
                    spider.kind,
                    int(spider.phase_eighths) % 8,
                    int(spider.qubit),
                )
                for spider_id, spider in self.nodes.items()
            )
        )
        edges = tuple(
            sorted(
                (int(u), int(v), str(edge_kind))
                for u, neighbours in self.adj.items()
                for v, edge_kind in neighbours.items()
                if int(u) < int(v)
            )
        )
        return (int(self.num_qubits), nodes, edges)

    def add_spider(self, kind: str, phase_eighths: int = 0, qubit: int = 0) -> int:
        sid = self._next_id
        self._next_id += 1
        self.nodes[sid] = ZXSpider(
            spider_id=sid,
            kind=kind,
            phase_eighths=phase_eighths % 8,
            qubit=qubit,
        )
        if sid not in self.adj:
            self.adj[sid] = {}
        return sid

    def add_edge(self, u: int, v: int, edge_kind: str = "plain") -> None:
        if u not in self.nodes or v not in self.nodes:
            raise ValueError(f"edge endpoints must exist: {(u, v)}")
        if u == v:
            raise ValueError("self-edges are not supported by this graph representation")
        self.adj[u][v] = edge_kind
        self.adj[v][u] = edge_kind

    def remove_edge(self, u: int, v: int) -> None:
        self.adj[u].pop(v, None)
        self.adj[v].pop(u, None)

    @classmethod
    def from_circuit(cls, circuit: Circuit) -> ZXDiagram:
        """Project supported source gates into the ZX-like graph."""
        circuit.validate()
        diag = cls(circuit.num_qubits)
        diag._source_circuit = circuit
        supported = True
        qubit_wires: list[int] = [
            diag.add_spider("boundary", 0, qubit)
            for qubit in range(circuit.num_qubits)
        ]

        for op in circuit.ops:
            if not isinstance(op, Gate):
                supported = False
                continue
            if op.condition:
                # The graph projection does not encode classical predicates.
                supported = False
            name = op.name.lower()
            if name in _GATE_TO_PHASE_EIGHTHS:
                qubit = op.targets[0]
                spider = diag.add_spider("Z", _GATE_TO_PHASE_EIGHTHS[name], qubit)
                diag.add_edge(qubit_wires[qubit], spider, "plain")
                qubit_wires[qubit] = spider
            elif name == "x":
                qubit = op.targets[0]
                spider = diag.add_spider("X", 4, qubit)
                diag.add_edge(qubit_wires[qubit], spider, "plain")
                qubit_wires[qubit] = spider
            elif name == "h":
                qubit = op.targets[0]
                spider = diag.add_spider("Z", 0, qubit)
                diag.add_edge(qubit_wires[qubit], spider, "hadamard")
                qubit_wires[qubit] = spider
            elif name == "cx":
                control, target = op.targets
                control_spider = diag.add_spider("Z", 0, control)
                target_spider = diag.add_spider("X", 0, target)
                diag.add_edge(qubit_wires[control], control_spider, "plain")
                diag.add_edge(qubit_wires[target], target_spider, "plain")
                diag.add_edge(control_spider, target_spider, "plain")
                qubit_wires[control] = control_spider
                qubit_wires[target] = target_spider
            elif name == "cz":
                first, second = op.targets
                first_spider = diag.add_spider("Z", 0, first)
                second_spider = diag.add_spider("Z", 0, second)
                diag.add_edge(qubit_wires[first], first_spider, "plain")
                diag.add_edge(qubit_wires[second], second_spider, "plain")
                diag.add_edge(first_spider, second_spider, "hadamard")
                qubit_wires[first] = first_spider
                qubit_wires[second] = second_spider
            else:
                supported = False

        diag._source_supported = supported
        diag._source_snapshot = diag._snapshot()
        return diag

    def to_circuit(self) -> Circuit:
        """Lower only an unchanged, fully supported source projection.

        General graph-to-circuit extraction is not implemented. Graph-created,
        modified, or incomplete projections raise NotImplementedError.
        """
        if self._source_circuit is None or self._source_snapshot is None:
            raise NotImplementedError(
                "ZX graph-to-circuit extraction is not implemented for graph-created diagrams"
            )
        if not self._source_supported:
            raise NotImplementedError(
                "source circuit contains operations not represented by this ZX projection"
            )
        if self._snapshot() != self._source_snapshot:
            raise NotImplementedError(
                "modified ZX graphs cannot yet be lowered; refusing lossy circuit extraction"
            )
        return optimize_clifford_plus_t_zx(self._source_circuit)


def mmlm_zx_t_count(circuit: Circuit) -> int:
    """Count non-Clifford T and T^dagger operations in a quantum circuit."""
    return sum(1 for op in circuit.ops if isinstance(op, Gate) and op.name in {"t", "tdg"})


def _zx_can_commute_past(gate_a: Gate, gate_b: Gate) -> bool:
    """Check if gate_a and gate_b commute under Clifford+T and ZX rules."""
    targets_a = set(gate_a.targets)
    targets_b = set(gate_b.targets)
    if not targets_a.intersection(targets_b):
        return True
    # Conditional operations on overlapping quantum supports are only
    # reordered when their classical predicates are identical.
    if gate_a.condition != gate_b.condition:
        return False

    name_a, name_b = gate_a.name.lower(), gate_b.name.lower()
    z_phase_names = {"t", "tdg", "s", "sdg", "z"}

    # Both are Z-phase gates on the same qubit
    if name_a in z_phase_names and name_b in z_phase_names and gate_a.targets == gate_b.targets:
        return True

    # Z-phase gate with CX where the Z-phase gate acts on the CONTROL qubit
    if name_a in z_phase_names and name_b == "cx":
        if gate_a.targets == (gate_b.targets[0],):
            return True
    if name_b in z_phase_names and name_a == "cx":
        if gate_b.targets == (gate_a.targets[0],):
            return True

    # Z-phase gate with CZ where the Z-phase gate acts on either qubit of CZ
    if name_a in z_phase_names and name_b == "cz":
        if gate_a.targets[0] in gate_b.targets:
            return True
    if name_b in z_phase_names and name_a == "cz":
        if gate_b.targets[0] in gate_a.targets:
            return True

    # X gate with CX where X acts on the TARGET qubit
    if name_a == "x" and name_b == "cx":
        if gate_a.targets == (gate_b.targets[1],):
            return True
    if name_b == "x" and name_a == "cx":
        if gate_b.targets == (gate_a.targets[1],):
            return True

    return False


def optimize_clifford_plus_t_zx(circuit: Circuit, max_iterations: int = 12) -> Circuit:
    """Optimize a Clifford+T quantum circuit using ZX spider fusion and commutation normal forms.

    Performs:
    1. Z-phase spider fusion and phase addition modulo 8 ($T + T^\\dagger \\to I$, $T + T \\to S$,
       $T^4 \\to Z$, $T^8 \\to I$).
    2. Commuting Z-phase gates past $CX$ controls and $CZ$ ports to bring phase spiders into contact.
    3. Commuting $X$ gates past $CX$ targets and fusing $X \\cdot X \\to I$.
    4. Two-qubit gate adjacent cancellations ($CX \\cdot CX \\to I$, $CZ \\cdot CZ \\to I$, $SWAP \\cdot SWAP \\to I$).
    5. Single-qubit self-inverse cancellations ($H \\cdot H \\to I$, $Z \\cdot Z \\to I$).

    Strictly preserves exact unitary equivalence.
    """
    circuit.validate()
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError("max_iterations must be a non-negative integer")
    current_ops = list(circuit.ops)
    z_phase_names = {"t", "tdg", "s", "sdg", "z"}

    for _ in range(max_iterations):
        changed = False

        # Step 1: Commutation / bubbling to bring commuting phase gates or 2Q gates adjacent
        ops_len = len(current_ops)
        j = 0
        while j < ops_len:
            op_a = current_ops[j]
            if not isinstance(op_a, Gate):
                j += 1
                continue

            for k in range(j + 1, min(ops_len, j + 24)):
                op_b = current_ops[k]
                if not isinstance(op_b, Gate):
                    break
                same_condition = op_a.condition == op_b.condition
                phase_pair = (
                    op_a.name.lower() in z_phase_names
                    and op_b.name.lower() in z_phase_names
                    and op_a.targets == op_b.targets
                    and same_condition
                )
                two_qubit_pair = (
                    op_a.name.lower() in {"cx", "cz", "swap"}
                    and op_b.name.lower() == op_a.name.lower()
                    and (
                        op_a.targets == op_b.targets
                        or (
                            op_a.name.lower() in {"cz", "swap"}
                            and set(op_a.targets) == set(op_b.targets)
                        )
                    )
                    and same_condition
                )
                self_inverse_pair = (
                    op_a.name.lower() in {"h", "x", "z"}
                    and op_b.name.lower() == op_a.name.lower()
                    and op_a.targets == op_b.targets
                    and same_condition
                )
                if not (phase_pair or two_qubit_pair or self_inverse_pair):
                    continue

                # Move B left only if B commutes with every gate it crosses.
                can_move_b = all(
                    _zx_can_commute_past(current_ops[m], op_b)
                    for m in range(k - 1, j, -1)
                )
                if can_move_b:
                    if k == j + 1:
                        continue
                    commuted = current_ops[k]
                    del current_ops[k]
                    current_ops.insert(j + 1, commuted)
                    changed = True
                    break

                # Otherwise move A right only if A commutes with every
                # intermediate operation. Never use A's commutation as proof
                # that B can cross those operations.
                can_move_a = all(
                    _zx_can_commute_past(op_a, current_ops[m])
                    for m in range(j + 1, k)
                )
                if can_move_a:
                    commuted = current_ops[j]
                    del current_ops[j]
                    current_ops.insert(k - 1, commuted)
                    changed = True
                    break

            j += 1

        # Step 2: Linear pass to fuse adjacent phase spiders & cancel inverses
        new_ops: list[Gate] = []
        i = 0
        ops_len = len(current_ops)
        while i < ops_len:
            op = current_ops[i]
            if not isinstance(op, Gate):
                new_ops.append(op)
                i += 1
                continue

            name = op.name.lower()

            if i + 1 < ops_len and isinstance(current_ops[i + 1], Gate):
                next_op = current_ops[i + 1]
                next_name = next_op.name.lower()

                # Rule 1: Spider fusion of adjacent Z-phase gates on same qubit
                if (
                    name in z_phase_names
                    and next_name in z_phase_names
                    and op.targets == next_op.targets
                    and op.condition == next_op.condition
                ):
                    phase_1 = _GATE_TO_PHASE_EIGHTHS[name]
                    phase_2 = _GATE_TO_PHASE_EIGHTHS[next_name]
                    fused_phase = (phase_1 + phase_2) % 8
                    replacement_names = _PHASE_EIGHTHS_TO_GATES[fused_phase]
                    for r_name in replacement_names:
                        new_ops.append(
                            Gate(r_name, op.targets, condition=op.condition)
                        )
                    i += 2
                    changed = True
                    continue

                # Rule 2: Two-qubit gate cancellation
                if (
                    name in {"cx", "cz", "swap"}
                    and next_name == name
                    and (
                        op.targets == next_op.targets
                        or (name in {"cz", "swap"} and set(op.targets) == set(next_op.targets))
                    )
                    and op.condition == next_op.condition
                ):
                    i += 2
                    changed = True
                    continue

                # Rule 3: Single-qubit self-inverse cancellation
                if (
                    name in {"h", "x", "z"}
                    and next_name == name
                    and op.targets == next_op.targets
                    and op.condition == next_op.condition
                ):
                    i += 2
                    changed = True
                    continue

            new_ops.append(op)
            i += 1

        current_ops = new_ops
        if not changed:
            break

    optimized = Circuit(
        tuple(current_ops),
        circuit.num_qubits,
        circuit.num_bits,
        circuit.ancillas,
        circuit.metadata,
        circuit.schema_version,
    )
    optimized.validate()
    return optimized
