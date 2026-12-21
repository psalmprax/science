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
from itertools import combinations, pairwise
from numbers import Integral
from typing import Any

import numpy as np

from apedp_dyn.qed.arms import ABSTAINED, SEARCHED, ArmAbstained, ArmResult
from apedp_dyn.qed.objective import BudgetExhausted, Fit, SupportObjective
from apedp_dyn.qed.qaoa import MAX_QUBITS, QuboRefusal, _apply_mixer, mask_to_support, normalised
from apedp_dyn.vqc.circuit import Circuit, CircuitValidationError, Gate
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
    "MAX_ZX_SPIDERS",
    "DQIScheduleProposal",
    "DfthcsosBankingProposal",
    "HigherOrderSurrogate",
    "InvSqrtPrecisionProposal",
    "MMLMDQIScheduleOptimizer",
    "MMLMDfthcsosOptimizer",
    "MMLMInvSqrtProposer",
    "MMLMQEDProposer",
    "UnsupportedZXOperation",
    "ZXDiagram",
    "ZXSpider",
    "build_sparse_hubo_surrogate",
    "mmlm_clifford_search",
    "mmlm_resource_score",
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
    return (int(res["two_qubit_gates"]), int(res["operations"]), int(res["depth"]))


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
        return bool(t1 != c2 and t2 != c1)

    # Diagonal gate commutes with CX if they only intersect on the CX control qubit
    if g1.name in diagonal_gates and g2.name == "cx":
        _c2, t2 = g2.targets
        return t2 not in s1
    if g2.name in diagonal_gates and g1.name == "cx":
        _c1, t1 = g1.targets
        return t1 not in s2

    # X commutes with CX if X acts on the target of CX
    if g1.name == "x" and g2.name == "cx":
        return bool(g1.targets[0] == g2.targets[1])
    if g2.name == "x" and g1.name == "cx":
        return bool(g2.targets[0] == g1.targets[1])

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

    @property
    def n(self) -> int:
        return len(self.linear)

    def energy(self, bits: Sequence[int]) -> float:
        if len(bits) != self.n:
            raise QuboRefusal(f"expected {self.n} bits, got {len(bits)}")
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
        out: np.ndarray = values
        return out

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
    if n < 1:
        raise QuboRefusal("surrogate requires at least 1 bit")
    empty_fit = evaluate(())
    empty = empty_fit.objective
    singles = [evaluate((i,)) for i in range(n)]
    linear = tuple(s.objective - empty for s in singles)
    fits_used = 1 + n

    # Screen top-K terms with lowest singleton objective
    k = min(max(2, screened_top_k), n)
    top_indices = sorted(range(n), key=lambda idx: singles[idx].objective)[:k]
    top_indices.sort()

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
        cubic_top = top_indices[: min(4, len(top_indices))]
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


class MMLMQEDProposer:
    """Quantum-assisted equation discovery proposer using Sparse HUBO + Koopman QAOA.

    Scores strictly the bitstrings measured from the QAOA circuit (ordered by
    sampled frequency); classical brute-force HUBO argmin states and classical
    1-bit hill-climbing are never injected into the candidate pool.
    """

    def __init__(
        self,
        screened_top_k: int = 5,
        depth: int = 2,
        shots: int = 512,
    ) -> None:
        if depth < 1:
            raise QuboRefusal(f"depth must be at least 1, got {depth}")
        if shots < 1:
            raise QuboRefusal(f"shots must be at least 1, got {shots}")
        self.screened_top_k = screened_top_k
        self.depth = depth
        self.shots = shots
        self.koopman = KoopmanOperatorEngine(state_dim=max(4, 2 * depth))

    def run_on_objective(
        self,
        objective: SupportObjective,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        m = objective.m
        k = min(max(2, self.screened_top_k), m)
        c_k = min(4, k)
        needed = 1 + m + (k * (k - 1) // 2) + (c_k * (c_k - 1) * (c_k - 2) // 6)
        if objective.remaining < needed:
            raise ArmAbstained(
                f"sparse HUBO surrogate needs {needed} fits, but budget has {objective.remaining}"
            )

        before_total = objective.evaluations
        try:
            hubo, _surr_calls = build_sparse_hubo_surrogate(
                objective.evaluate,
                m,
                screened_top_k=self.screened_top_k,
                include_cubic=True,
            )
        except BudgetExhausted as exc:
            raise ArmAbstained(
                f"sparse HUBO surrogate needs {needed} fits; {exc}"
            ) from exc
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

        if len(traj) >= 3:
            self.koopman.fit_trajectories([np.stack(traj, axis=0)])
            pred_pad = self.koopman.predict_next_state(traj[-1])
            koop_angles = pred_pad[: best_angles.size]
            if np.all(np.isfinite(koop_angles)):
                k_val, k_probs = _qaoa_exp(koop_angles)
                if k_val < best_val:
                    best_angles, best_val, best_probs = koop_angles, k_val, k_probs

        prob_sum = float(np.sum(best_probs))
        if not math.isfinite(prob_sum) or prob_sum <= 0.0:
            raise QuboRefusal("the QAOA state has no valid probability mass")
        best_probs = best_probs / prob_sum
        draws = rng.choice(raw_energies.size, size=self.shots, p=best_probs)
        counts: dict[int, int] = {}
        for d in draws:
            counts[int(d)] = counts.get(int(d), 0) + 1
        ordered = sorted(counts, key=lambda mask: (-counts[mask], -best_probs[mask], mask))
        # Diagnostic only: never prepend brute-force HUBO optima or run classical local search.
        surrogate_mask, surrogate_min = hubo.argmin()

        answer: Fit | None = None
        offered = 0
        for mask in ordered:
            if objective.remaining <= 0:
                break
            sup = mask_to_support(mask, m)
            fit = objective.evaluate(sup)
            offered += 1
            if answer is None or fit.objective < answer.objective:
                answer = fit

        if answer is None:
            raise ArmAbstained("budget exhausted before any HUBO-QAOA candidate could be scored")

        return {
            "answer": answer,
            "surrogate_type": "sparse_cubic_hubo",
            "surrogate_fits": paid,
            "surrogate_minimum": float(surrogate_min),
            "surrogate_optimum_support": [
                objective.library.names[i] for i in mask_to_support(surrogate_mask, m)
            ],
            "probability_of_surrogate_optimum": float(best_probs[surrogate_mask]),
            "depth": self.depth,
            "shots": self.shots,
            "angles": [float(a) for a in best_angles],
            "unique_sampled": len(ordered),
            "candidates_offered": offered,
        }

    def run_task(self, task: object, *, seed: int = 0) -> ArmResult:
        """Execute `MMLMQEDProposer` on a QED `DiscoveryTask` using only `task.objective()`."""
        objective: SupportObjective = task.objective()  # type: ignore[attr-defined]
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        status = SEARCHED
        reason = ""
        detail: dict[str, Any] = {}
        declared: Fit | None = None
        try:
            detail = self.run_on_objective(objective, rng)
            declared = detail.pop("answer", None)
        except ArmAbstained as exc:
            status, reason = ABSTAINED, str(exc)
        except BudgetExhausted as exc:
            status, reason = ABSTAINED, f"stopped when budget ran out: {exc}"
        elapsed = time.perf_counter() - t0
        best = declared if status == SEARCHED else None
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


class UnsupportedZXOperation(ValueError):
    """The circuit or diagram is outside the exact circuit-like ZX tier implemented here."""


#: The most spiders one diagram may hold: two boundaries for each qubit and one or two spiders for
#: each gate. Building, checking and reading a diagram each take time that grows with its spiders,
#: and nothing bounded them: a circuit of ten million gates, or a diagram said to have a billion
#: qubits, held its caller for as long as it liked. A diagram at this limit is built, checked or
#: read in at most 0.4 s each on the machine of the measurement (7 December 2026, the first call
#: of a fresh process); one over it is refused before anything is walked. Decision memory D-16
#: says how to change the number.
MAX_ZX_SPIDERS = 30_000

_SPIDER_KINDS = ("Z", "X", "boundary")


def _is_whole_number(value: object) -> bool:
    """A whole number that is not a boolean: ``2`` and ``numpy.int64(2)``, never ``True`` or ``2.0``."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def _zx_shown(value: object) -> str:
    """How a refusal names a value it was handed: short, and without asking the value to print itself.

    Python refuses to print a whole number of more than 4,300 digits, a name of ten million
    characters makes a message of ten million, and an object's own ``repr`` may raise or take as
    long as it likes. So ``None``, a boolean, a float, a whole number of at most 12 digits and the
    first 40 characters of a text are shown, and anything else is named by its type alone.
    """
    kind = type(value)
    if value is None or kind is bool or kind is float:
        return repr(value)
    if isinstance(value, int) and kind is int:
        return repr(value) if -(10**12) < value < 10**12 else "a whole number of more than 12 digits"
    text = _plain_text(value)
    if text is not None:
        return repr(text[:40]) + (" and more" if len(text) > 40 else "")
    return f"a value of type {kind.__name__[:40]}"


def _plain_text(value: object) -> str | None:
    """The characters of a text as a plain ``str``, or ``None`` for anything that is not a text.

    A text of another type (``numpy.str_``, any subclass of ``str``) is taken, and what is kept is
    a plain copy made by ``str`` itself, so nothing later asks the value how it compares or prints.
    """
    return str.__str__(value) if isinstance(value, str) else None


def _is_sequence(value: object) -> bool:
    """A tuple or a list: the two things a circuit's operations and a gate's fields are held in."""
    return isinstance(value, (tuple, list))


@dataclass
class ZXSpider:
    """A Z/X spider or a circuit boundary in the restricted Clifford+T graph tier."""

    spider_id: int
    kind: str  # "Z", "X", or "boundary"
    phase_eighths: int = 0
    qubit: int = 0


class ZXDiagram:
    """Circuit-like ZX graph for an explicitly supported unitary Clifford+T subset.

    This is not a general ZX simplifier or a complete ZX synthesis engine. The
    representation retains one ordered wire per qubit, explicit input/output
    boundaries, and at most one two-qubit interaction edge per gate spider.
    Extraction accepts only graphs that satisfy that circuit-like structure.

    Supported gates are H, X, Z, S, Sdg, T, Tdg, CX and CZ. Unsupported
    operations, scalar-bearing/general diagrams, measurements, reset, noise,
    parameterised rotations and conditional gates are refused.

    Nothing in a diagram is dropped or rounded on the way to a circuit; what this
    tier cannot read, it refuses. These rules hold that for the whole class and not
    case by case. The first two were added on review (7 December 2026), after 462
    of 3,000 randomly changed diagrams were extracted to a circuit that was not the
    diagram's own linear map; the first was widened and the last two added the same
    day, on the owner's word:

    * A Hadamard edge on a wire is an H gate at that point of the wire, wherever it
      is: before a phase, before an X, before a spider of a CX or a CZ, straight
      from an input to an output, or last before the output. ``from_circuit``
      writes an H gate as such an edge into a zero-phase Z spider, which is the
      same rule. A spider is still read only in the forms ``from_circuit`` writes.
    * A phase is a whole number of eighth-turns. ``add_spider`` refuses any other
      value instead of rounding it, and ``validate`` refuses one written onto a
      spider afterwards.
    * A diagram holds at most ``MAX_ZX_SPIDERS`` spiders, and at most three edges
      at a spider. A circuit or a diagram beyond that is refused before it is
      walked.
    * The state is what ``add_spider`` and ``add_edge`` write, or it is refused:
      ``validate`` holds every field to its type before it compares it, so a
      state written by hand ends in ``UnsupportedZXOperation`` and not in another
      error. A refusal names a value briefly and never prints a long one in full.
      The methods that write (``add_spider``, ``add_edge``, ``remove_edge``)
      check what they are handed; a diagram whose containers were replaced is
      for ``validate`` to refuse.

    ``tests/test_mmlm_zx_refusals.py`` checks the readings against the diagram
    worked out as a tensor network, which shares no code with the extractor.
    """

    _EDGE_KINDS = frozenset({"plain", "hadamard"})
    _SINGLE_QUBIT_GATES = frozenset(_GATE_TO_PHASE_EIGHTHS) | {"h", "x"}

    def __init__(self, num_qubits: int) -> None:
        if not _is_whole_number(num_qubits) or num_qubits < 1:
            raise UnsupportedZXOperation(
                f"num_qubits must be a positive whole number, got {_zx_shown(num_qubits)}"
            )
        if 2 * num_qubits > MAX_ZX_SPIDERS:
            raise UnsupportedZXOperation(
                f"num_qubits is {_zx_shown(num_qubits)}, and two boundaries for each qubit are "
                f"more than the {MAX_ZX_SPIDERS:,} spiders a diagram may hold"
            )
        self.num_qubits = int(num_qubits)
        self.nodes: dict[int, ZXSpider] = {}
        self.adj: dict[int, dict[int, str]] = defaultdict(dict)
        self.inputs: dict[int, int] = {}
        self.outputs: dict[int, int] = {}
        self._next_id = 0

    def add_spider(self, kind: str, phase_eighths: int = 0, qubit: int = 0) -> int:
        kind_text = _plain_text(kind)
        if kind_text is None or kind_text not in _SPIDER_KINDS:
            raise UnsupportedZXOperation(f"unsupported spider kind {_zx_shown(kind)}")
        kind = kind_text
        if not _is_whole_number(qubit) or not 0 <= qubit < self.num_qubits:
            raise UnsupportedZXOperation(
                f"spider qubit must be a whole number from 0 to {self.num_qubits - 1}, "
                f"got {_zx_shown(qubit)}"
            )
        if not _is_whole_number(phase_eighths):
            raise UnsupportedZXOperation(
                f"spider phase must be a whole number of eighth-turns, got {_zx_shown(phase_eighths)}"
            )
        if kind == "boundary" and phase_eighths:
            raise UnsupportedZXOperation("boundary spiders cannot carry a phase")
        if len(self.nodes) >= MAX_ZX_SPIDERS:
            raise UnsupportedZXOperation(f"a diagram may hold at most {MAX_ZX_SPIDERS:,} spiders")
        sid = self._next_id
        if sid in self.nodes:
            # Only a record written by hand can be here already; replacing it would change the
            # diagram without a word.
            raise UnsupportedZXOperation(f"spider id {_zx_shown(sid)} is already in use")
        self._next_id += 1
        self.nodes[sid] = ZXSpider(
            spider_id=sid,
            kind=kind,
            phase_eighths=int(phase_eighths) % 8,
            qubit=qubit,
        )
        self.adj.setdefault(sid, {})
        return sid

    def _refuse_unknown_spiders(self, u: object, v: object) -> None:
        if not _is_whole_number(u) or not _is_whole_number(v) or u not in self.nodes or v not in self.nodes:
            raise UnsupportedZXOperation(
                f"edge references unknown spider: {_zx_shown(u)}, {_zx_shown(v)}"
            )

    def add_edge(self, u: int, v: int, edge_kind: str = "plain") -> None:
        self._refuse_unknown_spiders(u, v)
        if u == v:
            raise UnsupportedZXOperation("self-loop edges are outside the circuit-like ZX tier")
        kind_text = _plain_text(edge_kind)
        if kind_text is None or kind_text not in self._EDGE_KINDS:
            raise UnsupportedZXOperation(f"unsupported edge kind {_zx_shown(edge_kind)}")
        edge_kind = kind_text
        old = self.adj.setdefault(u, {}).get(v)
        if old is not None and not (type(old) is str and old == edge_kind):
            raise UnsupportedZXOperation(
                f"edge ({_zx_shown(u)}, {_zx_shown(v)}) already exists as {_zx_shown(old)}"
            )
        self.adj[u][v] = edge_kind
        self.adj.setdefault(v, {})[u] = edge_kind

    def remove_edge(self, u: int, v: int) -> None:
        """Remove the edge between two spiders of this diagram; no edge there is not an error."""
        self._refuse_unknown_spiders(u, v)
        self.adj.setdefault(u, {}).pop(v, None)
        self.adj.setdefault(v, {}).pop(u, None)

    @classmethod
    def from_circuit(cls, circuit: Circuit) -> ZXDiagram:
        """Translate the supported unconditional unitary gate subset into a ZX graph.

        Unsupported operations are rejected. Nothing is silently dropped. Everything read
        from the circuit here is held to its type first; what is not read here (bits,
        ancillas, metadata) is left to the circuit's own validation.
        """
        if not isinstance(circuit, Circuit):
            raise UnsupportedZXOperation(f"expected a Circuit, got {_zx_shown(circuit)}")
        num_qubits = circuit.num_qubits
        if not _is_whole_number(num_qubits) or num_qubits < 1:
            raise UnsupportedZXOperation(
                f"a ZX circuit must have at least one qubit, got {_zx_shown(num_qubits)}"
            )
        # The operations were read twice, once to check them and once to build, and a one-shot
        # iterator passed the check and then built a diagram with no gates in it: the identity.
        # They are taken from a tuple or a list, and each gate is read once, into `gates`.
        if not _is_sequence(circuit.ops):
            raise UnsupportedZXOperation(
                f"a circuit's operations must be a tuple or a list, got {_zx_shown(circuit.ops)}"
            )
        # Every gate makes at least one spider, so this refuses ten million gates without reading one.
        if 2 * num_qubits + len(circuit.ops) > MAX_ZX_SPIDERS:
            raise UnsupportedZXOperation(
                f"num_qubits is {_zx_shown(num_qubits)} and there are {len(circuit.ops):,} operations: "
                f"more than the {MAX_ZX_SPIDERS:,} spiders a diagram may hold"
            )

        supported = cls._SINGLE_QUBIT_GATES | {"cx", "cz"}
        gates: list[tuple[str, tuple[int, ...]]] = []
        spiders = 2 * num_qubits
        for index, op in enumerate(tuple(circuit.ops)):
            if not isinstance(op, Gate):
                raise UnsupportedZXOperation(
                    f"operation {index} is {type(op).__name__[:40]}; measurements, reset and noise "
                    "are not unitary ZX gates"
                )
            name_text = _plain_text(op.name)
            if name_text is None:
                raise UnsupportedZXOperation(
                    f"operation {index} has a gate name that is not a text: {_zx_shown(op.name)}"
                )
            name = name_text.lower()
            # A condition or a parameter list of another type is not "none": it is refused, not
            # read as absent.
            if not _is_sequence(op.condition) or not _is_sequence(op.params):
                raise UnsupportedZXOperation(
                    f"operation {index}: a gate's condition and parameters must each be a tuple"
                )
            if len(op.condition):
                raise UnsupportedZXOperation(
                    f"conditional gate {_zx_shown(name)} at operation {index}"
                )
            if len(op.params):
                raise UnsupportedZXOperation(
                    f"parameterised gate {_zx_shown(name)} at operation {index} is not in the "
                    "eighth-turn tier"
                )
            if name not in supported:
                raise UnsupportedZXOperation(
                    f"gate {_zx_shown(name)} at operation {index} is unsupported"
                )
            expected_arity = 2 if name in {"cx", "cz"} else 1
            if not _is_sequence(op.targets) or len(op.targets) != expected_arity:
                raise UnsupportedZXOperation(
                    f"gate {name!r} at operation {index} requires {expected_arity} targets"
                )
            targets = tuple(op.targets)
            if len(targets) != expected_arity or any(
                not _is_whole_number(q) or not 0 <= q < num_qubits for q in targets
            ):
                raise UnsupportedZXOperation(f"gate {name!r} at operation {index} has an invalid target")
            if expected_arity == 2 and targets[0] == targets[1]:
                raise UnsupportedZXOperation(f"gate {name!r} cannot target the same qubit twice")
            gates.append((name, tuple(int(q) for q in targets)))
            spiders += expected_arity
        if spiders > MAX_ZX_SPIDERS:
            raise UnsupportedZXOperation(
                f"the circuit needs {spiders:,} spiders, more than the {MAX_ZX_SPIDERS:,} a diagram may hold"
            )

        try:
            circuit.validate()
        except CircuitValidationError:
            raise
        except (TypeError, AttributeError, ValueError) as error:
            # A field this tier does not read (bits, ancillas, metadata) of a type the circuit's
            # own validation cannot compare. It is still a refusal, by name.
            raise UnsupportedZXOperation(
                f"the circuit's own validation could not read it ({type(error).__name__})"
            ) from error
        diag = cls(num_qubits)
        qubit_wires = []
        for qubit in range(diag.num_qubits):
            boundary = diag.add_spider("boundary", 0, qubit)
            diag.inputs[qubit] = boundary
            qubit_wires.append(boundary)

        for name, targets in gates:
            if name in _GATE_TO_PHASE_EIGHTHS:
                qubit = targets[0]
                spider = diag.add_spider("Z", _GATE_TO_PHASE_EIGHTHS[name], qubit)
                diag.add_edge(qubit_wires[qubit], spider, "plain")
                qubit_wires[qubit] = spider
            elif name == "x":
                qubit = targets[0]
                spider = diag.add_spider("X", 4, qubit)
                diag.add_edge(qubit_wires[qubit], spider, "plain")
                qubit_wires[qubit] = spider
            elif name == "h":
                qubit = targets[0]
                spider = diag.add_spider("Z", 0, qubit)
                diag.add_edge(qubit_wires[qubit], spider, "hadamard")
                qubit_wires[qubit] = spider
            elif name == "cx":
                control, target = targets
                control_spider = diag.add_spider("Z", 0, control)
                target_spider = diag.add_spider("X", 0, target)
                diag.add_edge(qubit_wires[control], control_spider, "plain")
                diag.add_edge(qubit_wires[target], target_spider, "plain")
                # Standard CNOT encoding: green control joined to red target by a plain edge.
                diag.add_edge(control_spider, target_spider, "plain")
                qubit_wires[control] = control_spider
                qubit_wires[target] = target_spider
            elif name == "cz":
                first, second = targets
                first_spider = diag.add_spider("Z", 0, first)
                second_spider = diag.add_spider("Z", 0, second)
                diag.add_edge(qubit_wires[first], first_spider, "plain")
                diag.add_edge(qubit_wires[second], second_spider, "plain")
                diag.add_edge(first_spider, second_spider, "hadamard")
                qubit_wires[first] = first_spider
                qubit_wires[second] = second_spider

        for qubit, wire_end in enumerate(qubit_wires):
            output = diag.add_spider("boundary", 0, qubit)
            diag.outputs[qubit] = output
            diag.add_edge(wire_end, output, "plain")

        diag.validate()
        return diag

    def _validate_state(self) -> None:
        """Hold the diagram's state to what ``add_spider`` and ``add_edge`` write, and to its size.

        Each field is held to its type before it is compared, and the sizes are checked before
        anything is walked, so that everything after this reads a state of known types whose
        walk is bounded by ``MAX_ZX_SPIDERS``.
        """
        count = self.num_qubits
        if not _is_whole_number(count) or not 1 <= count <= MAX_ZX_SPIDERS // 2:
            raise UnsupportedZXOperation(
                f"the diagram's number of qubits must be a whole number from 1 to "
                f"{MAX_ZX_SPIDERS // 2:,}, got {_zx_shown(count)}"
            )
        for name, container in (
            ("nodes", self.nodes), ("adj", self.adj), ("inputs", self.inputs), ("outputs", self.outputs),
        ):
            if not isinstance(container, dict):
                raise UnsupportedZXOperation(
                    f"the diagram's {name} must be a dict, got {_zx_shown(container)}"
                )
        if len(self.nodes) > MAX_ZX_SPIDERS:
            raise UnsupportedZXOperation(
                f"the diagram holds {len(self.nodes):,} spiders, more than the "
                f"{MAX_ZX_SPIDERS:,} a diagram may hold"
            )
        if len(self.adj) > len(self.nodes) or any(sid not in self.nodes for sid in self.adj):
            raise UnsupportedZXOperation("the diagram records edges for a spider it does not hold")
        if len(self.inputs) != count or len(self.outputs) != count:
            raise UnsupportedZXOperation("diagram must have exactly one input and output boundary per qubit")
        if not all(_is_whole_number(sid) for sid in (*self.inputs.values(), *self.outputs.values())):
            raise UnsupportedZXOperation("a boundary is named by something that is not a spider id")

        edge_ends = 0
        for sid, spider in self.nodes.items():
            if (
                not _is_whole_number(sid)
                or not isinstance(spider, ZXSpider)
                or not _is_whole_number(spider.spider_id)
                or spider.spider_id != sid
                or type(spider.kind) is not str
                or spider.kind not in _SPIDER_KINDS
            ):
                raise UnsupportedZXOperation(f"invalid spider record at id {_zx_shown(sid)}")
            if not _is_whole_number(spider.qubit) or not _is_whole_number(spider.phase_eighths):
                raise UnsupportedZXOperation(f"invalid phase or qubit on spider {_zx_shown(sid)}")
            if not 0 <= spider.qubit < count or not 0 <= spider.phase_eighths < 8:
                raise UnsupportedZXOperation(f"invalid phase or qubit on spider {_zx_shown(sid)}")
            neighbours = self.adj.get(sid, {})
            if not isinstance(neighbours, dict):
                raise UnsupportedZXOperation(f"invalid edges at spider {_zx_shown(sid)}")
            edge_ends += len(neighbours)
        # A boundary has one edge and any other spider two on its wire and at most one across,
        # so more than three a spider is no circuit-like diagram, whatever the edges are.
        if edge_ends > 3 * len(self.nodes):
            raise UnsupportedZXOperation(
                f"the diagram has {edge_ends:,} edge ends at {len(self.nodes):,} spiders, more "
                "than three at a spider"
            )
        for sid in self.nodes:
            for neighbour, edge_kind in self.adj.get(sid, {}).items():
                if (
                    neighbour not in self.nodes
                    or neighbour == sid
                    or type(edge_kind) is not str
                    or edge_kind not in self._EDGE_KINDS
                ):
                    raise UnsupportedZXOperation(
                        f"invalid edge from spider {_zx_shown(sid)} to {_zx_shown(neighbour)}"
                    )
                back = self.adj.get(neighbour, {}).get(sid)
                if type(back) is not str or back != edge_kind:
                    raise UnsupportedZXOperation(
                        f"edge ({_zx_shown(sid)}, {_zx_shown(neighbour)}) is not symmetric"
                    )

    def validate(self) -> None:
        """Check the diagram's state, boundary completeness and circuit-like wire structure."""
        self._validate_state()
        expected_qubits = set(range(self.num_qubits))
        if set(self.inputs) != expected_qubits or set(self.outputs) != expected_qubits:
            raise UnsupportedZXOperation("diagram must have exactly one input and output boundary per qubit")
        boundary_ids = set(self.inputs.values()) | set(self.outputs.values())
        if len(boundary_ids) != 2 * self.num_qubits:
            raise UnsupportedZXOperation("input and output boundaries must be distinct")
        for qubit in range(self.num_qubits):
            for boundary_id in (self.inputs[qubit], self.outputs[qubit]):
                boundary = self.nodes.get(boundary_id)
                if boundary is None or boundary.kind != "boundary" or boundary.qubit != qubit:
                    raise UnsupportedZXOperation(f"invalid boundary for qubit {qubit}")
                if boundary.phase_eighths != 0:
                    raise UnsupportedZXOperation("boundary spiders cannot carry a phase")

        def edges_of(sid: int) -> dict[int, str]:
            return self.adj.get(sid, {})

        seen: set[int] = set()
        for qubit in range(self.num_qubits):
            input_id, output_id = self.inputs[qubit], self.outputs[qubit]
            path = [input_id]
            on_path = {input_id}
            while path[-1] != output_id:
                current = path[-1]
                same_wire = [
                    neighbour for neighbour in edges_of(current)
                    if self.nodes[neighbour].qubit == qubit and neighbour != (path[-2] if len(path) > 1 else None)
                ]
                if len(same_wire) != 1:
                    raise UnsupportedZXOperation(
                        f"qubit {qubit} wire at spider {_zx_shown(current)} has {len(same_wire)} "
                        "forward neighbours"
                    )
                following = same_wire[0]
                if following in on_path:
                    raise UnsupportedZXOperation(f"cycle detected on qubit {qubit} wire")
                path.append(following)
                on_path.add(following)
                if len(path) > len(self.nodes) + 1:
                    raise UnsupportedZXOperation(f"wire traversal exceeded graph size on qubit {qubit}")

            if len(edges_of(input_id)) != 1 or len(edges_of(output_id)) != 1:
                raise UnsupportedZXOperation(f"qubit {qubit} boundary must have exactly one wire edge")
            if path[0] in seen:
                raise UnsupportedZXOperation("a boundary or spider is shared by multiple wire paths")
            seen.update(path)
            for position in range(1, len(path) - 1):
                sid = path[position]
                spider = self.nodes[sid]
                same_wire_neighbours = [
                    neighbour for neighbour in edges_of(sid)
                    if self.nodes[neighbour].qubit == qubit
                ]
                expected = {path[position - 1], path[position + 1]}
                if spider.kind == "boundary" or set(same_wire_neighbours) != expected:
                    raise UnsupportedZXOperation(
                        f"spider {_zx_shown(sid)} does not have exactly two neighbours on qubit {qubit}"
                    )
                cross = [
                    neighbour for neighbour in edges_of(sid)
                    if self.nodes[neighbour].qubit != qubit
                ]
                if len(cross) > 1:
                    raise UnsupportedZXOperation(
                        f"spider {_zx_shown(sid)} has more than one cross-wire edge"
                    )

        if len(seen) != len(self.nodes):
            extras = [sid for sid in self.nodes if sid not in seen]
            shown = ", ".join(_zx_shown(sid) for sid in extras[:3])
            raise UnsupportedZXOperation(
                f"diagram contains {len(extras):,} spiders outside all input-output wires, "
                f"among them {shown}"
            )

    def extract_circuit(self) -> Circuit:
        """Extract a circuit by traversing each input-to-output wire and its cross edges.

        The extractor is intentionally limited to circuit-like diagrams. It refuses
        graph states, arbitrary ZX rewrites, loops, unsupported spider degrees,
        scalar-bearing graphs and ambiguous two-qubit patterns.
        """
        self.validate()
        # An event is one thing read off the diagram: ("edge", u, v) the H of a Hadamard wire
        # edge from u to v, ("spider", s, s) the gates of a spider alone on its wire, and
        # ("pair", a, b) the two-qubit gate of two spiders joined across wires.
        event_gates: dict[tuple[str, int, int], tuple[Gate, ...]] = {}
        event_rank: dict[tuple[str, int, int], int] = {}
        wire_events: dict[int, list[tuple[str, int, int]]] = {
            qubit: [] for qubit in range(self.num_qubits)
        }
        cross_edges: dict[int, tuple[int, str]] = {}

        def add_event(event: tuple[str, int, int], gates: tuple[Gate, ...], qubit: int) -> None:
            if event not in event_rank:
                event_rank[event] = len(event_rank)
                event_gates[event] = gates
            elif event_gates[event] != gates and gates:
                raise UnsupportedZXOperation("inconsistent extraction event")
            wire_events[qubit].append(event)

        for qubit in range(self.num_qubits):
            path = [self.inputs[qubit]]
            while path[-1] != self.outputs[qubit]:
                current = path[-1]
                previous = path[-2] if len(path) > 1 else None
                following = [
                    neighbour for neighbour in self.adj[current]
                    if self.nodes[neighbour].qubit == qubit and neighbour != previous
                ]
                if len(following) != 1:
                    raise UnsupportedZXOperation(f"cannot extract a unique next spider on qubit {qubit}")
                path.append(following[0])

            for position in range(1, len(path)):
                before, sid = path[position - 1], path[position]
                spider = self.nodes[sid]
                # One rule for every wire edge, the last one into the output included: a Hadamard
                # edge is an H gate at this point of the wire. It comes after everything read so
                # far on this wire and before whatever the spider it enters is read as.
                if self.adj[before][sid] == "hadamard":
                    add_event(("edge", before, sid), (Gate("h", (qubit,)),), qubit)
                if position == len(path) - 1:
                    break  # the output boundary: its edge has been read, it emits nothing itself
                cross = [
                    neighbour for neighbour in self.adj[sid]
                    if self.nodes[neighbour].qubit != qubit
                ]
                if cross:
                    if len(cross) != 1:
                        raise UnsupportedZXOperation(
                            f"spider {_zx_shown(sid)} has {len(cross)} cross-wire edges; expected 1"
                        )
                    partner = cross[0]
                    cross_edges[sid] = (partner, self.adj[sid][partner])
                    add_event(("pair", min(sid, partner), max(sid, partner)), (), qubit)
                    continue

                gates: tuple[Gate, ...]
                if spider.kind == "Z":
                    gates = tuple(
                        Gate(name, (qubit,)) for name in _PHASE_EIGHTHS_TO_GATES[spider.phase_eighths]
                    )
                elif spider.kind == "X":
                    if spider.phase_eighths != 4:
                        raise UnsupportedZXOperation(
                            f"X spider {_zx_shown(sid)} is not the supported Pauli-X generator"
                        )
                    gates = (Gate("x", (qubit,)),)
                else:
                    raise UnsupportedZXOperation(
                        f"unexpected boundary spider {_zx_shown(sid)} inside a wire"
                    )
                if gates:
                    add_event(("spider", sid, sid), gates, qubit)

        for sid, (partner, edge_kind) in cross_edges.items():
            if partner not in cross_edges or cross_edges[partner] != (sid, edge_kind):
                raise UnsupportedZXOperation(
                    f"cross edge from spider {_zx_shown(sid)} is not a reciprocal gate pair"
                )
            if sid > partner:
                continue
            left, right = self.nodes[sid], self.nodes[partner]
            if left.phase_eighths or right.phase_eighths:
                raise UnsupportedZXOperation("two-qubit interaction spiders must have zero phase")
            if edge_kind == "plain" and {left.kind, right.kind} == {"Z", "X"}:
                control = left if left.kind == "Z" else right
                target = left if left.kind == "X" else right
                gates = (Gate("cx", (control.qubit, target.qubit)),)
            elif edge_kind == "hadamard" and left.kind == right.kind == "Z":
                gates = (Gate("cz", (left.qubit, right.qubit)),)
            else:
                raise UnsupportedZXOperation(
                    f"unsupported two-qubit spider pair ({left.kind}, {right.kind}) "
                    f"joined by {edge_kind!r}"
                )
            event_gates[("pair", sid, partner)] = gates

        dependencies: dict[tuple[str, int, int], set[tuple[str, int, int]]] = {
            event: set() for event in event_gates
        }
        indegree = dict.fromkeys(event_gates, 0)
        for sequence in wire_events.values():
            for earlier, later in pairwise(sequence):
                if earlier == later or later in dependencies[earlier]:
                    continue
                dependencies[earlier].add(later)
                indegree[later] += 1

        import heapq

        ready = [
            (event_rank[event], event)
            for event, degree in indegree.items()
            if degree == 0
        ]
        heapq.heapify(ready)
        ordered_events: list[tuple[str, int, int]] = []
        while ready:
            _rank, event = heapq.heappop(ready)
            ordered_events.append(event)
            for successor in dependencies[event]:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    heapq.heappush(ready, (event_rank[successor], successor))
        if len(ordered_events) != len(event_gates):
            raise UnsupportedZXOperation("wire ordering is cyclic; the graph is not a circuit-like DAG")

        operations = tuple(
            gate
            for event in ordered_events
            for gate in event_gates[event]
        )
        circuit = Circuit(operations, self.num_qubits)
        circuit.validate()
        return circuit

    def to_circuit(self) -> Circuit:
        """Extract the exact wire-traversal circuit; never optimises or substitutes identity."""
        return self.extract_circuit()


def mmlm_zx_t_count(circuit: Circuit) -> int:
    """Count non-Clifford T and T^dagger operations in a quantum circuit."""
    return sum(1 for op in circuit.ops if isinstance(op, Gate) and op.name in {"t", "tdg"})


def _zx_can_commute_past(gate_a: Gate, gate_b: Gate) -> bool:
    """Check a small set of unconditional gate-sequence commutations."""
    if gate_a.condition or gate_b.condition:
        return False
    targets_a = set(gate_a.targets)
    targets_b = set(gate_b.targets)
    if not targets_a.intersection(targets_b):
        return True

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
    """Apply the legacy local gate-sequence rules (not graph-based ZX reduction).

    The rules fuse eighth-turn Z phases, cancel selected adjacent involutions and
    bubble only across a small hand-written set of unconditional commutations.
    Conditional gates are refused because their predicates are not part of these
    rewrite rules. This remains a local baseline, not a general ZX rewrite system.
    """
    if any(isinstance(op, Gate) and op.condition for op in circuit.ops):
        raise UnsupportedZXOperation("the local Clifford+T optimiser does not support conditional gates")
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

                can_commute_b = True
                for m in range(k - 1, j, -1):
                    if not _zx_can_commute_past(current_ops[m], op_b):
                        can_commute_b = False
                        break

                if not can_commute_b:
                    can_commute_a = True
                    for m in range(j + 1, k):
                        if not _zx_can_commute_past(op_a, current_ops[m]):
                            can_commute_a = False
                            break
                    if not can_commute_a:
                        continue

                # Case A: Two Z-phase gates on the same target qubit
                if (
                    op_a.name.lower() in z_phase_names
                    and op_b.name.lower() in z_phase_names
                    and op_a.targets == op_b.targets
                ):
                    commuted = current_ops[k]
                    del current_ops[k]
                    current_ops.insert(j + 1, commuted)
                    changed = True
                    break

                # Case B: Identical 2-qubit gates (CX, CZ, SWAP)
                if (
                    op_a.name.lower() in {"cx", "cz", "swap"}
                    and op_b.name.lower() == op_a.name.lower()
                    and (
                        op_a.targets == op_b.targets
                        or (op_a.name.lower() in {"cz", "swap"} and set(op_a.targets) == set(op_b.targets))
                    )
                ):
                    commuted = current_ops[k]
                    del current_ops[k]
                    current_ops.insert(j + 1, commuted)
                    changed = True
                    break

                # Case C: Adjacent self-inverses (H, X, Z)
                if (
                    op_a.name.lower() in {"h", "x", "z"}
                    and op_b.name.lower() == op_a.name.lower()
                    and op_a.targets == op_b.targets
                ):
                    commuted = current_ops[k]
                    del current_ops[k]
                    current_ops.insert(j + 1, commuted)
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
                ):
                    phase_1 = _GATE_TO_PHASE_EIGHTHS[name]
                    phase_2 = _GATE_TO_PHASE_EIGHTHS[next_name]
                    fused_phase = (phase_1 + phase_2) % 8
                    replacement_names = _PHASE_EIGHTHS_TO_GATES[fused_phase]
                    for r_name in replacement_names:
                        new_ops.append(Gate(r_name, op.targets))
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
                ):
                    i += 2
                    changed = True
                    continue

                # Rule 3: Single-qubit self-inverse cancellation
                if (
                    name in {"h", "x", "z"}
                    and next_name == name
                    and op.targets == next_op.targets
                ):
                    i += 2
                    changed = True
                    continue

            new_ops.append(op)
            i += 1

        current_ops = new_ops
        if not changed:
            break

    return Circuit(tuple(current_ops), circuit.num_qubits, circuit.num_bits,
                   circuit.ancillas, circuit.metadata, circuit.schema_version)



def optimize_cliffordt_local(circuit: Circuit, max_iterations: int = 12) -> Circuit:
    """Named entry point for the legacy local gate-sequence optimizer."""
    return optimize_clifford_plus_t_zx(circuit, max_iterations=max_iterations)
