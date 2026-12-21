"""Phase 1A blind contextuality discovery and F2/Farkas dual witness search.

Status: experimental

Implements the quarantined exploration half of operational contextuality
discovery (strictly separate from :mod:`apedp_dyn.operational_discovery.referee`):

* Exact Bron-Kerbosch maximal compatible clique extraction over the discovered
  commutation graph.
* Representation-invariant canonical relabeling of binary opaque channel symbols
  to ``{0, 1}``.
* Exact GF(2) left-nullspace search for minimal dual obstruction witnesses
  ``y^T A = 0 (mod 2), y^T b = 1 (mod 2)`` (unified certificate for Mermin-Peres,
  CHSH, and general parity noncontextuality obstructions).
* Honest refusal (``witness=None``) whenever no dual obstruction exists on the
  observed majority-vote constraints or whenever ``sum_{j in supp(y)} eps_j``
  fails to sit strictly below the classical bound ``1`` (never fabricates a
  witness by flipping ``rhs_b`` on consistent classical data).
* Exploration-only rational Kelly stake selection strictly inside
  ``(0, s/(s-1))`` (preventing single-violation zero-wealth ruin under noise),
  frozen via SHA-256 before any post-commitment referee trials begin.

Note: ``find_minimal_f2_dual_witness`` enumerates at most the 14 shortest
even-nullspace basis vectors (``2^14`` combinations) so dense graphs stay
bounded on CPU; callers needing exhaustive search above nullity 14 must note
that truncation explicitly.

All exploration samples are discarded prior to certification.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction

import numpy as np

from apedp_dyn.operational_discovery.profiler import ProfileResult
from apedp_dyn.operational_discovery.protocol import (
    FreshRoundSubstrate,
    ObstructionWitness,
    OpaqueSubstrate,
    OperationalLawContract,
    Refusal,
    freeze_contract,
    substrate_emitter_mode,
)

__all__ = [
    "ContextualityDiscoveryConfig",
    "bron_kerbosch_maximal_cliques",
    "check_f2_dual",
    "discover_contextuality_contract",
    "find_minimal_f2_dual_witness",
    "refuse_incompatible_query",
    "select_exploration_stake",
    "solve_classical_global_assignment",
]


@dataclasses.dataclass(frozen=True)
class ContextualityDiscoveryConfig:
    """Explicit caller-provided knobs for Phase 1A contextuality discovery."""

    exploration_rounds_per_clique: int = 32
    min_clique_size: int = 2
    max_support_size: int = 12
    max_exploration_violation_sum: float = 0.95
    kelly_fraction: float = 0.85
    max_stake_ratio: float = 0.95
    laplace_smoothing: float = 0.5
    stake_denominator: int = 1000
    seed: int = 0


def bron_kerbosch_maximal_cliques(
    adjacency: Mapping[int, frozenset[int]],
    *,
    min_size: int = 2,
) -> tuple[tuple[int, ...], ...]:
    """Exact Bron-Kerbosch maximal cliques with pivoting, sorted deterministically."""
    cliques: list[tuple[int, ...]] = []

    def _recurse(
        r_set: frozenset[int],
        p_set: frozenset[int],
        x_set: frozenset[int],
    ) -> None:
        if not p_set and not x_set:
            if len(r_set) >= min_size:
                cliques.append(tuple(sorted(r_set)))
            return
        union_px = p_set | x_set
        pivot = max(union_px, key=lambda v: len(adjacency.get(v, frozenset()) & p_set))
        candidates = sorted(p_set - adjacency.get(pivot, frozenset()))
        p_curr = set(p_set)
        x_curr = set(x_set)
        for v in candidates:
            nbrs = adjacency.get(v, frozenset())
            _recurse(
                r_set | {v},
                frozenset(p_curr) & nbrs,
                frozenset(x_curr) & nbrs,
            )
            p_curr.remove(v)
            x_curr.add(v)

    all_nodes = frozenset(adjacency.keys())
    _recurse(frozenset(), all_nodes, frozenset())
    cliques.sort(key=lambda c: (len(c), c))
    return tuple(cliques)


def check_f2_dual(
    matrix_a: Sequence[Sequence[int]],
    rhs_b: Sequence[int],
    dual_y: Sequence[int],
) -> bool:
    """Exact algebraic verifier: ``y^T A = 0 (mod 2)`` and ``y^T b = 1 (mod 2)``.

    Mirrors ``checkF2Dual`` in the Lean 4.24.0 kernel proof: every entry is in
    ``{0, 1}``, support size ``sum(dual_y) >= 2``, every column sum weighted by
    ``dual_y`` is even, and the weighted RHS parity is odd.
    """
    n_rows = len(matrix_a)
    if n_rows == 0 or len(rhs_b) != n_rows or len(dual_y) != n_rows:
        return False
    n_cols = len(matrix_a[0])
    if n_cols == 0:
        return False
    for row in matrix_a:
        if len(row) != n_cols:
            return False
        for entry in row:
            if entry not in (0, 1):
                return False
    if any(b not in (0, 1) for b in rhs_b):
        return False
    if any(y not in (0, 1) for y in dual_y):
        return False
    if sum(dual_y) < 2:
        return False

    for col in range(n_cols):
        col_parity = 0
        for row_idx in range(n_rows):
            if dual_y[row_idx]:
                col_parity ^= matrix_a[row_idx][col]
        if col_parity != 0:
            return False

    rhs_parity = 0
    for row_idx in range(n_rows):
        if dual_y[row_idx]:
            rhs_parity ^= rhs_b[row_idx]
    return rhs_parity == 1


def _gf2_left_nullspace_basis(matrix_a: Sequence[Sequence[int]]) -> list[int]:
    """Compute a basis of ``{y in F2^r : y^T A = 0}`` as bitmasks over rows."""
    n_rows = len(matrix_a)
    if n_rows == 0:
        return []
    n_cols = len(matrix_a[0])
    pivots: dict[int, tuple[int, int]] = {}
    null_basis: list[int] = []

    for r_idx in range(n_rows):
        row_mask = 0
        for c_idx in range(n_cols):
            if matrix_a[r_idx][c_idx] & 1:
                row_mask |= 1 << c_idx
        comb_mask = 1 << r_idx

        while row_mask:
            pivot_bit = (row_mask & -row_mask).bit_length() - 1
            existing = pivots.get(pivot_bit)
            if existing is None:
                pivots[pivot_bit] = (row_mask, comb_mask)
                break
            row_mask ^= existing[0]
            comb_mask ^= existing[1]
        else:
            if comb_mask:
                null_basis.append(comb_mask)

    return null_basis


def find_minimal_f2_dual_witness(
    matrix_a: Sequence[Sequence[int]],
    rhs_b: Sequence[int],
    violation_rates: Sequence[float],
    *,
    max_support_size: int = 12,
) -> tuple[int, ...] | None:
    """Find a dual vector ``y`` with ``y^T A = 0, y^T b = 1`` minimizing ``sum_j eps_j``."""
    n_rows = len(matrix_a)
    if n_rows == 0:
        return None
    basis = _gf2_left_nullspace_basis(matrix_a)
    if not basis:
        return None

    b_mask = 0
    for idx, val in enumerate(rhs_b):
        if val & 1:
            b_mask |= 1 << idx

    odd_vecs = [v for v in basis if (v & b_mask).bit_count() & 1]
    if not odd_vecs:
        return None

    anchor = odd_vecs[0]
    even_basis = [v for v in basis if not ((v & b_mask).bit_count() & 1)]
    for v in odd_vecs[1:]:
        even_basis.append(v ^ anchor)

    if len(even_basis) > 14:
        even_basis.sort(key=lambda mask: mask.bit_count())
        even_basis = even_basis[:14]

    best_vec: tuple[int, ...] | None = None
    best_key: tuple[float, int, tuple[int, ...]] | None = None

    n_even = len(even_basis)
    for combo in range(1 << n_even):
        mask = anchor
        for bit_idx in range(n_even):
            if (combo >> bit_idx) & 1:
                mask ^= even_basis[bit_idx]
        supp_size = mask.bit_count()
        if supp_size < 2 or supp_size > max_support_size:
            continue
        y_vec = tuple((mask >> r) & 1 for r in range(n_rows))
        if not check_f2_dual(matrix_a, rhs_b, y_vec):
            continue
        viol_sum = sum(
            violation_rates[r] for r in range(n_rows) if y_vec[r] == 1
        )
        key = (viol_sum, supp_size, y_vec)
        if best_key is None or key < best_key:
            best_key = key
            best_vec = y_vec

    return best_vec


def select_exploration_stake(
    violation_rates: Sequence[float],
    dual_y: Sequence[int],
    *,
    trials_per_clique: int,
    kelly_fraction: float,
    laplace_smoothing: float,
    stake_denominator: int = 1000,
    max_stake_ratio: float = 0.95,
) -> Fraction:
    """Choose a rational betting stake ``lambda`` strictly inside ``(0, s/(s-1))``.

    Caps ``lambda`` strictly below ``s/(s-1)`` via ``max_stake_ratio in (0, 1)``
    so a single noisy violation ``Z_t = 1`` can never drive betting wealth to
    zero (irreversible ruin).
    """
    support = [idx for idx, val in enumerate(dual_y) if val == 1]
    s = len(support)
    if s < 2:
        raise ValueError(f"dual support size must be >= 2, got {s}")
    if stake_denominator < 2:
        raise ValueError(f"stake_denominator must be >= 2, got {stake_denominator}")
    if not (0.0 < max_stake_ratio < 1.0):
        raise ValueError(
            f"max_stake_ratio must lie strictly in (0, 1), got {max_stake_ratio}"
        )
    if not (0.0 < kelly_fraction <= 1.0):
        raise ValueError(
            f"kelly_fraction must lie in (0, 1], got {kelly_fraction}"
        )

    critical_stake = Fraction(s, s - 1)
    # Exact rational strict cap strictly below s/(s-1) even for large rounding.
    ratio_frac = Fraction(max(1, math.floor(max_stake_ratio * stake_denominator)), stake_denominator)
    if ratio_frac >= Fraction(1):
        ratio_frac = Fraction(stake_denominator - 1, stake_denominator)
    max_stake = critical_stake * ratio_frac
    min_stake = Fraction(1, stake_denominator)
    if min_stake >= critical_stake:
        min_stake = critical_stake * Fraction(1, 2)
    if min_stake > max_stake:
        min_stake = max_stake

    total_trials = s * max(1, trials_per_clique)
    est_violations = sum(violation_rates[idx] * trials_per_clique for idx in support)
    smoothed_eps = (est_violations + laplace_smoothing) / (
        total_trials + 2.0 * laplace_smoothing
    )

    p0 = 1.0 / s
    if smoothed_eps >= p0:
        return min_stake

    lam_kelly = (p0 - smoothed_eps) / (p0 * (1.0 - p0))
    lam_scaled = kelly_fraction * lam_kelly
    num = max(1, round(lam_scaled * stake_denominator))
    cand = Fraction(num, stake_denominator)
    if cand > max_stake:
        cand = max_stake
    if cand < min_stake:
        cand = min_stake
    return cand


def solve_classical_global_assignment(
    matrix_a: Sequence[Sequence[int]],
    rhs_b: Sequence[int],
) -> tuple[bool, int, tuple[int, ...] | None]:
    """Exact baseline: find the best global binary assignment ``x in {0, 1}^v``.

    Returns ``(all_satisfied, min_violated_rows, best_assignment)``.
    """
    n_rows = len(matrix_a)
    if n_rows == 0:
        return True, 0, ()
    n_cols = len(matrix_a[0])
    if n_cols > 16:
        raise ValueError(f"exhaustive baseline supports <= 16 variables, got {n_cols}")

    row_masks = []
    for row in matrix_a:
        m = 0
        for col, val in enumerate(row):
            if val & 1:
                m |= 1 << col
        row_masks.append(m)

    best_viol = n_rows + 1
    best_x = 0
    for x_mask in range(1 << n_cols):
        viol = 0
        for r_idx in range(n_rows):
            parity = (x_mask & row_masks[r_idx]).bit_count() & 1
            if parity != (rhs_b[r_idx] & 1):
                viol += 1
        if viol < best_viol:
            best_viol = viol
            best_x = x_mask
            if best_viol == 0:
                break

    assignment = tuple((best_x >> col) & 1 for col in range(n_cols))
    return best_viol == 0, best_viol, assignment


def refuse_incompatible_query(
    contract: OperationalLawContract,
    actions: Sequence[int],
) -> Refusal | None:
    """Refuse a simultaneous query whose actions do not lie inside any certified clique."""
    if contract.witness is None:
        return Refusal(
            reason="INCOMPATIBLE_CONTEXT",
            detail="contract carries no contextuality witness",
        )
    req = frozenset(actions)
    if len(req) <= 1:
        return None
    for clique in contract.witness.cliques:
        if req.issubset(frozenset(clique)):
            return None
    return Refusal(
        reason="INCOMPATIBLE_CONTEXT",
        detail=f"requested observables {sorted(req)} do not lie in any compatible clique",
    )


def _execute_clique(
    substrate: OpaqueSubstrate,
    channel: int,
    clique: Sequence[int],
    *,
    is_fresh_round: bool,
) -> tuple[int, ...]:
    if is_fresh_round and isinstance(substrate, FreshRoundSubstrate):
        substrate.new_round()
    return tuple(substrate.step(act)[channel] for act in clique)


def discover_contextuality_contract(
    substrate: OpaqueSubstrate,
    profile: ProfileResult,
    config: ContextualityDiscoveryConfig,
) -> OperationalLawContract:
    """Quarantined Phase 1A exploration: discover cliques, F2 witness, and stake.

    All exploration observations are strictly discarded after freezing the
    SHA-256 :class:`OperationalLawContract`. Never fabricates a witness by
    flipping ``rhs_b`` when observed majority-vote constraints are classically
    consistent or when ``sum(viol_rates[supp]) >= max_exploration_violation_sum``.
    """
    if profile.projective_channel is None:
        raise ValueError("Phase 0 profile found no PROJECTIVE_PROBE channel")
    if not (0.0 < config.max_exploration_violation_sum < 1.0):
        raise ValueError(
            "max_exploration_violation_sum must lie strictly in (0, 1), "
            f"got {config.max_exploration_violation_sum}"
        )

    channel = profile.projective_channel
    ch_profile = profile.channel_profiles[channel]
    if len(ch_profile.alphabet) != 2:
        raise ValueError(
            f"contextuality discovery requires a binary projective channel, "
            f"got alphabet size {len(ch_profile.alphabet)}"
        )

    sym_low, sym_high = ch_profile.alphabet[0], ch_profile.alphabet[1]
    symbol_map = ((sym_low, 0), (sym_high, 1))
    sym_to_bit = {sym_low: 0, sym_high: 1}

    adjacency = {node: frozenset(nbrs) for node, nbrs in profile.compatibility_graph}
    cliques = bron_kerbosch_maximal_cliques(adjacency, min_size=config.min_clique_size)
    emitter_mode = substrate_emitter_mode(substrate)
    channel_roles = tuple((p.channel, p.role) for p in profile.channel_profiles)
    if not cliques:
        return freeze_contract(
            kind="CONTEXTUALITY",
            n_actions=substrate.n_actions,
            n_channels=substrate.n_channels,
            emitter_mode=emitter_mode,
            channel_roles=channel_roles,
            witness=None,
        )

    variables = tuple(sorted({act for clique in cliques for act in clique}))
    matrix_a = tuple(
        tuple(1 if var in clique else 0 for var in variables)
        for clique in cliques
    )

    is_fresh_round = emitter_mode == "fresh_round_emitter"
    rng = np.random.default_rng(config.seed)

    n_cliques = len(cliques)
    parity_ones = [0] * n_cliques
    rounds_done = [0] * n_cliques

    schedule = [
        idx
        for _ in range(config.exploration_rounds_per_clique)
        for idx in range(n_cliques)
    ]
    rng.shuffle(schedule)

    for c_idx in schedule:
        clique = cliques[c_idx]
        order = [clique[int(i)] for i in rng.permutation(len(clique))]
        outcomes = _execute_clique(
            substrate,
            channel,
            order,
            is_fresh_round=is_fresh_round,
        )
        parity = 0
        for sym in outcomes:
            parity ^= sym_to_bit[sym]
        parity_ones[c_idx] += parity
        rounds_done[c_idx] += 1

    rhs_b_list: list[int] = []
    viol_rates_list: list[float] = []
    for c_idx in range(n_cliques):
        total = max(1, rounds_done[c_idx])
        p_one = parity_ones[c_idx] / total
        if p_one > 0.5:
            rhs_b_list.append(1)
            viol_rates_list.append(1.0 - p_one)
        else:
            rhs_b_list.append(0)
            viol_rates_list.append(p_one)

    rhs_b = tuple(rhs_b_list)
    viol_rates = tuple(viol_rates_list)
    channel_roles = tuple((p.channel, p.role) for p in profile.channel_profiles)

    dual_y = find_minimal_f2_dual_witness(
        matrix_a,
        rhs_b,
        viol_rates,
        max_support_size=config.max_support_size,
    )

    if dual_y is None:
        return freeze_contract(
            kind="CONTEXTUALITY",
            n_actions=substrate.n_actions,
            n_channels=substrate.n_channels,
            emitter_mode=emitter_mode,
            channel_roles=channel_roles,
            witness=None,
        )

    viol_sum = sum(viol_rates[i] for i in range(n_cliques) if dual_y[i] == 1)
    if viol_sum >= config.max_exploration_violation_sum:
        return freeze_contract(
            kind="CONTEXTUALITY",
            n_actions=substrate.n_actions,
            n_channels=substrate.n_channels,
            emitter_mode=emitter_mode,
            channel_roles=channel_roles,
            witness=None,
        )

    stake = select_exploration_stake(
        viol_rates,
        dual_y,
        trials_per_clique=config.exploration_rounds_per_clique,
        kelly_fraction=config.kelly_fraction,
        laplace_smoothing=config.laplace_smoothing,
        stake_denominator=config.stake_denominator,
        max_stake_ratio=config.max_stake_ratio,
    )

    witness = ObstructionWitness(
        channel=channel,
        symbol_map=symbol_map,
        variables=variables,
        cliques=cliques,
        matrix_a=matrix_a,
        rhs_b=rhs_b,
        dual_y=dual_y,
        stake_num=stake.numerator,
        stake_den=stake.denominator,
        emitter_mode=emitter_mode,
        exploration_violation_rates=viol_rates,
    )
    return freeze_contract(
        kind="CONTEXTUALITY",
        n_actions=substrate.n_actions,
        n_channels=substrate.n_channels,
        emitter_mode=emitter_mode,
        channel_roles=channel_roles,
        witness=witness,
    )
