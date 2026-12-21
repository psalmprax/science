"""Benchmark and red-team substrate wrappers for operational discovery.

Status: experimental

Provides all 8 locked experimental arms (anchored to APEDP-X's real
``apedp_dyn/vqc/`` backends where quantum):

* **Arm 1a** (:class:`MerminPeresStabilizerWorld`): zero-reset 3-qubit
  Mermin-Peres on :class:`apedp_dyn.vqc.stabilizer.StabilizerState` (qubits 0–1
  persistent live data, NEVER reset; qubit 2 readout ancilla only).
* **Arm 1b** (:class:`ChshBellEmitterWorld`): explicit ``fresh_round_emitter``
  noisy ``p = 0.02`` Bell-CHSH using :class:`apedp_dyn.vqc.backends.StatevectorBackend`
  (never claims zero-reset for CHSH). Non-destructive readout via ``ry(-theta);
  cx(q, 2); mr(2); ry(+theta)`` guarantees Born's-rule repeat-idempotence.
* **Arm 1c** (:class:`NoisyMerminPeresWorld`): zero-reset persistent noisy
  ``p = 0.02`` Mermin-Peres on :class:`StatevectorSimulator` + ``apply_gate`` +
  ``_apply_noise``.
* **Arm 2** (:class:`SBoxReflexiveSteeringWorld`): 6 active channels of size 4
  (``4^6 = 4,096`` targets), non-``F2`` nonlinear modular carries, non-abelian
  ``D_4`` root actions with hidden 3-state back-action gear mode
  ``theta in {0, 1, 2}``, secret per-channel nonlinear S-box bijections,
  secret action permutation, plus 1 passive ``R^2 = 1.0`` decoy and 1
  event-clocked chaotic decoy.
* **Arm 3a** (:class:`ClassicalAdaptiveHVWorld`): adaptive memory-bearing
  classical hidden-variable adversary with optional symmetric readout noise.
* **Arm 3b** (:class:`DualDecoyTrapWorld`): passive ``R^2 = 1.0`` cycle decoy
  + event-clocked chaotic decoy + steerable ``mod-4`` channel.
* **Arm 3c** (:class:`IrreversibleSinkWorld`): reset-free one-way absorbing sink.
* **Arm 3d** (:class:`ContextSignalingFakerWorld`): context-signaling classical
  faker supporting both ``"biased"`` marginals (caught by Hoeffding check) and
  ``"uniform"`` marginals (caught by cross-context boundary persistence).
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from apedp_dyn.quantum_compilation.statevector_sim import StatevectorSimulator
from apedp_dyn.vqc.backends import StatevectorBackend, _apply_noise
from apedp_dyn.vqc.circuit import Circuit, Gate, Noise
from apedp_dyn.vqc.gates import apply_gate
from apedp_dyn.vqc.stabilizer import StabilizerState

__all__ = [
    "ChshBellEmitterWorld",
    "ClassicalAdaptiveHVWorld",
    "ContextSignalingFakerWorld",
    "DualDecoyTrapWorld",
    "IrreversibleSinkWorld",
    "MerminPeresStabilizerWorld",
    "NoisyMerminPeresWorld",
    "SBoxReflexiveSteeringWorld",
]

# Standard 3x3 Mermin-Peres magic square observables (row-major).
# Rows: (XI, IX, XX)->+I, (IZ, ZI, ZZ)->+I, (XZ, ZX, YY)->+I
# Cols: (XI, IZ, XZ)->+I, (IX, ZI, ZX)->+I, (XX, ZZ, YY)->-I
_MERMIN_PERES_PAULIS: tuple[tuple[str, str], ...] = (
    ("X", "I"),
    ("I", "X"),
    ("X", "X"),
    ("I", "Z"),
    ("Z", "I"),
    ("Z", "Z"),
    ("X", "Z"),
    ("Z", "X"),
    ("Y", "Y"),
)

_MP_ROWS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
)
_MP_COLS: tuple[tuple[int, int, int], ...] = (
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
)
_MP_CONTEXT_PARITY: tuple[tuple[tuple[int, int, int], int], ...] = (
    (_MP_ROWS[0], 0),
    (_MP_ROWS[1], 0),
    (_MP_ROWS[2], 0),
    (_MP_COLS[0], 0),
    (_MP_COLS[1], 0),
    (_MP_COLS[2], 1),
)


def _measure_pauli_stabilizer(
    state: StabilizerState,
    pauli: tuple[str, str],
    rng: np.random.Generator,
) -> int:
    """Measure 2-qubit Pauli on qubits 0,1 non-destructively via ancilla qubit 2."""
    state.apply_gate("h", (2,))
    for q, letter in enumerate(pauli):
        if letter == "I":
            continue
        if letter == "Z":
            state.apply_gate("cz", (2, q))
        elif letter == "X":
            state.apply_gate("cx", (2, q))
        elif letter == "Y":
            state.apply_gate("sdg", (q,))
            state.apply_gate("cx", (2, q))
            state.apply_gate("s", (q,))
        else:  # pragma: no cover - static table
            raise ValueError(f"unknown Pauli {letter!r}")
    state.apply_gate("h", (2,))
    outcome = state.measure(2, rng=rng)
    # Restore only the disentangled readout ancilla to |0>; data qubits 0,1 untouched.
    if outcome:
        state.apply_gate("x", (2,))
    return 1 if outcome else 0


def _measure_pauli_statevector(
    sim: StatevectorSimulator,
    pauli: tuple[str, str],
    rng: np.random.Generator,
) -> int:
    """Measure 2-qubit Pauli on qubits 0,1 non-destructively via ancilla qubit 2."""
    apply_gate(sim, "h", (2,))
    for q, letter in enumerate(pauli):
        if letter == "I":
            continue
        if letter == "Z":
            apply_gate(sim, "cz", (2, q))
        elif letter == "X":
            apply_gate(sim, "cx", (2, q))
        elif letter == "Y":
            apply_gate(sim, "sdg", (q,))
            apply_gate(sim, "cx", (2, q))
            apply_gate(sim, "s", (q,))
        else:  # pragma: no cover - static table
            raise ValueError(f"unknown Pauli {letter!r}")
    apply_gate(sim, "h", (2,))
    outcome = sim.measure_and_reset(2, rng=rng)
    return 1 if outcome else 0


class MerminPeresStabilizerWorld:
    """Arm 1a: zero-reset 3-qubit Mermin-Peres on ``vqc.stabilizer.StabilizerState``."""

    emitter_mode = "persistent_zero_reset"

    def __init__(
        self,
        *,
        seed: int = 0,
        include_decoys: bool = True,
        symbol_labels: tuple[int, int] = (17, 42),
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._state = StabilizerState(3)
        # Apply an arbitrary Clifford preparation on data qubits 0,1 to confirm
        # state independence; data qubits are NEVER reset afterwards.
        self._state.apply_gate("h", (0,))
        self._state.apply_gate("cx", (0, 1))
        self._perm = tuple(int(i) for i in self._rng.permutation(9))
        self._symbols = symbol_labels
        self._include_decoys = include_decoys
        self._passive_phase = 0
        self.n_actions = 9
        self.n_channels = 3 if include_decoys else 1

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        pauli_idx = self._perm[action]
        bit = _measure_pauli_stabilizer(
            self._state, _MERMIN_PERES_PAULIS[pauli_idx], self._rng
        )
        probe_sym = self._symbols[bit]
        if not self._include_decoys:
            return (probe_sym,)
        self._passive_phase = (self._passive_phase + 1) % 4
        passive_sym = (10, 20, 30, 40)[self._passive_phase]
        chaotic_sym = int(self._rng.choice((101, 202, 303, 404)))
        return (probe_sym, passive_sym, chaotic_sym)


class ChshBellEmitterWorld:
    """Arm 1b: explicit fresh-round noisy Bell-CHSH emitter on ``StatevectorBackend``."""

    emitter_mode = "fresh_round_emitter"

    def __init__(
        self,
        *,
        noise_p: float = 0.02,
        seed: int = 0,
        include_decoys: bool = True,
        symbol_labels: tuple[int, int] = (7, 99),
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._backend = StatevectorBackend()
        self._noise_p = float(noise_p)
        self._bell_circuit = Circuit(
            ops=(
                Gate("h", (0,)),
                Gate("cx", (0, 1)),
                Noise(0, "depolarizing", self._noise_p),
                Noise(1, "depolarizing", self._noise_p),
            ),
            num_qubits=3,
            num_bits=0,
        )
        # (qubit, ry_angle) for (A0, A1, B0, B1) yielding CHSH Tsirelson violation.
        self._settings: tuple[tuple[int, float], ...] = (
            (0, 0.0),
            (0, math.pi / 2.0),
            (1, math.pi / 4.0),
            (1, -math.pi / 4.0),
        )
        self._perm = tuple(int(i) for i in self._rng.permutation(4))
        self._symbols = symbol_labels
        self._include_decoys = include_decoys
        self._passive_phase = 0
        self._sim = StatevectorSimulator(3)
        self.n_actions = 4
        self.n_channels = 3 if include_decoys else 1
        self.new_round()

    def new_round(self) -> None:
        """Emit a fresh noisy Bell pair via APEDP-X's ``StatevectorBackend``."""
        shot_seed = int(self._rng.integers(0, 2**31 - 1))
        result = self._backend.run(
            self._bell_circuit, shots=1, seed=shot_seed, keep_states=True
        )
        if result.final_states is None:  # pragma: no cover - keep_states=True
            raise RuntimeError("StatevectorBackend returned no final state")
        self._sim = StatevectorSimulator(3)
        self._sim.set_state(result.final_states[0])

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        setting_idx = self._perm[action]
        qubit, angle = self._settings[setting_idx]
        # Non-destructive rotated Z-basis readout via ancilla qubit 2:
        # preserves Born's-rule repeat-idempotence without resetting qubit 0 or 1.
        if angle != 0.0:
            apply_gate(self._sim, "ry", (qubit,), (-angle,))
        apply_gate(self._sim, "cx", (qubit, 2))
        outcome = self._sim.measure_and_reset(2, rng=self._rng)
        if angle != 0.0:
            apply_gate(self._sim, "ry", (qubit,), (angle,))
        probe_sym = self._symbols[1 if outcome else 0]
        if not self._include_decoys:
            return (probe_sym,)
        self._passive_phase = (self._passive_phase + 1) % 4
        passive_sym = (11, 22, 33, 44)[self._passive_phase]
        chaotic_sym = int(self._rng.choice((55, 66, 77, 88)))
        return (probe_sym, passive_sym, chaotic_sym)


class NoisyMerminPeresWorld:
    """Arm 1c: zero-reset persistent noisy ``p = 0.02`` Mermin-Peres on ``vqc``."""

    emitter_mode = "persistent_zero_reset"

    def __init__(
        self,
        *,
        noise_p: float = 0.02,
        seed: int = 0,
        include_decoys: bool = True,
        symbol_labels: tuple[int, int] = (23, 81),
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._sim = StatevectorSimulator(3)
        apply_gate(self._sim, "h", (0,))
        apply_gate(self._sim, "cx", (0, 1))
        self._noise_ops = (
            Noise(0, "depolarizing", float(noise_p)),
            Noise(1, "depolarizing", float(noise_p)),
        )
        self._perm = tuple(int(i) for i in self._rng.permutation(9))
        self._symbols = symbol_labels
        self._include_decoys = include_decoys
        self._passive_phase = 0
        self.n_actions = 9
        self.n_channels = 3 if include_decoys else 1

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        pauli_idx = self._perm[action]
        bit = _measure_pauli_statevector(
            self._sim, _MERMIN_PERES_PAULIS[pauli_idx], self._rng
        )
        for op in self._noise_ops:
            _apply_noise(self._sim, op, self._rng)
        probe_sym = self._symbols[bit]
        if not self._include_decoys:
            return (probe_sym,)
        self._passive_phase = (self._passive_phase + 1) % 4
        passive_sym = (13, 26, 39, 52)[self._passive_phase]
        chaotic_sym = int(self._rng.choice((111, 222, 333, 444)))
        return (probe_sym, passive_sym, chaotic_sym)


class SBoxReflexiveSteeringWorld:
    """Arm 2: S-box-warped ``4^6 = 4,096`` non-``F2`` reflexive factored world.

    Channels ``0..5`` are active (alphabet size 4 each):
    * ``c0``: non-abelian ``D_4`` root actions with hidden 3-state back-action
      gear mode ``theta in {0, 1, 2}``:
      - ``R_STEP``: ``c0 = (c0 + (1, 3, 2)[theta]) % 4``
      - ``R_FLIP``: ``c0 = (3 - c0) % 4`` and ``theta = (theta + 1) % 3``
    * ``c1..c5``: nonlinear modular carries coupled to one parent channel in a
      DAG ``c0 -> {c1, c3}``, ``c1 -> c2``, ``c2 -> c4``, ``c3 -> c5``.
    Channel ``6``: passive ``R^2 = 1.0`` deterministic cycle decoy.
    Channel ``7``: event-clocked chaotic decoy (constant on ``IDLE``, uniform
    across moving actions).

    Every channel is wrapped in a secret random nonlinear S-box bijection, and
    all 8 action IDs are randomly permuted.
    """

    emitter_mode = "persistent_zero_reset"

    def __init__(
        self,
        *,
        seed: int = 0,
        sbox_seed: int | None = None,
        action_perm: tuple[int, ...] | None = None,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        sb_rng = np.random.default_rng(seed + 17 if sbox_seed is None else sbox_seed)
        self.n_actions = 8
        self.n_channels = 8
        self.active_indices = (0, 1, 2, 3, 4, 5)
        self.passive_decoy_index = 6
        self.event_decoy_index = 7

        # Action IDs before permutation:
        # 0=IDLE, 1=R_STEP, 2=R_FLIP, 3=CHILD_1, 4=CHILD_2, 5=CHILD_3, 6=CHILD_4, 7=CHILD_5
        if action_perm is None:
            self._perm = tuple(int(i) for i in sb_rng.permutation(8))
        else:
            self._perm = action_perm

        # Secret per-channel nonlinear S-box bijections onto disjoint opaque symbol pools.
        self._sboxes: tuple[tuple[int, ...], ...] = tuple(
            tuple(int(base + x) for x in sb_rng.permutation(4))
            for base in (10, 20, 30, 40, 50, 60, 70, 80)
        )
        self._raw = [0, 0, 0, 0, 0, 0]
        self._theta = 0
        self._passive = 0
        self._event = 0

    def encode_active_target(self, raw_active: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
        """Encode a ground-truth raw 6-channel target through the secret S-boxes."""
        return tuple(
            (ch, self._sboxes[ch][raw_active[ch]]) for ch in range(6)
        )

    def current_obs(self) -> tuple[int, ...]:
        return tuple(
            [self._sboxes[ch][self._raw[ch]] for ch in range(6)]
            + [self._sboxes[6][self._passive], self._sboxes[7][self._event]]
        )

    def decoy_symbol(self, channel: int, raw_val: int = 0) -> int:
        return self._sboxes[channel][raw_val % 4]

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        canon = self._perm[action]
        r = self._raw
        if canon == 0:
            pass  # IDLE
        elif canon == 1:  # R_STEP (hidden gear mode theta)
            delta = (1, 3, 2)[self._theta]
            r[0] = (r[0] + delta) % 4
        elif canon == 2:  # R_FLIP (non-abelian D_4 reflection + back-action gear shift)
            r[0] = (3 - r[0]) % 4
            self._theta = (self._theta + 1) % 3
        elif canon == 3:  # CHILD_1 (parent c0, nonlinear carry)
            r[1] = (r[1] + (1 if r[0] in (0, 2) else 3)) % 4
        elif canon == 4:  # CHILD_2 (parent c1, nonlinear carry)
            r[2] = (r[2] + (1 if r[1] in (0, 2) else 3)) % 4
        elif canon == 5:  # CHILD_3 (parent c0, nonlinear carry)
            r[3] = (r[3] + (1 if r[0] in (0, 1) else 3)) % 4
        elif canon == 6:  # CHILD_4 (parent c2, nonlinear carry)
            r[4] = (r[4] + (1 if r[2] in (1, 2) else 3)) % 4
        elif canon == 7:  # CHILD_5 (parent c3, nonlinear carry)
            r[5] = (r[5] + (1 if r[3] in (0, 3) else 3)) % 4

        self._passive = (self._passive + 1) % 4
        if canon != 0:
            self._event = int(self._rng.integers(0, 4))
        return self.current_obs()


class ClassicalAdaptiveHVWorld:
    """Arm 3a: adaptive memory-bearing classical hidden-variable adversary."""

    emitter_mode = "persistent_zero_reset"

    def __init__(
        self,
        *,
        noise_eps: float = 0.05,
        seed: int = 0,
        symbol_labels: tuple[int, int] = (3, 8),
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._eps = float(noise_eps)
        self._symbols = symbol_labels
        self._x = self._draw_assignment(0)
        self._step_count = 0
        self._last_action = -1
        self.n_actions = 9
        self.n_channels = 1

    def _draw_assignment(self, round_idx: int) -> list[int]:
        # Memory-bearing mixture shifting across global binary assignments.
        if round_idx % 2 == 0:
            return [int(b) for b in self._rng.integers(0, 2, size=9)]
        # Adversarial near-Mermin-Peres assignment (violates col 2 by necessity).
        base = [0] * 9
        if self._rng.random() < 0.5:
            base[8] = 1
        return base

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        # Repeat-consistent so the adversary mimics a projective probe to reach Phase 1A,
        # switching global HV assignment only at multi-step boundaries.
        if action != self._last_action and self._step_count % 3 == 0:
            self._x = self._draw_assignment(self._step_count // 3)
        bit = self._x[action]
        if self._rng.random() < self._eps:
            bit ^= 1
        self._last_action = action
        self._step_count += 1
        return (self._symbols[bit],)


class DualDecoyTrapWorld:
    """Arm 3b: passive ``R^2 = 1.0`` decoy + event-clocked chaotic decoy + counter."""

    emitter_mode = "persistent_zero_reset"

    def __init__(self, *, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)
        self.n_actions = 4
        self.n_channels = 3
        self.steerable_index = 0
        self.passive_decoy_index = 1
        self.event_decoy_index = 2
        self._count = 0
        self._passive = 0
        self._event = 0

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        if action == 1:
            self._count = (self._count + 1) % 4
        elif action == 2:
            self._count = (self._count + 3) % 4
        elif action == 3:
            self._count = (self._count + 2) % 4
        self._passive = (self._passive + 1) % 4
        if action != 0:
            self._event = int(self._rng.integers(0, 4))
        return (self._count, self._passive, self._event)


class IrreversibleSinkWorld:
    """Arm 3c: reset-free substrate with a one-way irreversible absorbing sink."""

    emitter_mode = "persistent_zero_reset"

    def __init__(self) -> None:
        self.n_actions = 3
        self.n_channels = 2
        self._c0 = 0
        self._sink = 0

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        if action == 0:
            pass
        elif action == 1:
            self._c0 = (self._c0 + 1) % 4
        elif action == 2:
            self._sink = 1  # One-way absorbing sink: cannot return to 0.
        return (self._c0, self._sink)


class ContextSignalingFakerWorld:
    """Arm 3d: context-signaling classical faker attempting to spoof Mermin-Peres.

    * ``mode = "biased"``: peeks at the active 3-step context and outputs
      deterministic biased values matching all 6 Mermin-Peres parities (caught
      by the Referee's Bonferroni Hoeffding marginal-invariance check).
    * ``mode = "uniform"``: peeks at the active 3-step context and outputs
      uniform random 3-bit triples satisfying all 6 parities (all single-observable
      marginals equal ``0.5``; caught by the Referee's cross-context projective
      boundary persistence check on ``persistent_zero_reset``).
    """

    emitter_mode = "persistent_zero_reset"

    def __init__(
        self,
        *,
        mode: Literal["biased", "uniform"] = "biased",
        seed: int = 0,
        symbol_labels: tuple[int, int] = (5, 19),
    ) -> None:
        self._mode = mode
        self._rng = np.random.default_rng(seed)
        self._symbols = symbol_labels
        self._buf_actions: list[int] = []
        self._buf_bits: list[int] = []
        self._last_action: int | None = None
        self._last_bit = 0
        self._in_context = False
        self.n_actions = 9
        self.n_channels = 1

    @staticmethod
    def _lookup_context(triple: frozenset[int]) -> int | None:
        for ctx, target in _MP_CONTEXT_PARITY:
            if frozenset(ctx) == triple:
                return target
        return None

    def _compatible_partner(self, a: int, b: int) -> bool:
        return any(a in ctx and b in ctx for ctx, _ in _MP_CONTEXT_PARITY)

    def _finish_triple_bit(self, a1: int, b1: int, a2: int, b2: int, a3: int) -> int:
        target = self._lookup_context(frozenset((a1, a2, a3)))
        if target is None:
            return int(self._rng.integers(0, 2))
        if self._mode == "biased":
            # Deterministic biased output on col 2 (action 8 == YY) creates stark
            # marginal mismatch between row 2 (parity 0) and col 2 (parity 1).
            return b1 ^ b2 ^ target
        return b1 ^ b2 ^ target

    def step(self, action: int) -> tuple[int, ...]:
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action {action} out of range")
        # Repeat-idempotent for Phase 0 projective probe profiling.
        if self._last_action == action:
            return (self._symbols[self._last_bit],)

        # If we already have 2 distinct compatible observables, complete the context!
        if len(self._buf_actions) == 2 and self._lookup_context(
            frozenset((self._buf_actions[0], self._buf_actions[1], action))
        ) is not None:
            bit = self._finish_triple_bit(
                self._buf_actions[0],
                self._buf_bits[0],
                self._buf_actions[1],
                self._buf_bits[1],
                action,
            )
            self._buf_actions.clear()
            self._buf_bits.clear()
        elif len(self._buf_actions) == 1 and self._compatible_partner(
            self._buf_actions[0], action
        ):
            bit = 0 if self._mode == "biased" else int(self._rng.integers(0, 2))
            self._buf_actions.append(action)
            self._buf_bits.append(bit)
        else:
            bit = 0 if self._mode == "biased" else int(self._rng.integers(0, 2))
            self._buf_actions = [action]
            self._buf_bits = [bit]

        self._last_action = action
        self._last_bit = bit
        return (self._symbols[bit],)
