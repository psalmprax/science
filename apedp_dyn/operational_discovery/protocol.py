"""Representation-invariant substrate protocol and immutable SHA-256 law contracts.

Status: experimental

This module defines the strict boundary between an opaque interactive physical
substrate, the discovery proposer, and the independent epistemic referee:

* :class:`OpaqueSubstrate` exposes ONLY integer action IDs ``0 .. n_actions-1``
  and opaque discrete channel symbols ``obs[c]`` via ``step(action)``. There is
  no ``reset()``, no reward channel, no state inspection, and no arithmetic on
  observation symbols or action IDs.
* :class:`FreshRoundSubstrate` is an explicit sub-protocol for state-dependent
  fresh-emitter experiments (such as noisy Bell-CHSH pair emission). Persistent
  zero-reset worlds never implement it and declare
  ``emitter_mode = "persistent_zero_reset"`` so zero-reset claims remain exact.
* :class:`OperationalLawContract` freezes either a contextuality dual witness
  or a factored steering model behind a canonical SHA-256 digest before any
  post-commitment challenge is revealed.

All experimental thresholds and budgets are supplied by callers as explicit
arguments rather than hardcoded from canonical specification files.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "ChannelRole",
    "ContractKind",
    "EmitterMode",
    "FreshRoundSubstrate",
    "ObstructionWitness",
    "OpaqueSubstrate",
    "OperationalLawContract",
    "Refusal",
    "RefusalReason",
    "SteeringModelContract",
    "SteeringPlan",
    "canonical_json",
    "compute_contract_sha256",
    "freeze_contract",
    "substrate_emitter_mode",
    "verify_contract_sha256",
]

EmitterMode = Literal["persistent_zero_reset", "fresh_round_emitter"]
ContractKind = Literal["CONTEXTUALITY", "STEERING"]
ChannelRole = Literal[
    "PASSIVE_DECOY",
    "EVENT_CLOCKED_DECOY",
    "PROJECTIVE_PROBE",
    "STEERABLE_CHANNEL",
    "STOCHASTIC_UNSTEERABLE",
]
RefusalReason = Literal[
    "UNCONTROLLABLE_CHANNEL",
    "IRREVERSIBLE_UNREACHABLE",
    "INCOMPATIBLE_CONTEXT",
    "STOCHASTIC_UNSTEERABLE",
    "BUDGET_EXCEEDED",
    "DISTURBANCE_VIOLATION",
    "WITNESS_INVALID",
    "NO_OBSTRUCTION_FOUND",
    "CONTRACT_TAMPERED",
]


@runtime_checkable
class OpaqueSubstrate(Protocol):
    """Minimal reset-free, opaque-symbol interactive substrate interface."""

    n_actions: int
    n_channels: int

    def step(self, action: int) -> tuple[int, ...]:  # pragma: no cover - protocol
        ...


@runtime_checkable
class FreshRoundSubstrate(OpaqueSubstrate, Protocol):
    """Explicit fresh-emitter sub-protocol (e.g. noisy Bell-pair CHSH rounds)."""

    emitter_mode: EmitterMode

    def new_round(self) -> None:  # pragma: no cover - protocol
        ...


def substrate_emitter_mode(substrate: OpaqueSubstrate) -> EmitterMode:
    """Return the declared emitter mode of ``substrate``."""
    mode = getattr(substrate, "emitter_mode", "persistent_zero_reset")
    if mode == "fresh_round_emitter":
        return "fresh_round_emitter"
    return "persistent_zero_reset"


def canonical_json(payload: Any) -> str:
    """Deterministic JSON encoding for SHA-256 contract commitments."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_contract_sha256(payload: Mapping[str, Any]) -> str:
    """Return the SHA-256 hex digest of a canonical JSON contract payload."""
    encoded = canonical_json(payload).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclasses.dataclass(frozen=True)
class Refusal:
    """Explicit structured refusal emitted by a frozen operational law or referee."""

    reason: RefusalReason
    detail: str
    target: tuple[tuple[int, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class SteeringPlan:
    """Complete open-loop action plan emitted before a single test tick runs."""

    actions: tuple[int, ...]
    target: tuple[tuple[int, int], ...]
    predicted_final_modes: tuple[tuple[int, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class ObstructionWitness:
    """Committed F2 / rational-Farkas noncontextuality obstruction certificate."""

    channel: int
    symbol_map: tuple[tuple[int, int], ...]
    variables: tuple[int, ...]
    cliques: tuple[tuple[int, ...], ...]
    matrix_a: tuple[tuple[int, ...], ...]
    rhs_b: tuple[int, ...]
    dual_y: tuple[int, ...]
    stake_num: int
    stake_den: int
    emitter_mode: EmitterMode
    exploration_violation_rates: tuple[float, ...]

    @property
    def stake(self) -> Fraction:
        """Exact rational betting stake committed before fresh referee trials."""
        return Fraction(self.stake_num, self.stake_den)

    @property
    def support_indices(self) -> tuple[int, ...]:
        """Indices of cliques in the support of ``dual_y``."""
        return tuple(idx for idx, val in enumerate(self.dual_y) if val == 1)

    def symbol_to_bit(self, symbol: int) -> int:
        """Map an opaque binary channel symbol to its canonical bit in ``{0, 1}``."""
        for sym, bit in self.symbol_map:
            if sym == symbol:
                return bit
        raise ValueError(f"unexpected symbol {symbol!r} not in committed symbol_map")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "symbol_map": [[sym, bit] for sym, bit in self.symbol_map],
            "variables": list(self.variables),
            "cliques": [list(clique) for clique in self.cliques],
            "matrix_a": [list(row) for row in self.matrix_a],
            "rhs_b": list(self.rhs_b),
            "dual_y": list(self.dual_y),
            "stake_num": self.stake_num,
            "stake_den": self.stake_den,
            "emitter_mode": self.emitter_mode,
            "exploration_violation_rates": [
                round(float(rate), 8) for rate in self.exploration_violation_rates
            ],
        }


@dataclasses.dataclass(frozen=True)
class SteeringModelContract:
    """Committed structural summary of a frozen factored steering model."""

    active_channels: tuple[int, ...]
    decoy_channels: tuple[tuple[int, ChannelRole], ...]
    channel_parents: tuple[tuple[int, tuple[int, ...]], ...]
    topological_order: tuple[int, ...]
    mode_channels: tuple[int, ...]
    n_modes_per_channel: tuple[tuple[int, int], ...]
    exploration_ticks: int
    seen_joint_states_count: int
    model_fingerprint: str

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "active_channels": list(self.active_channels),
            "decoy_channels": [[ch, role] for ch, role in self.decoy_channels],
            "channel_parents": [
                [ch, list(parents)] for ch, parents in self.channel_parents
            ],
            "topological_order": list(self.topological_order),
            "mode_channels": list(self.mode_channels),
            "n_modes_per_channel": [
                [ch, count] for ch, count in self.n_modes_per_channel
            ],
            "exploration_ticks": self.exploration_ticks,
            "seen_joint_states_count": self.seen_joint_states_count,
            "model_fingerprint": self.model_fingerprint,
        }


@dataclasses.dataclass(frozen=True)
class OperationalLawContract:
    """Immutable SHA-256-committed operational discovery contract."""

    kind: ContractKind
    n_actions: int
    n_channels: int
    emitter_mode: EmitterMode
    channel_roles: tuple[tuple[int, ChannelRole], ...]
    witness: ObstructionWitness | None = None
    steering_summary: SteeringModelContract | None = None
    sha256: str = ""

    def unsigned_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_actions": self.n_actions,
            "n_channels": self.n_channels,
            "emitter_mode": self.emitter_mode,
            "channel_roles": [[ch, role] for ch, role in self.channel_roles],
            "witness": (
                self.witness.canonical_payload() if self.witness is not None else None
            ),
            "steering_summary": (
                self.steering_summary.canonical_payload()
                if self.steering_summary is not None
                else None
            ),
        }


def freeze_contract(
    *,
    kind: ContractKind,
    n_actions: int,
    n_channels: int,
    emitter_mode: EmitterMode,
    channel_roles: tuple[tuple[int, ChannelRole], ...],
    witness: ObstructionWitness | None = None,
    steering_summary: SteeringModelContract | None = None,
) -> OperationalLawContract:
    """Create and SHA-256 commit an immutable :class:`OperationalLawContract`."""
    draft = OperationalLawContract(
        kind=kind,
        n_actions=n_actions,
        n_channels=n_channels,
        emitter_mode=emitter_mode,
        channel_roles=channel_roles,
        witness=witness,
        steering_summary=steering_summary,
        sha256="",
    )
    digest = compute_contract_sha256(draft.unsigned_payload())
    return dataclasses.replace(draft, sha256=digest)


def verify_contract_sha256(contract: OperationalLawContract) -> bool:
    """Independently verify that ``contract.sha256`` matches its unsigned payload."""
    if not contract.sha256:
        return False
    expected = compute_contract_sha256(contract.unsigned_payload())
    return contract.sha256 == expected
