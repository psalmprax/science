"""Experimental representation-invariant operational discovery package.

Status: experimental

Provides blind opaque-symbol profiling, contextuality dual-obstruction discovery
with fresh post-commitment exact-rational supermartingale certification,
reset-free factored steering with blind Rivest-Schapire hidden-mode splitting,
an independent epistemic referee, and benchmark/red-team substrate wrappers.

No default route, threshold, or canonical specification file is modified.
"""
from apedp_dyn.operational_discovery.contextuality import (
    ContextualityDiscoveryConfig,
    bron_kerbosch_maximal_cliques,
    check_f2_dual,
    discover_contextuality_contract,
    find_minimal_f2_dual_witness,
    refuse_incompatible_query,
    select_exploration_stake,
    solve_classical_global_assignment,
)
from apedp_dyn.operational_discovery.profiler import (
    ChannelProfile,
    ProfilerConfig,
    ProfileResult,
    profile_substrate,
)
from apedp_dyn.operational_discovery.protocol import (
    ChannelRole,
    ContractKind,
    EmitterMode,
    FreshRoundSubstrate,
    ObstructionWitness,
    OpaqueSubstrate,
    OperationalLawContract,
    Refusal,
    RefusalReason,
    SteeringModelContract,
    SteeringPlan,
    canonical_json,
    compute_contract_sha256,
    freeze_contract,
    substrate_emitter_mode,
    verify_contract_sha256,
)
from apedp_dyn.operational_discovery.referee import (
    ContextualityAuditConfig,
    ContextualityAuditResult,
    SteeringAuditConfig,
    SteeringAuditResult,
    audit_contextuality_contract,
    audit_steering_contract,
    verify_f2_dual,
)
from apedp_dyn.operational_discovery.steering import (
    ModeAutomaton,
    SteeringConfig,
    SteeringModel,
    discover_steering_contract,
    tarjan_scc,
)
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

__all__ = [
    "ChannelProfile",
    "ChannelRole",
    "ChshBellEmitterWorld",
    "ClassicalAdaptiveHVWorld",
    "ContextSignalingFakerWorld",
    "ContextualityAuditConfig",
    "ContextualityAuditResult",
    "ContextualityDiscoveryConfig",
    "ContractKind",
    "DualDecoyTrapWorld",
    "EmitterMode",
    "FreshRoundSubstrate",
    "IrreversibleSinkWorld",
    "MerminPeresStabilizerWorld",
    "ModeAutomaton",
    "NoisyMerminPeresWorld",
    "ObstructionWitness",
    "OpaqueSubstrate",
    "OperationalLawContract",
    "ProfileResult",
    "ProfilerConfig",
    "Refusal",
    "RefusalReason",
    "SBoxReflexiveSteeringWorld",
    "SteeringAuditConfig",
    "SteeringAuditResult",
    "SteeringConfig",
    "SteeringModel",
    "SteeringModelContract",
    "SteeringPlan",
    "audit_contextuality_contract",
    "audit_steering_contract",
    "bron_kerbosch_maximal_cliques",
    "canonical_json",
    "check_f2_dual",
    "compute_contract_sha256",
    "discover_contextuality_contract",
    "discover_steering_contract",
    "find_minimal_f2_dual_witness",
    "freeze_contract",
    "profile_substrate",
    "refuse_incompatible_query",
    "select_exploration_stake",
    "solve_classical_global_assignment",
    "substrate_emitter_mode",
    "tarjan_scc",
    "verify_contract_sha256",
    "verify_f2_dual",
]
