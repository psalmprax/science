"""APEDP-MMLM: Multi-Mathematical Language Model Research Package & Quantum Circuit Discovery.

Status: experimental

Direction (owner, 2026-11-19): MMLM is the project's route from language to science.
Track S (`apedp_mmlm.equation_language`) applies the engines to the language of
equations and feeds the discovery search as a prior; it is the track with a measured
result. Tracks A-C (text) have no committed evaluation on real text, and none of their
language-modelling hypotheses is claimed as shown.

Provides the three-track Multi-Mathematical Language Model research architecture
and the Quantum-Reach MMLM Circuit Discovery subsystem:
  - Track A (`NonNeuralMMLM_A0`): Pure non-neural mathematical language modeling
    using weighted finite-state automata, trainable 1D Tensor Trains / Tree Tensor
    Networks, explicit dynamical state transitions, Koopman spectral projection,
    hypergraph / VSA associative memory, symbolic rewriting, and energy-guided decoding.
  - Track B (`HybridMMLM_B0`): Ablation-governed mathematical hybrid introducing
    optional continuous semantic encoders and syntax-aware Tree Tensor Network
    hierarchy only where quantitative ablations prove net benefit.
  - Track C (`AttentionFreeMMLM_C0`): Attention-free Transformer replacement
    combining selective state-space dynamics, hierarchical tensor memory, and
    speculative energy rescoring.
  - Quantum Discovery (`apedp_mmlm.quantum_discovery`): Local Complementation +
    symplectic CX graph-state synthesis, general stabilizer tableau synthesis,
    commutation-aware Clifford rewriting, DAG front-layer lookahead routing,
    fault-tolerant `invsqrt` / `dqi` / `dfthcsos` proposers, sparse cubic HUBO
    + Koopman QAOA equation discovery, and differentiable-circuit trajectory
    equation discovery with parameter-shift derivatives.
"""
from apedp_mmlm.engines import (
    BayesianLanguageEngine,
    BPEMMLMTokenizer,
    DynamicalContextEngine,
    EnergyBreakdown,
    EnergyCandidateEvaluator,
    FrozenHypothesis,
    HypergraphKnowledgeEngine,
    KoopmanOperatorEngine,
    MMLMAdjudicationReceipt,
    MMLMEpistemicAdjudicator,
    MMLMResearchSpecification,
    MMLMTokenizer,
    ProbabilisticCircuitEngine,
    SpeculativeEnergyDecoder,
    SymbolicRewriteEngine,
    TensorTrainMemoryEngine,
    TreeTensorNetworkMemoryEngine,
    VectorSymbolicEngine,
    WeightedAutomatonEngine,
    default_frozen_hypotheses,
)
from apedp_mmlm.models import (
    AblationComparisonReport,
    AttentionFreeMMLM_C0,
    BenchmarkMetrics,
    HybridAblationConfig,
    HybridMMLM_B0,
    Milestone1BenchmarkSuite,
    Milestone1SummaryReport,
    MMLMBenchmarkDataset,
    NonNeuralMMLM_A0,
    RecurrentBaseline,
    SSMBaseline,
    TransformerBaseline,
)
from apedp_mmlm.quantum_discovery import (
    DfthcsosBankingProposal,
    DQIScheduleProposal,
    HigherOrderSurrogate,
    InvSqrtPrecisionProposal,
    MMLMDfthcsosOptimizer,
    MMLMDQIScheduleOptimizer,
    MMLMInvSqrtProposer,
    MMLMQEDProposer,
    MMLMQEDProposerV2,
    ZXDiagram,
    build_sparse_hubo_surrogate,
    mmlm_clifford_search,
    mmlm_resource_score,
    mmlm_zx_t_count,
    optimize_clifford_plus_t_zx,
    place_with_dag_lookahead,
    propose_mmlm_clifford_rewrites,
    synthesize_any_target_mmlm,
    synthesize_graph_state_mmlm,
    synthesize_stabilizer_target_mmlm,
)

from apedp_mmlm.differentiable_qed import (
    DifferentiableQuantumCandidateProposer,
    DifferentiableQuantumEquationProposer,
    DifferentiableQuantumFunction,
    DifferentiableQuantumTrajectoryCandidateProposer,
    DifferentiableQuantumTrajectoryEquationProposer,
)

from apedp_mmlm.classical_qed import (
    RandomFourierTrajectoryEquationProposer,
    RandomFourierTrajectoryModel,
)

__all__ = [
    "AblationComparisonReport",
    "AttentionFreeMMLM_C0",
    "BPEMMLMTokenizer",
    "BayesianLanguageEngine",
    "BenchmarkMetrics",
    "DQIScheduleProposal",
    "DifferentiableQuantumCandidateProposer",
    "DifferentiableQuantumEquationProposer",
    "DifferentiableQuantumFunction",
    "DifferentiableQuantumTrajectoryCandidateProposer",
    "DifferentiableQuantumTrajectoryEquationProposer",
    "DfthcsosBankingProposal",
    "DynamicalContextEngine",
    "EnergyBreakdown",
    "EnergyCandidateEvaluator",
    "FrozenHypothesis",
    "HigherOrderSurrogate",
    "HybridAblationConfig",
    "HybridMMLM_B0",
    "HypergraphKnowledgeEngine",
    "InvSqrtPrecisionProposal",
    "KoopmanOperatorEngine",
    "MMLMAdjudicationReceipt",
    "MMLMBenchmarkDataset",
    "MMLMDQIScheduleOptimizer",
    "MMLMDfthcsosOptimizer",
    "MMLMEpistemicAdjudicator",
    "MMLMInvSqrtProposer",
    "MMLMQEDProposer",
    "MMLMQEDProposerV2",
    "MMLMResearchSpecification",
    "MMLMTokenizer",
    "Milestone1BenchmarkSuite",
    "Milestone1SummaryReport",
    "NonNeuralMMLM_A0",
    "ProbabilisticCircuitEngine",
    "RandomFourierTrajectoryEquationProposer",
    "RandomFourierTrajectoryModel",
    "RecurrentBaseline",
    "SSMBaseline",
    "SpeculativeEnergyDecoder",
    "SymbolicRewriteEngine",
    "TensorTrainMemoryEngine",
    "TransformerBaseline",
    "TreeTensorNetworkMemoryEngine",
    "VectorSymbolicEngine",
    "WeightedAutomatonEngine",
    "ZXDiagram",
    "build_sparse_hubo_surrogate",
    "default_frozen_hypotheses",
    "mmlm_clifford_search",
    "mmlm_resource_score",
    "mmlm_zx_t_count",
    "optimize_clifford_plus_t_zx",
    "place_with_dag_lookahead",
    "propose_mmlm_clifford_rewrites",
    "synthesize_any_target_mmlm",
    "synthesize_graph_state_mmlm",
    "synthesize_stabilizer_target_mmlm",
]
