"""Regression tests for audited quantum/QAOA, ZXDiagram, Rust kernel, and freeze-pin invariants.

Covers the editable remediation targets in ``apedp_mmlm/quantum_discovery.py`` and
``rust/apedp-kernel/src/rime/high_dim_pde.rs``, and verifies that the three freeze-blocked
targets in this slice (``apedp_dyn/qed/qaoa.py``, ``rust/apedp-vqc/src/lib.rs``, and
``packages/jetflow-video/jetflow_video/model.py``) remain byte-identical to their pinned
benchmark/preregistration digests.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from apedp_dyn.qed.arms import ABSTAINED
from apedp_dyn.qed.objective import Fit
from apedp_dyn.qed.qaoa import QuboRefusal, mask_to_support
from apedp_dyn.qed.tasks import damped_oscillator_task
from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.equivalence import adjudicate_equivalence
from apedp_mmlm.quantum_discovery import (
    MMLMQEDProposer,
    UnsupportedZXOperation,
    ZXDiagram,
    build_sparse_hubo_surrogate,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# 1. MMLMQEDProposer: no brute-force HUBO argmin / top-8 smuggling or 1-bit HC
# ============================================================================


def test_mmlm_qed_proposer_never_prepends_brute_force_argmin_or_top8() -> None:
    """When QAOA draws a single non-optimal bitstring, ONLY that sampled bitstring is scored."""
    task = damped_oscillator_task(seed=11, budget=64)
    probe_obj = task.objective()
    hubo, surrogate_fits = build_sparse_hubo_surrogate(
        probe_obj.evaluate, probe_obj.m, screened_top_k=5, include_cubic=True
    )
    raw_energies = hubo.energies()
    surrogate_mask, _ = hubo.argmin()
    top8_masks = {int(idx) for idx in np.argsort(raw_energies)[:8]}

    # Pick a high-energy mask strictly outside argmin and top-8 HUBO optima.
    non_top8_mask = next(
        mask
        for mask in range(1, raw_energies.size)
        if mask != surrogate_mask and mask not in top8_masks
    )

    class _FixedChoiceRng:
        """Deterministic stand-in returning a single controlled QAOA measurement draw."""

        def choice(self, a: int, size: int, p: np.ndarray) -> np.ndarray:
            assert a == raw_energies.size
            assert size == 1
            assert np.isclose(float(np.sum(p)), 1.0, atol=1e-9)
            return np.array([non_top8_mask], dtype=np.int64)

    objective = task.objective()
    evaluated_supports: list[tuple[int, ...]] = []
    orig_evaluate = objective.evaluate

    def _recording_evaluate(support: Sequence[int]) -> Fit:
        sup_tuple = tuple(sorted(int(i) for i in support))
        evaluated_supports.append(sup_tuple)
        return orig_evaluate(sup_tuple)

    objective.evaluate = _recording_evaluate  # type: ignore[method-assign]

    proposer = MMLMQEDProposer(screened_top_k=5, depth=2, shots=1)
    detail = proposer.run_on_objective(objective, _FixedChoiceRng())  # type: ignore[arg-type]

    # Exactly 1 candidate was scored after the 25 surrogate fits: no argmin, no top-8, no 1-bit HC.
    post_surrogate = evaluated_supports[surrogate_fits:]
    expected_support = mask_to_support(non_top8_mask, objective.m)
    assert detail["surrogate_fits"] == surrogate_fits
    assert detail["candidates_offered"] == 1
    assert detail["unique_sampled"] == 1
    assert post_surrogate == [expected_support]
    assert detail["answer"].support == expected_support

    # The classical brute-force HUBO optimum remains diagnostic-only, never injected.
    expected_diag = [
        objective.library.names[i] for i in mask_to_support(surrogate_mask, objective.m)
    ]
    assert detail["surrogate_optimum_support"] == expected_diag
    assert 0.0 <= detail["probability_of_surrogate_optimum"] <= 1.0


def test_mmlm_qed_proposer_single_shot_scores_exactly_one_sampled_candidate() -> None:
    """End-to-end with a real numpy RNG and shots=1, no extra candidates or local flips are run."""
    task = damped_oscillator_task(seed=11, budget=64)
    proposer = MMLMQEDProposer(screened_top_k=5, depth=2, shots=1)
    result = proposer.run_task(task, seed=7)

    assert result.status == "searched"
    assert result.detail["surrogate_fits"] == 25
    assert result.detail["unique_sampled"] == 1
    assert result.detail["candidates_offered"] == 1
    assert result.evaluations <= 26  # 25 surrogate fits + at most 1 new fit for the single shot
    assert result.best is not None


def test_mmlm_qed_proposer_refuses_invalid_depth_or_shots() -> None:
    with pytest.raises(QuboRefusal, match="depth"):
        MMLMQEDProposer(depth=0)
    with pytest.raises(QuboRefusal, match="depth"):
        MMLMQEDProposer(depth=-2)
    with pytest.raises(QuboRefusal, match="shots"):
        MMLMQEDProposer(shots=0)
    with pytest.raises(QuboRefusal, match="shots"):
        MMLMQEDProposer(shots=-5)


@pytest.mark.parametrize(
    ("screened_top_k", "budget"),
    [
        (5, 24),  # strictly below the 25-fit sparse HUBO cost
        (5, 25),  # exact surrogate cost leaves 0 fits for QAOA candidates
        (1, 11),  # screened_top_k clamps to k=min(2, m)=2 -> needs 1+10+1=12 fits
    ],
)
def test_mmlm_qed_proposer_abstains_without_returning_surrogate_fits_on_tight_budget(
    screened_top_k: int, budget: int
) -> None:
    """When budget cannot score at least one QAOA sample, the proposer abstains with best=None."""
    task = damped_oscillator_task(seed=11, budget=budget)
    proposer = MMLMQEDProposer(screened_top_k=screened_top_k, depth=2, shots=16)
    result = proposer.run_task(task, seed=0)

    assert result.status == ABSTAINED
    assert result.best is None
    assert result.reason
    assert result.evaluations <= budget


# ============================================================================
# 2. ZXDiagram.extract_circuit: len(cross) == 1 guard and edge cases
# ============================================================================


def _three_qubit_double_cross_diagram() -> ZXDiagram:
    """Build a 3-qubit diagram where one Z spider on qubit 0 has TWO cross-wire edges."""
    diag = ZXDiagram(3)
    in0, out0 = diag.add_spider("boundary", 0, 0), diag.add_spider("boundary", 0, 0)
    in1, out1 = diag.add_spider("boundary", 0, 1), diag.add_spider("boundary", 0, 1)
    in2, out2 = diag.add_spider("boundary", 0, 2), diag.add_spider("boundary", 0, 2)
    diag.inputs = {0: in0, 1: in1, 2: in2}
    diag.outputs = {0: out0, 1: out1, 2: out2}

    s0 = diag.add_spider("Z", 0, 0)
    s1 = diag.add_spider("X", 0, 1)
    s2 = diag.add_spider("X", 0, 2)

    diag.add_edge(in0, s0, "plain")
    diag.add_edge(s0, out0, "plain")
    diag.add_edge(in1, s1, "plain")
    diag.add_edge(s1, out1, "plain")
    diag.add_edge(in2, s2, "plain")
    diag.add_edge(s2, out2, "plain")

    # Two cross-wire edges on spider s0 (to both qubit 1 and qubit 2) -> non-circuit-like.
    diag.add_edge(s0, s1, "plain")
    diag.add_edge(s0, s2, "plain")
    return diag


def test_zx_diagram_refuses_spider_with_two_cross_wire_edges() -> None:
    diag = _three_qubit_double_cross_diagram()
    with pytest.raises(UnsupportedZXOperation, match="more than one cross-wire edge"):
        diag.validate()
    with pytest.raises(UnsupportedZXOperation, match="more than one cross-wire edge"):
        diag.extract_circuit()


def test_zx_diagram_extract_circuit_guards_len_cross_ne_1_defensively(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if validate() were bypassed or overridden, extract_circuit refuses len(cross) != 1."""
    diag = _three_qubit_double_cross_diagram()
    monkeypatch.setattr(diag, "validate", lambda: None)
    with pytest.raises(UnsupportedZXOperation, match="2 cross-wire edges; expected 1"):
        diag.extract_circuit()


def test_zx_diagram_extract_circuit_round_trips_single_cross_wire_gates() -> None:
    circuit = Circuit(
        (Gate("h", (0,)), Gate("cx", (0, 1)), Gate("cz", (1, 2)), Gate("t", (2,))),
        num_qubits=3,
    )
    extracted = ZXDiagram.from_circuit(circuit).extract_circuit()
    assert adjudicate_equivalence(circuit, extracted).verdict == "VALID"


# ============================================================================
# 3. Rust apedp-kernel high_dim_pde.rs defensive validation contract
# ============================================================================


def test_rust_high_dim_pde_guards_zero_dims_and_slice_lengths() -> None:
    """Confirm the Rust Jet2/FP/Jet3 operators validate dims, overflow, and lengths before slicing."""
    rust_src = (
        REPO_ROOT / "rust" / "apedp-kernel" / "src" / "rime" / "high_dim_pde.rs"
    ).read_text(encoding="utf-8")

    for fn_name in (
        "pub fn eval_jet2_neural_pde_operator(",
        "pub fn eval_fokker_planck_ou_operator(",
        "pub fn compute_jet3_pde_loss_and_grads(",
    ):
        start = rust_src.index(fn_name)
        body = rust_src[start : start + 1600]
        assert "if m == 0 || d == 0 || h == 0" in body, fn_name
        assert "checked_mul" in body, fn_name
        assert "w1_flat.len() != hd" in body, fn_name
        assert "b1.len() != h" in body, fn_name
        assert "w2.len() != h" in body, fn_name

    assert "fn jet_operators_refuse_zero_dims_and_length_mismatches()" in rust_src


# ============================================================================
# 4. Freeze-blocked files in this slice remain byte-identical to their pins
# ============================================================================


def _sha256(rel_path: str) -> str:
    return hashlib.sha256((REPO_ROOT / rel_path).read_bytes()).hexdigest()


def test_freeze_blocked_quantum_vqc_video_pins_remain_intact() -> None:
    """Pinned qaoa.py, rust/apedp-vqc/src/lib.rs, and jetflow_video/model.py must stay untouched."""
    qed_record = json.loads(
        (REPO_ROOT / "benchmarks" / "equation_discovery" / "qed_001_recovery.json").read_text(
            encoding="utf-8"
        )
    )
    assert _sha256("apedp_dyn/qed/qaoa.py") == qed_record["reproducibility"]["modules"][
        "apedp_dyn/qed/qaoa.py"
    ]

    vqc_record = json.loads(
        (REPO_ROOT / "benchmarks" / "quantum_compilation" / "vqc_native_parity.json").read_text(
            encoding="utf-8"
        )
    )
    assert _sha256("rust/apedp-vqc/src/lib.rs") == vqc_record["reproducibility"][
        "native_source_sha256"
    ]["lib.rs"]

    for digest_name in ("DIGEST-VIDEO-FLOW.json", "DIGEST-VIDEO-HYBRID.json"):
        digest = json.loads(
            (REPO_ROOT / "preregistration" / digest_name).read_text(encoding="utf-8")
        )["sha256"]
        assert (
            _sha256("packages/jetflow-video/jetflow_video/model.py")
            == digest["packages/jetflow-video/jetflow_video/model.py"]
        )
