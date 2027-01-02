"""Cross-check the small contracts on which the larger evidence replay depends."""

import pytest

from apedp_dyn import adaptive_affine_certificate as adaptive
from apedp_dyn import affine_quotient_certificate as quotient
from apedp_dyn import fixed_affine_certificate as fixed
from apedp_dyn import omega_chart_certificate as chart
from apedp_dyn import omega_clean_projection_certificate as clean
from apedp_dyn import omega_evidence_registry as registry
from apedp_dyn import omega_invariant_models as models
from apedp_dyn import omega_nonlinear_certificate as nonlinear
from apedp_dyn import omega_packet_certificate as packet
from apedp_dyn import omega_panel_certificate as panel
from apedp_dyn import omega_partial_field_certificate as completion
from apedp_dyn import omega_pebble_certificate as pebble
from apedp_dyn import omega_qdc_fault_execution as fault
from apedp_dyn import omega_quantum_accounting as accounting
from apedp_dyn import omega_rectification_certificate as repair
from apedp_dyn import omega_syndrome_index_certificate as syndrome
from apedp_dyn import omega_tower_certificate as tower
from apedp_dyn import omega_trace_certificate as trace
from apedp_dyn import omega_virtual_certificate as virtual
from apedp_dyn import omega_xag_certificate as xag
from apedp_dyn import phase_mask_certificate as phase


def test_span_and_impossible_adapters():
    for mask in range(8):
        rows = [3, 5]
        assert (
            quotient._member(mask, quotient._basis(rows))
            == (fixed._reduce(mask, fixed._span(rows)) == 0)
            == (mask in {0, 3, 5, 6})
        )
    invalid = {"width": 2, "initial_constraints": {}, "final_constraints": {}}
    with pytest.raises(AssertionError):
        adaptive.verify_adaptive_affine(1, [], [], invalid)


def test_signed_boolean_contracts():
    assert clean.certify()["assignments"] > 0
    x = virtual.var(0)
    assert virtual.mul(x, x) == x
    assert virtual.xor(x, x) == virtual.ZERO
    assert xag.nonlinear_rank(2, [0b1000, 0b0111]) == 1
    assert xag.nonlinear_rank(2, [0b0110]) == 0
    with pytest.raises(ValueError, match="certificate bound"):
        pebble.verify(1, [], [], 1, {})
    with pytest.raises(ValueError, match="incomplete graph"):
        nonlinear.check_distances(2, {(0, 1, 2, 3): (0, 0)})
    with pytest.raises(ValueError, match="unused parity"):
        phase.lower_parity(["BIT_STORE0 b2"], 2, 2)


def test_duplicate_packet_slot_and_invalid_projection():
    bad = {"slots": [0, 0], "relations": []}
    with pytest.raises(ValueError, match="slot count"):
        chart.chart(bad, 2, 2)
    with pytest.raises(ValueError, match="slot count"):
        packet.verify_packets(2, {}, [], {"width": 2, "initial": bad})
    with pytest.raises(ValueError, match="projection rows"):
        trace.verify_projection([[1]], [1, 1], [])


def test_field_provenance_and_arithmetic():
    cache = registry.FieldEvidence()

    def refuse(_):
        raise ValueError("unverified")

    for _ in range(2):
        with pytest.raises(ValueError, match="unverified"):
            cache.certify([[1]], refuse)
    assert cache.hits == 0
    for a in range(1, 8):
        inv = tower.inverse(a, 3)
        assert tower.product(a, inv, 3) == syndrome.multiplicative(a, inv, 11) == 1
    with pytest.raises(ValueError, match="observations"):
        completion.verify_completion([[1]], {"status": "CANDIDATE_COMPLETION"}, 0)
    with pytest.raises(ValueError, match="edit budget"):
        repair.verify_repair([[1]], {"status": "CANDIDATE_REPAIR", "edits": [[0, 0, 1, 0]]}, 0)


def test_minimum_panel_and_fault_accounting():
    probes = [{"intervals": [(0, 1), (2, 3)], "cost": i} for i in [3, 1]]
    answer = {"selected": [1], "cost": 1, "unseparable": [], "distinguished": 1}
    assert panel.verify_panel([0, 1], probes, answer)["cost"] == 1
    assert fault.scalar(1, [("H", 0), ("H", 0)], 0, 0, 1) == (0, 1, 0)
    assert accounting.repetition_error(0.1) == pytest.approx(0.028)
    assert models.validate_dissipative([0] * 10)
    assert not models.validate_dissipative([1] + [0] * 9)


def test_typed_chart_preserves_signed_state_and_reconstruction() -> None:
    raw = {"slots": [0], "relations": [(1, [])]}
    source = [("X", (0,), None, None)]
    candidate = {
        "width": 1,
        "source_steps": 1,
        "complete": True,
        "initial": raw,
        "final": raw,
        "operations": source,
        "trace": [("gate", 0, 1, None)],
        "cuts": [],
        "source_costed": 0,
        "emitted_costed": 0,
        "entry_decode_costed": 0,
        "exit_decode_costed": 0,
        "pivots": 0,
        "nonlinear_steps": 0,
    }
    assert chart.verify_chart(2, {1: []}, source, candidate)["complete"] is True
    virtual_candidate = {
        "omitted": 1,
        "width": 1,
        "physical_to_original": [0],
        "initial": [],
        "operations": source,
        "trace": [(1, None)],
        "final": [],
    }
    assert virtual.verify_virtual(2, [], source, virtual_candidate)["status"] == "EXACT_ON_ENTRY_RELATION"
    assert chart.verify_decoder(2, {1: [1]}, [("CX", (0, 1), None, None)])["costed"] == 0
    assert chart.verify_monomial(2, source + source, [])["status"] == "EXACT_ARBITRARY_INPUT"
    with pytest.raises(ValueError, match="phase mismatch"):
        chart.verify_chart(2, {1: []}, source, {**candidate, "operations": [("Z", (0,), None, None)]})


def test_typed_chart_requires_explicit_nullable_cost_fields() -> None:
    raw = {"slots": [0, 1, 2], "relations": [(3, [0b111])]}
    candidate = {
        "width": 3,
        "source_steps": 0,
        "complete": True,
        "initial": raw,
        "final": raw,
        "operations": [],
        "trace": [],
        "cuts": [],
        "source_costed": 0,
        "emitted_costed": 0,
        "entry_decode_costed": None,
        "exit_decode_costed": None,
        "pivots": 0,
        "nonlinear_steps": 0,
    }
    assert chart.verify_chart(4, {3: [0b111]}, [], candidate)["exit_decode_costed"] is None
    missing = {key: value for key, value in candidate.items() if key != "exit_decode_costed"}
    with pytest.raises(ValueError, match="cost/accounting mismatch"):
        chart.verify_chart(4, {3: [0b111]}, [], missing)
