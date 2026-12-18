"""APEDP's independent adjudication boundary for NNPS proposals."""

import pytest

from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.nnps_proposer import NNPSProposalRefused, verify_nnps_result


def _payload(operations, status="proved"):
    return {
        "schema_version": 1,
        "status": status,
        "num_qubits": 3,
        "operations": operations,
        "proof": {
            "method": "z3-unsat",
            "input_bits": 64,
            "domain": "all 64-bit packed states; upper 58 bits are preserved",
        },
    }


def test_nnps_result_is_rechecked_by_independent_vqc_unitary_referee():
    reference = Circuit(
        (Gate("x", (2,)), Gate("t", (0,)), Gate("cx", (0, 1))),
        num_qubits=3,
    )
    payload = _payload([
        {"name": "x", "targets": [2]},
        {"name": "t", "targets": [0]},
        {"name": "cx", "targets": [0, 1]},
    ])

    result = verify_nnps_result(reference, payload)
    assert result.equivalence.verdict == "VALID"
    assert result.semantically_valid
    assert result.equivalence.resources["provenance"]["independent_referee"] == (
        "APEDP VQC adjudicate_equivalence"
    )


def test_external_proof_does_not_override_a_wrong_candidate():
    reference = Circuit(
        (Gate("x", (2,)), Gate("t", (0,))),
        num_qubits=3,
    )
    payload = _payload([{"name": "x", "targets": [2]}])

    result = verify_nnps_result(reference, payload)
    assert result.equivalence.verdict == "INVALID"
    assert not result.semantically_valid


@pytest.mark.parametrize(
    "payload",
    [
        _payload([], status="unresolved-timeout"),
        {**_payload([]), "proof": {"method": "sampled-only", "input_bits": 64}},
        {**_payload([]), "schema_version": 2},
        {**_payload([]), "num_qubits": 4},
    ],
)
def test_incomplete_or_out_of_scope_proposal_is_refused(payload):
    reference = Circuit((), num_qubits=3)
    with pytest.raises(NNPSProposalRefused):
        verify_nnps_result(reference, payload)


def test_reference_must_be_in_the_exact_cnot_dihedral_subset():
    reference = Circuit((Gate("h", (0,)),), num_qubits=3)
    with pytest.raises(NNPSProposalRefused):
        verify_nnps_result(reference, _payload([{"name": "h", "targets": [0]}]))
