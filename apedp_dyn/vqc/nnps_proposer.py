"""Experimental adapter boundary for NNPS CNOT-dihedral circuit proposals.

NNPS is a proposer only. Its CEGIS/Z3 certificate is recorded as provenance;
APEDP's independent VQC unitary referee checks the candidate again.
No promotion or default-route change occurs here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.equivalence import EquivalenceReport, adjudicate_equivalence


class NNPSProposalRefused(ValueError):
    """The external proposal is outside the adapter's frozen input contract."""


@dataclass(frozen=True)
class NNPSVerification:
    candidate: Circuit
    equivalence: EquivalenceReport
    proof_provenance: Mapping[str, Any]

    @property
    def semantically_valid(self) -> bool:
        return self.equivalence.verdict == "VALID"


_SUPPORTED = {
    ("x", (0,)),
    ("x", (1,)),
    ("x", (2,)),
    ("cx", (0, 1)),
    ("cx", (0, 2)),
    ("cx", (1, 0)),
    ("cx", (1, 2)),
    ("cx", (2, 0)),
    ("cx", (2, 1)),
    ("t", (0,)),
    ("t", (1,)),
    ("t", (2,)),
    ("tdg", (0,)),
    ("tdg", (1,)),
    ("tdg", (2,)),
}


def verify_nnps_result(
    reference: Circuit,
    payload: Mapping[str, Any],
    *,
    tolerance: float = 1e-9,
) -> NNPSVerification:
    """Parse a proved NNPS result and independently adjudicate its VQC unitary.

    The external proof is not trusted as the acceptance decision. A malformed
    proof envelope is refused; a well-formed proposal is always passed through
    APEDP's own VQC equivalence referee, whose VALID/INVALID/UNRESOLVED result
    remains authoritative for this adapter.
    """
    if not isinstance(payload, Mapping):
        raise NNPSProposalRefused("NNPS result must be a mapping")
    if payload.get("schema_version") != 1:
        raise NNPSProposalRefused("unsupported NNPS result schema version")
    if payload.get("status") != "proved":
        raise NNPSProposalRefused(
            f"NNPS proposal status is {payload.get('status')!r}, not 'proved'"
        )
    proof = payload.get("proof")
    if not isinstance(proof, Mapping):
        raise NNPSProposalRefused("proved result has no proof metadata")
    if proof.get("method") != "z3-unsat" or proof.get("input_bits") != 64:
        raise NNPSProposalRefused("expected a full 64-bit Z3-UNSAT certificate")
    if reference.num_qubits != 3 or payload.get("num_qubits") != 3:
        raise NNPSProposalRefused("this NNPS adapter is scoped to exactly three qubits")

    for index, operation in enumerate(reference.ops):
        if not isinstance(operation, Gate):
            raise NNPSProposalRefused(f"reference operation {index} is not a unitary gate")
        if operation.condition or operation.params:
            raise NNPSProposalRefused(f"reference operation {index} is conditional or parameterised")
        spec = (operation.name.lower(), tuple(operation.targets))
        if spec not in _SUPPORTED:
            raise NNPSProposalRefused(f"reference operation {index} is outside CNOT-dihedral scope: {spec}")

    raw_operations = payload.get("operations")
    if not isinstance(raw_operations, list):
        raise NNPSProposalRefused("NNPS result has no operations list")
    operations = []
    for index, item in enumerate(raw_operations):
        if not isinstance(item, Mapping):
            raise NNPSProposalRefused(f"candidate operation {index} is not an object")
        try:
            name = str(item["name"]).lower()
            targets = tuple(int(value) for value in item["targets"])
        except (KeyError, TypeError, ValueError) as error:
            raise NNPSProposalRefused(f"malformed candidate operation {index}") from error
        if (name, targets) not in _SUPPORTED:
            raise NNPSProposalRefused(f"candidate operation {index} is unsupported: {(name, targets)}")
        operations.append(Gate(name, targets))

    candidate = Circuit(
        tuple(operations),
        num_qubits=3,
        metadata={
            "proposer": "NNPS CNOT-dihedral CEGIS",
            "external_proof": "Z3 UNSAT over 64-bit packed states",
        },
    )
    candidate.validate()
    report = adjudicate_equivalence(reference, candidate, tolerance=tolerance, provenance={
        "proposal_source": "NNPS",
        "external_proof_method": "z3-unsat",
        "external_proof_input_bits": 64,
        "independent_referee": "APEDP VQC adjudicate_equivalence",
    })
    return NNPSVerification(candidate, report, dict(proof))
