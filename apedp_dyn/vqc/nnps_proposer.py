"""Experimental adapter boundary for NNPS CNOT-dihedral circuit proposals.

NNPS is a proposer only. Its CEGIS/Z3 certificate is recorded as provenance;
APEDP's independent VQC unitary referee checks the candidate again.
No promotion or default-route change occurs here.

What is read here is refused or adjudicated, never bent into shape. Three rules
hold that for the whole class (added on review, 7 December 2026, after a wrong
candidate came out ``VALID`` when the caller passed ``tolerance=10``, targets
given as ``[0.9, 1.2]`` or as the text ``"01"`` were read as qubits 0 and 1, and
a candidate of two million operations held the caller for 112 seconds):

* **The referee's tolerance can be tightened by the caller, never loosened.**
  The largest value accepted is the referee's own default.
* **A field is the value the contract names, or the proposal is refused.** ``1``
  is not ``True`` and not ``1.0``; a target is a whole number in a list; a name
  is text. An operation that carries a key this adapter does not read (a
  condition, a parameter) is refused, because leaving the key out would
  adjudicate a different circuit from the one that was sent.
* **A candidate has a length limit** (``MAX_CANDIDATE_OPERATIONS``), and so has
  everything a refusal looks at or quotes: a name longer than any supported name,
  more targets than any supported gate takes, or a third key in an operation is
  refused before it is read through, and a refusal's message describes a value
  from outside in a few words. A name of ten million characters or an operation
  with a million keys is turned away in milliseconds, with a message of one line.

Keys beside the ones read, at the top of the result and in its proof block, are
provenance (the search's own diagnostics) and are left alone.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from typing import Any

from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.equivalence import EquivalenceReport, adjudicate_equivalence


class NNPSProposalRefused(ValueError):
    """The external proposal is outside the adapter's frozen input contract."""


#: The referee's own tolerance, read from its signature so that the two cannot drift
#: apart. It is the loosest comparison this adapter will ask the referee for.
REFEREE_TOLERANCE: float = inspect.signature(adjudicate_equivalence).parameters["tolerance"].default

#: The most operations a candidate may have. The referee multiplies one 8 by 8 matrix
#: for each, about 56 microseconds, so this many take about half a second. Any
#: three-qubit CNOT-dihedral unitary needs far fewer.
MAX_CANDIDATE_OPERATIONS = 10_000

_OPERATION_KEYS = frozenset({"name", "targets"})


def _is(value: object, expected: object) -> bool:
    """True for the very value the contract names: ``1`` is not ``True`` and not ``1.0``."""
    return type(value) is type(expected) and bool(value == expected)


def _brief(value: object) -> str:
    """A value from outside, in a few words, for a refusal's message.

    Never the value's full text: a name can be megabytes long, and Python refuses to
    print a whole number of more than 4,300 digits at all.
    """
    if value is None or isinstance(value, (bool, float)):
        return repr(value)
    if isinstance(value, int):
        return repr(value) if -(10**12) < value < 10**12 else "a whole number of more than 12 digits"
    if isinstance(value, str):
        return repr(value[:40]) + (" and more" if len(value) > 40 else "")
    if isinstance(value, (list, tuple, Mapping)):
        return f"a {type(value).__name__} of {len(value)}"
    return f"a {type(value).__name__}"


@dataclass(frozen=True)
class NNPSVerification:
    candidate: Circuit
    equivalence: EquivalenceReport
    proof_provenance: Mapping[str, Any]

    @property
    def semantically_valid(self) -> bool:
        return self.equivalence.verdict == "VALID"


#: The gates a CNOT-dihedral proposal may use on three qubits. The two bounds below are
#: read from it, so nothing longer than a supported name or wider than a supported gate
#: is ever read through.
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


_LONGEST_NAME = max(len(name) for name, _targets in _SUPPORTED)
_MOST_TARGETS = max(len(targets) for _name, targets in _SUPPORTED)


def verify_nnps_result(
    reference: Circuit,
    payload: Mapping[str, Any],
    *,
    tolerance: float = REFEREE_TOLERANCE,
) -> NNPSVerification:
    """Parse a proved NNPS result and independently adjudicate its VQC unitary.

    The external proof is not trusted as the acceptance decision. A malformed
    proof envelope is refused; a well-formed proposal is always passed through
    APEDP's own VQC equivalence referee, whose VALID/INVALID/UNRESOLVED result
    remains authoritative for this adapter.

    ``tolerance`` may be smaller than the referee's default, for a stricter
    comparison. A larger one is a ``ValueError``: a proposer's side of the
    boundary does not get to widen what the referee accepts.
    """
    # NaN and infinity fail the comparison by themselves; a whole number of any size compares
    # exactly, where converting it to a float first could overflow.
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, float))
        or not 0.0 < tolerance <= REFEREE_TOLERANCE
    ):
        raise ValueError(
            f"tolerance must be positive and at most the referee's own {REFEREE_TOLERANCE:g}, "
            f"got {_brief(tolerance)}"
        )
    if not isinstance(payload, Mapping):
        raise NNPSProposalRefused("NNPS result must be a mapping")
    if not _is(payload.get("schema_version"), 1):
        raise NNPSProposalRefused("unsupported NNPS result schema version")
    if not _is(payload.get("status"), "proved"):
        raise NNPSProposalRefused(
            f"NNPS proposal status is {_brief(payload.get('status'))}, not 'proved'"
        )
    proof = payload.get("proof")
    if not isinstance(proof, Mapping):
        raise NNPSProposalRefused("proved result has no proof metadata")
    if not _is(proof.get("method"), "z3-unsat") or not _is(proof.get("input_bits"), 64):
        raise NNPSProposalRefused("expected a full 64-bit Z3-UNSAT certificate")
    if reference.num_qubits != 3 or not _is(payload.get("num_qubits"), 3):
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
    if len(raw_operations) > MAX_CANDIDATE_OPERATIONS:
        raise NNPSProposalRefused(
            f"candidate has {len(raw_operations)} operations; "
            f"at most {MAX_CANDIDATE_OPERATIONS} are adjudicated"
        )
    operations = []
    for index, item in enumerate(raw_operations):
        if not isinstance(item, Mapping):
            raise NNPSProposalRefused(f"candidate operation {index} is not an object")
        # A few keys are looked at, however many there are.
        unread = [key for key in islice(item, len(_OPERATION_KEYS) + 3) if key not in _OPERATION_KEYS][:3]
        if unread:
            raise NNPSProposalRefused(
                f"candidate operation {index} carries {', '.join(_brief(key) for key in unread)}"
                f"{' and more' if len(item) > len(_OPERATION_KEYS) + len(unread) else ''}, which this "
                "adapter does not read; adjudicating without it would judge a different circuit"
            )
        raw_name, raw_targets = item.get("name"), item.get("targets")
        if (
            not isinstance(raw_name, str)
            or not isinstance(raw_targets, (list, tuple))
            or len(raw_targets) > _MOST_TARGETS
            or not all(type(value) is int for value in raw_targets)
        ):
            raise NNPSProposalRefused(
                f"malformed candidate operation {index}: a name is text and targets are a list of "
                f"at most {_MOST_TARGETS} whole numbers, got {_brief(raw_name)} on {_brief(raw_targets)}"
            )
        if len(raw_name) > _LONGEST_NAME:
            raise NNPSProposalRefused(
                f"candidate operation {index} is unsupported: {_brief(raw_name)}"
            )
        name, targets = raw_name.lower(), tuple(raw_targets)
        if (name, targets) not in _SUPPORTED:
            raise NNPSProposalRefused(
                f"candidate operation {index} is unsupported: {_brief(name)} on "
                f"{', '.join(_brief(value) for value in targets) or 'no qubit'}"
            )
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
