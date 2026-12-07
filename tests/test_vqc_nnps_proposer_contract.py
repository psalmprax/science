"""The NNPS adapter reads what it is sent, or refuses it; it never bends it into shape.

Added on review (7 December 2026, Claude Fable 5.2). ``verify_nnps_result`` kept the referee in
charge of a well-formed proposal. Three things let that slip:

* its caller could pass the referee's ``tolerance``, and at 10 a wrong candidate was ``VALID``;
* targets given as ``[0.9, 1.2]``, as the text ``"01"`` or as booleans were read as qubits, and
  ``1.0`` or ``True`` passed for the schema version, so the circuit adjudicated was not always
  the one that was sent;
* a candidate had no length limit: two million operations held the caller for 112 seconds.

The operation format is the one the other project writes
(``{"name": ..., "targets": [...]}``, its ``QPhaseResult.to_dict()``), with its diagnostics
beside it; a real result is in ``_REAL_SHAPED_RESULT`` below.
"""
from __future__ import annotations

import inspect
import math
import time
from typing import Any

import pytest

from apedp_dyn.vqc import nnps_proposer
from apedp_dyn.vqc.circuit import Circuit, Gate
from apedp_dyn.vqc.equivalence import adjudicate_equivalence
from apedp_dyn.vqc.nnps_proposer import (
    MAX_CANDIDATE_OPERATIONS,
    REFEREE_TOLERANCE,
    NNPSProposalRefused,
    verify_nnps_result,
)

_REFERENCE = Circuit((Gate("cx", (0, 1)), Gate("t", (1,)), Gate("cx", (0, 1))), num_qubits=3)
_SAME = [
    {"name": "cx", "targets": [0, 1]},
    {"name": "t", "targets": [1]},
    {"name": "cx", "targets": [0, 1]},
]
_WRONG = [{"name": "t", "targets": [0]}]


def _result(operations: Any, **changed: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "proved",
        "num_qubits": 3,
        "operations": operations,
        "proof": {"method": "z3-unsat", "input_bits": 64},
    }
    result.update(changed)
    return result


# ---------------------------------------------------------------- the referee's tolerance
def test_the_loosest_tolerance_is_the_referees_own() -> None:
    default = inspect.signature(adjudicate_equivalence).parameters["tolerance"].default
    assert REFEREE_TOLERANCE == default
    assert inspect.signature(verify_nnps_result).parameters["tolerance"].default == default


@pytest.mark.parametrize("tolerance", [10.0, 2.0, 0.5, 1e-6, 1e-8, REFEREE_TOLERANCE * 1.0000001])
def test_the_caller_cannot_loosen_the_referee(tolerance: float) -> None:
    """At 10 the wrong candidate below used to come out ``VALID``."""
    for operations in (_WRONG, _SAME):
        with pytest.raises(ValueError, match="at most the referee's own"):
            verify_nnps_result(_REFERENCE, _result(operations), tolerance=tolerance)


@pytest.mark.parametrize("tolerance", [0.0, -1e-9, math.nan, math.inf, True, "1e-9", None])
def test_a_tolerance_that_is_no_positive_number_is_refused(tolerance: Any) -> None:
    with pytest.raises(ValueError, match="tolerance must be positive"):
        verify_nnps_result(_REFERENCE, _result(_SAME), tolerance=tolerance)


@pytest.mark.parametrize("tolerance", [REFEREE_TOLERANCE, 1e-10, 1e-12])
def test_the_caller_may_ask_for_a_stricter_comparison(tolerance: float) -> None:
    assert verify_nnps_result(_REFERENCE, _result(_SAME), tolerance=tolerance).semantically_valid
    wrong = verify_nnps_result(_REFERENCE, _result(_WRONG), tolerance=tolerance)
    assert wrong.equivalence.verdict == "INVALID"
    assert not wrong.semantically_valid


# ---------------------------------------------------------------- fields are read, not bent
@pytest.mark.parametrize(
    "operations",
    [
        [{"name": "cx", "targets": [0.9, 1.2]}],
        [{"name": "cx", "targets": [0.0, 1.0]}],
        [{"name": "cx", "targets": "01"}],
        [{"name": "cx", "targets": [False, True]}],
        [{"name": "cx", "targets": ["0", "1"]}],
        [{"name": "cx", "targets": {"0": 0, "1": 1}}],
        [{"name": "x", "targets": 2}],
        [{"name": "x", "targets": None}],
        [{"name": "x"}],
        [{"targets": [2]}],
        [{"name": 7, "targets": [0]}],
        [{"name": None, "targets": [0]}],
        [{"name": ["x"], "targets": [0]}],
        [["x", [2]]],
        ["x 2"],
    ],
    ids=[
        "fractions", "whole floats", "text", "booleans", "numbers as text", "a mapping",
        "a bare number", "none", "no targets", "no name", "name is a number", "name is none",
        "name is a list", "operation is a list", "operation is text",
    ],
)
def test_a_malformed_operation_is_refused_not_read_as_something_near(operations: Any) -> None:
    with pytest.raises(NNPSProposalRefused):
        verify_nnps_result(_REFERENCE, _result(operations))


@pytest.mark.parametrize(
    "extra",
    [
        {"condition": [[0, True]]},
        {"params": [0.25]},
        {"controls": [2]},
        {"power": 3},
        {"inverse": True},
    ],
)
def test_an_operation_with_a_key_the_adapter_does_not_read_is_refused(extra: dict[str, Any]) -> None:
    """Leaving the key out would adjudicate a circuit other than the one that was sent."""
    operations = [{"name": "t", "targets": [1], **extra}]
    with pytest.raises(NNPSProposalRefused, match="does not read"):
        verify_nnps_result(Circuit((Gate("t", (1,)),), num_qubits=3), _result(operations))


@pytest.mark.parametrize(
    "changed",
    [
        {"schema_version": True},
        {"schema_version": 1.0},
        {"schema_version": "1"},
        {"num_qubits": 3.0},
        {"num_qubits": True},
        {"num_qubits": "3"},
        {"status": "PROVED"},
        {"status": True},
        {"proof": {"method": "z3-unsat", "input_bits": 64.0}},
        {"proof": {"method": "z3-unsat", "input_bits": True}},
        {"proof": {"method": "Z3-UNSAT", "input_bits": 64}},
        {"proof": {"method": "z3-unsat"}},
        {"proof": "unsat"},
    ],
)
def test_an_envelope_field_is_the_value_the_contract_names(changed: dict[str, Any]) -> None:
    with pytest.raises(NNPSProposalRefused):
        verify_nnps_result(_REFERENCE, _result(_SAME, **changed))


_REAL_SHAPED_RESULT: dict[str, Any] = {
    "schema_version": 1,
    "status": "proved",
    "num_qubits": 3,
    "operations": [{"name": name, "targets": list(targets)} for name, targets in (
        ("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1)),
    )],
    "proof": {
        "method": "z3-unsat",
        "input_bits": 64,
        "proof": "unsat",
        "domain": "all 64-bit packed states; upper 58 bits are preserved",
    },
    "search": {"rounds": 3, "examples": 17, "elapsed_seconds": 0.42},
    "proposer": "QPhase CEGIS",
}


def test_a_result_shaped_like_the_other_projects_own_is_still_adjudicated() -> None:
    """Its diagnostics beside the fields that are read are provenance, and are left alone."""
    verified = verify_nnps_result(_REFERENCE, _REAL_SHAPED_RESULT)
    assert verified.equivalence.verdict == "VALID"
    assert verified.proof_provenance["domain"].startswith("all 64-bit")
    assert [(op.name, tuple(op.targets)) for op in verified.candidate.ops] == [
        ("cx", (0, 1)), ("t", (1,)), ("cx", (0, 1)),
    ]


def test_a_name_in_capitals_is_the_same_gate() -> None:
    operations = [{"name": item["name"].upper(), "targets": item["targets"]} for item in _SAME]
    assert verify_nnps_result(_REFERENCE, _result(operations)).semantically_valid


# ---------------------------------------------------------------- the length of a candidate
def test_a_candidate_longer_than_the_limit_is_refused_at_once() -> None:
    operations = [{"name": "x", "targets": [2]}] * (MAX_CANDIDATE_OPERATIONS + 1)
    started = time.perf_counter()
    with pytest.raises(NNPSProposalRefused, match="at most"):
        verify_nnps_result(Circuit((), num_qubits=3), _result(operations))
    assert time.perf_counter() - started < 1.0


def test_a_candidate_at_the_limit_is_still_adjudicated() -> None:
    assert MAX_CANDIDATE_OPERATIONS % 2 == 0
    operations = [{"name": "x", "targets": [2]}] * MAX_CANDIDATE_OPERATIONS
    verified = verify_nnps_result(Circuit((), num_qubits=3), _result(operations))
    assert verified.equivalence.verdict == "VALID"  # an even number of X gates is the identity
    assert len(verified.candidate.ops) == MAX_CANDIDATE_OPERATIONS


# ---------------------------------------------------------------- a refusal is short and prompt
def _refusal(operations: Any, **changed: Any) -> tuple[str, float]:
    started = time.perf_counter()
    with pytest.raises(NNPSProposalRefused) as caught:
        verify_nnps_result(Circuit((), num_qubits=3), _result(operations, **changed))
    return str(caught.value), time.perf_counter() - started


def test_a_whole_number_too_long_to_print_is_refused_by_name() -> None:
    """Python will not print a whole number of more than 4,300 digits: the message must not try."""
    message, seconds = _refusal([{"name": "x", "targets": [10**100_000]}])
    assert "unsupported" in message and "more than 12 digits" in message
    assert len(message) < 200 and seconds < 1.0


def test_a_name_of_ten_million_characters_gets_a_one_line_refusal() -> None:
    message, seconds = _refusal([{"name": "x" * 10_000_000, "targets": [0]}])
    assert "unsupported" in message
    assert len(message) < 200 and seconds < 1.0


def test_a_million_targets_are_not_read_through() -> None:
    message, seconds = _refusal([{"name": "x", "targets": list(range(1_000_000))}])
    assert "at most 2 whole numbers" in message and "a list of 1000000" in message
    assert len(message) < 250 and seconds < 1.0


def test_an_operation_with_very_many_keys_names_a_few_of_them() -> None:
    operation: dict[str, Any] = {"name": "x", "targets": [2]}
    operation.update({f"k{i}": i for i in range(100_000)})
    message, seconds = _refusal([operation])
    assert "does not read" in message and "and more" in message
    assert len(message) < 250 and seconds < 1.0


def test_a_status_of_any_length_gets_a_one_line_refusal() -> None:
    message, seconds = _refusal(_SAME, status="p" * 5_000_000)
    assert "not 'proved'" in message
    assert len(message) < 200 and seconds < 1.0


# The ids are given by hand: pytest would print the number to name the test, and Python
# will not print one this long.
@pytest.mark.parametrize("tolerance", [10**400, 10**100_000], ids=["401 digits", "100,001 digits"])
def test_a_tolerance_too_large_for_a_float_is_refused_like_any_other(tolerance: int) -> None:
    """``math.isfinite`` raised ``OverflowError`` here in the first form of this repair."""
    with pytest.raises(ValueError, match="tolerance must be positive") as caught:
        verify_nnps_result(_REFERENCE, _result(_SAME), tolerance=tolerance)
    assert len(str(caught.value)) < 200


def test_the_adapter_names_what_it_holds() -> None:
    assert nnps_proposer.MAX_CANDIDATE_OPERATIONS == 10_000
    assert "tightened by the caller, never loosened" in (nnps_proposer.__doc__ or "")
