"""Tests for observation-safe search trace persistence."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace

_COMPLETE_PROVENANCE = {
    "row_count": 100,
    "input_names": ["a", "b"],
    "input_count": 2,
    "noise_model": "relative",
    "seed": 0,
    "confirmation_budget_rows": 30,
    "candidate_limit": 12,
    "run_budget_policy": "caller_unspecified",
    "run_budget_cpu_seconds": None,
    "run_budget_wall_seconds": None,
    "development_data_sha256": "1" * 64,
    "first_pass_grammar_sha256": "2" * 64,
    "first_pass_grammar": {
        "binary_operators": ["*", "+", "-", "/"],
        "unary_operators": ["cos", "exp", "inv", "log", "sin", "sq", "sqrt"],
        "max_complexity": 6,
        "implementation_sha256": "2" * 64,
    },
    "search_implementation_sha256": "3" * 64,
    "trace_implementation_sha256": "4" * 64,
    "confirmation_pool_sha256": "5" * 64,
    "confirmation_pool_row_count": 100,
    "confirmation_pool_column_count": 2,
    "dataset_id": "synthetic-trace-test",
    "split_id": "dev-pool-v1",
    "dataset_version": "fixture-v1",
    "source_revision": "a" * 40,
    "runtime_python": "3.12.0",
    "runtime_platform": "linux-test",
    "runtime_numpy": "2.0.0",
    "runtime_pandas": "2.2.0",
    "runtime_scipy": "1.14.0",
    "runtime_sympy": "1.13.0",
}

def _emit_complete_run_started(trace, **fields):
    provenance = dict(_COMPLETE_PROVENANCE)
    provenance.update(fields)
    trace.emit("run_started", **provenance)



def test_trace_sequences_events_and_appends_jsonl(tmp_path):
    path = tmp_path / "nested" / "search.jsonl"
    trace = SearchTrace(path, run_id="run-001")

    trace.emit("run_started", row_count=100, input_count=3, seed=7)
    trace.emit("candidate_received", proposer_id="test", candidate_id="c-1", formula="x0 + x1")

    assert [event["sequence"] for event in trace.events] == [0, 1]
    assert all(event["run_id"] == "run-001" for event in trace.events)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == trace.events
    assert records[1]["formula"] == "x0 + x1"


def test_trace_rejects_raw_observation_fields_at_any_depth():
    trace = SearchTrace()

    with pytest.raises(ValueError, match="raw observation"):
        trace.emit("bad", context={"candidate": "x0", "target_values": [1.0, 2.0]})

    assert trace.events == []


def test_trace_normalizes_non_finite_diagnostics_and_rejects_unknown_objects():
    trace = SearchTrace()

    trace.emit("diagnostic", score=float("nan"), nested={"error": float("inf")})
    assert trace.events[0]["score"] is None
    assert trace.events[0]["nested"]["error"] is None

    with pytest.raises(ValueError, match="supported scalar/container"):
        trace.emit("bad", payload=object())

    trace.emit("good", score=0.25)
    assert trace.events[1]["sequence"] == 1

def test_trace_blocks_normalized_raw_data_aliases_and_reserved_field_overrides():
    trace = SearchTrace()
    for payload in (
        {"rawValues": [1.0, 2.0]},
        {"feature_matrix": [[1.0, 2.0]]},
        {"response-values": [1.0, 2.0]},
        {"nested": {"raw_targets": [1.0]}},
    ):
        with pytest.raises(ValueError, match="raw observation"):
            trace.emit("unsafe", payload=payload)
    with pytest.raises(ValueError, match="reserved fields"):
        trace.emit("forged", sequence=99)
    assert trace.events == []


def test_trace_events_are_deep_copied():
    trace = SearchTrace()
    trace.emit("metadata", nested={"items": [1, 2]})
    exposed = trace.events
    exposed[0]["nested"]["items"][0] = 999
    assert trace.events[0]["nested"]["items"] == [1, 2]


def test_trace_auditor_reconstructs_ordered_pool_and_requires_terminal_outcomes():
    from apedp_dyn.discovery_l2.search_trace import audit_search_trace

    trace = SearchTrace(run_id="audited-run")
    _emit_complete_run_started(trace, search_id="case-1")
    trace.emit(
        "candidate_received", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_mapped_and_polished", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="proposal-1",
        candidate_id="fit-1", formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("contrast_started", candidate_ids=["fit-1"], candidate_count=1, rows_budget=30)
    trace.emit(
        "contrast_completed", verdict="unique", survivor_candidate_id="fit-1",
        equivalent_candidate_ids=[], not_comparable_candidate_ids=[],
        rejected_candidate_id=None, unresolved_equivalent_candidate_ids=[],
        eliminated_count=0, eliminated_candidates=[], survivor_fit={},
        rows_read=0, design_sha256=__import__("hashlib").sha256().hexdigest(),
    )
    trace.emit(
        "candidate_final_outcome", candidate_id="fit-1", outcome="selected",
        method="contrast", selected=True,
    )
    trace.emit("search_completed", action="confirmed", selected_candidate_id="fit-1")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["valid"] and audit["complete"]
    assert audit["reconstructed_pool"] == [{
        "pool_rank": 0, "candidate_id": "fit-1", "source": "search",
        "source_candidate_id": "proposal-1", "proposer_id": "p", "formula": "a + b",
        "formula_size": None, "parameter_count": None,
        "development_relative_error": None,
    }]
    assert audit["candidate_proposals_received"] == 1
    assert audit["candidate_proposals_with_terminal_event"] == 1


def test_trace_auditor_never_calls_an_open_lifecycle_complete():
    from apedp_dyn.discovery_l2.search_trace import audit_search_trace

    trace = SearchTrace(run_id="interrupted-run")
    _emit_complete_run_started(trace)
    trace.emit("candidate_received", proposer_id="p", candidate_id="proposal-1", formula="a + b")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] and not audit["complete"]
    assert audit["candidate_proposals_with_terminal_event"] == 0
    assert audit["warnings"]


def test_trace_auditor_rejects_non_reconstructible_candidate_pool():
    from apedp_dyn.discovery_l2.search_trace import audit_search_trace

    trace = SearchTrace(run_id="bad-pool")
    trace.emit("run_started")
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="one",
        candidate_id="fit-1", formula="a", source="search", pool_rank=1,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("candidate_final_outcome", candidate_id="fit-1", outcome="selected")
    trace.emit("search_completed")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert not audit["valid"]
    assert any("ranks" in error for error in audit["errors"])

def test_trace_hash_chain_is_verified_and_detects_payload_mutation():
    trace = SearchTrace(run_id="hash-chain")
    _emit_complete_run_started(trace, seed=3)
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["chain_verified"] is True

    changed = trace.events
    changed[0]["seed"] = 4
    tampered = audit_search_trace(changed)
    assert tampered["status"] == "INVALID"
    assert tampered["chain_verified"] is False
    assert any("event hash" in error for error in tampered["errors"])


def test_trace_auditor_rechecks_raw_observation_guard_on_loaded_events():
    trace = SearchTrace(run_id="raw-data-edited")
    trace.emit("run_started")
    trace.emit("search_completed")
    edited = trace.events
    edited[0]["target_values"] = [12.0]
    audit = audit_search_trace(edited)
    assert audit["status"] == "INVALID"
    assert any("raw observation" in error for error in audit["errors"])


def test_trace_audit_cli_reports_complete_and_incomplete_statuses(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "audit_search_trace.py"
    complete_path = tmp_path / "complete.jsonl"
    complete = SearchTrace(complete_path, run_id="cli-complete")
    _emit_complete_run_started(complete)
    complete.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    complete.emit("contrast_skipped", reason="no_usable_candidates")
    complete.emit("search_completed", action="widen_search")
    complete_run = subprocess.run(
        [sys.executable, str(script), str(complete_path)],
        capture_output=True, text=True, check=False,
    )
    assert complete_run.returncode == 0, complete_run.stderr
    assert json.loads(complete_run.stdout)["status"] == "VALID_COMPLETE"

    incomplete_path = tmp_path / "incomplete.jsonl"
    incomplete = SearchTrace(incomplete_path, run_id="cli-incomplete")
    _emit_complete_run_started(incomplete)
    incomplete_run = subprocess.run(
        [sys.executable, str(script), str(incomplete_path)],
        capture_output=True, text=True, check=False,
    )
    assert incomplete_run.returncode == 3, incomplete_run.stderr
    assert json.loads(incomplete_run.stdout)["status"] == "VALID_INCOMPLETE"

def test_trace_auditor_marks_unresolved_final_disposition_incomplete():
    trace = SearchTrace(run_id="unresolved-final")
    _emit_complete_run_started(trace)
    trace.emit(
        "candidate_received", proposer_id="first_pass",
        candidate_id="first_pass", source_candidate_id="first_pass",
        formula="a", source="first_pass",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="first_pass",
        source_candidate_id="first_pass", candidate_id="c-1",
        formula="a", source="first_pass", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["c-1"])
    trace.emit("contrast_started", candidate_ids=["c-1"], candidate_count=1, rows_budget=30)
    trace.emit(
        "contrast_completed", verdict="no_survivor", survivor_candidate_id=None,
        equivalent_candidate_ids=[], not_comparable_candidate_ids=[],
        rejected_candidate_id="c-1", unresolved_equivalent_candidate_ids=[],
        eliminated_count=0, eliminated_candidates=[], survivor_fit={"p_value": 0.001},
        rows_read=0, design_sha256=__import__("hashlib").sha256().hexdigest(),
    )
    trace.emit(
        "candidate_final_outcome", candidate_id="c-1",
        outcome="unresolved_equivalent_after_global_fit_refusal", method="contrast",
        selected=False,
    )
    trace.emit("search_completed", action="widen_search")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] and not audit["complete"]
    assert audit["candidate_outcomes_unresolved"] == ["c-1"]

def test_trace_refuses_to_append_a_new_hash_chain_to_an_existing_nonempty_file(tmp_path):
    path = tmp_path / "existing.jsonl"
    first = SearchTrace(path, run_id="first-run")
    first.emit("run_started")
    with pytest.raises(FileExistsError, match="fresh per-run file"):
        SearchTrace(path, run_id="second-run")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["run_id"] == "first-run"

def test_trace_auditor_returns_invalid_for_malformed_event_and_identity_types():
    from apedp_dyn.discovery_l2.search_trace import audit_search_trace

    malformed_event = [{
        "schema_version": 3,
        "run_id": [],
        "sequence": 0,
        "event": [],
        "previous_event_sha256": "0" * 64,
        "event_sha256": "0" * 64,
    }]
    report = audit_search_trace(malformed_event)
    assert report["status"] == "INVALID"
    assert report["valid"] is False
    assert any("event name" in error for error in report["errors"])
    assert any("run_id" in error for error in report["errors"])



def _valid_pool_trace(*, outcome="survivor_after_contrast", replay_provenance=True):
    trace = SearchTrace(run_id="pool-audit")
    if replay_provenance:
        _emit_complete_run_started(trace)
    else:
        provenance = dict(_COMPLETE_PROVENANCE)
        for key in ("dataset_id", "split_id", "dataset_version", "source_revision", "confirmation_pool_sha256"):
            provenance.pop(key)
        trace.emit("run_started", **provenance)
    trace.emit(
        "candidate_received", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p",
        source_candidate_id="proposal-1", candidate_id="fit-1",
        formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    selected_outcome = outcome in ("selected", "selected_exact", "survivor_after_contrast")
    if outcome == "confirmation_unavailable":
        trace.emit("contrast_started", candidate_ids=["fit-1"], candidate_count=1, rows_budget=30)
        trace.emit("contrast_unavailable", error_type="ValueError")
    else:
        trace.emit("contrast_started", candidate_ids=["fit-1"], candidate_count=1, rows_budget=30)
        trace.emit(
            "contrast_completed", verdict="unique" if selected_outcome else "no_survivor",
            survivor_candidate_id="fit-1" if selected_outcome else None,
            equivalent_candidate_ids=[], not_comparable_candidate_ids=[],
            rejected_candidate_id=None if selected_outcome else "fit-1",
            unresolved_equivalent_candidate_ids=[], eliminated_count=0,
            eliminated_candidates=[], survivor_fit={}, rows_read=0,
            design_sha256=__import__("hashlib").sha256().hexdigest(),
        )
    trace.emit(
        "candidate_final_outcome", candidate_id="fit-1",
        outcome=outcome, method="contrast", selected=selected_outcome,
    )
    trace.emit(
        "search_completed",
        action="confirmed" if selected_outcome else "widen_search",
        selected_candidate_id="fit-1" if selected_outcome else None,
    )
    return trace


def test_auditor_rejects_pool_candidate_without_received_proposal():
    trace = SearchTrace(run_id="missing-proposal")
    trace.emit("run_started")
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="missing",
        candidate_id="fit-1", formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("candidate_final_outcome", candidate_id="fit-1", outcome="selected")
    trace.emit("search_completed", selected_candidate_id="fit-1")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("no matching received proposal" in error for error in audit["errors"])


def test_auditor_rejects_duplicate_candidate_terminal_lifecycle_events():
    trace = SearchTrace(run_id="duplicate-terminal")
    trace.emit("run_started")
    trace.emit("candidate_received", proposer_id="p", candidate_id="proposal-1", formula="a + b")
    trace.emit("candidate_parse_failed", proposer_id="p", source_candidate_id="proposal-1", error_type="SyntaxError")
    trace.emit("candidate_excluded", proposer_id="p", source_candidate_id="proposal-1", reason="invalid")
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("search_completed")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("multiple terminal lifecycle" in error for error in audit["errors"])


def test_auditor_rejects_unknown_final_outcome_and_outcome_before_pool():
    unknown = _valid_pool_trace(outcome="invented_success")
    audit_unknown = audit_search_trace(unknown.events)
    assert audit_unknown["status"] == "INVALID"
    assert any("unknown candidate outcome" in error for error in audit_unknown["errors"])

    trace = SearchTrace(run_id="early-outcome")
    trace.emit("run_started")
    trace.emit("candidate_received", proposer_id="p", candidate_id="proposal-1", formula="a + b")
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="proposal-1",
        candidate_id="fit-1", formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_final_outcome", candidate_id="fit-1", outcome="selected")
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("search_completed", selected_candidate_id="fit-1")
    audit_early = audit_search_trace(trace.events)
    assert audit_early["status"] == "INVALID"
    assert any("precedes candidate_pool_finalized" in error for error in audit_early["errors"])


def test_auditor_reconstructs_exact_confirmation_row_design():
    import hashlib

    rows = [2, 4, 9]
    digest = hashlib.sha256(b"".join(row.to_bytes(8, "little", signed=True) for row in rows)).hexdigest()
    trace = SearchTrace(run_id="exact-design")
    _emit_complete_run_started(trace)
    trace.emit(
        "candidate_received", proposer_id="first_pass", candidate_id="first_pass",
        source_candidate_id="first_pass", formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="first_pass",
        source_candidate_id="first_pass", candidate_id="fit-1",
        formula="a + b", source="first_pass", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit(
        "exact_confirmation_started", rows_read=len(rows),
        row_indices=rows, design_sha256=digest, candidate_ids=["fit-1"],
    )
    trace.emit("exact_confirmation_completed", rows_read=len(rows), design_sha256=digest)
    trace.emit("contrast_skipped", reason="exact_candidate_confirmed")
    trace.emit(
        "candidate_final_outcome", candidate_id="fit-1", outcome="selected_exact",
        method="exact_pool_check", selected=True,
    )
    trace.emit("search_completed", action="confirmed", selected_candidate_id="fit-1")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["confirmation_designs"]["exact"]["row_indices"] == rows
    assert audit["confirmation_designs"]["exact"]["design_sha256"] == digest



def test_auditor_allows_a_row_to_be_read_once_in_each_confirmation_phase():
    import hashlib

    rows = [2]
    digest = hashlib.sha256((2).to_bytes(8, "little", signed=True)).hexdigest()
    trace = SearchTrace(run_id="independent-confirmation-phases")
    _emit_complete_run_started(trace)
    trace.emit(
        "candidate_received", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_mapped_and_polished", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="proposal-1",
        candidate_id="fit-1", formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit(
        "exact_confirmation_started", candidate_ids=["fit-1"], rows_read=1,
        row_indices=rows, design_sha256=digest,
    )
    trace.emit("exact_confirmation_completed", rows_read=1, design_sha256=digest)
    trace.emit(
        "contrast_started", candidate_ids=["fit-1"], candidate_count=1,
        rows_budget=30, noise_model="absolute",
    )
    trace.emit(
        "contrast_measurement_batch", batch_index=0,
        row_indices=rows, newly_measured_row_indices=rows, row_count=1,
    )
    trace.emit(
        "contrast_completed", verdict="unique", survivor_candidate_id="fit-1",
        equivalent_candidate_ids=[], not_comparable_candidate_ids=[],
        rejected_candidate_id=None, unresolved_equivalent_candidate_ids=[],
        eliminated_count=0, eliminated_candidates=[], survivor_fit={},
        rows_read=1, design_sha256=digest,
    )
    trace.emit(
        "candidate_final_outcome", candidate_id="fit-1", outcome="survivor_after_contrast",
        method="contrast", selected=True,
    )
    trace.emit(
        "search_completed", action="confirmed", selected_candidate_id="fit-1",
        rows_read=2,
    )

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["measurement_reads_by_phase"] == {
        "exact_confirmation": 1,
        "contrast_confirmation": 1,
    }
    assert audit["measurement_row_reads_total"] == 2
    assert audit["unique_measurement_row_count"] == 1
    assert audit["unique_measurement_row_indices"] == rows


def test_auditor_still_rejects_duplicate_rows_within_contrast_phase():
    import hashlib

    rows = [2, 2]
    digest = hashlib.sha256(
        b"".join(row.to_bytes(8, "little", signed=True) for row in rows)
    ).hexdigest()
    trace = SearchTrace(run_id="duplicate-within-contrast-phase")
    _emit_complete_run_started(trace)
    trace.emit(
        "candidate_received", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_mapped_and_polished", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="proposal-1",
        candidate_id="fit-1", formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit(
        "contrast_started", candidate_ids=["fit-1"], candidate_count=1,
        rows_budget=30, noise_model="absolute",
    )
    for batch_index in range(2):
        trace.emit(
            "contrast_measurement_batch", batch_index=batch_index,
            row_indices=[2], newly_measured_row_indices=[2], row_count=1,
        )
    trace.emit(
        "contrast_completed", verdict="unique", survivor_candidate_id="fit-1",
        equivalent_candidate_ids=[], not_comparable_candidate_ids=[],
        rejected_candidate_id=None, unresolved_equivalent_candidate_ids=[],
        eliminated_count=0, eliminated_candidates=[], survivor_fit={},
        rows_read=2, design_sha256=digest,
    )
    trace.emit(
        "candidate_final_outcome", candidate_id="fit-1", outcome="survivor_after_contrast",
        method="contrast", selected=True,
    )
    trace.emit(
        "search_completed", action="confirmed", selected_candidate_id="fit-1",
        rows_read=2,
    )

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("re-requests rows already used by its own design" in error for error in audit["errors"])


def test_trace_rejects_raw_coordinate_aliases():
    trace = SearchTrace()
    with pytest.raises(ValueError, match="raw observation"):
        trace.emit("unsafe", payload={"raw_x": [1.0, 2.0]})
    assert trace.events == []


def test_replayability_requires_named_dataset_split_and_pool_fingerprint():
    trace = _valid_pool_trace(replay_provenance=False)
    report = audit_search_trace(trace.events)
    assert report["status"] == "VALID_INCOMPLETE"
    assert report["complete"] is False
    assert report["replayable"] is False
    assert any("dataset_id" in warning for warning in report["warnings"])


def test_confirmation_unavailable_is_valid_but_not_complete():
    trace = _valid_pool_trace(outcome="confirmation_unavailable")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] is True
    assert audit["complete"] is False
    assert audit["candidate_outcomes_unresolved"] == ["fit-1"]


def test_trace_accepts_bounded_confirmation_index_batches_above_256_rows():
    import hashlib

    rows = list(range(512))
    digest = hashlib.sha256(
        b"".join(row.to_bytes(8, "little", signed=True) for row in rows)
    ).hexdigest()
    trace = SearchTrace(run_id="large-design")
    event = trace.emit(
        "exact_confirmation_started",
        row_indices=rows,
        rows_read=len(rows),
        design_sha256=digest,
    )
    assert event["row_indices"] == rows
    assert len(trace.events) == 1


def test_auditor_rejects_overflowing_compute_budget_without_raising():
    trace = SearchTrace(run_id="huge-budget")
    _emit_complete_run_started(
        trace, run_budget_policy="bounded",
        run_budget_cpu_seconds=10 ** 1000,
        run_budget_wall_seconds=None,
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("search_completed", action="widen_search")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("run_budget_cpu_seconds" in error for error in audit["errors"])



def test_declared_but_unenforced_run_budget_is_valid_but_not_replayable():
    trace = SearchTrace(run_id="declared-unenforced-budget")
    _emit_complete_run_started(
        trace,
        run_budget_policy="declared_unenforced",
        run_budget_cpu_seconds=2.0,
        run_budget_wall_seconds=5.0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] is True
    assert audit["complete"] is False
    assert audit["replayable"] is False
    assert any("does not enforce it" in warning for warning in audit["warnings"])


def test_legacy_bounded_label_is_valid_but_not_replayable_without_enforcement():
    trace = SearchTrace(run_id="legacy-bounded-budget")
    _emit_complete_run_started(
        trace,
        run_budget_policy="bounded",
        run_budget_wall_seconds=1.0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] is True
    assert audit["replayable"] is False
    assert any("no enforcement evidence" in warning for warning in audit["warnings"])


def test_auditor_rejects_final_outcome_before_contrast_finishes():
    trace = SearchTrace(run_id="outcome-before-confirmation")
    _emit_complete_run_started(trace)
    trace.emit("candidate_received", proposer_id="p", candidate_id="proposal-1", source_candidate_id="proposal-1", formula="a + b")
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p", source_candidate_id="proposal-1",
        candidate_id="fit-1", formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("contrast_started", candidate_ids=["fit-1"], candidate_count=1, rows_budget=30)
    trace.emit("candidate_final_outcome", candidate_id="fit-1", outcome="selected", method="contrast", selected=True)
    trace.emit(
        "contrast_completed", verdict="unique", survivor_candidate_id="fit-1",
        equivalent_candidate_ids=[], not_comparable_candidate_ids=[],
        rejected_candidate_id=None, unresolved_equivalent_candidate_ids=[],
        eliminated_count=0, eliminated_candidates=[], survivor_fit={}, rows_read=0,
        design_sha256=__import__("hashlib").sha256().hexdigest(),
    )
    trace.emit("search_completed", action="confirmed", selected_candidate_id="fit-1")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("precedes terminal confirmation" in error for error in audit["errors"])


def test_auditor_requires_exact_confirmation_completion_to_follow_start():
    rows = [1]
    digest = __import__("hashlib").sha256((1).to_bytes(8, "little", signed=True)).hexdigest()
    trace = SearchTrace(run_id="exact-order")
    _emit_complete_run_started(trace)
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("exact_confirmation_completed", rows_read=1, design_sha256=digest)
    trace.emit("exact_confirmation_started", rows_read=1, row_indices=rows, design_sha256=digest, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("completion must follow its start" in error for error in audit["errors"])


def test_replayability_requires_nonempty_run_id_and_proposer_fingerprint():
    missing_id = SearchTrace()
    _emit_complete_run_started(missing_id)
    missing_id.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    missing_id.emit("contrast_skipped", reason="no_usable_candidates")
    missing_id.emit("search_completed", action="widen_search")
    report = audit_search_trace(missing_id.events)
    assert report["status"] == "VALID_INCOMPLETE"
    assert report["replayable"] is False
    assert any("run_id is absent" in warning for warning in report["warnings"])

    missing_proposer_hash = SearchTrace(run_id="missing-proposer-hash")
    _emit_complete_run_started(
        missing_proposer_hash, proposer_id="coordinate_lift",
        proposer_type="CoordinateLiftProposer",
    )
    missing_proposer_hash.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    missing_proposer_hash.emit("contrast_skipped", reason="no_usable_candidates")
    missing_proposer_hash.emit("search_completed", action="widen_search")
    report = audit_search_trace(missing_proposer_hash.events)
    assert report["status"] == "VALID_INCOMPLETE"
    assert report["replayable"] is False
    assert any("proposer_implementation_sha256" in warning for warning in report["warnings"])



def test_auditor_rejects_contrast_start_with_candidate_outside_pool():
    trace = SearchTrace(run_id="foreign-contrast-candidate")
    _emit_complete_run_started(trace)
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_started", candidate_ids=["not-in-pool"], candidate_count=1, rows_budget=30)
    trace.emit(
        "contrast_completed", verdict="no_survivor", survivor_candidate_id=None,
        equivalent_candidate_ids=[], not_comparable_candidate_ids=["not-in-pool"],
        rejected_candidate_id=None, unresolved_equivalent_candidate_ids=[],
        eliminated_count=0, eliminated_candidates=[], survivor_fit={},
        rows_read=0, design_sha256=__import__("hashlib").sha256().hexdigest(),
    )
    trace.emit("search_completed", action="widen_search")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("outside the reconstructed pool" in error for error in audit["errors"])

def test_auditor_reconciles_successful_search_stage_lifecycles():
    trace = SearchTrace(run_id="stage-success")
    manifest = {
        "schema": "apedp.search-proposer-components/v1",
        "complete": True,
        "component_count": 1,
        "components": [{
            "path": "root",
            "component_type": "test.CoordinateLiftProposer",
            "implementation_sha256": "6" * 64,
            "configuration": {"function_vocabulary": ["+", "sin"]},
        }],
    }
    manifest_hash = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    _emit_complete_run_started(
        trace, proposer_id="coordinate_lift",
        proposer_type="CoordinateLiftProposer",
        proposer_implementation_sha256=manifest_hash,
        proposer_component_manifest=manifest,
    )
    trace.emit("stage_started", stage="first_pass")
    trace.emit("first_pass_completed", formula="a / b", evaluated=10, candidates=2, stopped_early=True)
    trace.emit("stage_started", stage="first_pass_fit")
    trace.emit("first_pass_fit_completed", finite=True, relative_error=0.01)
    trace.emit("stage_started", stage="proposer")
    trace.emit("proposer_completed", proposer_id="coordinate_lift", proposal_count=0)
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["stages_unresolved"] == []
    assert [item["status"] for item in audit["stage_lifecycle"]] == [
        "COMPLETED", "COMPLETED", "COMPLETED",
    ]


def test_auditor_does_not_call_a_closed_run_complete_when_a_stage_has_no_terminal():
    trace = SearchTrace(run_id="stage-left-open")
    _emit_complete_run_started(trace)
    trace.emit("stage_started", stage="first_pass")
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["complete"] is False
    assert audit["stages_unresolved"] == ["first_pass"]


def test_auditor_reports_and_pairs_proposer_failures():
    trace = SearchTrace(run_id="proposer-stage-failure")
    _emit_complete_run_started(trace, proposer_id="failing-proposer", proposer_type="FailingProposer")
    trace.emit("stage_started", stage="proposer", proposer_id="failing-proposer")
    trace.emit(
        "proposer_failed", proposer_id="failing-proposer",
        error_type="RuntimeError", proposer_report={"status": "failed"},
    )
    trace.emit(
        "stage_failed", stage="proposer", proposer_id="failing-proposer",
        error_type="RuntimeError",
    )

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["proposer_failures"] == [{
        "proposer_id": "failing-proposer",
        "error_type": "RuntimeError",
        "sequence": 2,
    }]
    assert any(item["stage"] == "proposer" and item["status"] == "FAILED"
               for item in audit["stage_lifecycle"])

    unpaired = SearchTrace(run_id="unpaired-proposer-stage-failure")
    _emit_complete_run_started(unpaired, proposer_id="failing-proposer", proposer_type="FailingProposer")
    unpaired.emit("stage_started", stage="proposer", proposer_id="failing-proposer")
    unpaired.emit(
        "stage_failed", stage="proposer", proposer_id="failing-proposer",
        error_type="RuntimeError",
    )
    bad = audit_search_trace(unpaired.events)
    assert bad["status"] == "INVALID"
    assert any("lacks one matching proposer_failed" in error for error in bad["errors"])

def test_auditor_accepts_and_reports_contrast_confirmation_stage_exception():
    trace = SearchTrace(run_id="contrast-stage-failure")
    _emit_complete_run_started(trace)
    trace.emit(
        "candidate_received", proposer_id="p", candidate_id="proposal-1",
        source_candidate_id="proposal-1", formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool", proposer_id="p",
        source_candidate_id="proposal-1", candidate_id="fit-1",
        formula="a + b", source="search", pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("contrast_started", candidate_ids=["fit-1"], candidate_count=1, rows_budget=30)
    trace.emit(
        "stage_failed", stage="contrast_confirmation",
        error_type="RuntimeError",
    )

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] is True
    assert audit["confirmation_stage_failures"] == [{
        "stage": "contrast_confirmation",
        "error_type": "RuntimeError",
        "sequence": 5,
    }]



def _component_manifest(*, complete: bool = True):
    return {
        "schema": "apedp.search-proposer-components/v1",
        "complete": complete,
        "component_count": 1,
        "components": [{
            "path": "root",
            "component_type": "tests.FakeProposer",
            "implementation_sha256": "6" * 64,
            "configuration": {"seed": 3},
        }],
    }


def test_incomplete_nested_proposer_inventory_prevents_replayability_but_not_trace_validity():
    manifest = _component_manifest(complete=False)
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    trace = SearchTrace(run_id="incomplete-proposer-inventory")
    _emit_complete_run_started(
        trace,
        proposer_id="fake",
        proposer_type="FakeProposer",
        proposer_implementation_sha256=digest,
        proposer_component_manifest=manifest,
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] is True
    assert audit["complete"] is False
    assert audit["replayable"] is False
    assert any("proposer_component_manifest.complete" in warning for warning in audit["warnings"])


def test_auditor_rejects_a_proposer_manifest_with_a_mismatched_digest():
    manifest = _component_manifest()
    trace = SearchTrace(run_id="tampered-proposer-inventory")
    _emit_complete_run_started(
        trace,
        proposer_id="fake",
        proposer_type="FakeProposer",
        proposer_implementation_sha256="f" * 64,
        proposer_component_manifest=manifest,
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "INVALID"
    assert any("manifest hash does not match" in error for error in audit["errors"])



def test_source_unavailable_component_is_valid_but_not_replayable():
    manifest = _component_manifest(complete=False)
    manifest["components"][0]["implementation_sha256"] = None
    digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    trace = SearchTrace(run_id="unavailable-proposer-source")
    _emit_complete_run_started(
        trace,
        proposer_id="fake",
        proposer_type="FakeProposer",
        proposer_implementation_sha256=digest,
        proposer_component_manifest=manifest,
    )
    trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
    trace.emit("contrast_skipped", reason="no_usable_candidates")
    trace.emit("search_completed", action="widen_search")

    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["valid"] is True
    assert audit["complete"] is False
    assert audit["replayable"] is False
    assert not any("implementation_sha256" in error for error in audit["errors"])
