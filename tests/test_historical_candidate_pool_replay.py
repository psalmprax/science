from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from apedp_dyn.discovery_l2 import main_search
from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import replay_historical_candidate_pool as replay_runner
import run_historical_candidate_pool_batch as batch_runner
from replay_historical_candidate_pool import (
    HistoricalCandidatePoolProposer,
    _problem_for_key,
    evaluator_trace_truth_source_candidate_ids,
    evaluator_truth_source_candidate_ids,
    historical_candidates_from_reading,
)
from run_historical_candidate_pool_batch import (
    select_batch_cases,
    systematic_sample_indices,
)


def _write_complete_batch_trace(trace_path: Path, source_revision: str):
    """Write a real, audit-complete JSONL trace for a successful mocked replay."""
    trace = SearchTrace(trace_path, run_id="historical-batch-fixture")
    trace.emit(
        "run_started",
        row_count=100,
        input_names=["a", "b"],
        input_count=2,
        noise_model="absolute",
        seed=0,
        confirmation_budget_rows=30,
        candidate_limit=12,
        run_budget_policy="caller_unspecified",
        run_budget_cpu_seconds=None,
        run_budget_wall_seconds=None,
        development_data_sha256="1" * 64,
        first_pass_grammar_sha256="2" * 64,
        first_pass_grammar={
            "binary_operators": ["*", "+", "-", "/"],
            "unary_operators": ["cos", "exp", "inv", "log", "sin", "sq", "sqrt"],
            "max_complexity": 6,
            "implementation_sha256": "2" * 64,
        },
        search_implementation_sha256="3" * 64,
        trace_implementation_sha256="4" * 64,
        confirmation_pool_sha256="5" * 64,
        confirmation_pool_row_count=100,
        confirmation_pool_column_count=2,
        dataset_id="historical-batch-test",
        split_id="development-confirmation-v1",
        dataset_version="fixture-v1",
        source_revision=source_revision,
        runtime_python="3.12.0",
        runtime_platform="linux-test",
        runtime_numpy="2.0.0",
        runtime_pandas="2.2.0",
        runtime_scipy="1.14.0",
        runtime_sympy="1.13.0",
    )
    trace.emit(
        "candidate_received",
        proposer_id="fixture",
        candidate_id="proposal-1",
        source_candidate_id="proposal-1",
        formula="a + b",
    )
    trace.emit(
        "candidate_mapped_and_polished",
        proposer_id="fixture",
        candidate_id="proposal-1",
        source_candidate_id="proposal-1",
        formula="a + b",
    )
    trace.emit(
        "candidate_selected_for_pool",
        proposer_id="fixture",
        source_candidate_id="proposal-1",
        candidate_id="fit-1",
        formula="a + b",
        source="search",
        pool_rank=0,
    )
    trace.emit("candidate_pool_finalized", candidate_count=1, candidate_ids=["fit-1"])
    trace.emit("contrast_started", candidate_ids=["fit-1"], candidate_count=1, rows_budget=30)
    trace.emit(
        "contrast_completed",
        verdict="unique",
        survivor_candidate_id="fit-1",
        equivalent_candidate_ids=[],
        not_comparable_candidate_ids=[],
        rejected_candidate_id=None,
        unresolved_equivalent_candidate_ids=[],
        eliminated_count=0,
        eliminated_candidates=[],
        survivor_fit={},
        rows_read=0,
        design_sha256="6" * 64,
    )
    trace.emit(
        "candidate_final_outcome",
        candidate_id="fit-1",
        outcome="selected",
        method="contrast",
        selected=True,
    )
    trace.emit("search_completed", action="confirmed", selected_candidate_id="fit-1")
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE", audit["errors"]
    return {
        "path": str(trace_path),
        "status": audit["status"],
        "valid": audit["valid"],
        "complete": audit["complete"],
        "event_count": audit["event_count"],
        "reconstructed_pool": audit["reconstructed_pool"],
        "candidate_lifecycle": audit["candidate_lifecycle"],
        "stage_lifecycle": audit["stage_lifecycle"],
        "confirmation_stage_failures": audit["confirmation_stage_failures"],
        "errors": audit["errors"],
        "warnings": audit["warnings"],
    }


def test_historical_candidate_pool_proposer_emits_only_the_supplied_formulas():
    source = [
        {"given": "a + b", "source": "search", "counted": "the law"},
        {"given": "a*b", "source": "value_once", "counted": "wrong"},
        {"given": "", "source": "broken"},
    ]
    proposer = HistoricalCandidatePoolProposer(source)
    proposals = proposer.fit_and_propose(
        train_data={"target": [999.0]},
        target_col="target",
        guesses=("not-read",),
        evaluator_truth="must-not-be-passed",
    )

    assert proposer.proposer_id == "historical_candidate_pool_replay"
    assert all("counted" not in item for item in proposer._candidates)
    assert [item.formula for item in proposals] == ["a + b", "a*b"]
    assert [item.candidate_id for item in proposals] == ["historical:0000", "historical:0001"]
    assert all(item.proposer_id == proposer.proposer_id for item in proposals)
    assert proposer.last_run == {
        "status": "replayed",
        "source": "historical_recorded_candidate_pool",
        "candidate_count": 3,
        "proposal_count": 2,
        "invalid_formula_records": 1,
    }



def test_historical_candidate_pool_manifest_fingerprints_archive_without_copying_formulas():
    candidates = [
        {"given": "a + b", "source": "search", "counted": "the law"},
        {"given": "a*b", "source": "value_once", "counted": "wrong"},
        {"given": "", "source": "broken"},
    ]
    proposer = HistoricalCandidatePoolProposer(candidates)
    manifest = main_search._proposer_component_manifest(proposer)

    assert manifest is not None
    assert manifest["complete"] is True
    component = manifest["components"][0]
    configuration = component["configuration"]
    assert configuration["candidate_archive_count"] == 3
    assert len(configuration["candidate_archive_sha256"]) == 64
    assert "a + b" not in repr(configuration)
    assert "a*b" not in repr(configuration)
    assert "counted" not in repr(configuration)

    changed = HistoricalCandidatePoolProposer([
        {"given": "a + b", "source": "different-source"},
        {"given": "a*b", "source": "value_once"},
        {"given": "", "source": "broken"},
    ])
    changed_manifest = main_search._proposer_component_manifest(changed)
    assert changed_manifest is not None
    assert changed_manifest["complete"] is True
    assert (
        changed_manifest["components"][0]["configuration"]["candidate_archive_sha256"]
        != configuration["candidate_archive_sha256"]
    )


def test_historical_candidate_pool_replay_produces_a_complete_search_trace():
    rng = np.random.default_rng(20261208)
    development = rng.uniform(1.0, 5.0, (120, 2))
    pool = rng.uniform(1.0, 5.0, (300, 2))
    development_target = development[:, 0] + development[:, 1]

    def measure(indices):
        rows = np.asarray(indices, dtype=int)
        return pool[rows, 0] + pool[rows, 1]

    proposer = HistoricalCandidatePoolProposer([
        {"given": "a + b", "source": "historical-search"},
        {"given": "a*b", "source": "historical-value-once"},
    ])
    trace = SearchTrace(run_id="historical-candidate-pool-integration")
    result = main_search.discover(
        {"a": development[:, 0], "b": development[:, 1]},
        development_target,
        pool,
        measure,
        proposer=proposer,
        always_search=True,
        noise="absolute",
        seed=17,
        trace=trace,
        dataset_id="historical-pool-provenance-test",
        split_id="development-confirmation-v1",
        dataset_version="fixture-v1",
        source_revision="a" * 40,
    )

    assert result.action in {"confirmed", "equivalent_class"}
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["replayable"] is True
    assert audit["stage_lifecycle"]


def test_historical_candidate_pool_provenance_distinguishes_missing_from_empty():
    assert historical_candidates_from_reading({}) == ([], "MISSING")
    assert historical_candidates_from_reading({"candidates": None}) == ([], "NULL")
    assert historical_candidates_from_reading({"candidates": "not-a-list"}) == (
        [], "INVALID_TYPE"
    )
    assert historical_candidates_from_reading({"candidates": [None]}) == (
        [], "INVALID_ITEMS"
    )
    assert historical_candidates_from_reading({"candidates": []}) == (
        [], "RECORDED_EMPTY"
    )
    assert historical_candidates_from_reading({"candidates": [{"given": "x0"}]}) == (
        [{"given": "x0"}], "RECORDED"
    )


def test_empty_historical_candidate_pool_proposer_emits_zero_proposals():
    proposer = HistoricalCandidatePoolProposer([])
    assert proposer.fit_and_propose(None) == ()
    assert proposer.last_run["proposal_count"] == 0
    assert proposer.last_run["invalid_formula_records"] == 0


def test_historical_candidate_pool_proposer_is_deterministic():
    candidates = [{"given": "a + b"}, {"given": "a - b"}]
    one = HistoricalCandidatePoolProposer(candidates).fit_and_propose({})
    two = HistoricalCandidatePoolProposer(candidates).fit_and_propose({})
    assert [(p.candidate_id, p.formula) for p in one] == [
        (p.candidate_id, p.formula) for p in two
    ]


def test_round2_problem_is_regenerated_from_the_pinned_seed_and_noise():
    key = "20261202|WRONG-REPORT-DIAGNOSIS-2026-12|drawn2|160|292"
    problem = _problem_for_key("drawn2", key)
    assert problem.key == key
    assert problem.noise == 0.01
    rows = problem.rows()
    assert len(rows["X"]) > 0
    assert len(rows["pool_X"]) > 0


def test_replay_rejects_unimplemented_historical_sets():
    import pytest

    with pytest.raises(ValueError, match="supports only 'drawn2'"):
        _problem_for_key("drawn3", "not-a-drawn2-key")


def test_evaluator_labels_are_mapped_after_search_without_entering_the_proposer():
    historical = [
        {"given": "a + b", "counted": "the law", "source": "search"},
        {"given": "a*b", "counted": "wrong", "source": "search"},
        {"given": "", "counted": "the law", "source": "broken"},
    ]
    proposer = HistoricalCandidatePoolProposer(historical)
    assert all("counted" not in item for item in proposer._candidates)
    assert evaluator_truth_source_candidate_ids(historical, proposer.proposer_id) == [
        ("historical_candidate_pool_replay", "historical:0000")
    ]


def test_systematic_sample_indices_are_midpoint_spaced_and_repeatable():
    assert systematic_sample_indices(100, 4) == [12, 37, 62, 87]
    assert systematic_sample_indices(5, 5) == [0, 1, 2, 3, 4]
    assert systematic_sample_indices(5, 0) == []


def test_systematic_sample_rejects_invalid_sizes():
    import pytest

    with pytest.raises(ValueError, match="cannot exceed"):
        systematic_sample_indices(3, 4)
    with pytest.raises(ValueError, match="non-negative"):
        systematic_sample_indices(3, -1)


def test_batch_case_selection_spans_the_record_and_shards_without_overlap():
    record = {
        "rows": [
            {
                "problem_key": f"problem-{row_index}",
                "readings": [{"seed": 0}, {"seed": 1}],
            }
            for row_index in range(10)
        ]
    }
    whole = select_batch_cases(record, sample_size=8)
    shards = [
        select_batch_cases(record, sample_size=8, shard=index, shards=3)
        for index in range(3)
    ]
    flattened = sorted(
        (item for shard in shards for item in shard),
        key=lambda item: item["population_index"],
    )
    assert flattened == whole
    assert len({item["population_index"] for item in flattened}) == 8
    assert whole[0]["population_index"] == 1
    assert whole[-1]["population_index"] == 18


def test_batch_case_selection_requires_valid_record_and_shard():
    import pytest

    with pytest.raises(ValueError, match="rows array"):
        select_batch_cases({}, sample_size=0)
    with pytest.raises(ValueError, match="shards"):
        select_batch_cases({"rows": []}, sample_size=0, shards=0)
    with pytest.raises(ValueError, match="shard"):
        select_batch_cases({"rows": []}, sample_size=0, shard=1, shards=1)



def test_batch_runner_writes_case_reports_and_aggregates_evaluator_outcomes(
    tmp_path, monkeypatch
):
    record_path = tmp_path / "round2.json"
    output_dir = tmp_path / "batch"
    record_path.write_text(
        json.dumps({
            "set": "drawn2",
            "development_not_a_result": True,
            "rows": [
                {
                    "problem_key": "problem-0",
                    "readings": [
                        {"seed": 0},
                        {
                            "seed": 1,
                            "route_law": {"counted": "wrong"},
                            "candidates": [
                                {"counted": "the law"},
                                {"counted": "wrong"},
                            ],
                        },
                    ],
                },
                {
                    "problem_key": "problem-1",
                    "readings": [
                        {"seed": 0},
                        {
                            "seed": 1,
                            "route_law": {"counted": "wrong"},
                            "candidates": [],
                        },
                    ],
                },
            ],
        }),
        encoding="utf-8",
    )

    def fake_replay(
        source_path,
        problem_key,
        reading_index,
        source_revision,
        trace_path,
        *,
        record_data=None,
    ):
        assert source_path == record_path
        assert source_revision == "a" * 40
        assert record_data["set"] == "drawn2"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        if problem_key == "problem-1":
            trace_path.write_text("controlled test trace\n", encoding="utf-8")
            raise RuntimeError("controlled replay failure")
        trace_report = _write_complete_batch_trace(trace_path, source_revision)
        law_label = (
            "the law" if problem_key == "problem-0" else "accurate beyond its table"
        )
        return {
            "trace": trace_report,
            "historical": {
                "route_label": "wrong",
                "candidate_count": 2,
                "candidate_label_counts": {"the law": 1, "wrong": 2},
            },
            "evaluator_miss_attribution": {
                "result": {"category": "RECOVERED"},
            },
            "current_replay": {
                "action": "confirmed",
                "reported": True,
                "law_label": law_label,
            },
        }

    monkeypatch.setattr(batch_runner, "run_replay", fake_replay)
    report = batch_runner.run_batch(
        record_path,
        source_revision="a" * 40,
        output_dir=output_dir,
        sample_size=2,
    )

    assert report["sample_size_processed"] == 2
    assert report["sample_size_completed"] == 1
    assert report["sample_size_failed"] == 1
    assert report["population_readings"] == 4
    assert report["record_sha256"]
    assert report["summary"]["case_statuses"] == {"ERROR": 1, "REPLAYED": 1}
    assert report["summary"]["trace_statuses"] == {
        "UNREADABLE": 1,
        "VALID_COMPLETE": 1,
    }
    assert report["summary"]["attribution_categories"] == {"RECOVERED": 1}
    assert report["summary"]["historical_candidate_labels"] == {
        "the law": 1,
        "wrong": 1,
    }
    assert report["summary"]["historical_route_labels"] == {"wrong": 2}
    assert report["summary"]["historical_empty_candidate_pools"] == 1
    assert report["summary"]["readings_with_historical_true_candidate"] == 1
    assert report["summary"]["historical_candidate_pool_recall_rate"] == 0.5
    assert report["summary"]["current_true_law_reports"] == 1
    assert report["summary"]["current_accurate_but_not_law_reports"] == 0
    assert report["summary"]["current_wrong_reports"] == 0
    assert report["summary"]["current_refusals"] == 0
    assert report["summary"]["valid_complete_traces"] == 1
    assert len(list(output_dir.glob("*.json"))) == 1
    assert len(list(output_dir.glob("*.jsonl"))) == 2


def test_batch_runner_preserves_missing_candidate_pool_as_unavailable_input(
    tmp_path, monkeypatch
):
    record_path = tmp_path / "round2.json"
    output_dir = tmp_path / "batch"
    record_path.write_text(
        json.dumps({
            "set": "drawn2",
            "development_not_a_result": True,
            "rows": [{
                "problem_key": "problem-with-missing-pool",
                "readings": [{
                    "seed": 0,
                    "error": "LinAlgError: SVD did not converge in Linear Least Squares",
                }],
            }],
        }),
        encoding="utf-8",
    )

    def fake_replay(
        source_path,
        problem_key,
        reading_index,
        source_revision,
        trace_path,
        *,
        record_data=None,
    ):
        assert problem_key == "problem-with-missing-pool"
        assert historical_candidates_from_reading(
            record_data["rows"][0]["readings"][0]
        ) == ([], "MISSING")
        trace_path.write_text("controlled complete trace\n", encoding="utf-8")
        return {
            "historical": {"candidate_pool_status": "MISSING"},
            "trace": {"status": "VALID_COMPLETE", "valid": True, "complete": True},
            "evaluator_miss_attribution": {"result": {"category": "UNKNOWN"}},
            "current_replay": {
                "action": "widen_search",
                "reported": False,
                "law_label": "nothing",
            },
        }

    monkeypatch.setattr(batch_runner, "run_replay", fake_replay)
    report = batch_runner.run_batch(
        record_path,
        source_revision="a" * 40,
        output_dir=output_dir,
        sample_size=1,
    )

    assert report["sample_size_completed"] == 1
    assert report["sample_size_failed"] == 0
    assert report["sample_size_historical_pool_unavailable"] == 1
    assert report["cases"][0]["status"] == "REPLAYED_POOL_UNAVAILABLE"
    assert report["cases"][0]["historical_candidate_pool_status"] == "MISSING"
    assert report["cases"][0]["historical_reading_error"] == (
        "LinAlgError: SVD did not converge in Linear Least Squares"
    )
    assert report["summary"]["historical_candidate_pools_unavailable"] == 1
    assert report["summary"]["historical_readings_with_recorded_errors"] == 1
    assert report["summary"]["historical_empty_candidate_pools"] == 0
    assert report["summary"]["historical_pool_available_cases"] == 0
    assert report["summary"]["historical_candidate_pool_recall_rate"] is None
    assert report["summary"]["valid_complete_traces"] == 1


def test_batch_runner_rejects_non_development_records(tmp_path):
    import pytest

    record_path = tmp_path / "sealed.json"
    record_path.write_text(
        json.dumps({
            "set": "drawn2",
            "development_not_a_result": False,
            "rows": [],
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="development-only"):
        batch_runner.run_batch(
            record_path,
            source_revision="a" * 40,
            output_dir=tmp_path / "batch",
            sample_size=0,
        )



def test_post_search_evaluator_matches_first_pass_and_other_received_sources(monkeypatch):
    events = [
        {
            "event": "candidate_received",
            "proposer_id": "first_pass",
            "source_candidate_id": "first_pass",
            "formula": "exact",
        },
        {
            "event": "candidate_received",
            "proposer_id": "historical_candidate_pool_replay",
            "source_candidate_id": "historical:0001",
            "formula": "near",
        },
        {
            "event": "candidate_received",
            "proposer_id": "other",
            "source_candidate_id": "wrong",
            "formula": "wrong",
        },
        {
            "event": "candidate_received",
            "proposer_id": "other",
            "source_candidate_id": "bad",
            "formula": "invalid",
        },
    ]

    def fake_counted(formula, problem, rows):
        if formula == "invalid":
            raise ValueError("unscorable")
        return {
            "exact": "the law",
            "near": "accurate beyond its table",
            "wrong": "wrong",
        }[formula]

    monkeypatch.setattr(replay_runner.nsb, "counted", fake_counted)
    matched = evaluator_trace_truth_source_candidate_ids(
        events,
        problem=object(),
        rows={},
    )
    assert matched == [("first_pass", "first_pass")]



def test_batch_cli_fails_closed_when_every_selected_case_errors(tmp_path, monkeypatch):
    output_dir = tmp_path / "batch"
    output_dir.mkdir()
    report = {
        "sample_size_processed": 1,
        "sample_size_completed": 0,
        "sample_size_failed": 1,
        "summary": {
            "case_statuses": {"ERROR": 1},
            "valid_complete_traces": 0,
        },
    }
    monkeypatch.setattr(batch_runner, "run_batch", lambda *args, **kwargs: report)

    exit_code = batch_runner.main([
        "--record", str(tmp_path / "round2.json"),
        "--source-revision", "a" * 40,
        "--out-dir", str(output_dir),
        "--sample-size", "1",
    ])

    assert exit_code == 3
    assert (output_dir / "batch-00-of-01.json").is_file()
