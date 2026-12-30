"""The development runner of the wrong-report research loop (scripts/run_wrong_report_diagnosis.py)."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _runner() -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "run_wrong_report_diagnosis", ROOT / "scripts" / "run_wrong_report_diagnosis.py"
    )
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def test_its_tables_are_fresh_development_tables_and_not_the_rehearsal_s() -> None:
    run = _runner()
    drawn = run.problems()
    assert len(drawn) == run.DRAWN and run.SEED != run.nsb.REHEARSAL_SEED
    assert not {p.text for p in drawn} >= set(
        run.nsb.rehearsed_laws()
    )  # another draw, not the same one


def test_a_reading_keeps_every_candidate_refitted_and_counted(tmp_path: Path) -> None:
    run = _runner()
    assert run.main(["run", "--out", str(tmp_path), "--stub", "--limit", "1"]) == 0
    assert run.main(["collect", "--out", str(tmp_path)]) == 0
    import json

    record = json.loads((tmp_path / "wrong_report_diagnosis.json").read_text(encoding="utf-8"))
    assert record["development_not_a_result"] and record["summary"]["tables"] == 1
    row = record["rows"][0]
    assert row["truth"] and len(row["readings"]) == len(run.READINGS)
    for reading in row["readings"]:
        assert reading["candidates"], "the search's candidates are kept"
        assert all(
            {"law", "size", "counted", "source"} <= set(c) or "error" in c
            for c in reading["candidates"]
        )
        assert {"reported", "law", "switched", "why"} <= set(reading["in_force"])


def test_the_two_readings_are_compared_law_for_law() -> None:
    run = _runner()
    law = {"law": "x0 + 1", "counted": "wrong"}
    rows = [
        {"readings": [{"in_force": {"law": law}}, {"in_force": {"law": law}}]},
        {
            "readings": [
                {"in_force": {"law": law}},
                {"in_force": {"law": {"law": "x0", "counted": "wrong"}}},
            ]
        },
        {"readings": [{"in_force": {"law": law}}, {"in_force": {"law": None}}]},
    ]
    agreement = run.summarise(rows)["in_force_agreement"]
    assert agreement == {
        "wrong | different laws": 1,
        "wrong | reported by one reading only": 1,
        "wrong | same law": 1,
    }


def test_the_red_team_set_reads_the_trap_generator_s_tables(tmp_path: Path, monkeypatch) -> None:
    run = _runner()
    traps = run.problems("traps")
    assert len(traps) == run.TRAPS and all("|trap|" in p.key for p in traps)
    assert (
        run.main(["run", "--set", "traps", "--out", str(tmp_path), "--stub", "--limit", "1"]) == 0
    )
    assert run.main(["collect", "--set", "traps", "--out", str(tmp_path)]) == 0
    import json

    record = json.loads((tmp_path / "wrong_report_diagnosis.json").read_text(encoding="utf-8"))
    assert record["set"] == "traps" and record["rows"][0]["set"] == "traps"


def test_round_two_is_a_fresh_draw_all_at_one_percent_noise() -> None:
    run = _runner()
    second = run.problems("drawn2")
    assert len(second) == run.DRAWN_2 and {p.noise for p in second} == {0.01}
    assert (
        not {p.text for p in second} & {p.text for p in run.problems("drawn")}
        or run.SEED_2 != run.SEED
    )
    assert all("|drawn2" in p.key for p in second)


def test_round_three_is_read_once_on_structures_no_earlier_round_had_and_on_the_second_trap_generator(
    tmp_path: Path, monkeypatch
) -> None:
    run = _runner()
    from apedp_dyn.recursion import curriculum, trap_laws_2

    fresh = run.problems("drawn3")
    assert len(fresh) == run.DRAWN_3 and {p.noise for p in fresh} == {run.NOISE_3}
    earlier = {
        curriculum.structure(p.truth) for which in ("drawn", "drawn2") for p in run.problems(which)
    }
    assert not earlier & {curriculum.structure(p.truth) for p in fresh}
    assert run.SEED_3 not in (run.SEED, run.SEED_2, run.nsb.REHEARSAL_SEED)
    traps = run.problems("traps3")
    assert (
        len(traps) == run.TRAPS_3
        and all("|trap2|" in p.key for p in traps)
        and {p.noise for p in traps} == {run.NOISE_3}
    )
    assert not {p.text for p in traps} & {p.text for p in run.problems("traps")}
    assert {trap_laws_2.draw(p.key)[2] for p in traps} == set(trap_laws_2.FAMILIES)
    assert [
        run.set_of(p)
        for p in (
            fresh[0],
            traps[0],
            run.problems("traps")[0],
            run.problems("drawn2")[0],
            run.problems()[0],
        )
    ] == ["drawn3", "traps3", "traps", "drawn2", "drawn"]
    assert run.readings_of("drawn3") == run.readings_of("traps3") == (0,) and run.readings_of(
        "drawn2"
    ) == (0, 1)

    def fake_read(problem, _stub, *, trace_dir=None, source_revision=None):
        assert trace_dir is not None
        assert source_revision == "a" * 40
        trace_path = (
            trace_dir / f"{hashlib.sha256(problem.key.encode()).hexdigest()[:16]}-seed-0.jsonl"
        )
        trace = run.SearchTrace(trace_path, run_id="test-full-search-replay")
        grammar_sha256 = "2" * 64
        trace.emit(
            "run_started",
            row_count=100,
            input_names=["x0"],
            input_count=1,
            noise_model="relative",
            seed=0,
            confirmation_budget_rows=30,
            candidate_limit=12,
            run_budget_policy="caller_unspecified",
            run_budget_cpu_seconds=None,
            run_budget_wall_seconds=None,
            development_data_sha256="1" * 64,
            first_pass_grammar_sha256=grammar_sha256,
            first_pass_grammar={
                "binary_operators": ["*", "+", "-", "/"],
                "unary_operators": ["cos", "exp", "inv", "log", "sin", "sq", "sqrt"],
                "max_complexity": 6,
                "implementation_sha256": grammar_sha256,
            },
            search_implementation_sha256="3" * 64,
            trace_implementation_sha256="4" * 64,
            confirmation_pool_sha256="5" * 64,
            confirmation_pool_row_count=100,
            confirmation_pool_column_count=1,
            dataset_id="test-traps3",
            split_id="dev-confirmation-v1",
            dataset_version="fixture-v1",
            source_revision=source_revision,
            runtime_python="3.12.0",
            runtime_platform="linux-test",
            runtime_numpy="2.0.0",
            runtime_pandas="2.2.0",
            runtime_scipy="1.14.0",
            runtime_sympy="1.13.0",
        )
        trace.emit("candidate_pool_finalized", candidate_count=0, candidate_ids=[])
        trace.emit("contrast_skipped", reason="no_usable_candidates")
        trace.emit("search_completed", action="widen_search")
        audit = run.audit_search_trace(trace.events)
        payload = trace_path.read_bytes()
        return {
            "problem_key": problem.key,
            "set": "traps3",
            "readings": [
                {
                    "seed": 0,
                    "trace": {
                        "path": str(trace_path),
                        "status": audit["status"],
                        "valid": audit["valid"],
                        "complete": audit["complete"],
                        "event_count": audit["event_count"],
                        "errors": audit["errors"],
                        "warnings": audit["warnings"],
                        "file_present": True,
                        "file_sha256": hashlib.sha256(payload).hexdigest(),
                        "file_bytes": len(payload),
                    },
                    "in_force": {},
                    "no_switch": {},
                }
            ],
        }

    monkeypatch.setattr(run, "read", fake_read)
    shard_count = len(traps)
    trace_dir = tmp_path
    assert (
        run.main(
            [
                "run",
                "--set",
                "traps3",
                "--out",
                str(tmp_path),
                "--stub",
                "--limit",
                "1",
                "--shard",
                "0",
                "--shards",
                str(shard_count),
                "--trace-dir",
                str(trace_dir),
                "--source-revision",
                "a" * 40,
            ]
        )
        == 0
    )
    assert (
        run.main(
            [
                "collect",
                "--set",
                "traps3",
                "--out",
                str(tmp_path),
                "--shard",
                "0",
                "--shards",
                str(shard_count),
                "--require-complete-traces",
            ]
        )
        == 0
    )
    import json

    record = json.loads((tmp_path / "wrong_report_diagnosis.json").read_text(encoding="utf-8"))
    row = record["rows"][0]
    assert record["search_trace_gate"]["status"] == "PASS"
    assert record["search_trace_gate"]["valid_complete_traces"] == 1
    assert record["search_trace_gate"]["unique_reading_ids"] == 1
    assert record["search_trace_gate"]["trace_files_checked"] == 1
    assert record["search_trace_gate"]["trace_files_missing"] == 0
    assert record["search_trace_gate"]["trace_file_hash_mismatches"] == 0
    assert record["search_trace_gate"]["trace_file_audit_mismatches"] == 0
    assert (row["set"], len(row["readings"]), record["readings"]) == ("traps3", 1, [0])
    assert (
        "in_force_agreement" in record["summary"] and record["summary"]["in_force_agreement"] == {}
    )

    trace_files = [path for path in trace_dir.glob("*.jsonl") if not path.name.startswith("rows_")]
    assert len(trace_files) == 1
    trace_files[0].write_text("corrupted after the run\\n", encoding="utf-8")
    assert (
        run.main(
            [
                "collect",
                "--set",
                "traps3",
                "--out",
                str(tmp_path),
                "--shard",
                "0",
                "--shards",
                str(shard_count),
                "--require-complete-traces",
            ]
        )
        == 3
    )
    corrupted = json.loads((tmp_path / "wrong_report_diagnosis.json").read_text(encoding="utf-8"))
    assert corrupted["search_trace_gate"]["status"] == "FAIL"
    assert corrupted["search_trace_gate"]["trace_file_hash_mismatches"] == 1


def test_trace_batch_gate_requires_every_expected_reading_to_be_complete() -> None:
    run = _runner()
    complete = {
        "readings": [
            {"trace": {"status": "VALID_COMPLETE", "valid": True, "complete": True}},
            {"trace": {"status": "VALID_COMPLETE", "valid": True, "complete": True}},
        ]
    }
    gate = run.trace_batch_gate([complete], expected_readings=2)
    assert gate == {
        "status": "PASS",
        "expected_readings": 2,
        "recorded_readings": 2,
        "valid_complete_traces": 2,
        "failed_readings": 0,
        "trace_statuses": {"VALID_COMPLETE": 2},
        "trace_files_checked": 0,
        "trace_files_missing": 0,
        "trace_file_hash_mismatches": 0,
        "trace_file_audit_mismatches": 0,
    }

    incomplete = {
        "readings": [
            {"trace": {"status": "VALID_COMPLETE", "valid": True, "complete": True}},
            {"trace": {"status": "VALID_INCOMPLETE", "valid": True, "complete": False}},
        ]
    }
    gate = run.trace_batch_gate([incomplete], expected_readings=2)
    assert gate["status"] == "FAIL"
    assert gate["valid_complete_traces"] == 1
    assert gate["failed_readings"] == 1
    assert gate["trace_statuses"] == {"VALID_COMPLETE": 1, "VALID_INCOMPLETE": 1}

    assert run.trace_batch_gate([complete], expected_readings=3)["status"] == "FAIL"
    assert run.trace_batch_gate([], expected_readings=0)["status"] == "PASS"


def test_trace_batch_gate_rejects_a_reading_with_an_execution_error() -> None:
    run = _runner()
    rows = [
        {
            "readings": [
                {
                    "error": "RuntimeError",
                    "trace": {"status": "VALID_COMPLETE", "valid": True, "complete": True},
                }
            ]
        }
    ]
    gate = run.trace_batch_gate(rows, expected_readings=1)
    assert gate["status"] == "FAIL"
    assert gate["valid_complete_traces"] == 0
    assert gate["failed_readings"] == 1


def test_trace_batch_gate_requires_unique_expected_problem_and_seed_pairs() -> None:
    run = _runner()
    complete = {"status": "VALID_COMPLETE", "valid": True, "complete": True}
    rows = [
        {
            "problem_key": "problem-a",
            "readings": [
                {"seed": 0, "trace": complete},
                {"seed": 1, "trace": complete},
            ],
        },
        {
            "problem_key": "problem-b",
            "readings": [
                {"seed": 0, "trace": complete},
            ],
        },
    ]
    expected = {("problem-a", 0), ("problem-a", 1), ("problem-b", 0)}
    passed = run.trace_batch_gate(rows, 3, expected_reading_ids=expected)
    assert passed["status"] == "PASS"
    assert passed["unique_reading_ids"] == 3
    assert passed["duplicate_reading_count"] == 0
    assert passed["missing_reading_count"] == 0
    assert passed["unexpected_reading_count"] == 0

    duplicate_and_missing = [
        {
            "problem_key": "problem-a",
            "readings": [
                {"seed": 0, "trace": complete},
                {"seed": 0, "trace": complete},
            ],
        },
        {
            "problem_key": "problem-b",
            "readings": [
                {"seed": 0, "trace": complete},
            ],
        },
    ]
    failed = run.trace_batch_gate(duplicate_and_missing, 3, expected_reading_ids=expected)
    assert failed["status"] == "FAIL"
    assert failed["duplicate_reading_count"] == 1
    assert failed["missing_reading_count"] == 1
    assert failed["unexpected_reading_count"] == 0


def test_full_search_evaluator_matches_truth_candidates_only_after_search(monkeypatch) -> None:
    run = _runner()
    events = [
        {
            "event": "candidate_received",
            "proposer_id": "first_pass",
            "candidate_id": "first-1",
            "source_candidate_id": "first-1",
            "formula": "a + b",
        },
        {
            "event": "candidate_received",
            "proposer_id": "portfolio",
            "candidate_id": "p-1",
            "source_candidate_id": "p-1",
            "formula": "a * b",
        },
        {
            "event": "proposer_completed",
            "proposer_id": "portfolio",
            "proposals": 2,
        },
    ]
    monkeypatch.setattr(
        run.nsb,
        "counted",
        lambda formula, _problem, _rows: "the law" if formula == "a + b" else "wrong",
    )

    identities, scoring_failures = run.evaluator_trace_truth_source_candidate_ids(
        events, object(), {}
    )

    assert identities == [("first_pass", "first-1")]
    assert scoring_failures == 0


def test_full_search_evaluator_failures_are_counted_not_misclassified(monkeypatch) -> None:
    run = _runner()

    def fail_scoring(_formula, _problem, _rows):
        raise ArithmeticError("controlled evaluator failure")

    monkeypatch.setattr(run.nsb, "counted", fail_scoring)
    events = [
        {
            "event": "candidate_received",
            "proposer_id": "p",
            "candidate_id": "candidate-1",
            "source_candidate_id": "candidate-1",
            "formula": "a + b",
        }
    ]
    identities, scoring_failures = run.evaluator_trace_truth_source_candidate_ids(
        events, object(), {}
    )

    assert identities == []
    assert scoring_failures == 1


def test_future_diagnosis_metadata_identifies_selected_generator_and_actual_count(
    tmp_path: Path,
) -> None:
    import json

    run = _runner()
    expected = {
        "drawn": (run.SEED, run.DRAWN, None),
        "drawn2": (run.SEED_2, run.DRAWN_2, run.NOISE_2),
        "drawn3": (run.SEED_3, run.DRAWN_3, run.NOISE_3),
        "traps": (None, run.TRAPS, None),
        "traps3": (None, run.TRAPS_3, run.NOISE_3),
    }
    for name, (seed, count, noise) in expected.items():
        meta = run.generation_settings(name)
        assert (meta["seed"], meta["drawn"], meta["fixed_noise"]) == (seed, count, noise)
        out = tmp_path / name
        out.mkdir()
        assert run.main(["collect", "--set", name, "--out", str(out)]) == 0
        record = json.loads((out / "wrong_report_diagnosis.json").read_text())
        assert record["seed"] == seed and record["settings"]["drawn"] == count
        assert record["settings"]["collected_rows"] == 0
        assert record["settings"]["generator"] == meta["generator"]
