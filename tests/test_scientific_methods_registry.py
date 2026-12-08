from __future__ import annotations

import copy
from pathlib import Path

import pytest

from apedp_dyn.research.registry import (
    RegistryValidationError,
    load_registry,
    validate_registry,
)


def test_checked_in_registry_loads_and_validates() -> None:
    registry = load_registry()
    assert len(registry["source_records"]) == 33
    assert len(registry["capabilities"]) == 10
    assert len(registry["benchmark_families"]) == 8


def test_all_five_verdicts_are_used_and_kept_distinct_from_mapping_status() -> None:
    registry = load_registry()
    verdicts = {record["verdict"] for record in registry["source_records"]}
    assert verdicts == {"Adopt", "Adapt", "Benchmark", "Historical", "Hold"}
    assert all(
        record["repository_mapping"]["status"]
        in {
            "principle_present",
            "partial_conceptual_overlap",
            "experimental_adaptation",
            "challenge_fixture_only",
            "benchmark_reference_only",
            "not_mapped",
            "historical_only",
            "held",
        }
        for record in registry["source_records"]
    )


def test_bibliographic_catalog_is_not_mislabeled_as_primary_source() -> None:
    registry = load_registry()
    qian = next(item for item in registry["source_records"] if item["source_id"] == "SRC-11")
    assert qian["citation_status"] == "verified_bibliographic_catalog"
    assert "not a publisher-hosted full text" in qian["citation_verification_note"]


def test_historical_archive_locator_is_not_mislabeled_as_original_scan() -> None:
    registry = load_registry()
    frisch_peierls = next(
        item for item in registry["source_records"] if item["source_id"] == "SRC-13"
    )
    assert frisch_peierls["citation_status"] == "verified_historical_archive_locator"
    assert "not an authenticated scan" in frisch_peierls["citation_verification_note"]


def test_turing_and_process_supervision_publication_dates_are_not_collapsed() -> None:
    registry = load_registry()
    turing = next(item for item in registry["source_records"] if item["source_id"] == "SRC-07")
    verify = next(item for item in registry["source_records"] if item["source_id"] == "SRC-18")
    assert turing["year"] == 1937
    assert turing["initial_submission_year"] == 1936
    assert verify["year"] == 2024
    assert verify["preprint_year"] == 2023


def test_challenge_fixture_is_not_mislabeled_as_replication() -> None:
    registry = load_registry()
    alpha_tensor = next(
        item for item in registry["source_records"] if item["source_id"] == "SRC-14"
    )
    assert alpha_tensor["repository_mapping"]["status"] == "challenge_fixture_only"
    assert alpha_tensor["replication_status"] == "challenge_fixture_only"
    assert "not an AlphaTensor search/training reproduction" in alpha_tensor["repository_mapping"]["scope_note"]


def test_unresolved_cases_remain_held() -> None:
    registry = load_registry()
    statuses = {
        item["source_id"]: item["repository_mapping"]["status"]
        for item in registry["source_records"]
    }
    assert statuses["SRC-29"] == "held"
    assert statuses["SRC-32"] == "held"


def test_registry_query_helpers_return_traceable_sources() -> None:
    from apedp_dyn.research import (
        get_source_record,
        sources_by_mapping_status,
        sources_for_benchmark,
        sources_for_capability,
    )

    registry = load_registry()
    assert get_source_record(registry, "SRC-14")["title"].startswith(
        "Discovering Faster Matrix Multiplication"
    )
    assert "SRC-14" in {
        item["source_id"] for item in sources_for_capability(registry, "CAP-01")
    }
    assert "SRC-27" in {
        item["source_id"] for item in sources_for_benchmark(registry, "BM-01")
    }
    assert all(
        item["repository_mapping"]["status"] == "not_mapped"
        for item in sources_by_mapping_status(registry, "not_mapped")
    )


def test_registry_query_helpers_reject_unknown_ids_and_statuses() -> None:
    from apedp_dyn.research import (
        get_source_record,
        sources_by_mapping_status,
        sources_for_benchmark,
        sources_for_capability,
    )

    registry = load_registry()
    with pytest.raises(KeyError, match="Unknown source ID"):
        get_source_record(registry, "SRC-UNKNOWN")
    with pytest.raises(KeyError, match="Unknown capability ID"):
        sources_for_capability(registry, "CAP-UNKNOWN")
    with pytest.raises(KeyError, match="Unknown benchmark ID"):
        sources_for_benchmark(registry, "BM-UNKNOWN")
    with pytest.raises(ValueError, match="Unknown repository mapping status"):
        sources_by_mapping_status(registry, "implemented_everything")


def test_duplicate_source_ids_are_rejected() -> None:
    registry = load_registry()
    invalid = copy.deepcopy(registry)
    invalid["source_records"][1]["source_id"] = invalid["source_records"][0]["source_id"]
    assert any("source IDs must be unique" in error for error in validate_registry(invalid))


def test_unknown_capability_reference_is_rejected() -> None:
    registry = load_registry()
    invalid = copy.deepcopy(registry)
    invalid["source_records"][0]["capability_ids"].append("CAP-UNKNOWN")
    assert any("unknown IDs" in error for error in validate_registry(invalid))


def test_unknown_benchmark_source_reference_is_rejected() -> None:
    registry = load_registry()
    invalid = copy.deepcopy(registry)
    invalid["benchmark_families"][0]["references"].append("SRC-UNKNOWN")
    assert any(
        "references contains unknown source IDs" in error
        for error in validate_registry(invalid)
    )


def test_unsupported_verdict_is_rejected() -> None:
    registry = load_registry()
    invalid = copy.deepcopy(registry)
    invalid["source_records"][0]["verdict"] = "Promote"
    assert any("five registered verdicts" in error for error in validate_registry(invalid))


def test_repository_path_traversal_is_rejected() -> None:
    registry = load_registry()
    invalid = copy.deepcopy(registry)
    invalid["source_records"][0]["repository_mapping"]["paths"] = ["../outside.py"]
    assert any("unsafe repository path" in error for error in validate_registry(invalid))


def test_missing_repository_path_is_rejected(tmp_path: Path) -> None:
    registry = load_registry()
    invalid = copy.deepcopy(registry)
    errors = validate_registry(
        invalid,
        repository_root=tmp_path,
        check_repository_paths=True,
    )
    assert any("missing repository file" in error for error in errors)



def test_load_registry_rejects_non_object_root_with_validation_error(tmp_path: Path) -> None:
    malformed = tmp_path / "registry.json"
    malformed.write_text("[]", encoding="utf-8")

    with pytest.raises(RegistryValidationError, match="Registry root must be a JSON object"):
        load_registry(malformed)


def test_validation_can_be_run_without_resolving_local_paths() -> None:
    registry = load_registry(check_repository_paths=False)
    assert registry["registry_id"] == "SCIENTIFIC-METHODS-DISCOVERY-KB"
