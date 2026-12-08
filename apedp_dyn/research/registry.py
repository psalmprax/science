"""Load and validate the curated scientific methods registry.

The registry is deliberately data-only. Validation is local and deterministic;
it does not fetch papers, infer novelty, or claim that a method is reproduced.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = REPOSITORY_ROOT / "research" / "scientific_methods_registry.json"

ALLOWED_VERDICTS = {"Adopt", "Adapt", "Benchmark", "Historical", "Hold"}
ALLOWED_MAPPING_STATUSES = {
    "principle_present",
    "partial_conceptual_overlap",
    "experimental_adaptation",
    "challenge_fixture_only",
    "benchmark_reference_only",
    "not_mapped",
    "historical_only",
    "held",
}
ALLOWED_CITATION_STATUSES = {
    "verified_primary_source",
    "primary_url_pinned_not_reopened",
    "url_not_pinned",
    "user_supplied_reference_only",
    "verified_bibliographic_catalog",
    "verified_historical_archive_locator",
}
ALLOWED_REPLICATION_STATUSES = {
    "historical_only",
    "challenge_fixture_only",
    "partial_adaptation",
    "not_a_source_replication",
    "benchmark_candidate",
    "held",
    "not_reproduced",
}


class RegistryValidationError(ValueError):
    """Raised when the registry violates its local integrity contract."""


def validate_registry(
    payload: dict[str, Any],
    *,
    repository_root: Path | None = None,
    check_repository_paths: bool = True,
) -> list[str]:
    """Return all schema and cross-reference errors in a registry payload."""
    errors: list[str] = []
    root = Path(repository_root) if repository_root is not None else REPOSITORY_ROOT

    if payload.get("schema_version") != "1.0.0":
        errors.append("schema_version must be '1.0.0'")
    if payload.get("registry_id") != "SCIENTIFIC-METHODS-DISCOVERY-KB":
        errors.append("registry_id is missing or invalid")

    capabilities = payload.get("capabilities")
    benchmarks = payload.get("benchmark_families")
    records = payload.get("source_records")
    reviews = payload.get("supplementary_reviews")
    pending = payload.get("additional_references_pending_normalization")

    for name, value in (
        ("capabilities", capabilities),
        ("benchmark_families", benchmarks),
        ("source_records", records),
        ("supplementary_reviews", reviews),
        ("additional_references_pending_normalization", pending),
    ):
        if not isinstance(value, list):
            errors.append(f"{name} must be a list")

    if not isinstance(capabilities, list):
        capabilities = []
    if not isinstance(benchmarks, list):
        benchmarks = []
    if not isinstance(records, list):
        records = []
    if not isinstance(reviews, list):
        reviews = []
    if not isinstance(pending, list):
        pending = []

    capability_ids = [item.get("id") for item in capabilities if isinstance(item, dict)]
    benchmark_ids = [item.get("id") for item in benchmarks if isinstance(item, dict)]
    review_ids = [item.get("id") for item in reviews if isinstance(item, dict)]

    for label, values in (
        ("capability", capability_ids),
        ("benchmark", benchmark_ids),
        ("review", review_ids),
    ):
        if len(values) != len(set(values)):
            errors.append(f"{label} IDs must be unique")

    source_ids: list[str] = []
    for index, record in enumerate(records):
        prefix = f"source_records[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{prefix} must be an object")
            continue

        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            errors.append(f"{prefix}.source_id must be a non-empty string")
        else:
            source_ids.append(source_id)

        for field in (
            "title",
            "source_kind",
            "publication_status",
            "contribution_claim",
            "transferable_method",
            "assumptions_and_scope",
            "failure_modes_or_limitations",
        ):
            if not isinstance(record.get(field), str) or not record[field].strip():
                errors.append(f"{prefix}.{field} must be a non-empty string")

        if record.get("verdict") not in ALLOWED_VERDICTS:
            errors.append(f"{prefix}.verdict is not one of the five registered verdicts")

        if record.get("citation_status") not in ALLOWED_CITATION_STATUSES:
            errors.append(f"{prefix}.citation_status is not recognised")

        if record.get("replication_status") not in ALLOWED_REPLICATION_STATUSES:
            errors.append(f"{prefix}.replication_status is not recognised")

        if not isinstance(record.get("year"), int) or not 1800 <= record["year"] <= 2100:
            errors.append(f"{prefix}.year must be an integer between 1800 and 2100")

        if not isinstance(record.get("strategic_priority"), int) or record["strategic_priority"] not in {1, 2, 3, 4}:
            errors.append(f"{prefix}.strategic_priority must be 1, 2, 3 or 4")

        for ref_field, allowed in (
            ("capability_ids", set(capability_ids)),
            ("benchmark_family_ids", set(benchmark_ids)),
        ):
            refs = record.get(ref_field)
            if not isinstance(refs, list):
                errors.append(f"{prefix}.{ref_field} must be a list")
                continue
            unknown = sorted(set(refs) - allowed)
            if unknown:
                errors.append(f"{prefix}.{ref_field} contains unknown IDs: {unknown}")

        mapping = record.get("repository_mapping")
        if not isinstance(mapping, dict):
            errors.append(f"{prefix}.repository_mapping must be an object")
            continue

        if mapping.get("status") not in ALLOWED_MAPPING_STATUSES:
            errors.append(f"{prefix}.repository_mapping.status is not recognised")

        paths = mapping.get("paths")
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            errors.append(f"{prefix}.repository_mapping.paths must be a list of strings")
            continue

        for path in paths:
            candidate = Path(path)
            if candidate.is_absolute() or ".." in candidate.parts:
                errors.append(f"{prefix} contains an unsafe repository path: {path}")
            elif check_repository_paths and not (root / candidate).is_file():
                errors.append(f"{prefix} maps to a missing repository file: {path}")

        url = record.get("primary_source_url")
        if url is not None and (
            not isinstance(url, str)
            or not (url.startswith("https://") or url.startswith("http://"))
        ):
            errors.append(f"{prefix}.primary_source_url must be an HTTP(S) URL or null")

        if record.get("citation_status") == "verified_primary_source" and not url:
            errors.append(f"{prefix} cannot be marked verified without a primary source URL")

        if mapping.get("status") in {"challenge_fixture_only", "experimental_adaptation"} and not paths:
            errors.append(f"{prefix} requires repository paths for its claimed mapped status")

    if len(source_ids) != len(set(source_ids)):
        errors.append("source IDs must be unique")

    known_source_ids = set(source_ids)
    for index, benchmark in enumerate(benchmarks):
        prefix = f"benchmark_families[{index}]"
        if not isinstance(benchmark, dict):
            errors.append(f"{prefix} must be an object")
            continue
        for field in ("name", "outcome"):
            if not isinstance(benchmark.get(field), str) or not benchmark[field].strip():
                errors.append(f"{prefix}.{field} must be a non-empty string")
        references = benchmark.get("references")
        if not isinstance(references, list):
            errors.append(f"{prefix}.references must be a list")
        else:
            unknown = sorted(set(references) - known_source_ids)
            if unknown:
                errors.append(f"{prefix}.references contains unknown source IDs: {unknown}")
        for field in ("metrics", "controls"):
            if not isinstance(benchmark.get(field), list) or any(
                not isinstance(value, str) or not value.strip()
                for value in benchmark.get(field, [])
            ):
                errors.append(f"{prefix}.{field} must be a list of non-empty strings")

    expected = payload.get("cohort_expected_size")
    if expected != len(records):
        errors.append(
            f"cohort_expected_size is {expected!r}, but registry contains {len(records)} source records"
        )

    for index, review in enumerate(reviews):
        prefix = f"supplementary_reviews[{index}]"
        if not isinstance(review, dict):
            errors.append(f"{prefix} must be an object")
            continue
        path = review.get("path")
        if not isinstance(path, str) or Path(path).is_absolute() or ".." in Path(path).parts:
            errors.append(f"{prefix}.path must be a safe repository-relative path")
        elif check_repository_paths and not (root / path).is_file():
            errors.append(f"{prefix} points to a missing repository file: {path}")

    known_review_ids = set(review_ids)
    for index, item in enumerate(pending):
        prefix = f"additional_references_pending_normalization[{index}]"
        if not isinstance(item, dict) or not item.get("title"):
            errors.append(f"{prefix} must be an object with a title")
            continue
        if item.get("source_review") not in known_review_ids:
            errors.append(f"{prefix}.source_review references an unknown review ID")
        if item.get("status") != "mentioned_in_prior_review_not_yet_normalized" and not isinstance(item.get("status"), str):
            errors.append(f"{prefix}.status must be explicit")

    return errors


def get_source_record(registry: dict[str, Any], source_id: str) -> dict[str, Any]:
    """Return one source by stable ID or raise KeyError."""
    for record in registry["source_records"]:
        if record["source_id"] == source_id:
            return cast(dict[str, Any], record)
    raise KeyError(f"Unknown source ID: {source_id}")


def sources_for_capability(
    registry: dict[str, Any], capability_id: str
) -> tuple[dict[str, Any], ...]:
    """Return sources mapped to a capability, preserving registry order."""
    known = {item["id"] for item in registry["capabilities"]}
    if capability_id not in known:
        raise KeyError(f"Unknown capability ID: {capability_id}")
    return tuple(
        record
        for record in registry["source_records"]
        if capability_id in record["capability_ids"]
    )


def sources_for_benchmark(
    registry: dict[str, Any], benchmark_id: str
) -> tuple[dict[str, Any], ...]:
    """Return source records referenced by a benchmark family."""
    matches = [
        item for item in registry["benchmark_families"]
        if item["id"] == benchmark_id
    ]
    if not matches:
        raise KeyError(f"Unknown benchmark ID: {benchmark_id}")
    source_ids = set(matches[0]["references"])
    return tuple(
        record for record in registry["source_records"]
        if record["source_id"] in source_ids
    )


def sources_by_mapping_status(
    registry: dict[str, Any], status: str
) -> tuple[dict[str, Any], ...]:
    """Return sources with one exact repository-mapping status."""
    if status not in ALLOWED_MAPPING_STATUSES:
        raise ValueError(f"Unknown repository mapping status: {status}")
    return tuple(
        record
        for record in registry["source_records"]
        if record["repository_mapping"]["status"] == status
    )


def load_registry(
    path: Path | str | None = None,
    *,
    check_repository_paths: bool = True,
) -> dict[str, Any]:
    """Load JSON registry and raise RegistryValidationError on any integrity error."""
    registry_path = Path(path) if path is not None else DEFAULT_REGISTRY_PATH
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RegistryValidationError(f"Unable to load registry at {registry_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise RegistryValidationError("Registry root must be a JSON object")

    errors = validate_registry(
        payload,
        repository_root=registry_path.resolve().parents[1] if path is not None else REPOSITORY_ROOT,
        check_repository_paths=check_repository_paths,
    )
    if errors:
        raise RegistryValidationError("Registry validation failed:\n- " + "\n- ".join(errors))
    return payload


def main() -> int:
    """Validate the checked-in registry as a simple CI-friendly command."""
    payload = load_registry()
    print(
        f"Registry valid: {len(payload['source_records'])} curated sources, "
        f"{len(payload['capabilities'])} capabilities, "
        f"{len(payload['benchmark_families'])} benchmark families."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
