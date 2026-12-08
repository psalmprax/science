"""Conservative evaluator-side attribution for equation-search misses.

The evaluator supplies candidate IDs matched to the known law after search.
This module consumes only the observation-safe trace and those evaluator-side
IDs. It never gives truth labels to a proposer and never guesses why a
candidate was absent.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .search_trace import audit_search_trace

SCHEMA = "apedp.search-miss-attribution/v1"

OUT_OF_VOCABULARY = "OUT_OF_VOCABULARY"
REPRESENTATION_NOT_CONSTRUCTED = "REPRESENTATION_NOT_CONSTRUCTED"
NOT_GENERATED_WITHIN_BUDGET = "NOT_GENERATED_WITHIN_BUDGET"
GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE = "GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE"
FIT_OR_NUMERICAL_FAILURE = "FIT_OR_NUMERICAL_FAILURE"
DUPLICATED_OR_PRUNED = "DUPLICATED_OR_PRUNED"
DISPLACED_FROM_CANDIDATE_POOL = "DISPLACED_FROM_CANDIDATE_POOL"
CANDIDATE_PRESENT_BUT_NOT_SELECTED = "CANDIDATE_PRESENT_BUT_NOT_SELECTED"
OBSERVATIONALLY_NON_IDENTIFIABLE = "OBSERVATIONALLY_NON_IDENTIFIABLE"
INSUFFICIENT_OR_INVALID_EVALUATION = "INSUFFICIENT_OR_INVALID_EVALUATION"
UNKNOWN = "UNKNOWN"
RECOVERED = "RECOVERED"
MULTIPLE_CAUSES = "MULTIPLE_CAUSES"

# These causes require complete grammar/representation/generator accounting.
# The current refined-route trace does not yet record that evidence; absence
# from candidate_received is deliberately not enough to assign one.
PRE_GENERATION_CAUSES = frozenset({
    OUT_OF_VOCABULARY,
    REPRESENTATION_NOT_CONSTRUCTED,
    NOT_GENERATED_WITHIN_BUDGET,
})

_PARSE_FAILURE_EVENTS = frozenset({
    "candidate_parse_failed",
    "candidate_parse_succeeded_but_unmapped",
    "candidate_mapping_failed",
})
_FIT_FAILURE_EVENTS = frozenset({"candidate_fit_failed"})
_EQUIVALENCE_OUTCOMES = frozenset({"equivalent_after_contrast", "equivalent_exact"})


def _source_id(event: Mapping[str, Any]) -> str | None:
    value = event.get("source_candidate_id")
    if value is None and event.get("event") == "candidate_received":
        value = event.get("candidate_id")
    return str(value) if value is not None else None


def _result(
    category: str,
    *,
    trace_status: str,
    evaluation_complete: bool,
    candidate_results: list[dict[str, Any]] | None = None,
    evidence: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "category": category,
        "trace_status": trace_status,
        "evaluation_complete": evaluation_complete,
        "candidate_results": candidate_results or [],
        "evidence": evidence or [],
    }


def attribute_search_miss(
    events: Iterable[Mapping[str, Any]],
    *,
    truth_source_candidate_ids: Iterable[str],
) -> dict[str, Any]:
    """Attribute a known-law miss using evaluator-matched source candidate IDs.

    truth_source_candidate_ids must be produced by an evaluator that compares
    generated formulas with the held-back benchmark law after proposer
    execution. IDs refer to candidate_received.source_candidate_id (or its
    candidate_id fallback), never to truth data stored in the trace.

    The function emits a cause only when a trace event supports it. In
    particular, absence of a matching candidate does not distinguish an
    out-of-vocabulary law, an unconstructed representation, or a candidate
    that was not generated within budget; those cases remain UNKNOWN until
    generator and representation coverage are recorded independently.
    """
    records = list(events)
    audit = audit_search_trace(records)
    trace_status = str(audit.get("status", "INVALID"))
    evaluation_complete = bool(audit.get("complete", False))

    if not audit.get("valid", False):
        return _result(
            INSUFFICIENT_OR_INVALID_EVALUATION,
            trace_status=trace_status,
            evaluation_complete=False,
            evidence=["The trace failed structural or integrity validation."],
        )

    wanted: list[str] = []
    for candidate_id in truth_source_candidate_ids:
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("truth_source_candidate_ids must contain non-empty strings")
        if candidate_id not in wanted:
            wanted.append(candidate_id)

    received = {
        source_id
        for event in records
        if isinstance(event, Mapping) and event.get("event") == "candidate_received"
        for source_id in [_source_id(event)]
        if source_id is not None
    }
    selected_events = [
        event for event in records
        if isinstance(event, Mapping) and event.get("event") == "candidate_selected_for_pool"
    ]
    pool_by_source: dict[str, list[str]] = {}
    for event in selected_events:
        source_id = _source_id(event)
        candidate_id = event.get("candidate_id")
        if source_id is not None and candidate_id is not None:
            pool_by_source.setdefault(source_id, []).append(str(candidate_id))

    final_outcomes = {
        str(event.get("candidate_id")): event
        for event in records
        if isinstance(event, Mapping)
        and event.get("event") == "candidate_final_outcome"
        and event.get("candidate_id") is not None
    }
    contrast_equivalents: set[str] = set()
    for event in records:
        if not isinstance(event, Mapping) or event.get("event") != "contrast_completed":
            continue
        if event.get("verdict") == "equivalent_class":
            contrast_equivalents.update(
                str(item) for item in event.get("equivalent_candidate_ids", [])
            )
            survivor = event.get("survivor_candidate_id")
            if survivor is not None:
                contrast_equivalents.add(str(survivor))

    candidate_results: list[dict[str, Any]] = []
    for source_id in wanted:
        source_events = [
            event for event in records
            if isinstance(event, Mapping) and _source_id(event) == source_id
        ]
        names = {str(event.get("event")) for event in source_events}
        evidence: list[str] = []

        if source_id not in received:
            category = UNKNOWN
            evidence.append("The evaluator-matched source candidate ID is absent from candidate_received.")
        elif names.intersection(_PARSE_FAILURE_EVENTS):
            category = GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE
            evidence.extend(sorted(names.intersection(_PARSE_FAILURE_EVENTS)))
        elif _FIT_FAILURE_EVENTS.intersection(names) or any(
            event.get("event") == "candidate_excluded"
            and event.get("reason") == "non_finite_fit"
            for event in source_events
        ):
            category = FIT_OR_NUMERICAL_FAILURE
            evidence.append("The matched candidate has an explicit fit failure or non-finite-fit exclusion.")
        else:
            pool_ids = pool_by_source.get(source_id, [])
            if pool_ids:
                outcomes = [final_outcomes.get(candidate_id) for candidate_id in pool_ids]
                if any(outcome and outcome.get("selected") is True for outcome in outcomes):
                    category = RECOVERED
                    evidence.append("A matched candidate entered the confirmation pool and was selected.")
                elif any(
                    outcome
                    and (
                        outcome.get("outcome") in _EQUIVALENCE_OUTCOMES
                        or candidate_id in contrast_equivalents
                    )
                    for candidate_id, outcome in zip(pool_ids, outcomes, strict=True)
                ):
                    category = OBSERVATIONALLY_NON_IDENTIFIABLE
                    evidence.append(
                        "The matched candidate was retained in an equivalence class on the recorded confirmation data."
                    )
                elif all(outcome is not None for outcome in outcomes):
                    category = CANDIDATE_PRESENT_BUT_NOT_SELECTED
                    evidence.append(
                        "The matched candidate entered the confirmation pool but was not selected."
                    )
                else:
                    category = INSUFFICIENT_OR_INVALID_EVALUATION
                    evidence.append("A matched pool candidate lacks a final disposition.")
            else:
                excluded = [
                    event for event in source_events
                    if event.get("event") == "candidate_excluded"
                ]
                if any(event.get("reason") == "candidate_pool_limit" for event in excluded):
                    category = DISPLACED_FROM_CANDIDATE_POOL
                    evidence.append("The matched candidate was explicitly excluded by the candidate-pool limit.")
                elif any(event.get("event") == "candidate_deduplicated" for event in source_events):
                    deduplicated_ids = {
                        str(event.get("candidate_id"))
                        for event in source_events
                        if event.get("event") == "candidate_deduplicated"
                        and event.get("candidate_id") is not None
                    }
                    reconstructed_ids = {
                        str(item.get("candidate_id"))
                        for item in audit.get("reconstructed_pool", [])
                        if isinstance(item, Mapping) and item.get("candidate_id") is not None
                    }
                    if deduplicated_ids.intersection(reconstructed_ids):
                        category = UNKNOWN
                        evidence.append(
                            "The duplicate fitted ID is in the retained pool; deduplication did not prove loss of the law."
                        )
                    else:
                        category = DUPLICATED_OR_PRUNED
                        evidence.append("The matched candidate was explicitly deduplicated before pool admission.")
                elif not evaluation_complete:
                    category = INSUFFICIENT_OR_INVALID_EVALUATION
                    evidence.append("The trace is incomplete and contains no terminal event proving the candidate's fate.")
                else:
                    category = UNKNOWN
                    evidence.append(
                        "No trace event proves why the evaluator-matched law was absent from the confirmation pool."
                    )

        candidate_results.append({
            "source_candidate_id": source_id,
            "category": category,
            "pool_candidate_ids": pool_by_source.get(source_id, []),
            "evidence": evidence,
        })

    if not candidate_results:
        category = UNKNOWN if evaluation_complete else INSUFFICIENT_OR_INVALID_EVALUATION
        evidence = [
            "No evaluator-matched generated candidate IDs were supplied.",
            "A complete trace with no matched candidate does not prove a pre-generation cause.",
        ]
        if not evaluation_complete:
            evidence.append("The trace is structurally valid but incomplete.")
        return _result(
            category,
            trace_status=trace_status,
            evaluation_complete=evaluation_complete,
            evidence=evidence,
        )

    categories = {item["category"] for item in candidate_results}
    category = next(iter(categories)) if len(categories) == 1 else MULTIPLE_CAUSES
    return _result(
        category,
        trace_status=trace_status,
        evaluation_complete=evaluation_complete,
        candidate_results=candidate_results,
        evidence=[
            "Attributions are limited to evaluator-matched candidate IDs and explicit trace events.",
            "Pre-generation causes are never inferred from candidate absence.",
        ],
    )
