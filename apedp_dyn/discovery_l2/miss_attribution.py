"""Conservative evaluator-side attribution for equation-search misses.

The evaluator supplies candidate identities matched to the known law after
search. This module consumes only the observation-safe trace and those
evaluator-side identities. It never gives truth labels to a proposer and never
guesses why a candidate was absent.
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
CandidateIdentity = tuple[str, str]


def _identity(event: Mapping[str, Any]) -> CandidateIdentity | None:
    proposer_id = event.get("proposer_id")
    source_id = event.get("source_candidate_id")
    if source_id is None and event.get("event") == "candidate_received":
        source_id = event.get("candidate_id")
    if not isinstance(proposer_id, str) or not proposer_id:
        return None
    if source_id is None or not str(source_id):
        return None
    return proposer_id, str(source_id)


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


def _normalise_identities(
    selectors: Iterable[str | CandidateIdentity],
    received: set[CandidateIdentity],
) -> list[tuple[CandidateIdentity | None, str | None, str | None]]:
    """Resolve legacy source IDs only when they identify exactly one proposer receipt."""
    resolved: list[tuple[CandidateIdentity | None, str | None, str | None]] = []
    seen: set[CandidateIdentity] = set()
    for selector in selectors:
        if isinstance(selector, str) and selector.strip():
            matches = sorted(identity for identity in received if identity[1] == selector)
            if len(matches) == 1:
                identity = matches[0]
                if identity not in seen:
                    resolved.append((identity, None, None))
                    seen.add(identity)
            elif not matches:
                resolved.append((None, None, selector))
            else:
                resolved.append((None, "ambiguous", selector))
        elif (
            isinstance(selector, tuple)
            and len(selector) == 2
            and all(isinstance(part, str) and part.strip() for part in selector)
        ):
            identity = (selector[0], selector[1])
            if identity not in seen:
                resolved.append((identity if identity in received else None, None, selector[1]))
                seen.add(identity)
        else:
            raise ValueError(
                "truth_source_candidate_ids must contain non-empty source IDs "
                "or (proposer_id, source_candidate_id) pairs"
            )
    return resolved


def attribute_search_miss(
    events: Iterable[Mapping[str, Any]],
    *,
    truth_source_candidate_ids: Iterable[str | CandidateIdentity],
) -> dict[str, Any]:
    """Attribute a known-law miss using evaluator-matched source candidate IDs.

    IDs must be matched by an evaluator after proposer execution. A plain
    source_candidate_id is accepted only when unique in the trace; otherwise
    pass the (proposer_id, source_candidate_id) pair. Truth labels are never
    stored in the trace or supplied to the proposer.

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

    received = {
        identity
        for event in records
        if isinstance(event, Mapping) and event.get("event") == "candidate_received"
        for identity in [_identity(event)]
        if identity is not None
    }
    resolved = _normalise_identities(truth_source_candidate_ids, received)

    pool_by_source: dict[CandidateIdentity, list[str]] = {}
    for event in records:
        if not isinstance(event, Mapping) or event.get("event") != "candidate_selected_for_pool":
            continue
        identity = _identity(event)
        candidate_id = event.get("candidate_id")
        if identity is not None and candidate_id is not None:
            pool_by_source.setdefault(identity, []).append(str(candidate_id))

    final_outcomes = {
        str(event.get("candidate_id")): event
        for event in records
        if isinstance(event, Mapping)
        and event.get("event") == "candidate_final_outcome"
        and event.get("candidate_id") is not None
    }
    non_unique_search = any(
        event.get("event") == "search_completed"
        and event.get("action") == "equivalent_class"
        for event in records
    )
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
    for identity, resolution_error, unresolved_source_id in resolved:
        if identity is None:
            reason = (
                "The source candidate ID is ambiguous across proposers; "
                "pass the proposer/source identity pair."
                if resolution_error == "ambiguous"
                else "The evaluator-matched source candidate ID is absent from candidate_received."
            )
            candidate_results.append({
                "proposer_id": None,
                "source_candidate_id": unresolved_source_id,
                "category": UNKNOWN,
                "pool_candidate_ids": [],
                "evidence": [reason],
            })
            continue

        proposer_id, source_id = identity
        pool_ids = pool_by_source.get(identity, [])
        source_events = [
            event for event in records
            if isinstance(event, Mapping) and _identity(event) == identity
        ]
        names = {str(event.get("event")) for event in source_events}
        evidence: list[str] = []

        if names.intersection(_PARSE_FAILURE_EVENTS):
            category = GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE
            evidence.extend(sorted(names.intersection(_PARSE_FAILURE_EVENTS)))
        elif _FIT_FAILURE_EVENTS.intersection(names) or any(
            event.get("event") == "candidate_excluded"
            and event.get("reason") == "non_finite_fit"
            for event in source_events
        ):
            category = FIT_OR_NUMERICAL_FAILURE
            evidence.append(
                "The matched candidate has an explicit fit failure "
                "or non-finite-fit exclusion."
            )
        else:
            if pool_ids:
                outcomes = [final_outcomes.get(candidate_id) for candidate_id in pool_ids]
                if any(
                    outcome
                    and (
                        outcome.get("outcome") in _EQUIVALENCE_OUTCOMES
                        or candidate_id in contrast_equivalents
                        or (
                            non_unique_search
                            and outcome.get("outcome") in {
                                "selected_exact",
                                "survivor_after_contrast",
                            }
                        )
                    )
                    for candidate_id, outcome in zip(pool_ids, outcomes, strict=True)
                ):
                    category = OBSERVATIONALLY_NON_IDENTIFIABLE
                    evidence.append(
                        "The matched candidate was retained in an equivalence class "
                        "on the recorded confirmation data."
                    )
                elif any(outcome and outcome.get("selected") is True for outcome in outcomes):
                    category = RECOVERED
                    evidence.append(
                        "A matched candidate entered the confirmation pool and was selected."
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
                    evidence.append(
                        "The matched candidate was explicitly excluded by the candidate-pool limit."
                    )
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
                    retained_aliases = sorted(deduplicated_ids.intersection(reconstructed_ids))
                    if retained_aliases:
                        alias_outcomes = [
                            final_outcomes.get(candidate_id) for candidate_id in retained_aliases
                        ]
                        if any(
                            outcome
                            and (
                                outcome.get("outcome") in _EQUIVALENCE_OUTCOMES
                                or candidate_id in contrast_equivalents
                            )
                            for candidate_id, outcome in zip(
                                retained_aliases, alias_outcomes, strict=True
                            )
                        ):
                            category = OBSERVATIONALLY_NON_IDENTIFIABLE
                            evidence.append(
                                "The duplicate maps to a retained pool candidate in an "
                                "observational equivalence class."
                            )
                        elif any(
                            outcome and outcome.get("selected") is True
                            for outcome in alias_outcomes
                        ):
                            category = RECOVERED
                            evidence.append(
                                "The duplicate maps to a retained pool candidate that was selected."
                            )
                        elif all(outcome is not None for outcome in alias_outcomes):
                            category = CANDIDATE_PRESENT_BUT_NOT_SELECTED
                            evidence.append(
                                "The duplicate maps to a retained pool candidate "
                                "that was not selected."
                            )
                        else:
                            category = INSUFFICIENT_OR_INVALID_EVALUATION
                            evidence.append(
                                "The duplicate maps to a retained pool candidate "
                                "without a final disposition."
                            )
                        pool_ids = retained_aliases
                    else:
                        category = DUPLICATED_OR_PRUNED
                        evidence.append(
                            "The matched candidate was explicitly deduplicated and no retained "
                            "candidate ID appears in the reconstructed pool."
                        )
                elif not evaluation_complete:
                    category = INSUFFICIENT_OR_INVALID_EVALUATION
                    evidence.append(
                        "The trace is incomplete and contains no terminal event proving "
                        "the candidate's fate."
                    )
                else:
                    category = UNKNOWN
                    evidence.append(
                        "No trace event proves why the evaluator-matched law was absent "
                        "from the confirmation pool."
                    )

        candidate_results.append({
            "proposer_id": proposer_id,
            "source_candidate_id": source_id,
            "category": category,
            "pool_candidate_ids": pool_ids,
            "evidence": evidence,
        })

    if not candidate_results:
        category = UNKNOWN if evaluation_complete else INSUFFICIENT_OR_INVALID_EVALUATION
        evidence = [
            "No evaluator-matched generated candidate IDs were supplied.",
            "A complete trace with no matched candidate does not prove a pre-generation cause.",
            "Pre-generation causes are never inferred from candidate absence.",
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
            "Attributions are limited to evaluator-matched candidate identities "
            "and explicit trace events.",
            "Pre-generation causes are never inferred from candidate absence.",
        ],
    )
