from __future__ import annotations

import hashlib

from apedp_dyn.discovery_l2 import miss_attribution
from apedp_dyn.discovery_l2.search_trace import SearchTrace

_PROVENANCE = {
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
    "dataset_id": "miss-attribution-test",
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


def _trace_with(events, *, pool=(), outcomes=()):
    trace = SearchTrace(run_id="miss-attribution")
    trace.emit("run_started", **_PROVENANCE)
    for event, fields in events:
        trace.emit(event, **fields)
    pool = list(pool)
    trace.emit(
        "candidate_pool_finalized",
        candidate_count=len(pool),
        candidate_ids=[candidate_id for _source, candidate_id, _formula in pool],
    )
    if pool:
        candidate_ids = [candidate_id for _source, candidate_id, _formula in pool]
        equivalent = [
            item["candidate_id"] for item in outcomes
            if item.get("outcome") == "equivalent_after_contrast"
        ]
        verdict = "equivalent_class" if equivalent else "unique"
        survivor = next(
            (item["candidate_id"] for item in outcomes if item.get("selected") is True),
            None,
        )
        eliminated = [
            {
                "candidate": item["candidate_id"],
                "by": survivor,
                "disagreement_sigma": 1.0,
                "log_likelihood_ratio": 1.0,
                "rows": 1,
            }
            for item in outcomes if item.get("outcome") == "eliminated_by_contrast"
        ]
        trace.emit(
            "contrast_started",
            candidate_ids=candidate_ids,
            candidate_count=len(candidate_ids),
            rows_budget=30,
        )
        row_indices = list(range(10))
        row_payload = b"".join(
            index.to_bytes(8, "little", signed=True) for index in row_indices
        )
        design_sha256 = hashlib.sha256(row_payload).hexdigest()
        trace.emit(
            "contrast_measurement_batch",
            batch_index=0,
            row_indices=row_indices,
            newly_measured_row_indices=row_indices,
            row_count=len(row_indices),
        )
        trace.emit(
            "contrast_completed",
            verdict=verdict,
            survivor_candidate_id=survivor,
            equivalent_candidate_ids=equivalent,
            not_comparable_candidate_ids=[],
            rejected_candidate_id=None,
            unresolved_equivalent_candidate_ids=[],
            eliminated_count=len(eliminated),
            eliminated_candidates=eliminated,
            survivor_fit={},
            rows_read=10,
            design_sha256=design_sha256,
        )
    else:
        trace.emit("contrast_skipped", reason="no_usable_candidates")
    for item in outcomes:
        trace.emit(
            "candidate_final_outcome",
            candidate_id=item["candidate_id"],
            outcome=item["outcome"],
            method="contrast",
            selected=item.get("selected", False),
        )
    selected = next(
        (item["candidate_id"] for item in outcomes if item.get("selected") is True),
        None,
    )
    trace.emit(
        "search_completed",
        action=(
            "equivalent_class"
            if any(item.get("outcome") == "equivalent_after_contrast" for item in outcomes)
            else ("confirmed" if selected else "widen_search")
        ),
        selected_candidate_id=selected,
    )
    return trace


def _proposal(source_id="truth-src", proposer_id="p"):
    return [
        ("candidate_received", {
            "proposer_id": proposer_id,
            "candidate_id": source_id,
            "source_candidate_id": source_id,
            "formula": "a + b",
        }),
    ]


def _pool_events(source_id, candidate_id, formula="a + b", *, proposer_id="p", rank=0):
    return [
        ("candidate_mapped_and_polished", {
            "proposer_id": proposer_id,
            "source_candidate_id": source_id,
            "candidate_id": source_id,
            "formula": formula,
        }),
        ("candidate_selected_for_pool", {
            "proposer_id": proposer_id,
            "source_candidate_id": source_id,
            "candidate_id": candidate_id,
            "formula": formula,
            "source": "search",
            "pool_rank": rank,
        }),
    ]


def test_parse_failure_is_attributed_to_the_explicit_trace_event():
    trace = _trace_with(
        [*_proposal(), ("candidate_parse_failed", {
            "proposer_id": "p",
            "source_candidate_id": "truth-src",
            "candidate_id": "truth-src",
            "error_type": "SympifyError",
        })],
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["trace_status"] == "VALID_COMPLETE"
    assert result["category"] == miss_attribution.GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE


def test_unmapped_formula_is_a_terminal_lifecycle_event_and_not_pre_generation():
    trace = _trace_with(
        [*_proposal(), ("candidate_parse_succeeded_but_unmapped", {
            "proposer_id": "p",
            "source_candidate_id": "truth-src",
            "candidate_id": "truth-src",
            "unknown_symbols": ["z"],
            "formula": "a + z",
        })],
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["trace_status"] == "VALID_COMPLETE"
    assert result["category"] == miss_attribution.GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE


def test_non_finite_fit_exclusion_is_a_fit_failure():
    trace = _trace_with(
        [*_proposal(), ("candidate_excluded", {
            "proposer_id": "p",
            "source_candidate_id": "truth-src",
            "candidate_id": "fit-truth",
            "reason": "non_finite_fit",
        })],
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.FIT_OR_NUMERICAL_FAILURE


def test_candidate_pool_limit_is_reported_as_displacement():
    trace = _trace_with(
        [*_proposal(), ("candidate_excluded", {
            "proposer_id": "p",
            "source_candidate_id": "truth-src",
            "candidate_id": "truth-src",
            "reason": "candidate_pool_limit",
        })],
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.DISPLACED_FROM_CANDIDATE_POOL


def test_deduplication_alias_uses_the_retained_candidate_outcome():
    events = [
        ("candidate_received", {
            "proposer_id": "first_pass",
            "candidate_id": "first_pass",
            "source_candidate_id": "first_pass",
            "formula": "a + b",
        }),
        ("candidate_selected_for_pool", {
            "proposer_id": "first_pass",
            "source_candidate_id": "first_pass",
            "candidate_id": "fit-retained",
            "formula": "a + b",
            "source": "first_pass",
            "pool_rank": 0,
        }),
        *_proposal(),
        ("candidate_deduplicated", {
            "proposer_id": "p",
            "source_candidate_id": "truth-src",
            "candidate_id": "fit-retained",
            "retained_source": "first_pass",
            "formula": "a + b",
        }),
    ]
    outcomes = [
        {
            "candidate_id": "fit-retained",
            "outcome": "survivor_after_contrast",
            "selected": True,
        }
    ]
    trace = _trace_with(events, pool=[
        ("first_pass", "fit-retained", "a + b"),
    ], outcomes=outcomes)
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.RECOVERED
    assert result["candidate_results"][0]["pool_candidate_ids"] == ["fit-retained"]


def test_candidate_in_confirmation_pool_but_not_selected_is_identified():
    events = _proposal() + _pool_events("truth-src", "fit-truth")
    events += _proposal("rival-src")
    events += _pool_events("rival-src", "fit-rival", "a - b", rank=1)
    outcomes = [
        {"candidate_id": "fit-truth", "outcome": "eliminated_by_contrast"},
        {"candidate_id": "fit-rival", "outcome": "survivor_after_contrast", "selected": True},
    ]
    trace = _trace_with(events, pool=[
        ("truth-src", "fit-truth", "a + b"),
        ("rival-src", "fit-rival", "a - b"),
    ], outcomes=outcomes)
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.CANDIDATE_PRESENT_BUT_NOT_SELECTED


def test_equivalence_class_is_reported_as_observational_non_identifiability():
    events = _proposal() + _pool_events("truth-src", "fit-truth")
    events += _proposal("rival-src")
    events += _pool_events("rival-src", "fit-rival", "a - b", rank=1)
    outcomes = [
        {"candidate_id": "fit-truth", "outcome": "survivor_after_contrast", "selected": True},
        {"candidate_id": "fit-rival", "outcome": "equivalent_after_contrast"},
    ]
    trace = _trace_with(events, pool=[
        ("truth-src", "fit-truth", "a + b"),
        ("rival-src", "fit-rival", "a - b"),
    ], outcomes=outcomes)
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["rival-src"]
    )
    assert result["category"] == miss_attribution.OBSERVATIONALLY_NON_IDENTIFIABLE


def test_selected_true_candidate_in_equivalence_class_is_not_called_unique_recovery():
    events = _proposal() + _pool_events("truth-src", "fit-truth")
    events += _proposal("rival-src")
    events += _pool_events("rival-src", "fit-rival", "a - b", rank=1)
    outcomes = [
        {"candidate_id": "fit-truth", "outcome": "survivor_after_contrast", "selected": True},
        {"candidate_id": "fit-rival", "outcome": "equivalent_after_contrast"},
    ]
    trace = _trace_with(events, pool=[
        ("truth-src", "fit-truth", "a + b"),
        ("rival-src", "fit-rival", "a - b"),
    ], outcomes=outcomes)
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.OBSERVATIONALLY_NON_IDENTIFIABLE


def test_selected_true_candidate_is_reported_as_recovered_not_a_miss():
    events = _proposal() + _pool_events("truth-src", "fit-truth")
    outcomes = [
        {"candidate_id": "fit-truth", "outcome": "survivor_after_contrast", "selected": True},
    ]
    trace = _trace_with(
        events,
        pool=[("truth-src", "fit-truth", "a + b")],
        outcomes=outcomes,
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.RECOVERED


def test_absent_candidate_is_unknown_not_automatically_out_of_vocabulary():
    trace = _trace_with([])
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=[]
    )
    assert result["category"] == miss_attribution.UNKNOWN
    assert "Pre-generation causes are never inferred from candidate absence." in result["evidence"]


def test_evaluator_ids_not_present_in_trace_remain_unknown():
    trace = _trace_with([])
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.UNKNOWN
    assert result["candidate_results"][0]["category"] == miss_attribution.UNKNOWN


def test_source_candidate_ids_are_disambiguated_by_proposer_identity():
    events = _proposal("shared-id", proposer_id="p")
    events += [("candidate_parse_failed", {
        "proposer_id": "p",
        "source_candidate_id": "shared-id",
        "candidate_id": "shared-id",
        "error_type": "SympifyError",
    })]
    events += _proposal("shared-id", proposer_id="q")
    events += [("candidate_parse_failed", {
        "proposer_id": "q",
        "source_candidate_id": "shared-id",
        "candidate_id": "shared-id",
        "error_type": "SympifyError",
    })]
    trace = _trace_with(events)
    ambiguous = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["shared-id"]
    )
    assert ambiguous["category"] == miss_attribution.UNKNOWN
    exact = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=[("q", "shared-id")]
    )
    assert exact["candidate_results"][0]["proposer_id"] == "q"
    assert exact["category"] == miss_attribution.GENERATED_BUT_UNPARSABLE_OR_UNMAPPABLE


def test_invalid_trace_fails_closed():
    result = miss_attribution.attribute_search_miss(
        [{"event": "run_started"}], truth_source_candidate_ids=["truth-src"]
    )
    assert result["category"] == miss_attribution.INSUFFICIENT_OR_INVALID_EVALUATION
    assert result["evaluation_complete"] is False



def _exact_trace_with(events, *, pool, outcomes):
    trace = SearchTrace(run_id="miss-attribution-exact")
    trace.emit("run_started", **_PROVENANCE)
    for event, fields in events:
        trace.emit(event, **fields)
    pool = list(pool)
    candidate_ids = [candidate_id for _source, candidate_id, _formula in pool]
    trace.emit(
        "candidate_pool_finalized",
        candidate_count=len(pool),
        candidate_ids=candidate_ids,
    )
    row_indices = list(range(10))
    row_payload = b"".join(
        index.to_bytes(8, "little", signed=True) for index in row_indices
    )
    design_sha256 = hashlib.sha256(row_payload).hexdigest()
    trace.emit(
        "exact_confirmation_started",
        candidate_ids=candidate_ids,
        rows_read=len(row_indices),
        row_indices=row_indices,
        design_sha256=design_sha256,
    )
    trace.emit(
        "exact_confirmation_completed",
        candidates_checked=len(candidate_ids),
        survivors=sum(
            item["outcome"] in {"selected_exact", "equivalent_exact"}
            for item in outcomes
        ),
        candidate_relative_errors=dict.fromkeys(candidate_ids, 0.0),
        rows_read=len(row_indices),
        design_sha256=design_sha256,
    )
    trace.emit("contrast_skipped", reason="exact_candidate_confirmed")
    for item in outcomes:
        trace.emit(
            "candidate_final_outcome",
            candidate_id=item["candidate_id"],
            outcome=item["outcome"],
            method="exact_pool_check",
            selected=item.get("selected", False),
        )
    selected = next(
        (item["candidate_id"] for item in outcomes if item.get("selected") is True),
        None,
    )
    trace.emit(
        "search_completed",
        action=(
            "equivalent_class"
            if any(item["outcome"] == "equivalent_exact" for item in outcomes)
            else ("confirmed" if selected else "widen_search")
        ),
        selected_candidate_id=selected,
    )
    return trace



def test_selected_exact_candidate_in_exact_equivalence_class_is_not_unique_recovery():
    events = _proposal() + _pool_events("truth-src", "fit-truth")
    events += _proposal("rival-src")
    events += _pool_events("rival-src", "fit-rival", "a - b", rank=1)
    outcomes = [
        {"candidate_id": "fit-truth", "outcome": "selected_exact", "selected": True},
        {"candidate_id": "fit-rival", "outcome": "equivalent_exact"},
    ]
    trace = _exact_trace_with(
        events,
        pool=[
            ("truth-src", "fit-truth", "a + b"),
            ("rival-src", "fit-rival", "a - b"),
        ],
        outcomes=outcomes,
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["trace_status"] == "VALID_COMPLETE"
    assert result["category"] == miss_attribution.OBSERVATIONALLY_NON_IDENTIFIABLE


def test_unique_exact_selected_candidate_is_recovered():
    events = _proposal() + _pool_events("truth-src", "fit-truth")
    outcomes = [
        {"candidate_id": "fit-truth", "outcome": "selected_exact", "selected": True},
    ]
    trace = _exact_trace_with(
        events,
        pool=[("truth-src", "fit-truth", "a + b")],
        outcomes=outcomes,
    )
    result = miss_attribution.attribute_search_miss(
        trace.events, truth_source_candidate_ids=["truth-src"]
    )
    assert result["trace_status"] == "VALID_COMPLETE"
    assert result["category"] == miss_attribution.RECOVERED
