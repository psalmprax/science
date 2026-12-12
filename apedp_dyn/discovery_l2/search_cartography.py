"""Experimental audit-only search cartography; never a discovery verdict.

Maps observed candidate lifecycles, not the unenumerated mathematical space.
No evaluator labels, holdout data, or changes to search allocation.
"""
from collections import Counter
from typing import Any, Iterable, Mapping

from apedp_dyn.discovery_l2.search_trace import audit_search_trace

_TERMINALS = {
    "candidate_parse_failed": "PARSE_FAILED",
    "candidate_parse_succeeded_but_unmapped": "UNMAPPED",
    "candidate_mapping_failed": "MAPPING_FAILED",
    "candidate_excluded": "EXCLUDED",
    "candidate_deduplicated": "DEDUPLICATED",
    "candidate_fit_failed": "FIT_FAILED",
    "candidate_selected_for_pool": "POOL_SELECTED",
}


def map_search(events: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Re-audit raw events; refuse invalid chains and retain incomplete coverage.

    Deduplication is a recorded route decision, not a proof of equivalence.
    Exclusion is not a proof of mathematical impossibility.
    """
    audit = audit_search_trace(events)
    result = {
        "schema": "apedp.search-cartography/v1",
        "audit_status": audit["status"],
        "run_id": audit.get("run_id"),
        "unobserved_space": "UNKNOWN",
        "coverage_fraction": None,
        "candidates": [],
        "counts_by_proposer": {},
        "errors": audit["errors"],
    }
    if not audit["valid"] or not audit["chain_verified"]:
        return result
    counts: dict[str, Counter] = {}
    for entry in audit["candidate_lifecycle"]:
        terminals = entry["terminal_events"]
        status = (
            _TERMINALS.get(terminals[0], "UNKNOWN")
            if len(terminals) == 1 else "UNRESOLVED"
        )
        proposer = entry["proposer_id"]
        counts.setdefault(proposer, Counter())[status] += 1
        result["candidates"].append({
            "proposer_id": proposer,
            "source_candidate_id": entry["source_candidate_id"],
            "status": status,
            "pool_candidate_id": entry["pool_candidate_id"],
        })
    result["counts_by_proposer"] = {
        key: dict(sorted(value.items())) for key, value in sorted(counts.items())
    }
    return result
