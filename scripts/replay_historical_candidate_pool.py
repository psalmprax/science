#!/usr/bin/env python3
"""Replay a recorded historical candidate pool through today's refined referee path.

This is a downstream candidate-pool replay for the round-2 drawn curriculum
set, not a reproduction of historical candidate generation and not a
blind/sealed benchmark. The saved formulas are supplied to a proposer; the
built-in first pass still runs, the polynomial proposer is disabled to avoid
adding a new candidate source. The tool does not calculate new truth labels;
the historical record's evaluator labels remain separate and the proposer
receives only formulas and metadata.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

import run_no_switch_blind as nsb  # noqa: E402 - reuse the repository's existing evaluator counting

from apedp_dyn.discovery_l2 import miss_attribution  # noqa: E402
from apedp_dyn.discovery_l2 import traced_default_route as default_route  # noqa: E402
from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace  # noqa: E402
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

TAG = "WRONG-REPORT-DIAGNOSIS-2026-12"
DRAWN2_SEED = 20261202
DRAWN2_COUNT = 300
DRAWN2_NOISE = 0.01


@lru_cache(maxsize=1)
def _drawn2_problem_map():
    """Regenerate the pinned round-2 development set once per process."""
    generated = curriculum.Curriculum(DRAWN2_SEED).batch(
        DRAWN2_COUNT, f"{TAG}|drawn2"
    )
    return {
        problem.key: dataclasses.replace(problem, noise=DRAWN2_NOISE)
        for problem in generated
    }


def _problem_for_key(which: str, problem_key: str):
    """Regenerate only the explicitly supported round-2 development set."""
    if which != "drawn2":
        raise ValueError(
            f"unsupported historical set {which!r}; this replay currently supports only 'drawn2'"
        )
    problems_by_key = _drawn2_problem_map()
    try:
        return problems_by_key[problem_key]
    except KeyError as exc:
        raise ValueError(
            f"expected exactly one regenerated drawn2 problem for {problem_key!r}; found 0"
        ) from exc


def historical_candidates_from_reading(
    reading: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    """Return proposal records plus an explicit status for the stored pool.

    Missing, null, malformed and genuinely empty pools are distinct evidence
    states. In particular, a missing field must never be silently reported as
    an empty historical search result.
    """
    if "candidates" not in reading:
        return [], "MISSING"
    raw = reading.get("candidates")
    if raw is None:
        return [], "NULL"
    if not isinstance(raw, list):
        return [], "INVALID_TYPE"
    if any(not isinstance(item, dict) for item in raw):
        return [], "INVALID_ITEMS"
    return raw, ("RECORDED_EMPTY" if not raw else "RECORDED")


class HistoricalCandidatePoolProposer(ProposerBase):
    """Emit an immutable historical candidate list; never sees evaluator truth."""

    def __init__(self, candidates: Sequence[dict[str, Any]]) -> None:
        # Drop evaluator-only labels before the proposer object is constructed.
        self._candidates = tuple({
            "given": item.get("given"),
            "law": item.get("law"),
            "source": item.get("source"),
        } for item in candidates)
        self._last_run = {
            "status": "replayed",
            "source": "historical_recorded_candidate_pool",
            "candidate_count": len(self._candidates),
        }

    @property
    def proposer_id(self) -> str:
        return "historical_candidate_pool_replay"

    @property
    def last_run(self) -> dict[str, Any]:
        return dict(self._last_run)

    def fit_and_propose(
        self,
        train_data: Any,
        target_col: str | None = None,
        guesses: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Sequence[CandidateProposal]:
        # The replay proposer's only information is this frozen formula list.
        del train_data, target_col, guesses, kwargs
        proposals = []
        for index, item in enumerate(self._candidates):
            formula = item.get("given") or item.get("law")
            if not isinstance(formula, str) or not formula.strip():
                continue
            proposals.append(CandidateProposal(
                proposer_id=self.proposer_id,
                candidate_id=f"historical:{index:04d}",
                formula=formula,
                strategy_archetype=None,
                declared_scale_invariant=False,
                metadata={
                    "historical_index": index,
                    "historical_source": item.get("source"),
                },
            ))
        self._last_run = {
            "status": "replayed",
            "source": "historical_recorded_candidate_pool",
            "candidate_count": len(self._candidates),
            "proposal_count": len(proposals),
            "invalid_formula_records": len(self._candidates) - len(proposals),
        }
        return tuple(proposals)


def evaluator_truth_source_candidate_ids(
    candidates: Sequence[dict[str, Any]],
    proposer_id: str = "historical_candidate_pool_replay",
) -> list[tuple[str, str]]:
    """Read stored evaluator labels after search and map them to proposer IDs.

    The proposer receives only formula/source fields. This helper is called
    after the route returns and uses the separate historical evaluator labels
    to identify which source proposals represented the true law.
    """
    identities: list[tuple[str, str]] = []
    for index, item in enumerate(candidates):
        formula = item.get("given") or item.get("law")
        if (
            isinstance(formula, str)
            and formula.strip()
            and item.get("counted") == "the law"
        ):
            identities.append((proposer_id, f"historical:{index:04d}"))
    return identities


def evaluator_trace_truth_source_candidate_ids(
    events: Sequence[dict[str, Any]],
    problem: curriculum.Problem,
    rows: dict[str, np.ndarray],
) -> list[tuple[str, str]]:
    """Post-search score every received source proposal against evaluator rows.

    This includes the built-in first-pass source and all external proposers.
    The function must be called only after discover_law returns; proposer inputs
    and trace metadata never receive the resulting evaluator labels.
    """
    identities: list[tuple[str, str]] = []
    for event in events:
        if not isinstance(event, dict) or event.get("event") != "candidate_received":
            continue
        proposer_id = event.get("proposer_id")
        source_id = event.get("source_candidate_id")
        formula = event.get("formula")
        if (
            not isinstance(proposer_id, str)
            or not proposer_id
            or source_id is None
            or not str(source_id)
            or not isinstance(formula, str)
            or not formula.strip()
        ):
            continue
        try:
            label = nsb.counted(formula, problem, rows)
        except Exception:  # noqa: BLE001 - evaluator failure must not invent a match
            logger.warning(
                "Post-search evaluator could not score candidate %s from proposer %s",
                source_id,
                proposer_id,
                exc_info=True,
            )
            continue
        if label == "the law":
            identity = (proposer_id, str(source_id))
            if identity not in identities:
                identities.append(identity)
    return identities


def run_replay(
    record_path: Path,
    problem_key: str,
    reading_index: int,
    source_revision: str,
    trace_path: Path,
    *,
    record_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record = (
        record_data
        if record_data is not None
        else json.loads(record_path.read_text(encoding="utf-8"))
    )
    which = record.get("set")
    rows_record = record.get("rows")
    if which != "drawn2" or not isinstance(rows_record, list):
        raise ValueError("record must be the round-2 drawn2 set and contain a rows array")
    matching_rows = [item for item in rows_record if item.get("problem_key") == problem_key]
    if len(matching_rows) != 1:
        raise ValueError(f"expected exactly one historical row for {problem_key!r}; found {len(matching_rows)}")
    historical = matching_rows[0]
    readings = historical.get("readings")
    if not isinstance(readings, list) or not 0 <= reading_index < len(readings):
        raise ValueError("reading index is outside the historical row's readings")
    historical_reading = readings[reading_index]
    candidates, candidate_pool_status = historical_candidates_from_reading(
        historical_reading
    )

    problem = _problem_for_key(which, problem_key)
    rows = problem.rows()
    names = list(problem.names)
    X_named = {name: rows["X"][:, index] for index, name in enumerate(names)}
    pool_y = np.asarray(rows["pool_y"], dtype=float)

    def measure(requested: np.ndarray) -> np.ndarray:
        indices = np.asarray(requested, dtype=np.int64).reshape(-1)
        if np.any(indices < 0) or np.any(indices >= len(pool_y)):
            raise ValueError("confirmation requested a row outside the regenerated pool")
        return pool_y[indices]

    digest = hashlib.sha256(
        f"{problem_key}|{reading_index}|{source_revision}|{record_path.name}".encode()
    ).hexdigest()[:20]
    run_id = f"historical-pool-replay-{digest}"
    trace = SearchTrace(trace_path, run_id=run_id)
    proposer = HistoricalCandidatePoolProposer(candidates)
    result = default_route.discover_law(
        X_named, rows["y"], rows["pool_X"], measure,
        route_name=default_route.REFINED,
        proposer=proposer,
        polynomial_library=False,
        noise="absolute",
        seed=int(historical_reading.get("seed", 0)),
        trace=trace,
        dataset_id=f"{record.get('tag', TAG)}:{which}",
        split_id=f"{which}-historical-development-and-confirmation-pool-v1",
        dataset_version=f"{record_path.name}:drawn2-seed-{DRAWN2_SEED}:generator-v1",
        source_revision=source_revision,
    )

    # Reuse the repository's owner-counting function only after the proposer
    # and referee have completed. The development test rows are evaluator-only.
    current_law = result.get("law")
    try:
        current_law_label = nsb.counted(
            str(current_law) if current_law else None,
            problem,
            rows,
        )
    except Exception as exc:  # noqa: BLE001 - preserve a failed scoring result
        current_law_label = nsb.UNSCORED
        current_law_counting_error = f"{type(exc).__name__}: {exc}"[:200]
    else:
        current_law_counting_error = None

    main_path = result.get("main_search")
    replay_candidates = [
        {
            "candidate_id": item.get("formula"),
            "source": item.get("source"),
        }
        for item in list(getattr(main_path, "candidates", []) or [])
    ]
    historical_true_source_ids = evaluator_truth_source_candidate_ids(
        candidates, proposer.proposer_id
    )
    # Evaluate every received source, including the built-in first-pass
    # candidate, only after discover_law has returned.
    trace_true_source_ids = evaluator_trace_truth_source_candidate_ids(
        trace.events, problem, rows
    )
    true_source_candidate_ids = list(dict.fromkeys(
        [*historical_true_source_ids, *trace_true_source_ids]
    ))
    attribution = miss_attribution.attribute_search_miss(
        trace.events,
        truth_source_candidate_ids=true_source_candidate_ids,
    )
    true_candidates_historical = len(historical_true_source_ids)
    candidate_label_counts: dict[str, int] = {}
    for item in candidates:
        label = str(item.get("counted") or "UNLABELLED")
        candidate_label_counts[label] = candidate_label_counts.get(label, 0) + 1

    audit = audit_search_trace(trace.events)
    return {
        "mode": "historical_candidate_pool_replay_only",
        "warning": (
            "This replays a recorded candidate list through the current refined route. "
            "It does not reproduce historical generation, does not compare equal search budgets, "
            "and is not a blind or sealed benchmark."
        ),
        "source_record": str(record_path),
        "source_problem_key": problem_key,
        "reading_index": reading_index,
        "seed": int(historical_reading.get("seed", 0)),
        "historical": {
            "action": historical_reading.get("action"),
            "route_label": (historical_reading.get("route_law") or {}).get("counted"),
            "candidate_pool_status": candidate_pool_status,
            "recorded_error": (
                str(historical_reading.get("error"))
                if historical_reading.get("error") is not None else None
            ),
            "candidate_count": len(candidates),
            "candidates_counted_as_true_law": true_candidates_historical,
            "candidate_label_counts": dict(sorted(candidate_label_counts.items())),
        },
        "evaluator_miss_attribution": {
            "label_source": "separate historical evaluator labels, read after search",
            "matched_source_candidate_count": len(true_source_candidate_ids),
            "historical_label_matched_count": len(historical_true_source_ids),
            "post_search_trace_matched_count": len(trace_true_source_ids),
            "result": attribution,
        },
        "current_replay": {
            "route": result.get("route"),
            "action": result.get("action"),
            "reported": result.get("reported"),
            "law": result.get("law"),
            "law_label": current_law_label,
            "law_counting_error": current_law_counting_error,
            "tentative_law": result.get("tentative_law"),
            "candidate_count": len(replay_candidates),
            "candidate_pool": replay_candidates,
            "proposer_report": proposer.last_run,
        },
        "trace": {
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
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", type=Path, required=True, help="recorded wrong-report JSON, e.g. round2.json")
    parser.add_argument("--problem-key", required=True, help="exact problem_key from the record")
    parser.add_argument("--reading", type=int, default=0, help="zero-based reading index in that historical row")
    parser.add_argument("--source-revision", required=True, help="full Git SHA for the code being replayed")
    parser.add_argument("--trace", type=Path, required=True, help="new JSONL trace path; existing files are refused")
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.source_revision):
        parser.error("--source-revision must be a full 40- or 64-character lowercase Git SHA")
    if not args.record.is_file():
        parser.error(f"record does not exist: {args.record}")
    if args.trace.exists():
        parser.error(f"refusing to append to existing trace: {args.trace}")
    if args.output.exists():
        parser.error(f"refusing to overwrite existing report: {args.output}")
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = run_replay(
            args.record, args.problem_key, args.reading,
            args.source_revision, args.trace,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "INVALID_INPUT_OR_REPLAY", "error": f"{type(exc).__name__}: {exc}"}))
        return 2
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "action": report["current_replay"]["action"],
        "historical_action": report["historical"]["action"],
        "trace_status": report["trace"]["status"],
        "trace_events": report["trace"]["event_count"],
        "candidate_count": report["current_replay"]["candidate_count"],
        "output": str(args.output),
        "trace": str(args.trace),
    }, indent=2))
    if report["trace"]["status"] == "VALID_COMPLETE":
        return 0
    return 3 if report["trace"]["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
