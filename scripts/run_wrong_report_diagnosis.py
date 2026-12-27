"""Development data for the wrong-report research loop: every candidate and report, on fresh tables, read twice.

**Development, decides nothing.** The route in force reports too many wrong laws behind the product's own search (24 of
142 on the 240 tables of the no-switch rehearsal, by the owner's counting of 29 November 2026). The records so far
keep counts only, so no idea for cutting them can be tried without running the search again. This run keeps what an
idea needs, for tables drawn fresh from the development curriculum (never the held-back laws, the held-back real
tables, or the frozen blind test's arms):

* the true law, its inputs and its noise, so the rows can be drawn again offline (the curriculum is deterministic);
* for each of two **independent readings** (the search stage and the route with seeds 0 and 1; from round 3 on one
  reading, seed 0, because the ideas it serves use the first reading only): every candidate the
  search handed in, each refitted as the route refits its law and counted by the owner's counting, with its size and
  its error on the table's rows; the route's law and tentative law; what the last checks in force did (reported,
  switched, withheld, why); and what the step without the switch reported.

So the ledger's ideas (stability across readings, identifiability among candidates, a margin of description length,
and their combinations) can be tried offline on the recorded readings first (``docs/WRONG_REPORTS_LEDGER.md``).

    python scripts/run_wrong_report_diagnosis.py run --out DIR --shard 0 --shards 16
    python scripts/run_wrong_report_diagnosis.py collect --out DIR
    python scripts/run_wrong_report_diagnosis.py run --out DIR --stub --limit 2       # no PySR: the script's own trial
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_no_switch_blind as nsb  # noqa: E402 - the frozen runner's counting and reading helpers, read only

from apedp_dyn.discovery_l2 import (  # noqa: E402
    no_switch_route,
    vouched_route_v2,
)
from apedp_dyn.discovery_l2 import traced_default_route as default_route  # noqa: E402
from apedp_dyn.discovery_l2 import traced_refined_search as refined_search  # noqa: E402
from apedp_dyn.discovery_l2.miss_attribution import attribute_search_miss  # noqa: E402
from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace  # noqa: E402
from apedp_dyn.recursion import curriculum, trap_laws, trap_laws_2  # noqa: E402

TAG = "WRONG-REPORT-DIAGNOSIS-2026-12"
SEED = 20261201                   #: not the rehearsal's (20261130) and not the frozen plan's (its digest)
DRAWN = 240
TRAPS = 120                       #: the red-team arm: laws from ``trap_laws``, not the curriculum
SEED_2, DRAWN_2, NOISE_2 = 20261202, 300, 0.01   #: round 2: a fresh draw, every table at 1 % noise (the ledger's plan)
#: Round 3 (5 December 2026, the owner's word): 300 curriculum tables at 1 % noise whose structures are in neither
#: earlier round, and 120 tables of the second trap generator, also at 1 % noise. One reading each: the ideas it is
#: for (12 and its hybrids) use the first reading only.
SEED_3, DRAWN_3, NOISE_3, TRAPS_3 = 20261206, 300, 0.01, 120
SETS = ("drawn", "traps", "drawn2", "drawn3", "traps3")
READINGS = (0, 1)                 #: the seeds of the two independent readings
ONE_READING = ("drawn3", "traps3")
SECONDS = nsb.SECONDS
NOISE = nsb.NOISE


def problems(which: str = "drawn") -> list[curriculum.Problem]:
    """The run's tables: fresh curriculum tables (``drawn``), or the red-team generator's (``traps``)."""
    import dataclasses

    if which == "traps":
        return trap_laws.batch(TRAPS, f"{TAG}|traps")
    if which == "traps3":
        return trap_laws_2.batch(TRAPS_3, f"{TAG}|traps3", (NOISE_3,))
    if which == "drawn2":
        return [dataclasses.replace(p, noise=NOISE_2) for p in curriculum.Curriculum(SEED_2).batch(DRAWN_2, f"{TAG}|drawn2")]
    if which == "drawn3":
        # no structure of rounds 1 and 2 again: a law of round 3 differs from every earlier one in more than its constants
        seen = {curriculum.structure(p.truth) for earlier in ("drawn", "drawn2") for p in problems(earlier)}
        fresh = curriculum.Curriculum(SEED_3, seen=seen).batch(DRAWN_3, f"{TAG}|drawn3")
        return [dataclasses.replace(p, noise=NOISE_3) for p in fresh]
    return list(curriculum.Curriculum(SEED).batch(DRAWN, f"{TAG}|drawn"))


def generation_settings(which: str) -> dict[str, Any]:
    """The planned generator and actual seed/count for future diagnosis records.

    Trap generators derive their random streams from each problem key, not the
    curriculum seed. Do not copy round one's metadata onto later panels.
    """
    if which == "drawn":
        return {"seed": SEED, "drawn": DRAWN, "generator": "curriculum", "fixed_noise": None}
    if which == "drawn2":
        return {"seed": SEED_2, "drawn": DRAWN_2, "generator": "curriculum", "fixed_noise": NOISE_2}
    if which == "drawn3":
        return {"seed": SEED_3, "drawn": DRAWN_3, "generator": "curriculum", "fixed_noise": NOISE_3}
    if which == "traps":
        return {"seed": None, "drawn": TRAPS, "generator": "trap_laws:key-derived", "fixed_noise": None}
    if which == "traps3":
        return {"seed": None, "drawn": TRAPS_3, "generator": "trap_laws_2:key-derived", "fixed_noise": NOISE_3}
    raise ValueError(f"unknown diagnosis generator {which!r}")


def readings_of(which: str) -> tuple[int, ...]:
    """The seeds a set's tables are read with: two independent readings for rounds 1 and 2, one from round 3 on."""
    return READINGS[:1] if which in ONE_READING else READINGS


def set_of(problem: curriculum.Problem) -> str:
    """The set a table belongs to, from its key."""
    for mark, which in (("|trap2|", "traps3"), ("|trap|", "traps"), ("|drawn3", "drawn3"), ("|drawn2", "drawn2")):
        if mark in problem.key:
            return which
    return "drawn"


def _size(expr: sp.Expr) -> int:
    return int(sp.count_ops(expr)) + len(expr.atoms(sp.Float))


def _table_error(expr: sp.Expr, names: Sequence[str], X: np.ndarray, y: np.ndarray) -> float | None:
    try:
        function = sp.lambdify([sp.Symbol(n) for n in names], expr, "numpy")
        with np.errstate(all="ignore"):
            predicted = np.asarray(function(*X.T), dtype=float) * np.ones(len(y))
        error = float(np.sqrt(np.mean((predicted - y) ** 2)) / max(float(np.sqrt(np.mean(y ** 2))), 1e-300))
        return error if np.isfinite(error) else None
    except Exception:  # noqa: BLE001 - a candidate that cannot be evaluated has no error to record
        return None


def scored(text: str | None, problem: curriculum.Problem, rows: dict[str, np.ndarray], X: np.ndarray,
           refit: bool) -> dict[str, Any] | None:
    """A formula as the route would report it (refitted and pruned when ``refit``), counted by the owner's counting."""
    if not text:
        return None
    out: dict[str, Any] = {"given": str(text)}
    try:
        expr = (refined_search.confirmed_and_pruned(str(text), problem.names, X, rows["y"], NOISE)[0] if refit
                else sp.sympify(str(text), locals={n: sp.Symbol(n) for n in problem.names}))
        out.update({"law": str(expr), "size": _size(expr), "table_error": _table_error(expr, problem.names, X, rows["y"])})
        out["counted"] = nsb.counted(str(expr), problem, rows)
    except Exception as exc:  # noqa: BLE001 - recorded, not fatal
        out["error"] = f"{type(exc).__name__}: {exc}"[:160]
        out["counted"] = nsb.UNSCORED
    return out


def _trace_file_receipt(path: Path | None) -> dict[str, Any]:
    """Record a digest of the persisted trace file, not just its in-memory events."""
    if path is None:
        return {"file_present": False, "file_sha256": None, "file_bytes": None}
    try:
        payload = path.read_bytes()
    except OSError:
        return {"file_present": False, "file_sha256": None, "file_bytes": None}
    return {
        "file_present": True,
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "file_bytes": len(payload),
    }


def evaluator_trace_truth_source_candidate_ids(
    events: Sequence[dict[str, Any]],
    problem: curriculum.Problem,
    rows: dict[str, np.ndarray],
) -> tuple[list[tuple[str, str]], int]:
    """Post-search match truth-labelled proposals to their proposer/source identities.

    This evaluator-only function is called after the search returns. Neither
    the truth labels nor the resulting identities are passed back to a
    proposer or written into SearchTrace.
    """
    identities: list[tuple[str, str]] = []
    scoring_failures = 0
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
            scoring_failures += 1
            continue
        if label == "the law":
            identity = (proposer_id, str(source_id))
            if identity not in identities:
                identities.append(identity)
    return identities, scoring_failures


def reading(
    problem: curriculum.Problem, rows: dict[str, np.ndarray], seed: int, stub: bool, *,
    which: str = "drawn", trace_dir: Path | None = None, source_revision: str | None = None,
) -> dict[str, Any]:
    X_named = {name: rows["X"][:, i] for i, name in enumerate(problem.names)}
    X = np.column_stack([X_named[n] for n in problem.names])
    pool_y = rows["pool_y"]
    if stub:
        stage: Any = nsb.replayed([" + ".join(problem.names), "*".join(problem.names), problem.text])
    else:
        from apedp_dyn.proposers import hard_exit

        stage, _ = hard_exit.stage_in_force_that_cannot_hang(SECONDS, seed=seed)
    trace = None
    trace_path: Path | None = None
    if trace_dir is not None:
        if not isinstance(source_revision, str) or not source_revision.strip():
            raise ValueError("--trace-dir requires --source-revision so traces identify the code under test")
        identity = hashlib.sha256(f"{problem.key}|{seed}|{source_revision}".encode()).hexdigest()[:16]
        trace_path = trace_dir / f"{which}-{identity}-seed-{seed}.jsonl"
        run_id = f"wrong-report-replay-{which}-{identity}-seed-{seed}"
        trace = SearchTrace(trace_path, run_id=run_id)
    started = time.perf_counter()
    try:
        record = default_route.discover_law(
            X_named, rows["y"], rows["pool_X"],
            lambda asked: pool_y[np.asarray(asked, dtype=int)],
            proposer=stage, noise=NOISE, seed=seed,
            trace=trace,
            dataset_id=f"{TAG}:{which}",
            split_id=f"{which}-development-and-confirmation-pool-v1",
            dataset_version=f"{which}-seeded-generator-v1",
            source_revision=source_revision,
        )
    except Exception as exc:  # noqa: BLE001 - a reading that ends in an error reports nothing
        failed: dict[str, Any] = {"seed": seed, "error": f"{type(exc).__name__}: {exc}"[:200]}
        if trace is not None and trace_path is not None:
            audit = audit_search_trace(trace.events)
            failed["trace"] = {
                "path": str(trace_path), "status": audit["status"],
                "valid": audit["valid"], "complete": audit["complete"],
                "event_count": audit["event_count"],
                "errors": audit["errors"], "warnings": audit["warnings"],
                **_trace_file_receipt(trace_path),
            }
        return failed
    out: dict[str, Any] = {"seed": seed, "seconds": round(time.perf_counter() - started, 1), "action": record.get("action")}
    if trace is not None and trace_path is not None:
        audit = audit_search_trace(trace.events)
        out["trace"] = {
            "path": str(trace_path), "status": audit["status"],
            "valid": audit["valid"], "complete": audit["complete"],
            "event_count": audit["event_count"],
            "errors": audit["errors"], "warnings": audit["warnings"],
            **_trace_file_receipt(trace_path),
        }
        truth_matches, scoring_failures = evaluator_trace_truth_source_candidate_ids(
            trace.events, problem, rows
        )
        attribution = attribute_search_miss(
            trace.events, truth_source_candidate_ids=truth_matches
        )
        attribution["evaluator_scoring_failures"] = scoring_failures
        if scoring_failures and not truth_matches and attribution.get("category") == "UNKNOWN":
            attribution["category"] = "INSUFFICIENT_OR_INVALID_EVALUATION"
            attribution.setdefault("evidence", []).append(
                "The post-search evaluator failed to score one or more received candidates."
            )
        out["evaluator_miss_attribution"] = attribution
    in_force = vouched_route_v2.checked(record, X_named, rows["y"], rows["pool_X"])
    mine = no_switch_route.checked(record, X_named, rows["y"], rows["pool_X"])
    vouching = in_force.get("vouching") or {}
    out["in_force"] = {"reported": bool(in_force.get("reported")), "law": scored(in_force.get("law"), problem, rows, X, False),
                       "switched": bool(vouching.get("switched")), "why": str(vouching.get("reason") or in_force.get("tentative_reason") or "")[:200]}
    out["no_switch"] = {"reported": bool(mine.get("reported")), "law": scored(mine.get("law"), problem, rows, X, False)}
    out["route_law"] = scored(record.get("law_as_confirmed"), problem, rows, X, False)
    path = record.get("main_search")
    listed = list(getattr(path, "candidates", []) or [])
    contrast = getattr(path, "contrast", None)
    out["contrast"] = None if contrast is None else {
        "verdict": str(getattr(contrast, "verdict", "")), "survivor": getattr(contrast, "survivor", None),
        "equivalent": list(getattr(contrast, "equivalent", []) or [])}
    out["candidates"] = []
    for item in listed:
        entry = scored(item.get("formula"), problem, rows, X, True) or {}
        entry["source"] = item.get("source")
        out["candidates"].append(entry)
    return out


def read(
    problem: curriculum.Problem, stub: bool, *, trace_dir: Path | None = None,
    source_revision: str | None = None,
) -> dict[str, Any]:
    rows = problem.rows()
    which = set_of(problem)
    return {"key": hashlib.sha256(problem.key.encode()).hexdigest()[:16], "problem_key": problem.key, "truth": problem.text,
            "inputs": problem.inputs, "noise": problem.noise, "level": problem.level,
            "set": which, "readings": [
                reading(
                    problem, rows, seed, stub, which=which,
                    trace_dir=trace_dir, source_revision=source_revision,
                )
                for seed in readings_of(which)
            ]}


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts per step and reading, and how often the two readings agree on what they report."""
    out: dict[str, Any] = {"tables": len(rows), "errors": sum(any("error" in r for r in row["readings"]) for row in rows)}
    trace_readings = [
        reading["trace"]
        for row in rows for reading in row.get("readings", [])
        if isinstance(reading.get("trace"), dict)
    ]
    if trace_readings:
        statuses = Counter(item.get("status", "MISSING_STATUS") for item in trace_readings)
        out["search_trace_audit"] = {
            "readings": len(trace_readings),
            "statuses": dict(sorted(statuses.items())),
            "valid_complete": statuses.get("VALID_COMPLETE", 0),
            "valid_incomplete": statuses.get("VALID_INCOMPLETE", 0),
            "invalid": statuses.get("INVALID", 0),
            "errors": sum(len(item.get("errors", [])) for item in trace_readings),
            "warnings": sum(len(item.get("warnings", [])) for item in trace_readings),
        }
    attribution_results = [
        reading["evaluator_miss_attribution"]
        for row in rows
        for reading in row.get("readings", [])
        if isinstance(reading.get("evaluator_miss_attribution"), dict)
    ]
    if attribution_results:
        attribution_categories = Counter(
            str(item.get("category", "MISSING"))
            for item in attribution_results
        )
        candidate_categories = Counter(
            str(candidate.get("category", "MISSING"))
            for item in attribution_results
            for candidate in item.get("candidate_results", [])
            if isinstance(candidate, dict)
        )
        out["search_miss_attribution"] = {
            "readings": len(attribution_results),
            "categories": dict(sorted(attribution_categories.items())),
            "candidate_categories": dict(sorted(candidate_categories.items())),
            "evaluator_scoring_failures": sum(
                int(item.get("evaluator_scoring_failures", 0))
                for item in attribution_results
            ),
        }
    for step in ("in_force", "no_switch"):
        for index in range(max((len(row["readings"]) for row in rows), default=0)):
            got = Counter(((row["readings"][index].get(step) or {}).get("law") or {}).get("counted", nsb.NOTHING)
                          for row in rows if index < len(row["readings"]))
            out[f"{step}_reading_{index}"] = dict(got)
        same = Counter()
        for row in rows:
            if len(row["readings"]) < 2:
                continue                                   # a set read once has no agreement to count
            laws = [((r.get(step) or {}).get("law") or {}) for r in row["readings"]]
            if all(laws) and len(laws) == len(READINGS):
                first = laws[0].get("law")
                kind = laws[0].get("counted")
                same[(kind, "same law" if all(law.get("law") == first for law in laws) else "different laws")] += 1
            elif any(laws):
                same[(next(law for law in laws if law).get("counted"), "reported by one reading only")] += 1
        out[f"{step}_agreement"] = {f"{kind} | {how}": n for (kind, how), n in sorted(same.items())}
    return out


def trace_batch_gate(
    rows: Sequence[dict[str, Any]],
    expected_readings: int,
    *,
    expected_reading_ids: set[tuple[str, int]] | None = None,
    trace_directory: Path | None = None,
) -> dict[str, Any]:
    """Fail closed unless expected readings are present exactly once with valid complete traces."""
    if (
        isinstance(expected_readings, bool)
        or not isinstance(expected_readings, int)
        or expected_readings < 0
    ):
        raise ValueError("expected_readings must be a non-negative integer")
    if expected_reading_ids is not None:
        if len(expected_reading_ids) != expected_readings or any(
            not isinstance(problem_key, str) or not problem_key.strip()
            or isinstance(seed, bool) or not isinstance(seed, int)
            for problem_key, seed in expected_reading_ids
        ):
            raise ValueError("expected_reading_ids must match expected_readings and contain valid problem/seed pairs")
    readings: list[dict[str, Any]] = []
    observed_reading_ids: list[tuple[str, int]] = []
    invalid_identity_count = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        problem_key = row.get("problem_key")
        row_readings = row.get("readings", [])
        if not isinstance(row_readings, list):
            continue
        for reading in row_readings:
            if not isinstance(reading, dict):
                continue
            readings.append(reading)
            seed = reading.get("seed")
            if (
                isinstance(problem_key, str) and problem_key.strip()
                and isinstance(seed, int) and not isinstance(seed, bool)
            ):
                observed_reading_ids.append((problem_key, seed))
            else:
                invalid_identity_count += 1
    statuses = Counter(
        str(reading["trace"].get("status", "MISSING"))
        if isinstance(reading.get("trace"), dict) else "MISSING"
        for reading in readings
    )
    valid_complete = sum(
        isinstance(reading.get("trace"), dict)
        and reading["trace"].get("status") == "VALID_COMPLETE"
        and reading["trace"].get("valid") is True
        and reading["trace"].get("complete") is True
        and "error" not in reading
        for reading in readings
    )
    failed = len(readings) - valid_complete
    identity_checks: dict[str, Any] = {}
    identity_passed = True
    trace_file_checks = {
        "trace_files_checked": 0,
        "trace_files_missing": 0,
        "trace_file_hash_mismatches": 0,
        "trace_file_audit_mismatches": 0,
    }
    trace_files_passed = True
    if trace_directory is not None:
        for reading in readings:
            summary = reading.get("trace")
            if not isinstance(summary, dict):
                trace_file_checks["trace_files_missing"] += 1
                trace_files_passed = False
                continue
            original_path = summary.get("path")
            if not isinstance(original_path, str) or not Path(original_path).name.endswith(".jsonl"):
                trace_file_checks["trace_files_missing"] += 1
                trace_files_passed = False
                continue
            trace_path = trace_directory / Path(original_path).name
            if not trace_path.is_file():
                trace_file_checks["trace_files_missing"] += 1
                trace_files_passed = False
                continue
            trace_file_checks["trace_files_checked"] += 1
            try:
                payload = trace_path.read_bytes()
                actual_digest = hashlib.sha256(payload).hexdigest()
                expected_digest = summary.get("file_sha256")
                expected_bytes = summary.get("file_bytes")
                if (
                    summary.get("file_present") is not True
                    or actual_digest != expected_digest
                    or len(payload) != expected_bytes
                ):
                    trace_file_checks["trace_file_hash_mismatches"] += 1
                    trace_files_passed = False
                    continue
                events = [
                    json.loads(line)
                    for line in payload.decode("utf-8").splitlines()
                    if line.strip()
                ]
                if not all(isinstance(event, dict) for event in events):
                    raise ValueError("persisted trace contains a non-object event")
                persisted_audit = audit_search_trace(events)
                for key in ("status", "valid", "complete", "event_count", "errors", "warnings"):
                    if persisted_audit.get(key) != summary.get(key):
                        trace_file_checks["trace_file_audit_mismatches"] += 1
                        trace_files_passed = False
                        break
                if persisted_audit.get("status") != "VALID_COMPLETE":
                    trace_files_passed = False
            except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
                trace_file_checks["trace_file_audit_mismatches"] += 1
                trace_files_passed = False
    if expected_reading_ids is not None:
        observed_set = set(observed_reading_ids)
        duplicates = len(observed_reading_ids) - len(observed_set)
        missing = expected_reading_ids - observed_set
        unexpected = observed_set - expected_reading_ids
        identity_passed = (
            invalid_identity_count == 0
            and not duplicates and not missing and not unexpected
        )
        identity_checks = {
            "unique_reading_ids": len(observed_set),
            "duplicate_reading_count": duplicates,
            "missing_reading_count": len(missing),
            "unexpected_reading_count": len(unexpected),
            "invalid_reading_identity_count": invalid_identity_count,
        }
    passed = (
        len(readings) == expected_readings
        and valid_complete == expected_readings
        and identity_passed
        and trace_files_passed
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "expected_readings": expected_readings,
        "recorded_readings": len(readings),
        "valid_complete_traces": valid_complete,
        "failed_readings": failed,
        "trace_statuses": dict(sorted(statuses.items())),
        **identity_checks,
        **trace_file_checks,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stub", action="store_true", help="replay three fixed laws in place of the search stage")
    parser.add_argument("--set", choices=SETS, default="drawn", dest="which")
    parser.add_argument("--trace-dir", type=Path, help="write one opt-in SearchTrace JSONL file per reading")
    parser.add_argument("--source-revision", help="Git revision of the code being replayed; required with --trace-dir")
    parser.add_argument(
        "--require-complete-traces",
        action="store_true",
        help="make collect fail unless every expected reading has a VALID_COMPLETE trace",
    )
    args = parser.parse_args(argv)
    if args.trace_dir is not None:
        if not args.source_revision:
            parser.error("--trace-dir requires --source-revision")
        if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.source_revision):
            parser.error("--source-revision must be a full 40- or 64-character lowercase Git SHA")
        if default_route.default_route() != default_route.REFINED:
            parser.error("--trace-dir currently requires APEDP_LAW_DISCOVERY_ROUTE=refined (or the default)")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        mine = problems(args.which)[args.shard::args.shards][: args.limit]
        path = args.out / f"rows_{args.shard}.jsonl"
        batch_rows: list[dict[str, Any]] = []
        with path.open("w", encoding="utf-8") as handle:
            for k, problem in enumerate(mine, 1):
                row = read(
                    problem, args.stub,
                    trace_dir=args.trace_dir,
                    source_revision=args.source_revision,
                )
                batch_rows.append(row)
                handle.write(json.dumps(row, default=str) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: " + " | ".join(
                    f"{((r.get('in_force') or {}).get('law') or {}).get('counted', 'error' if 'error' in r else 'nothing')}"
                    for r in row["readings"]), flush=True)
        if args.trace_dir is not None:
            expected_seeds = readings_of(args.which)
            expected_ids = {
                (problem.key, seed) for problem in mine for seed in expected_seeds
            }
            expected = len(expected_ids)
            gate = trace_batch_gate(
                batch_rows, expected, expected_reading_ids=expected_ids,
                trace_directory=args.trace_dir,
            )
            print(json.dumps({"search_trace_gate": gate}, sort_keys=True), flush=True)
            return 0 if gate["status"] == "PASS" else 3
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines() if line]
    generation = generation_settings(args.which)
    record = {"tag": TAG, "set": args.which, "development_not_a_result": True, "seed": generation["seed"],
              "readings": list(readings_of(args.which)),
              "settings": {"seconds": SECONDS, "noise_model": NOISE, "drawn": generation["drawn"],
                           "generator": generation["generator"], "fixed_noise": generation["fixed_noise"],
                           "collected_rows": len(rows)},
              "what": ("fresh development tables from the curriculum generator, each read by the stage and route in "
                       "force (seeds 0 and 1; seed 0 alone from round 3 on); every candidate refitted and counted by the "
                       "owner's counting; laws are written here because these are development laws"),
              "summary": summarise(rows), "rows": rows}
    gate: dict[str, Any] | None = None
    if args.require_complete_traces:
        selected_problems = problems(args.which)[args.shard::args.shards]
        expected_seeds = readings_of(args.which)
        expected_ids = {
            (problem.key, seed)
            for problem in selected_problems
            for seed in expected_seeds
        }
        expected = len(expected_ids)
        gate = trace_batch_gate(
            rows, expected, expected_reading_ids=expected_ids,
            trace_directory=args.out,
        )
        record["search_trace_gate"] = gate
    (args.out / "wrong_report_diagnosis.json").write_text(
        json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps(record["summary"], indent=1))
    if gate is not None:
        print(json.dumps({"search_trace_gate": gate}, sort_keys=True))
        return 0 if gate["status"] == "PASS" else 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
