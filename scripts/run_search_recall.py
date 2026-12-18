"""Search-recall ledger, idea S5: the value-once search on the development tables (audit-only; decides nothing).

For each of the wrong-report loop's development tables (round 1's 240 curriculum tables and the 120 trap tables), run
``apedp_dyn/recursion/value_once_search.py`` and count every candidate by the owner's counting after the route's own
refit, exactly as round 1's candidates were counted (``scripts/run_wrong_report_diagnosis.py``). The collect step
compares, per noise level, how often the law is among S5's candidates with how often it was among the search in
force's (round 1, ``benchmarks/wrong_reports/round1.json`` and ``traps1.json``), and on the learnable misses
(``scripts/analyse_wrong_reports.py --learnability``). The prediction it is scored against is in
``docs/SEARCH_RECALL_LEDGER.md`` (S5), written before this ran.

    python scripts/run_search_recall.py run --out out --shard 0 --shards 16
    python scripts/run_search_recall.py collect --out out
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_wrong_reports as analysis  # noqa: E402 - after the path is set
import run_wrong_report_diagnosis as diagnosis  # noqa: E402

from apedp_dyn.discovery_l2 import wider_rows  # noqa: E402
from apedp_dyn.recursion import curriculum, value_once_search, view_search  # noqa: E402

TAG = "SEARCH-RECALL-S5-2026-12"
SETS = ("drawn", "traps", "drawn2", "drawn3", "traps3")
#: Run 1 (S5 itself) read round 1's tables and the traps; run 2 (S7) reads round 2's 300 fresh tables, never seen by S5.
DEFAULT_SETS = ("drawn", "traps")
#: The main arm uses only the search in force's functions (it has no tanh); the second is reported beside it.
ARMS = {"in force's functions": value_once_search.IN_FORCE_FUNCTIONS, "with tanh": value_once_search.FUNCTIONS}
#: Idea S8: S5's fair arm, then what the views of the target add (``apedp_dyn/recursion/view_search.py``). Its
#: candidates say which part each came from, so one run gives S5 alone and S5 with views.
VIEWS_ARM = "with views"
RECORDS = {"drawn": ROOT / "benchmarks" / "wrong_reports" / "round1.json",
           "traps": ROOT / "benchmarks" / "wrong_reports" / "traps1.json",
           "drawn2": ROOT / "benchmarks" / "wrong_reports" / "round2.json",
           "drawn3": ROOT / "benchmarks" / "wrong_reports" / "round3.json",
           "traps3": ROOT / "benchmarks" / "wrong_reports" / "traps3.json"}


def tables(sets: Sequence[str] = DEFAULT_SETS) -> list[tuple[str, curriculum.Problem]]:
    return [(which, problem) for which in sets for problem in diagnosis.problems(which)]


def read(which: str, problem: curriculum.Problem, arms: Sequence[str] = tuple(ARMS)) -> dict[str, Any]:
    rows = problem.rows()
    out: dict[str, Any] = {"set": which, "problem_key": problem.key, "noise": problem.noise, "inputs": problem.inputs,
                           "arms": {}}
    for arm in arms:
        if arm == VIEWS_ARM:
            found = view_search.search(rows["X"], rows["y"], problem.names, value_once_search.IN_FORCE_FUNCTIONS)
        else:
            found = value_once_search.search(rows["X"], rows["y"], problem.names, ARMS[arm])
        candidates = []
        for candidate in found["candidates"]:
            entry = diagnosis.scored(candidate["law"], problem, rows, rows["X"], True) or {}
            entry["bits"] = candidate["bits"]
            if "view" in candidate:
                entry["view"] = candidate["view"]
            candidates.append(entry)
        out["arms"][arm] = {"seconds": found["seconds"], "leaves": found["leaves"], "bank": found["bank"],
                            "found": any(c.get("counted") == wider_rows.THE_LAW for c in candidates),
                            "shortest": candidates[0].get("counted") if candidates else "nothing", "candidates": candidates}
        if arm == VIEWS_ARM:
            out["arms"][arm].update({
                "view_seconds": found["view_seconds"], "views": found["views"],
                "found_without_views": any(c.get("counted") == wider_rows.THE_LAW for c in candidates if c.get("view") == "plain")})
    return out


def _in_force(which: str) -> dict[str, dict[str, Any]] | None:
    """The search in force's recorded readings of a set; ``None`` while that record is not in the repository."""
    if not RECORDS[which].exists():
        return None
    record = json.loads(RECORDS[which].read_text(encoding="utf-8"))
    return {row["problem_key"]: row for row in record["rows"] if not any("error" in r for r in row["readings"])}


def _found(row: dict[str, Any], readings: Sequence[int]) -> bool:
    """Is the law among the candidates of these readings of the search in force? (a set may record one reading only)"""
    return any(c.get("counted") == wider_rows.THE_LAW for k in readings if k < len(row["readings"])
               for c in row["readings"][k].get("candidates", []))


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    present = [which for which in SETS if any(r["set"] == which for r in rows)]
    problems = {p.key: p for _, p in tables(present)}
    for which in present:
        before = _in_force(which)
        for noise in sorted({r["noise"] for r in rows if r["set"] == which}):
            if before is None:        # the readings in force are not recorded yet: S5 and the views by themselves
                got = [r for r in rows if r["set"] == which and r["noise"] == noise]
                entry: dict[str, Any] = {"tables": len(got), "the search in force": "not recorded yet"}
                for arm in (*ARMS, VIEWS_ARM):
                    there = [r["arms"][arm] for r in got if arm in r["arms"]]
                    if there:
                        entry[arm] = {"law among the candidates": sum(a["found"] for a in there),
                                      "CPU seconds, median": statistics.median(a["seconds"] for a in there)}
                        if arm == VIEWS_ARM:
                            entry[arm]["law among S5's candidates alone"] = sum(a["found_without_views"] for a in there)
                            entry[arm]["CPU seconds of the views, median"] = statistics.median(a["view_seconds"] for a in there)
                out[f"{which} at noise {noise}"] = entry
                continue
            mine = [r for r in rows if r["set"] == which and r["noise"] == noise and r["problem_key"] in before]
            learnable = []
            for r in mine:
                split = analysis.learnability([before[r["problem_key"]]], problems)
                if split["missed_learnable"]:
                    learnable.append(r)
            entry = {
                "tables": len(mine),
                "law among the search in force's candidates (reading 0)": sum(_found(before[r["problem_key"]], [0]) for r in mine),
                "either reading in force": sum(_found(before[r["problem_key"]], [0, 1]) for r in mine),
                "learnable misses of the search in force": len(learnable),
                "in force seconds per reading, median": statistics.median(before[r["problem_key"]]["readings"][0]["seconds"] for r in mine) if mine else None,
            }
            if not any(len(before[r["problem_key"]]["readings"]) > 1 for r in mine):
                del entry["either reading in force"]        # round 3 recorded one reading a table
            for arm in ARMS:
                got = [r for r in mine if arm in r["arms"]]
                if not got:
                    continue
                entry[arm] = {
                    "law among S5's candidates": sum(r["arms"][arm]["found"] for r in got),
                    "S5 or reading 0": sum(r["arms"][arm]["found"] or _found(before[r["problem_key"]], [0]) for r in got),
                    "learnable misses found by S5": sum(r["arms"][arm]["found"] for r in learnable if arm in r["arms"]),
                    "S5's shortest description, counted": dict(Counter(r["arms"][arm]["shortest"] for r in got)),
                    "S5 CPU seconds, median and most": [statistics.median(r["arms"][arm]["seconds"] for r in got),
                                                        max(r["arms"][arm]["seconds"] for r in got)] if got else None,
                }
            seen = [r for r in mine if VIEWS_ARM in r["arms"]]
            if seen:        # S8: S5 alone and with the views, each beside one reading of the search in force
                parts = [r["arms"][VIEWS_ARM] for r in seen]
                first = [_found(before[r["problem_key"]], [0]) for r in seen]
                every = [r["arms"][VIEWS_ARM] for r in rows if r["set"] == which and r["noise"] == noise and VIEWS_ARM in r["arms"]]
                entry[VIEWS_ARM] = {
                    "law among S5's candidates alone": sum(a["found_without_views"] for a in parts),
                    "law among the candidates with views": sum(a["found"] for a in parts),
                    "S5 or reading 0": sum(a["found_without_views"] or f for a, f in zip(parts, first, strict=True)),
                    "S5 with views, or reading 0": sum(a["found"] or f for a, f in zip(parts, first, strict=True)),
                    "learnable misses found with views": sum(r["arms"][VIEWS_ARM]["found"] for r in learnable if VIEWS_ARM in r["arms"]),
                    "CPU seconds, median": statistics.median(a["seconds"] for a in parts),
                    "CPU seconds of the views, median": statistics.median(a["view_seconds"] for a in parts),
                    # every table the views arm read, whether or not the search in force's reading of it is on record
                    "every table read": {"tables": len(every),
                                         "law among S5's candidates alone": sum(a["found_without_views"] for a in every),
                                         "law among the candidates with views": sum(a["found"] for a in every)},
                }
            out[f"{which} at noise {noise}"] = entry
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sets", default=",".join(DEFAULT_SETS), help="comma-separated, from " + ", ".join(SETS))
    parser.add_argument("--arms", default="all", help="'all', 'main' for the search in force's functions only, or 'views' for idea S8")
    args = parser.parse_args(argv)
    sets = tuple(s for s in args.sets.split(",") if s)
    unknown = sorted(set(sets) - set(SETS))
    if unknown:
        parser.error(f"no such set: {unknown}")
    arms = tuple(ARMS) if args.arms == "all" else (VIEWS_ARM,) if args.arms == "views" else ("in force's functions",)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        mine = tables(sets)[args.shard::args.shards][: args.limit]
        with (args.out / f"rows_{args.shard}.jsonl").open("w", encoding="utf-8") as handle:
            for k, (which, problem) in enumerate(mine, 1):
                row = read(which, problem, arms)
                handle.write(json.dumps(row, default=str) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: {which} {problem.noise} " + " | ".join(
                    f"{arm}: found={a['found']} shortest={a['shortest']} {a['seconds']} s" for arm, a in row["arms"].items()),
                    flush=True)
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl"))
            for line in path.read_text(encoding="utf-8").splitlines() if line]
    record = {"tag": TAG, "development_not_a_result": True,
              "what": ("idea S5 of docs/SEARCH_RECALL_LEDGER.md on the wrong-report loop's development tables; every "
                       "candidate refitted by the route and counted by the owner's counting; laws are written here "
                       "because these are development laws"),
              "summary": summarise(rows), "rows": rows}
    (args.out / "search_recall_s5.json").write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
