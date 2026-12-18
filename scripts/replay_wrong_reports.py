"""Replay recorded candidates through variants of the route: the wrong-report loop's offline test bench. Development.

The search stage is the slow and random part of a reading; the route after it is fast and deterministic. Round 1 of
``docs/WRONG_REPORTS_LEDGER.md`` recorded every candidate the search handed in on 240 development tables, twice. Fed
back to the route as a stage that replays them, they give the route's report again exactly (checked on development
tables on 30 November 2026), so a change to the route can be tried on the same readings without searching again, and
two variants are compared on identical candidates.

Variants (``VARIANTS``):

* ``in_force``: the route in force on reading 0's candidates, a check that the replay gives the recorded report;
* ``pooled`` and ``pooled_no_switch``: the route in force, and without its switch, on the candidates of both readings
  together, the idea that a law one search missed is found by the other (on the first real table of round 1 the true
  law was in only one reading's list).

    python scripts/replay_wrong_reports.py run --record RECORD.json --out DIR --shard 0 --shards 16
    python scripts/replay_wrong_reports.py collect --record RECORD.json --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_no_switch_blind as nsb  # noqa: E402 - the frozen runner's counting and replaying stage, read only
import run_wrong_report_diagnosis as diagnosis  # noqa: E402

from apedp_dyn.discovery_l2 import default_route, no_switch_route, vouched_route_v2  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

FIRST_PASS = "first_pass"  # noqa: S105 - a source name, not a secret; candidates the route's own first pass makes; it makes them again on every replay


def searched(reading: dict[str, Any]) -> list[str]:
    """The formulas the search stage handed in, as given, in their order."""
    return [c["given"] for c in reading.get("candidates", []) if c.get("source") != FIRST_PASS and c.get("given")]


def _route(problem: curriculum.Problem, rows: dict[str, np.ndarray], formulas: Sequence[str]) -> dict[str, Any]:
    X_named = {name: rows["X"][:, i] for i, name in enumerate(problem.names)}
    pool_y = rows["pool_y"]
    return default_route.discover_law(X_named, rows["y"], rows["pool_X"], lambda asked: pool_y[np.asarray(asked, dtype=int)],
                                      proposer=nsb.replayed(list(dict.fromkeys(formulas))), noise=diagnosis.NOISE, seed=0)


def _report(step: Callable[..., dict[str, Any]], problem: curriculum.Problem, rows: dict[str, np.ndarray],
            record: dict[str, Any]) -> str | None:
    X_named = {name: rows["X"][:, i] for i, name in enumerate(problem.names)}
    out = step(record, X_named, rows["y"], rows["pool_X"])
    return str(out["law"]) if out.get("reported") and out.get("law") else None


def in_force(problem: curriculum.Problem, rows: dict[str, np.ndarray], row: dict[str, Any]) -> dict[str, str | None]:
    record = _route(problem, rows, searched(row["readings"][0]))
    return {"in_force": _report(vouched_route_v2.checked, problem, rows, record)}


def pooled(problem: curriculum.Problem, rows: dict[str, np.ndarray], row: dict[str, Any]) -> dict[str, str | None]:
    record = _route(problem, rows, [f for reading in row["readings"] for f in searched(reading)])
    return {"pooled": _report(vouched_route_v2.checked, problem, rows, record),
            "pooled_no_switch": _report(no_switch_route.checked, problem, rows, record)}


VARIANTS: tuple[Callable[..., dict[str, str | None]], ...] = (in_force, pooled)


def replay(row: dict[str, Any], problem: curriculum.Problem) -> dict[str, Any]:
    rows = problem.rows()
    out: dict[str, Any] = {"key": row["key"], "laws": {}, "counted": {}}
    for variant in VARIANTS:
        started = time.perf_counter()
        try:
            laws = variant(problem, rows, row)
        except Exception as exc:  # noqa: BLE001 - recorded per variant
            out.setdefault("errors", {})[variant.__name__] = f"{type(exc).__name__}: {exc}"[:200]
            continue
        out.setdefault("seconds", {})[variant.__name__] = round(time.perf_counter() - started, 1)
        for name, law in laws.items():
            out["laws"][name] = law
            try:
                out["counted"][name] = nsb.counted(law, problem, rows)
            except Exception:  # noqa: BLE001
                out["counted"][name] = nsb.UNSCORED
    recorded = ((row["readings"][0].get("in_force") or {}).get("law") or {}).get("law")
    out["replay_matches_reading_0"] = out["laws"].get("in_force") == (recorded if (row["readings"][0].get("in_force") or {}).get("reported") else None)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "collect"))
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    if args.command == "run":
        problems = {p.key: p for which in diagnosis.SETS for p in diagnosis.problems(which)}
        mine = [row for row in record["rows"] if not any("error" in r for r in row["readings"])][args.shard::args.shards][: args.limit]
        with (args.out / f"replay_{args.shard}.jsonl").open("w", encoding="utf-8") as handle:
            for k, row in enumerate(mine, 1):
                got = replay(row, problems[row["problem_key"]])
                handle.write(json.dumps(got) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: {got['counted']} matches={got['replay_matches_reading_0']}", flush=True)
        return 0
    replays = [json.loads(line) for path in sorted(args.out.glob("replay_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines() if line]
    summary: dict[str, Any] = {"tables": len(replays), "replay_matches_reading_0": sum(r["replay_matches_reading_0"] for r in replays),
                               "errors": sum(bool(r.get("errors")) for r in replays)}
    for name in sorted({n for r in replays for n in r["counted"]}):
        summary[name] = dict(Counter(r["counted"].get(name, nsb.NOTHING) for r in replays))
    result = {"tag": f"{diagnosis.TAG}|replay", "development_not_a_result": True, "record": str(args.record),
              "variants": [v.__name__ for v in VARIANTS], "summary": summary, "replays": replays}
    (args.out / "wrong_report_replay.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
