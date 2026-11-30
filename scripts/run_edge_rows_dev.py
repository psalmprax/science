#!/usr/bin/env python3
"""Development run: the route in force's last step, without its switch, and with the edge test, behind the search.

Status: audit-only

**Development, not a result.** Nothing was fixed beforehand, the tables are development tables, and every law on
them has been read before. The owner approved it on 30 November 2026 (``docs/OUTSIDE_PROPOSALS_CHECKED_2026-11-30.md``,
section 5).

**Tables:** the 216 of ``scripts/run_search_repairs_dev.py`` (``benchmarks/search_repairs/dev_run1.json``), built the
same way. **One search for each,** by the stage in force at 30 seconds a search, and the frozen path once behind the
screen for proposals that cannot be fitted. **Four last steps** on that one reading:

* ``in_force``: ``vouched_route_v2.checked``;
* ``no_switch``: the same, but where the last checks report another law because the one taken failed a test,
  nothing is reported (in 15 readings of the first run, 10 of the laws reported that way were wrong);
* ``edge``: the same as ``in_force``, and a reported law must also pass the edge test
  (``discovery_l2/edge_rows.py``): for each input in turn its lowest and highest ``EDGE_SHARE`` of the rows are held
  out, the law's constants are refitted on the rest, and the held-out rows are tested at the last checks' level;
* ``no_switch_edge``: both.

``EDGE_SHARE`` is a setting of this run, the value of the design the owner approved. It is not a named threshold:
adding it to ``specifications/discovery_checks_additions_v1.json`` was refused in the session that wrote this, and a
plan that used it would have to name it with the owner's word.

**Each reported law, counted apart** (the owner's note of 30 November): whether it is the law by form; whether it is
accurate on the table's own range; whether it is accurate on rows from a range twice as wide; and on how many of those
rows it is not a finite number. No law is written to the record.

    python scripts/run_edge_rows_dev.py run --out DIR --seconds 30 --shard 0 --shards 12
    python scripts/run_edge_rows_dev.py collect --out DIR
    python scripts/run_edge_rows_dev.py run --out DIR --stub --pick 0,60,180      # no PySR: the script's own trial
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_search_repairs_dev as base  # noqa: E402 - after the path is set
import study_family_stream as study  # noqa: E402

from apedp_dyn.conf.discovery_checks import LAST_CHECKS_TEST_LEVEL  # noqa: E402
from apedp_dyn.discovery_l2 import (  # noqa: E402
    default_route,
    edge_rows,
    vouched_route_v2,
    wider_rows,
)
from apedp_dyn.discovery_l2.across_tables import Table  # noqa: E402
from apedp_dyn.ode.extended_route import Recording  # noqa: E402
from apedp_dyn.proposers.path_fit_screen import PathFitScreen  # noqa: E402

TAG = "DEV-EDGE-ROWS-2026-11"
EDGE_SHARE = 0.15                       #: a setting of this run (see the module's text), not a named threshold
STEPS = ("in_force", "no_switch", "edge", "no_switch_edge")
NOTHING = "nothing"
NOISE = base.NOISE
WIDER_SEED = base.WIDER_SEED


def described(law: str, how: dict[str, Any], names: Sequence[str], ranges: Sequence[tuple[float, float]], seed: int) -> dict[str, Any]:
    """One reported law, counted apart: by form, on the table, beyond it, and where beyond it it is not a number."""
    scored = study.score(law, how["truth"], names, how["test_X"], how["test_clean"])
    out: dict[str, Any] = {"the_law": scored["recovered"], "accurate_on_table": scored["accurate"], "accurate_beyond": None,
                           "testable_beyond": None, "not_finite_beyond": None, "rows_beyond": None}
    try:
        truth, mine = base._law_on(str(how["truth"]), names), base._law_on(law, names)
        rows = wider_rows.wide_rows(list(ranges), truth, seed=seed)
        out["rows_beyond"] = len(rows)
        out["not_finite_beyond"] = int(np.sum(~np.isfinite(wider_rows.real_values(mine, rows)))) if len(rows) else None
        if scored["accurate"] and not scored["recovered"]:
            beyond = wider_rows.beyond(mine, truth, list(ranges), seed=seed)
            out["testable_beyond"], out["accurate_beyond"] = bool(beyond["testable"]), beyond["accurate"]
    except Exception as exc:  # noqa: BLE001 - a law that cannot be tried beyond its table is recorded as that
        out["beyond_error"] = f"{type(exc).__name__}: {exc}"[:120]
    wider = {"testable": out["testable_beyond"], "accurate": out["accurate_beyond"]} if out["testable_beyond"] is not None else None
    out["counted_as"] = wider_rows.counted_as(the_law=scored["recovered"], accurate=scored["accurate"], wider=wider)
    return out


def last_steps(record: dict[str, Any], table: Table) -> dict[str, dict[str, Any]]:
    """The four last steps on one reading: what each reports, and why it withheld."""
    columns = table.columns()
    after = vouched_route_v2.checked(record, columns, table.y, table.pool_X)
    state = after.get("vouching") or {}
    law = str(after["law"]) if after.get("reported") and after.get("law") else None
    switched = bool(state.get("switched"))
    edge: dict[str, Any] | None = None
    if law:
        edge = edge_rows.edge_test(law, table.names, table.X, table.y, share=EDGE_SHARE, level=LAST_CHECKS_TEST_LEVEL, noise=NOISE)
    edge_fails = bool(edge is not None and edge["applied"] and not edge["passed"])
    reports = {"in_force": law, "no_switch": None if switched else law, "edge": None if edge_fails else law,
               "no_switch_edge": None if switched or edge_fails else law}
    compact = None if edge is None else {"applied": edge["applied"], "passed": edge["passed"], "failed_on": edge["failed_on"],
                                         "p": [f.get("p") for f in edge["folds"]], "why": [f.get("why") for f in edge["folds"] if f.get("why")]}
    return {"reports": reports, "switched": switched, "edge": compact, "reason": str(state.get("reason") or "")[:80]}


def read(job: dict[str, Any], seconds: float, stub: bool = False) -> dict[str, Any]:
    table, how, ranges, seed = base.table_of(job)
    row: dict[str, Any] = {**job, "inputs": len(table.names)}
    stage, _ = base.stages_for(table, seed, seconds, stub, None)
    recording = Recording(stage)
    screen = PathFitScreen(recording, noise=NOISE)
    faulthandler.dump_traceback_later(base.STALL_REPORT_S, repeat=True, file=sys.stderr)
    started = time.perf_counter()
    try:
        record = default_route.discover_law(table.columns(), table.y, table.pool_X, table.measure, proposer=screen, noise=NOISE, seed=seed)
    except Exception as exc:  # noqa: BLE001 - a reading that cannot be made is that table's answer for every last step
        row.update({"error": f"{type(exc).__name__}: {exc}"[:200], "outcomes": dict.fromkeys(STEPS, NOTHING),
                    "seconds": round(time.perf_counter() - started, 1)})
        return row
    finally:
        faulthandler.cancel_dump_traceback_later()
    row["seconds"] = round(time.perf_counter() - started, 1)
    row["screen_dropped"] = len(screen.report()["dropped"])
    try:
        steps = last_steps(record, table)
    except Exception as exc:  # noqa: BLE001 - last steps that cannot be made are counted, and the shard goes on
        row.update({"last_steps_error": f"{type(exc).__name__}: {exc}"[:200], "outcomes": dict.fromkeys(STEPS, NOTHING)})
        return row
    wider_seed = WIDER_SEED + 1000 * seed
    laws: dict[str, dict[str, Any]] = {}
    for law in {law for law in steps["reports"].values() if law}:
        try:
            laws[law] = described(law, how, table.names, ranges, wider_seed)
        except Exception as exc:  # noqa: BLE001 - a law that cannot be scored is counted under its own name
            laws[law] = {"counted_as": base.NOT_SCORED, "error": f"{type(exc).__name__}: {exc}"[:120]}
    row["outcomes"] = {step: laws[law]["counted_as"] if law else NOTHING for step, law in steps["reports"].items()}
    row["reported"] = {step: {k: v for k, v in laws[law].items() if k != "counted_as"} if law else None
                       for step, law in steps["reports"].items()}
    row.update({"switched": steps["switched"], "edge": steps["edge"], "reason": steps["reason"]})
    return row


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    kinds = (wider_rows.THE_LAW, wider_rows.WRONG, wider_rows.ACCURATE_BEYOND, wider_rows.NOT_TESTABLE_BEYOND)
    out: dict[str, Any] = {"tables": len(rows), "by_set": {}}
    for name in ("all", *base.SETS):
        sel = [r for r in rows if name == "all" or r["set"] == name]
        if not sel:
            continue
        entry: dict[str, Any] = {"tables": len(sel), "errors": sum("error" in r for r in sel),
                                 "last_steps_errors": sum("last_steps_error" in r for r in sel),
                                 "screen_dropped": sum(bool(r.get("screen_dropped")) for r in sel),
                                 "seconds_median": round(statistics.median(r["seconds"] for r in sel), 1)}
        for step in STEPS:
            reported = [r["outcomes"][step] for r in sel if r["outcomes"][step] != NOTHING]
            scored = [kind for kind in reported if kind != base.NOT_SCORED]
            wrong = [r["reported"][step] for r in sel if r["outcomes"][step] == wider_rows.WRONG]
            entry[step] = {"reported": len(reported), **{kind: reported.count(kind) for kind in kinds},
                           "not_scored": len(reported) - len(scored),
                           "wrong_on_the_table": sum(not w["accurate_on_table"] for w in wrong),
                           "wrong_only_beyond": sum(bool(w["accurate_on_table"]) for w in wrong),
                           "wrong_with_rows_beyond_not_finite": sum(bool(w.get("not_finite_beyond")) for w in wrong),
                           "share_of_wrong": wider_rows.tally(scored)["share_of_wrong"]["verdict"]}
        base_outcomes = [r["outcomes"]["in_force"] for r in sel]
        for step in STEPS[1:]:
            moved = Counter((b, r["outcomes"][step]) for b, r in zip(base_outcomes, sel, strict=True) if b != r["outcomes"][step])
            entry[f"{step} against in_force"] = {f"{b} -> {a}": n for (b, a), n in sorted(moved.items())}
        entry["edge_applied"] = sum(bool((r.get("edge") or {}).get("applied")) for r in sel)
        entry["edge_failed"] = sum(bool((r.get("edge") or {}).get("applied")) and not (r.get("edge") or {}).get("passed") for r in sel)
        out["by_set"][name] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("command", choices=("run", "collect", "count"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--sets", default=",".join(base.SETS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--pick", default="", help="read these tables only: their places in the run's order, with commas")
    parser.add_argument("--stub", action="store_true", help="no search: a stand-in stage, to try the script")
    args = parser.parse_args(argv)
    sets = tuple(s for s in args.sets.split(",") if s)
    every = base.jobs(sets)
    if args.command == "count":
        print(json.dumps(dict(Counter(job["set"] for job in every))))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        mine = [every[int(p)] for p in args.pick.split(",")] if args.pick else every[args.shard::args.shards]
        with (args.out / f"rows_{args.shard}.jsonl").open("w", encoding="utf-8") as handle:
            for k, job in enumerate(mine, 1):
                started = time.perf_counter()
                row = read(job, args.seconds, args.stub)
                handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: {job['set']} in {time.perf_counter() - started:.0f} s {row['outcomes']}", flush=True)
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    record = {"tag": TAG, "development_not_a_result": True,
              "what": "the 216 development tables of the run of 29 November, each searched once by the stage in force; four last "
                      "steps on the reading: the route in force's, the same without its switch, the same with the edge test, "
                      "and both; every reported law counted apart: by form, on the table, beyond it, and where it is not a "
                      "number beyond it; no law is written here",
              "settings": {"seconds": args.seconds, "edge_share": EDGE_SHARE, "edge_level": LAST_CHECKS_TEST_LEVEL, "noise_model": NOISE},
              "last_steps": list(STEPS), "summary": summarise(rows), "rows": rows}
    lines = ",\n".join("  " + json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) for row in rows)
    text = json.dumps({**record, "rows": "@ROWS@"}, indent=1, sort_keys=True, default=str).replace('"@ROWS@"', "[\n" + lines + "\n ]")
    (args.out / "edge_rows_dev.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
