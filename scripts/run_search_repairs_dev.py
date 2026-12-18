#!/usr/bin/env python3
"""Development run: the search stage in force, with the implicit proposer's formulas, and with the stage's three repairs.

Status: audit-only

**Development, not a result.** Nothing here was fixed beforehand, the tables are development tables, and every law
on them has been read before. It answers three questions the owner's decision of 29 November 2026 left to a run on
machines that have PySR (``docs/OWNER_DECISIONS_2026-11-29.md``, point 2):

* does the implicit-form proposer add a law in its own form *behind the product's search*, or does that search find
  the same laws already (the first test of the outside note's engine);
* what do the stage's three repairs (``discovery_l2/search_stage_repaired.py``) do to the laws found and to the time
  a reading takes;
* what do the route's repairs (``discovery_l2/fitted_class_route.py``) do behind a real search.

**Tables** (``--sets``): ``laws``, the nine laws of the implicit proposer's study at three noise levels and two
seeds (54); ``stream``, the 122 tables the second family run left without a law; ``wide``, the 20 laws of three and
four inputs of the wider-conditions run at 1 % and 5 % noise (40), in the stream's sizes.

**Three stages** on every table, each searched once:

* ``in_force``: the product's stage (four searches whose processes cannot hang, and the memory);
* ``with_implicit``: the laws that stage proposed, read again with the implicit proposer's first three formulas in
  the last three of ten places. No second search: the first stage's proposals are replayed;
* ``repaired``: the repaired stage, searched afresh.

**Eight last steps** on each stage's one reading of the frozen path (``fitted_class_route.side_by_side``): the route
in force's (``in_force``); the same with its class rule comparing beyond the table and nothing else changed
(``beyond``); the class's next law tried, the rivals fitted, and both (``next``, ``fitted``, ``fitted_next``: the
last is the three repairs as first built); and each of those three with the class rule comparing beyond the table.
The module's last step with both repairs off is read too and has to come to the route in force's own; the record
counts where it does not. The path runs behind the screen for proposals that cannot be fitted; where the screen
dropped one, the route in force would have ended in an error.

Each reported law is counted as the owner decided on 29 November (``discovery_l2/wider_rows.py``). No law is
written to the record.

**Run once** (29 November 2026, branch ``search-repairs-run-1``, record ``benchmarks/search_repairs/dev_run1.json``).
Two things that run cannot say, for whoever runs it again. It has no arm with the stage's first seven proposals
alone, so a table gained with the implicit formulas may have been gained by the three proposals they displaced.
And "wrong" is one count: a law that is not accurate on its own table and one that fails only beyond it are not
kept apart.

    python scripts/run_search_repairs_dev.py run --out DIR --seconds 30 --shard 0 --shards 12
    python scripts/run_search_repairs_dev.py collect --out DIR
    python scripts/run_search_repairs_dev.py run --out DIR --seconds 30 --pick 0,60,180     # three named tables
    python scripts/run_search_repairs_dev.py run --out DIR --stub --limit 3      # no PySR: the script's own trial
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_wider_conditions as wider_run  # noqa: E402 - after the path is set
import study_family_stream as study  # noqa: E402
import study_handed_truth as handed  # noqa: E402
import study_implicit_proposer as implicit_study  # noqa: E402

from apedp_dyn.discovery_l2 import (  # noqa: E402
    default_route,
    fitted_class_route,
    main_search,
    search_stage_repaired,
    wider_rows,
)
from apedp_dyn.discovery_l2.across_tables import Table  # noqa: E402
from apedp_dyn.ode.extended_route import Recording, replayed  # noqa: E402
from apedp_dyn.proposers import one_of_each_fit  # noqa: E402
from apedp_dyn.proposers.implicit_form import ImplicitFormProposer  # noqa: E402
from apedp_dyn.proposers.path_fit_screen import PathFitScreen  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

TAG = "DEV-SEARCH-REPAIRS-2026-11"
SETS = ("laws", "stream", "wide")
STAGES = ("in_force", "with_implicit", "repaired")
LAST_STEPS = ("in_force", "beyond", "next", "next_beyond", "fitted", "fitted_beyond", "fitted_next", "fitted_next_beyond")
NOTHING = "nothing"
NOT_SCORED = "reported, could not be scored"
WIDE_INPUTS, WIDE_NOISES = (3, 4), (0.01, 0.05)
PLACES, IMPLICIT_PLACES = 10, 3
NOISE = "absolute"
WIDER_SEED = 20261129
STALL_REPORT_S = 1800.0


# ------------------------------------------------------------------------------------------------- the tables
def jobs(sets: Sequence[str] = SETS) -> list[dict[str, Any]]:
    """Every table of the run, in an order that does not depend on the shard."""
    out: list[dict[str, Any]] = []
    if "laws" in sets:
        for name in implicit_study.LAWS:
            for noise in implicit_study.NOISES:
                for seed in implicit_study.SEEDS:
                    out.append({"set": "laws", "name": name, "noise": noise, "seed": seed})
    if "stream" in sets:
        for (family, member, noise), row in sorted(handed.second_run().items()):
            if not row["reported"]:
                out.append({"set": "stream", "family": family, "member": member, "noise": noise})
    if "wide" in sets:
        for law in wider_run.draw_laws():
            if law["inputs"] in WIDE_INPUTS and law["noise"] in WIDE_NOISES:
                out.append({"set": "wide", "index": law["index"], "inputs": law["inputs"], "noise": law["noise"]})
    return out


def table_of(job: dict[str, Any]) -> tuple[Table, dict[str, Any], list[tuple[float, float]], int]:
    """One job's table, what it is scored against, its inputs' ranges and the seed of its reading."""
    if job["set"] == "laws":
        table, truth, test_X, test_clean, _wide_X, _wide_clean = implicit_study.law_table(job["name"], job["noise"], job["seed"])
        ranges = [tuple(map(float, r)) for r in implicit_study.LAWS[job["name"]][1].values()]
        return table, {"truth": truth, "test_X": test_X, "test_clean": test_clean}, ranges, int(job["seed"])   # type: ignore[return-value]
    if job["set"] == "stream":
        spec = study.draw_families(handed.FAMILIES_DRAWN)[job["family"]]
        family, scoring = study.tables(spec, job["noise"])
        how = next(h for h in scoring if h["index"] == job["member"])
        table = family.tables[scoring.index(how)]
        return table, how, [(curriculum.LOW, curriculum.HIGH)] * len(table.names), int(spec["family"])
    law = next(entry for entry in wider_run.draw_laws() if entry["index"] == job["index"])
    names = [f"x{i}" for i in range(law["inputs"])]
    symbols = [sp.Symbol(n) for n in names]
    truth = sp.sympify(law["text"], locals=dict(zip(names, symbols, strict=True)))
    key = hashlib.sha256(f"{TAG}|wide|{law['index']}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(key, "big"))
    total = curriculum.ROWS + curriculum.POOL + curriculum.TEST_ROWS
    X = rng.uniform(curriculum.LOW, curriculum.HIGH, (total, law["inputs"]))
    clean = np.asarray(sp.lambdify(symbols, truth, "numpy")(*X.T), dtype=float) * np.ones(total)
    y = clean + law["noise"] * float(np.sqrt(np.mean(clean ** 2))) * rng.standard_normal(total)
    dev, pool = curriculum.ROWS, curriculum.ROWS + curriculum.POOL
    pool_y = y[dev:pool]
    table = Table(f"wide {law['index']}", names, X[:dev], y[:dev], X[dev:pool], lambda asked: pool_y[np.asarray(asked, dtype=int)], {})
    return table, {"truth": truth, "test_X": X[pool:], "test_clean": clean[pool:]}, [(curriculum.LOW, curriculum.HIGH)] * len(names), int(law["index"])


# ------------------------------------------------------------------------------------------------- one reading
def _law_on(text: str, names: Sequence[str]) -> wider_rows.Law:
    symbols = [sp.Symbol(name) for name in names]
    function = sp.lambdify(symbols, sp.sympify(str(text), locals=dict(zip(names, symbols, strict=True))), "numpy")
    return lambda X: function(*X.T)


def counted(law: str | None, how: dict[str, Any], names: Sequence[str], ranges: Sequence[tuple[float, float]], seed: int) -> str:
    """One reading's outcome: nothing, or how the law it reported is counted."""
    if not law:
        return NOTHING
    scored = study.score(law, how["truth"], names, how["test_X"], how["test_clean"])
    beyond = None
    if scored["accurate"] and not scored["recovered"]:
        try:
            beyond = wider_rows.beyond(_law_on(law, names), _law_on(str(how["truth"]), names), list(ranges), seed=seed)
        except Exception:  # noqa: BLE001 - a law that cannot be tried there is not testable there
            beyond = None
    return wider_rows.counted_as(the_law=scored["recovered"], accurate=scored["accurate"], wider=beyond)


def arm(table: Table, how: dict[str, Any], ranges: Sequence[tuple[float, float]], seed: int, stage: Any) -> dict[str, Any]:
    """The frozen path once behind ``stage``, then the three last steps. ``_formulas`` is what the stage proposed."""
    recording = Recording(stage)
    screen = PathFitScreen(recording, noise=NOISE)
    columns = table.columns()
    started = time.perf_counter()
    out: dict[str, Any] = {"outcomes": dict.fromkeys(LAST_STEPS, NOTHING)}
    try:
        record = default_route.discover_law(columns, table.y, table.pool_X, table.measure, proposer=screen, noise=NOISE, seed=seed)
    except Exception as exc:  # noqa: BLE001 - a reading that cannot be made is that table's answer for every last step
        out.update({"error": f"{type(exc).__name__}: {exc}"[:200], "seconds": round(time.perf_counter() - started, 1),
                    "_formulas": list(recording.formulas)})
        return out
    out["seconds"] = round(time.perf_counter() - started, 1)
    report = screen.report()
    path = record.get("main_search")
    wider_seed = WIDER_SEED + 1000 * seed
    try:
        results = fitted_class_route.side_by_side(record, columns, table.y, table.pool_X, searched=True, noise=NOISE, seed=seed)
    except Exception as exc:  # noqa: BLE001 - last steps that cannot be made are counted, and the shard goes on
        out.update({"last_steps_error": f"{type(exc).__name__}: {exc}"[:200], "_formulas": list(recording.formulas)})
        return out
    counts: dict[str | None, str] = {None: NOTHING}                  # one law is counted once, whichever last steps report it
    for name in LAST_STEPS:
        result = results[name]
        law = str(result["law"]) if result.get("reported") and result.get("law") else None
        if law not in counts:
            try:
                counts[law] = counted(law, how, table.names, ranges, wider_seed)
            except Exception:  # noqa: BLE001 - a report that cannot be scored is counted as that, under its own name
                counts[law] = NOT_SCORED
        out["outcomes"][name] = counts[law]
        state = result.get("vouching") or {}
        out[f"{name}_checks"] = {"switched": bool(state.get("switched")), "reason": str(state.get("reason") or "")[:80],
                                 "passed": state.get("passed"), "forms_passed": state.get("forms_passed"),
                                 "compared_beyond": state.get("compared_beyond_the_rows")}
    # the module's last step with both repairs off has to come to the route in force's own
    out["plain_differs"] = not fitted_class_route.same_report(results["plain"], results["in_force"])
    out["plain_beyond_differs"] = not fitted_class_route.same_report(results["plain_beyond"], results["beyond"])
    step = results["fitted_next"]["class_repairs"]["next_member"]
    last_run = dict(getattr(stage, "last_run", {}) or {})
    out.update({"proposed": len(recording.formulas), "screen_dropped": len(report["dropped"]),
                "outside_the_allowlist": report["outside_the_allowlist"], "in_force_would_have_raised": bool(report["dropped"]),
                "path_action": record.get("action"), "found_by": getattr(path, "found_by", None),
                "class": len(fitted_class_route.class_of(path)), "next_member_applied": bool(step["applied"]),
                "taken": str(getattr(path, "law", None) or ""), "stage": _compact(last_run), "_formulas": list(recording.formulas)})
    return out


def _compact(last_run: dict[str, Any]) -> dict[str, Any]:
    """What of a stage's own record is worth a line: the searches' time, what each proposed, failures, copies."""
    searches = last_run.get("searches", last_run)
    one = searches.get("one_of_each_fit") or {}
    return {"seconds": searches.get("seconds"), "proposed": searches.get("proposed"), "failures": len(searches.get("failures") or []),
            "merged_from": searches.get("merged_from"), "copies": len(one.get("copies") or []) if one else None,
            "asked": one.get("proposed") if one else None}


def is_one_of(law: str, formulas: Sequence[str], table: Table) -> bool:
    """Whether the law the path took is one of these proposals, told by the path's own fit of each and not by its text."""
    if not law or not formulas:
        return False
    mine = one_of_each_fit.path_fit(law, table.names, table.X, table.y, NOISE)
    if mine is None:
        return False
    floor = main_search.NUMERIC_FLOOR * max(float(np.sqrt(np.mean(table.y ** 2))), 1e-300)
    for formula in formulas:
        other = one_of_each_fit.path_fit(formula, table.names, table.X, table.y, NOISE)
        if other is not None and float(np.sqrt(np.mean((other[0] - mine[0]) ** 2))) < floor:
            return True
    return False


def implicit_formulas(table: Table) -> list[str]:
    """The implicit proposer's first formulas on the table's rows, as it hands them to a route."""
    frame = pd.DataFrame({**table.columns(), "__target__": table.y})
    try:
        proposals = ImplicitFormProposer().fit_and_propose(frame, target_col="__target__")
    except Exception:  # noqa: BLE001 - a proposer that fails proposes nothing
        return []
    return [str(p.formula) for p in proposals][:IMPLICIT_PLACES]


def stages_for(table: Table, seed: int, seconds: float, stub: bool, hall_dir: str | None) -> tuple[Any, Any]:
    """The stage in force and the repaired one, as the product would build them here; or stand-ins with no search."""
    if stub:
        product = "*".join(table.names)
        handed_in = [" + ".join(table.names), product, f"1.5*{product} + 0.5"]
        return replayed(handed_in), replayed([*handed_in, f"1.50001*{product} + 0.49999"])
    from apedp_dyn.proposers import hard_exit

    in_force, _described = hard_exit.stage_in_force_that_cannot_hang(seconds, seed=seed)
    repaired, _described = search_stage_repaired.repaired_search_stage(
        seconds, seed=seed, noise=NOISE, hall_dir=hall_dir, portfolio=hard_exit.BoundedPortfolio, wrap_member=hard_exit.HardExit)
    return in_force, repaired


def read(job: dict[str, Any], seconds: float, stub: bool = False, hall_dir: str | None = None) -> dict[str, Any]:
    table, how, ranges, seed = table_of(job)
    row: dict[str, Any] = {**job, "inputs": len(table.names)}
    in_force, repaired = stages_for(table, seed, seconds, stub, hall_dir)
    faulthandler.dump_traceback_later(STALL_REPORT_S, repeat=True, file=sys.stderr)
    try:
        first = arm(table, how, ranges, seed, in_force)
        proposed = first.pop("_formulas")
        extra = implicit_formulas(table)
        others = [formula for formula in proposed if formula not in extra]
        second = arm(table, how, ranges, seed, replayed([*others[: PLACES - len(extra)], *extra]))
        second.pop("_formulas")
        second.update({"implicit_formulas": len(extra), "displaced": max(0, len(others) - (PLACES - len(extra))),
                       "taken_is_an_implicit_formula": is_one_of(str(second.get("taken") or ""), extra, table)})
        third = arm(table, how, ranges, seed, repaired)
        third.pop("_formulas")
    finally:
        faulthandler.cancel_dump_traceback_later()
    for got in (first, second, third):
        got.pop("taken", None)                       # no law is written to the record
    row.update({"in_force": first, "with_implicit": second, "repaired": third})
    return row


# ------------------------------------------------------------------------------------------------- the record
def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    kinds = (wider_rows.THE_LAW, wider_rows.WRONG, wider_rows.ACCURATE_BEYOND, wider_rows.NOT_TESTABLE_BEYOND)
    out: dict[str, Any] = {"tables": len(rows), "by_set": {}}
    for name in ("all", *SETS):
        sel = [r for r in rows if name == "all" or r["set"] == name]
        if not sel:
            continue
        entry: dict[str, Any] = {"tables": len(sel)}
        for stage in STAGES:
            got = [r[stage] for r in sel]
            cell: dict[str, Any] = {"errors": sum("error" in g for g in got),
                                    "last_steps_errors": sum("last_steps_error" in g for g in got),
                                    "in_force_would_have_raised": sum(bool(g.get("in_force_would_have_raised")) for g in got),
                                    "seconds_median": round(statistics.median(g["seconds"] for g in got), 1),
                                    "seconds_max": max(g["seconds"] for g in got),
                                    "outside_the_allowlist": sum(int(g.get("outside_the_allowlist") or 0) for g in got),
                                    "plain_differs_from_in_force": sum(bool(g.get("plain_differs")) for g in got),
                                    "plain_beyond_differs_from_beyond": sum(bool(g.get("plain_beyond_differs")) for g in got),
                                    "proposed": sum(int(g.get("proposed") or 0) for g in got)}
            for step in LAST_STEPS:
                reported = [g["outcomes"][step] for g in got if g["outcomes"][step] != NOTHING]
                scored = [kind for kind in reported if kind != NOT_SCORED]
                cell[step] = {"reported": len(reported), **{kind: reported.count(kind) for kind in kinds},
                              "not_scored": len(reported) - len(scored),
                              "share_of_wrong": wider_rows.tally(scored)["share_of_wrong"]["verdict"]}
            entry[stage] = cell
        base = [r["in_force"]["outcomes"]["in_force"] for r in sel]
        for stage in STAGES:
            for step in LAST_STEPS:
                if (stage, step) == ("in_force", "in_force"):
                    continue
                now = [r[stage]["outcomes"][step] for r in sel]
                moved = Counter((before, after) for before, after in zip(base, now, strict=True) if before != after)
                entry[f"{stage}/{step} against the product"] = {f"{before} -> {after}": n for (before, after), n in sorted(moved.items())}
        entry["implicit_formula_taken"] = sum(bool(r["with_implicit"].get("taken_is_an_implicit_formula")) for r in sel)
        entry["implicit_formulas_displaced_a_proposal"] = sum(bool(r["with_implicit"].get("displaced")) for r in sel)
        out["by_set"][name] = entry
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("command", choices=("run", "collect", "count"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--sets", default=",".join(SETS))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pick", default="", help="read these tables only: their places in the run's order, with commas")
    parser.add_argument("--stub", action="store_true", help="no search: stand-in stages, to try the script")
    args = parser.parse_args(argv)
    sets = tuple(s for s in args.sets.split(",") if s)
    if args.command == "count":
        print(json.dumps(dict(Counter(job["set"] for job in jobs(sets)))))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        mine = jobs(sets)[args.shard::args.shards]
        if args.pick:
            every = jobs(sets)
            mine = [every[int(place)] for place in args.pick.split(",")]
        if args.limit:
            mine = mine[: args.limit]
        halls = None if args.stub else str(args.out / f"halls_{args.shard}")
        with (args.out / f"rows_{args.shard}.jsonl").open("w", encoding="utf-8") as handle:
            for k, job in enumerate(mine, 1):
                started = time.perf_counter()
                row = read(job, args.seconds, args.stub, halls)
                handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: {job['set']} in {time.perf_counter() - started:.0f} s "
                      f"{ {stage: row[stage]['outcomes']['in_force'] for stage in STAGES} }", flush=True)
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    halls_found = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.out.glob("halls_*/hall_*.json"))]
    record = {"tag": TAG, "development_not_a_result": True,
              "what": "development tables read behind the product's search stage, with the implicit proposer's formulas, and "
                      "behind the repaired stage; each by eight last steps: the route in force's, the same comparing "
                      "beyond the table, and each combination of fitted rivals, the class's next law and comparing beyond "
                      "the table; no law is written here",
              "last_steps": list(LAST_STEPS),
              "settings": {"seconds": args.seconds, "places": PLACES, "implicit_places": IMPLICIT_PLACES, "noise_model": NOISE},
              "summary": summarise(rows), "rows": rows}
    (args.out / "search_repairs_dev.json").write_text(json.dumps(record, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    (args.out / "search_repairs_halls.json").write_text(json.dumps(halls_found, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
