#!/usr/bin/env python3
"""Development: the route in force against three repairs to its last step, one by one and together, on lists handed in.

Status: audit-only

**Development, not a result.** ``apedp_dyn/discovery_l2/fitted_class_route.py`` repairs three things in how a law is
chosen from a class and vouched for. This reads the 122 tables the second family run left without a law three ways,
with no search:

* ``last_of_ten``: nine ordinary laws and then the true form;
* ``alone``: the true form alone;
* ``none``: ten ordinary laws and no true form. Whatever is reported here is not the law.

The frozen path runs once for each reading, behind the screen for proposals that cannot be fitted. Its record is
then given to eight last steps (``fitted_class_route.side_by_side``), which differ in that step and in nothing else:

* ``in_force``: the route in force's;
* ``beyond``: the same, with its class rule comparing beyond the table as well and nothing else changed;
* ``next``, ``fitted``, ``fitted_next``: the class's next law tried, the rivals fitted, and both (``fitted_next`` is
  the three repairs as first built);
* ``next_beyond``, ``fitted_beyond``, ``fitted_next_beyond``: each of those with the class rule comparing beyond the
  table.

The module's last step with both repairs off is read as well and has to come to the route in force's own; the
summary counts where it does not. Two stricter rules are counted from the rows without being built: a law the
checks put in another's place is never reported; and a law is reported only when every law that passed the checks'
tests has its shape. Where the screen dropped a proposal, the route in force would have ended in an error, and
that is counted for its arm.

Each reported law is counted as the owner decided on 29 November 2026 (``apedp_dyn/discovery_l2/wider_rows.py``):
the law itself, wrong, accurate beyond its table, or accurate and not testable beyond its table. "Wrong" includes a
law that is accurate on the table's own range, is not the law, and is not accurate on rows from a range twice as
wide.

    python scripts/study_fitted_class_route.py --out benchmarks/family_stream/dev_fitted_class_route.json --jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import study_family_stream as study  # noqa: E402 - after the path is set
import study_handed_truth as handed  # noqa: E402
import study_list_sensitivity as lists  # noqa: E402

from apedp_dyn.discovery_l2 import (  # noqa: E402
    default_route,
    fitted_class_route,
    wider_rows,
)
from apedp_dyn.ode.extended_route import replayed  # noqa: E402
from apedp_dyn.proposers.path_fit_screen import PathFitScreen  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

TAG = "DEV-FITTED-CLASS-ROUTE-2026-11"
WAYS = ("last_of_ten", "alone", "none")
ARMS = ("in_force", "beyond", "next", "next_beyond", "fitted", "fitted_beyond", "fitted_next", "fitted_next_beyond")
OURS = ARMS[2:]             #: the last steps made by ``fitted_class_route.checked``, which says how many shapes passed
NOTHING = "nothing"
WIDER_SEED = 20261129


def _law_on(text: str, names: Sequence[str]) -> wider_rows.Law:
    symbols = [sp.Symbol(name) for name in names]
    function = sp.lambdify(symbols, sp.sympify(str(text), locals=dict(zip(names, symbols, strict=True))), "numpy")
    return lambda X: function(*X.T)


def counted(law: str | None, how: dict[str, Any], names: Sequence[str], seed: int) -> str:
    """One reading's outcome: nothing, or how the law it reported is counted."""
    if not law:
        return NOTHING
    scored = study.score(law, how["truth"], names, how["test_X"], how["test_clean"])
    wider = None
    if scored["accurate"] and not scored["recovered"]:
        try:
            wider = wider_rows.beyond(_law_on(law, names), _law_on(str(how["truth"]), names),
                                      [(curriculum.LOW, curriculum.HIGH)] * len(names), seed=seed)
        except Exception:  # noqa: BLE001 - a law that cannot be tried there is not testable there
            wider = None
    return wider_rows.counted_as(the_law=scored["recovered"], accurate=scored["accurate"], wider=wider)


def one(job: tuple[int, float, tuple[int, ...]]) -> list[dict[str, Any]]:
    index, noise, wanted = job
    spec = study.draw_families(handed.FAMILIES_DRAWN)[index]
    family, scoring = study.tables(spec, noise)
    rows = []
    for table, how in zip(family.tables, scoring, strict=True):
        if how["index"] not in wanted:
            continue
        own, truth = list(lists.OWN[spec["inputs"]]), str(how["truth"])
        row: dict[str, Any] = {"family": spec["family"], "member": how["index"], "noise": noise, "inputs": spec["inputs"]}
        for way, laws in (("last_of_ten", [*own[:9], truth]), ("alone", [truth]), ("none", own)):
            screen = PathFitScreen(replayed(laws), noise="absolute")
            seed = int(spec["family"])
            cell: dict[str, Any] = {}
            try:
                record = default_route.discover_law(table.columns(), table.y, table.pool_X, table.measure, proposer=screen,
                                                    noise="absolute", seed=seed)
            except Exception as exc:  # noqa: BLE001 - a reading that cannot be made is that table's answer for both arms
                row[way] = {"error": f"{type(exc).__name__}: {exc}"[:200], **dict.fromkeys(ARMS, NOTHING)}
                continue
            dropped = screen.report()["dropped"]
            path = record.get("main_search")
            cell["path_action"] = record.get("action")
            cell["class"] = len(fitted_class_route.class_of(path))
            cell["screen_dropped"] = len(dropped)
            results = fitted_class_route.side_by_side(record, table.columns(), table.y, table.pool_X, searched=True,
                                                      noise="absolute", seed=seed)
            wider_seed = WIDER_SEED + 1000 * seed + int(how["index"])
            counts: dict[str | None, str] = {None: NOTHING}          # one law is counted once, whichever last steps report it
            for arm in ARMS:
                result = results[arm]
                law = str(result["law"]) if result.get("reported") and result.get("law") else None
                if law not in counts:
                    counts[law] = counted(law, how, table.names, wider_seed)
                cell[arm] = counts[law]
                state = result.get("vouching") or {}
                cell[f"{arm}_reason"] = str(state.get("reason") or "")[:90]
                cell[f"{arm}_switched"] = bool(state.get("switched"))
                cell[f"{arm}_passed"] = (state.get("members") or 0) - (state.get("refused") or 0) if state.get("applied") else None
                if arm in OURS:
                    cell[f"{arm}_forms_passed"] = state.get("forms_passed")
            # this module's last step with both repairs off has to come to the route in force's own
            cell["plain_differs"] = not fitted_class_route.same_report(results["plain"], results["in_force"])
            cell["plain_beyond_differs"] = not fitted_class_route.same_report(results["plain_beyond"], results["beyond"])
            after = results["fitted_next"]
            cell["compared_beyond"] = (results["fitted_next_beyond"].get("vouching") or {}).get("compared_beyond_the_rows")
            if dropped:                                   # the route in force has no screen: it would have ended in an error
                cell["in_force_would_have_raised"] = True
            step = after["class_repairs"]["next_member"]
            cell["next_member_applied"] = bool(step["applied"])
            cell["rivals_fitted"] = (after.get("vouching") or {}).get("rivals_fitted")
            held = after.get("tentative_law") if not after.get("reported") else None
            cell["fitted_next_held_back_the_law"] = bool(held and study.score(held, how["truth"], table.names, how["test_X"],
                                                                              how["test_clean"])["recovered"])
            row[way] = cell
        rows.append(row)
    return rows


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"tables": len(rows)}
    kinds = (wider_rows.THE_LAW, wider_rows.WRONG, wider_rows.ACCURATE_BEYOND, wider_rows.NOT_TESTABLE_BEYOND)
    for way in WAYS:
        got = [r[way] for r in rows]
        entry: dict[str, Any] = {"readings": len(got), "errors": sum("error" in g for g in got),
                                 "from_a_class": sum(bool(g.get("class")) for g in got),
                                 "screen_dropped_a_proposal": sum(bool(g.get("screen_dropped")) for g in got),
                                 "next_member_applied": sum(bool(g.get("next_member_applied")) for g in got),
                                 "plain_differs_from_in_force": sum(bool(g.get("plain_differs")) for g in got),
                                 "plain_beyond_differs_from_beyond": sum(bool(g.get("plain_beyond_differs")) for g in got)}
        for arm in ARMS:
            reported = [g[arm] for g in got if g[arm] != NOTHING]
            entry[arm] = {"reported": len(reported), **{kind: reported.count(kind) for kind in kinds},
                          "share_of_wrong": wider_rows.tally(reported)["share_of_wrong"]["verdict"]}
        for arm in ARMS[1:]:
            moved = Counter((g["in_force"], g[arm]) for g in got if g["in_force"] != g[arm])
            entry[f"changed_{arm}"] = {f"{before} -> {after}": count for (before, after), count in sorted(moved.items())}
            entry[f"withheld_{arm}"] = dict(Counter(g["in_force"] for g in got if g["in_force"] != NOTHING and g[arm] == NOTHING))
            entry[f"added_{arm}"] = dict(Counter(g[arm] for g in got if g["in_force"] == NOTHING and g[arm] != NOTHING))
            entry[f"reasons_for_withholding_{arm}"] = dict(Counter(g.get(f"{arm}_reason", "")[:60] for g in got
                                                                   if g["in_force"] != NOTHING and g[arm] == NOTHING))
        # two stricter rules, counted from the rows and not built: a law the checks put in another's place is never
        # reported; and a law is reported only when every law that passed the checks' tests has its shape
        stricter: dict[str, Any] = {}
        for arm in OURS:
            never = [NOTHING if g.get(f"{arm}_switched") else g[arm] for g in got]
            one_shape = [g[arm] if g.get(f"{arm}_forms_passed") in (None, 1) else NOTHING for g in got]
            for name, outcomes in ((f"{arm}, never a law in another's place", never), (f"{arm}, one shape passed", one_shape)):
                reported = [kind for kind in outcomes if kind != NOTHING]
                stricter[name] = {"reported": len(reported), **{kind: reported.count(kind) for kind in kinds},
                                  "share_of_wrong": wider_rows.tally(reported)["share_of_wrong"]["verdict"]}
        entry["stricter_rules_counted_from_the_rows"] = stricter
        entry["by_noise"] = {str(noise): {arm: dict(Counter(r[way][arm] for r in rows if r["noise"] == noise)) for arm in ARMS}
                             for noise in sorted({r["noise"] for r in rows})}
        out[way] = entry
    return out


def as_text(record: dict[str, Any]) -> str:
    """The record as it is written: the summary spread out to be read, each table's row on one line."""
    rows = ",\n".join("  " + json.dumps(row, sort_keys=True, separators=(",", ":")) for row in record["rows"])
    head = json.dumps({**record, "rows": "@ROWS@"}, indent=1, sort_keys=True)
    return head.replace('"@ROWS@"', "[\n" + rows + "\n ]") + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="read only the first units (a trial of the script)")
    args = parser.parse_args(argv)
    wanted: dict[tuple[int, float], list[int]] = {}
    for (family, member, noise), row in handed.second_run().items():
        if not row["reported"]:
            wanted.setdefault((family, noise), []).append(member)
    jobs = [(family, noise, tuple(sorted(members))) for (family, noise), members in sorted(wanted.items())]
    if args.limit:
        jobs = jobs[: args.limit]
    started, rows = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for got in pool.map(one, jobs):
            rows.extend(got)
    record = {"tag": TAG, "development_not_a_result": True,
              "what": "the 122 tables the second family run left without a law, read with no search: the frozen path once, "
                      "then eight last steps: the route in force's, the same comparing beyond the table, and each "
                      "combination of fitted rivals, the class's next law and comparing beyond the table; no law is "
                      "written here",
              "last_steps": list(ARMS),
              "settings": {"seconds": round(time.perf_counter() - started), "max_members": fitted_class_route.MAX_MEMBERS,
                           "wider_rows": {"widen": wider_rows.WIDER_ROWS_WIDEN, "cap": wider_rows.WIDER_ROWS_CAP,
                                          "rows_needed": wider_rows.WIDER_ROWS_MIN, "drawn": wider_rows.DRAWS}},
              "summary": summarise(rows), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(as_text(record), encoding="utf-8")
    print(json.dumps(record["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
