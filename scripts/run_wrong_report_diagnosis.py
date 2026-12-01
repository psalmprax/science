"""Development data for the wrong-report research loop: every candidate and report, on fresh tables, read twice.

**Development, decides nothing.** The route in force reports too many wrong laws behind the product's own search (24 of
142 on the 240 tables of the no-switch rehearsal, by the owner's counting of 29 November 2026). The records so far
keep counts only, so no idea for cutting them can be tried without running the search again. This run keeps what an
idea needs, for tables drawn fresh from the development curriculum (never the held-back laws, the held-back real
tables, or the frozen blind test's arms):

* the true law, its inputs and its noise, so the rows can be drawn again offline (the curriculum is deterministic);
* for each of two **independent readings** (the search stage and the route with seeds 0 and 1): every candidate the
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
    default_route,
    no_switch_route,
    refined_search,
    vouched_route_v2,
)
from apedp_dyn.recursion import curriculum, trap_laws  # noqa: E402

TAG = "WRONG-REPORT-DIAGNOSIS-2026-12"
SEED = 20261201                   #: not the rehearsal's (20261130) and not the frozen plan's (its digest)
DRAWN = 240
TRAPS = 120                       #: the red-team arm: laws from ``trap_laws``, not the curriculum
SEED_2, DRAWN_2, NOISE_2 = 20261202, 300, 0.01   #: round 2: a fresh draw, every table at 1 % noise (the ledger's plan)
SETS = ("drawn", "traps", "drawn2")
READINGS = (0, 1)                 #: the seeds of the two independent readings
SECONDS = nsb.SECONDS
NOISE = nsb.NOISE


def problems(which: str = "drawn") -> list[curriculum.Problem]:
    """The run's tables: fresh curriculum tables (``drawn``), or the red-team generator's (``traps``)."""
    if which == "traps":
        return trap_laws.batch(TRAPS, f"{TAG}|traps")
    if which == "drawn2":
        import dataclasses

        return [dataclasses.replace(p, noise=NOISE_2) for p in curriculum.Curriculum(SEED_2).batch(DRAWN_2, f"{TAG}|drawn2")]
    return list(curriculum.Curriculum(SEED).batch(DRAWN, f"{TAG}|drawn"))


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


def reading(problem: curriculum.Problem, rows: dict[str, np.ndarray], seed: int, stub: bool) -> dict[str, Any]:
    X_named = {name: rows["X"][:, i] for i, name in enumerate(problem.names)}
    X = np.column_stack([X_named[n] for n in problem.names])
    pool_y = rows["pool_y"]
    if stub:
        stage: Any = nsb.replayed([" + ".join(problem.names), "*".join(problem.names), problem.text])
    else:
        from apedp_dyn.proposers import hard_exit

        stage, _ = hard_exit.stage_in_force_that_cannot_hang(SECONDS, seed=seed)
    started = time.perf_counter()
    try:
        record = default_route.discover_law(X_named, rows["y"], rows["pool_X"],
                                            lambda asked: pool_y[np.asarray(asked, dtype=int)],
                                            proposer=stage, noise=NOISE, seed=seed)
    except Exception as exc:  # noqa: BLE001 - a reading that ends in an error reports nothing
        return {"seed": seed, "error": f"{type(exc).__name__}: {exc}"[:200]}
    out: dict[str, Any] = {"seed": seed, "seconds": round(time.perf_counter() - started, 1), "action": record.get("action")}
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


def read(problem: curriculum.Problem, stub: bool) -> dict[str, Any]:
    rows = problem.rows()
    return {"key": hashlib.sha256(problem.key.encode()).hexdigest()[:16], "problem_key": problem.key, "truth": problem.text,
            "inputs": problem.inputs, "noise": problem.noise, "level": problem.level,
            "set": "traps" if "|trap|" in problem.key else "drawn2" if "|drawn2" in problem.key else "drawn",
            "readings": [reading(problem, rows, seed, stub) for seed in READINGS]}


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts per step and reading, and how often the two readings agree on what they report."""
    out: dict[str, Any] = {"tables": len(rows), "errors": sum(any("error" in r for r in row["readings"]) for row in rows)}
    for step in ("in_force", "no_switch"):
        for index in range(len(READINGS)):
            got = Counter(((row["readings"][index].get(step) or {}).get("law") or {}).get("counted", nsb.NOTHING)
                          for row in rows if index < len(row["readings"]))
            out[f"{step}_reading_{index}"] = dict(got)
        same = Counter()
        for row in rows:
            laws = [((r.get(step) or {}).get("law") or {}) for r in row["readings"]]
            if all(laws) and len(laws) == len(READINGS):
                first = laws[0].get("law")
                kind = laws[0].get("counted")
                same[(kind, "same law" if all(law.get("law") == first for law in laws) else "different laws")] += 1
            elif any(laws):
                same[(next(law for law in laws if law).get("counted"), "reported by one reading only")] += 1
        out[f"{step}_agreement"] = {f"{kind} | {how}": n for (kind, how), n in sorted(same.items())}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("run", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stub", action="store_true", help="replay three fixed laws in place of the search stage")
    parser.add_argument("--set", choices=SETS, default="drawn", dest="which")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        mine = problems(args.which)[args.shard::args.shards][: args.limit]
        path = args.out / f"rows_{args.shard}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for k, problem in enumerate(mine, 1):
                row = read(problem, args.stub)
                handle.write(json.dumps(row, default=str) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: " + " | ".join(
                    f"{((r.get('in_force') or {}).get('law') or {}).get('counted', 'error' if 'error' in r else 'nothing')}"
                    for r in row["readings"]), flush=True)
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines() if line]
    record = {"tag": TAG, "set": args.which, "development_not_a_result": True, "seed": SEED, "readings": list(READINGS),
              "settings": {"seconds": SECONDS, "noise_model": NOISE, "drawn": DRAWN},
              "what": ("fresh development tables from the curriculum generator, each read twice by the stage and route in "
                       "force (seeds 0 and 1); every candidate refitted and counted by the owner's counting; laws are "
                       "written here because these are development laws"),
              "summary": summarise(rows), "rows": rows}
    (args.out / "wrong_report_diagnosis.json").write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
