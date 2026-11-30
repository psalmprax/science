#!/usr/bin/env python3
"""The blind test of PREREG-NO-SWITCH-2026-11: the route in force's last step against the same without its switch.

Status: audit-only

**Drafted, not frozen.** ``final`` refuses to run until the plan's digest and the reviewer's laws' digest are pinned
below (``PLAN_SHA256``, ``REVIEWER_LAWS_SHA256``), which happens when the plan is frozen after its review.
``rehearsal`` runs on development laws drawn with another seed and decides nothing.

**Tables.** Two arms (``preregistration/PREREG-NO-SWITCH-2026-11.md``, section 3):

* ``drawn``: ``DRAWN`` laws from the curriculum generator, with a seed taken from the frozen plan's digest, so that
  no one has seen them before the run; the generator's own noise levels;
* ``reviewer``: the laws the outside reviewer writes after the plan is frozen
  (``preregistration/no_switch_reviewer_laws.json``, checked against its pinned digest), each at 1 % and 5 % noise.

**Each table** is searched once by the product's stage in force at ``SECONDS`` a search; the frozen path reads it
once; the route in force's last step (``vouched_route_v2.checked``) and the same without its switch
(``no_switch_route.checked``) are applied to that one record. Each report is counted as the owner decided on 29
November 2026 (``discovery_l2/wider_rows.py``). No law is written to the record.

    python scripts/run_no_switch_blind.py run --mode rehearsal --out DIR --shard 0 --shards 12
    python scripts/run_no_switch_blind.py collect --mode rehearsal --out DIR
    python scripts/run_no_switch_blind.py run --mode rehearsal --out DIR --stub --limit 3     # no PySR: the script's own trial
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
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import study_family_stream as study  # noqa: E402 - after the path is set

from apedp_dyn.conf.discovery_checks import (  # noqa: E402
    REPORTED_WRONG_SHARE_BOUND_CONFIDENCE,
    REPORTED_WRONG_SHARE_MAX,
)
from apedp_dyn.discovery_l2 import (  # noqa: E402
    default_route,
    no_switch_route,
    report_share,
    vouched_route_v2,
    wider_rows,
)
from apedp_dyn.ode.extended_route import replayed  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

TAG = "PREREG-NO-SWITCH-2026-11"
PLAN = ROOT / "preregistration" / "PREREG-NO-SWITCH-2026-11.md"
REVIEWER_LAWS = ROOT / "preregistration" / "no_switch_reviewer_laws.json"
PLAN_SHA256: str | None = None              #: pinned when the plan is frozen; ``final`` refuses to run without it
REVIEWER_LAWS_SHA256: str | None = None     #: pinned when the reviewer's laws are received, before the run
DRAWN = 240
REVIEWER_NOISES = (0.01, 0.05)
SECONDS = 30.0
NOISE = "absolute"
REHEARSAL_SEED = 20261130
#: The plan's decision rule (section 5): at least this many reports made by switching, and wrong ones at least this
#: many times the laws among them.
MIN_SWITCHED, WRONG_PER_LAW = 10, 2
STEPS = ("in_force", "no_switch")
NOTHING = "nothing"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_for(mode: str) -> int:
    if mode == "rehearsal":
        return REHEARSAL_SEED
    if PLAN_SHA256 is None or REVIEWER_LAWS_SHA256 is None:
        raise SystemExit("the plan is not frozen: PLAN_SHA256 and REVIEWER_LAWS_SHA256 are not pinned")
    if _digest(PLAN) != PLAN_SHA256:
        raise SystemExit("the plan has changed since it was frozen")
    if _digest(REVIEWER_LAWS) != REVIEWER_LAWS_SHA256:
        raise SystemExit("the reviewer's laws are not the ones pinned")
    return int(PLAN_SHA256[:15], 16)


def problems(mode: str) -> list[curriculum.Problem]:
    """Every table of the run, in an order that does not depend on the shard."""
    seed = seed_for(mode)
    drawn = curriculum.Curriculum(seed).batch(DRAWN, f"{TAG}|{mode}")
    out = list(drawn)
    if mode == "final":
        laws = json.loads(REVIEWER_LAWS.read_text(encoding="utf-8"))["laws"]
        for index, law in enumerate(laws):
            for noise in REVIEWER_NOISES:
                out.append(curriculum.Problem(f"{TAG}|reviewer|{index}|{noise}", str(law["text"]), int(law["inputs"]), -1, noise))
    return out


def arm_of(problem: curriculum.Problem) -> str:
    return "reviewer" if "|reviewer|" in problem.key else "drawn"


def counted(law: str | None, problem: curriculum.Problem, rows: dict[str, np.ndarray]) -> str:
    if not law:
        return NOTHING
    scored = study.score(law, problem.truth, problem.names, rows["test_X"], rows["test_clean"])
    beyond = None
    if scored["accurate"] and not scored["recovered"]:
        symbols = problem.names

        def law_of(text: str) -> Any:
            import sympy as sp

            names = [sp.Symbol(n) for n in symbols]
            function = sp.lambdify(names, sp.sympify(text, locals=dict(zip(symbols, names, strict=True))), "numpy")
            return lambda X: function(*X.T)

        try:
            ranges = [(curriculum.LOW, curriculum.HIGH)] * problem.inputs
            key = int.from_bytes(hashlib.sha256(f"wider|{problem.key}".encode()).digest()[:4], "big")
            beyond = wider_rows.beyond(law_of(law), law_of(problem.text), ranges, seed=key)
        except Exception:  # noqa: BLE001 - a law that cannot be tried beyond its table is not testable there
            beyond = None
    return wider_rows.counted_as(the_law=scored["recovered"], accurate=scored["accurate"], wider=beyond)


def read(problem: curriculum.Problem, stub: bool) -> dict[str, Any]:
    rows = problem.rows()
    X = {name: rows["X"][:, i] for i, name in enumerate(problem.names)}
    pool_y = rows["pool_y"]
    row: dict[str, Any] = {"key": hashlib.sha256(problem.key.encode()).hexdigest()[:16], "arm": arm_of(problem),
                           "inputs": problem.inputs, "noise": problem.noise}
    if stub:
        stage: Any = replayed([" + ".join(problem.names), "*".join(problem.names), problem.text])
    else:
        from apedp_dyn.proposers import hard_exit

        stage, _ = hard_exit.stage_in_force_that_cannot_hang(SECONDS, seed=0)
    started = time.perf_counter()
    try:
        record = default_route.discover_law(X, rows["y"], rows["pool_X"], lambda asked: pool_y[np.asarray(asked, dtype=int)],
                                            proposer=stage, noise=NOISE, seed=0)
    except Exception as exc:  # noqa: BLE001 - a reading that ends in an error reports nothing, under both last steps
        row.update({"error": f"{type(exc).__name__}: {exc}"[:200], "outcomes": dict.fromkeys(STEPS, NOTHING), "switched": False})
        return row
    row["seconds"] = round(time.perf_counter() - started, 1)
    in_force = vouched_route_v2.checked(record, X, rows["y"], rows["pool_X"])
    mine = no_switch_route.checked(record, X, rows["y"], rows["pool_X"])
    laws = {"in_force": in_force["law"] if in_force.get("reported") else None, "no_switch": mine["law"] if mine.get("reported") else None}
    outcomes: dict[str, str] = {}
    for step, law in laws.items():
        try:
            outcomes[step] = counted(str(law) if law else None, problem, rows)
        except Exception:  # noqa: BLE001 - a report that cannot be scored is counted under its own name
            outcomes[step] = "reported, could not be scored"
    row.update({"outcomes": outcomes, "switched": bool((in_force.get("vouching") or {}).get("switched")) and bool(laws["in_force"])})
    return row


def lower_bound(wrong: int, of: int) -> float:
    """The lower confidence bound on a share, at the confidence the bound on the share of wrong reports is held to."""
    return 0.0 if wrong == 0 else float(stats.beta.ppf(1.0 - REPORTED_WRONG_SHARE_BOUND_CONFIDENCE, wrong, of - wrong + 1))


def verdict(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The plan's section 5, computed: what the reports made by switching were, and whether that proposes the change."""
    switched = [r["outcomes"]["in_force"] for r in rows if r.get("switched")]
    count = Counter(switched)
    total, wrong, law = len(switched), count[wider_rows.WRONG], count[wider_rows.THE_LAW]
    bound = lower_bound(wrong, total) if total else 0.0
    enough, more_wrong, worse = total >= MIN_SWITCHED, wrong >= WRONG_PER_LAW * law, bound > REPORTED_WRONG_SHARE_MAX
    proposal = ("adopt: propose to the owner that the route stop switching" if enough and more_wrong and worse
                else "too few reports made by switching to decide" if not enough else "not adopt")
    return {"switched_reports": total, "wrong": wrong, "the_law": law, "accurate_beyond": count[wider_rows.ACCURATE_BEYOND],
            "lower_bound_on_the_wrong_share": round(bound, 4), "limit": REPORTED_WRONG_SHARE_MAX,
            "enough": enough, "wrong_at_least_twice_the_laws": more_wrong, "wrong_share_above_the_limit": worse,
            "proposal": proposal}


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    kinds = (wider_rows.THE_LAW, wider_rows.WRONG, wider_rows.ACCURATE_BEYOND, wider_rows.NOT_TESTABLE_BEYOND)
    out: dict[str, Any] = {"tables": len(rows), "errors": sum("error" in r for r in rows), "by_arm": {}}
    for arm in ("all", "drawn", "reviewer"):
        sel = [r for r in rows if arm == "all" or r["arm"] == arm]
        if not sel:
            continue
        entry: dict[str, Any] = {"tables": len(sel)}
        for step in STEPS:
            reported = [r["outcomes"][step] for r in sel if r["outcomes"][step] != NOTHING]
            share = report_share.verdict(sum(k == wider_rows.WRONG for k in reported), len(reported)) if reported else None
            entry[step] = {"reported": len(reported), **{kind: reported.count(kind) for kind in kinds}, "share_of_wrong": share}
        entry["verdict"] = verdict(sel)
        out["by_arm"][arm] = entry
    out["decision"] = out["by_arm"]["all"]["verdict"]["proposal"]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("command", choices=("run", "collect", "count"))
    parser.add_argument("--mode", choices=("rehearsal", "final"), required=True)
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stub", action="store_true", help="no search: a stand-in stage, to try the script")
    args = parser.parse_args(argv)
    every = problems(args.mode)
    if args.command == "count":
        print(json.dumps(dict(Counter(arm_of(p) for p in every))))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        mine = every[args.shard::args.shards][: args.limit or None]
        with (args.out / f"rows_{args.shard}.jsonl").open("w", encoding="utf-8") as handle:
            for k, problem in enumerate(mine, 1):
                row = read(problem, args.stub)
                handle.write(json.dumps(row, sort_keys=True) + "\n")
                handle.flush()
                print(f"{k} of {len(mine)}: {row['arm']} {row['outcomes']}", flush=True)
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    record = {"tag": TAG, "mode": args.mode, "rehearsal_decides_nothing": args.mode == "rehearsal",
              "plan_sha256": PLAN_SHA256, "reviewer_laws_sha256": REVIEWER_LAWS_SHA256,
              "settings": {"seconds": SECONDS, "drawn": DRAWN, "reviewer_noises": list(REVIEWER_NOISES), "noise_model": NOISE,
                           "min_switched": MIN_SWITCHED, "wrong_per_law": WRONG_PER_LAW},
              "summary": summarise(rows), "rows": rows}
    (args.out / f"no_switch_{args.mode}.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
