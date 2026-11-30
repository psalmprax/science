#!/usr/bin/env python3
"""The blind test of PREREG-NO-SWITCH-2026-11: the route in force's last step against the same without its switch.

Status: audit-only

**Freezing.** ``preregistration/DIGEST-NO-SWITCH.json`` pins the files in ``FROZEN`` (the plan, this runner, the step
under test, the final run's workflow and what draws and counts the tables), and
``preregistration/DIGEST-NO-SWITCH-LAWS.json`` pins the reviewer's laws once they are received. ``final`` refuses to
run unless both exist and every file is the one pinned; its seed is taken from the frozen plan's digest.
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
    python scripts/run_no_switch_blind.py freeze      # writes DIGEST-NO-SWITCH.json; once, when the plan is frozen
"""
from __future__ import annotations

import argparse
import functools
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
PLAN_FILE = "preregistration/PREREG-NO-SWITCH-2026-11.md"
LAWS_FILE = "preregistration/no_switch_reviewer_laws.json"
REVIEWER_LAWS = ROOT / LAWS_FILE
DIGEST = ROOT / "preregistration" / "DIGEST-NO-SWITCH.json"
LAWS_DIGEST = ROOT / "preregistration" / "DIGEST-NO-SWITCH-LAWS.json"
#: What the plan's freezing pins (section 7): the plan, this runner, the step under test, the final run's workflow, and
#: what draws the tables and counts the reports. The route in force's own files are pinned by their own plans; every
#: repository file a shard loads is recorded with the result.
FROZEN = (
    PLAN_FILE, "scripts/run_no_switch_blind.py", "apedp_dyn/discovery_l2/no_switch_route.py",
    ".github/workflows/no-switch-final.yml", "apedp_dyn/recursion/curriculum.py", "apedp_dyn/discovery_l2/wider_rows.py",
    "apedp_dyn/discovery_l2/report_share.py", "scripts/study_family_stream.py",
)
#: The reviewer's laws, as the plan's section 3 allows them: how many, and how many inputs each.
REVIEWER_LAW_COUNT, REVIEWER_INPUTS = (20, 60), (1, 4)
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


def frozen_digests() -> dict[str, str]:
    return {rel: _digest(ROOT / rel) for rel in FROZEN}


def check_frozen() -> dict[str, str]:
    """The pinned digests, once every frozen file and the reviewer's laws are checked against them; else the run stops."""
    if not DIGEST.exists():
        raise SystemExit(f"the plan is not frozen: {DIGEST.name} is missing")
    recorded = json.loads(DIGEST.read_text(encoding="utf-8"))["sha256"]
    now = frozen_digests()
    changed = sorted(rel for rel in FROZEN if recorded.get(rel) != now[rel])
    if changed or set(recorded) != set(FROZEN):
        raise SystemExit(f"frozen files differ from {DIGEST.name}: {changed or sorted(set(recorded) ^ set(FROZEN))}")
    if not LAWS_DIGEST.exists() or not REVIEWER_LAWS.exists():
        raise SystemExit(f"the reviewer's laws are not pinned: {LAWS_DIGEST.name} or {LAWS_FILE} is missing")
    if json.loads(LAWS_DIGEST.read_text(encoding="utf-8"))["sha256"] != {LAWS_FILE: _digest(REVIEWER_LAWS)}:
        raise SystemExit("the reviewer's laws are not the ones pinned")
    return {**recorded, LAWS_FILE: _digest(REVIEWER_LAWS)}


def seed_for(mode: str) -> int:
    if mode == "rehearsal":
        return REHEARSAL_SEED
    return int(check_frozen()[PLAN_FILE][:15], 16)


def reviewer_laws() -> list[dict[str, Any]]:
    """The reviewer's laws, checked against what the plan allows; a file that breaks it stops the run before it starts."""
    laws: list[dict[str, Any]] = list(json.loads(REVIEWER_LAWS.read_text(encoding="utf-8"))["laws"])
    low, high = REVIEWER_LAW_COUNT
    if not low <= len(laws) <= high:
        raise SystemExit(f"the reviewer sent {len(laws)} laws; the plan allows {low} to {high}")
    import sympy as sp

    for law in laws:
        inputs = int(law["inputs"])
        names = {f"x{i}" for i in range(inputs)}
        if not REVIEWER_INPUTS[0] <= inputs <= REVIEWER_INPUTS[1]:
            raise SystemExit(f"a law of {inputs} inputs: the plan allows {REVIEWER_INPUTS[0]} to {REVIEWER_INPUTS[1]}")
        used = {str(s) for s in sp.sympify(str(law["text"]), locals={n: sp.Symbol(n) for n in names}).free_symbols}
        if not used <= names:
            raise SystemExit(f"a law uses {sorted(used - names)}; its inputs are named {sorted(names)}")
    return laws


@functools.lru_cache(maxsize=1)
def rehearsed_laws() -> frozenset[str]:
    """The laws the rehearsal drew. A drawn law that is one of them is marked, deciding nothing (the cold review's ask)."""
    return frozenset(p.text for p in curriculum.Curriculum(REHEARSAL_SEED).batch(DRAWN, f"{TAG}|rehearsal"))


def problems(mode: str) -> list[curriculum.Problem]:
    """Every table of the run, in an order that does not depend on the shard."""
    seed = seed_for(mode)
    drawn = curriculum.Curriculum(seed).batch(DRAWN, f"{TAG}|{mode}")
    out = list(drawn)
    if mode == "final":
        for index, law in enumerate(reviewer_laws()):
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
    if row["arm"] == "drawn" and "|rehearsal" not in problem.key:
        row["in_rehearsal"] = problem.text in rehearsed_laws()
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
            outcomes[step] = UNSCORED
    row.update({"outcomes": outcomes, "switched": bool((in_force.get("vouching") or {}).get("switched")) and bool(laws["in_force"])})
    return row


def lower_bound(wrong: int, of: int) -> float:
    """The lower confidence bound on a share, at the confidence the bound on the share of wrong reports is held to."""
    return 0.0 if wrong == 0 else float(stats.beta.ppf(1.0 - REPORTED_WRONG_SHARE_BOUND_CONFIDENCE, wrong, of - wrong + 1))


UNSCORED = "reported, could not be scored"
ADOPT = "adopt: propose to the owner that the route stop switching"


def verdict(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The plan's section 5, computed: what the reports made by switching were, and whether that proposes the change.

    ``S`` counts every report the step in force made by switching, whatever it was counted as: a report that could
    not be scored, or could not be tried beyond its table, is in ``S`` and is not wrong, which can only make adopting
    harder. Each is counted apart here. Reports accurate beyond the table are reported and do not block adopting.
    """
    switched = [r["outcomes"]["in_force"] for r in rows if r.get("switched")]
    count = Counter(switched)
    total, wrong, law = len(switched), count[wider_rows.WRONG], count[wider_rows.THE_LAW]
    bound = lower_bound(wrong, total) if total else 0.0
    enough, more_wrong, worse = total >= MIN_SWITCHED, wrong >= WRONG_PER_LAW * law, bound > REPORTED_WRONG_SHARE_MAX
    proposal = (ADOPT if enough and more_wrong and worse
                else "too few reports made by switching to decide" if not enough else "not adopt")
    return {"switched_reports": total, "wrong": wrong, "the_law": law, "accurate_beyond": count[wider_rows.ACCURATE_BEYOND],
            "not_testable_beyond": count[wider_rows.NOT_TESTABLE_BEYOND], "could_not_be_scored": count[UNSCORED],
            "lower_bound_on_the_wrong_share": round(bound, 4), "limit": REPORTED_WRONG_SHARE_MAX,
            "enough": enough, "wrong_at_least_twice_the_laws": more_wrong, "wrong_share_above_the_limit": worse,
            "proposal": proposal}


def decision(by_arm: dict[str, Any]) -> str:
    """The pooled rule, and the drawn arm's own ``W >= 2 L`` (the cold review's guard: the reviewer's laws, chosen to
    trap the switch, cannot make the proposal alone)."""
    pooled = str(by_arm["all"]["verdict"]["proposal"])
    drawn = by_arm.get("drawn", {}).get("verdict")
    if pooled == ADOPT and drawn is not None and not drawn["wrong_at_least_twice_the_laws"]:
        return "not adopt: on the drawn arm alone the reports made by switching are not twice as often wrong as the law"
    return pooled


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
    out["drawn_laws_also_in_the_rehearsal"] = sum(bool(r.get("in_rehearsal")) for r in rows)
    out["decision"] = decision(out["by_arm"])
    return out


def loaded_digests() -> dict[str, str]:
    """SHA-256 of every repository file this process loaded, to record what the shard ran."""
    out = {}
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        path = Path(name).resolve() if name else None
        if path is not None and path.suffix == ".py" and path.is_file() and ROOT in path.parents:
            out[str(path.relative_to(ROOT))] = _digest(path)
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("command", choices=("run", "collect", "count", "freeze"))
    parser.add_argument("--mode", choices=("rehearsal", "final"), default="rehearsal")
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stub", action="store_true", help="no search: a stand-in stage, to try the script")
    args = parser.parse_args(argv)
    if args.command == "freeze":
        if DIGEST.exists():
            raise SystemExit(f"{DIGEST.name} exists: the plan is frozen once")
        DIGEST.write_text(json.dumps({"preregistration": TAG, "sha256": frozen_digests()}, indent=1) + "\n", encoding="utf-8")
        print(DIGEST.read_text(encoding="utf-8"))
        return 0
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
        (args.out / f"loaded_{args.shard}.json").write_text(json.dumps(loaded_digests(), indent=1) + "\n", encoding="utf-8")
        return 0
    rows = [json.loads(line) for path in sorted(args.out.glob("rows_*.jsonl")) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.out.glob("loaded_*.json"))]
    pinned = check_frozen() if args.mode == "final" else None
    record = {"tag": TAG, "mode": args.mode, "rehearsal_decides_nothing": args.mode == "rehearsal",
              "pinned": pinned, "loaded": loaded[0] if loaded else None,
              "every_shard_loaded_the_same_files": all(each == loaded[0] for each in loaded) if loaded else None,
              "settings": {"seconds": SECONDS, "drawn": DRAWN, "reviewer_noises": list(REVIEWER_NOISES), "noise_model": NOISE,
                           "min_switched": MIN_SWITCHED, "wrong_per_law": WRONG_PER_LAW},
              "summary": summarise(rows), "rows": rows}
    (args.out / f"no_switch_{args.mode}.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
