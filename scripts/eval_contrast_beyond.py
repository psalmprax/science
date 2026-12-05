#!/usr/bin/env python
"""Ideas 12 and 13 of the wrong-reports ledger on recorded readings. Development; decides nothing.

Status: audit-only.

Idea 12 asks for at most two measurements beyond the table (``apedp_dyn/discovery_l2/contrast_beyond.py``). Here the
source that answers is the benchmark: the true law at the asked row plus a fresh draw of the table's noise, or no
reading where the law has no value. The system sees the table, the first reading's candidates and the readings it
asked for, and nothing else. Idea 13 is the same module's ``pinned_beyond``, which asks for nothing.

Each table of a diagnosis record (``scripts/run_wrong_report_diagnosis.py``) is drawn again from its problem's key.
With ``--rivals`` the candidates of a search-recall record (``scripts/run_search_recall.py``) join the first
reading's. A report is counted by the outcome its formula was given when it was recorded (the owner's counting), in
three kinds that sum to the reports, at each noise level, against the route in force.

Idea 12's numbers are not comparable with a static filter's: it spends measurements a fixed table does not have.

    python scripts/eval_contrast_beyond.py benchmarks/wrong_reports/round2.json \\
        --rivals benchmarks/search_recall/s7_run2.json --out idea12_round2.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_wrong_reports as analysis  # noqa: E402

from apedp_dyn.discovery_l2 import contrast_beyond, wider_rows  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

IN_FORCE = "the route in force"
IDENTIFIABLE = "identifiability, slack 0.5"
PINNED = "13: pinned beyond the table"
PINNED_IDENTIFIABLE = "13 on identifiability, slack 0.5"
RIVALS = ", with the other search's candidates"
MODES = (("verify", 1), ("verify", 2), ("choose", 1), ("choose", 2))
KINDS = (wider_rows.THE_LAW, "accurate, not the law", wider_rows.WRONG)

_PROBLEMS: dict[str, curriculum.Problem] = {}


def name_of(mode: str, measurements: int, rivals: bool) -> str:
    return f"12: {mode}, {measurements} measurement{'s' if measurements > 1 else ''}{RIVALS if rivals else ''}"


def problems() -> dict[str, curriculum.Problem]:
    """Every table of the diagnosis runs, by its key (drawn again; nothing is read from a record)."""
    if not _PROBLEMS:
        import run_wrong_report_diagnosis as diagnosis

        _PROBLEMS.update({p.key: p for which in diagnosis.SETS for p in diagnosis.problems(which)})
    return _PROBLEMS


def the_table(problem: curriculum.Problem) -> dict[str, Any]:
    """The table's rows, and what the benchmark's source needs to answer a measurement: the law and the noise's size."""
    rows = problem.rows()
    symbols = [sp.Symbol(n) for n in problem.names]
    law = sp.lambdify(symbols, problem.truth, "numpy")
    # the size the table's own noise was scaled by (``curriculum.Problem.rows``), from the same draw of rows
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"rows|{problem.key}".encode()).digest()[:8], "big"))
    X = rng.uniform(curriculum.LOW, curriculum.HIGH, (curriculum.ROWS + curriculum.POOL + curriculum.TEST_ROWS, problem.inputs))
    if not np.array_equal(X[: curriculum.ROWS], rows["X"]):
        raise RuntimeError("the table could not be drawn again from its key")
    clean = np.asarray(law(*X.T), dtype=float) * np.ones(len(X))
    size = float(np.sqrt(np.mean(clean[: curriculum.ROWS + curriculum.POOL] ** 2)))
    return {"X": rows["X"], "y": rows["y"], "names": list(problem.names), "law": law, "size": size,
            "ranges": [(curriculum.LOW, curriculum.HIGH)] * problem.inputs,
            "seed": int.from_bytes(hashlib.sha256(f"contrast-beyond|pool|{problem.key}".encode()).digest()[:4], "big")}


def source(problem: curriculum.Problem, table: dict[str, Any]) -> Callable[[np.ndarray], float | None]:
    """The benchmark as the thing measured: the law at the asked row with the table's noise; nothing where it has no value."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"contrast-beyond|measure|{problem.key}".encode()).digest()[:8], "big"))
    law = table["law"]

    def measure(row: np.ndarray) -> float | None:
        value = float(wider_rows.real_values(lambda R: law(*R.T), np.asarray(row, dtype=float)[None, :])[0])
        noise = problem.noise * table["size"] * float(rng.standard_normal())   # the n-th reading's noise, wherever it is asked
        return float(value + noise) if np.isfinite(value) else None

    return measure


def judged(payload: tuple[dict[str, Any], list[dict[str, Any]] | None]) -> dict[str, Any]:
    """Every variant's report for one table."""
    row, rivals = payload
    problem = problems()[row["problem_key"]]
    table = the_table(problem)
    incumbent = analysis.in_force(row)
    listed = [c for c in row["readings"][0].get("candidates", []) if c.get("law") and c.get("table_error") is not None]
    out: dict[str, Any] = {"key": row["key"], "noise": row["noise"], "variants": {}}
    out["pinned"] = (None if incumbent is None else
                     contrast_beyond.pinned_beyond(incumbent, table["names"], table["X"], table["y"], table["ranges"], seed=table["seed"]))
    pools = [(False, listed)] + ([(True, listed + [c for c in rivals if c.get("law") and c.get("table_error") is not None])]
                                 if rivals is not None else [])
    for with_rivals, candidates in pools:
        for mode, measurements in MODES:
            outcome = contrast_beyond.decide(candidates, table["names"], table["X"], table["y"], table["ranges"],
                                             source(problem, table), incumbent=incumbent, mode=mode,
                                             measurements=measurements, seed=table["seed"])
            out["variants"][name_of(mode, measurements, with_rivals)] = {
                "report": None if outcome.report is None else dict(outcome.report), **outcome.as_dict()}
    return out


def kind_of(law: dict[str, Any] | None) -> str | None:
    """One of the three kinds a report is counted as; ``None`` for no report."""
    if law is None:
        return None
    counted = law.get("counted")
    if counted in (wider_rows.THE_LAW, wider_rows.WRONG):
        return str(counted)
    if counted in (wider_rows.ACCURATE_BEYOND, wider_rows.NOT_TESTABLE_BEYOND):
        return KINDS[1]
    raise ValueError(f"a report that was not scored when recorded: {counted!r}")


def tally(reports: Sequence[dict[str, Any] | None], reference: Sequence[dict[str, Any] | None],
          asked: Sequence[Sequence[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """Reports by kind, the wrong share with its upper bound, and what became of the reference's true and wrong reports."""
    kinds = [kind_of(r) for r in reports]
    ref = [kind_of(r) for r in reference]
    counts = Counter(k for k in kinds if k is not None)
    reported = sum(counts.values())
    wrong = counts[wider_rows.WRONG]
    ref_laws = sum(k == wider_rows.THE_LAW for k in ref)
    ref_wrong = sum(k == wider_rows.WRONG for k in ref)
    out: dict[str, Any] = {
        "tables": len(reports), "reports": reported, **{k: counts[k] for k in KINDS},
        "wrong_share": round(wrong / reported, 4) if reported else None,
        "wrong_share_upper_bound": round(analysis.upper_bound(wrong, reported), 4) if reported else None,
        "laws_kept": [sum(a == wider_rows.THE_LAW and b == wider_rows.THE_LAW for a, b in zip(ref, kinds, strict=True)), ref_laws],
        "wrong_left": [sum(a == wider_rows.WRONG and b == wider_rows.WRONG for a, b in zip(ref, kinds, strict=True)), ref_wrong],
        "laws_gained": sum(a != wider_rows.THE_LAW and b == wider_rows.THE_LAW for a, b in zip(ref, kinds, strict=True))}
    if asked is not None:
        readings = [a for table in asked for a in table]
        out["measurements"] = len(readings)
        out["measurements_per_table"] = round(len(readings) / len(asked), 3) if asked else None
        out["no_reading"] = sum(a["reading"] is None for a in readings)
        out["why"] = dict(Counter(a["why"] for a in readings))
    return out


def summary(rows: Sequence[dict[str, Any]], pooled: Sequence[dict[str, Any]] | None,
            results: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Every variant's tally on one set of tables."""
    reference = [analysis.in_force(row) for row in rows]
    identifiable = analysis.identifiable(analysis.in_force, 0.5)
    pinned = [law if result["pinned"] else None for law, result in zip(reference, results, strict=True)]
    out = {IN_FORCE: tally(reference, reference), IDENTIFIABLE: tally([identifiable(row) for row in rows], reference),
           PINNED: tally(pinned, reference),
           PINNED_IDENTIFIABLE: tally([law if kept is not None else None
                                       for law, kept in zip(pinned, (identifiable(row) for row in rows), strict=True)], reference)}
    if pooled is not None:
        with_rivals = [identifiable(row) for row in pooled]
        out[IDENTIFIABLE + RIVALS] = tally(with_rivals, reference)
        out[PINNED_IDENTIFIABLE + RIVALS] = tally([law if kept is not None else None
                                                   for law, kept in zip(pinned, with_rivals, strict=True)], reference)
    for name in results[0]["variants"] if results else ():
        variants = [result["variants"][name] for result in results]
        out[name] = tally([v["report"] for v in variants], reference, [v["asked"] for v in variants])
        out[name]["verdicts"] = dict(Counter(v["verdict"] for v in variants))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("record", type=Path)
    parser.add_argument("--rivals", type=Path, help="a search-recall record whose candidates join the first reading's")
    parser.add_argument("--rival-arm", default="in force's functions")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--limit", type=int, help="only the first tables (to try the script)")
    args = parser.parse_args(argv)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    rows = [row for row in record["rows"] if not any("error" in r for r in row["readings"])][: args.limit]
    extra: dict[str, list[dict[str, Any]]] | None = None
    pooled = None
    if args.rivals:
        rivals = json.loads(args.rivals.read_text(encoding="utf-8"))
        extra = {r["problem_key"]: r["arms"][args.rival_arm]["candidates"] for r in rivals["rows"] if args.rival_arm in r.get("arms", {})}
        pooled = analysis.with_rivals(rows, rivals, args.rival_arm)
    payloads = [(row, None if extra is None else extra.get(row["problem_key"], [])) for row in rows]
    if args.jobs > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as workers:
            results = list(workers.map(judged, payloads, chunksize=4))
    else:
        results = [judged(payload) for payload in payloads]
    out: dict[str, Any] = {"record": args.record.name, "rivals": args.rivals.name if args.rivals else None,
                           "development_not_a_result": True, "tables": len(rows), "by_noise": {}}
    for noise in sorted({row["noise"] for row in rows}):
        part = [i for i, row in enumerate(rows) if row["noise"] == noise]
        tallies = summary([rows[i] for i in part], None if pooled is None else [pooled[i] for i in part], [results[i] for i in part])
        out["by_noise"][str(noise)] = tallies
        print(f"\nnoise {noise}: {len(part)} tables")
        print(f"{'':62s} reports = law + accurate + wrong   wrong share (95 % bound)   laws kept   wrong left   gained   asked")
        for name, t in tallies.items():
            share = "" if t["wrong_share"] is None else f"{100 * t['wrong_share']:5.1f} % ({100 * t['wrong_share_upper_bound']:4.1f} %)"
            print(f"{name:62s} {t['reports']:4d} = {t[KINDS[0]]:3d} + {t[KINDS[1]]:3d} + {t[KINDS[2]]:3d}        {share:18s}"
                  f"       {t['laws_kept'][0]:3d}/{t['laws_kept'][1]:<3d}    {t['wrong_left'][0]:3d}/{t['wrong_left'][1]:<3d}"
                  f"   {t['laws_gained']:4d}   {t.get('measurements_per_table', '')}")
    out["rows"] = [{"key": r["key"], "noise": r["noise"], "pinned": r["pinned"],
                    "variants": {name: {"verdict": v["verdict"], "kind": kind_of(v["report"]), "contenders": v["contenders"],
                                        "pinned": v["pinned"], "confirmed": v["confirmed"], "asked": v["asked"]}
                                 for name, v in r["variants"].items()}} for r in results]
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
