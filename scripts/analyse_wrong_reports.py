"""Try the wrong-report ledger's ideas offline on the readings round 1 recorded. Development; decides nothing.

Reads ``wrong_report_diagnosis.json`` (``scripts/run_wrong_report_diagnosis.py``) and computes, for each idea of
``docs/WRONG_REPORTS_LEDGER.md``, what it would have reported on reading 0 of every table: how many laws, how many the
law, wrong, accurate beyond; the share of wrong reports with its 95 % upper bound; how many of the true laws the route
in force reported it keeps; and its kill criterion (fixed in the ledger before the data: it must remove at least 30 %
of the wrong reports and keep at least 90 % of the true laws).

Every rule below uses only what a reading has in production: its candidates, their sizes and errors on the table's
rows, a second reading, and predictions on a range twice as wide made by the laws themselves. The truth is used only
to count, through the outcome each law was given when recorded.

    python scripts/analyse_wrong_reports.py RECORD.json [--out ANALYSIS.json]
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apedp_dyn.conf.discovery_checks import (  # noqa: E402
    DISCOVERY_ACCURACY_R2,
    REPORTED_WRONG_SHARE_BOUND_CONFIDENCE,
    REPORTED_WRONG_SHARE_MAX,
)
from apedp_dyn.discovery_l2 import wider_rows  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402

KEEP_LAWS, REMOVE_WRONG = 0.90, 0.30          #: the ledger's kill criterion, fixed before round 1's data
Law = dict[str, Any]
Step = Callable[[dict[str, Any]], Law | None]


@functools.lru_cache(maxsize=4096)
def _function(text: str, names: tuple[str, ...]) -> Callable[[np.ndarray], np.ndarray]:
    symbols = [sp.Symbol(n) for n in names]
    f = sp.lambdify(symbols, sp.sympify(text, locals=dict(zip(names, symbols, strict=True))), "numpy")
    return lambda X: np.asarray(f(*X.T), dtype=float) * np.ones(len(X))


def _names(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(f"x{i}" for i in range(int(row["inputs"])))


def _wide(row: dict[str, Any], reference: str) -> np.ndarray | None:
    """Rows from the range twice as wide, kept where the reference law is finite: no truth needed."""
    try:
        ranges = [(curriculum.LOW, curriculum.HIGH)] * int(row["inputs"])
        return wider_rows.wide_rows(ranges, _function(reference, _names(row)), seed=7)
    except Exception:  # noqa: BLE001
        return None


def agree_beyond(row: dict[str, Any], a: str, b: str) -> bool:
    """Whether two laws agree, by the accuracy line, on rows from the range twice as wide."""
    X = _wide(row, a)
    if X is None or len(X) < 10:
        return False
    try:
        with np.errstate(all="ignore"):
            r2 = wider_rows.r_squared(_function(a, _names(row))(X), _function(b, _names(row))(X))
    except Exception:  # noqa: BLE001
        return False
    return r2 is not None and r2 >= DISCOVERY_ACCURACY_R2


def skeleton(text: str) -> str:
    """A law's form with every decimal constant replaced by one placeholder."""
    try:
        expr = sp.sympify(text)
        return str(expr.replace(lambda e: e.is_Float, lambda e: sp.Symbol("c")))
    except Exception:  # noqa: BLE001
        return text


def _law(reading: dict[str, Any], step: str) -> Law | None:
    got = reading.get(step) or {}
    return got.get("law") if got.get("reported") and got.get("law") and got["law"].get("law") else None


def in_force(row: dict[str, Any]) -> Law | None:
    return _law(row["readings"][0], "in_force")


def no_switch(row: dict[str, Any]) -> Law | None:
    return _law(row["readings"][0], "no_switch")


def stable(base: Step, by: str) -> Step:
    """Report the base step's law only if the second reading's base step reports one of the same form (``by="form"``)
    or one that agrees with it beyond the range (``by="beyond"``)."""
    def step(row: dict[str, Any]) -> Law | None:
        law = base(row)
        if law is None or len(row["readings"]) < 2:
            return None
        other = base({**row, "readings": row["readings"][1:]})
        if other is None:
            return None
        same = (skeleton(law["law"]) == skeleton(other["law"]) if by == "form"
                else agree_beyond(row, law["law"], other["law"]))
        return law if same else None
    step.__name__ = f"stable_{by}({base.__name__})"
    return step


def identifiable(base: Step, slack: float) -> Step:
    """Withhold when a candidate no larger than the law, fitting the table about as well (its error at most
    ``1 + slack`` times the law's, or below 1e-9), disagrees with it beyond the range."""
    def step(row: dict[str, Any]) -> Law | None:
        law = base(row)
        if law is None:
            return None
        error = law.get("table_error") or 0.0
        for candidate in row["readings"][0].get("candidates", []):
            text = candidate.get("law")
            if not text or candidate.get("size") is None or candidate.get("table_error") is None:
                continue
            if candidate["size"] <= law["size"] and candidate["table_error"] <= max(error * (1 + slack), 1e-9):
                if skeleton(text) != skeleton(law["law"]) and not agree_beyond(row, law["law"], text):
                    return None
        return law
    step.__name__ = f"identifiable({base.__name__}, slack {slack})"
    return step


#: Bits charged per unit of size in a description-length comparison: one symbol of a vocabulary of about 16.
BITS_PER_SIZE = 4.0
#: The smallest relative error counted, so that an exact fit on noise-free rows does not dominate the comparison.
ERROR_FLOOR = 1e-9


def description_bits(candidate: Law, rows: int) -> float:
    """Two-part code length up to a constant shared by every candidate of a table: the residuals and the formula."""
    error = max(float(candidate.get("table_error") or 0.0), ERROR_FLOOR)
    return rows / 2 * float(np.log2(error ** 2)) + BITS_PER_SIZE * float(candidate.get("size") or 0)


def margin(base: Step, bits: float) -> Step:
    """Report only when the law is shorter, by at least ``bits``, than the shortest candidate of another form."""
    def step(row: dict[str, Any]) -> Law | None:
        law = base(row)
        if law is None or law.get("size") is None:
            return None
        rivals = [c for c in row["readings"][0].get("candidates", [])
                  if c.get("law") and c.get("size") is not None and skeleton(c["law"]) != skeleton(law["law"])]
        if not rivals:
            return law
        best = min(description_bits(c, curriculum.ROWS) for c in rivals)
        return law if best - description_bits(law, curriculum.ROWS) >= bits else None
    step.__name__ = f"margin({base.__name__}, {bits} bits)"
    return step


def learnability(rows: Sequence[dict[str, Any]], problems: dict[str, Any]) -> dict[str, int]:
    """Where the search missed the law, could the table have told it apart? (the search-recall ledger's first check)

    For each table whose candidates (both readings) never include the true form, compare the true law's description
    length on the table's rows (its own constants, no fit) with the shortest candidate's. Shorter: the law was
    learnable and the search missed it. Not shorter: the table does not prefer the truth over what was found, so no
    search alone would report it (the "unlearnable phase" of Fajardo-Fontiveros et al., Nat. Commun. 2023). The truth
    is used here, so this measures the method on a benchmark; it says nothing about a real table.
    """
    out = {"tables": 0, "found": 0, "missed_learnable": 0, "missed_not_preferred": 0}
    for row in rows:
        problem = problems.get(row.get("problem_key", ""))
        if problem is None:
            continue
        out["tables"] += 1
        candidates = [c for r in row["readings"] for c in r.get("candidates", []) if c.get("law") and c.get("table_error") is not None]
        if any(c.get("counted") == wider_rows.THE_LAW for c in candidates):
            out["found"] += 1
            continue
        data = problem.rows()
        error = (float(np.sqrt(np.mean((_function(problem.text, _names(row))(data["X"]) - data["y"]) ** 2)))
                 / max(float(np.sqrt(np.mean(data["y"] ** 2))), 1e-300))
        truth = description_bits({"table_error": error, "size": int(sp.count_ops(problem.truth)) + len(problem.truth.atoms(sp.Float))},
                                 curriculum.ROWS)
        best = min((description_bits(c, curriculum.ROWS) for c in candidates), default=float("inf"))
        out["missed_learnable" if truth < best else "missed_not_preferred"] += 1
    return out


LOST = ("a shorter lookalike was chosen", "nothing was reported", "a lookalike no shorter was chosen",
        "the law was chosen, then replaced")


def lost_laws(rows: Sequence[dict[str, Any]], rows_per_table: int = curriculum.ROWS) -> dict[str, Any]:
    """Where the true law was among the first reading's candidates but the route in force did not report it, why.

    The first reading is the one the route reads. A table whose law only the second reading found is counted apart.
    For each lost law, also whether its description is shorter than what the route chose (the ceiling of choosing by
    description length; it says nothing about the checks that come after the choice).
    """
    out: dict[str, Any] = {"tables": 0, "law on the first reading's list": 0, "reported as the law": 0,
                           "law only on the second reading's list": 0, **dict.fromkeys(LOST, 0),
                           "lost law shorter in bits than the choice": 0}
    for row in rows:
        out["tables"] += 1
        first = row["readings"][0]
        laws = [c for c in first.get("candidates", []) if c.get("counted") == wider_rows.THE_LAW and c.get("size") is not None]
        if not laws:
            if len(row["readings"]) > 1 and any(c.get("counted") == wider_rows.THE_LAW for c in row["readings"][1].get("candidates", [])):
                out["law only on the second reading's list"] += 1
            continue
        out["law on the first reading's list"] += 1
        report = first.get("in_force") or {}
        if report.get("reported") and (report.get("law") or {}).get("counted") == wider_rows.THE_LAW:
            out["reported as the law"] += 1
            continue
        chosen = first.get("route_law") or {}
        if chosen.get("size") is None or chosen.get("table_error") is None:
            out["nothing was reported"] += 1
            continue
        if chosen.get("counted") == wider_rows.THE_LAW:
            out["the law was chosen, then replaced"] += 1
        elif min(c["size"] for c in laws) > chosen["size"]:
            out["a shorter lookalike was chosen"] += 1
        else:
            out["a lookalike no shorter was chosen"] += 1
        best = min(description_bits(c, rows_per_table) for c in laws)
        if best < description_bits(chosen, rows_per_table):
            out["lost law shorter in bits than the choice"] += 1
    return out


def with_rivals(rows: Sequence[dict[str, Any]], record: dict[str, Any], arm: str) -> list[dict[str, Any]]:
    """Rows whose first reading also lists another search's candidates (idea 10: rivals only, never reports).

    ``record`` is a run of ``scripts/run_search_recall.py``; its candidates for the same table are appended to the
    first reading's list, which is what identifiability compares the reported law with.
    """
    extra = {r["problem_key"]: r["arms"][arm]["candidates"] for r in record["rows"] if arm in r.get("arms", {})}
    out = []
    for row in rows:
        more = [dict(c, source="rival") for c in extra.get(row.get("problem_key", ""), []) if c.get("law")]
        first = dict(row["readings"][0], candidates=list(row["readings"][0].get("candidates", [])) + more)
        out.append(dict(row, readings=[first, *row["readings"][1:]]))
    return out


def upper_bound(wrong: int, of: int) -> float:
    return 1.0 if of == 0 else float(stats.beta.ppf(REPORTED_WRONG_SHARE_BOUND_CONFIDENCE, wrong + 1, of - wrong)) if wrong < of else 1.0


def tally(rows: Sequence[dict[str, Any]], step: Step, reference: Step = in_force) -> dict[str, Any]:
    kinds = Counter((step(row) or {}).get("counted", "nothing") for row in rows)
    ref = [(reference(row) or {}).get("counted", "nothing") for row in rows]
    got = [(step(row) or {}).get("counted", "nothing") for row in rows]
    reported = sum(n for kind, n in kinds.items() if kind != "nothing")
    wrong, law = kinds[wider_rows.WRONG], kinds[wider_rows.THE_LAW]
    ref_laws = sum(k == wider_rows.THE_LAW for k in ref)
    ref_wrong = sum(k == wider_rows.WRONG for k in ref)
    kept = sum(a == wider_rows.THE_LAW and b == wider_rows.THE_LAW for a, b in zip(ref, got, strict=True))
    removed = sum(a == wider_rows.WRONG and b != wider_rows.WRONG for a, b in zip(ref, got, strict=True))
    out = {"step": step.__name__, "tables": len(rows), "reported": reported, "the_law": law, "wrong": wrong,
           "coverage": round(reported / len(rows), 4) if rows else None, "precision": round(law / reported, 4) if reported else None,
           "accurate_beyond": kinds[wider_rows.ACCURATE_BEYOND], "wrong_share": round(wrong / reported, 4) if reported else None,
           "upper_bound": round(upper_bound(wrong, reported), 4), "laws_kept": f"{kept} of {ref_laws}",
           "wrong_removed": f"{removed} of {ref_wrong}"}
    out["survives_kill_criterion"] = bool(ref_laws and kept >= KEEP_LAWS * ref_laws and ref_wrong and removed >= REMOVE_WRONG * ref_wrong)
    out["meets_the_bar"] = bool(reported and wrong / reported <= REPORTED_WRONG_SHARE_MAX and out["upper_bound"] <= 0.10
                                and ref_laws and kept >= KEEP_LAWS * ref_laws)
    return out


def ideas() -> list[Step]:
    steps: list[Step] = [in_force, no_switch]
    for base in (in_force, no_switch):
        steps += [stable(base, "form"), stable(base, "beyond")]
        steps += [identifiable(base, slack) for slack in (0.0, 0.1, 0.5)]
    steps += [identifiable(stable(no_switch, "beyond"), 0.1)]
    steps += [margin(base, bits) for base in (in_force, no_switch) for bits in (2.0, 10.0, 30.0)]
    return steps


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("record", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--learnability", action="store_true", help="split the search's misses by whether the table prefers the law")
    parser.add_argument("--rivals", type=Path, help="a search-recall record whose candidates join identifiability as rivals (idea 10)")
    parser.add_argument("--rival-arm", default="in force's functions")
    parser.add_argument("--lost", action="store_true", help="why laws on the first reading's list were not reported")
    args = parser.parse_args(argv)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    rows = [row for row in record["rows"] if not any("error" in r for r in row["readings"])]
    if args.lost:
        print(json.dumps(lost_laws(rows), indent=1))
        return 0
    if args.rivals:
        pooled = with_rivals(rows, json.loads(args.rivals.read_text(encoding="utf-8")), args.rival_arm)
        for noise in sorted({row["noise"] for row in rows}):
            alone = [r for r in rows if r["noise"] == noise]
            joined = [r for r in pooled if r["noise"] == noise]
            for slack in (0.1, 0.5):
                for name, which in (("alone", alone), ("with rivals", joined)):
                    print(json.dumps({"noise": noise, "rivals": name, **tally(which, identifiable(in_force, slack))}))
        return 0
    if args.learnability:
        sys.path.insert(0, str(ROOT / "scripts"))
        import run_wrong_report_diagnosis as diagnosis

        problems = {p.key: p for which in diagnosis.SETS for p in diagnosis.problems(which)}
        for noise in sorted({row["noise"] for row in rows}):
            print(json.dumps({"noise": noise, **learnability([r for r in rows if r["noise"] == noise], problems)}))
        return 0
    results = [tally(rows, step) for step in ideas()]
    for noise in sorted({row["noise"] for row in rows}):         # the bar applies at each noise level the product meets
        part = [row for row in rows if row["noise"] == noise]
        results += [{**tally(part, step), "noise": noise} for step in ideas()]
    for result in results:
        print(json.dumps(result))
    if args.out:
        args.out.write_text(json.dumps({"tables": len(rows), "results": results}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
