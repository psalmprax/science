#!/usr/bin/env python3
"""Evaluate adversarial rival synthesis and identifiability certification on recorded wrong-report benches.

Status: audit-only

Development research harness for ``docs/WRONG_REPORTS_LEDGER.md``. Never modifies what is in force.
Scores the three-bucket breakdown (``the law``, ``accurate beyond``, ``wrong``) and ablation across
pillars on ``round1.json``, ``traps1.json``, and ``round2.json``, plus optional S5 rival records.

    python scripts/eval_adversarial_identifiability.py benchmarks/wrong_reports/traps1.json
    python scripts/eval_adversarial_identifiability.py benchmarks/wrong_reports/round2.json \
        --rivals benchmarks/search_recall/s7_run2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyse_wrong_reports as awr  # noqa: E402
import run_wrong_report_diagnosis as diagnosis  # noqa: E402

from apedp_dyn.conf.discovery_checks import REPORTED_WRONG_SHARE_MAX  # noqa: E402
from apedp_dyn.discovery_l2 import adversarial_identifiability as ai  # noqa: E402
from apedp_dyn.discovery_l2 import report_share, wider_rows  # noqa: E402
from apedp_dyn.recursion import curriculum  # noqa: E402


def _problem_map() -> dict[str, curriculum.Problem]:
    return {p.key: p for which in diagnosis.SETS for p in diagnosis.problems(which)}


def _build_step(
    name: str,
    cfg: ai.CertifierConfig,
    problems: dict[str, curriculum.Problem],
    *,
    base_name: str = "in_force",
    witness_log: list[dict[str, Any]] | None = None,
) -> tuple[str, Any]:
    base_fn = awr.in_force if base_name == "in_force" else awr.no_switch

    def step(row: dict[str, Any]) -> dict[str, Any] | None:
        law = base_fn(row)
        if law is None:
            return None
        prob = problems.get(row.get("problem_key", ""))
        if prob is None:
            return law
        data = prob.rows()
        ranges = [(curriculum.LOW, curriculum.HIGH)] * int(row["inputs"])
        candidates = row["readings"][0].get("candidates", [])
        cert = ai.certify_identifiability(
            law["law"],
            prob.names,
            data["X"],
            data["y"],
            candidates=candidates,
            ranges=ranges,
            config=cfg,
            law_size_override=law.get("size"),
            table_error_override=law.get("table_error"),
        )
        if not cert.certified and witness_log is not None:
            witness_log.append(
                {
                    "key": row.get("key"),
                    "noise": row.get("noise"),
                    "counted": law.get("counted"),
                    "law": law["law"],
                    "truth": row.get("truth"),
                    "witness": None if cert.witness is None else cert.witness.as_dict(),
                }
            )
        return law if cert.certified else None

    step.__name__ = name
    return name, step


def tally_three_buckets(
    rows: Sequence[dict[str, Any]],
    step: Any,
    reference: Any = awr.in_force,
) -> dict[str, Any]:
    """Three-bucket summary required by docs/WRONG_REPORTS_LEDGER.md."""
    ref_counts = [(reference(row) or {}).get("counted", "nothing") for row in rows]
    got_counts = [(step(row) or {}).get("counted", "nothing") for row in rows]
    kinds = Counter(got_counts)
    reported = sum(n for kind, n in kinds.items() if kind != "nothing")
    the_law = kinds[wider_rows.THE_LAW]
    accurate_beyond = kinds[wider_rows.ACCURATE_BEYOND] + kinds[wider_rows.NOT_TESTABLE_BEYOND]
    wrong = kinds[wider_rows.WRONG]
    ref_laws = sum(k == wider_rows.THE_LAW for k in ref_counts)
    ref_wrong = sum(k == wider_rows.WRONG for k in ref_counts)
    kept = sum(a == wider_rows.THE_LAW and b == wider_rows.THE_LAW for a, b in zip(ref_counts, got_counts, strict=True))
    removed = sum(a == wider_rows.WRONG and b != wider_rows.WRONG for a, b in zip(ref_counts, got_counts, strict=True))
    share = report_share.verdict(wrong, reported)
    upper = share["upper_bound"]
    return {
        "step": step.__name__,
        "tables": len(rows),
        "reported": reported,
        "the_law": the_law,
        "accurate_beyond": accurate_beyond,
        "wrong": wrong,
        "wrong_share": None if share["share"] is None else round(float(share["share"]), 4),
        "upper_bound": None if upper is None else round(float(upper), 4),
        "coverage": round(reported / len(rows), 4) if rows else None,
        "precision": round(the_law / reported, 4) if reported else None,
        "laws_kept": f"{kept}/{ref_laws}",
        "laws_kept_pct": round(kept / ref_laws, 4) if ref_laws else None,
        "wrong_removed": f"{removed}/{ref_wrong}",
        "survives_kill_criterion": bool(
            ref_laws and kept >= awr.KEEP_LAWS * ref_laws and (ref_wrong == 0 or removed >= awr.REMOVE_WRONG * ref_wrong)
        ),
        "meets_the_bar": bool(
            reported
            and wrong / reported <= REPORTED_WRONG_SHARE_MAX
            and upper is not None
            and upper <= 0.10
            and ref_laws
            and kept >= awr.KEEP_LAWS * ref_laws
        ),
    }


def default_variants() -> list[tuple[str, ai.CertifierConfig]]:
    return [
        (
            "pillar1_pool_simplify",
            ai.CertifierConfig(enable_pool=True, enable_perturbation=False, enable_synthesis=False),
        ),
        (
            "pillar1_2_perturbation",
            ai.CertifierConfig(enable_pool=True, enable_perturbation=True, enable_synthesis=False),
        ),
        (
            "full_fair_paired",
            ai.CertifierConfig(
                enable_pool=True, enable_perturbation=True, enable_synthesis=True,
                use_paired_test=True, vocabulary=ai.FAIR_VOCABULARY,
            ),
        ),
        (
            "full_fair_s010_unpaired",
            ai.CertifierConfig(
                enable_pool=True, enable_perturbation=True, enable_synthesis=True,
                use_paired_test=False, synthesis_slack=0.10, vocabulary=ai.FAIR_VOCABULARY,
            ),
        ),
        (
            "full_extended_paired",
            ai.CertifierConfig(
                enable_pool=True, enable_perturbation=True, enable_synthesis=True,
                use_paired_test=True, vocabulary=ai.EXTENDED_VOCABULARY,
            ),
        ),
    ]


def evaluate_record(
    record_path: Path,
    *,
    rivals_path: Path | None = None,
    rival_arm: str = "in force's functions",
    variants: Sequence[tuple[str, ai.CertifierConfig]] | None = None,
) -> dict[str, Any]:
    record = json.loads(record_path.read_text(encoding="utf-8"))
    rows = [row for row in record["rows"] if not any("error" in r for r in row["readings"])]
    if rivals_path is not None:
        rivals_record = json.loads(rivals_path.read_text(encoding="utf-8"))
        rows = awr.with_rivals(rows, rivals_record, rival_arm)
    problems = _problem_map()

    out: dict[str, Any] = {
        "record": str(record_path),
        "rivals": str(rivals_path) if rivals_path else None,
        "tables": len(rows),
        "results": [],
        "by_noise": {},
        "remaining_wrong_examples": {},
    }

    baseline_steps = [awr.in_force, awr.identifiable(awr.in_force, 0.5)]
    for bstep in baseline_steps:
        out["results"].append(tally_three_buckets(rows, bstep))

    noises = sorted({float(r["noise"]) for r in rows})
    for noise in noises:
        part = [r for r in rows if float(r["noise"]) == noise]
        out["by_noise"][str(noise)] = [tally_three_buckets(part, bstep) for bstep in baseline_steps]

    for vname, cfg in (variants or default_variants()):
        t0 = time.perf_counter()
        wlog: list[dict[str, Any]] = []
        _, step = _build_step(vname, cfg, problems, witness_log=wlog)
        # Cache step evaluation once per row so pooled and per-noise tallies don't recompute
        cached: dict[str, dict[str, Any] | None] = {str(r["key"]): step(r) for r in rows}

        def fast_step(row: dict[str, Any], _c: dict[str, dict[str, Any] | None] = cached) -> dict[str, Any] | None:
            return _c[str(row["key"])]

        fast_step.__name__ = vname
        elapsed = round(time.perf_counter() - t0, 2)
        summary = {**tally_three_buckets(rows, fast_step), "seconds": elapsed}
        out["results"].append(summary)
        for noise in noises:
            part = [r for r in rows if float(r["noise"]) == noise]
            out["by_noise"][str(noise)].append(tally_three_buckets(part, fast_step))
        rem: list[dict[str, Any]] = []
        for r in rows:
            got = cached[str(r["key"])]
            if got is not None and got.get("counted") == wider_rows.WRONG:
                rem.append({"key": r["key"], "noise": r["noise"], "truth": r["truth"], "reported": got["law"]})
        out["remaining_wrong_examples"][vname] = rem
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("record", type=Path)
    parser.add_argument("--rivals", type=Path, default=None)
    parser.add_argument("--rival-arm", default="in force's functions")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    res = evaluate_record(args.record, rivals_path=args.rivals, rival_arm=args.rival_arm)
    print(f"=== {args.record.name} (rivals={args.rivals.name if args.rivals else 'none'}, tables={res['tables']}) ===")
    for row in res["results"]:
        print(
            f"  {row['step']:28s} rep={row['reported']:3d}  law={row['the_law']:2d}  "
            f"acc={row['accurate_beyond']:2d}  wrong={row['wrong']:2d} "
            f"({100*(row['wrong_share'] or 0):4.1f}%, ub={100*(row['upper_bound'] or 0):4.1f}%)  "
            f"kept={row['laws_kept']}  rem={row['wrong_removed']}  "
            f"kill={'OK' if row['survives_kill_criterion'] else 'FAIL'}  "
            f"bar={'YES' if row['meets_the_bar'] else 'no'}"
            + (f"  [{row['seconds']}s]" if "seconds" in row else "")
        )
    for noise, rows_n in res["by_noise"].items():
        if len(res["by_noise"]) > 1:
            print(f"  -- noise={noise} --")
            for row in rows_n:
                print(
                    f"    {row['step']:26s} rep={row['reported']:3d}  law={row['the_law']:2d}  "
                    f"acc={row['accurate_beyond']:2d}  wrong={row['wrong']:2d} "
                    f"({100*(row['wrong_share'] or 0):4.1f}%, ub={100*(row['upper_bound'] or 0):4.1f}%)  "
                    f"kept={row['laws_kept']}"
                )
    if args.out is not None:
        args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
