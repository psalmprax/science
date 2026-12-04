#!/usr/bin/env python3
"""Runner for PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12 (Finance Audit v2).

Status: experimental

Supports:
    python scripts/run_law_audit_finance_v2.py calibrate --out DIR [--horizon 1y|2y|5y] [--replicates 1000] [--shard k/N]
    python scripts/run_law_audit_finance_v2.py stretch   --out DIR
    python scripts/run_law_audit_finance_v2.py power     --out DIR [--horizon 1y|2y|5y] [--replicates 200] [--shard k/N]
    python scripts/run_law_audit_finance_v2.py summarise --out DIR
    python scripts/run_law_audit_finance_v2.py file-predictions --ledger PATH --stated-on YYYY-MM-DD --due YYYY-MM-DD --data-source TEXT
    python scripts/run_law_audit_finance_v2.py run       --panel PATH --out DIR [--horizon 1y|2y|5y]

Never opens or names any held-back confirmation file unless explicitly provided at a frozen run.
The preregistration remains DRAFT (unfrozen) until an independent cold review is on record in
``preregistration/REVIEW-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md`` and the owner gives explicit word.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apedp_dyn.market import law_audit_v2 as v2  # noqa: E402
from apedp_dyn.market import law_audit_v2_worlds as w2  # noqa: E402

PREREGISTRATION_ID = "PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12"
DIGEST = ROOT / "preregistration" / "DIGEST-LAW-AUDIT-FINANCE-CORRECTED-2026-12.json"
FROZEN = (
    "preregistration/PREREG-LAW-AUDIT-FINANCE-CORRECTED-2026-12.md",
    "scripts/run_law_audit_finance_v2.py",
    "apedp_dyn/market/law_audit_v2.py",
    "apedp_dyn/market/law_audit_v2_worlds.py",
)

CALIBRATION_REPLICATES = 1000  # Defect #7: at least 1,000 replicates per world
CALIBRATION_SEED = 20261210
POWER_REPLICATES = 200
POWER_SEED = 20261250
SINGLE_WORLD_GAP_FLAG = 0.15


def _load_calibration(path: Path) -> tuple[dict[str, float], float | None]:
    cal = json.loads(path.read_text(encoding="utf-8"))
    raw_stretch = cal.get("stretch", {})
    stretch = {str(k): float(v) for k, v in raw_stretch.items()}
    garch_raw = cal.get("garch_cascade_ceiling")
    garch = None if garch_raw is None else float(garch_raw)
    return stretch, garch


def config_for_horizon(
    horizon: str,
    *,
    resamples: int | None = None,
    garch_ceiling: float | None = None,
    stretch: Mapping[str, float] | None = None,
) -> v2.AuditConfig:
    overrides: dict[str, Any] = {}
    if resamples is not None:
        overrides["resamples"] = resamples
    if garch_ceiling is not None:
        overrides["garch_cascade_ceiling"] = garch_ceiling
    if stretch is not None:
        merged = dict(v2.DEFAULT_STRETCH)
        merged.update(stretch)
        overrides["stretch"] = merged
    if horizon == "1y":
        return v2.horizon_1y_config(**overrides)
    if horizon == "2y":
        return v2.horizon_2y_config(**overrides)
    if horizon == "5y":
        return v2.horizon_5y_config(**overrides)
    raise SystemExit(f"unknown horizon {horizon!r}; choose 1y, 2y, or 5y")


def frozen_digests() -> dict[str, str]:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in FROZEN}


def check_frozen() -> None:
    if not DIGEST.exists():
        raise SystemExit(f"{DIGEST.name} is missing: {PREREGISTRATION_ID} is not frozen yet")
    recorded = json.loads(DIGEST.read_text(encoding="utf-8"))["sha256"]
    changed = sorted(f for f, dig in frozen_digests().items() if recorded.get(f) != dig)
    if changed:
        raise SystemExit(f"frozen files differ from {DIGEST.name}: {changed}")


def _shard_of(jobs: list[Any], shard: str | None, stem: str) -> tuple[list[Any], str]:
    if not shard:
        return jobs, f"{stem}.jsonl"
    k, n = (int(v) for v in shard.split("/"))
    return [job for pos, job in enumerate(jobs) if pos % n == k], f"{stem}-{k}-of-{n}.jsonl"


def _write_rows(out: Path, name: str, rows: Iterable[dict[str, Any]], count: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with (out / name).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()
    print(f"{count} simulated panels in {time.time() - t0:.1f}s -> {out / name}")


def _read_rows(out: Path, stem: str) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for path in sorted(out.glob(f"{stem}*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise SystemExit(f"no {stem} rows in {out}")
    return rows


def _world_lookup(worlds: Sequence[w2.WorldV2], name: str) -> tuple[int, w2.WorldV2]:
    for idx, world in enumerate(worlds):
        if world.name == name:
            return idx, world
    raise SystemExit(f"no world named {name!r}")


# --- Calibration & Stretch (Defects #4, #7, #10) ---


def needed_stretch(values: np.ndarray, centre: float) -> np.ndarray:
    estimate, low, high = values[:, 0], values[:, 1], values[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        up = (centre - estimate) / np.where(high > estimate, high - estimate, np.nan)
        down = (estimate - centre) / np.where(low < estimate, estimate - low, np.nan)
    needed: np.ndarray = np.where(estimate <= centre, up, down)
    return needed


def calibration_table(
    rows: list[dict[str, Any]],
    *,
    numbers: Sequence[str],
    level: float = v2.LEVEL,
) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for world in dict.fromkeys(r["world"] for r in rows):
        chosen = [r for r in rows if r["world"] == world]
        cell: dict[str, Any] = {"replicates": len(chosen), "numbers": {}}
        for num in numbers:
            if num not in chosen[0]["numbers"]:
                continue
            values = np.array([r["numbers"][num] for r in chosen], dtype=float)
            usable = values[np.isfinite(values).all(axis=1)]
            if len(usable) < 0.9 * len(values) or len(usable) == 0:
                cell["numbers"][num] = {"no_interval": len(values) - len(usable)}
                continue
            centre = float(usable[:, 0].mean())
            needed = needed_stretch(usable, centre)
            finite = np.where(np.isfinite(needed), needed, np.inf)
            cell["numbers"][num] = {
                "mean": centre,
                "sd": float(usable[:, 0].std()),
                "q99_estimate": float(np.quantile(usable[:, 0], 1.0 - level)),
                "mean_half_width": float((usable[:, 2] - usable[:, 1]).mean() / 2.0),
                "covered_unwidened": float((finite <= 1.0).mean()),
                "stretch_needed": float(np.quantile(finite, 1.0 - level)),
                "no_interval": len(values) - len(usable),
            }
        table[world] = cell
    return table


def stretch_from(table: Mapping[str, Any], numbers: Sequence[str]) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute per-claim stretch factors and report which single world sets each (Defect #7)."""
    factors: dict[str, float] = {}
    attribution: dict[str, Any] = {}
    for num in numbers:
        per_world: list[tuple[float, str]] = []
        for wname, cell in table.items():
            entry = cell["numbers"].get(num, {})
            if "stretch_needed" in entry and math.isfinite(entry["stretch_needed"]):
                per_world.append((float(entry["stretch_needed"]), wname))
        if not per_world:
            factors[num] = 1.0
            attribution[num] = {"setting_world": None, "single_world_outlier": False}
            continue
        per_world.sort(reverse=True)
        top_val, top_world = per_world[0]
        second_val = per_world[1][0] if len(per_world) > 1 else top_val
        factors[num] = max(1.0, math.ceil(top_val * 10.0 - 1e-9) / 10.0)
        attribution[num] = {
            "setting_world": top_world,
            "top_need": round(top_val, 4),
            "second_need": round(second_val, 4),
            "single_world_outlier": bool((top_val - second_val) > SINGLE_WORLD_GAP_FLAG),
        }
    return factors, attribution


def garch_cascade_ceiling_from(table: Mapping[str, Any]) -> float | None:
    """Extract calibrated single-scale GARCH(1,1) upper ceiling for ``cascade`` (Defect #10)."""
    garch_cell = table.get("garch11", {}).get("numbers", {}).get("cascade")
    if not garch_cell or "q99_estimate" not in garch_cell:
        return None
    return max(0.0, math.ceil(float(garch_cell["q99_estimate"]) * 1000.0) / 1000.0)


def run_calibrate(
    out: Path,
    *,
    horizon: str,
    replicates: int,
    n_assets: int,
    resamples: int | None,
    manifest: Path | None,
    shard: str | None,
    only: str | None,
) -> int:
    cfg = config_for_horizon(horizon, resamples=resamples)
    man = json.loads(manifest.read_text(encoding="utf-8")) if manifest is not None else None
    shape = w2.panel_shape_for_horizon(horizon, n_assets=n_assets, manifest=man)
    names = only.split(",") if only else [w.name for w in w2.CALIBRATION_WORLDS_V2]
    jobs, fname = _shard_of(
        [(*_world_lookup(w2.CALIBRATION_WORLDS_V2, w), r) for w in names for r in range(replicates)],
        shard,
        "calibrate",
    )
    tracked = tuple(dict.fromkeys([*v2.CONTROLS, *cfg.confirmatory_claims, "tail_form_vs_sv", "memory"]))

    def rows() -> Iterable[dict[str, Any]]:
        dates, assets, mask = shape
        for idx, world, rep in jobs:
            panel = w2.simulate(world, dates, assets, mask, np.random.default_rng(CALIBRATION_SEED + 10_000 * idx + rep))
            measured, _ = v2.measure(v2.prepare(panel, cfg), cfg)
            yield {
                "world": world.name,
                "replicate": rep,
                "horizon": horizon,
                "numbers": {n: [measured[n]["estimate"], *measured[n]["percentile"]] for n in tracked if n in measured},
            }

    _write_rows(out, fname, rows(), len(jobs))
    return 0


def run_stretch(out: Path, *, horizon: str) -> int:
    cfg = config_for_horizon(horizon)
    rows = _read_rows(out, "calibrate")
    tracked = tuple(dict.fromkeys([*v2.CONTROLS, *cfg.confirmatory_claims, "tail_form_vs_sv", "memory"]))
    table = calibration_table(rows, numbers=tracked, level=cfg.level)
    factors, attribution = stretch_from(table, tracked)
    garch_ceiling = garch_cascade_ceiling_from(table)
    record: dict[str, Any] = {
        "preregistration": PREREGISTRATION_ID,
        "horizon": horizon,
        "level": cfg.level,
        "rows": len(rows),
        "seed": CALIBRATION_SEED,
        "table": table,
        "stretch": factors,
        "stretch_attribution": attribution,
        "garch_cascade_ceiling": garch_ceiling,
    }
    (out / "calibration.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"calibrated stretch ({horizon}, rows={len(rows)}): {factors}")
    if garch_ceiling is not None:
        print(f"calibrated GARCH(1,1) cascade ceiling: {garch_ceiling:.4f}")
    return 0


# --- Power & Null-World Specificity (Defects #4, #10, #11, #12) ---


def run_power(
    out: Path,
    *,
    horizon: str,
    replicates: int,
    n_assets: int,
    resamples: int | None,
    garch_ceiling: float | None,
    calibration: Path | None = None,
    manifest: Path | None,
    shard: str | None,
    only: str | None,
) -> int:
    cal_path = calibration if calibration is not None else (out / "calibration.json" if (out / "calibration.json").exists() else None)
    cal_stretch: dict[str, float] | None = None
    cal_garch: float | None = None
    if cal_path is not None:
        cal_stretch, cal_garch = _load_calibration(cal_path)
    effective_garch = garch_ceiling if garch_ceiling is not None else cal_garch
    cfg = config_for_horizon(horizon, resamples=resamples, garch_ceiling=effective_garch, stretch=cal_stretch)
    man = json.loads(manifest.read_text(encoding="utf-8")) if manifest is not None else None
    shape = w2.panel_shape_for_horizon(horizon, n_assets=n_assets, manifest=man)
    names = only.split(",") if only else [w.name for w in w2.POWER_WORLDS_V2]
    jobs, fname = _shard_of(
        [(*_world_lookup(w2.POWER_WORLDS_V2, w), r) for w in names for r in range(replicates)],
        shard,
        "power",
    )

    def rows() -> Iterable[dict[str, Any]]:
        dates, assets, mask = shape
        for idx, world, rep in jobs:
            panel = w2.simulate(world, dates, assets, mask, np.random.default_rng(POWER_SEED + 10_000 * idx + rep))
            res = v2.audit(panel, cfg)
            yield {
                "world": world.name,
                "replicate": rep,
                "horizon": horizon,
                "controls": {
                    c: [r["estimate"], r["low"], r["high"], r["verdict"]] for c, r in res["controls"].items()
                },
                "readings": {
                    c: [r["estimate"], r["low"], r["high"], r["verdict"], r["verdict_per_claim"]]
                    for c, r in res["readings"].items()
                },
            }

    _write_rows(out, fname, rows(), len(jobs))
    return 0


def summarise_power(rows: list[dict[str, Any]], claims: Sequence[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for wname in dict.fromkeys(r["world"] for r in rows):
        world = _world_lookup(w2.POWER_WORLDS_V2, wname)[1]
        chosen = [r for r in rows if r["world"] == wname]
        cell: dict[str, Any] = {"replicates": len(chosen), "readings": {}}
        for claim in claims:
            vals = np.array([r["readings"][claim][:3] for r in chosen], dtype=float)
            v_holm = [r["readings"][claim][3] for r in chosen]
            v_raw = [r["readings"][claim][4] for r in chosen]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cell["readings"][claim] = {
                    "holds": w2.holds(world, claim),
                    "holm": {k: v_holm.count(k) for k in (v2.FAILS, v2.SURVIVES, v2.NOT_REJECTED)},
                    "per_claim": {k: v_raw.count(k) for k in (v2.FAILS, v2.SURVIVES, v2.NOT_REJECTED)},
                    "mean": float(np.nanmean(vals[:, 0])),
                    "sd": float(np.nanstd(vals[:, 0])),
                }
        true_claims = [c for c in claims if cell["readings"][c]["holds"]]
        false_claims = [c for c in claims if not cell["readings"][c]["holds"]]
        cell["true_claims"] = true_claims
        cell["holm_fwer_false_fail"] = sum(
            any(r["readings"][c][3] == v2.FAILS for c in true_claims) for r in chosen
        )
        cell["holm_fwer_false_survive"] = sum(
            any(r["readings"][c][3] == v2.SURVIVES for c in false_claims) for r in chosen
        )
        summary[wname] = cell
    return summary


def run_summarise(out: Path, *, horizon: str) -> int:
    cfg = config_for_horizon(horizon)
    rows = _read_rows(out, "power")
    claims = [c for c in cfg.confirmatory_claims if c in rows[0]["readings"]]
    summary = summarise_power(rows, claims)
    record = {
        "preregistration": PREREGISTRATION_ID,
        "horizon": horizon,
        "level": cfg.level,
        "rows": len(rows),
        "seed": POWER_SEED,
        "summary": summary,
    }
    (out / "summary.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for wname, cell in summary.items():
        print(
            f"{wname:20s} (n={cell['replicates']}) "
            f"FWER false_fail={cell['holm_fwer_false_fail']} false_survive={cell['holm_fwer_false_survive']}"
        )
    return 0


def run_file_predictions(
    ledger_path: Path,
    *,
    horizon: str,
    stated_on: str,
    due: str,
    data_source: str,
    refute: str | None,
) -> int:
    cfg = config_for_horizon(horizon)
    refute_claims = [s.strip() for s in refute.split(",") if s.strip()] if refute else []
    filings = v2.build_prediction_filings(
        cfg,
        prereg_id=PREREGISTRATION_ID,
        stated_on=date.fromisoformat(stated_on),
        due=date.fromisoformat(due),
        data_source=data_source,
        refute_claims=refute_claims,
    )
    written = v2.file_predictions(ledger_path, filings)
    print(f"filed {len(written)} claims into {ledger_path}")
    return 0


def run_once(
    panel_path: Path,
    out: Path,
    *,
    horizon: str,
    calibration: Path | None = None,
    require_frozen: bool = True,
) -> int:
    if require_frozen:
        check_frozen()
    cal_stretch: dict[str, float] | None = None
    cal_garch: float | None = None
    if calibration is not None:
        cal_stretch, cal_garch = _load_calibration(calibration)
    cfg = config_for_horizon(horizon, garch_ceiling=cal_garch, stretch=cal_stretch)
    digest = hashlib.sha256(panel_path.read_bytes()).hexdigest()
    panel = v2.load_panel_v2(panel_path)
    if len(panel.dates) > 1 and not bool((np.diff(panel.dates) == np.timedelta64(1, "D")).all()):
        raise SystemExit("the panel's rows are not consecutive calendar days")
    audit_res = v2.audit(panel, cfg)
    mid = len(panel.dates) // 2
    half_min_days = min(cfg.min_days, max(60, mid - cfg.skip_first - 10))
    half_cfg = dataclasses.replace(cfg, min_days=half_min_days)
    forms = v2.form_tests(
        panel.between(str(panel.dates[0]), str(panel.dates[max(mid - 1, 0)])),
        panel.between(str(panel.dates[mid]), str(panel.dates[-1])),
        half_cfg,
    )
    subs: dict[str, Any] = {}
    for sname, part in v2.subgroups(panel, cfg).items():
        try:
            sub_cfg = half_cfg if sname in ("first_half", "second_half") else cfg
            sub_res = v2.audit(part, sub_cfg)
            subs[sname] = {"assets": sub_res["assets"], "asset_days": sub_res["asset_days"], "readings": sub_res["readings"]}
        except (ValueError, ZeroDivisionError, IndexError) as exc:
            subs[sname] = {"error": f"{type(exc).__name__}: {exc}"}
    results = {
        "preregistration": PREREGISTRATION_ID,
        "panel": {"file": panel_path.name, "sha256": digest, "days": len(panel.dates), "assets_in_file": len(panel.assets)},
        "audit": audit_res,
        "forms": forms,
        "zero_fee_sensitivity": v2.zero_fee_sensitivity(panel, cfg),
        "subgroups": subs,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"assets={audit_res['assets']} asset_days={audit_res['asset_days']} splits={len(audit_res['splits'])}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("command", choices=("calibrate", "stretch", "power", "summarise", "file-predictions", "run"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--horizon", choices=("1y", "2y", "5y"), default="1y")
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--assets", type=int, default=80)
    parser.add_argument("--resamples", type=int, default=None)
    parser.add_argument("--garch-ceiling", type=float, default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--shard", default=None)
    parser.add_argument("--worlds", default=None)
    parser.add_argument("--panel", type=Path, default=None)
    parser.add_argument("--ledger", type=Path, default=None)
    parser.add_argument("--stated-on", default=None)
    parser.add_argument("--due", default=None)
    parser.add_argument("--data-source", default=None)
    parser.add_argument("--refute", default=None)
    args = parser.parse_args(argv)

    if args.command == "calibrate":
        if args.out is None:
            raise SystemExit("calibrate needs --out")
        return run_calibrate(
            args.out, horizon=args.horizon, replicates=args.replicates or CALIBRATION_REPLICATES,
            n_assets=args.assets, resamples=args.resamples, manifest=args.manifest, shard=args.shard, only=args.worlds,
        )
    if args.command == "stretch":
        if args.out is None:
            raise SystemExit("stretch needs --out")
        return run_stretch(args.out, horizon=args.horizon)
    if args.command == "power":
        if args.out is None:
            raise SystemExit("power needs --out")
        return run_power(
            args.out, horizon=args.horizon, replicates=args.replicates or POWER_REPLICATES,
            n_assets=args.assets, resamples=args.resamples, garch_ceiling=args.garch_ceiling,
            calibration=args.calibration, manifest=args.manifest, shard=args.shard, only=args.worlds,
        )
    if args.command == "summarise":
        if args.out is None:
            raise SystemExit("summarise needs --out")
        return run_summarise(args.out, horizon=args.horizon)
    if args.command == "file-predictions":
        if not (args.ledger and args.stated_on and args.due and args.data_source):
            raise SystemExit("file-predictions needs --ledger, --stated-on, --due, and --data-source")
        return run_file_predictions(
            args.ledger, horizon=args.horizon, stated_on=args.stated_on,
            due=args.due, data_source=args.data_source, refute=args.refute,
        )
    if args.panel is None or args.out is None:
        raise SystemExit("run needs --panel and --out")
    return run_once(args.panel, args.out, horizon=args.horizon, calibration=args.calibration, require_frozen=True)


if __name__ == "__main__":
    raise SystemExit(main())
