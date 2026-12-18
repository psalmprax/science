"""Experimental, independent screening and one-shot measurement of a locked law.

Status: experimental
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.discovery_l2.evidence_route import contrast_confirm
from apedp_dyn.discovery_l2.main_search import NUMERIC_FLOOR
from apedp_dyn.lab.formula import evaluate
from apedp_dyn.lab.study import (
    Record,
    checked,
    design_digest,
    digest,
    inputs,
    numeric,
    row_ids,
    seal,
)
from apedp_referee.experiment_ledger import (
    CandidateLifecycleState,
    DatasetRole,
    FullLineageExperimentLedger,
    HoldoutContaminationError,
    fingerprint_holdout_slice,
)


def _readings(raw: Any, count: int) -> np.ndarray:
    values = numeric(raw)
    if values.shape != (count,) or not count:
        raise ValueError("one finite reading per experiment is required")
    return values


def _relative(predicted: np.ndarray, actual: np.ndarray) -> float:
    residual = np.linalg.norm(predicted - actual)
    scale = np.linalg.norm(actual)
    if not (np.isfinite(residual) and np.isfinite(scale)):
        raise ValueError("unrepresentable residual")
    if not scale:
        return 0.0 if not residual else float("inf")
    return float(residual / scale)


def _forecast(j: int) -> Callable[[np.ndarray], np.ndarray]:
    """Column j of a forecast matrix: a frozen predictor that cannot refit."""

    def predict(x: np.ndarray) -> np.ndarray:
        return x[:, [j]]

    return predict


def _judge(
    calibration: Mapping[str, Any], ids: Sequence[str], predictions: np.ndarray, observed: np.ndarray
) -> tuple[str, str | None, dict[str, Any]]:
    """Use the declared development predictions, never refit on new readings."""
    y = numeric(calibration["development_y"])
    train = {name: _readings(calibration["predictions"][name], len(y)) for name in ids}
    candidates = []
    exact = []
    for j, name in enumerate(ids):
        dev = train[name]
        if _relative(dev, y) < NUMERIC_FLOOR:
            exact.append(name)
        # One frozen predictor per model. The contrast receives a matrix of
        # forecasts, so it cannot change the coordinates or call a proposer.
        candidates.append(
            cc.FittedCandidate(name, _forecast(j), np.ones(1), dev[:, None], y)
        )
    if exact:
        matches = [
            name
            for j, name in enumerate(ids)
            if _relative(predictions[:, j], observed) < NUMERIC_FLOOR
        ]
        evidence = {"method": "exact fit", "matches": matches, "rows": len(observed)}
        if not set(exact).intersection(matches):
            return "no_survivor", None, evidence
        if len(matches) > 1:
            return "equivalent_class", None, evidence
        winner: str | None = matches[0]
        verdict = cc.UNIQUE if len(ids) > 1 else cc.UNCHALLENGED
    else:
        if not all(
            np.isfinite(cc.noise_scale(c, "absolute")) and cc.noise_scale(c, "absolute") > 0
            for c in candidates
        ):
            raise ValueError("unusable development noise model")
        result = contrast_confirm(
            candidates,
            predictions,
            lambda indexes: observed[indexes],
            budget=len(observed),
            noise="absolute",
        )
        if "error" in result.survivor_fit:
            raise ValueError(result.survivor_fit["error"])
        evidence = {
            "method": "contrast",
            "rows": result.rows_read,
            "fit": result.survivor_fit,
            "eliminated": result.eliminated,
            "equivalent": result.equivalent,
        }
        verdict = result.verdict
        winner = result.survivor
        if not winner or verdict == cc.EQUIVALENT_CLASS:
            return verdict, None, evidence
    # A model doing no better than an intercept has not explained new variation.
    loss = np.linalg.norm(observed - predictions[:, ids.index(winner)])
    baseline = np.linalg.norm(observed - y.mean())
    if not np.isfinite(loss) or not np.isfinite(baseline):
        raise ValueError("unrepresentable measurement error")
    evidence.update({"error_norm": float(loss), "mean_predictor_error_norm": float(baseline)})
    if loss >= baseline:
        evidence["reason"] = "No improvement over the development mean."
        return "no_survivor", None, evidence
    return verdict, winner, evidence


def screen(plan: Record, observations: Any) -> Record:
    """Compare rivals using only the preselected development experiments."""
    report = checked(plan)
    if report["status"] != "planned" or report["failures"] or len(report["candidates"]) < 2:
        raise ValueError("a complete, unmeasured design with competing proposals is required")
    rows = report["experiments"]
    if (
        any(r["observed"] is not None for r in rows)
        or design_digest(report) != report["provenance"]["design_sha256"]
    ):
        raise ValueError("design changed before measurement")
    ids = [c["id"] for c in report["candidates"]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate candidate identity")
    points = inputs(pd.DataFrame([row["coordinates"] for row in rows]), report["features"])
    for candidate in report["candidates"]:
        if candidate["id"] != digest([candidate["proposer"], candidate["formula"]]):
            raise ValueError("candidate identity changed")
        if not np.array_equal(evaluate(candidate["formula"], points), candidate["predictions"]):
            raise ValueError("predictions do not reproduce from frozen formula")
    try:
        values = _readings(observations, len(rows))
        predictions = np.column_stack(
            [_readings(c["predictions"], len(rows)) for c in report["candidates"]]
        )
        verdict, winner, evidence = _judge(report["calibration"], ids, predictions, values)
    except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError):
        report.update(
            status="invalid_evidence",
            winner=None,
            reason="Invalid readings or comparison statistics.",
        )
        return seal(report)
    for row, value in zip(rows, values.tolist(), strict=True):
        row["observed"] = value
    if verdict != cc.UNIQUE:
        winner = None
    report.update(
        status=verdict,
        winner=winner,
        referee=evidence,
        reason=evidence.get(
            "reason",
            "A single development rival survived." if winner else "No unique development survivor.",
        ),
    )
    return seal(report)


def confirm(
    result: Record,
    features: pd.DataFrame,
    measure: Callable[[np.ndarray], Any],
    *,
    ledger: FullLineageExperimentLedger,
    dataset_id: str,
    slice_id: str,
) -> Record:
    """Reserve before observation. Only one independently evaluated equation sees the slice."""
    report = checked(result)
    if report["status"] != "unique" or not report["winner"] or "confirmation" in report:
        raise ValueError("confirmation needs one fresh development winner")
    # Rebuild the unmeasured plan before checking its digest. Both exact
    # and noisy comparisons must reproduce the whole screening record.
    plan = deepcopy(report)
    observations = []
    for row in plan["experiments"]:
        observations.append(row["observed"])
        row["observed"] = None
    plan.update(status="planned", winner=None, referee={})
    if screen(seal(plan), observations) != report:
        raise ValueError("screening result does not reproduce from frozen evidence")
    if not dataset_id.strip() or not slice_id.strip() or ledger.persistence_path is None:
        raise ValueError("a persistent experiment ledger and named confirmation slice are required")
    if ledger.max_holdout_inspections != 1:
        raise ValueError("confirmation requires the one-inspection ledger")
    x = inputs(features, report["features"])
    keys = row_ids(x)
    seen = set(report["calibration"]["training_rows"])
    seen.update(report["calibration"].get("pool_rows", []))
    seen.update(row_ids(pd.DataFrame([e["coordinates"] for e in report["experiments"]])))
    if len(set(keys)) != len(keys) or seen.intersection(keys):
        raise HoldoutContaminationError("confirmation overlaps development or repeats inputs")
    winner = report["winner"]
    candidate = next(c for c in report["candidates"] if c["id"] == winner)
    prediction = evaluate(candidate["formula"], x)
    # Bind each attempt to its own identity so even an identical retry consumes
    # the usual ledger budget. Record content independent of the order supplied.
    ordered = x[sorted(x.columns)].to_numpy()[np.argsort(keys)]
    fp = fingerprint_holdout_slice(ordered)
    from dataclasses import replace

    fp = replace(fp, row_sketch=tuple(sorted(keys)))
    attempt = f"lab-{uuid4().hex}"
    ledger.register_candidate(
        attempt, candidate["proposer"], candidate["formula"], feature_set=tuple(x.columns)
    )
    ledger.update_lifecycle_state(
        attempt,
        CandidateLifecycleState.DEVELOPMENT_PASSED,
        metrics={"screen_sha256": result["provenance"]["record_sha256"], "candidate_id": winner},
    )
    ledger.record_data_exposure(
        attempt, dataset_id, slice_id, DatasetRole.CONFIRMATION_HOLDOUT, fingerprint=fp
    )
    outcome = {
        "candidate_id": winner,
        "attempt": attempt,
        "rows": len(x),
        "fingerprint": fp.content_hash,
    }
    try:
        raw = measure(np.arange(len(x)))
        try:
            values = _readings(raw, len(x))
            verdict, lead, evidence = _judge(
                report["calibration"], [winner], prediction[:, None], values
            )
            survived = verdict == cc.UNCHALLENGED and lead == winner
            outcome.update(
                status="survived" if survived else "rejected",
                evidence=evidence,
                observations_sha256=digest(values.tolist()),
                predictions_sha256=digest(prediction.tolist()),
                reason="Independent check survived. No promotion."
                if survived
                else "Independent check rejected the candidate.",
            )
        except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError):
            outcome.update(
                status="invalid_evidence", reason="Unusable confirmation readings or statistics."
            )
    except BaseException:
        ledger.update_lifecycle_state(
            attempt,
            CandidateLifecycleState.CONFIRMATION_REJECTED,
            rejection_reason="Measurement interrupted after reservation.",
        )
        raise
    if outcome["status"] == "survived":
        ledger.update_lifecycle_state(
            attempt, CandidateLifecycleState.DEVELOPMENT_PASSED, metrics=outcome
        )
    else:
        ledger.update_lifecycle_state(
            attempt,
            CandidateLifecycleState.CONFIRMATION_REJECTED,
            rejection_reason=outcome["reason"],
            metrics=outcome,
        )
    report.update(dataset_id=dataset_id, slice_id=slice_id, confirmation=outcome)
    report["provenance"]["screen_sha256"] = result["provenance"]["record_sha256"]
    return seal(report)
