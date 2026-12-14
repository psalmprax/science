"""Experimental development searches. No confirmation inputs belong in this module."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.grammar.proposer_interface import ProposerBase
from apedp_dyn.proposers.composed import PolynomialLibraryProposer
from apedp_dyn.proposers.geometric import GeometricLawProposer
from apedp_dyn.proposers.lab import (
    DistancePolynomialProposer,
    InterventionProposer,
    NumericProposer,
)
from apedp_dyn.proposers.lab_transfer import TransferProposer
from apedp_referee.experiment_ledger import HoldoutContaminationError
from apedp_referee.trial_ledger import CandidateTrialLedger

from .design import rank_design
from .formula import evaluate, validate_names
from .proof import prove_identity

Record = dict[str, Any]
SCHEMA = "apedp.lab.v1"


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def design_digest(record: Record) -> str:
    return digest([record[key] for key in ("features", "experiments", "candidates", "calibration")])


def seal(record: Record) -> Record:
    provenance = record["provenance"]
    provenance.pop("record_sha256", None)
    provenance["record_sha256"] = digest(record)
    return record


def checked(record: Record) -> Record:
    copy = deepcopy(record)
    fingerprint = copy["provenance"].pop("record_sha256")
    if copy.get("schema") != SCHEMA or digest(copy) != fingerprint:
        raise ValueError("changed or unrecognized research record")
    return seal(copy)


def numeric(values: Any) -> np.ndarray:
    if np.iscomplexobj(values) or np.ma.is_masked(values):
        raise ValueError("expected real, unmasked measurements")
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError("expected numeric measurements")
    data: np.ndarray = raw.astype(float)
    if not np.isfinite(data).all():
        raise ValueError("expected finite measurements")
    return data


def inputs(data: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    if data.empty or not data.columns.is_unique or set(data.columns) != set(names):
        raise ValueError("a nonempty table with exactly the declared features is required")
    return pd.DataFrame(numeric(data[list(names)]), columns=names)


def row_ids(frame: pd.DataFrame) -> list[str]:
    # No row number in the identifier. A reordered observation is still the same input.
    x = frame[sorted(frame.columns)].to_numpy(dtype=float)
    return [digest(row) for row in np.where(x == 0, 0.0, x).tolist()]


def lesson(record: Record) -> Record:
    """Export a development-only model structure. Never learn from a confirmation."""
    prior = checked(record)
    if "confirmation" in prior or prior["status"] not in (
        "unique",
        "no_survivor",
        "equivalent_class",
        "unchallenged",
    ):
        raise ValueError("only completed development experiments supply lessons")
    winner = prior["winner"]
    candidate = next((x for x in prior["candidates"] if x["id"] == winner), prior["candidates"][0])
    data = {
        "source": prior["domain"],
        "features": prior["features"],
        "formula": candidate["formula"],
        "outcome": prior["status"],
        "source_record": prior["provenance"]["record_sha256"],
    }
    return {**data, "sha256": digest(data)}


def _portfolio(
    names: Sequence[str],
    points: Sequence[Sequence[str]] | None,
    treatment: str | None,
    transfers: Sequence[tuple[Record, Mapping[str, str]]],
    proposers: Sequence[ProposerBase] | None,
) -> list[ProposerBase]:
    if proposers is None:
        stages: list[ProposerBase] = [NumericProposer()]
        if points is not None:
            stages.append(GeometricLawProposer(points, oriented=True))
            if len(points) <= 4:
                stages.append(DistancePolynomialProposer(points))
        elif len(names) <= 6:
            stages.append(PolynomialLibraryProposer(degree=2))
    else:
        stages = list(proposers)
    if treatment is not None:
        stages.append(InterventionProposer(treatment))
    for raw, mapping in transfers:
        entry = dict(raw)
        if entry.pop("sha256") != digest(entry):
            raise ValueError("lesson digest mismatch")
        if set(mapping) != set(entry["features"]) or not set(mapping.values()) <= set(names):
            raise ValueError("map every source feature to an existing destination feature")
        stages.append(
            TransferProposer(entry["formula"], mapping, entry["outcome"], entry["source"])
        )
    return stages


def plan_study(
    development: pd.DataFrame,
    pool: pd.DataFrame,
    *,
    study_id: str,
    domain: str,
    budget: int,
    target: str = "target",
    points: Sequence[Sequence[str]] | None = None,
    randomized_treatment: str | None = None,
    costs: Sequence[float] | None = None,
    proposers: Sequence[ProposerBase] | None = None,
    transfers: Sequence[tuple[Record, Mapping[str, str]]] = (),
    identity: tuple[str, str] | None = None,
    lean: bool = False,
    trials: CandidateTrialLedger | None = None,
    workers: int = 1,
    backend: str = "numpy",
    executor: Executor | None = None,
) -> Record:
    """Freeze rival predictions and the next experiments before measuring any response."""
    if (
        not study_id.strip()
        or not domain.strip()
        or target not in development
        or not development.columns.is_unique
    ):
        raise ValueError("study, domain and exactly one target are required")
    names = [c for c in development if c != target]
    validate_names(names)
    train = inputs(development.drop(columns=target), names)
    y = numeric(development[target])
    if len(train) < 3 or np.all(y == y[0]):
        raise ValueError("insufficient development variation")
    x = inputs(pool, names)
    if type(budget) is not int or not 1 <= budget <= len(x):
        raise ValueError("budget must select between one and all pool rows")
    price = numeric(costs if costs is not None else np.ones(len(x)))
    if price.shape != (len(x),) or (price <= 0).any():
        raise ValueError("each experiment requires a positive cost")
    train_keys = row_ids(train)
    pool_keys = row_ids(x)
    if set(train_keys).intersection(pool_keys) or len(set(pool_keys)) != len(x):
        raise ValueError("supply distinct new experimental inputs")
    dev_hash = digest([names, train.to_numpy().tolist(), y.tolist()])
    report: Record = {
        "schema": SCHEMA,
        "study_id": study_id,
        "domain": domain,
        "dataset_id": "",
        "slice_id": "",
        "features": names,
        "status": "planned",
        "reason": "Awaiting development measurements.",
        "winner": None,
        "failures": [],
        "warnings": ["Experimental only. No candidate is promoted."],
        "candidates": [],
        "experiments": [],
        "transfer": [],
        "searches": [],
        "referee": {},
        "proof": prove_identity(*identity, names, lean=lean) if identity else None,
        "provenance": {
            "development_sha256": dev_hash,
            "pool_sha256": digest([x.to_numpy().tolist(), price.tolist()]),
            "backend": backend,
            "workers": workers,
            "design_sha256": None,
        },
        "calibration": {
            "development_y": y.tolist(),
            "training_rows": train_keys,
            "pool_rows": pool_keys,
            "predictions": {},
        },
    }
    fit_frame = train.assign(target=y)
    proposals: dict[str, Any] = {}
    stages = _portfolio(names, points, randomized_treatment, transfers, proposers)
    if not stages:
        report["failures"].append("no search stage")
    for number, stage in enumerate(stages):
        source = stage.proposer_id
        valid = []
        tried = 1
        try:
            batch = list(stage.fit_and_propose(fit_frame.copy(), target_col="target"))
            tried = max(1, len(batch))
            counts = []
            for proposal in batch:
                count = proposal.metadata.get("selection_pool_size", 1)
                if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
                    raise ValueError("invalid selection pool")
                tried = max(tried, int(count))
                counts.append(int(count))
            if getattr(stage, "failures", None):
                raise ValueError("one or more proposer members failed")
            for proposal, count in zip(batch, counts, strict=True):
                predicted = evaluate(proposal.formula, train)
                forecast = evaluate(proposal.formula, x)
                if np.all(predicted == predicted[0]):
                    continue
                rmse = float(np.sqrt(np.mean(np.square(predicted - y))))
                if not np.isfinite(rmse):
                    raise ValueError("invalid error")
                cid = digest([source, proposal.formula])
                valid.append((cid, proposal, rmse, predicted, forecast, int(count)))
            if not valid:
                report["failures"].append(f"{source} returned no usable candidates")
        except HoldoutContaminationError:
            raise
        except Exception as exc:  # noqa: BLE001 - a failed plugin makes the search incomplete
            valid = []
            report["failures"].append(f"{source} failed ({type(exc).__name__})")
        report["searches"].append({"proposer": source, "returned": len(valid), "trials": tried})
        if trials is not None:
            entries: list[Any] = list(valid) or [None]
            for candidate in entries:
                trials.record_trial(
                    candidate_id=candidate[0]
                    if candidate
                    else digest([study_id, number, dev_hash]),
                    proposer_id=source,
                    formula=candidate[1].formula if candidate else "",
                    strategy_archetype="equation_discovery",
                    in_sample_sharpe=0.0,
                    n_bars=len(y),
                    status="proposed" if candidate else "incomplete_search",
                    selection_statistic=candidate[2] if candidate else None,
                    metadata={
                        "search_id": digest([study_id, number, dev_hash, source]),
                        "selection_metric": "development_rmse",
                        "selection_pool_size": tried,
                        "domain": domain,
                    },
                )
        for cid, proposal, rmse, predicted, forecast, count in valid:
            if isinstance(stage, InterventionProposer):
                report["intervention"] = dict(proposal.metadata)
            if isinstance(stage, TransferProposer):
                report["transfer"].append(proposal.metadata["transfer"])
            proposals.setdefault(
                proposal.formula,
                (
                    {
                        "id": cid,
                        "proposer": source,
                        "formula": proposal.formula,
                        "development_rmse": rmse,
                        "trial_count": count,
                    },
                    predicted,
                    forecast,
                ),
            )
    if report["failures"] or len(proposals) < 2:
        if not report["failures"]:
            report["failures"].append("two distinct rival formulas are required")
        report.update(
            status="incomplete_search", reason="No measurements requested after incomplete search."
        )
        return seal(report)
    ranked = sorted(proposals.values(), key=lambda row: (row[0]["development_rmse"], row[0]["id"]))
    values = np.column_stack([row[2] for row in ranked])
    scores = rank_design(values, price, workers=workers, backend=backend, executor=executor)
    order = np.argsort(-scores, kind="stable")[:budget]
    for item, predicted, forecast in ranked:
        report["calibration"]["predictions"][item["id"]] = predicted.tolist()
        item["predictions"] = forecast[order].tolist()
        report["candidates"].append(item)
    report["experiments"] = [
        {
            "row": int(ix),
            "cost": float(price[ix]),
            "disagreement": float(scores[ix]),
            "coordinates": x.iloc[ix].to_dict(),
            "observed": None,
        }
        for ix in order
    ]
    report["provenance"]["design_sha256"] = design_digest(report)
    return seal(report)
