"""A ledger of dated predictions: what was claimed, before the data existed, and how it came out.

Status: experimental

**Why.** Every measured result of this repository so far is a benchmark with a
known answer. A law reported on real data has no answer key; what can be
checked is whether it predicts data that did not exist when it was stated.
This ledger records such a prediction before that data arrives and its
outcome after, so the system's record on real claims is a count anyone can
recompute, misses included.

**What.** An append-only JSON-lines file. A ``claim`` entry fixes, in advance,
the law, what it predicts, the data it will be scored on, the score, the
bound the score must meet, and the first date the outcome may be recorded. An
``outcome`` entry gives the observed score and the hash of the data used.
Every entry carries the SHA-256 of the entry before it, so removing or
editing an earlier entry breaks the chain (``verify``).

**Rules it enforces.** A claim cannot be changed or withdrawn. It gets one
outcome, not before its due date. Whether it held is computed here from the
bound stated in the claim, never supplied by the caller. A claim past its due
date with no outcome is reported as overdue, not dropped.

**What it does not do.** It does not prove when an entry was written; a
public commit of the file (or any outside timestamp) does that. It decides
nothing about a law: the referee and the confirmation step do.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
SCALAR_POINT_DIRECTIONS = ("at_most", "at_least", "below", "above")
SCALAR_RANGE_DIRECTIONS = ("between", "strictly_between")
INTERVAL_DIRECTIONS = ("interval_within", "interval_strictly_within", "interval_overlaps", "interval_outside")
DIRECTIONS = (*SCALAR_POINT_DIRECTIONS, *SCALAR_RANGE_DIRECTIONS, *INTERVAL_DIRECTIONS)
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")

Bound = float | Sequence[float | None]
Observed = float | Sequence[float]


class LedgerError(ValueError):
    """An entry the ledger's rules refuse, or a chain that does not verify."""


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LedgerError(f"{label} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise LedgerError(f"{label} must be finite")
    return out


def _normalise_bound(direction: str, bound: Any) -> float | list[float | None]:
    if direction not in DIRECTIONS:
        raise LedgerError(f"direction must be one of {DIRECTIONS}")
    if direction in SCALAR_POINT_DIRECTIONS:
        return _finite_float(bound, "bound")
    if isinstance(bound, (str, bytes)) or not isinstance(bound, Sequence) or len(bound) != 2:
        raise LedgerError(f"direction {direction!r} requires a two-element [low, high] bound")
    raw_low, raw_high = bound[0], bound[1]
    if direction in SCALAR_RANGE_DIRECTIONS:
        low = _finite_float(raw_low, "bound low")
        high = _finite_float(raw_high, "bound high")
        if direction == "strictly_between" and not (low < high):
            raise LedgerError("strictly_between requires low < high")
        if direction == "between" and not (low <= high):
            raise LedgerError("between requires low <= high")
        return [low, high]
    low_opt = None if raw_low is None else _finite_float(raw_low, "bound low")
    high_opt = None if raw_high is None else _finite_float(raw_high, "bound high")
    if low_opt is None and high_opt is None:
        raise LedgerError(f"direction {direction!r} requires at least one finite bound endpoint")
    if low_opt is not None and high_opt is not None:
        if direction in ("interval_within", "interval_strictly_within") and not (low_opt < high_opt):
            raise LedgerError(f"direction {direction!r} requires a non-degenerate interval (low < high)")
        if not (low_opt <= high_opt):
            raise LedgerError(f"direction {direction!r} requires low <= high")
    return [low_opt, high_opt]


def _normalise_observed(direction: str, observed: Any) -> float | list[float]:
    if direction in INTERVAL_DIRECTIONS:
        if isinstance(observed, (str, bytes)) or not isinstance(observed, Sequence) or len(observed) != 2:
            raise LedgerError(f"direction {direction!r} requires a two-element [low, high] observed interval")
        low = _finite_float(observed[0], "observed low")
        high = _finite_float(observed[1], "observed high")
        if low > high:
            raise LedgerError("observed interval requires low <= high")
        return [low, high]
    return _finite_float(observed, "observed")


def _valid_iso_date(value: Any, label: str) -> date:
    if not isinstance(value, str):
        raise LedgerError(f"{label} must be an ISO date string")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise LedgerError(f"{label} must be a valid ISO date") from exc


@dataclass(frozen=True)
class TrackRecord:
    claims: int
    held: int
    missed: int
    pending: int
    overdue: int


class PredictionLedger:
    """Dated predictions and their outcomes, hash-chained in one file."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def verify(self) -> int:
        """Check the chain and the rules over the whole file; return the number of entries."""
        previous = GENESIS
        claims: dict[str, dict[str, Any]] = {}
        resolved: set[str] = set()
        for index, entry in enumerate(self.entries()):
            body = {k: v for k, v in entry.items() if k != "sha256"}
            if entry.get("previous") != previous or entry.get("sha256") != _digest(body):
                raise LedgerError(f"entry {index} does not continue the chain")
            previous = entry["sha256"]
            kind = entry.get("kind")
            if kind == "claim":
                claim_id = entry.get("claim_id")
                if not isinstance(claim_id, str) or not claim_id.strip():
                    raise LedgerError(f"entry {index}: missing claim_id")
                if claim_id in claims:
                    raise LedgerError(f"entry {index}: claim {claim_id} stated twice")
                direction = entry.get("direction")
                if not isinstance(direction, str):
                    raise LedgerError(f"entry {index}: invalid direction")
                _normalise_bound(direction, entry.get("bound"))
                stated_on = _valid_iso_date(entry.get("stated_on"), f"entry {index} stated_on")
                due = _valid_iso_date(entry.get("due"), f"entry {index} due")
                if due <= stated_on:
                    raise LedgerError(f"entry {index}: a prediction is due after the day it is stated")
                claims[claim_id] = entry
            elif kind == "outcome":
                claim_id = entry.get("claim_id")
                if not isinstance(claim_id, str) or claim_id not in claims or claim_id in resolved:
                    raise LedgerError(f"entry {index}: outcome without a claim, or a second outcome")
                claim = claims[claim_id]
                recorded_on = _valid_iso_date(entry.get("recorded_on"), f"entry {index} recorded_on")
                due = _valid_iso_date(claim["due"], f"entry {index} due")
                held = entry.get("held")
                if not isinstance(held, bool):
                    raise LedgerError(f"entry {index}: held must be a boolean")
                observed = _normalise_observed(claim["direction"], entry.get("observed"))
                if recorded_on < due or held is not self._held(claim, observed):
                    raise LedgerError(f"entry {index}: outcome before its due date, or a verdict the bound does not give")
                resolved.add(claim_id)
            else:
                raise LedgerError(f"entry {index}: unknown entry kind {kind!r}")
        return len(claims) + len(resolved)

    @staticmethod
    def _held(claim: dict[str, Any], observed: float | list[float]) -> bool:
        direction = claim["direction"]
        bound = claim["bound"]
        if direction in SCALAR_POINT_DIRECTIONS:
            if not isinstance(observed, float) or not isinstance(bound, (int, float)):
                raise LedgerError(f"direction {direction!r} requires scalar observed and bound")
            if direction == "at_most":
                return bool(observed <= bound)
            if direction == "at_least":
                return bool(observed >= bound)
            if direction == "below":
                return bool(observed < bound)
            return bool(observed > bound)
        if direction in SCALAR_RANGE_DIRECTIONS:
            if not isinstance(observed, float) or not isinstance(bound, list) or len(bound) != 2:
                raise LedgerError(f"direction {direction!r} requires scalar observed and two-element bound")
            if direction == "between":
                return bool(bound[0] <= observed <= bound[1])
            return bool(bound[0] < observed < bound[1])
        if direction in INTERVAL_DIRECTIONS:
            if not isinstance(observed, list) or len(observed) != 2 or not isinstance(bound, list) or len(bound) != 2:
                raise LedgerError(f"direction {direction!r} requires two-element observed and bound intervals")
            obs_low, obs_high = observed[0], observed[1]
            p_low, p_high = bound[0], bound[1]
            if direction == "interval_within":
                return bool((p_low is None or obs_low >= p_low) and (p_high is None or obs_high <= p_high))
            if direction == "interval_strictly_within":
                return bool((p_low is None or obs_low > p_low) and (p_high is None or obs_high < p_high))
            if direction == "interval_outside":
                return bool((p_low is not None and obs_high < p_low) or (p_high is not None and obs_low > p_high))
            return bool((p_low is None or obs_high >= p_low) and (p_high is None or obs_low <= p_high))
        raise LedgerError(f"unknown direction {direction!r}")

    def _append(self, body: dict[str, Any]) -> dict[str, Any]:
        self.verify()
        existing = self.entries()
        body = {**body, "previous": existing[-1]["sha256"] if existing else GENESIS}
        entry = {**body, "sha256": _digest(body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def claim(self, claim_id: str, *, law: str, predicts: str, data_source: str, score: str, direction: str,
              bound: Bound, stated_on: date, due: date, evidence: str = "") -> dict[str, Any]:
        """State a prediction. ``score`` names what will be computed; it holds if ``observed`` meets ``direction`` ``bound``."""
        self.verify()
        normalised_bound = _normalise_bound(direction, bound)
        if due <= stated_on:
            raise LedgerError("a prediction is due after the day it is stated")
        if any(e["kind"] == "claim" and e["claim_id"] == claim_id for e in self.entries()):
            raise LedgerError(f"claim {claim_id} is already stated and cannot be restated")
        if not all(str(v).strip() for v in (claim_id, law, predicts, data_source, score)):
            raise LedgerError("a claim names its law, what it predicts, its data source and its score")
        return self._append({"kind": "claim", "claim_id": claim_id, "law": law, "predicts": predicts,
                             "data_source": data_source, "score": score, "direction": direction,
                             "bound": normalised_bound, "stated_on": stated_on.isoformat(),
                             "due": due.isoformat(), "evidence": evidence})

    def resolve(self, claim_id: str, *, observed: Observed, data_sha256: str, recorded_on: date,
                note: str = "") -> dict[str, Any]:
        """Record the outcome of a claim. Whether it held follows from the claim's own bound."""
        self.verify()
        entries = self.entries()
        claim = next((e for e in entries if e["kind"] == "claim" and e["claim_id"] == claim_id), None)
        if claim is None:
            raise LedgerError(f"no claim {claim_id}")
        if any(e["kind"] == "outcome" and e["claim_id"] == claim_id for e in entries):
            raise LedgerError(f"claim {claim_id} already has its outcome")
        if recorded_on.isoformat() < claim["due"]:
            raise LedgerError(f"claim {claim_id} is due {claim['due']}; an outcome cannot be recorded before")
        if len(data_sha256) != 64 or not all(ch in _HEX_CHARS for ch in data_sha256):
            raise LedgerError("an outcome names the SHA-256 of the data it was scored on")
        normalised_observed = _normalise_observed(claim["direction"], observed)
        return self._append({"kind": "outcome", "claim_id": claim_id, "observed": normalised_observed,
                             "held": self._held(claim, normalised_observed), "data_sha256": data_sha256,
                             "recorded_on": recorded_on.isoformat(), "note": note})

    def track_record(self, today: date) -> TrackRecord:
        """Held, missed, pending and overdue claims as of ``today``."""
        entries = self.entries()
        outcomes = {e["claim_id"]: e for e in entries if e["kind"] == "outcome"}
        claims = [e for e in entries if e["kind"] == "claim"]
        open_claims = [c for c in claims if c["claim_id"] not in outcomes]
        overdue = sum(c["due"] < today.isoformat() for c in open_claims)
        return TrackRecord(claims=len(claims), held=sum(o["held"] for o in outcomes.values()),
                           missed=sum(not o["held"] for o in outcomes.values()),
                           pending=len(open_claims) - overdue, overdue=overdue)
