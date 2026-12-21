"""Candidate Trial Ledger & Deflated Sharpe Ratio (DSR) Accounting.

Implements rigorous multiple-testing control across all competing hypothesis proposers
per Bailey & López de Prado (2014), "The Deflated Sharpe Ratio: Correcting for Selection
Bias, Backtest Overfitting, and Non-Normality", Journal of Portfolio Management.

Maintains an immutable trial ledger recording every attempted candidate to prevent
selection-bias-induced false discoveries.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from apedp_referee.canonical_spec import DSR_THRESHOLD
from apedp_referee.experiment_ledger import LedgerIntegrityError

EULER_MASCHERONI = 0.57721566490153286
_TRIAL_CHAIN_GENESIS = "GENESIS"


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _chain_step(prev_hash: str, payload: dict[str, Any]) -> str:
    return hashlib.sha256(f"{prev_hash}\n{_canonical_json(payload)}".encode()).hexdigest()


def _validate_annualization_factor(value: float | None, *, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError("annualization_factor must be a positive finite number, got None")
    if isinstance(value, bool) or not (np.isfinite(value) and value > 0.0):
        raise ValueError(
            f"annualization_factor must be a positive finite number, got {value!r}"
        )
    return float(value)


@dataclass(frozen=True)
class CandidateTrialRecord:
    """Immutable audit record for one candidate evaluation in the trial family."""
    candidate_id: str
    proposer_id: str
    formula: str
    strategy_archetype: str
    in_sample_sharpe: float
    in_sample_skew: float
    in_sample_kurt: float
    n_bars: int
    status: str
    timestamp: str
    metadata: dict[str, Any]
    # In-sample statistic the search actually selected on. For strategy
    # searches this is the Sharpe ratio (DSR applies); for equation-discovery
    # searches it is the in-sample loss (lower is better) and DSR does NOT
    # apply -- the field exists so the selection metric is never ambiguous.
    selection_statistic: float | None = None
    # Periods a year behind ``in_sample_sharpe``: 1 for a Sharpe ratio per period, 252 for one annualised from daily
    # returns. ``None`` on records written before 28 November 2026 and by callers that do not say: such a record is
    # taken to be in the units of the Sharpe ratio it is later compared with, as every record was until then, and
    # is counted as unstated in the result. Stated so that a ratio per period is never set beside an annualised one.
    annualization_factor: float | None = None


class CandidateTrialLedger:
    """Immutable audit ledger tracking candidate evaluations across all proposers."""

    def __init__(
        self,
        persistence_path: Path | str | None = None,
        head_marker: bool = True,
    ):
        self._records: list[CandidateTrialRecord] = []
        self._persistence_path = Path(persistence_path) if persistence_path else None
        self._head_marker = bool(head_marker)
        if self._persistence_path is not None:
            if self._persistence_path.is_file():
                self._load_from_disk()
            elif self._head_marker and self._head_path().is_file():
                raise LedgerIntegrityError(
                    f"Trial ledger {self._persistence_path} is missing while its head marker "
                    f"{self._head_path()} is present."
                )

    @classmethod
    def from_env(cls, filename: str = "trial_ledger.jsonl") -> CandidateTrialLedger:
        """Initialize trial ledger using persistent storage path configured by notebook/cloud runtime adapter."""
        from apedp_referee._host import ledger_path
        return cls(persistence_path=ledger_path(filename))

    def _head_path(self) -> Path:
        assert self._persistence_path is not None
        return self._persistence_path.with_name(self._persistence_path.name + ".head")

    def _read_head_marker(self) -> tuple[int, int, str] | None:
        head_path = self._head_path()
        if not self._head_marker or not head_path.is_file():
            return None
        try:
            payload = json.loads(head_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("head marker must be a JSON object")
            size_bytes = payload["size_bytes"]
            line_count = payload["line_count"]
            head_hash = payload["head_hash"]
            if (
                isinstance(size_bytes, bool)
                or not isinstance(size_bytes, int)
                or size_bytes < 0
                or isinstance(line_count, bool)
                or not isinstance(line_count, int)
                or line_count < 0
                or not isinstance(head_hash, str)
                or len(head_hash) != 64
                or any(ch not in "0123456789abcdef" for ch in head_hash.lower())
            ):
                raise ValueError("malformed head marker fields")
            return size_bytes, line_count, head_hash
        except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
            raise LedgerIntegrityError(f"Trial ledger head marker {head_path} is unreadable.") from exc

    def _write_head_locked(self, size_bytes: int, line_count: int, head_hash: str) -> None:
        if not self._head_marker:
            return
        head_path = self._head_path()
        tmp_path = head_path.with_name(head_path.name + ".tmp")
        encoded = json.dumps(
            {
                "size_bytes": int(size_bytes),
                "line_count": int(line_count),
                "head_hash": head_hash,
            },
            separators=(",", ":"),
        )
        with open(tmp_path, "w", encoding="utf-8") as tmp_f:
            tmp_f.write(encoded)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, head_path)

    def _read_verified_entries_locked(
        self, file_obj: Any
    ) -> tuple[list[CandidateTrialRecord], str]:
        """Parse every line, verify the rolling hash chain against ``.head``, and return (records, tail_hash)."""
        records: list[CandidateTrialRecord] = []
        link = _TRIAL_CHAIN_GENESIS
        offset = 0
        count = 0
        known = {f.name for f in fields(CandidateTrialRecord)}
        marker = self._read_head_marker()
        file_obj.seek(0)
        try:
            for line_number, line in enumerate(file_obj, start=1):
                offset += len(line.encode("utf-8"))
                raw = line.rstrip("\n")
                if not raw.strip():
                    continue
                try:
                    d = json.loads(raw)
                except ValueError as exc:
                    raise LedgerIntegrityError(
                        f"Trial ledger {self._persistence_path} line {line_number} is not valid JSON."
                    ) from exc
                if not isinstance(d, dict):
                    raise LedgerIntegrityError(
                        f"Trial ledger {self._persistence_path} line {line_number} is not a JSON object."
                    )
                link = _chain_step(link, d)
                count += 1
                try:
                    rec = CandidateTrialRecord(**{k: v for k, v in d.items() if k in known})
                except (TypeError, ValueError) as exc:
                    raise LedgerIntegrityError(
                        f"Trial ledger {self._persistence_path} line {line_number} is malformed."
                    ) from exc
                records.append(rec)
        except UnicodeDecodeError as exc:
            raise LedgerIntegrityError(
                f"Trial ledger {self._persistence_path} contains unreadable non-UTF-8 bytes."
            ) from exc

        if marker is not None and (offset != marker[0] or count != marker[1] or link != marker[2]):
            raise LedgerIntegrityError(
                f"Trial ledger {self._persistence_path} hash chain mismatch against recorded head "
                f"({marker[2][:12]}… at {marker[1]} records / {marker[0]} bytes; "
                f"observed {count} records / {offset} bytes)."
            )
        return records, link

    @property
    def head_hash(self) -> str | None:
        """Rolling SHA-256 chain hash of the newest persisted trial entry, or None."""
        if self._persistence_path is None:
            return None
        if not self._persistence_path.is_file():
            if self._head_marker and self._head_path().is_file():
                raise LedgerIntegrityError(
                    f"Trial ledger {self._persistence_path} is missing while its head marker "
                    f"{self._head_path()} is present."
                )
            return None
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows-only path
            fcntl = None  # type: ignore[assignment]
        with open(self._persistence_path, encoding="utf-8", newline="") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                _records, link = self._read_verified_entries_locked(f)
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return None if link == _TRIAL_CHAIN_GENESIS else link

    def record_trial(
        self,
        candidate_id: str,
        proposer_id: str,
        formula: str,
        strategy_archetype: str,
        in_sample_sharpe: float,
        returns: np.ndarray | None = None,
        in_sample_skew: float = 0.0,
        in_sample_kurt: float = 3.0,
        n_bars: int = 0,
        status: str = "EVALUATED",
        metadata: dict[str, Any] | None = None,
        selection_statistic: float | None = None,
        annualization_factor: float | None = None,
    ) -> CandidateTrialRecord:
        """Record an attempted hypothesis evaluation in the ledger.

        ``annualization_factor`` states the units of ``in_sample_sharpe`` (periods a year; 1 for per period).
        """
        validated_ann = _validate_annualization_factor(annualization_factor, allow_none=True)
        if returns is not None and len(returns) > 3:
            r = np.asarray(returns, dtype=float)
            r = r[np.isfinite(r)]
            n_bars = len(r)
            if n_bars > 3:
                std_r = float(np.std(r))
                scale_r = float(np.mean(np.abs(r)))
                if np.isfinite(std_r) and std_r > 1e-15 * scale_r and float(np.ptp(r)) > 0.0:
                    z = (r - float(np.mean(r))) / std_r
                    skew_val = float(stats.skew(z))
                    kurt_val = float(stats.kurtosis(z, fisher=False))  # Pearson kurtosis (normal=3.0)
                    if np.isfinite(skew_val) and np.isfinite(kurt_val):
                        in_sample_skew = skew_val
                        in_sample_kurt = kurt_val

        record = CandidateTrialRecord(
            candidate_id=candidate_id,
            proposer_id=proposer_id,
            formula=formula,
            strategy_archetype=strategy_archetype,
            in_sample_sharpe=float(in_sample_sharpe),
            in_sample_skew=float(in_sample_skew),
            in_sample_kurt=max(float(in_sample_kurt), 1.0),
            n_bars=int(n_bars),
            status=status,
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            metadata=metadata or {},
            selection_statistic=selection_statistic,
            annualization_factor=validated_ann,
        )

        if self._persistence_path:
            self._persistence_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                import fcntl
                assert fcntl.flock is not None
            except ImportError:  # pragma: no cover - Windows-only path
                fcntl = None  # type: ignore[assignment]
            with open(self._persistence_path, "a+", encoding="utf-8", newline="") as f:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    existing, prev_link = self._read_verified_entries_locked(f)
                    payload = asdict(record)
                    new_link = _chain_step(prev_link, payload)
                    f.seek(0, os.SEEK_END)
                    f.write(json.dumps(payload) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    self._write_head_locked(
                        os.fstat(f.fileno()).st_size,
                        len(existing) + 1,
                        new_link,
                    )
                    self._records = [*existing, record]
                finally:
                    if fcntl is not None:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        else:
            self._records.append(record)

        return record

    @property
    def is_persistent(self) -> bool:
        """True when trials are journaled to disk and survive this process.

        An in-memory ledger starts every run at zero trials, so a Deflated
        Sharpe Ratio computed from it charges only the current run's search.
        """
        return self._persistence_path is not None

    @property
    def trial_count(self) -> int:
        """Total number of attempted hypotheses evaluated in this trial family."""
        return len(self._records)

    @staticmethod
    def _is_equation_discovery_record(record: CandidateTrialRecord) -> bool:
        """True for equation-discovery records whose selection metric is not a strategy Sharpe."""
        return record.strategy_archetype.strip().lower() == "equation_discovery" or (
            record.selection_statistic is not None
            and record.in_sample_sharpe == 0.0
            and "selection_metric" in record.metadata
        )

    def _strategy_records(self) -> list[CandidateTrialRecord]:
        return [r for r in self._records if not self._is_equation_discovery_record(r)]

    @staticmethod
    def _search_group_and_pool(record: CandidateTrialRecord) -> tuple[str, int]:
        """Return the search-group id and declared pool size for a trial record.

        ``selection_pool_size`` is the number of candidates the proposer
        searched over before emitting this one. Invalid values fail closed
        rather than silently weakening multiplicity accounting.
        """
        raw_pool = record.metadata.get("selection_pool_size", 1)
        try:
            pool = int(raw_pool)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid selection_pool_size {raw_pool!r} for candidate "
                f"{record.candidate_id}: must be an integer >= 1"
            ) from exc
        if pool < 1:
            raise ValueError(
                f"Invalid selection_pool_size {pool} for candidate "
                f"{record.candidate_id}: must be >= 1"
            )
        group = str(record.metadata.get("search_id") or record.candidate_id)
        return group, pool

    @classmethod
    def _effective_count_for(cls, records: list[CandidateTrialRecord]) -> int:
        recorded: dict[str, int] = {}
        declared: dict[str, int] = {}
        for record in records:
            group, pool = cls._search_group_and_pool(record)
            recorded[group] = recorded.get(group, 0) + 1
            declared[group] = max(declared.get(group, 1), pool)
        return int(sum(max(recorded[group], declared[group]) for group in recorded))

    @property
    def effective_trial_count(self) -> int:
        """Selection-adjusted strategy trial multiplicity including disclosed search pools.

        Excludes equation-discovery trials (whose selection metric is loss/R^2
        rather than Sharpe) so they do not inflate strategy DSR ``n_trials``.
        Each recorded strategy candidate contributes at least one attempt;
        records sharing a ``search_id`` form one search group contributing
        ``max(recorded_candidates, declared selection_pool_size)`` trials.
        """
        return self._effective_count_for(self._strategy_records())

    def dsr_with_selection_adjustment(
        self,
        observed_sharpe: float,
        n_bars: int,
        skewness: float = 0.0,
        kurtosis: float = 3.0,
        annualization_factor: float = 1.0,
    ) -> dict[str, Any]:
        """Compute DSR with the ledger's selection-adjusted strategy trial multiplicity.

        Reloads persisted trials from disk under ``LOCK_SH`` before computing
        multiplicity so concurrent workers' trials are never missed.
        """
        validated_ann = _validate_annualization_factor(annualization_factor)
        assert validated_ann is not None
        if self._persistence_path is not None:
            if self._persistence_path.is_file():
                self._load_from_disk()
            elif self._head_marker and self._head_path().is_file():
                raise LedgerIntegrityError(
                    f"Trial ledger {self._persistence_path} is missing while its head marker "
                    f"{self._head_path()} is present."
                )
        if not self._records:
            raise ValueError("cannot compute selection-adjusted DSR with an empty trial ledger")
        strategy_records = self._strategy_records()
        if not strategy_records:
            raise ValueError(
                "cannot compute selection-adjusted DSR: trial ledger contains no strategy trials"
            )
        # The trials' Sharpe ratios are brought to the units of the observed one before their spread is taken
        # (a ratio scales with the square root of the periods a year). Until 28 November 2026 a record carried no
        # units, and a ledger of per-period ratios set beside an annualised observed ratio deflated it by far too
        # little (outside audit of 27 November). Records that state no units are used as they are, as before.
        _mean_sr, var_trials = self.get_sharpe_distribution(validated_ann)
        effective = self._effective_count_for(strategy_records)
        naive_count = len(strategy_records)
        result = compute_deflated_sharpe_ratio(
            observed_sharpe=observed_sharpe,
            n_trials=effective,
            var_trials=var_trials,
            n_bars=n_bars,
            skewness=skewness,
            kurtosis=kurtosis,
            annualization_factor=validated_ann,
        )
        result["n_trials"] = effective
        result["naive_trial_count"] = naive_count
        result["hidden_trials"] = max(0, effective - naive_count)
        # Disclosed with the number rather than left to the caller to know: an
        # in-memory ledger has no memory of earlier runs' searches.
        result["ledger_persistent"] = self.is_persistent
        result["trial_sharpe_units"] = self.sharpe_units(validated_ann)
        return result

    def _in_the_sharpe_distribution(self) -> list[CandidateTrialRecord]:
        return [
            r
            for r in self._records
            if np.isfinite(r.in_sample_sharpe) and not self._is_equation_discovery_record(r)
        ]

    def sharpe_units(self, annualization_factor: float) -> dict[str, int]:
        """How many of the trials behind the Sharpe spread state the observed ratio's units, state others (and were
        converted), or state none."""
        validated_ann = _validate_annualization_factor(annualization_factor)
        assert validated_ann is not None
        used = self._in_the_sharpe_distribution()
        same = sum(r.annualization_factor is not None and np.isclose(r.annualization_factor, validated_ann) for r in used)
        unstated = sum(r.annualization_factor is None for r in used)
        return {"stated_and_the_same": int(same), "stated_and_converted": len(used) - int(same) - int(unstated), "unstated": int(unstated)}

    def get_records(self) -> list[CandidateTrialRecord]:
        return list(self._records)

    def get_sharpe_distribution(self, annualization_factor: float | None = None) -> tuple[float, float]:
        """Compute (mean, variance) of Sharpe ratios across strategy candidates.

        With ``annualization_factor``, a record that states other units is converted to it first; without it, and
        for a record that states none, the recorded ratio is used as it is.
        """
        validated_ann = _validate_annualization_factor(annualization_factor, allow_none=True)
        if not self._records:
            return 0.0, 0.0

        def in_units(record: CandidateTrialRecord) -> float:
            stated = record.annualization_factor
            if validated_ann is None or stated is None:
                return float(record.in_sample_sharpe)
            return float(record.in_sample_sharpe) * float(np.sqrt(validated_ann / stated))

        vals = [in_units(r) for r in self._in_the_sharpe_distribution()]
        if not vals:
            return 0.0, 0.0
        srs = np.array(vals, dtype=float)
        mean_sr = float(np.mean(srs))
        var_sr = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0
        return mean_sr, var_sr

    def get_selection_distribution(self) -> tuple[float, float]:
        """Compute (mean, variance) of selection_statistic across equation-discovery records."""
        vals = [
            float(r.selection_statistic)
            for r in self._records
            if r.selection_statistic is not None and np.isfinite(r.selection_statistic)
        ]
        if not vals:
            return 0.0, 0.0
        arr = np.array(vals, dtype=float)
        mean_s = float(np.mean(arr))
        var_s = float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0
        return mean_s, var_s

    def _load_from_disk(self) -> None:
        assert self._persistence_path is not None
        try:
            import fcntl
        except ImportError:  # pragma: no cover - Windows-only path
            fcntl = None  # type: ignore[assignment]
        with open(self._persistence_path, encoding="utf-8", newline="") as f:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                records, _link = self._read_verified_entries_locked(f)
            finally:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        self._records = records


def compute_expected_max_sharpe(n_trials: int, var_trials: float, min_var: float = 1e-4) -> float:
    """Expected maximum Sharpe ratio under the null hypothesis of uninformative search.

    E[max_N SR] ≈ σ_trials * ((1 - γ) * Φ^(-1)(1 - 1/N) + γ * Φ^(-1)(1 - 1/(N*e)))
    using Bailey & López de Prado (2014) closed-form asymptotic approximation.
    """
    if isinstance(min_var, bool) or not np.isfinite(min_var) or min_var < 0.0:
        raise ValueError(f"min_var must be a non-negative finite number, got {min_var!r}")

    if n_trials <= 1:
        return 0.0

    if not np.isfinite(var_trials) or var_trials < 0.0:
        var_trials = 0.0

    # Ensure trial multiplicity is not bypassed when identical/constant trials are submitted
    effective_var = max(float(var_trials), float(min_var)) if min_var > 0.0 else float(var_trials)
    if not np.isfinite(effective_var) or effective_var <= 0.0:
        return 0.0

    sigma_sr = np.sqrt(effective_var)
    expected_z = (1.0 - EULER_MASCHERONI) * stats.norm.ppf(1.0 - 1.0 / n_trials) + \
                 EULER_MASCHERONI * stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(sigma_sr * expected_z)


def compute_deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    var_trials: float,
    n_bars: int,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    annualization_factor: float = 1.0,
) -> dict[str, Any]:
    """Compute Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR).

    Args:
        observed_sharpe: Estimated Sharpe ratio of the candidate.
        n_trials: Total number of hypothesis trials attempted across all proposers.
        var_trials: Variance of Sharpe ratios across the trial family.
        n_bars: Sample length (number of periodic returns).
        skewness: Estimated skewness of returns (γ_3).
        kurtosis: Estimated Pearson kurtosis of returns (γ_4, normal=3.0).
        annualization_factor: Factor to de-annualize SR for estimation error math.

    Returns:
        dict containing:
          - dsr: Deflated Sharpe Ratio probability ∈ [0, 1]
          - p_value: Probability that observed SR is explained by search multiplicity
          - expected_max_sr: Threshold hurdle accounting for trial multiplicity
          - se_sharpe: Standard error of the Sharpe ratio under non-normality
          - is_significant: True if DSR >= 0.95 (p < 0.05)
    """
    validated_ann = _validate_annualization_factor(annualization_factor)
    assert validated_ann is not None

    if n_bars <= 2:
        return {
            "dsr": 0.0,
            "p_value": 1.0,
            "expected_max_sr": 0.0,
            "se_sharpe": 1.0,
            "is_significant": False,
        }

    # Standardize to per-period units for standard error derivation
    sqrt_ann = float(np.sqrt(validated_ann))
    sr_period = observed_sharpe / sqrt_ann

    # Asymptotic standard error of Sharpe estimator under Mertens (2002) non-normality
    kurt = max(kurtosis, 1.0)
    denom_var = (1.0 - skewness * sr_period + (kurt - 1.0) / 4.0 * (sr_period ** 2))
    denom_var = max(denom_var, 1e-8)
    se_sr_period = np.sqrt(denom_var / (n_bars - 1.0))
    se_sr_annual = float(se_sr_period * sqrt_ann)

    # Expected max SR under null (scale per-period min_var floor linearly with annualization_factor)
    exp_max_sr = compute_expected_max_sharpe(
        n_trials,
        var_trials,
        min_var=1e-4 * validated_ann,
    )

    # Deflated Sharpe test statistic
    z_stat = (observed_sharpe - exp_max_sr) / max(se_sr_annual, 1e-12 * sqrt_ann)
    dsr = float(stats.norm.cdf(z_stat))
    p_val = float(1.0 - dsr)

    return {
        "dsr": dsr,
        "p_value": p_val,
        "expected_max_sr": exp_max_sr,
        "se_sharpe": se_sr_annual,
        "is_significant": bool(dsr >= DSR_THRESHOLD),
    }
