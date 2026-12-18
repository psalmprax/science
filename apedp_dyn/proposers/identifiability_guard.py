"""Optional fail-closed wrapper for adversarial identifiability checks.

Status: experimental; not on the default route and never a promotion authority.

The wrapper treats the certifier as a bounded proposal filter. A candidate is
forwarded only when the enabled certifier pillars actually complete at least
one eligible comparison and find no refuting rival within their tested scope.
Constructive refutation and insufficient evidence both withhold the candidate,
but remain distinct in the run ledger. This is not a uniqueness theorem or
independent scientific confirmation.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from apedp_dyn.discovery_l2 import adversarial_identifiability as identifiability
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase


class IdentifiabilityGuardProposer(ProposerBase):
    """Filter candidates using bounded rival checks; never accept or promote laws."""

    def __init__(
        self,
        inner: ProposerBase,
        *,
        config: identifiability.CertifierConfig | None = None,
        target_col: str = "__target__",
        max_peer_candidates: int = 64,
    ) -> None:
        if not isinstance(inner, ProposerBase):
            raise TypeError("inner must implement ProposerBase")
        if not isinstance(target_col, str) or not target_col:
            raise ValueError("target_col must be a non-empty string")
        if (
            isinstance(max_peer_candidates, bool)
            or not isinstance(max_peer_candidates, int)
            or max_peer_candidates < 1
        ):
            raise ValueError("max_peer_candidates must be a positive integer")
        self._inner = inner
        self._config = config or identifiability.CertifierConfig()
        self._target_col = target_col
        self._max_peer_candidates = max_peer_candidates
        self.last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "adversarial_identifiability_guard"

    def fit_and_propose(
        self,
        train_data: Any,
        target_col: str | None = None,
        guesses: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Sequence[CandidateProposal]:
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        if target not in frame.columns:
            raise ValueError(f"target column {target!r} is missing")
        names = [column for column in frame.columns if column != target]
        if not names or not all(isinstance(name, str) and name for name in names):
            raise ValueError("feature columns must be non-empty strings")
        try:
            X = frame[names].to_numpy(dtype=float)
            y = frame[target].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("features and target must contain numeric values") from exc
        if (
            X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) < 3
            or not np.all(np.isfinite(X)) or not np.all(np.isfinite(y))
        ):
            raise ValueError("features and target must be aligned, finite, and have at least three rows")

        proposals = list(self._inner.fit_and_propose(
            frame, target_col=target, guesses=guesses, **kwargs
        ))
        typed = [item for item in proposals if isinstance(item, CandidateProposal)]
        peer_formulas = [
            {"law": item.formula, "source": "competing_search_proposal"}
            for item in typed
        ]
        ranges = [
            (float(np.min(X[:, index])), float(np.max(X[:, index])))
            for index in range(X.shape[1])
        ]

        kept: list[CandidateProposal] = []
        counts: Counter[str] = Counter()
        decisions: list[dict[str, Any]] = []
        for proposal in proposals:
            if not isinstance(proposal, CandidateProposal):
                counts[identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE] += 1
                decisions.append({
                    "candidate_id": "",
                    "status": identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE,
                    "reason": "inner proposer returned an invalid object",
                })
                continue
            peers = [
                candidate for candidate in peer_formulas
                if candidate["law"] != proposal.formula
            ][: self._max_peer_candidates]
            try:
                certificate = identifiability.certify_identifiability(
                    proposal.formula,
                    names,
                    X,
                    y,
                    candidates=peers,
                    ranges=ranges,
                    config=self._config,
                )
                status = certificate.status
                reason = certificate.reason
                rivals_tested = certificate.rivals_tested
                cert_summary = certificate.as_dict()
            except Exception as exc:  # noqa: BLE001 - a broken optional check must fail closed
                status = identifiability.ABSTAINED_INSUFFICIENT_EVIDENCE
                reason = f"identifiability check failed ({type(exc).__name__})"
                rivals_tested = 0
                cert_summary = {
                    "law": proposal.formula,
                    "certified": False,
                    "status": status,
                    "reason": reason,
                    "rivals_tested": 0,
                    "refuting_count": 0,
                }

            counts[status] += 1
            decisions.append({
                "candidate_id": str(proposal.candidate_id)[:96],
                "status": status,
                "reason": reason,
                "rivals_tested": int(rivals_tested),
            })
            if (
                status != identifiability.NO_REFUTING_RIVAL_FOUND_WITHIN_TESTED_SCOPE
                or not cert_summary.get("certified", False)
                or rivals_tested < 1
            ):
                continue

            metadata = dict(proposal.metadata or {})
            metadata["adversarial_identifiability_guard"] = {
                "version": 1,
                "status": status,
                "reason": reason,
                "rivals_tested": int(rivals_tested),
                "certificate": cert_summary,
                "scope": "enabled pillars and sampled wider-domain rows only",
                "acceptance_authority": False,
                "independent_confirmation_required": True,
            }
            kept.append(replace(proposal, metadata=metadata))

        self.last_run = {
            "status": "PROPOSALS_FILTERED",
            "proposer_id": self.proposer_id,
            "received": len(proposals),
            "valid_proposals": len(typed),
            "kept": len(kept),
            "withheld": len(proposals) - len(kept),
            "status_counts": dict(sorted(counts.items())),
            "decisions": decisions[:100],
            "decisions_truncated": max(0, len(decisions) - 100),
            "acceptance_authority": False,
        }
        return kept


def identifiability_guard_search_stage(
    budget_seconds: float,
    *,
    config: identifiability.CertifierConfig | None = None,
    cores: int | None = None,
    seed: int = 0,
    use_views: bool = True,
    vocabulary: str = "fair",
    candidate_cap: int = 32,
    archive_cap: int = 24,
    max_peer_candidates: int = 64,
) -> tuple[ProposerBase, str]:
    """Build the opt-in search portfolio followed by a fail-closed rival guard."""
    from apedp_dyn.proposers.quality_diversity_stage import quality_diversity_search_stage

    proposer, label = quality_diversity_search_stage(
        budget_seconds,
        cores=cores,
        seed=seed,
        use_views=use_views,
        vocabulary=vocabulary,
        candidate_cap=candidate_cap,
        archive_cap=archive_cap,
    )
    guarded = IdentifiabilityGuardProposer(
        proposer,
        config=config,
        max_peer_candidates=max_peer_candidates,
    )
    return guarded, f"{label} + fail-closed identifiability guard (experimental; no promotion authority)"
