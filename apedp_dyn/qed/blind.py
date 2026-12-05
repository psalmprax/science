"""Development-only input boundary for blinded equation-discovery experiments.

This is an API/data-transfer boundary, not a security sandbox against arbitrary
malicious Python running in the same interpreter. Untrusted external proposers
must be run in a separate process/container with only this DTO serialized in.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

from .objective import SupportObjective


_PROBLEM_ID = re.compile(r"^blind-[A-Za-z0-9][A-Za-z0-9._-]{0,57}$")


@dataclass(frozen=True, slots=True)
class DevelopmentOnlyTask:
    """Immutable proposer-facing view containing development data only.

    Deliberately absent: holdout observations/targets, planted support and
    coefficients, task seed, generating-family label, derivation, or a reference
    to the evaluator's original DiscoveryTask.
    """

    problem_id: str
    library: Any
    dev_states: np.ndarray
    dev_target: np.ndarray
    dt: float
    penalty: float
    budget: int

    def __post_init__(self) -> None:
        if not isinstance(self.problem_id, str) or not _PROBLEM_ID.fullmatch(self.problem_id):
            raise ValueError("problem_id must be an opaque identifier of at most 64 safe characters")
        states = np.array(self.dev_states, dtype=float, copy=True)
        target = np.array(self.dev_target, dtype=float, copy=True).reshape(-1)
        if states.ndim != 2 or states.shape[0] < 2 or states.shape[1] < 1:
            raise ValueError("dev_states must be a finite matrix with at least two rows")
        if target.shape != (states.shape[0],):
            raise ValueError("dev_target must have one finite value per development row")
        if not np.all(np.isfinite(states)) or not np.all(np.isfinite(target)):
            raise ValueError("development observations and targets must be finite")
        if not math.isfinite(float(self.dt)) or float(self.dt) <= 0.0:
            raise ValueError("dt must be finite and positive")
        if not math.isfinite(float(self.penalty)) or float(self.penalty) < 0.0:
            raise ValueError("penalty must be finite and non-negative")
        if isinstance(self.budget, bool) or not isinstance(self.budget, int) or self.budget < 1:
            raise ValueError("budget must be a positive integer")
        if len(self.library) < 1:
            raise ValueError("library must contain at least one term")

        # Copying severs the view from mutable evaluator-owned arrays. Read-only
        # flags prevent accidental in-place changes by ordinary proposer code.
        states.setflags(write=False)
        target.setflags(write=False)
        object.__setattr__(self, "dev_states", states)
        object.__setattr__(self, "dev_target", target)
        object.__setattr__(self, "dt", float(self.dt))
        object.__setattr__(self, "penalty", float(self.penalty))

    @classmethod
    def from_discovery_task(
        cls,
        task: Any,
        *,
        problem_id: str,
    ) -> "DevelopmentOnlyTask":
        """Create a detached view; never retain the evaluator task itself."""
        return cls(
            problem_id=problem_id,
            library=task.library,
            dev_states=task.dev_states,
            dev_target=task.dev_target,
            dt=task.dt,
            penalty=task.penalty,
            budget=task.budget,
        )

    def objective(self, *, budget: int | None = None) -> SupportObjective:
        """Create a fresh fit-budgeted objective using development rows only."""
        resolved_budget = self.budget if budget is None else budget
        return SupportObjective(
            self.library,
            self.library.design_matrix(self.dev_states),
            self.dev_target,
            penalty=self.penalty,
            budget=resolved_budget,
        )

    def render(self, support: Any, coefficients: Any) -> str:
        """Render a candidate using the public term library."""
        return self.library.render(support, coefficients)


__all__ = ["DevelopmentOnlyTask"]
