"""The template engine with the referee's structure guard on by default.

Status: experimental

PREREG-REFEREE-STRUCTURE-2026-11 fixed in advance what would follow if its
first two expectations held: Guard 3 (``epistemic/structure_guard.py``) becomes
the default for the template engine. They held (SRBench, run once: 3 of 113
promotions not accurate against 160 of 268 without the guard; 71 of the 72
correct held-out promotions kept; ``preregistration/RESULT-REFEREE-STRUCTURE-2026-11.md``).

The sentence named the default of ``L2DiscoveryEngine.discover``. That method
lives in ``discovery_l2/l2_engine.py``, which the same preregistration froze by
digest, so it is not edited. ``GuardedL2DiscoveryEngine`` is the engine with
the default changed, and callers are moved to it one at a time, each with its
tests run and every changed verdict examined.

**Which callers.** The guard's test is a permutation test: it is exact when the
rows are exchangeable under the true law, which holds for independent draws and
for rows whose only error is independent noise. It does not hold for targets
made by differentiating one trajectory, where neighbouring errors are shared;
there the guard would refuse true laws for the structure of the differencing
error. Such callers stay on ``L2DiscoveryEngine`` until the guard has been
measured on their kind of rows. ``docs/SYSTEM_FLAWS_AUDIT.md`` (M-10) lists who
has moved and who has not.

Passing ``structure_rule=False`` gives the frozen engine's behaviour exactly.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from apedp_dyn.discovery_l2.dimensional_types import Dimension

from apedp_dyn.discovery_l2.l2_engine import L2DiscoveryEngine, L2DiscoveryResult
from apedp_dyn.epistemic.adjudicate import DataOrigin


class GuardedL2DiscoveryEngine(L2DiscoveryEngine):
    """``L2DiscoveryEngine`` whose ``discover`` applies the structure guard unless told not to."""

    def discover(
        self,
        X: Mapping[str, np.ndarray],
        Y: np.ndarray,
        dimensions: Mapping[str, Dimension],
        target_dimension: Dimension,
        t: np.ndarray | None = None,
        target_name: str = "Y",
        noise_sigma: float | None = None,
        train_ratio: float = 0.5,
        bootstrap: bool = False,
        data_origin: str = DataOrigin.SIMULATION,
        fit_intercept: bool = False,
        seed: int = 42,
        X_holdout: Mapping[str, np.ndarray] | None = None,
        Y_holdout: np.ndarray | None = None,
        coefficient_synthesis: bool = False,
        structure_rule: bool = True,
    ) -> L2DiscoveryResult:
        return super().discover(
            X, Y, dimensions, target_dimension, t=t, target_name=target_name,
            noise_sigma=noise_sigma, train_ratio=train_ratio, bootstrap=bootstrap,
            data_origin=data_origin, fit_intercept=fit_intercept, seed=seed,
            X_holdout=X_holdout, Y_holdout=Y_holdout,
            coefficient_synthesis=coefficient_synthesis, structure_rule=structure_rule,
        )
