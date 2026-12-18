"""The route in force, with one change: a law its last checks put in the place of the one taken is not reported.

Status: experimental

**Not in force. Not tested blind.** The route in force is ``vouched_route_v2``. The plan for its blind test
(``preregistration/PREREG-NO-SWITCH-2026-11.md``), which the owner asked for on 30 November 2026, was reviewed cold
by an outside reviewer and frozen that evening; this file is frozen with it (``preregistration/DIGEST-NO-SWITCH.json``).
The run waits for the reviewer's laws.

**What changes.** When the law the route took fails one of the last checks' tests, the frozen checks
(``vouching_v2.vouch``) report instead the smallest other law of its class that passed: the switch. Here nothing is
reported then, and the law the checks would have reported is kept as ``tentative_law``, with the reason. Every other
reading is the route in force's, unchanged: the same law or the same refusal.

**Why.** Behind the product's search, on 216 development tables in two runs (29 and 30 November), the switch
reported 28 laws: 15 wrong by the owner's counting of 29 November, 10 accurate beyond the table without being the
law, 3 the law itself (``benchmarks/search_repairs/dev_run1.json``, ``benchmarks/edge_rows/dev_run1.json``). The
law that failed a test was, more often than not, replaced by an approximation. Those tables were chosen for being
hard, and the change was thought of on them, so this is the question for a blind test and not its answer.

**What it does not do.** It can only withhold: it never reports a law the route in force would not. It does not
touch the search, the first pass, the contrast or the checks' tests.

**Two things the cold review of 30 November asked to have said.** With ``APEDP_TABLE_VOUCHING=first`` the route in
force runs the first version of the checks (``vouched_route.checked``), which switches in the same way and says so
in the same field, so this step withholds there too; the blind test runs the second version, the default. And
``measured_range`` in the record is the route in force's mark, made on the law it would have reported: after a
withholding that is the law kept as ``tentative_law``, so the mark and the tentative law agree.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from apedp_dyn.discovery_l2 import default_route, vouched_route_v2
from apedp_dyn.grammar.proposer_interface import ProposerBase

NOT_SWITCHED = "the law taken failed a test of the last checks, and another law of its class is not reported in its place"


def checked(record: Mapping[str, Any], X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray) -> dict[str, Any]:
    """``vouched_route_v2.checked``, withholding where it would switch to another law of the class."""
    out: dict[str, Any] = vouched_route_v2.checked(record, X, Y, pool_X)
    state = dict(out.get("vouching") or {})
    if out.get("reported") and state.get("switched"):
        would_have_reported = str(out["law"])
        out.update({"law": None, "reported": False, "tentative_law": would_have_reported,
                    "tentative_reason": f"{NOT_SWITCHED}: {state.get('reason', '')}",
                    "law_as_confirmed": would_have_reported})
        state["withheld_instead_of_switching"] = True
    out["vouching"] = state
    return out


def discover_law(
    X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray, measure: Callable[[np.ndarray], np.ndarray], *,
    ledger: Any = None, search_id: str | None = None, route_name: str | None = None,
    proposer: ProposerBase | None = None, units: Mapping[str, Mapping[str, Any]] | None = None,
    target_units: Mapping[str, Any] | None = None, dimensions: Mapping[str, Any] | None = None,
    target_dimension: Any = None, noise: str = "relative", seed: int = 0, domain: str | None = None,
    dataset_id: str | None = None,
) -> dict[str, Any]:
    """``vouched_route_v2.discover_law`` with that one change. Same arguments and the same record."""
    record = default_route.discover_law(X, Y, pool_X, measure, ledger=ledger, search_id=search_id, route_name=route_name,
                                        proposer=proposer, units=units, target_units=target_units, dimensions=dimensions,
                                        target_dimension=target_dimension, noise=noise, seed=seed, domain=domain,
                                        dataset_id=dataset_id)
    return checked(record, X, Y, pool_X)
