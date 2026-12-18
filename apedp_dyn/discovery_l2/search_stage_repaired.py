"""The four searches with three repairs to what they hand the path. Development only.

Status: experimental

**Not in force. Nothing calls it but its tests and a development run.** The
stage in force is ``stage_in_force.search_stage``. The owner's word for
building this: "take the best the decision" (29 November 2026,
``docs/OWNER_DECISIONS_2026-11-29.md``, point 2).

**The stage in force** is four searches side by side: PySR, the deeper first
pass, PySR with algebraic operators only, and PySR with the next seed. Their
proposals are merged in turn, each text once, and the first ten are handed on.

**The three repairs** (an outside review of 28 November 2026, claims 1 and 2,
checked in ``docs/OUTSIDE_REVIEW_OF_THE_SEARCH_2026-11-28.md``):

1. *The deeper pass has the searches' budget* (``proposers/deep_pass_budgeted.py``).
   As frozen it has none, and the stage waits for it: 101 to 348 seconds on
   tables of three inputs where 30 were asked.
2. *The fourth search rules out a function inside its own kind and hands its
   equations over across sizes* (``proposers/pysr_across_sizes.py``). The first
   and third searches are the frozen ones, unchanged, so a law the new search
   rules out can still be found.
3. *Proposals that come to the same fit take one place*
   (``proposers/one_of_each_fit.py``). The four searches are asked for all they
   have, those the fit guard drops and the copies are taken out, and then the
   first ten are handed on. In force the ten are cut first and the guard drops
   from among them, so a proposal that cannot be fitted costs a place.

The memory of reported laws stands beside the searches as it does in force,
unless ``with_memory`` is false.

The four are run by the frozen portfolio unless the caller hands in another:
``portfolio`` builds it and ``wrap_member`` is applied to each member first.
That is where a caller puts search processes that cannot stop a reading for
ever, as the product's reading does for the stage in force. This module makes
no such choice.

With fewer than four cores this is the stage in force, unchanged: one frozen
PySR search. The new search rules out forms that are real, and should not be
the only one.

**Measured once, in development** (``scripts/run_search_repairs_dev.py`` on
GitHub's runners, ``benchmarks/search_repairs/dev_run1.json``: 216 development
tables, 30 seconds a search, the route in force's last step behind both stages).

* *Time.* The four searches ended within 72 seconds on every table. With the
  stage in force they took up to 304 seconds on tables of three inputs (181 at
  the median, against 62 here) and up to 251 with one input.
* *Copies.* Taken out on 187 of the 216 tables, 554 in all; the four searches
  gave 25 proposals at the median.
* *Laws.* 33 reported as the law itself against 35 with the stage in force: 3
  tables gained it and 5 lost it, which is no difference (a sign test gives
  0.73). Wrong reports: 12 against 17.

So the repairs do what they were built for and show no gain in laws. The run
does not tell the three apart. It is not a result: one run, development tables,
nothing fixed beforehand.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

from apedp_dyn.discovery_l2 import memory_stage, search_stage, stage_in_force
from apedp_dyn.proposers.deep_pass import ALGEBRAIC_UNARY
from apedp_dyn.proposers.deep_pass_budgeted import BudgetedDeepPass
from apedp_dyn.proposers.fit_guard import FitGuardProposer
from apedp_dyn.proposers.one_of_each_fit import OneOfEachFit
from apedp_dyn.proposers.portfolio import MemberFactory, PortfolioProposer
from apedp_dyn.proposers.pysr_across_sizes import PySRAcrossSizes

#: proposals the four searches are asked for before the copies are taken out: all they can have
ASKED_OF_THE_SEARCHES = 64


def repaired_members(budget_seconds: float = 240.0, seed: int = 0, hall_dir: str | None = None) -> list[MemberFactory]:
    """Four searches: frozen PySR, the deeper pass with a budget, frozen algebraic PySR, and PySR across sizes with the next seed."""
    from apedp_dyn.proposers.pysr_proposer import PySRProposer

    return [partial(PySRProposer, budget_seconds=budget_seconds, seed=int(seed)),
            partial(BudgetedDeepPass, seconds=float(budget_seconds)),
            partial(PySRProposer, budget_seconds=budget_seconds, seed=int(seed), unary=ALGEBRAIC_UNARY),
            partial(PySRAcrossSizes, budget_seconds=budget_seconds, seed=int(seed) + 1, hall_dir=hall_dir)]


def repaired_search_stage(budget_seconds: float, *, cores: int | None = None, seed: int = 0, noise: str = "relative",
                          with_memory: bool | None = None, hall_dir: str | None = None,
                          portfolio: Callable[..., Any] = PortfolioProposer,
                          wrap_member: Callable[[MemberFactory], MemberFactory] | None = None) -> tuple[Any, str]:
    """The repaired stage for one discovery on a table, and a short description of it.

    ``noise`` is the route's noise model: a copy is told by the path's own fit. ``with_memory``: beside the memory
    of reported laws, as in force (by default whatever ``stage_in_force.memory_in_force`` says). ``portfolio`` and
    ``wrap_member``: what runs the four, and what each member is wrapped in first (see above).
    """
    free = search_stage.available_cores() if cores is None else int(cores)
    if free < search_stage.CORES_FOR_PORTFOLIO:
        unchanged: tuple[Any, str] = stage_in_force.search_stage(budget_seconds, cores=free, seed=seed)
        return unchanged
    members = repaired_members(budget_seconds, seed, hall_dir)
    if wrap_member is not None:
        members = [wrap_member(member) for member in members]
    four = portfolio(members, max_proposals=ASKED_OF_THE_SEARCHES, parallel=True,
                     timeout=budget_seconds + search_stage.MEMBER_GRACE_S)
    searches: Any = OneOfEachFit(FitGuardProposer(four), keep=search_stage.MAX_PROPOSALS, noise=noise, target_col="__target__")
    described = (f"four searches side by side, {budget_seconds:g} s: the deeper pass within the budget, the fourth search "
                 "across sizes with no function inside its own kind, copies taken out")
    beside = stage_in_force.memory_in_force() if with_memory is None else bool(with_memory)
    if not beside:
        return searches, described
    memory = memory_stage.recorded_memory()
    return (memory_stage.with_memory(searches, memory),
            f"{described}; and laws grown from {len(memory.motifs)} remembered motifs")
