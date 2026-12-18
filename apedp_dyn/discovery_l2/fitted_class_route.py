"""The route for tables with repairs to how a law is chosen from a class and vouched for, each of which can be left out.

Status: experimental

**Not in force. Development only: nothing here has been tested blind.** Nothing
calls it but its tests, its study and a development run. The route in force is
``vouched_route_v2``. The owner's word for building it: "take the best the
decision" (29 November 2026, ``docs/OWNER_DECISIONS_2026-11-29.md``, point 2).

**As first built it reports more wrong laws than the route in force** (see
"What development showed"). The three repairs the owner's word covered are the
defaults of ``discover_law`` and ``checked``. Do not read the defaults as a
recommendation.

**What a class is.** When several laws cannot be told apart on a table, the main
search keeps them as a class: the one its contrast preferred (the survivor) and
its equivalents. It takes the shortest, checks that one's residuals, and the
refined path writes it down fitted, with the terms the data do not notice
dropped. The last checks then decide whether it is reported.

**The three repairs.** Each was found in the frozen route by an outside review of
28 November 2026 and checked there (``docs/OUTSIDE_REVIEW_OF_THE_SEARCH_2026-11-28.md``).

1. *The last checks are handed every other law of the class, each fitted*
   (``fitted``). The route in force hands them the equivalents as the searches
   wrote them. A law of the first pass has no constants, so as text it misses
   the rows by a factor and fails the checks' own tests for want of a fit: it
   cannot speak against the law. And where a shorter law was taken in the
   survivor's place, the survivor is not handed over at all, while the taken
   law's own unfitted text is. Here every other member is written as the refined
   path writes the law (``refined_search.confirmed_and_pruned``) and handed
   over; the taken law's own text is not. With this repair a law the checks put
   in another's place has to pass the main search's residual check as well,
   which the route in force does not ask.
2. *A proposal that would end the reading is dropped before the path sees it*
   (``proposers/path_fit_screen.py``; always on in ``discover_law``). Where the
   table has units, the units reduction is put inside that screen and the path
   is given no units of its own, so that the screen sees the formulas the path
   will fit. The stage the path asks is otherwise the same: the reduction around
   the caller's search, beside the polynomial library.
3. *When the law taken fails the residual check, the class's other laws are
   tried* (``next_member``), shortest first, each fitted, checked and written as
   the first was (the step built on 28 November as ``next_member_route``). A law
   reported this way always has to pass the residual check itself.

**A fourth change, which the owner's word did not name: the class rule compares
beyond the table** (``wider``). The frozen checks withhold a law when another
law that passed every test differs from it by more than the accuracy claimed.
They compare on the rows and the pool, and in the benchmarks the pool comes from
the rows' own range, where an approximation and the law agree by construction.
With ``wider`` they are also handed rows from a range twice as wide
(``beyond_the_rows``: the measure of ``wider_rows`` with the law itself standing
in for the true law, which the route does not have). Nothing of the frozen
checks is changed but where they compare. It follows from the owner's decision
of the same day that a report which is not the law must stay accurate on such
rows (point 1); it uses that decision's own three thresholds for what "beyond
the table" means, and whether a rule in the route should have thresholds of its
own is for the owner to say. It can only withhold.

**What development showed** (``scripts/study_fitted_class_route.py``, record
``benchmarks/family_stream/dev_fitted_class_route.json``). The 122 tables the
second family run left without a law, with lists handed in three ways (the true
form last of ten, alone, and absent), 366 readings, one reading of the frozen
path for each and eight last steps on it. Reports are counted as the owner
decided on 29 November: the law itself, wrong (not accurate, or accurate on the
table and not on rows twice as wide), or accurate beyond the table.

==========================  ========  =======  =====  ===============
last step                   reported  the law  wrong  accurate beyond
==========================  ========  =======  =====  ===============
in force                         134      111     14                9
beyond the table only            118      104      5                9
next law only                    151      117     18               16
next law, beyond                 129      107      7               15
fitted rivals only               138      107     20               11
fitted rivals, beyond            110       98      3                9
fitted and next (repairs)        155      113     24               18
fitted, next and beyond          122      102      5               15
==========================  ========  =======  =====  ===============

* The three repairs as first built add 2 laws and 10 wrong reports. Fitted
  rivals pass the checks' tests more often, and the frozen checks then report
  the smallest law that passed in place of the one that failed: with fitted
  rivals that is often an approximation.
* Comparing beyond the table is the one change that lowers the wrong reports in
  every combination, from 14 to 5 by itself, and it costs laws: 7 of 111. Those
  are tables on which another law passed every test and parts from the true one
  beyond the table. Three of the seven are in a family whose other tables the
  route in force got wrong in that way.
* With it, trying the next law adds 3 laws, 6 reports accurate beyond the table
  and 2 wrong ones; fitting the rivals removes 2 wrong reports and 6 laws.
* On the lists without the true form every last step misses the limit on the
  share of wrong reports (3 of 9 at best). No last step can tell that the law
  was never proposed.
* This module's last step with both repairs off came to the route in force's own
  on all 366 readings, and with ``wider`` to ``in_force_beyond_the_rows``.

**What that does not show.** The lists were handed in: the true form came with
its exact constants, which a search does not give, and that flatters the route
in force's own switch. The tables are the hard remainder of one run. The eight
last steps were compared on the same tables on which the fourth change was
thought of.

**Behind the product's search** (``scripts/run_search_repairs_dev.py`` on
GitHub's runners the same evening, record
``benchmarks/search_repairs/dev_run1.json``): 216 development tables, the stage
in force at 30 seconds a search, the same eight last steps on each reading.

==========================  ========  =======  =====  ===============
last step                   reported  the law  wrong  accurate beyond
==========================  ========  =======  =====  ===============
in force                          60       35     17                8
beyond the table only             19       12      4                3
next law only                     80       38     27               15
next law, beyond                  22       12      5                5
fitted rivals only                60       35     16                9
fitted rivals, beyond             19       14      2                3
fitted and next (repairs)         79       38     26               15
fitted, next and beyond           23       14      4                5
==========================  ========  =======  =====  ===============

* Comparing beyond the table withholds 23 of the 35 laws to remove 13 of the 17
  wrong reports. A search hands over many laws that pass every test on a table
  (a class had ten members at the median), and nearly always some of them part
  beyond it. The rule cannot tell which of them is the law, so it withholds
  them all. On the lists handed in it had cost 7 laws of 111.
* The three repairs add 3 laws and 9 wrong reports. Fitted rivals change next
  to nothing behind a search, whose proposals come with their constants fitted.
* No last step meets the limit on the share of wrong reports on these tables,
  the route in force's included (17 of 60).

**So nothing in this module is a candidate for a blind test as it stands.** What
the run does show is the gap the fourth change points at: where several laws
pass on a table and part beyond it, the rows cannot say which is the law, and
the route in force reports the shortest. Neither run is a result: development
tables, chosen for being hard, and nothing fixed beforehand.

**What it does not do.** It does not search. It does not touch the first pass,
the contrast or the checks' own tests: the frozen files are called and not
edited. It applies to the refined path with the second version of the last
checks and a search stage; any other reading is the route in force's, unchanged
(``class_repairs`` in the record says so). A law with a pole inside the range can
still pass (audit M-34). Its rivals are the class the contrast left, so a law
the contrast eliminated cannot speak either.
"""
from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import sympy as sp

from apedp_dyn.conf.discovery_checks_additions import WIDER_ROWS_MIN
from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.discovery_l2 import contrast_resolution as cr
from apedp_dyn.discovery_l2 import (
    default_route,
    main_search,
    measured_range,
    refined_search,
    vouched_route,
    vouched_route_v2,
    vouching,
    vouching_v2,
    wider_rows,
)
from apedp_dyn.discovery_l2.guided_search import GuidedSearch
from apedp_dyn.grammar.proposer_interface import ProposerBase
from apedp_dyn.proposers.composed import UnitsReducingProposer
from apedp_dyn.proposers.path_fit_screen import PathFitScreen

MAX_MEMBERS = 6          #: laws of a class tried after the first; a class has rarely more
NEIGHBOURS = int(inspect.signature(GuidedSearch.__init__).parameters["k"].default)   #: as the main search's residual check
RIVALS = "every other law of the class, each fitted and written as the refined path writes a law"
RIVALS_AS_PROPOSED = "the class's other laws as the searches wrote them, as in the route in force"
NOT_VOUCHED = vouched_route_v2.NOT_VOUCHED
SWITCHED_FAILS = "the law the checks chose in its place fails the residual check"


def _matrix(X: Mapping[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    names = [str(name) for name in X]
    return names, np.column_stack([np.asarray(X[name], dtype=float) for name in X])


def written(member: str, names: Sequence[str], dev_X: np.ndarray, dev_y: np.ndarray, noise: str) -> tuple[str, list[str]] | None:
    """A law as the refined path writes the one it reports, and the terms dropped. None if it cannot be fitted."""
    try:
        with np.errstate(all="ignore"):
            law, dropped = refined_search.confirmed_and_pruned(member, names, dev_X, dev_y, noise)
    except Exception:  # noqa: BLE001 - a member that cannot be fitted is passed over, and counted
        return None
    text = str(law)
    return (text, list(dropped)) if vouching._values(text, names, dev_X) is not None else None


def clean_residuals(law: str, names: Sequence[str], dev_X: np.ndarray, dev_y: np.ndarray, seed: int) -> bool:
    """Whether a law, as written, passes the main search's check of its residuals (an exact fit passes, as there)."""
    values = vouching._values(law, names, dev_X)
    if values is None:
        return False
    residuals = dev_y - values
    scale = float(np.sqrt(np.mean(dev_y ** 2)))
    if float(np.sqrt(np.mean(residuals ** 2))) / max(scale, 1e-300) < main_search.NUMERIC_FLOOR:
        return True
    return bool(main_search.adequacy(residuals, dev_X, dev_y, NEIGHBOURS, seed)["passed"])


def _fitted_residuals_pass(member: str, names: list[str], dev_X: np.ndarray, dev_y: np.ndarray, noise: str, seed: int) -> bool | None:
    """The main search's residual check on a member fitted as the main search fits one. None if it cannot be fitted."""
    try:
        expr = sp.sympify(member, locals={name: sp.Symbol(name) for name in names})
        with np.errstate(all="ignore"):
            fitted = cr.fitted_candidate(expr, names, dev_X, dev_y, noise)
    except Exception:  # noqa: BLE001 - passed over, as the main search passes over a candidate it cannot use
        return None
    if not (np.all(np.isfinite(fitted.coef)) and np.all(np.isfinite(fitted.dev_pred))):
        return None
    scale = float(np.sqrt(np.mean(dev_y ** 2)))
    if float(np.sqrt(np.mean(fitted.dev_resid ** 2))) / max(scale, 1e-300) < main_search.NUMERIC_FLOOR:
        return True
    return bool(main_search.adequacy(fitted.dev_resid, dev_X, dev_y, NEIGHBOURS, seed)["passed"])


def shape(law: str, names: Sequence[str]) -> str:
    """The law with every fitted constant replaced by one placeholder: what two laws share when only their constants differ."""
    constant = sp.Symbol("_C")
    try:
        expr = sp.expand(sp.sympify(law, locals={name: sp.Symbol(name) for name in names}))
        terms = [term.as_coeff_Mul()[1] for term in sp.Add.make_args(expr)]        # a term's own coefficient is fitted, like any constant
        return " + ".join(sorted(str(term.xreplace(dict.fromkeys(term.atoms(sp.Float), constant))) for term in terms))
    except Exception:  # noqa: BLE001 - a law that cannot be read is its own shape
        return str(law)


def forms_that_passed(done: vouching_v2.Vouched, names: Sequence[str]) -> tuple[int, int]:
    """How many of the laws the checks were handed passed their tests, and how many different shapes those have."""
    passed = [member.law for member in done.members if not member.refused]
    return len(passed), len({shape(law, names) for law in passed})


def class_of(path: Any) -> list[str]:
    """The laws the contrast could not tell apart, the survivor first; empty where there was no class."""
    contrast = getattr(path, "contrast", None)
    if contrast is None or contrast.verdict != cc.EQUIVALENT_CLASS:
        return []
    return [member for member in dict.fromkeys([contrast.survivor, *contrast.equivalent]) if member]


class _Class:
    """A class's members, each written once."""

    def __init__(self, members: Sequence[str], names: list[str], dev_X: np.ndarray, dev_y: np.ndarray, noise: str) -> None:
        self.members = list(members)
        self._names, self._X, self._y, self._noise = names, dev_X, dev_y, noise
        self._written: dict[str, tuple[str, list[str]] | None] = {}

    def written(self, member: str) -> tuple[str, list[str]] | None:
        if member not in self._written:
            self._written[member] = written(member, self._names, self._X, self._y, self._noise)
        return self._written[member]

    def rivals_of(self, member: str | None) -> tuple[list[str], int]:
        """Every other member as written, and how many could not be."""
        texts: list[str] = []
        unfittable = 0
        for other in self.members:
            if other == member:
                continue
            done = self.written(other)
            if done is None:
                unfittable += 1
            else:
                texts.append(done[0])
        return list(dict.fromkeys(texts)), unfittable


def beyond_the_rows(law: str, names: Sequence[str], dev_X: np.ndarray, seed: int) -> np.ndarray | None:
    """Inputs from a range twice as wide as the rows', where the law is a finite number of ordinary size. None if too few.

    The measure of ``wider_rows`` with the law standing in for the true law, which the route does not have.
    """
    ranges = [(float(column.min()), float(column.max())) for column in dev_X.T]
    if any(not high > low for low, high in ranges):
        return None

    def values(X: np.ndarray) -> np.ndarray:
        got = vouching._values(law, names, X)
        return got if got is not None else _row_by_row(law, names, X)

    rows = wider_rows.wide_rows(ranges, values, seed=seed)
    return rows if len(rows) >= WIDER_ROWS_MIN else None


def _row_by_row(law: str, names: Sequence[str], X: np.ndarray) -> np.ndarray:
    """A law's values where some are not finite: ``vouching._values`` answers for all rows or for none."""
    symbols = [sp.Symbol(name) for name in names]
    try:
        function = sp.lambdify(symbols, sp.sympify(law, locals={name: sp.Symbol(name) for name in names}), "numpy")
        with np.errstate(all="ignore"):
            out: np.ndarray = np.asarray(function(*X.T), dtype=complex) * np.ones(len(X))
    except Exception:  # noqa: BLE001 - a law that cannot be worked out has no values
        return np.full(len(X), np.nan)
    real: np.ndarray = np.where(np.isfinite(out.real) & (np.abs(out.imag) == 0), out.real, np.nan)
    return real


def _vouch(law: str, rivals: Sequence[str], names: list[str], check_X: np.ndarray, check_y: np.ndarray,
           pool_X: np.ndarray, dev_X: np.ndarray, dev_y: np.ndarray, seed: int,
           strict: bool = True) -> tuple[vouching_v2.Vouched, str | None, str]:
    """The last checks on a law against its rivals: what they did, the law to report or None, and the reason.

    ``strict``: a law the checks put in another's place has to pass the residual check as well.
    """
    try:
        done = vouching_v2.vouch(law, list(rivals), names, check_X, check_y, np.asarray(pool_X, dtype=float))
    except Exception as exc:  # noqa: BLE001 - checks that crash vouch for nothing: the rule of the run that measured them
        done = vouching_v2.Vouched(None, f"the checks failed: {type(exc).__name__}: {exc}"[:200])
    reported, reason = done.law, done.reason
    if strict and reported is not None and done.switched and not clean_residuals(reported, names, dev_X, dev_y, seed):
        reported, reason = None, SWITCHED_FAILS
    return done, reported, reason


def _repaired(record: Mapping[str, Any], X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray, *,
              searched: bool, noise: str, seed: int, wider: bool = False, fitted: bool = True,
              next_member: bool = True) -> dict[str, Any]:
    out = dict(record)
    state: dict[str, Any] = {"in_force": True, "version": vouched_route_v2.SECOND, "applied": False,
                             "evidence": vouched_route_v2.EVIDENCE, "rivals": RIVALS if fitted else RIVALS_AS_PROPOSED}
    repairs: dict[str, Any] = {"applied": True, "fitted_rivals": bool(fitted), "beyond_the_rows": bool(wider),
                               "next_member": {"applied": False, "tried": []}}
    out["vouching"], out["class_repairs"] = state, repairs
    path = out.get("main_search")
    contrast = getattr(path, "contrast", None)
    as_proposed = [str(text) for text in (contrast.equivalent if contrast is not None else [])]   # what the route in force hands over
    names, dev_X = _matrix(X)
    dev_y = np.asarray(Y, dtype=float)
    keep = vouched_route.rows_given(len(dev_y), len(names))            # the rows the last checks read, as in the route in force
    check_X, check_y = dev_X, dev_y
    if keep < len(dev_y):
        picked = np.sort(np.random.default_rng(0).choice(len(dev_y), keep, replace=False))
        check_X, check_y = dev_X[picked], dev_y[picked]
    members = _Class(class_of(path), names, dev_X, dev_y, noise)
    law = out.get("law")

    def compared_on(text: str) -> np.ndarray:
        """Where the class rule compares a law with its rivals: the pool's inputs, and with ``wider`` rows beyond the table."""
        pool: np.ndarray = np.asarray(pool_X, dtype=float)
        beyond = beyond_the_rows(text, names, dev_X, seed) if wider else None
        state["compared_beyond_the_rows"] = None if not wider else (0 if beyond is None else len(beyond))
        both: np.ndarray = pool if beyond is None else np.vstack([pool, beyond])
        return both

    if out.get("reported") and law:                                     # repair 1: the route's law against its fitted rivals
        rivals, unfittable = members.rivals_of(getattr(path, "law", None)) if fitted else (as_proposed, 0)
        done, reported, reason = _vouch(str(law), rivals, names, check_X, check_y, compared_on(str(law)), dev_X, dev_y, seed,
                                        strict=fitted)
        passed, forms = forms_that_passed(done, names)
        state.update({"applied": True, "route_law": str(law), "reason": reason, "switched": bool(done.switched),
                      "power": done.power, "members": len(done.members), "refused": sum(m.refused for m in done.members),
                      "rows": len(check_y), "class": len(members.members), "rivals_fitted": len(rivals),
                      "rivals_unfittable": unfittable, "passed": passed, "forms_passed": forms})
        if reported is None:
            out.update({"law": None, "reported": False, "tentative_law": str(law),
                        "tentative_reason": f"{NOT_VOUCHED}: {reason}", "law_as_confirmed": str(law)})
        elif done.switched:
            out.update({"law": reported, "law_as_confirmed": reported})
        return out

    state["why_not"] = "the route reported no law"
    step = repairs["next_member"]
    rejected = getattr(path, "rejected_law", None)
    if not next_member:
        step["why_not"] = "not asked for"
    elif not searched:
        step["why_not"] = "no search stage: the route reports nothing from a class then"
    elif getattr(path, "action", None) != "widen_search" or not rejected:
        step["why_not"] = "the reading did not end at the residual check"
    elif not members.members:
        step["why_not"] = "the law that failed was not taken from a class"
    if "why_not" in step:
        return out

    listed = [str(c["formula"]) for c in (getattr(path, "candidates", None) or [])]     # repair 3: the class's other laws
    others = [m for m in members.members if m != rejected]
    others.sort(key=lambda m: (sum(vouching_v2._size(m, names)), listed.index(m) if m in listed else len(listed)))
    step.update({"applied": True, "class": len(members.members), "rejected_first": str(rejected)})
    for member in others[:MAX_MEMBERS]:
        clean = _fitted_residuals_pass(member, names, dev_X, dev_y, noise, seed)
        tried: dict[str, Any] = {"residual_check": clean}
        step["tried"].append(tried)
        mine = members.written(member) if clean else None
        if mine is None:
            continue
        text, dropped = mine
        rivals, unfittable = members.rivals_of(member) if fitted else ([m for m in members.members if m != member], 0)
        done, reported, reason = _vouch(text, rivals, names, check_X, check_y, compared_on(text), dev_X, dev_y, seed)
        tried.update({"vouched": reported is not None, "reason": reason, "switched": bool(done.switched),
                      "dropped_terms": dropped, "rivals_fitted": len(rivals), "rivals_unfittable": unfittable})
        passed, forms = forms_that_passed(done, names)
        state.update({"applied": True, "route_law": text, "reason": reason, "switched": bool(done.switched),
                      "power": done.power, "members": len(done.members), "refused": sum(m.refused for m in done.members),
                      "rows": len(check_y), "class": len(members.members), "rivals_fitted": len(rivals),
                      "rivals_unfittable": unfittable, "passed": passed, "forms_passed": forms})
        state.pop("why_not", None)
        if reported is None:
            out.update({"law": None, "reported": False, "tentative_law": text, "law_as_confirmed": text,
                        "tentative_reason": f"{NOT_VOUCHED}: {reason}", "action": "equivalent_class"})
        else:
            out.update({"law": reported, "reported": True, "law_as_confirmed": reported, "action": "equivalent_class",
                        "tentative_law": None, "tentative_reason": None, "dropped_terms": dropped})
        step["took"] = len(step["tried"])
        return out                                                      # the first member with clean residuals decides, either way
    return out


def in_force_beyond_the_rows(record: Mapping[str, Any], X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray, *,
                             seed: int = 0) -> dict[str, Any]:
    """The last step of the route in force with one thing changed: its class rule compares beyond the table as well.

    None of the three repairs: the rivals are the texts the route in force hands over, and no other law of a class
    is tried. A study reads it to tell what looking beyond the table does from what fitting the rivals does.
    """
    pool: np.ndarray = np.asarray(pool_X, dtype=float)
    law = record.get("law") if record.get("reported") else None
    if law and len(X):
        names, dev_X = _matrix(X)
        beyond = beyond_the_rows(str(law), names, dev_X, seed)
        if beyond is not None:
            pool = np.vstack([pool, beyond])
    out: dict[str, Any] = vouched_route_v2.checked(record, X, Y, pool)
    return out


def side_by_side(record: Mapping[str, Any], X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray, *,
                 searched: bool, noise: str = "relative", seed: int = 0) -> dict[str, dict[str, Any]]:
    """Every last step a study compares, on one record of the frozen path: its name and the record after it.

    ``in_force`` and ``beyond`` are made by the route in force's own function. The next six are this module's, named
    for what is switched on: ``fitted`` rivals, the class's ``next`` law, the class rule looking ``beyond`` the
    table; ``fitted_next`` is the three repairs as first built. ``plain`` and ``plain_beyond`` are this module's with
    both repairs off. They have to come to what ``in_force`` and ``beyond`` come to (``same_report``), and a study
    counts where they do not.
    """
    def mine(fitted: bool, next_member: bool, wider: bool) -> dict[str, Any]:
        return checked(record, X, Y, pool_X, searched=searched, noise=noise, seed=seed, wider=wider, fitted=fitted,
                       next_member=next_member)

    return {"in_force": vouched_route_v2.checked(record, X, Y, pool_X),
            "beyond": in_force_beyond_the_rows(record, X, Y, pool_X, seed=seed),
            "next": mine(False, True, False), "next_beyond": mine(False, True, True),
            "fitted": mine(True, False, False), "fitted_beyond": mine(True, False, True),
            "fitted_next": mine(True, True, False), "fitted_next_beyond": mine(True, True, True),
            "plain": mine(False, False, False), "plain_beyond": mine(False, False, True)}


def same_report(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two records report the same: a law or none, and the same law."""
    return (bool(one.get("reported")), one.get("law"), one.get("tentative_law")) == (
        bool(other.get("reported")), other.get("law"), other.get("tentative_law"))


def checked(record: Mapping[str, Any], X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray, *,
            searched: bool, noise: str = "relative", seed: int = 0, wider: bool = False, fitted: bool = True,
            next_member: bool = True) -> dict[str, Any]:
    """The record of ``default_route.discover_law`` after repairs 1 and 3, with ``measured_range`` as the route in force adds it.

    ``searched``: whether the reading had a search stage. ``noise`` and ``seed`` as the route was given them.
    ``wider``: the class rule compares the law with its rivals beyond the table as well (see the module's text).
    ``fitted`` and ``next_member`` switch repairs 1 and 3 off one by one, for a study to tell their effects apart:
    with both off and ``wider`` off this is the last step of the route in force. A record that is not the refined
    path's, or with other last checks than the second version in force, is the route in force's, untouched.
    """
    if record.get("route") != default_route.REFINED or vouched_route_v2.version() != vouched_route_v2.SECOND:
        untouched: dict[str, Any] = vouched_route_v2.checked(record, X, Y, pool_X)
        untouched["class_repairs"] = {"applied": False, "why_not": "not the refined path with the second version of the last checks"}
        return untouched
    out = _repaired(record, X, Y, pool_X, searched=searched, noise=noise, seed=seed, wider=wider, fitted=fitted,
                    next_member=next_member)
    names, rows_X = _matrix(X) if len(X) else ([], np.empty((len(Y), 0)))
    law = out.get("law") or out.get("tentative_law")
    try:
        out["measured_range"] = measured_range.assess(str(law) if law else None, names, rows_X, np.asarray(Y, dtype=float),
                                                      route=out.get("route"), measured_route=default_route.REFINED)
    except Exception as exc:  # noqa: BLE001 - a mark that cannot be made says so; the law is not touched
        out["measured_range"] = {"state": measured_range.UNKNOWN, "reasons": [f"{type(exc).__name__}: {exc}"[:200]]}
    return out


def discover_law(
    X: Mapping[str, np.ndarray], Y: np.ndarray, pool_X: np.ndarray, measure: Callable[[np.ndarray], np.ndarray], *,
    ledger: Any = None, search_id: str | None = None, route_name: str | None = None,
    proposer: ProposerBase | None = None, units: Mapping[str, Mapping[str, Any]] | None = None,
    target_units: Mapping[str, Any] | None = None, dimensions: Mapping[str, Any] | None = None,
    target_dimension: Any = None, noise: str = "relative", seed: int = 0, domain: str | None = None,
    dataset_id: str | None = None, wider: bool = False, fitted: bool = True, next_member: bool = True,
) -> dict[str, Any]:
    """``vouched_route_v2.discover_law`` with the three repairs. Same arguments, and ``wider`` (the class rule compares
    beyond the table as well), ``fitted`` and ``next_member`` (repairs 1 and 3, which can be left out); the record
    gains ``class_repairs`` and ``fit_screen``."""
    chosen = route_name or default_route.default_route()
    why_not = ("measured behind the refined path only" if chosen != default_route.REFINED
               else "the repairs are to the second version of the last checks" if vouched_route_v2.version() != vouched_route_v2.SECOND
               else "no search stage" if proposer is None else "")
    if why_not or proposer is None:
        record: dict[str, Any] = vouched_route_v2.discover_law(
            X, Y, pool_X, measure, ledger=ledger, search_id=search_id, route_name=route_name, proposer=proposer, units=units,
            target_units=target_units, dimensions=dimensions, target_dimension=target_dimension, noise=noise, seed=seed,
            domain=domain, dataset_id=dataset_id)
        record["class_repairs"] = {"applied": False, "why_not": why_not}
        return record
    # the stage the frozen path would build, with the screen around all of it: the units reduction goes inside the
    # screen, and the path is given no units, so it adds no reduction of its own
    reduction = UnitsReducingProposer(proposer, units, target_units or {}, target_col="__target__") if units is not None else None
    stage: ProposerBase = reduction if reduction is not None else proposer
    screen = PathFitScreen(stage, noise=noise, target_col="__target__")
    record = default_route.discover_law(X, Y, pool_X, measure, ledger=ledger, search_id=search_id, route_name=chosen,
                                        proposer=screen, units=None, target_units=None, dimensions=dimensions,
                                        target_dimension=target_dimension, noise=noise, seed=seed, domain=domain,
                                        dataset_id=dataset_id)
    if reduction is not None:                       # what the reduction did, which the path could not write down itself
        record["units"] = dict(reduction.last_run)
        if record.get("refined") is not None:
            record["refined"].units = dict(reduction.last_run)
    out = checked(record, X, Y, pool_X, searched=True, noise=noise, seed=seed, wider=wider, fitted=fitted,
                  next_member=next_member)
    out["fit_screen"] = screen.report()
    return out
