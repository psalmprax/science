"""The differential equations of confirmed laws, kept so that the same law is recognised on a new table in one pass.

Status: experimental

**Not in force.** Nothing calls it but its tests.

**Why.** A law of one input that the referee has confirmed has a short linear
differential equation (``proposers/differential_form.py``). On a new table, asking
whether the rows satisfy that equation is one small least-squares problem over the
equation's own terms, whatever the new table's constants: the equation of
``a*exp(-b*x) + c`` is ``y'' + b*y' = 0`` for every ``a`` and ``c``, and ``b`` is
refitted. The bank asks that of every equation it holds and proposes the laws whose
equations fit, so a family found once is found again without a search. It learns
without changing a weight.

**Who may write to it.** Only the referee's word admits a law: ``admit`` takes the
candidate's own ``apedp_referee.promotion_lifecycle.PromotionTracker`` and refuses
it unless the candidate reached out-of-sample transfer (``ADMISSION_STAGE``), is
not halted, and passed every stage up to it on evidence the referee derived itself
(``is_evidence_backed``), not on numbers a caller typed in. A proposer's opinion of
its own proposal is never enough (AGENTS.md 1.1); a memory that stored whatever was
reported would hand the route its own wrong laws back. The banked law keeps the
candidate's id, so an audit can find its tracker. The tracker is a plain dataclass
and can be forged by a caller, and nothing ties the formula handed in to the
candidate but the caller: the gate is a contract, checked by
``tests/test_operator_bank.py``, not a seal. The bank's file is as trustworthy as the
folder it is kept in; it is checked for shape when read, not re-verified. Why the
gate exists is recorded in ``docs/DECISION_MEMORY.md`` (D-23). The formula is parsed
with the repository's bounded parser (``safety.safe_parse_expr``).

**What it proposes.** Formulas in the new table's input, from banked equations that
fit its rows within the noise (the proposer's ``WITHIN_NOISE``), with every number
refitted to the new rows. It decides nothing: they go to confirmation like any other
stage's proposals. One input only.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn import safety
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers import differential_form as dform
from apedp_dyn.proposers.composed import formula_proposal
from apedp_referee.promotion_lifecycle import PromotionStage, PromotionTracker

ADMISSION_STAGE = PromotionStage.STAGE_4_OUT_OF_SAMPLE_TRANSFER   #: the lowest stage whose pass admits a law
#: what evaluating a parsed formula with NumPy can raise (red team, 9 December 2026: TypeError for cos(10**50),
#: KeyError for zoo); each is a formula the bank cannot use, never a crash of the caller
EVALUATION_ERRORS = (TypeError, ValueError, KeyError, ZeroDivisionError, OverflowError, RecursionError, AttributeError,
                     NameError)
DERIVE_ROWS = 400                                                  #: rows of the law, without noise, its equation is read from


class BankAdmissionError(ValueError):
    """A law the bank refuses: no evidence-backed pass through the admission stage, or no short equation."""


@dataclass(frozen=True)
class BankedLaw:
    formula: str
    input_name: str
    terms: tuple[tuple[int, int], ...]
    coefficients: tuple[float, ...]
    domain: tuple[float, float]
    candidate_id: str
    admitted_at: str


def _checked(entry: Any) -> BankedLaw:
    """A banked law read from the file, refused (``ValueError``) unless it has the shape the bank writes."""
    if not isinstance(entry, dict) or set(entry) != {f.name for f in fields(BankedLaw)}:
        raise ValueError("a bank entry has the wrong fields")
    try:
        terms = tuple(tuple(int(v) for v in t) for t in entry["terms"])
        coefficients = tuple(float(c) for c in entry["coefficients"])
        domain = (float(entry["domain"][0]), float(entry["domain"][1]))
    except (TypeError, IndexError) as err:
        raise ValueError(f"a bank entry's numbers cannot be read: {err}") from err
    if not terms or any(len(t) != 2 or not 0 <= t[0] <= dform.MAX_ORDER or not 0 <= t[1] <= dform.MAX_DEGREE
                        for t in terms):
        raise ValueError("a bank entry's terms are not terms of the weak form")
    if len(coefficients) != len(terms) or not all(math.isfinite(c) for c in (*coefficients, *domain)):
        raise ValueError("a bank entry's numbers are not finite")
    return BankedLaw(str(entry["formula"]), str(entry["input_name"]), tuple((t[0], t[1]) for t in terms), coefficients, domain,
                     str(entry["candidate_id"]), str(entry["admitted_at"]))


def equation_of(formula: str, input_name: str, domain: tuple[float, float]) -> tuple[tuple[tuple[int, int], ...], tuple[float, ...]]:
    """The law's own differential equation: read from rows of the law without noise over ``domain``."""
    try:
        if not isinstance(input_name, str) or safety.plain_names([input_name]) != [input_name]:
            raise ValueError(f"{input_name!r} is not a string")
    except ValueError as err:
        raise BankAdmissionError(f"the input's name is not a plain name: {err}") from err
    try:
        lo, hi = float(domain[0]), float(domain[1])
    except (TypeError, ValueError, IndexError) as err:
        raise BankAdmissionError(f"the domain is not two numbers: {err}") from err
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise BankAdmissionError("the domain must be two finite numbers, the lower first")
    x = sp.Symbol(input_name)
    try:
        expr = safety.safe_parse_expr(formula, extra_symbols={input_name: x})
    except (TypeError, ValueError) as err:
        raise BankAdmissionError(f"the formula cannot be read: {err}") from err
    if expr.free_symbols - {x}:
        raise BankAdmissionError("the formula has inputs other than the one named")
    xs = np.linspace(lo, hi, DERIVE_ROWS)
    try:                                 # NumPy refuses some exact numbers SymPy keeps (cos(10**50)), and zoo
        fn = sp.lambdify(x, expr, "numpy")
        with np.errstate(all="ignore"):
            ys = np.asarray(fn(xs), dtype=float) * np.ones(DERIVE_ROWS)
    except EVALUATION_ERRORS as err:
        raise BankAdmissionError(f"the formula cannot be evaluated over its domain: {type(err).__name__}") from err
    if not np.all(np.isfinite(ys)):
        raise BankAdmissionError("the law is not finite over its domain")
    proposer = dform.DifferentialFormProposer(proposals=1)
    found = proposer.fit_and_propose(pd.DataFrame({input_name: xs, "target": ys}), "target")
    if not found or not found[0].metadata.get("exact"):
        raise BankAdmissionError("no short linear differential equation fits the law exactly")
    meta = found[0].metadata
    return tuple(tuple(t) for t in meta["terms"]), tuple(float(c) for c in meta["coefficients"])


class OperatorBank(ProposerBase):
    """Proposes confirmed laws whose differential equations the new rows satisfy. Decides nothing."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.laws: list[BankedLaw] = []
        self.last_run: dict[str, Any] = {}
        if path is not None and path.exists():
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entries, list):
                raise ValueError("the bank's file does not hold a list of laws")
            self.laws = [_checked(entry) for entry in entries]

    @property
    def proposer_id(self) -> str:
        return "operator_bank"

    def admit(self, formula: str, input_name: str, domain: tuple[float, float], tracker: PromotionTracker) -> BankedLaw:
        """Bank a law whose candidate the referee passed, on its own evidence, through ``ADMISSION_STAGE``."""
        if not isinstance(tracker, PromotionTracker):
            raise BankAdmissionError("only the candidate's PromotionTracker admits a law")
        if tracker.is_halted:
            raise BankAdmissionError(f"candidate {tracker.candidate_id!r} is halted: {tracker.halt_reason}")
        if tracker.highest_stage_passed < ADMISSION_STAGE:
            raise BankAdmissionError(f"candidate {tracker.candidate_id!r} has passed only "
                                     f"{tracker.highest_stage_passed.name}, not {ADMISSION_STAGE.name}")
        if not tracker.is_evidence_backed(through=ADMISSION_STAGE):
            raise BankAdmissionError(f"candidate {tracker.candidate_id!r} did not pass every stage through "
                                     f"{ADMISSION_STAGE.name} on evidence the referee derived")
        terms, coefficients = equation_of(formula, input_name, domain)
        law = BankedLaw(formula, input_name, terms, coefficients, (float(domain[0]), float(domain[1])),
                        tracker.candidate_id, tracker.highest_stage_passed.name)
        self.laws.append(law)
        if self.path is not None:
            self.path.write_text(json.dumps([asdict(b) for b in self.laws], indent=1), encoding="utf-8")
        return law

    def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
                        precision: float | None = None, **kwargs: Any) -> Sequence[CandidateProposal]:
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or "target"
        names = [str(c) for c in frame.columns if c != target]
        self.last_run = {"ran": False}
        if len(names) != 1 or not self.laws or target not in frame.columns:
            self.last_run["why_not"] = "needs exactly one input, the target and a non-empty bank"
            return []
        try:
            safety.plain_names(names)          # the name is written into formulas that are parsed again
        except ValueError as err:
            self.last_run["why_not"] = str(err)
            return []
        try:
            xs = frame[names[0]].to_numpy(dtype=float)
            y = frame[target].to_numpy(dtype=float)
        except (TypeError, ValueError):
            self.last_run["why_not"] = "the input or the target is not numeric"
            return []
        rows, why_not = dform.prepare(xs, y, precision)
        if rows is None:
            self.last_run["why_not"] = why_not
            return []
        if not dform.informative(rows.sigma):
            self.last_run["why_not"] = "the rows are mostly noise: every banked equation would fit"
            return []
        form = dform.weak_form(rows.u, rows.Y)
        if form is None:
            self.last_run["why_not"] = "no window holds enough rows"
            return []
        x = sp.Symbol(names[0])
        scored = []
        for law in self.laws:
            if any(t not in form.columns for t in law.terms):
                continue
            support = tuple(form.columns.index(t) for t in law.terms)
            a, r1, r2 = dform._solutions(form, support, rows.sigma)
            if r1 > dform.WITHIN_NOISE:
                continue
            parameters = max(t[0] for t in law.terms) + len(law.terms) - 1
            fitted = dform.FittedSet(support, a, r1, r2, math.log(max(r1, 1.0)), parameters)
            solved = dform.solve_set(form, fitted, x, rows.xs, rows.y, rows.x_scale)
            if solved is None:
                continue
            again = dform.refit(solved.formula, x, rows.xs, rows.y)
            formula, values = (again[0], again[1]) if again is not None else (solved.formula, solved.values)
            if dform.rms_over_noise(values, rows) > dform.WITHIN_NOISE:    # the equation fits; its solution must too
                continue
            scored.append((r1, law, formula))
        scored.sort(key=lambda s: s[0])
        out = [formula_proposal(self.proposer_id, str(f), names,
                                metadata={"banked_law": law.formula, "banked_candidate": law.candidate_id,
                                          "ratio": r, "admitted_at": law.admitted_at})
               for r, law, f in scored]
        self.last_run = {"ran": True, "banked": len(self.laws), "matched": len(out)}
        return out
