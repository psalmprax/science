"""The bank of confirmed laws' differential equations: only the referee's evidence-backed tracker admits a law (D-23)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.proposers import operator_bank as ob
from apedp_referee.promotion_lifecycle import (
    EVIDENCE_DERIVED,
    EVIDENCE_REPORTED,
    PromotionStage,
    PromotionTracker,
    StageVerificationRecord,
)

LAW = "2*exp(-0.5*t) + 1"


def _tracker(through: PromotionStage, source: str = EVIDENCE_DERIVED, candidate: str = "c-1") -> PromotionTracker:
    """A tracker with passing records through ``through``, as the referee's stages would leave it."""
    records = {PromotionStage(v): StageVerificationRecord(stage=PromotionStage(v), passed=True, status_label="PASSED",
                                                         metrics={}, reason="test", evidence_source=source)
               for v in range(1, int(through) + 1)}
    return PromotionTracker(candidate_id=candidate, highest_stage_passed=through, stage_records=records)


def _table(law: str, lo: float, hi: float, noise: float = 0.0, seed: int = 0, name: str = "t") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(lo, hi, 200)
    y = np.asarray(sp.lambdify(sp.Symbol("t"), sp.sympify(law), "numpy")(x), dtype=float) * np.ones(200)
    return pd.DataFrame({name: x, "target": y + noise * float(np.std(y)) * rng.standard_normal(200)})


def test_the_gate_refuses_all_but_an_evidence_backed_tracker_through_transfer() -> None:
    bank = ob.OperatorBank()
    below = _tracker(PromotionStage(int(ob.ADMISSION_STAGE) - 1))
    reported = _tracker(ob.ADMISSION_STAGE, source=EVIDENCE_REPORTED)
    halted = _tracker(ob.ADMISSION_STAGE)
    halted.is_halted, halted.halt_reason = True, "a later stage failed"
    claimed = _tracker(PromotionStage(int(ob.ADMISSION_STAGE) - 1))
    claimed.highest_stage_passed = ob.ADMISSION_STAGE          # a flag set from outside, with no record behind it
    record = StageVerificationRecord(stage=ob.ADMISSION_STAGE, passed=True, status_label="PASSED", metrics={},
                                     reason="test", evidence_source=EVIDENCE_DERIVED)
    for refused in (below, reported, halted, claimed, record, {"passed": True}):
        with pytest.raises(ob.BankAdmissionError):
            bank.admit(LAW, "t", (0.0, 5.0), refused)  # type: ignore[arg-type]
    assert bank.laws == []


def test_a_banked_family_is_recognised_with_new_constants(tmp_path: Path) -> None:
    store = tmp_path / "bank.json"
    bank = ob.OperatorBank(store)
    banked = bank.admit(LAW, "t", (0.0, 5.0), _tracker(ob.ADMISSION_STAGE))
    assert banked.candidate_id == "c-1" and banked.admitted_at == ob.ADMISSION_STAGE.name and store.exists()
    again = ob.OperatorBank(store)                              # the bank survives a restart
    assert [b.formula for b in again.laws] == [LAW]
    found = again.fit_and_propose(_table("7*exp(-0.5*t) - 3", 0.5, 6.0), "target")
    assert found and found[0].metadata["banked_law"] == LAW
    x = sp.Symbol("t")
    probe = np.linspace(0.5, 6.0, 50)
    got = sp.lambdify(x, sp.sympify(found[0].formula, locals={"t": x}), "numpy")(probe)
    assert np.allclose(got, 7 * np.exp(-0.5 * probe) - 3, rtol=1e-4, atol=1e-4)


def test_rows_of_another_family_are_not_matched() -> None:
    bank = ob.OperatorBank()
    bank.admit(LAW, "t", (0.0, 5.0), _tracker(ob.ADMISSION_STAGE))
    assert bank.fit_and_propose(_table("1.3*sin(2*t) + 0.2*t**2", 0.5, 6.0), "target") == []


def test_an_empty_bank_a_wide_table_or_a_name_that_is_not_plain_proposes_nothing() -> None:
    bank = ob.OperatorBank()
    assert bank.fit_and_propose(_table("2*t", 0.5, 3.0), "target") == []
    bank.admit(LAW, "t", (0.0, 5.0), _tracker(ob.ADMISSION_STAGE))
    assert bank.fit_and_propose(_table("2*t", 0.5, 3.0).assign(u=1.0), "target") == []
    hostile = _table(LAW, 0.5, 6.0, name="t.subs(t, 7)")
    assert bank.fit_and_propose(hostile, "target") == []
    assert "plain name" in bank.last_run["why_not"]


@pytest.mark.parametrize(("formula", "name", "domain"), [
    ("2/(1 + exp(-1.5*(t - 1)))", "t", (-2.0, 4.0)),            # logistic: no short linear equation
    ("__import__('os').getcwd()", "t", (0.0, 1.0)),             # not a formula
    ("2*exp(-0.5*t) + u", "t", (0.0, 5.0)),                     # a second input
    (LAW, "t.real", (0.0, 5.0)),                                 # not a plain name
    (LAW, "t", (5.0, 0.0)),                                      # a domain the wrong way round
    (LAW, "t", (0.0, float("inf"))),
    (LAW, "t", ("a", 1.0)),                                      # found by the red team, as were the next two:
    ("cos(10**50) + t", "t", (0.0, 1.0)),                       # NumPy will not take the exact number
    ("7/(t - t)", "t", (0.0, 1.0)),                             # zoo
])
def test_what_cannot_be_banked(formula: str, name: str, domain: tuple[float, float]) -> None:
    with pytest.raises(ob.BankAdmissionError):
        ob.OperatorBank().admit(formula, name, domain, _tracker(ob.ADMISSION_STAGE))


def test_a_file_of_the_wrong_shape_is_refused(tmp_path: Path) -> None:
    store = tmp_path / "bank.json"
    ob.OperatorBank(store).admit(LAW, "t", (0.0, 5.0), _tracker(ob.ADMISSION_STAGE))
    entries = json.loads(store.read_text())
    entries[0]["terms"] = [[9, 0]]
    store.write_text(json.dumps(entries))
    with pytest.raises(ValueError):
        ob.OperatorBank(store)
    store.write_text(json.dumps({"laws": []}))
    with pytest.raises(ValueError):
        ob.OperatorBank(store)
