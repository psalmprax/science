"""Proposals that come to the same fit take one place among those handed to the path (experimental, not in force)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.discovery_l2 import main_search
from apedp_dyn.proposers import one_of_each_fit as one
from apedp_dyn.proposers.portfolio import FixedFormulasProposer

RNG = np.random.default_rng(0)
NAMES = ["x0", "x1"]
X = RNG.uniform(1.0, 5.0, (300, 2))
Y = 2.0 * X[:, 0] * np.exp(-0.5 * X[:, 1]) * (1 + 0.01 * RNG.standard_normal(300))
FRAME = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "__target__": Y})


def _stage(texts: list[str], **options: object) -> one.OneOfEachFit:
    return one.OneOfEachFit(FixedFormulasProposer(texts), **options)      # type: ignore[arg-type]


def test_one_law_written_with_other_digits_takes_one_place() -> None:
    """Three searches find the same law and end their constants differently; the path refits every one of them."""
    texts = ["2.0001*x0*exp(-0.5*x1)", "x0 + x1", "1.9998*x0*exp(-0.5002*x1)", "2.03*x0*exp(-0.497*x1)", "x0*x1"]
    stage = _stage(texts)
    kept = [p.formula for p in stage.fit_and_propose(FRAME, target_col="__target__")]
    assert kept == ["2.0001*x0*exp(-0.5*x1)", "x0 + x1", "x0*x1"]
    assert stage.copies == [("1.9998*x0*exp(-0.5002*x1)", "2.0001*x0*exp(-0.5*x1)"), ("2.03*x0*exp(-0.497*x1)", "2.0001*x0*exp(-0.5*x1)")]
    assert stage.report() == {"proposed": 5, "handed_on": 3, "copies": [
        {"taken_out": "1.9998*x0*exp(-0.5002*x1)", "kept": "2.0001*x0*exp(-0.5*x1)"},
        {"taken_out": "2.03*x0*exp(-0.497*x1)", "kept": "2.0001*x0*exp(-0.5*x1)"}]}


def test_the_test_is_the_fit_and_not_the_text() -> None:
    """One shape refitted to two different values is two candidates; two shapes with one fit are one."""
    wave = np.sin(1.3 * X[:, 0]) + 0.01 * RNG.standard_normal(300)
    frame = pd.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "__target__": wave})
    two = _stage(["sin(1.3*x0)", "sin(5.1*x0)"])                    # the second refit stays in its own valley
    assert len(two.fit_and_propose(frame, target_col="__target__")) == 2 and two.copies == []
    same = _stage(["x0*x1 + x0", "x0*(x1 + 1)"])                    # a law and its factored form
    assert [p.formula for p in same.fit_and_propose(FRAME, target_col="__target__")] == ["x0*x1 + x0"]
    apart = _stage(["x0 + x1", "x0 + 1.02*x1"])                     # each term has its own coefficient: one fit again
    assert len(apart.fit_and_propose(FRAME, target_col="__target__")) == 1
    near = _stage(["2.0*x0*exp(-0.5*x1)", "2.0*x0*exp(-0.5*x1) + x1"])       # a term more is another fit, however small
    assert len(near.fit_and_propose(FRAME, target_col="__target__")) == 2


def test_the_shorter_text_stands_for_both_in_the_earlier_one_s_place() -> None:
    """The path takes the shortest of the laws it cannot tell apart, so the shorter text must not be the one lost."""
    stage = _stage(["x0*x1", "2.0*x0 + 1.0*x1", "x0 + x1", "x1"])
    kept = [p.formula for p in stage.fit_and_propose(FRAME, target_col="__target__")]
    assert kept == ["x0*x1", "x0 + x1", "x1"]                               # no constants to refit: shorter by the path's measure
    assert stage.copies == [("2.0*x0 + 1.0*x1", "x0 + x1")]
    values, size = one.path_fit("2.0*x0 + 1.0*x1", NAMES, X, Y, "relative") or (None, 0)
    other, shorter = one.path_fit("x0 + x1", NAMES, X, Y, "relative") or (None, 0)
    assert values is not None and other is not None and shorter < size
    assert float(np.sqrt(np.mean((values - other) ** 2))) < main_search.NUMERIC_FLOOR * float(np.sqrt(np.mean(Y ** 2)))


def test_what_the_path_will_not_fit_is_handed_on_untouched() -> None:
    texts = ["x0 +", "7.0", "x0*zz", "log(x0 - 9.0)", "x0 +", "x0*x1"]
    stage = _stage(texts)
    assert one.path_fit("log(x0 - 9.0)", NAMES, X, Y, "relative") is None and one.path_fit("7.0", NAMES, X, Y, "relative") is None

    class Texts(FixedFormulasProposer):
        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):  # type: ignore[no-untyped-def]
            return [type("P", (), {"formula": text, "proposer_id": "texts"})() for text in self._formulas]

    stage = one.OneOfEachFit(Texts(texts))
    assert [p.formula for p in stage.fit_and_propose(FRAME, target_col="__target__")] == texts and stage.copies == []


def test_the_first_few_are_handed_on_after_the_copies_are_out() -> None:
    texts = ["2.0*x0*exp(-0.5*x1)", "2.1*x0*exp(-0.5*x1)", "1.9*x0*exp(-0.5*x1)", "x0 + x1", "x0*x1", "x0", "x1"]
    stage = _stage(texts, keep=3)
    assert [p.formula for p in stage.fit_and_propose(FRAME, target_col="__target__")] == ["2.0*x0*exp(-0.5*x1)", "x0 + x1", "x0*x1"]
    assert stage.report()["proposed"] == 7 and stage.report()["handed_on"] == 3 and len(stage.copies) == 2
    # by text alone the three copies would have taken all three places
    assert texts[:3] == ["2.0*x0*exp(-0.5*x1)", "2.1*x0*exp(-0.5*x1)", "1.9*x0*exp(-0.5*x1)"]


def test_the_noise_model_is_the_path_s_and_the_stage_s_own_record_is_handed_on() -> None:
    inner = FixedFormulasProposer(["x0"])
    inner.failures = ["member 1: TimeoutError"]          # type: ignore[attr-defined]
    inner.last_run = {"seconds": 31.0}                   # type: ignore[attr-defined]
    stage = one.OneOfEachFit(inner, noise="absolute")
    stage.fit_and_propose(FRAME, target_col="__target__")
    assert stage._noise == "absolute" and stage.proposer_id == "fixed_formulas" and stage.failures == ["member 1: TimeoutError"]
    assert stage.last_run["seconds"] == 31.0 and stage.last_run["one_of_each_fit"]["proposed"] == 1
    with pytest.raises(RuntimeError, match="no Julia"):
        one.OneOfEachFit(FixedFormulasProposer(["x0"], fail="no Julia")).fit_and_propose(FRAME, target_col="__target__")
