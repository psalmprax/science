"""Focused experimental arm tests, not a scientific promotion result."""

import numpy as np
import pytest

from apedp_dyn.discovery_l2 import contrast_beyond as cb
from apedp_dyn.discovery_l2.contrast_beyond_multi_confirm import hybrid_multi_confirm


def table():
    X = np.linspace(1.0, 5.0, 40)[:, None]
    y = 2 * X[:, 0]
    law = {"law": "2*x0", "size": 2, "table_error": 0.01}
    return X, y, law


def test_two_distinct_independent_sharp_readings_required():
    X, y, law = table()
    asked = []

    def source(row):
        asked.append(tuple(row))
        return 2 * row[0]

    out = hybrid_multi_confirm(
        [law], ["x0"], X, y, [(1.0, 5.0)], source, incumbent=law, measurements=1, seed=1
    )
    assert out.report is None and len(asked) == 1
    asked.clear()
    out = hybrid_multi_confirm(
        [law], ["x0"], X, y, [(1.0, 5.0)], source, incumbent=law, measurements=2, seed=1
    )
    assert out.report == law and len(set(asked)) == 2 and all(r[0] < 1 or r[0] > 5 for r in asked)
    assert all(a.why == "check" for a in out.asked)


def test_refutes_wrong_outer_prediction_and_no_answer_does_not_confirm():
    X, y, law = table()
    out = hybrid_multi_confirm(
        [law], ["x0"], X, y, [(1.0, 5.0)], lambda row: -2 * row[0], incumbent=law, measurements=4
    )
    assert out.report is None and out.verdict == "refuted"
    out = hybrid_multi_confirm(
        [law], ["x0"], X, y, [(1.0, 5.0)], lambda row: None, incumbent=law, measurements=4
    )
    assert out.report is None


def test_no_budget_and_candidate_metadata_not_used_for_selection():
    X, y, law = table()
    with_truth = {**law, "counted": "wrong"}
    without_truth = {**law, "counted": "the law"}

    def source(row):
        return 2 * row[0]

    a = hybrid_multi_confirm([with_truth], ["x0"], X, y, [(1.0, 5.0)], source, measurements=4)
    b = hybrid_multi_confirm([without_truth], ["x0"], X, y, [(1.0, 5.0)], source, measurements=4)
    assert a.asked == b.asked and a.verdict == b.verdict and a.report["law"] == b.report["law"]
    assert (
        hybrid_multi_confirm([law], ["x0"], X, y, [(1.0, 5.0)], source, measurements=0).report
        is None
    )
    with pytest.raises(ValueError):
        hybrid_multi_confirm([law], ["x0"], X, y, [(1.0, 5.0)], source, measurements=-1)


def test_split_never_counts_as_independent_head_check(monkeypatch):
    X, y, law = table()
    rival = {"law": "3*x0", "size": 2, "table_error": 0.01}
    calls = []
    original = cb._Run.ask

    def trace(self, row, why, head=None):
        calls.append((why, head is not None))
        return original(self, row, why, head)

    monkeypatch.setattr(cb._Run, "ask", trace)
    result = hybrid_multi_confirm(
        [law, rival], ["x0"], X, y, [(1.0, 5.0)], lambda row: 2 * row[0], measurements=3, seed=2
    )
    assert calls[0] == ("split", False)
    assert sum(why == "check" and head for why, head in calls) == 2
    assert result.report == law
