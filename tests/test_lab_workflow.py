"""End-to-end development and one-shot confirmation regressions."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.epistemic.lab_referee import confirm, screen
from apedp_dyn.lab.study import design_digest, plan_study, seal
from apedp_referee.experiment_ledger import FullLineageExperimentLedger, HoldoutContaminationError


def _study(noise=0):
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.normal(size=(288, 2)), columns=["x", "z"])
    y = (data.x**2 - 2 * data.z).to_numpy() + noise * rng.normal(size=len(data))
    pool = data.iloc[128:192]
    plan = plan_study(
        data.iloc[:128].assign(target=y[:128]), pool, study_id="quadratic", domain="test", budget=16
    )
    chosen = [row["row"] for row in plan["experiments"]]
    result = screen(plan, y[128:192][chosen])
    assert result["status"] == "unique"
    assert all(row["observed"] is None for row in plan["experiments"])
    return result, data.iloc[192:], y[192:], pool.drop(pool.index[chosen])


def _confirm(record, frame, measure, path, name="fresh"):
    return confirm(
        record,
        frame,
        measure,
        ledger=FullLineageExperimentLedger(path),
        dataset_id="synthetic",
        slice_id=name,
    )


@pytest.mark.parametrize(("noise", "method"), [(0, "exact fit"), (0.01, "contrast")])
def test_confirmation_replays_screen_once(tmp_path, noise, method):
    result, frame, y, _ = _study(noise)
    path = tmp_path / "ledger.jsonl"
    assert result["referee"]["method"] == method
    outcome = _confirm(result, frame, lambda rows: y[rows], path)
    assert outcome["confirmation"]["status"] == "survived"
    assert "confirmation" not in result
    assert FullLineageExperimentLedger(path).get_holdout_inspection_counts() == {
        ("synthetic", "fresh"): 1
    }
    with pytest.raises(HoldoutContaminationError):
        _confirm(result, frame.iloc[::-1], lambda _: pytest.fail("re-read"), path, "renamed")


@pytest.mark.parametrize("change", ["winner", "evidence", "forecast", "calibration", "observation"])
def test_changed_screen_rejected_before_measurement(tmp_path, change):
    result, frame, _, _ = _study()
    if change == "winner":
        result["winner"] = next(
            c["id"] for c in result["candidates"] if c["id"] != result["winner"]
        )
    elif change == "evidence":
        result["referee"]["rows"] += 1
    elif change == "forecast":
        result["candidates"][0]["predictions"][0] += 1
        rows = [dict(row, observed=None) for row in result["experiments"]]
        result["provenance"]["design_sha256"] = design_digest(dict(result, experiments=rows))
    elif change == "calibration":
        result["calibration"]["pool_rows"].clear()
    else:
        result["experiments"][0]["observed"] = None
    with pytest.raises(ValueError):
        _confirm(
            seal(result),
            frame,
            lambda _: pytest.fail("unexpected exposure"),
            tmp_path / "ledger.jsonl",
        )


def test_unused_pool_inputs_still_belong_to_development(tmp_path):
    result, _, _, unused = _study()
    with pytest.raises(HoldoutContaminationError):
        _confirm(
            result, unused, lambda _: pytest.fail("unexpected exposure"), tmp_path / "ledger.jsonl"
        )


@pytest.mark.parametrize("mode", ["invalid", "interrupted", "wrong"])
def test_unsuccessful_measurement_consumes_slice_across_restart(tmp_path, mode):
    result, frame, y, _ = _study()
    path = tmp_path / "ledger.jsonl"

    def measure(rows):
        if mode == "interrupted":
            raise OSError("instrument offline")
        return -y[rows] if mode == "wrong" else np.full(len(rows), np.nan)

    if mode == "interrupted":
        with pytest.raises(OSError):
            _confirm(result, frame, measure, path)
    else:
        outcome = _confirm(result, frame, measure, path)
        assert outcome["confirmation"]["status"] == (
            "rejected" if mode == "wrong" else "invalid_evidence"
        )
    assert ("synthetic", "fresh") in FullLineageExperimentLedger(path).get_burned_holdouts()
    with pytest.raises(HoldoutContaminationError):
        _confirm(result, frame.iloc[::-1], lambda _: pytest.fail("re-read"), path, "renamed")


def test_failed_plugin_does_not_inherit_the_previous_search_size():
    def broken(*args, **kwargs):
        raise RuntimeError("model unavailable")

    proposal = SimpleNamespace(formula="x", metadata={"selection_pool_size": 42})
    stages = [
        SimpleNamespace(proposer_id="first", fit_and_propose=lambda *a, **k: [proposal]),
        SimpleNamespace(proposer_id="second", fit_and_propose=broken),
    ]
    plan = plan_study(
        pd.DataFrame({"x": [1, 2, 3], "target": [2, 4, 6]}),
        pd.DataFrame({"x": [5]}),
        study_id="trial_counts",
        domain="test",
        budget=1,
        proposers=stages,
    )
    assert plan["status"] == "incomplete_search" and not plan["experiments"]
    assert [s["trials"] for s in plan["searches"]] == [42, 1]
