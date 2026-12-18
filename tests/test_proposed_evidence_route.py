"""Audit-only regression cases for the proposed evidence checks."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest

from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.discovery_l2 import evidence_route as route
from apedp_dyn.epistemic.active_experimentalist import (
    design_information_orders,
    expected_information_gain,
    referee_handoff,
)
from apedp_dyn.epistemic.research_controller import ResearchController
from apedp_dyn.proposers.portfolio import FixedFormulasProposer
from apedp_referee.experiment_ledger import HoldoutContaminationError
from apedp_referee.trial_ledger import CandidateTrialLedger
from tests.test_default_route import _problem
from tests.test_dyn_ehi_phase5_pins import _isotherm_frame


@pytest.fixture
def rivals():
    rng = np.random.default_rng(535)
    x = rng.uniform(1, 2, (150, 1))
    y = x[:, 0] + 0.001 * rng.normal(size=len(x))
    return [
        cc.fit_candidate("quadratic", lambda a: a**2, x, y, "absolute"),
        cc.fit_candidate("linear", lambda a: a, x, y, "absolute"),
    ], rng.uniform(1, 2, (100, 1))


@pytest.mark.parametrize("reverse", [True, False])
def test_order_cannot_replace_observations(rivals, reverse):
    candidates, pool = rivals
    if reverse:
        candidates.reverse()
    good = route.contrast_confirm(candidates, pool, lambda rows: pool[rows, 0], noise="absolute")
    assert good.verdict == cc.UNIQUE and good.survivor == "linear"
    bad = route.contrast_confirm(
        candidates, pool, lambda rows: np.full(len(rows), np.nan), noise="absolute"
    )
    assert bad.verdict == cc.NO_SURVIVOR and bad.survivor is None
    assert bad.rows_read == good.rows_read and bad.design_sha256 == good.design_sha256
    assert not bad.eliminated and "error" in bad.survivor_fit


@pytest.mark.parametrize(
    "response",
    [
        lambda n: np.full(n, np.inf),
        lambda n: np.full(n, -np.inf),
        lambda n: np.r_[np.nan, np.zeros(n - 1)],
        lambda n: np.zeros(n - 1),
        lambda n: np.ones((n, 1)),
        lambda n: np.ma.masked_all(n),
        lambda n: np.ones(n, dtype=complex),
        lambda n: [[], [0.0]],
        lambda n: None,
    ],
)
def test_invalid_measurement_batch_cannot_produce_a_survivor(rivals, response):
    candidates, pool = rivals
    result = route.contrast_confirm(
        candidates, pool, lambda rows: response(len(rows)), noise="absolute"
    )
    assert result.verdict == cc.NO_SURVIVOR and result.survivor is None


def test_empty_pool_cannot_confirm_without_measuring(rivals):
    candidates, pool = rivals
    result = route.contrast_confirm(
        candidates, pool[:0], lambda rows: pytest.fail("unexpected read")
    )
    assert result.verdict == cc.NO_SURVIVOR and result.rows_read == 0


def test_a_refused_slice_is_never_retried_or_reinterpreted(rivals):
    candidates, pool = rivals
    calls = []

    def refuse(rows):
        calls.append(rows)
        raise HoldoutContaminationError("consumed")

    with pytest.raises(HoldoutContaminationError):
        route.contrast_confirm(candidates, pool, refuse, noise="absolute")
    assert len(calls) == 1


def test_a_nonfinite_test_statistic_cannot_confirm(monkeypatch, rivals):
    candidates, pool = rivals
    monkeypatch.setattr(cc.stats.f, "sf", lambda *args: np.nan)
    out = route.contrast_confirm(candidates, pool, lambda rows: pool[rows, 0], noise="absolute")
    assert out.verdict == cc.NO_SURVIVOR and out.survivor is None
    assert "p_value" in out.survivor_fit["error"]


@pytest.mark.parametrize("noise", [0.002, 0.0])
def test_missing_pool_reaches_neither_report_nor_accepted_trial(tmp_path, noise):
    columns, y, pool, _ = _problem(lambda a, b: a * b, noise=noise)
    ledger = CandidateTrialLedger(tmp_path / "trials.jsonl")
    out = route.discover_law(
        columns,
        y,
        pool,
        lambda rows: np.full(len(rows), np.nan),
        proposer=FixedFormulasProposer(["a+b"]),
        ledger=ledger,
        search_id="setup",
    )
    assert out["action"] == "invalid_evidence" and not out["reported"]
    assert out["law"] is out["law_as_confirmed"] is out["main_search"].law is None
    assert not out["vouching"]["applied"]
    (trial,) = CandidateTrialLedger(tmp_path / "trials.jsonl").get_records()
    assert trial.status == "invalid_evidence" and trial.metadata["reported"] is False
    assert trial.metadata["rows_read"] > 0
    assert np.isnan(trial.selection_statistic)
    assert trial.metadata["selection_metric"] == "contrast_confirmation"


@pytest.mark.parametrize("failure", ["", "synthetic failure"])
def test_failed_or_empty_search_does_not_upgrade_a_tentative_equation(tmp_path, failure):
    columns, y, pool, measure = _problem(lambda a, b: -4 * a - 0.2 * b, noise=0.002)
    ledger = CandidateTrialLedger(tmp_path / "trials.jsonl")
    out = route.discover_law(
        columns,
        y,
        pool,
        measure,
        proposer=FixedFormulasProposer([], fail=failure),
        ledger=ledger,
    )
    assert not out["complete"] and not out["reported"] and out["law"] is None
    assert out["tentative_law"] and out["action"] == "incomplete_search"
    assert out["refined"].law is out["main_search"].law is None
    assert out["search_proposals"] == 0 and not out["vouching"]["applied"]
    assert bool(out["proposer_failures"]) is bool(failure)
    (trial,) = ledger.get_records()
    assert trial.status == "incomplete_search" and trial.metadata["reported"] is False


def test_valid_search_still_reports_and_records_one_trial(tmp_path):
    columns, y, pool, measure = _problem(lambda a, b: -4 * a - 0.2 * b, noise=0.002)
    ledger = CandidateTrialLedger(tmp_path / "trials.jsonl")
    out = route.discover_law(
        columns,
        y,
        pool,
        measure,
        proposer=FixedFormulasProposer(["a+b", "a*b", "a-b**2"]),
        ledger=ledger,
    )
    assert out["complete"] and out["reported"] and out["law"]
    assert out["search_proposals"] == 3 and out["vouching"]["applied"]
    (trial,) = ledger.get_records()
    assert trial.metadata["reported"] is True and trial.metadata["selection_pool_size"] >= 3


def test_ui_discloses_search_failure_and_withholds_confirmation(monkeypatch):
    from apedp_dyn.ui import route_endpoint as ui

    columns, y, *_ = _problem(lambda a, b: -4 * a - 0.2 * b, noise=0.002)
    proposer = FixedFormulasProposer([], fail="synthetic failure")
    monkeypatch.setattr(ui, "_proposer", lambda budget: (proposer, "synthetic"))
    out = ui.route_reading(columns, y, ask=True, evidence_checks=True)
    assert out["action"] == "incomplete_search" and not out["complete"]
    assert not out["reported"] and out["label"] is None
    assert out["proposer_failure_count"] and out["confirmation"]["status"] == "no report"
    assert "synthetic failure" not in json.dumps(out)
    assert out["evidence_checks_status"] == "experimental"


def test_each_experiment_predicts_at_its_own_location():
    hypotheses = {"up": lambda x: x, "down": lambda x: -x}
    orders = design_information_orders(hypotheses, (-1, 1), 1.0)
    assert len(orders) == 2
    for order in orders:
        ((lo, hi),) = order.target_ranges
        x = order.predicted_outcomes["up"]
        assert lo <= x <= hi
        assert order.predicted_outcomes["down"] == -x
        assert order.expected_information_gain == pytest.approx(
            expected_information_gain(hypotheses, x, 1)
        )
    assert orders[0].predicted_outcomes is not orders[1].predicted_outcomes


def test_feasible_design_scores_each_location_only_once():
    seen = set()

    def model(x):
        assert abs(x) >= 0.5 and x not in seen
        seen.add(x)
        return x

    orders = design_information_orders(
        {"up": model, "down": lambda x: -x},
        (-1, 1),
        1.0,
        feasible_ranges=((-1, -0.5), (0.5, 1)),
        grid_n=9,
    )
    assert len(orders) == 2 and len(seen) == 6


def test_gain_resolves_separated_and_duplicate_predictions():
    for gap in (20, 1_000, 10_000, 100_000):
        gain = expected_information_gain({"a": lambda x: x, "b": lambda x: -x}, gap / 2, 1)
        assert gain == pytest.approx(np.log(2))
    three = {"a": lambda x: x, "b": lambda x: x, "c": lambda x: -x}
    assert expected_information_gain(three, 10000, 1) == pytest.approx(
        np.log(3) - 2 * np.log(2) / 3
    )


def test_same_count_with_opposite_readings_produces_different_evidence():
    models = {"up": lambda x: x, "down": lambda x: -x}
    reports = []
    for sign in (1, -1):

        def acquire(order, sign=sign):
            x = np.linspace(*order.target_ranges[0], 4)
            return np.r_[x, -100, x[-1]], np.r_[sign * x, 0, np.nan]

        result = ResearchController("synthetic").run_investigation(
            _isotherm_frame(),
            models,
            domain=(0, 1),
            sigma_noise=1,
            acquisition=acquire,
        )
        assert result.outcome == "EVIDENCE_INTEGRATED_AWAITING_REFEREE"
        assert result.belief.data_quality_rejections == 2
        assert len(result.referee_handoff["observations"]["y_obs"]) == 4
        assert result.referee_handoff["up" if sign == 1 else "down"]["residuals"] == (0.0,) * 4
        assert result.order is not None
        json.dumps(asdict(result), allow_nan=False)
        reports.append(result)
    assert reports[0].referee_handoff != reports[1].referee_handoff


def test_a_previous_run_cannot_supply_a_new_handoff():
    controller = ResearchController("synthetic")
    models = {"up": lambda x: x, "down": lambda x: -x}
    options = {"domain": (0, 1), "sigma_noise": 1}
    first = controller.run_investigation(
        _isotherm_frame(), models, acquisition=lambda order: ([1.0], [1.0]), **options
    )
    second = controller.run_investigation(
        _isotherm_frame(), models, acquisition=lambda order: ([1.0], [np.nan]), **options
    )
    assert first.belief.data_quality_rejections == 0
    assert first.referee_handoff and not second.referee_handoff
    assert second.outcome == "ABSTAINED"


def test_handoff_cannot_overwrite_observations_or_include_nonfinite_predictions():
    with pytest.raises(ValueError, match="reserved"):
        referee_handoff({"observations": lambda x: x}, np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="finite"):
        referee_handoff({"bad": lambda x: np.nan}, np.array([1.0]), np.array([0.0]))


def test_masked_observations_never_reach_the_referee():
    models = {"up": lambda x: x, "down": lambda x: -x}
    result = ResearchController("synthetic").run_investigation(
        _isotherm_frame(),
        models,
        domain=(0, 1),
        sigma_noise=1,
        acquisition=lambda _: (np.ones(2), np.ma.array([1, 999], mask=[False, True])),
    )
    assert result.referee_handoff["observations"]["y_obs"] == (1.0,)
    assert result.belief.data_quality_rejections == 1


def test_complex_observations_cannot_be_silently_projected_to_real_values():
    models = {"up": lambda x: x, "down": lambda x: -x}
    with pytest.raises(ValueError, match="real"):
        ResearchController("synthetic").run_investigation(
            _isotherm_frame(),
            models,
            domain=(0, 1),
            sigma_noise=1,
            acquisition=lambda _: (np.ones(1), np.array([1 + 2j])),
        )


def test_default_ui_keeps_the_existing_route(monkeypatch):
    from apedp_dyn.ui import route_endpoint as ui

    def unexpected(*args, **kwargs):
        pytest.fail("experimental route must be explicitly requested")

    columns, y, *_ = _problem(lambda a, b: -4 * a - 0.2 * b, noise=0.002)
    monkeypatch.setattr(ui.evidence_route, "discover_law", unexpected)
    monkeypatch.setattr(ui, "_proposer", lambda budget: (None, "synthetic"))
    out = ui.route_reading(columns, y)
    assert out["action"] != "not_run"
    assert "evidence_checks_status" not in out
