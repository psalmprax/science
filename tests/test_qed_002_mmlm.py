"""Tests for the frozen QED-002 MMLM multisystem experiment."""
from __future__ import annotations

import numpy as np
import pytest

from scripts import benchmark_qed_002_mmlm as benchmark
from apedp_dyn.qed.arms import ABSTAINED
from apedp_dyn.qed.library import TermLibrary
from apedp_dyn.qed.objective import BudgetExhausted, SupportObjective
from apedp_dyn.qed.qaoa import QuboRefusal
from apedp_mmlm.quantum_discovery import (
    MMLMQEDProposer,
    _pair_exchange_candidate_order,
    build_sparse_hubo_surrogate,
)
from scripts.benchmark_qed_002_mmlm import (
    FAMILIES,
    OBJECTIVE_BUDGET,
    _paired_comparison,
    build_task,
)


def test_all_six_families_are_represented_by_the_fixed_library():
    library_names = set(build_task("harmonic", 0).library.names)
    assert set(FAMILIES) == {
        "harmonic",
        "duffing",
        "pendulum",
        "cubic_drag",
        "cross_damping",
        "biased_oscillator",
    }
    for family, variants in FAMILIES.items():
        assert len(variants) == 3
        for named_coefficients in variants:
            assert {name for name, _ in named_coefficients} <= library_names


def test_task_generation_is_deterministic_and_development_only_objective_hides_truth():
    first = build_task("duffing", 1, data_seed=20261288, budget=64)
    second = build_task("duffing", 1, data_seed=20261288, budget=64)

    np.testing.assert_array_equal(first.dev_states, second.dev_states)
    np.testing.assert_array_equal(first.dev_target, second.dev_target)
    np.testing.assert_array_equal(first.holdout_states, second.holdout_states)
    np.testing.assert_array_equal(first.holdout_target, second.holdout_target)
    assert first.truth_names == ("x", "v", "x^3")
    assert first.dev_states.shape == (4 * 240, 2)
    assert first.dev_target.shape == (4 * 240,)
    assert first.holdout_states.shape == (240, 2)

    objective = first.objective()
    assert objective.budget == 64
    assert objective.design.shape[0] == first.dev_states.shape[0]
    assert not hasattr(objective, "holdout_states")
    assert not hasattr(objective, "truth_support")
    assert not hasattr(objective, "truth_coefficients")


def test_holdout_starts_from_a_distinct_initial_condition():
    task = build_task("pendulum", 0, data_seed=20261205)
    assert not np.allclose(task.dev_states[0], task.holdout_states[0])
    assert np.all(np.isfinite(task.dev_states))
    assert np.all(np.isfinite(task.dev_target))
    assert np.all(np.isfinite(task.holdout_states))
    assert np.all(np.isfinite(task.holdout_target))


@pytest.mark.slow
def test_mmlm_qed_proposer_respects_the_shared_objective_fit_budget():
    task = build_task("harmonic", 0, data_seed=20261205, budget=OBJECTIVE_BUDGET)
    proposer = MMLMQEDProposer(screened_top_k=5, depth=2, shots=512)
    result = proposer.run_task(task, seed=101)

    assert result.arm == "mmlm_hubo_qaoa"
    assert result.evaluations <= OBJECTIVE_BUDGET
    assert result.budget == OBJECTIVE_BUDGET
    assert result.status in {"searched", "abstained"}
    if result.status == "searched":
        assert result.best is not None
        assert np.isfinite(result.best.objective)
        assert set(result.detail["candidate_source_counts"]) == {
            "hubo_surrogate_argmin",
            "top_hubo_energy",
            "qaoa_measurement",
        }
        assert result.detail["qaoa_unique_candidates_scored"] <= result.detail["candidates_offered"]
        assert result.detail["selected_candidate_sources"]
        assert result.detail["qaoa_candidates_sampled"] >= result.detail["qaoa_unique_candidates_scored"]


def test_sparse_hubo_cubic_screen_uses_quality_rank_not_library_index():
    """The cubic subset must preserve singleton score ranking."""
    rng = np.random.default_rng(77)
    states = rng.normal(size=(500, 10))
    library = TermLibrary.from_specs(
        tuple((f"z{index}", lambda s, j=index: s[:, j]) for index in range(10))
    )
    design = library.design_matrix(states)
    target = (
        0.05 * design[:, 2]
        + 0.20 * design[:, 6]
        + 0.30 * design[:, 7]
        + 0.40 * design[:, 8]
        + 0.50 * design[:, 9]
    )
    objective = SupportObjective(library, design, target, penalty=0.0, budget=25)
    hubo, used = build_sparse_hubo_surrogate(
        objective.evaluate, 10, screened_top_k=5, include_cubic=True
    )
    assert used == 25
    assert len(hubo.cubic) == 4
    cubic_members = sorted({index for triple in hubo.cubic for index in triple[:3]})
    assert cubic_members == [6, 7, 8, 9]


def test_mmlm_proposer_abstains_when_surrogate_search_is_incomplete(monkeypatch):
    """Partial surrogate fits must not be surfaced as a selected equation."""
    task = build_task("harmonic", 0, budget=64)
    proposer = MMLMQEDProposer()

    def exhaust(objective, rng):
        objective.evaluate((0,))
        raise BudgetExhausted("injected partial-budget exhaustion")

    monkeypatch.setattr(proposer, "run_on_objective", exhaust)
    result = proposer.run_task(task, seed=3)
    assert result.status == ABSTAINED
    assert result.best is None
    assert "partial-budget exhaustion" in result.reason
    assert result.evaluations == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"screened_top_k": 1}, "screened_top_k"),
        ({"depth": 0}, "depth"),
        ({"shots": 0}, "shots"),
    ],
)
def test_mmlm_qed_configuration_rejects_invalid_search_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        MMLMQEDProposer(**kwargs)


def test_paired_statistics_use_systems_not_repeated_search_seeds():
    """Replicated search seeds must not turn one generated system into n tests."""
    rows = []
    for arm, outcome in (("mmlm_hubo_qaoa", True), ("random_restart", False)):
        for seed in (101, 202, 303, 404):
            rows.append(
                {
                    "task_id": "system-1",
                    "arm": arm,
                    "search_seed": seed,
                    "primary_success": outcome,
                }
            )
    result = _paired_comparison(rows, "random_restart")
    assert result["paired_systems"] == 1
    assert result["mmlm_system_wins"] == 1
    assert result["discordant_systems"] == 1
    assert result["one_sided_exact_p"] == pytest.approx(0.5)


def test_benchmark_cli_reports_system_level_comparison_fields(tmp_path, monkeypatch, capsys):
    """The CLI must print the same keys that the non-pseudoreplicated test returns."""
    fake_record = {
        "scope": {
            "eligible_systems": 18,
            "requested_systems": 18,
            "identifiability_gate": {"passed": True},
        },
        "arm_summary": {},
        "paired_mmlm_comparisons": {
            "random_restart": {
                "mmlm_system_wins": 1,
                "mmlm_system_losses": 2,
                "ties": 15,
                "one_sided_exact_p": 0.5,
                "holm_adjusted_p": 1.0,
            }
        },
        "mmlm_only_successful_blocks": 0,
        "mmlm_only_successful_systems": 0,
        "reproducibility": {},
    }
    monkeypatch.setattr(benchmark, "run_benchmark", lambda **kwargs: dict(fake_record))
    output_path = tmp_path / "fake_qed_002.json"
    code = benchmark.main(["--output", str(output_path)])

    assert code == 0
    assert output_path.exists()
    output = capsys.readouterr().out
    assert "MMLM vs random_restart" in output
    assert "system_wins=1 system_losses=2 ties=15" in output


def test_sparse_hubo_rejects_malformed_public_arguments_and_bit_assignments():
    from apedp_mmlm.quantum_discovery import HigherOrderSurrogate

    objective = build_task("harmonic", 0, budget=64).objective()
    with pytest.raises(QuboRefusal, match="positive integer"):
        build_sparse_hubo_surrogate(objective.evaluate, True)
    with pytest.raises(QuboRefusal, match="screened_top_k"):
        build_sparse_hubo_surrogate(objective.evaluate, 10, screened_top_k=1)

    surrogate = HigherOrderSurrogate(
        offset=0.0,
        linear=(0.0, 1.0),
        quadratic=((0, 1, -0.5),),
        cubic=(),
    )
    with pytest.raises(QuboRefusal, match="only 0 or 1"):
        surrogate.energy((0, 2))
    with pytest.raises(QuboRefusal, match="finite"):
        HigherOrderSurrogate(
            offset=0.0,
            linear=(float("nan"),),
            quadratic=(),
            cubic=(),
        )


def test_qed_v2_shortlist_reserves_a_slot_for_a_qaoa_only_candidate():
    """The four-slot exchange shortlist must score a measured candidate beyond HUBO's top eight."""
    sources = {
        10: {"hubo_surrogate_argmin", "top_hubo_energy"},
        11: {"top_hubo_energy"},
        12: {"top_hubo_energy"},
        13: {"top_hubo_energy"},
        14: {"top_hubo_energy"},
        15: {"top_hubo_energy"},
        16: {"top_hubo_energy"},
        17: {"top_hubo_energy"},
        18: {"qaoa_measurement"},
        19: {"qaoa_measurement"},
    }
    ordered = _pair_exchange_candidate_order(
        surrogate_mask=10,
        top_hubo_masks=[10, 11, 12, 13, 14, 15, 16, 17],
        qaoa_ordered_masks=[18, 19, 10, 11],
        candidate_sources=sources,
    )
    assert ordered[:4] == [10, 18, 11, 12]
    assert sources[18] == {"qaoa_measurement"}


def test_qed_v2_shortlist_is_stable_when_qaoa_has_no_exclusive_candidate():
    """If QAOA samples are already among HUBO candidates, do not invent novelty."""
    sources = {
        10: {"hubo_surrogate_argmin", "top_hubo_energy", "qaoa_measurement"},
        11: {"top_hubo_energy", "qaoa_measurement"},
        12: {"top_hubo_energy"},
    }
    ordered = _pair_exchange_candidate_order(
        surrogate_mask=10,
        top_hubo_masks=[10, 11, 12],
        qaoa_ordered_masks=[10, 11],
        candidate_sources=sources,
    )
    assert ordered[:3] == [10, 11, 12]
