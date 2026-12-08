from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from replay_historical_candidate_pool import (  # noqa: E402
    HistoricalCandidatePoolProposer,
    _problem_for_key,
    evaluator_truth_source_candidate_ids,
)
from run_historical_candidate_pool_batch import (  # noqa: E402
    select_batch_cases,
    systematic_sample_indices,
)


def test_historical_candidate_pool_proposer_emits_only_the_supplied_formulas():
    source = [
        {"given": "a + b", "source": "search", "counted": "the law"},
        {"given": "a*b", "source": "value_once", "counted": "wrong"},
        {"given": "", "source": "broken"},
    ]
    proposer = HistoricalCandidatePoolProposer(source)
    proposals = proposer.fit_and_propose(
        train_data={"target": [999.0]},
        target_col="target",
        guesses=("not-read",),
        evaluator_truth="must-not-be-passed",
    )

    assert proposer.proposer_id == "historical_candidate_pool_replay"
    assert all("counted" not in item for item in proposer._candidates)
    assert [item.formula for item in proposals] == ["a + b", "a*b"]
    assert [item.candidate_id for item in proposals] == ["historical:0000", "historical:0001"]
    assert all(item.proposer_id == proposer.proposer_id for item in proposals)
    assert proposer.last_run == {
        "status": "replayed",
        "source": "historical_recorded_candidate_pool",
        "candidate_count": 3,
        "proposal_count": 2,
        "invalid_formula_records": 1,
    }


def test_historical_candidate_pool_proposer_is_deterministic():
    candidates = [{"given": "a + b"}, {"given": "a - b"}]
    one = HistoricalCandidatePoolProposer(candidates).fit_and_propose({})
    two = HistoricalCandidatePoolProposer(candidates).fit_and_propose({})
    assert [(p.candidate_id, p.formula) for p in one] == [
        (p.candidate_id, p.formula) for p in two
    ]


def test_round2_problem_is_regenerated_from_the_pinned_seed_and_noise():
    key = "20261202|WRONG-REPORT-DIAGNOSIS-2026-12|drawn2|160|292"
    problem = _problem_for_key("drawn2", key)
    assert problem.key == key
    assert problem.noise == 0.01
    rows = problem.rows()
    assert len(rows["X"]) > 0
    assert len(rows["pool_X"]) > 0


def test_replay_rejects_unimplemented_historical_sets():
    import pytest

    with pytest.raises(ValueError, match="supports only 'drawn2'"):
        _problem_for_key("drawn3", "not-a-drawn2-key")


def test_evaluator_labels_are_mapped_after_search_without_entering_the_proposer():
    historical = [
        {"given": "a + b", "counted": "the law", "source": "search"},
        {"given": "a*b", "counted": "wrong", "source": "search"},
        {"given": "", "counted": "the law", "source": "broken"},
    ]
    proposer = HistoricalCandidatePoolProposer(historical)
    assert all("counted" not in item for item in proposer._candidates)
    assert evaluator_truth_source_candidate_ids(historical, proposer.proposer_id) == [
        ("historical_candidate_pool_replay", "historical:0000")
    ]


def test_systematic_sample_indices_are_midpoint_spaced_and_repeatable():
    assert systematic_sample_indices(100, 4) == [12, 37, 62, 87]
    assert systematic_sample_indices(5, 5) == [0, 1, 2, 3, 4]
    assert systematic_sample_indices(5, 0) == []


def test_systematic_sample_rejects_invalid_sizes():
    import pytest

    with pytest.raises(ValueError, match="cannot exceed"):
        systematic_sample_indices(3, 4)
    with pytest.raises(ValueError, match="non-negative"):
        systematic_sample_indices(3, -1)


def test_batch_case_selection_spans_the_record_and_shards_without_overlap():
    record = {
        "rows": [
            {
                "problem_key": f"problem-{row_index}",
                "readings": [{"seed": 0}, {"seed": 1}],
            }
            for row_index in range(10)
        ]
    }
    whole = select_batch_cases(record, sample_size=8)
    shards = [
        select_batch_cases(record, sample_size=8, shard=index, shards=3)
        for index in range(3)
    ]
    flattened = sorted(
        (item for shard in shards for item in shard),
        key=lambda item: item["population_index"],
    )
    assert flattened == whole
    assert len({item["population_index"] for item in flattened}) == 8
    assert whole[0]["population_index"] == 1
    assert whole[-1]["population_index"] == 18


def test_batch_case_selection_requires_valid_record_and_shard():
    import pytest

    with pytest.raises(ValueError, match="rows array"):
        select_batch_cases({}, sample_size=0)
    with pytest.raises(ValueError, match="shards"):
        select_batch_cases({"rows": []}, sample_size=0, shards=0)
    with pytest.raises(ValueError, match="shard"):
        select_batch_cases({"rows": []}, sample_size=0, shard=1, shards=1)
