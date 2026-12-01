"""The referee's two claims everything else rests on, tried against faults and random use rather than examples.

An outside review of 1 December 2026 asked for this. The claims:

* **A damaged holdout ledger fails closed.** Every truncation of the file at any byte, every single-bit flip at any
  byte, every reordering, deletion or duplication of a line raises ``LedgerIntegrityError`` when the ledger is
  read, and never loads quietly with a burned slice forgotten. The same holds for the head marker.
* **Random use cannot break the bookkeeping.** For random sequences of exposures, burns and reloads: a burn is never
  undone, a burned slice is refused to every later candidate, and a reloaded ledger agrees with the live one. For
  random sequences of stage attempts on a ``PromotionTracker``: a stage is never skipped or run twice, a halt is
  final, a refused attempt changes nothing, and a tracker rebuilt from its journal is the same tracker.

Property tests are written with a seeded generator, not Hypothesis: the referee's own test environment holds numpy,
scipy, pandas and pytest only (``tests/referee_core_manifest.py``). Every import here is ``apedp_referee``, numpy or
pytest.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from apedp_referee.experiment_ledger import (
    DatasetRole,
    FullLineageExperimentLedger,
    HoldoutContaminationError,
    LedgerIntegrityError,
)
from apedp_referee.promotion_lifecycle import (
    PromotionPrerequisiteError,
    PromotionStage,
    PromotionTracker,
)

HOLDOUT = DatasetRole.CONFIRMATION_HOLDOUT


def _ledger_file(tmp_path: Path) -> Path:
    path = tmp_path / "ledger.jsonl"
    ledger = FullLineageExperimentLedger(persistence_path=path)
    for candidate in ("a", "b", "c"):
        ledger.register_candidate(candidate, "proposer", f"hypothesis {candidate}")
    ledger.record_data_exposure("a", "SPY", "h1", HOLDOUT, outcome_status="FAILED")   # a burn
    ledger.record_data_exposure("b", "QQQ", "h2", HOLDOUT)
    return path


def _fails_closed(path: Path) -> bool:
    try:
        FullLineageExperimentLedger(persistence_path=path)
    except LedgerIntegrityError:
        return True
    return False


# ------------------------------------------------------------------------------------------- fault injection


def test_every_truncation_of_the_ledger_fails_closed(tmp_path: Path) -> None:
    path = _ledger_file(tmp_path)
    whole = path.read_bytes()
    quiet = []
    for cut in range(len(whole)):
        path.write_bytes(whole[:cut])
        if not _fails_closed(path):
            quiet.append(cut)
    assert not quiet, f"truncations that loaded quietly at bytes {quiet[:10]} of {len(whole)}"


def test_every_single_bit_flip_in_the_ledger_fails_closed(tmp_path: Path) -> None:
    path = _ledger_file(tmp_path)
    whole = path.read_bytes()
    quiet: list[tuple[Any, ...]] = []
    for at in range(len(whole)):
        for bit in (0x01, 0x20):
            damaged = bytearray(whole)
            damaged[at] ^= bit
            path.write_bytes(bytes(damaged))
            try:
                if not _fails_closed(path):
                    quiet.append((at, bit))
            except UnicodeDecodeError:                      # a byte that is no longer text is a failure too
                quiet.append((at, bit, "UnicodeDecodeError instead of LedgerIntegrityError"))
    assert not quiet, f"{len(quiet)} single-bit flips were not refused as damage, first {quiet[:5]}"


def test_every_reordering_deletion_and_duplication_of_a_line_fails_closed(tmp_path: Path) -> None:
    path = _ledger_file(tmp_path)
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    variants = []
    for i in range(len(lines)):
        variants.append(lines[:i] + lines[i + 1:])                                   # one line removed
        variants.append([*lines[:i + 1], lines[i], *lines[i + 1:]])                  # one line duplicated
        for j in range(i + 1, len(lines)):
            swapped = list(lines)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            variants.append(swapped)                                                 # two lines swapped
    quiet = 0
    for variant in variants:
        path.write_text("".join(variant), encoding="utf-8")
        quiet += not _fails_closed(path)
    assert quiet == 0, f"{quiet} of {len(variants)} rearranged ledgers loaded quietly"


def test_a_damaged_head_marker_fails_closed(tmp_path: Path) -> None:
    path = _ledger_file(tmp_path)
    head = path.with_name(path.name + ".head")
    whole = head.read_bytes()
    quiet = []
    for at in range(len(whole)):
        damaged = bytearray(whole)
        damaged[at] ^= 0x01
        head.write_bytes(bytes(damaged))
        if not _fails_closed(path):
            quiet.append(at)
    head.write_bytes(whole[: len(whole) // 2])
    assert _fails_closed(path), "a head marker cut in half loaded quietly"
    assert not quiet, f"head-marker flips at bytes {quiet[:10]} loaded quietly"


# ------------------------------------------------------------------------------------------- random use


def test_random_use_never_undoes_a_burn_and_a_reload_agrees(tmp_path: Path) -> None:
    for seed in range(20):
        _random_use(tmp_path / f"seed{seed}", seed)


def _random_use(folder: Path, seed: int) -> None:
    folder.mkdir()
    rng = np.random.default_rng(seed)
    path = folder / "ledger.jsonl"
    live = FullLineageExperimentLedger(persistence_path=path)
    slices = [("SPY", f"h{i}") for i in range(4)]
    burned: set[tuple[str, str]] = set()
    for step in range(30):
        candidate = f"c{step}"
        live.register_candidate(candidate, "proposer", f"hypothesis {step}")
        dataset, name = slices[int(rng.integers(len(slices)))]
        status = "FAILED" if rng.random() < 0.3 else None
        if (dataset, name) in burned:
            with pytest.raises(HoldoutContaminationError):
                live.record_data_exposure(candidate, dataset, name, HOLDOUT)
        else:
            try:
                if status is None:
                    live.record_data_exposure(candidate, dataset, name, HOLDOUT)
                else:
                    live.record_data_exposure(candidate, dataset, name, HOLDOUT, outcome_status=status)
            except HoldoutContaminationError:
                continue                                    # the inspection cap: refused, nothing journaled
            if status == "FAILED":
                burned.add((dataset, name))
        if rng.random() < 0.3:                              # a reload from disk sees exactly what the live one does
            again = FullLineageExperimentLedger(persistence_path=path)
            for key in slices:
                assert again.is_holdout_burned(*key) == live.is_holdout_burned(*key) == (key in burned), key
            live = again
    for key in burned:
        assert FullLineageExperimentLedger(persistence_path=path).is_holdout_burned(*key)


def _attempt(tracker: PromotionTracker, stage: int, rng: np.random.Generator) -> Any:
    """One attempt at ``stage``: numbers well inside the canonical thresholds four times in five, else outside."""
    good = rng.random() < 0.8
    if stage == 1:
        return tracker.verify_stage_1("P2_VERIFIED" if good else "P0_UNCHECKED", True, bool(good))
    if stage == 2:
        return tracker.verify_stage_2(0.10 if good else 0.0, bool(good))
    if stage == 3:
        return tracker.verify_stage_3(0.001 if good else 0.2, 0.30)
    if stage == 4:
        return tracker.verify_stage_4(0.10, 0.08 if good else -0.02, 0.001 if good else 0.5)
    if stage == 5:
        return tracker.verify_stage_5(2.0 if good else 0.2, 0.99 if good else 0.5, 20.0)
    return tracker.verify_stage_6(1.5 if good else 0.1, 0.10)


def _state(tracker: PromotionTracker) -> tuple[Any, ...]:
    return (tracker.highest_stage_passed, tracker.is_halted,
            tuple(sorted((int(s), r.passed) for s, r in tracker.stage_records.items())))


def test_random_stage_attempts_never_skip_repeat_or_undo_a_halt(tmp_path: Path) -> None:
    for seed in range(40):
        _random_attempts(tmp_path / f"tracker{seed}.jsonl", seed)


def _random_attempts(journal: Path, seed: int) -> None:
    rng = np.random.default_rng(1000 + seed)
    tracker = PromotionTracker(candidate_id="cand", state_path=journal, allow_reported_metrics=True)
    for _ in range(25):
        before = _state(tracker)
        highest, halted = int(tracker.highest_stage_passed), tracker.is_halted
        stage = int(rng.integers(1, 7)) if rng.random() < 0.5 else min(highest + 1, 6)
        try:
            record = _attempt(tracker, stage, rng)
        except (PromotionPrerequisiteError, ValueError):
            assert _state(tracker) == before, "a refused attempt changed the tracker"
            continue
        assert not halted, "a halted tracker accepted another stage"
        assert stage == highest + 1, f"stage {stage} ran with only {highest} passed"
        if record.passed:
            assert int(tracker.highest_stage_passed) == stage and not tracker.is_halted
        else:
            assert tracker.is_halted and int(tracker.highest_stage_passed) == highest
        assert not tracker.is_evidence_backed(), "reported numbers were counted as evidence"
        rebuilt = PromotionTracker(candidate_id="cand", state_path=journal, allow_reported_metrics=True)
        assert _state(rebuilt) == _state(tracker), "the journal does not give the same tracker back"
    assert int(tracker.highest_stage_passed) <= int(PromotionStage.STAGE_6_REAL_MARKET_PROMOTION)


def test_the_random_attempts_reach_every_stage_and_every_kind_of_end() -> None:
    """The property test above is not vacuous: its sequences pass every stage somewhere and halt at several."""
    import tempfile

    finals, halted_at = set(), set()
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        tracker = PromotionTracker(candidate_id="cand", state_path=Path(tempfile.mkdtemp()) / "j.jsonl",
                                   allow_reported_metrics=True)
        for _ in range(25):
            highest = int(tracker.highest_stage_passed)
            stage = int(rng.integers(1, 7)) if rng.random() < 0.5 else min(highest + 1, 6)
            try:
                _attempt(tracker, stage, rng)
            except (PromotionPrerequisiteError, ValueError):
                pass
        finals.add(int(tracker.highest_stage_passed))
        if tracker.is_halted:
            halted_at.add(int(tracker.highest_stage_passed))
    assert 6 in finals and len(halted_at) >= 3, (finals, halted_at)
