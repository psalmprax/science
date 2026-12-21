"""Regression tests for referee, security, governance, and symbolic-parsing audit fixes.

Covers the four editable audit targets owned by this remediation:
  1. ``apedp_referee/trial_ledger.py`` — rolling SHA-256 hash chain + ``.head`` tamper
     detection, cross-process ``fcntl.flock`` reload-before-append/DSR, scale-aware
     ``min_var`` & return-moment computation, positive ``annualization_factor``
     validation, and exclusion of ``equation_discovery`` trials from strategy DSR.
  2. ``apedp_referee/universe.py`` — exact longest-prefix asset-column ownership
     (``ETH`` vs ``ETH_PERP``), duplicate bar-label safety, and duplicate asset/column
     label refusal.
  3. ``apedp_dyn/epistemic/governance.py`` — ``quorum_threshold >= 1`` & bounds,
     duplicate trustee/public-key refusal, mandatory non-empty transparency log in
     enforcement, registered-trustee & head-digest binding in transparency logs, and
     ``manifest.spec_id`` binding to the specification file.
  4. ``apedp_dyn/epistemic/lean_universal_bridge.py`` — fail-closed rejection of
     arbitrary Python attribute/method execution and resource-exhaustion payloads in
     ``_liberal_parse_formula()`` while preserving legitimate math formulas.
"""
from __future__ import annotations

import datetime
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.epistemic.agnostic_adapter import (
    AgnosticCandidateSpecification,
    DeclaredInvariant,
    InvariantKind,
)
from apedp_dyn.epistemic.claim_ladder import ClaimLevel
from apedp_dyn.epistemic.governance import (
    GovernanceManifest,
    GovernanceTamperingError,
    SignatureRecord,
    TransparencyLogEntry,
    TrusteeIdentity,
    compute_file_sha256,
    enforce_preregistration_governance,
    generate_trustee_keypair,
    sign_spec_sha256,
    verify_governance_manifest,
)
from apedp_dyn.epistemic.lean_universal_bridge import (
    LeanUniversalBridge,
    VerificationBackend,
    _liberal_parse_formula,
)
from apedp_referee.experiment_ledger import LedgerIntegrityError
from apedp_referee.trial_ledger import (
    CandidateTrialLedger,
    compute_deflated_sharpe_ratio,
    compute_expected_max_sharpe,
)
from apedp_referee.universe import (
    audit_universe,
    find_stale_runs,
    mask_stale_bars,
    panel_assets,
)


def _worker_record_trials(path_str: str, worker_id: int, count: int) -> None:
    ledger = CandidateTrialLedger(persistence_path=path_str)
    for i in range(count):
        ledger.record_trial(
            candidate_id=f"w{worker_id}_c{i}",
            proposer_id=f"proposer_{worker_id}",
            formula=f"alpha_{worker_id}_{i}",
            strategy_archetype="tactical",
            in_sample_sharpe=0.5 + 0.05 * i + 0.01 * worker_id,
            n_bars=252,
            annualization_factor=252.0,
        )


# ── 1. apedp_referee/trial_ledger.py ─────────────────────────────────────────


def test_trial_ledger_hash_chain_detects_tampering_truncation_reordering_and_missing_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "trials.jsonl"
    head = path.with_name(path.name + ".head")
    ledger = CandidateTrialLedger(persistence_path=path)
    for i in range(3):
        ledger.record_trial(
            candidate_id=f"c{i}",
            proposer_id="p",
            formula=f"f{i}",
            strategy_archetype="tactical",
            in_sample_sharpe=0.5 + 0.2 * i,
            n_bars=300,
            annualization_factor=252.0,
        )

    assert head.is_file()
    assert ledger.head_hash is not None and len(ledger.head_hash) == 64
    original_bytes = path.read_bytes()
    original_head = head.read_bytes()

    # 1a. Single-record value edit fails closed on reload, DSR, and append
    lines = path.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[1])
    edited["in_sample_sharpe"] = 9.99
    lines[1] = json.dumps(edited)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        CandidateTrialLedger(persistence_path=path)
    with pytest.raises(LedgerIntegrityError):
        ledger.dsr_with_selection_adjustment(1.5, n_bars=300, annualization_factor=252.0)
    with pytest.raises(LedgerIntegrityError):
        ledger.record_trial("c_new", "p", "f_new", "tactical", 1.0, n_bars=300)

    # 1b. Line reordering fails closed
    orig_lines = original_bytes.decode("utf-8").splitlines(keepends=True)
    path.write_text("".join([orig_lines[1], orig_lines[0], orig_lines[2]]), encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        CandidateTrialLedger(persistence_path=path)

    # 1c. Truncation (deleting the tail record) fails closed
    path.write_text("".join(orig_lines[:2]), encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        CandidateTrialLedger(persistence_path=path)

    # 1d. Deleting the JSONL file while .head remains fails closed
    path.unlink()
    with pytest.raises(LedgerIntegrityError, match="missing while its head marker"):
        CandidateTrialLedger(persistence_path=path)
    with pytest.raises(LedgerIntegrityError, match="missing while its head marker"):
        _ = ledger.head_hash
    with pytest.raises(LedgerIntegrityError, match="missing while its head marker"):
        ledger.dsr_with_selection_adjustment(1.5, n_bars=300, annualization_factor=252.0)

    # 1e. Corrupting .head marker fails closed
    path.write_bytes(original_bytes)
    head.write_text('{"size_bytes": true, "line_count": 3, "head_hash": "' + "a" * 64 + '"}', encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        CandidateTrialLedger(persistence_path=path)
    head.write_text('{"size_bytes": 10, "line_count": 3, "head_hash": "not-a-hex-hash"}', encoding="utf-8")
    with pytest.raises(LedgerIntegrityError):
        CandidateTrialLedger(persistence_path=path)

    # Restoring original bytes verifies cleanly
    head.write_bytes(original_head)
    reloaded = CandidateTrialLedger(persistence_path=path)
    assert reloaded.trial_count == 3
    assert reloaded.head_hash == ledger.head_hash


def test_trial_ledger_cross_process_locking_and_disk_reload(tmp_path: Path) -> None:
    path = tmp_path / "concurrent_trials.jsonl"
    handle_a = CandidateTrialLedger(persistence_path=path)
    handle_b = CandidateTrialLedger(persistence_path=path)

    handle_a.record_trial("a0", "pa", "fa0", "tactical", 0.4, n_bars=252, annualization_factor=252.0)
    handle_b.record_trial("b0", "pb", "fb0", "tactical", 0.8, n_bars=252, annualization_factor=252.0)

    # handle_a's DSR call must reload handle_b's entry from disk under LOCK_SH
    dsr_a = handle_a.dsr_with_selection_adjustment(1.2, n_bars=252, annualization_factor=252.0)
    assert dsr_a["n_trials"] == 2
    assert handle_a.trial_count == 2

    # Multi-process concurrent appends via spawn/fork must keep hash chain intact
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_worker_record_trials, args=(str(path), wid, 4))
        for wid in range(3)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0

    final = CandidateTrialLedger(persistence_path=path)
    assert final.trial_count == 2 + 3 * 4
    assert final.effective_trial_count == 2 + 3 * 4
    assert final.head_hash is not None


def test_trial_ledger_scale_invariant_min_var_and_return_moments(tmp_path: Path) -> None:
    # Identical trials (var_trials = 0) hit min_var; DSR must be invariant across annualization scales
    base_sr = 0.08
    scales = (1e-4, 1.0, 12.0, 252.0, 525600.0)
    results = [
        compute_deflated_sharpe_ratio(
            observed_sharpe=base_sr * np.sqrt(scale),
            n_trials=200,
            var_trials=0.0,
            n_bars=500,
            skewness=-0.3,
            kurtosis=4.2,
            annualization_factor=scale,
        )
        for scale in scales
    ]
    ref = results[1]
    for scale, res in zip(scales, results, strict=True):
        assert res["dsr"] == pytest.approx(ref["dsr"], rel=1e-9, abs=1e-12)
        assert res["p_value"] == pytest.approx(ref["p_value"], rel=1e-9, abs=1e-12)
        assert res["expected_max_sr"] == pytest.approx(
            ref["expected_max_sr"] * np.sqrt(scale), rel=1e-9
        )

    # Tiny/huge return series preserve exact scale-invariant skew & kurtosis
    rng = np.random.default_rng(7)
    raw_returns = rng.lognormal(mean=0.0, sigma=0.5, size=200) - 1.0
    ledger = CandidateTrialLedger(persistence_path=tmp_path / "scales.jsonl")
    r_tiny = ledger.record_trial("tiny", "p", "f", "tactical", 1.0, returns=raw_returns * 1e-12)
    r_unit = ledger.record_trial("unit", "p", "f", "tactical", 1.0, returns=raw_returns)
    r_huge = ledger.record_trial("huge", "p", "f", "tactical", 1.0, returns=raw_returns * 1e12)
    assert r_tiny.in_sample_skew == pytest.approx(r_unit.in_sample_skew, rel=1e-9)
    assert r_huge.in_sample_skew == pytest.approx(r_unit.in_sample_skew, rel=1e-9)
    assert r_tiny.in_sample_kurt == pytest.approx(r_unit.in_sample_kurt, rel=1e-9)
    assert r_huge.in_sample_kurt == pytest.approx(r_unit.in_sample_kurt, rel=1e-9)
    assert abs(r_unit.in_sample_skew) > 0.5  # lognormal is visibly skewed

    # Constant large-scale returns stay at neutral default moments
    r_const = ledger.record_trial("const", "p", "f", "tactical", 0.0, returns=np.full(100, 1e9))
    assert r_const.in_sample_skew == 0.0
    assert r_const.in_sample_kurt == 3.0


def test_trial_ledger_rejects_invalid_annualization_factor() -> None:
    ledger = CandidateTrialLedger()
    ledger.record_trial("ok", "p", "f", "tactical", 1.0, n_bars=100, annualization_factor=252.0)

    bad_values: tuple[object, ...] = (
        0.0,
        -1.0,
        -252.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        False,
        True,
    )
    for bad_ann in bad_values:
        with pytest.raises(ValueError, match="annualization_factor"):
            ledger.record_trial("bad", "p", "f", "tactical", 1.0, annualization_factor=bad_ann)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="annualization_factor"):
            compute_deflated_sharpe_ratio(1.0, 10, 0.1, 100, annualization_factor=bad_ann)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="annualization_factor"):
            ledger.dsr_with_selection_adjustment(1.0, 100, annualization_factor=bad_ann)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="annualization_factor"):
            ledger.get_sharpe_distribution(annualization_factor=bad_ann)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="annualization_factor"):
            ledger.sharpe_units(annualization_factor=bad_ann)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="min_var"):
        compute_expected_max_sharpe(10, 0.1, min_var=-1e-4)


def test_trial_ledger_excludes_equation_discovery_from_strategy_dsr(tmp_path: Path) -> None:
    strat_only = CandidateTrialLedger(persistence_path=tmp_path / "strat.jsonl")
    mixed = CandidateTrialLedger(persistence_path=tmp_path / "mixed.jsonl")

    for i, sr in enumerate((0.4, 0.7, 1.1)):
        for ledger in (strat_only, mixed):
            ledger.record_trial(
                candidate_id=f"s{i}",
                proposer_id="alpha",
                formula=f"s_{i}",
                strategy_archetype="tactical",
                in_sample_sharpe=sr,
                n_bars=400,
                annualization_factor=252.0,
            )

    # Record equation-discovery trials with huge selection pools and case variants
    for j in range(10):
        mixed.record_trial(
            candidate_id=f"eq_{j}",
            proposer_id="pysr",
            formula=f"x**2 + {j}",
            strategy_archetype="equation_discovery" if j % 2 == 0 else "EQUATION_DISCOVERY",
            in_sample_sharpe=0.0,
            selection_statistic=1e-3 * (j + 1),
            metadata={"selection_pool_size": 500, "selection_metric": "mse"},
        )

    assert mixed.trial_count == 13
    assert mixed.effective_trial_count == 3
    dsr_strat = strat_only.dsr_with_selection_adjustment(1.6, n_bars=400, annualization_factor=252.0)
    dsr_mixed = mixed.dsr_with_selection_adjustment(1.6, n_bars=400, annualization_factor=252.0)
    assert dsr_mixed["n_trials"] == 3
    assert dsr_mixed["naive_trial_count"] == 3
    assert dsr_mixed["dsr"] == pytest.approx(dsr_strat["dsr"], rel=1e-12)

    eq_only = CandidateTrialLedger()
    eq_only.record_trial(
        "eq_only",
        "pysr",
        "sin(x)",
        "equation_discovery",
        0.0,
        selection_statistic=0.001,
    )
    assert eq_only.effective_trial_count == 0
    with pytest.raises(ValueError, match="no strategy trials"):
        eq_only.dsr_with_selection_adjustment(1.5, n_bars=400)


# ── 2. apedp_referee/universe.py ─────────────────────────────────────────────


def test_universe_mask_stale_bars_prevents_eth_vs_eth_perp_prefix_collision() -> None:
    panel = pd.DataFrame({
        "observation_date": [f"2024-01-{d:02d}" for d in range(1, 10)],
        # ETH is stale for bars 1..6 (6 repeated bars), active at 0, 7, 8
        "ETH_CLOSE": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 105.0, 106.0],
        "ETH_VOL": [50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 70.0, 80.0],
        "ETH_HIGH": [101.0, 101.0, 101.0, 101.0, 101.0, 101.0, 101.0, 107.0, 108.0],
        # ETH_PERP trades actively on every bar
        "ETH_PERP_CLOSE": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
        "ETH_PERP_VOL": [90.0, 95.0, 92.0, 98.0, 91.0, 99.0, 94.0, 96.0, 97.0],
        "ETH_PERP_OI": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0],
    })

    masked = mask_stale_bars(panel, min_bars=5)
    # ETH columns are masked on rows 1..6
    for col in ("ETH_CLOSE", "ETH_VOL", "ETH_HIGH"):
        assert masked[col].iloc[1:7].isna().all()
        assert masked[col].iloc[[0, 7, 8]].notna().all()
    # ETH_PERP columns must be 100% untouched
    for col in ("ETH_PERP_CLOSE", "ETH_PERP_VOL", "ETH_PERP_OI"):
        assert masked[col].notna().all()
        np.testing.assert_allclose(masked[col].to_numpy(), panel[col].to_numpy())


def test_universe_mask_stale_bars_handles_duplicate_bar_labels_by_integer_position() -> None:
    panel = pd.DataFrame({
        # Duplicate date label "2024-01-02" appears both inside and outside the stale run
        "observation_date": [
            "2024-01-01",
            "2024-01-02",
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-06",
            "2024-01-02",
        ],
        "BTC_CLOSE": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 12.0, 13.0],
        "BTC_VOL": [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 9.0, 11.0],
    })
    masked = mask_stale_bars(panel, min_bars=5)
    assert masked["BTC_CLOSE"].iloc[1:6].isna().all()
    assert pd.notna(masked["BTC_CLOSE"].iloc[0])
    assert masked["BTC_CLOSE"].iloc[6] == 12.0
    assert masked["BTC_CLOSE"].iloc[7] == 13.0


def test_universe_rejects_duplicate_asset_and_column_labels() -> None:
    dup_asset_panel = pd.DataFrame(
        [[10.0, 11.0, 100.0]],
        columns=["ETH_CLOSE", "ETH_CLOSE", "ETH_VOL"],
    )
    with pytest.raises(ValueError, match="duplicate asset label"):
        panel_assets(dup_asset_panel)
    with pytest.raises(ValueError, match="duplicate asset label"):
        find_stale_runs(dup_asset_panel)
    with pytest.raises(ValueError, match="duplicate asset label"):
        mask_stale_bars(dup_asset_panel)
    with pytest.raises(ValueError, match="duplicate asset label"):
        audit_universe(dup_asset_panel, selected_as_of="2020-01-01")

    dup_vol_panel = pd.DataFrame(
        [[10.0, 100.0, 100.0], [11.0, 110.0, 110.0]],
        columns=["ETH_CLOSE", "ETH_VOL", "ETH_VOL"],
    )
    with pytest.raises(ValueError, match="duplicate column label"):
        find_stale_runs(dup_vol_panel)
    with pytest.raises(ValueError, match="duplicate column label"):
        mask_stale_bars(dup_vol_panel)

    empty_asset_panel = pd.DataFrame({"_CLOSE": [10.0, 11.0]})
    with pytest.raises(ValueError, match="empty asset label"):
        panel_assets(empty_asset_panel)
    with pytest.raises(ValueError, match="close_suffix"):
        panel_assets(pd.DataFrame({"ETH_CLOSE": [10.0]}), close_suffix="")


# ── 3. apedp_dyn/epistemic/governance.py ─────────────────────────────────────


def _build_signed_governance_fixture(
    tmp_path: Path,
    *,
    spec_content: str = '{"spec_id": "CANONICAL_TEST_V1", "threshold": 0.95}',
    manifest_spec_id: str = "CANONICAL_TEST_V1",
    quorum_threshold: int = 2,
    include_log: bool = True,
) -> tuple[Path, GovernanceManifest, dict[str, str]]:
    spec_path = tmp_path / "canonical_test_v1.json"
    spec_path.write_text(spec_content, encoding="utf-8")
    spec_hash = compute_file_sha256(spec_path)
    keys = {tid: generate_trustee_keypair() for tid in ("t1", "t2", "t3")}
    trustees = [TrusteeIdentity(tid, f"Trustee {tid}", pub) for tid, (_priv, pub) in keys.items()]
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    sigs = [
        SignatureRecord(tid, sign_spec_sha256(keys[tid][0], spec_hash), now)
        for tid in ("t1", "t2")
    ]
    log: list[TransparencyLogEntry] = []
    if include_log:
        h0 = TransparencyLogEntry.compute_hash(0, now, "GENESIS", spec_hash, "t1", "0" * 64)
        log.append(TransparencyLogEntry(0, now, "GENESIS", spec_hash, "t1", "0" * 64, h0))
    manifest = GovernanceManifest(
        spec_id=manifest_spec_id,
        spec_sha256=spec_hash,
        quorum_threshold=quorum_threshold,
        trustees=trustees,
        signatures=sigs,
        transparency_log=log,
    )
    return spec_path, manifest, {tid: priv for tid, (priv, _pub) in keys.items()}


def test_governance_rejects_bad_quorum_duplicate_keys_unregistered_log_trustee_and_spec_id(
    tmp_path: Path,
) -> None:
    # Baseline valid manifest passes both verify and enforce
    spec_path, valid_manifest, privs = _build_signed_governance_fixture(tmp_path)
    ok = verify_governance_manifest(valid_manifest, spec_path, require_transparency_log=True)
    assert ok.is_valid and ok.has_quorum and ok.transparency_log_verified

    # 3a. quorum_threshold <= 0 and bool are rejected even with 0 signatures
    for bad_q in (0, -2, False, True):
        m = GovernanceManifest(
            spec_id=valid_manifest.spec_id,
            spec_sha256=valid_manifest.spec_sha256,
            quorum_threshold=bad_q,
            trustees=valid_manifest.trustees,
            signatures=[] if not bad_q else valid_manifest.signatures,
            transparency_log=valid_manifest.transparency_log,
        )
        res = verify_governance_manifest(m, spec_path)
        assert res.is_valid is False
        assert res.has_quorum is False
        assert any("quorum_threshold" in err for err in res.errors)

    # 3b. quorum_threshold > len(trustees) rejected
    m_over = GovernanceManifest(
        spec_id=valid_manifest.spec_id,
        spec_sha256=valid_manifest.spec_sha256,
        quorum_threshold=4,
        trustees=valid_manifest.trustees,
        signatures=valid_manifest.signatures,
        transparency_log=valid_manifest.transparency_log,
    )
    res_over = verify_governance_manifest(m_over, spec_path)
    assert res_over.is_valid is False
    assert any("exceeds registered trustee count" in err for err in res_over.errors)

    # 3c. Duplicate public key across two trustee IDs (Sybil single-key quorum) rejected
    same_pub = valid_manifest.trustees[0].public_key_hex
    sybil = GovernanceManifest(
        spec_id=valid_manifest.spec_id,
        spec_sha256=valid_manifest.spec_sha256,
        quorum_threshold=2,
        trustees=[
            TrusteeIdentity("t1", "T1", same_pub),
            TrusteeIdentity("t1_clone", "T1 Clone", same_pub.upper()),
        ],
        signatures=[
            SignatureRecord("t1", sign_spec_sha256(privs["t1"], valid_manifest.spec_sha256), "2026-12-09T00:00:00Z"),
            SignatureRecord("t1_clone", sign_spec_sha256(privs["t1"], valid_manifest.spec_sha256), "2026-12-09T00:00:00Z"),
        ],
        transparency_log=valid_manifest.transparency_log,
    )
    res_sybil = verify_governance_manifest(sybil, spec_path)
    assert res_sybil.is_valid is False
    assert any("Duplicate trustee public key" in err for err in res_sybil.errors)

    # 3d. Empty transparency log reports transparency_log_verified=False and fails enforcement
    _, no_log_manifest, _ = _build_signed_governance_fixture(tmp_path, include_log=False)
    res_optional = verify_governance_manifest(no_log_manifest, spec_path, require_transparency_log=False)
    assert res_optional.transparency_log_verified is False
    assert res_optional.is_valid is True
    manifest_file = tmp_path / "no_log_manifest.json"
    no_log_manifest.save_to_file(manifest_file)
    with pytest.raises(GovernanceTamperingError, match="Transparency log is empty"):
        enforce_preregistration_governance(spec_path, manifest_file)

    # 3e. Unregistered trustee_id in transparency log is rejected
    now = "2026-12-09T00:00:00+00:00"
    ghost_hash = TransparencyLogEntry.compute_hash(
        0, now, "GENESIS", valid_manifest.spec_sha256, "ghost_trustee", "0" * 64
    )
    ghost_manifest = GovernanceManifest(
        spec_id=valid_manifest.spec_id,
        spec_sha256=valid_manifest.spec_sha256,
        quorum_threshold=2,
        trustees=valid_manifest.trustees,
        signatures=valid_manifest.signatures,
        transparency_log=[
            TransparencyLogEntry(
                0, now, "GENESIS", valid_manifest.spec_sha256, "ghost_trustee", "0" * 64, ghost_hash
            )
        ],
    )
    res_ghost = verify_governance_manifest(ghost_manifest, spec_path)
    assert res_ghost.is_valid is False
    assert res_ghost.transparency_log_verified is False
    assert any("unrecognized trustee ID 'ghost_trustee'" in err for err in res_ghost.errors)

    # 3f. Stale transparency log head digest (not binding current spec_sha256) is rejected
    stale_hash = TransparencyLogEntry.compute_hash(0, now, "GENESIS", "f" * 64, "t1", "0" * 64)
    stale_log_manifest = GovernanceManifest(
        spec_id=valid_manifest.spec_id,
        spec_sha256=valid_manifest.spec_sha256,
        quorum_threshold=2,
        trustees=valid_manifest.trustees,
        signatures=valid_manifest.signatures,
        transparency_log=[
            TransparencyLogEntry(0, now, "GENESIS", "f" * 64, "t1", "0" * 64, stale_hash)
        ],
    )
    res_stale = verify_governance_manifest(stale_log_manifest, spec_path)
    assert res_stale.is_valid is False
    assert res_stale.transparency_log_verified is False
    assert any("does not match current sealed specification digest" in err for err in res_stale.errors)

    # 3g. Mismatched or empty manifest.spec_id rejected
    _, bad_id_manifest, _ = _build_signed_governance_fixture(
        tmp_path, manifest_spec_id="WRONG_SPEC_ID"
    )
    res_bad_id = verify_governance_manifest(bad_id_manifest, spec_path)
    assert res_bad_id.is_valid is False
    assert any("spec_id mismatch" in err for err in res_bad_id.errors)

    _, empty_id_manifest, _ = _build_signed_governance_fixture(tmp_path, manifest_spec_id="   ")
    res_empty_id = verify_governance_manifest(empty_id_manifest, spec_path)
    assert res_empty_id.is_valid is False
    assert any("non-empty string" in err for err in res_empty_id.errors)


# ── 4. apedp_dyn/epistemic/lean_universal_bridge.py ──────────────────────────


def test_lean_bridge_liberal_parse_rejects_code_exec_and_dos_payloads() -> None:
    payloads = (
        "1 + ().__class__.__name__.count('t')",
        "y = 1 + ().__class__.__name__.count('t')",
        "1 + ().__class__.__name__.count('t') runaway",
        "().__class__.__base__.__subclasses__()",
        "__import__('os').system('echo pwned')",
        "1 + (1).__class__",
        "1 + x.real",
        "eval('1 + 1')",
        "x + 1 eval",
        "x + 1 import",
        "1 + [x for x in range(10)]",
        "1 + x; __import__('os')",
        "1 + ().__class__ = x",
        "9**9**9**9",
        "-" * 1000 + "x",
        "1 + " + "word " * 5000,
    )
    for payload in payloads:
        t0 = time.monotonic()
        parsed = _liberal_parse_formula(payload)
        elapsed = time.monotonic() - t0
        assert parsed is None, f"Hostile payload {payload[:60]!r} unexpectedly parsed to {parsed!r}"
        assert elapsed < 1.0, f"Hostile payload {payload[:60]!r} took too long ({elapsed:.2f}s)"


def test_lean_bridge_liberal_parse_accepts_legitimate_formulas() -> None:
    cases: tuple[tuple[str, set[str]], ...] = (
        ("y = c * tanh(velocity)", {"c", "velocity"}),
        ("dx_dt = -gamma * x", {"gamma", "x"}),
        ("y = 0.5 * v + 0.2 * v^3 runaway", {"v"}),
        ("x(t) = sin(t) * exp(-0.02*t) leak", {"t"}),
        ("y = v / (1 + Abs(s))", {"v", "s"}),
        ("y = sin(t)^2 + cos(t)^2", {"t"}),
        ("y = x^2 + 3 * z^2 + 1", {"x", "z"}),
    )
    for formula, expected_symbols in cases:
        expr = _liberal_parse_formula(formula)
        assert isinstance(expr, sp.Expr), formula
        assert {s.name for s in expr.free_symbols} == expected_symbols, formula


def test_lean_bridge_fails_closed_end_to_end_on_hostile_formula(tmp_path: Path) -> None:
    bridge = LeanUniversalBridge(output_dir=tmp_path, backend=VerificationBackend.LOCAL_MATHLIB)
    cand = AgnosticCandidateSpecification(
        candidate_id="hostile_payload",
        proposed_claim=ClaimLevel.C3_STRUCTURAL,
        formula_repr="1 + ().__class__.__name__.count('t')",
        declared_invariants=[
            DeclaredInvariant(name="cons", kind=InvariantKind.CONSERVATION_LAW),
            DeclaredInvariant(name="bound", kind=InvariantKind.ASYMPTOTIC_LIMIT),
        ],
    )
    _code, theorems = bridge.generate_lean4_module(cand, standalone_core=False)
    assert len(theorems) == 2
    assert all(not t.is_formally_proven for t in theorems)
    assert all(t.proof_method == "ast_parse_unavailable" for t in theorems)


# ── 5. CodeQL security fixes (safety.py ReDoS & route_endpoint.py info leak) ─


def test_safety_plain_names_and_pde_scanner_linear_time_no_redos() -> None:
    from apedp_dyn import safety

    long_a = "A" * 100_000
    t0 = time.monotonic()
    with pytest.raises(ValueError, match="plain name"):
        safety.plain_names([long_a])
    assert time.monotonic() - t0 < 0.5

    t1 = time.monotonic()
    called, idents = safety._scan_pde_identifiers(long_a)
    assert called == set() and idents == {long_a}
    assert time.monotonic() - t1 < 0.5

    # Exact parity on legitimate PDE expressions including whitespace before "(" and field heads
    expr = safety.safe_parse_pde("Derivative(T (x, t), t) - k * Derivative(T(x, t), (x, 2)) + E (x, t)")
    assert isinstance(expr, sp.Expr)
    assert {f.func.__name__ for f in expr.atoms(sp.Function)} >= {"T", "E"}


def test_route_endpoint_does_not_leak_exception_details(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from apedp_dyn.ui import route_endpoint as ui

    marker = "INTERNAL_DB_PATH_/srv/internal_marker_98765"

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError(marker)

    # _confirmation must not leak exception text
    monkeypatch.setattr(ui.ask_mode, "opened", _boom)
    conf = ui._confirmation({"law": "x", "reported": True}, [], ["x"], np.zeros((4, 1)), np.array([0, 1]), np.zeros(4), "absolute")
    assert conf["status"] == "not available"
    assert conf["error"]
    assert marker not in conf["error"]
    assert "RuntimeError" not in conf["error"]

    # route_reading and series_reading must not leak exception text
    monkeypatch.setattr(ui, "_clean", _boom)
    rr = ui.route_reading({"x": [1.0] * 30}, [1.0] * 30)
    assert rr["action"] == "not_run" and rr["error"]
    assert marker not in rr["error"] and "RuntimeError" not in rr["error"]

    sr = ui.series_reading({"x": [1.0] * 60}, [1.0] * 60)
    assert sr["action"] == "not_run" and sr["error"]
    assert marker not in sr["error"] and "RuntimeError" not in sr["error"]

    # confirm_request must not leak ValueError internals
    cid = ui._ASKED.put({"dummy": True})
    monkeypatch.setattr(ui.ask_mode, "step", lambda *_a, **_k: (_ for _ in ()).throw(ValueError(marker)))
    cr = ui.confirm_request({"id": cid, "measurements": [{"row": {"x": 1.0}, "value": 1.0}]})
    assert cr["status"] == "not available" and cr["error"]
    assert marker not in cr["error"]

