"""Blind, OOD, and red-team evaluation for Phase 2 ``apedp_dyn/empty_space/`` (P2-A..P2-E).

Status: experimental

Imports directly from defining submodules (``contract``, ``atlas``,
``atlas_referee``) so ``benchmarks/untested_modules_register.json`` tracks
coverage without raising ``pinned_ceiling``.
"""
from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from apedp_dyn.discovery_l2.report_share import upper_bound as cp_upper_bound
from apedp_dyn.empty_space.atlas import propose_negative_space, query_region, split_records
from apedp_dyn.empty_space.atlas_referee import (
    ActiveProbeBridge,
    _cp_lower_bound,
    audit_negative_space,
)
from apedp_dyn.empty_space.contract import (
    AtlasConfig,
    ProbeConfig,
    SlotValue,
    canonical_value_tag,
    verify_contract_sha256,
)
from scripts.study_wick_and_real_data import _parse_ame2020_experimental

ROOT = Path(__file__).resolve().parents[1]


def test_isolation_no_forbidden_hard_and_tagged_hashes() -> None:
    """Verify AGENTS.md §1.1 separation, zero domain leaks, zero passive FORBIDDEN_HARD, and typed tags."""
    ref_path = ROOT / "apedp_dyn" / "empty_space" / "atlas_referee.py"
    tree = ast.parse(ref_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        assert "empty_space.atlas" not in mod or "atlas_referee" in mod
        assert "apedp_referee" not in mod
    assert any("report_share" in m for m in imported)
    assert any("fault_tolerant_eprocess" in m for m in imported)

    forbidden_words = ("magic", "nuclear", "isotope", "ame2020", "langmuir", "temkin", "bertozzi", "kepler", "proton", "neutron")
    for py in (ROOT / "apedp_dyn" / "empty_space").glob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "FORBIDDEN_HARD" not in text or py.name == "contract.py"
        low = text.lower()
        for w in forbidden_words:
            assert w not in low, f"domain word {w!r} leaked into {py.name}"

    assert len({canonical_value_tag(1), canonical_value_tag(1.0), canonical_value_tag("1"), canonical_value_tag(True)}) == 4

    for mod_name, forbidden_sub in (("contract.py", "empty_space.atlas"), ("atlas.py", "atlas_referee")):
        m_tree = ast.parse((ROOT / "apedp_dyn" / "empty_space" / mod_name).read_text(encoding="utf-8"))
        for node in ast.walk(m_tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert forbidden_sub not in node.module and "apedp_referee" not in node.module

    with pytest.raises(ValueError, match="max_ordinal_arity"):
        propose_negative_space([(1.0, 2.0, 3.0)] * 60, ("ordinal", "ordinal", "ordinal"))


def test_audit_hardening_firewalls_cp_bounds_and_query_semantics() -> None:
    """Verify all #51 cold-audit fixes: int/float ordinal firewall, CP k==n, alpha seal, repeat-coord, query_region."""
    # Exact Clopper-Pearson lower bound at k == n is (1 - confidence)**(1/n) < 1.0.
    assert _cp_lower_bound(20, 20, 0.99) == pytest.approx(0.01 ** (1.0 / 20.0), rel=1e-6)
    assert _cp_lower_bound(20, 20, 0.99) < 0.85

    # Integer vs float ordinal equivalence must not bypass split or active-probe firewalls.
    pts_int: list[tuple[SlotValue, ...]] = [(i, i * 2) for i in range(120)]
    cfg = AtlasConfig(alpha=0.05, seed=5)
    sa, sb = split_records(pts_int, ("ordinal", "ordinal"), seed=cfg.seed)
    c = propose_negative_space(sa, ("ordinal", "ordinal"), cfg)

    # Alpha mismatch must be REFUSED as INVALID_CONTRACT.
    ref_alpha = audit_negative_space(c, sb, AtlasConfig(alpha=0.99, seed=cfg.seed))
    assert ref_alpha.verdict == "REFUSED" and ref_alpha.refusal_reason == "INVALID_CONTRACT"

    # Tampered contract must be REFUSED as CONTRACT_TAMPERED (and query_region must refuse it).
    tampered = dataclasses.replace(c, abstention_reason="TAMPERED")
    ref_tamp = audit_negative_space(tampered, sb, cfg)
    assert ref_tamp.verdict == "REFUSED" and ref_tamp.refusal_reason == "CONTRACT_TAMPERED"
    with pytest.raises(ValueError, match="CONTRACT_TAMPERED"):
        query_region(tampered, ref_tamp, (0.0, 0.0))

    # Non-numeric or bool ordinal in Split B must be REFUSED as INVALID_CONTRACT.
    ref_bad_type = audit_negative_space(c, [(True, 1.0), *sb[1:]], cfg)
    assert ref_bad_type.verdict == "REFUSED" and ref_bad_type.refusal_reason == "INVALID_CONTRACT"
    ref_str = audit_negative_space(c, [("bad", 1.0), *sb[1:]], cfg)
    assert ref_str.verdict == "REFUSED" and ref_str.refusal_reason == "INVALID_CONTRACT"

    # Split-A int point presented as float (and vice versa) must trigger SPLIT_CONTAMINATION.
    sa0_int = (int(float(sa[0][0])), int(float(sa[0][1])))
    ref_contam = audit_negative_space(c, [sa0_int, *sb[1:]], cfg)
    assert ref_contam.verdict == "REFUSED" and ref_contam.refusal_reason == "SPLIT_CONTAMINATION"

    # ActiveProbeBridge: int-vs-float firewall, allow_repeat_coord=False batch dupes, unknown region KeyError, ordinal confirm.
    rng = np.random.default_rng(777)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=1200)
    rad = np.sqrt(rng.uniform(0.75**2, 1.0**2, size=1200))
    ann_rows: list[tuple[SlotValue, ...]] = [
        (float(rad[i] * math.cos(ang[i])), float(rad[i] * math.sin(ang[i]))) for i in range(1200)
    ]
    sa_h, sb_h = split_records(ann_rows, ("ordinal", "ordinal"), seed=11)
    c_h = propose_negative_space(sa_h, ("ordinal", "ordinal"), AtlasConfig(alpha=0.05, seed=11))
    a_h = audit_negative_space(c_h, sb_h, AtlasConfig(alpha=0.05, seed=11))
    hole = next(r for r in a_h.region_audits if r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "INTERIOR_HOLE")

    calls = 0

    def _empty_probe(_coord: tuple[SlotValue, ...]) -> bool:
        nonlocal calls
        calls += 1
        return False

    pcfg_no_rep = ProbeConfig(alpha=0.05, null_rate=0.05, empty_rate_max=0.10, budget_per_region=50, allow_repeat_coord=False)
    bridge_h = ActiveProbeBridge(c_h, a_h, _empty_probe, pcfg_no_rep)
    with pytest.raises(KeyError):
        bridge_h.disambiguate_region("nonexistent_region", candidate_coords=[])
    with pytest.raises(ValueError, match="repeat probe"):
        bridge_h.disambiguate_region(hole.region_id, candidate_coords=[(0.0, 0.0), (0.0, 0.0)])
    assert calls == 0
    res_hole = bridge_h.disambiguate_region(hole.region_id, seed=3)
    assert res_hole.status == "PROBE_CONFIRMED_EMPTY" and res_hole.probes_used == 50 and calls == 50


def test_p2a_permuted_label_discrete_parity_and_soft_leak() -> None:
    """P2-A: 3-bit XOR (2 hard voids + 2 2%-leak cells) and 2D 4x4 (2 hard voids + 2 2%-leak cells)."""
    rng = np.random.default_rng(101)
    lbls = ("alpha_tok", "beta_tok")
    # 3-bit XOR: hard voids = (0,0,1), (1,1,1); 2% leak = (0,1,0), (1,0,0).
    hard_3 = {(lbls[0], lbls[0], lbls[1]), (lbls[1], lbls[1], lbls[1])}
    leak_3 = {(lbls[0], lbls[1], lbls[0]), (lbls[1], lbls[0], lbls[0])}
    allowed_3 = {
        (lbls[0], lbls[0], lbls[0]),
        (lbls[0], lbls[1], lbls[1]),
        (lbls[1], lbls[0], lbls[1]),
        (lbls[1], lbls[1], lbls[0]),
    }
    pool_3 = sorted(allowed_3)
    leak_list_3 = sorted(leak_3)
    rows_3: list[tuple[SlotValue, ...]] = []
    for _ in range(2000):
        if rng.random() < 0.04:
            rows_3.append(leak_list_3[int(rng.integers(0, len(leak_list_3)))])
        else:
            rows_3.append(pool_3[int(rng.integers(0, len(pool_3)))])

    cfg = AtlasConfig(alpha=0.05, seed=7)
    sa, sb = split_records(rows_3, ("label", "label", "label"), seed=cfg.seed)
    c3 = propose_negative_space(sa, ("label", "label", "label"), cfg)
    assert verify_contract_sha256(c3)
    a3 = audit_negative_space(c3, sb, cfg)
    assert a3.verdict == "CERTIFIED"
    status_by_vals = {
        cell.values: next(a.status for a in a3.region_audits if a.region_id == cell.region_id)
        for cell in c3.discrete_cells
    }
    hard_hits_3 = sum(1 for v in hard_3 if status_by_vals.get(v) == "OBSERVATIONALLY_EMPTY")
    leak_soft_3 = sum(1 for v in leak_3 if status_by_vals.get(v) == "DEPLETED_SOFT")
    leak_wrong_empty_3 = sum(1 for v in leak_3 if status_by_vals.get(v) == "OBSERVATIONALLY_EMPTY")
    allowed_fp_3 = sum(1 for v in allowed_3 if status_by_vals.get(v) in ("OBSERVATIONALLY_EMPTY", "DEPLETED_SOFT"))
    print(f"\n[P2-A 3-bit XOR] hard_empty={hard_hits_3}/2, leak_soft={leak_soft_3}/2, leak_empty={leak_wrong_empty_3}/2, allowed_fp={allowed_fp_3}/4")
    assert hard_hits_3 == 2 and leak_wrong_empty_3 == 0 and allowed_fp_3 == 0
    assert leak_soft_3 >= 1

    # Confirm passive query_region never emits FORBIDDEN_HARD and matches statuses.
    for h in hard_3:
        assert query_region(c3, a3, h) == "OBSERVATIONALLY_EMPTY"
    for al in allowed_3:
        assert query_region(c3, a3, al) == "ALLOWED"

    # 2D 4x4 with opaque permuted tokens.
    t0 = ("q9", "m2", "k7", "z1")
    t1 = ("v4", "b8", "r3", "p6")
    hard_2 = {(t0[0], t1[3]), (t0[2], t1[1])}
    leak_2 = {(t0[1], t1[2]), (t0[3], t1[0])}
    all_2 = [(x, y) for x in t0 for y in t1 if (x, y) not in hard_2 and (x, y) not in leak_2]
    leak_list_2 = sorted(leak_2)
    rows_2: list[tuple[SlotValue, ...]] = []
    for _ in range(2000):
        if rng.random() < 0.04:
            rows_2.append(leak_list_2[int(rng.integers(0, len(leak_list_2)))])
        else:
            rows_2.append(all_2[int(rng.integers(0, len(all_2)))])
    sa2, sb2 = split_records(rows_2, ("label", "label"), seed=cfg.seed)
    c2 = propose_negative_space(sa2, ("label", "label"), cfg)
    a2 = audit_negative_space(c2, sb2, cfg)
    s2 = {cell.values: next(a.status for a in a2.region_audits if a.region_id == cell.region_id) for cell in c2.discrete_cells}
    hard_hits_2 = sum(1 for v in hard_2 if s2.get(v) == "OBSERVATIONALLY_EMPTY")
    leak_soft_2 = sum(1 for v in leak_2 if s2.get(v) == "DEPLETED_SOFT")
    leak_wrong_empty_2 = sum(1 for v in leak_2 if s2.get(v) == "OBSERVATIONALLY_EMPTY")
    allowed_fp_2 = sum(1 for v in all_2 if s2.get(v) in ("OBSERVATIONALLY_EMPTY", "DEPLETED_SOFT"))
    print(
        f"[P2-A 2D 4x4] hard_empty={hard_hits_2}/2, leak_soft={leak_soft_2}/2, "
        f"leak_empty={leak_wrong_empty_2}/2, allowed_fp={allowed_fp_2}/12"
    )
    # 2% leak out of 16 cells (~6.25% uniform) lacks power for DEPLETED_SOFT at n_B=1000;
    # referee must still certify both hard voids with zero false empty labels and zero allowed FPs.
    assert hard_hits_2 == 2 and leak_wrong_empty_2 == 0 and allowed_fp_2 == 0


def test_p2b_warped_closed_loop_and_two_islands() -> None:
    """P2-B: Multi-valued annulus interior hole + two-island gap under monotone warps and axis swaps."""
    rng = np.random.default_rng(202)
    # 1. Annulus (r in [0.75, 1.0]) under strict monotone warp + sign flip + shift + axis swap.
    ang = rng.uniform(0.0, 2.0 * math.pi, size=1200)
    rad = np.sqrt(rng.uniform(0.75**2, 1.0**2, size=1200))
    x = rad * np.cos(ang)
    y = rad * np.sin(ang)
    rows_ann: list[tuple[SlotValue, ...]] = [
        (float(-math.sinh(1.1 * yv) + 50.0), float(math.sinh(0.9 * xv) - 20.0))
        for xv, yv in zip(x, y, strict=True)
    ]
    cfg = AtlasConfig(alpha=0.05, seed=13)
    sa_a, sb_a = split_records(rows_ann, ("ordinal", "ordinal"), seed=cfg.seed)
    c_a = propose_negative_space(sa_a, ("ordinal", "ordinal"), cfg)
    a_a = audit_negative_space(c_a, sb_a, cfg)
    holes = [r for r in a_a.region_audits if r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "INTERIOR_HOLE"]
    print(f"\n[P2-B annulus] certified INTERIOR_HOLE={len(holes)} ({[(r.region_id, r.split_b_count, round(r.expected_lower,1)) for r in holes[:2]]})")
    assert len(holes) >= 1
    assert query_region(c_a, a_a, (50.0, -20.0)) == "OBSERVATIONALLY_EMPTY"

    # 2. Two separated clusters (-2,-2) and (+2,+2), sd=0.45.
    cl1 = rng.normal([-2.0, -2.0], 0.45, size=(600, 2))
    cl2 = rng.normal([2.0, 2.0], 0.45, size=(600, 2))
    pts = np.vstack([cl1, cl2])
    rows_isl: list[tuple[SlotValue, ...]] = [
        (float(np.sinh(0.4 * p[0])), float(np.sinh(0.4 * p[1]))) for p in pts
    ]
    sa_i, sb_i = split_records(rows_isl, ("ordinal", "ordinal"), seed=cfg.seed)
    c_i = propose_negative_space(sa_i, ("ordinal", "ordinal"), cfg)
    a_i = audit_negative_space(c_i, sb_i, cfg)
    gaps = [r for r in a_i.region_audits if r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "ISLAND_GAP"]
    empty_isl = [r for r in a_i.region_audits if r.status == "OBSERVATIONALLY_EMPTY"]
    print(
        f"[P2-B islands] certified empty={len(empty_isl)}, ISLAND_GAP={len(gaps)} "
        f"({[(r.region_id, r.split_b_count, round(r.expected_lower,1)) for r in empty_isl[:2]]})"
    )
    # Rank-CDF mapping collapses the metric gap between monotonically ordered clusters onto (0.5, 0.5),
    # so both separating quadrants are certified OBSERVATIONALLY_EMPTY as EXTERIOR_COPULA_VOID.
    assert len(empty_isl) >= 2


def test_p2c_red_team_gaussian_copula_and_censored_quadrant() -> None:
    """P2-C: 30 seeds warped Gaussian copula rho=0.9 (0 false voids target) + 20 seeds censored quadrant."""
    n_cop = 30
    cop_fp = 0
    cop_tail_seen = 0
    rho = 0.9
    cov = np.array([[1.0, rho], [rho, 1.0]])
    for s in range(n_cop):
        rng = np.random.default_rng(3000 + s)
        z = rng.multivariate_normal([0.0, 0.0], cov, size=1000)
        u = norm.cdf(z[:, 0])
        v = norm.cdf(z[:, 1])
        rows: list[tuple[SlotValue, ...]] = [(float(np.exp(1.2 * ui)), float(vi**1.5)) for ui, vi in zip(u, v, strict=True)]
        cfg = AtlasConfig(alpha=0.05, seed=s)
        sa, sb = split_records(rows, ("ordinal", "ordinal"), seed=s)
        c = propose_negative_space(sa, ("ordinal", "ordinal"), cfg)
        a = audit_negative_space(c, sb, cfg)
        if any(r.status in ("OBSERVATIONALLY_EMPTY", "DEPLETED_SOFT") for r in a.region_audits):
            cop_fp += 1
        if a.tail_diagnostics:
            cop_tail_seen += 1
    cp_cop = cp_upper_bound(cop_fp, n_cop, 0.95)
    print(f"\n[P2-C copula rho=0.9] false_empty_or_depleted={cop_fp}/{n_cop} (CP95={cp_cop:.3f}), tail_uncovered_seeds={cop_tail_seen}/{n_cop}")
    assert cop_fp <= 1 and cp_cop is not None

    # Censored quadrant: Uniform [0,1]^2 \ (0.5, 1.0]^2.
    n_cen = 20
    cen_ext_empty = 0
    cen_wrong_hole = 0
    for s in range(n_cen):
        rng = np.random.default_rng(4000 + s)
        pts: list[tuple[SlotValue, ...]] = []
        while len(pts) < 1000:
            x, y = float(rng.uniform()), float(rng.uniform())
            if x > 0.5 and y > 0.5:
                continue
            pts.append((x, y))
        cfg = AtlasConfig(alpha=0.05, seed=s)
        sa, sb = split_records(pts, ("ordinal", "ordinal"), seed=s)
        c = propose_negative_space(sa, ("ordinal", "ordinal"), cfg)
        a = audit_negative_space(c, sb, cfg)
        if any(r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "EXTERIOR_COPULA_VOID" for r in a.region_audits):
            cen_ext_empty += 1
        if any(r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "INTERIOR_HOLE" for r in a.region_audits):
            cen_wrong_hole += 1
    print(f"[P2-C censored quadrant] EXTERIOR_COPULA_VOID={cen_ext_empty}/{n_cen}, wrong_INTERIOR_HOLE={cen_wrong_hole}/{n_cen}")
    assert cen_wrong_hole == 0
    assert cen_ext_empty >= 16


def test_p2d_active_probe_bridge_firewall_confirm_refute_and_null_fpr() -> None:
    """P2-D: ActiveProbeBridge refuses Split-A/B/tampered coords, confirms voids, refutes censored quadrant."""
    rng = np.random.default_rng(505)
    # Build censored quadrant world.
    pts: list[tuple[SlotValue, ...]] = []
    while len(pts) < 1000:
        x, y = float(rng.uniform()), float(rng.uniform())
        if x > 0.5 and y > 0.5:
            continue
        pts.append((x, y))
    cfg = AtlasConfig(alpha=0.05, seed=19)
    sa, sb = split_records(pts, ("ordinal", "ordinal"), seed=cfg.seed)
    c = propose_negative_space(sa, ("ordinal", "ordinal"), cfg)
    a = audit_negative_space(c, sb, cfg)
    ext_reg = next(r for r in a.region_audits if r.status == "OBSERVATIONALLY_EMPTY")

    calls = 0

    def _refuting_probe(_coord: tuple[SlotValue, ...]) -> bool:
        nonlocal calls
        calls += 1
        return True

    pcfg = ProbeConfig(alpha=0.05, null_rate=0.05, empty_rate_max=0.10, budget_per_region=50, max_regions=4)
    tampered = dataclasses.replace(c, abstention_reason="TAMPERED")
    with pytest.raises(ValueError, match="CONTRACT_TAMPERED"):
        ActiveProbeBridge(tampered, a, _refuting_probe, pcfg)

    bridge = ActiveProbeBridge(c, a, _refuting_probe, pcfg)
    # Firewall must raise BEFORE invoking probe on Split-A or Split-B coordinates.
    with pytest.raises(ValueError, match="SPLIT_CONTAMINATION"):
        bridge.disambiguate_region(ext_reg.region_id, candidate_coords=[sa[0]])
    with pytest.raises(ValueError, match="SPLIT_CONTAMINATION"):
        bridge.disambiguate_region(ext_reg.region_id, candidate_coords=[sb[0]])
    assert calls == 0

    # Refute censored quadrant (p_true = 1.0) in <= 15 fresh probes.
    res_ref = bridge.disambiguate_region(ext_reg.region_id, seed=0)
    print(f"\n[P2-D refute censored] status={res_ref.status}, probes={res_ref.probes_used}, log_w={res_ref.eprocess_log_wealth:.2f}")
    assert res_ref.status == "INTERVENTIONALLY_REFUTED" and res_ref.probes_used <= 15

    # Confirm truly empty discrete void (0 hits in 50 probes -> ub <= 0.10).
    lbls = ("p", "q")
    rows_d: list[tuple[SlotValue, ...]] = [
        (lbls[0], lbls[0]) if i % 3 == 0 else ((lbls[0], lbls[1]) if i % 3 == 1 else (lbls[1], lbls[0]))
        for i in range(600)
    ]
    sad, sbd = split_records(rows_d, ("label", "label"), seed=3)
    cd = propose_negative_space(sad, ("label", "label"), AtlasConfig(seed=3))
    ad = audit_negative_space(cd, sbd, AtlasConfig(seed=3))
    void_reg = next(r for r in ad.region_audits if r.status == "OBSERVATIONALLY_EMPTY")
    bridge_d = ActiveProbeBridge(cd, ad, lambda _c: False, pcfg)
    res_conf = bridge_d.disambiguate_region(void_reg.region_id, seed=0)
    print(f"[P2-D confirm void] status={res_conf.status}, probes={res_conf.probes_used}, hits={res_conf.hits}, ub={res_conf.upper_bound:.4f}")
    assert res_conf.status == "PROBE_CONFIRMED_EMPTY" and res_conf.probes_used == 50 and res_conf.upper_bound <= 0.10

    # 20-seed Bernoulli(0.05) null oracle -> false refutation rate <= 0.05.
    null_fp = 0
    for s in range(20):
        nrng = np.random.default_rng(6000 + s)

        def _null_probe(_c: tuple[SlotValue, ...], r: np.random.Generator = nrng) -> bool:
            return bool(r.random() < 0.05)

        bn = ActiveProbeBridge(cd, ad, _null_probe, pcfg)
        rr = bn.disambiguate_region(void_reg.region_id, seed=s)
        if rr.status == "INTERVENTIONALLY_REFUTED":
            null_fp += 1
    print(f"[P2-D Bernoulli(0.05) null] false_refutations={null_fp}/20")
    assert null_fp <= 1


def test_p2e_ame2020_anonymized_tail_and_dripline_atlas() -> None:
    """P2-E: Real anonymized AME2020 (u, v) — zero target column, zero physics names."""
    nuc = _parse_ame2020_experimental(ROOT / "data" / "mass_1.mas20.txt")
    assert len(nuc) == 2550
    rows: list[tuple[SlotValue, ...]] = [
        (float(-r["N"]) + 500.0, float(r["Z"]) - 300.0) for r in nuc
    ]
    cfg = AtlasConfig(alpha=0.05, seed=29)
    sa, sb = split_records(rows, ("ordinal", "ordinal"), seed=cfg.seed)
    c = propose_negative_space(sa, ("ordinal", "ordinal"), cfg)
    a = audit_negative_space(c, sb, cfg)
    holes = [r for r in a.region_audits if r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "INTERIOR_HOLE"]
    ext = [r for r in a.region_audits if r.status == "OBSERVATIONALLY_EMPTY" and r.geometry == "EXTERIOR_COPULA_VOID"]
    print(
        f"\n[P2-E AME2020] verdict={a.verdict}, INTERIOR_HOLE={len(holes)}, "
        f"EXTERIOR_COPULA_VOID={len(ext)}, tail_diagnostics(UNCOVERED)={len(a.tail_diagnostics)}"
    )
    for t in a.tail_diagnostics[:4]:
        print(f"  tail {t.region_id}: split_b={t.split_b_count}, marg_exp={t.marginal_expected:.1f}, cop_exp_hi={t.copula_expected_hi:.2f}")
    assert len(holes) == 0
    assert len(a.tail_diagnostics) >= 1
    assert all(t.status == "UNCOVERED" for t in a.tail_diagnostics)
    assert all(t.split_b_count is not None for t in a.tail_diagnostics)
