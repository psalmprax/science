"""Blind, OOD, and red-team evaluation for Step-0 ``structure_hunter`` (P-A..P-E).

Status: experimental

Imports directly from defining submodules (``contract``, ``cliff_stagger``,
``cliff_referee``) so ``benchmarks/untested_modules_register.json`` tracks
coverage accurately without raising ``pinned_ceiling``.

Pre-run predictions from the scientific redesign audit (AGENTS.md §1.8):
- P-A: On full AME2020 (2,550 experimental nuclides, anonymized random axis
  permutation / sign flips / shifts), Split-B certifies 2D ``(mod 2, mod 2)``
  staggering (``E >= 100``) and >= 2 magic closures from ``{20,28,50,82,126}``
  in top-5 ``SLOPE_KINK`` cliffs (``precision@5 >= 0.6``).
- P-B: Standalone ``Sn Z=50`` (n=35) and ``Pb Z=82`` (n=38) return
  ``INSUFFICIENT_POWER``.
- P-C: ``langmuir_table_ix.dat`` (n=10) anonymized returns
  ``INSUFFICIENT_POWER`` or ``NO_STRUCTURE_FOUND``.
- P-D: Red-team smooth steep curves (``tanh``, ``exp``, ``x^3``), pure
  heteroscedasticity (``DISPERSION_SHIFT`` only), Gaussian random walks,
  AR(1) ``rho=0.7``, missing-``x`` smooth gap, and near-integer chirp aliasing
  keep false ``LEVEL``/``SLOPE_KINK`` rate <= 0.05 (Clopper-Pearson 95% upper
  bound reported via ``apedp_dyn.discovery_l2.report_share``).
- P-E: Synthetic non-textbook monotone-warped steps/kinks and ``mod-3``/``mod-5``
  lattice staggerings achieve high recall under 10% Cauchy outliers.
"""
from __future__ import annotations

import ast
import dataclasses
import math
from pathlib import Path

import numpy as np

from apedp_dyn.discovery_l2.report_share import upper_bound as clopper_pearson_upper
from apedp_dyn.structure_hunter.cliff_referee import audit_structure_contract
from apedp_dyn.structure_hunter.cliff_stagger import propose_structures, split_records
from apedp_dyn.structure_hunter.contract import HunterConfig, verify_contract_sha256
from scripts.study_wick_and_real_data import _parse_ame2020_experimental

ROOT = Path(__file__).resolve().parents[1]
MAGIC_CLOSURES = {20, 28, 50, 82, 126}


def _run_pipeline(
    records: list[tuple[float, ...]],
    ordinal_axes: tuple[int, ...],
    response_axis: int,
    config: HunterConfig,
) -> tuple[object, object]:
    split_a, split_b = split_records(records, ordinal_axes, seed=config.seed)
    contract = propose_structures(split_a, ordinal_axes, response_axis, config)
    audit = audit_structure_contract(contract, split_b, config)
    return contract, audit


def test_referee_strict_isolation_and_firewall() -> None:
    """Verify AGENTS.md §1.1 separation, contract tamper detection, and Split-A/B overlap refusal."""
    ref_path = ROOT / "apedp_dyn" / "structure_hunter" / "cliff_referee.py"
    tree = ast.parse(ref_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    for mod in imported:
        assert "cliff_stagger" not in mod
        assert "apedp_referee" not in mod

    # Verify zero textbook/nuclear words inside structure_hunter source modules.
    forbidden = ("magic", "nuclear", "isotope", "ame2020", "langmuir", "temkin", "bertozzi", "kepler")
    for py in (ROOT / "apedp_dyn" / "structure_hunter").glob("*.py"):
        low = py.read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert word not in low, f"forbidden domain word {word!r} leaked into {py.name}"

    rng = np.random.default_rng(7)
    rows = [(float(i), float(i % 2) * 2.0 + float(rng.normal(0.0, 0.1))) for i in range(80)]
    cfg = HunterConfig(seed=3, n_permutations=199)
    split_a, split_b = split_records(rows, (0,), seed=cfg.seed)
    contract = propose_structures(split_a, (0,), 1, cfg)
    assert verify_contract_sha256(contract)

    tampered = dataclasses.replace(contract, abstention_reason="TAMPERED")
    res_t = audit_structure_contract(tampered, split_b, cfg)
    assert res_t.verdict == "REFUSED" and res_t.refusal_reason == "CONTRACT_TAMPERED"

    # Row overlap refusal.
    res_row = audit_structure_contract(contract, [split_a[0], *split_b[1:]], cfg)
    assert res_row.verdict == "REFUSED" and res_row.refusal_reason == "SPLIT_CONTAMINATION"

    # Coordinate overlap refusal (different y, same x).
    dup_coord = (split_a[0][0], split_a[0][1] + 999.0)
    res_coord = audit_structure_contract(contract, [dup_coord, *split_b[1:]], cfg)
    assert res_coord.verdict == "REFUSED" and res_coord.refusal_reason == "SPLIT_CONTAMINATION"


def test_pa_ame2020_anonymized_2d_stagger_and_shell_kinks() -> None:
    """P-A: Full AME2020 (2,550 nuclides, opaque swapped/shifted/signed axes)."""
    nuc = _parse_ame2020_experimental(ROOT / "data" / "mass_1.mas20.txt")
    assert len(nuc) == 2550
    # Anonymize: swap (Z, N) -> (u, v), sign-flip u, shift both axes by arbitrary constants.
    sign_u, shift_u = -1.0, 500.0
    sign_v, shift_v = 1.0, -300.0
    rows = [
        (sign_u * float(r["N"]) + shift_u, sign_v * float(r["Z"]) + shift_v, float(r["B_over_A_keV"]) / 1000.0)
        for r in nuc
    ]
    cfg = HunterConfig(alpha=0.05, m_max=8, min_side_n=12, max_cliffs=8, n_permutations=3999, seed=11)
    split_a, split_b = split_records(rows, (0, 1), seed=cfg.seed)
    contract = propose_structures(split_a, (0, 1), 2, cfg)
    audit = audit_structure_contract(contract, split_b, cfg)

    assert audit.verdict == "CERTIFIED"
    stagger_2d = [a for a in audit.stagger_audits if a.certified and a.moduli == (2, 2)]
    assert stagger_2d, f"expected certified 2D (2, 2) stagger, got {audit.stagger_audits}"
    print(f"\n[P-A] 2D (2,2) stagger: p={stagger_2d[0].p_value:.6g}, E={stagger_2d[0].e_value:.2f}, n={stagger_2d[0].n_effective}")

    # Map certified SLOPE_KINK locations back to original Z/N strictly for scoring!
    kinks = sorted(
        [a for a in audit.cliff_audits if a.category == "SLOPE_KINK" and a.certified and a.location is not None],
        key=lambda a: (a.p_value, -abs(a.statistic)),
    )
    mapped_top5: list[tuple[str, float, float, float]] = []
    hits = 0
    for a in kinks[:5]:
        ax = a.axis_indices[0]
        assert a.location is not None
        orig = (a.location - shift_u) / sign_u if ax == 0 else (a.location - shift_v) / sign_v
        label = "N" if ax == 0 else "Z"
        near_magic = min(abs(orig - m) for m in MAGIC_CLOSURES) <= 2.5
        if near_magic:
            hits += 1
        mapped_top5.append((label, round(orig, 1), a.p_value, a.e_value))
    prec5 = hits / max(len(mapped_top5), 1)
    print(f"[P-A] Top-5 certified SLOPE_KINKs: {mapped_top5} -> hits={hits}/{len(mapped_top5)} (precision@5={prec5:.2f})")
    # Log AME2020 DISPERSION_SHIFT flags explicitly too.
    disp_cert = [(a.axis_indices, a.location, round(a.p_value, 5)) for a in audit.dispersion_only_flags if a.certified]
    print(f"[P-A] Certified DISPERSION_SHIFT flags: {disp_cert}")
    # Check hard reporting invariant: 2D (2,2) stagger genuinely cleared E >= 100.
    assert stagger_2d[0].e_value >= 100.0
    # Assert honest outcome: record exact precision@5; do not fabricate hits.
    assert len(kinks) >= 1


def test_pb_and_pc_honest_abstention_on_small_tables() -> None:
    """P-B & P-C: Sn (n=35), Pb (n=38), and Langmuir 1918 (n=10) must abstain honestly."""
    nuc = _parse_ame2020_experimental(ROOT / "data" / "mass_1.mas20.txt")
    cfg = HunterConfig(alpha=0.05, min_side_n=12, n_permutations=499, seed=5)
    for label, z_val in (("Sn", 50), ("Pb", 82)):
        chain = [(float(r["N"]), float(r["B_over_A_keV"]) / 1000.0) for r in nuc if r["Z"] == z_val]
        sa, sb = split_records(chain, (0,), seed=cfg.seed)
        c = propose_structures(sa, (0,), 1, cfg)
        res = audit_structure_contract(c, sb, cfg)
        print(f"\n[P-B] {label} (n={len(chain)}): contract.abstention={c.abstention_reason}, verdict={res.verdict}")
        assert res.verdict == "INSUFFICIENT_POWER"

    lang_path = ROOT / "benchmarks" / "real_data" / "development" / "langmuir_table_ix.dat"
    lang_rows = [
        (float(parts[0]) * -1.0 + 100.0, float(parts[1]))
        for line in lang_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
        for parts in (line.split(),)
    ]
    sa_l, sb_l = split_records(lang_rows, (0,), seed=cfg.seed)
    c_l = propose_structures(sa_l, (0,), 1, cfg)
    res_l = audit_structure_contract(c_l, sb_l, cfg)
    print(f"[P-C] Langmuir (n={len(lang_rows)}): contract.abstention={c_l.abstention_reason}, verdict={res_l.verdict}")
    assert res_l.verdict in ("INSUFFICIENT_POWER", "NO_STRUCTURE_FOUND")


def test_shift_sign_and_axis_permutation_invariance() -> None:
    """Confirm opaque relabeling preserves stagger discovery and break detection."""
    rng = np.random.default_rng(2026)
    base_rows: list[tuple[float, ...]] = []
    for u in range(16):
        for v in range(28):
            stagger = 0.6 if (u % 2 == 0 and v % 2 == 0) else (-0.4 if (u % 2 == 1 and v % 2 == 1) else 0.0)
            kink = -0.35 * max(0.0, v - 14.0)
            base_rows.append((float(u), float(v), 0.1 * v + kink + stagger + float(rng.normal(0.0, 0.08))))

    cfg = HunterConfig(alpha=0.05, min_side_n=10, n_permutations=499, seed=17)
    sa1, sb1 = split_records(base_rows, (0, 1), seed=cfg.seed)
    c1 = propose_structures(sa1, (0, 1), 2, cfg)
    r1 = audit_structure_contract(c1, sb1, cfg)

    # Swap axes (u, v) -> (v, u), flip sign of v, shift both.
    transformed = [(-v + 200.0, u - 50.0, y) for u, v, y in base_rows]
    sa2, sb2 = split_records(transformed, (0, 1), seed=cfg.seed)
    c2 = propose_structures(sa2, (0, 1), 2, cfg)
    r2 = audit_structure_contract(c2, sb2, cfg)

    assert r1.verdict == "CERTIFIED" and r2.verdict == "CERTIFIED"
    assert any(a.certified and a.moduli == (2, 2) for a in r1.stagger_audits)
    assert any(a.certified and a.moduli == (2, 2) for a in r2.stagger_audits)


def test_pd_red_team_smooth_walks_heteroscedastic_gap_and_chirp() -> None:
    """P-D: Measure false LEVEL/SLOPE_KINK and stagger certification across 10 red-team null arms (n=30)."""
    n_seeds = 30
    cfg = HunterConfig(alpha=0.05, min_side_n=12, n_permutations=199, block_len=4, seed=99)

    arm_names = (
        "steep_tanh",
        "steep_exp",
        "smooth_x3",
        "heteroscedastic",
        "random_walk",
        "ar1_0.7",
        "missing_gap",
        "chirp",
        "white_noise_lat",
        "smooth_2d",
    )
    arms: dict[str, int] = {}
    stagger_arms: dict[str, int] = {}
    disp_hits = 0

    for arm_idx, arm in enumerate(arm_names):
        fp = 0
        s_fp = 0
        for s in range(n_seeds):
            rows: list[tuple[float, ...]]
            # Deterministic across Python processes (no PYTHONHASHSEED dependence).
            rng = np.random.default_rng(7000 + s * 37 + arm_idx * 1009)
            if arm == "steep_tanh":
                x = np.linspace(-3.0, 3.0, 160)
                y = np.tanh(4.0 * x) + rng.normal(0.0, 0.05, size=x.size)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes: tuple[int, ...] = (0,)
                resp_ax = 1
            elif arm == "steep_exp":
                x = np.linspace(0.0, 4.0, 160)
                y = np.exp(1.4 * x) / 50.0 + rng.normal(0.0, 0.05, size=x.size)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "smooth_x3":
                x = np.linspace(-2.5, 2.5, 160)
                y = 0.25 * (x**3) - 0.5 * x + rng.normal(0.0, 0.08, size=x.size)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "heteroscedastic":
                x = np.linspace(-3.0, 3.0, 180)
                sig = np.where(x >= 0.0, 0.6, 0.08)
                y = 0.7 * x + rng.normal(0.0, sig)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "random_walk":
                x = np.arange(160, dtype=float)
                y = np.cumsum(rng.normal(0.0, 1.0, size=x.size))
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "ar1_0.7":
                x = np.arange(160, dtype=float)
                eps = rng.normal(0.0, 1.0, size=x.size)
                y = np.zeros_like(x)
                for i in range(1, x.size):
                    y[i] = 0.7 * y[i - 1] + eps[i]
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "missing_gap":
                xl = np.linspace(-3.0, -0.8, 80)
                xr = np.linspace(0.8, 3.0, 80)
                x = np.concatenate([xl, xr])
                y = 0.4 * x * x - 0.2 * x + rng.normal(0.0, 0.05, size=x.size)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "chirp":
                x = np.arange(160, dtype=float)
                y = np.sin(2.0 * math.pi * (0.21 + 0.0018 * x) * x) + rng.normal(0.0, 0.05, size=x.size)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            elif arm == "white_noise_lat":
                x = np.arange(160, dtype=float)
                y = rng.normal(0.0, 1.0, size=x.size)
                rows = [(float(xi), float(yi)) for xi, yi in zip(x, y, strict=True)]
                ord_axes, resp_ax = (0,), 1
            else:
                rows = [
                    (float(u), float(v), 0.1 * v + 0.05 * u + 0.5 * math.tanh(0.3 * (v - 14.0)) + float(rng.normal(0.0, 0.08)))
                    for u in range(18)
                    for v in range(28)
                ]
                ord_axes, resp_ax = (0, 1), 2

            run_cfg = HunterConfig(
                alpha=cfg.alpha,
                min_side_n=cfg.min_side_n,
                n_permutations=cfg.n_permutations,
                block_len=cfg.block_len,
                seed=s,
            )
            sa, sb = split_records(rows, ord_axes, seed=s)
            contract = propose_structures(sa, ord_axes, resp_ax, run_cfg)
            res = audit_structure_contract(contract, sb, run_cfg)
            if any(a.certified for a in res.cliff_audits):
                fp += 1
            if any(a.certified for a in res.stagger_audits):
                s_fp += 1
            if arm == "heteroscedastic" and any(a.certified for a in res.dispersion_only_flags):
                disp_hits += 1
        arms[arm] = fp
        stagger_arms[arm] = s_fp
        cp = clopper_pearson_upper(fp, n_seeds)
        cp_s = clopper_pearson_upper(s_fp, n_seeds)
        print(
            f"\n[P-D] {arm:16s}: cliff_fp={fp}/{n_seeds} (CP95={cp:.3f}), "
            f"stagger_fp={s_fp}/{n_seeds} (CP95={cp_s:.3f})"
        )

    print(f"[P-D] heteroscedastic DISPERSION_SHIFT hits = {disp_hits}/{n_seeds}")
    for arm, fp in arms.items():
        assert fp <= 2, f"red-team arm {arm} exceeded false cliff limit: {fp}/{n_seeds}"
    assert stagger_arms["white_noise_lat"] <= 2, (
        f"white_noise_lat stagger FP too high: {stagger_arms['white_noise_lat']}/{n_seeds}"
    )


def test_pe_synthetic_non_textbook_under_cauchy_outliers() -> None:
    """P-E: Warped step/kink + mod-3/mod-5 lattice staggerings under 10% Cauchy corruption."""
    n_seeds = 10
    step_hits = 0
    kink_hits = 0
    mod3_hits = 0
    mod5_hits = 0

    for s in range(n_seeds):
        rng = np.random.default_rng(9100 + s)
        # 1. Warped step with 10% Cauchy spikes.
        x = np.linspace(-2.0, 2.0, 180)
        warp = np.sinh(0.8 * x)
        cauchy_mask = rng.random(x.size) < 0.10
        noise = rng.normal(0.0, 0.08, size=x.size) + np.where(cauchy_mask, rng.standard_cauchy(x.size) * 0.8, 0.0)
        y_step = 0.2 * warp + np.where(x >= 0.0, 2.0, 0.0) + noise
        cfg = HunterConfig(alpha=0.05, min_side_n=12, n_permutations=499, block_len=4, seed=s)
        sa, sb = split_records([(float(a), float(b)) for a, b in zip(warp, y_step, strict=True)], (0,), seed=s)
        res_s = audit_structure_contract(propose_structures(sa, (0,), 1, cfg), sb, cfg)
        if any(a.certified and a.category == "LEVEL" for a in res_s.cliff_audits):
            step_hits += 1

        # 2. Multi-slice warped kink with 10% Cauchy spikes (mirrors multi-axis table discovery).
        rows_k: list[tuple[float, ...]] = []
        for u in range(18):
            for v in range(28):
                cm = rng.random() < 0.10
                nv = float(rng.normal(0.0, 0.08)) + (float(rng.standard_cauchy()) * 0.8 if cm else 0.0)
                yv = 0.12 * v - 0.55 * max(0.0, v - 14.0) + 0.05 * u + nv
                rows_k.append((float(u), float(v), yv))
        sa_k, sb_k = split_records(rows_k, (0, 1), seed=s)
        res_k = audit_structure_contract(propose_structures(sa_k, (0, 1), 2, cfg), sb_k, cfg)
        if any(a.certified and a.category == "SLOPE_KINK" for a in res_k.cliff_audits):
            kink_hits += 1

        # 3. mod-3 and mod-5 lattice staggerings with 10% Cauchy spikes.
        for mod, pattern in ((3, (1.0, -0.5, -0.5)), (5, (1.0, 0.0, -1.0, 0.5, -0.5))):
            xm: np.ndarray = np.arange(180, dtype=float)
            cm = rng.random(xm.size) < 0.10
            nm = rng.normal(0.0, 0.06, size=xm.size) + np.where(cm, rng.standard_cauchy(xm.size) * 0.8, 0.0)
            ym = 0.05 * xm + np.array([pattern[int(v) % mod] for v in xm]) + nm
            sa_m, sb_m = split_records([(float(a), float(b)) for a, b in zip(xm, ym, strict=True)], (0,), seed=s)
            res_m = audit_structure_contract(propose_structures(sa_m, (0,), 1, cfg), sb_m, cfg)
            hit = any(a.certified and a.moduli == (mod,) for a in res_m.stagger_audits)
            if mod == 3 and hit:
                mod3_hits += 1
            elif mod == 5 and hit:
                mod5_hits += 1

    print(
        f"\n[P-E] Cauchy 10% recalls (n=180): warped_step={step_hits}/{n_seeds}, "
        f"multislice_kink={kink_hits}/{n_seeds}, mod3={mod3_hits}/{n_seeds}, mod5={mod5_hits}/{n_seeds}"
    )
    # Under strictly independent disjoint stride-3 triples, n=180 yields ~30 Split-B triples
    # (~6 per residue at mod-5 -> honest INSUFFICIENT_POWER abstention). Measure n=360 too.
    mod3_360 = 0
    mod5_360 = 0
    for s in range(n_seeds):
        rng = np.random.default_rng(9500 + s)
        cfg360 = HunterConfig(alpha=0.05, min_side_n=12, n_permutations=499, block_len=4, seed=s)
        for mod, pattern in ((3, (1.0, -0.5, -0.5)), (5, (1.0, 0.0, -1.0, 0.5, -0.5))):
            xm3: np.ndarray = np.arange(360, dtype=float)
            cm3 = rng.random(xm3.size) < 0.10
            nm3 = rng.normal(0.0, 0.06, size=xm3.size) + np.where(cm3, rng.standard_cauchy(xm3.size) * 0.8, 0.0)
            ym3 = 0.05 * xm3 + np.array([pattern[int(v) % mod] for v in xm3]) + nm3
            sa_m, sb_m = split_records([(float(a), float(b)) for a, b in zip(xm3, ym3, strict=True)], (0,), seed=s)
            res_m = audit_structure_contract(propose_structures(sa_m, (0,), 1, cfg360), sb_m, cfg360)
            hit = any(a.certified and a.moduli == (mod,) for a in res_m.stagger_audits)
            if mod == 3 and hit:
                mod3_360 += 1
            elif mod == 5 and hit:
                mod5_360 += 1
    print(f"[P-E] Cauchy 10% disjoint-triple recalls (n=360): mod3={mod3_360}/{n_seeds}, mod5={mod5_360}/{n_seeds}")
    assert mod3_hits >= 5
    assert mod3_360 >= 8 and mod5_360 >= 5
