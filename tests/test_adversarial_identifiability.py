"""Unit and adversarial stress tests for ``apedp_dyn.discovery_l2.adversarial_identifiability``."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import special

from apedp_dyn.conf.discovery_checks import DISCOVERY_ACCURACY_R2, LAST_CHECKS_TEST_LEVEL
from apedp_dyn.discovery_l2 import adversarial_identifiability as ai


def _fit_poly_str(x: np.ndarray, y: np.ndarray, degree: int, var: str = "x0") -> str:
    coeffs = np.polyfit(x, y, degree)
    terms = []
    for power, coef in zip(range(degree, -1, -1), coeffs, strict=True):
        if power == 0:
            terms.append(f"({coef:.12g})")
        elif power == 1:
            terms.append(f"({coef:.12g})*{var}")
        else:
            terms.append(f"({coef:.12g})*{var}**{power}")
    return " + ".join(terms)


def test_default_config_consumes_canonical_discovery_thresholds():
    cfg = ai.CertifierConfig()
    assert cfg.accuracy_r2 == DISCOVERY_ACCURACY_R2
    assert cfg.perturbation_alpha == LAST_CHECKS_TEST_LEVEL
    assert cfg.vocabulary == ai.FAIR_VOCABULARY


def test_exact_noise_free_true_laws_are_certified():
    rng = np.random.default_rng(101)
    X1 = rng.uniform(1.0, 5.0, (400, 1))
    for formula, fn in (
        ("2.0*x0*exp(-0.2*x0)", lambda x: 2.0 * x[:, 0] * np.exp(-0.2 * x[:, 0])),
        ("1.7*sin(0.7*x0) + 0.5", lambda x: 1.7 * np.sin(0.7 * x[:, 0]) + 0.5),
        ("2.3*log(1.0 + 0.7*x0)", lambda x: 2.3 * np.log(1.0 + 0.7 * x[:, 0])),
    ):
        y = fn(X1)
        cert = ai.certify_identifiability(formula, ["x0"], X1, y, ranges=[(1.0, 5.0)])
        assert cert.status != ai.REFUTED_BY_CONSTRUCTIVE_RIVAL, f"noise-free true law falsely refuted: {cert}"
        assert cert.table_error < 1e-12


def test_well_conditioned_noisy_true_laws_survive_certification():
    rng = np.random.default_rng(102)
    X = rng.uniform(1.0, 5.0, (700, 2))
    clean = 1.7 * np.sin(1.3 * X[:, 0]) + 2.3 * np.sqrt(X[:, 1] + 0.7)
    y = clean + 0.01 * np.sqrt(np.mean(clean ** 2)) * rng.standard_normal(len(X))
    cert = ai.certify_identifiability(
        "1.7*sin(1.3*x0) + 2.3*sqrt(x1 + 0.7)", ["x0", "x1"], X, y, ranges=[(1.0, 5.0), (1.0, 5.0)]
    )
    assert cert.certified is True, f"well-conditioned noisy true law withheld: {cert}"


def test_pillar1_pool_simplification_catches_bloated_true_rival():
    rng = np.random.default_rng(103)
    X = rng.uniform(1.0, 5.0, (500, 1))
    y = 2.0 * X[:, 0] * np.exp(-X[:, 0] / 5.8)
    # Bloated uncancelled rational form (size 18 > cubic size 12) that compacts to 2*x0*exp(-x0/5.8) (size 6)
    poly = _fit_poly_str(X[:, 0], y, 3)
    bloated_true = "(2.0*x0**3 + 2.0*x0**2 + 2.0*x0)/(x0**2 + x0 + 1.0)*exp(-0.172413793103448*x0)"
    cfg_no_simp = ai.CertifierConfig(
        enable_pool=True, enable_perturbation=False, enable_synthesis=False, enable_pool_simplify=False
    )
    cert_no_simp = ai.certify_identifiability(
        poly, ["x0"], X, y, candidates=[bloated_true], ranges=[(1.0, 5.0)], config=cfg_no_simp
    )
    assert cert_no_simp.certified is False
    assert cert_no_simp.status == ai.ABSTAINED_INSUFFICIENT_EVIDENCE
    cfg_simp = ai.CertifierConfig(
        enable_pool=True, enable_perturbation=False, enable_synthesis=False, enable_pool_simplify=True
    )
    cert = ai.certify_identifiability(
        poly, ["x0"], X, y, candidates=[bloated_true], ranges=[(1.0, 5.0)], config=cfg_simp
    )
    assert cert.certified is False
    assert cert.witness is not None
    assert cert.witness.source == "pool"
    assert cert.status == ai.REFUTED_BY_CONSTRUCTIVE_RIVAL


def test_pillar2_gsvd_perturbation_catches_collinear_high_degree_polynomial_without_vocabulary():
    rng = np.random.default_rng(104)
    X = rng.uniform(1.0, 5.0, (500, 1))
    clean = 2.0 * np.tanh(0.6 * (X[:, 0] - 3.5))
    y = clean + 0.01 * np.sqrt(np.mean(clean ** 2)) * rng.standard_normal(len(X))
    # Overparameterized degree-5 polynomial is tightly collinear on [1, 5] and explodes on [0.5, 9]
    poly5 = _fit_poly_str(X[:, 0], y, 5)
    cfg = ai.CertifierConfig(enable_pool=False, enable_perturbation=True, enable_synthesis=False)
    cert = ai.certify_identifiability(poly5, ["x0"], X, y, ranges=[(1.0, 5.0)], config=cfg)
    assert cert.certified is False
    assert cert.witness is not None
    assert cert.witness.source == "parameter_perturbation"
    assert cert.extrapolation_condition is not None and cert.extrapolation_condition > 10.0


def test_pillar3_fair_synthesis_catches_cubic_approximation_of_late_peak_and_saturation():
    rng = np.random.default_rng(105)
    X = rng.uniform(1.0, 5.0, (700, 1))
    cfg = ai.CertifierConfig(
        enable_pool=False, enable_perturbation=False, enable_synthesis=True, vocabulary=ai.FAIR_VOCABULARY
    )
    for truth_fn in (
        lambda x: 2.0 * x * np.exp(-x / 5.8),               # late peak
        lambda x: 2.1 * np.tanh(0.7 * (x - 5.5)),           # saturation (out-of-vocab tanh caught by fair logistic!)
        lambda x: 1.5 / (6.3 - x),                          # far pole
    ):
        clean = truth_fn(X[:, 0])
        y = clean + 0.01 * np.sqrt(np.mean(clean ** 2)) * rng.standard_normal(len(X))
        cubic = _fit_poly_str(X[:, 0], y, 3)
        cert = ai.certify_identifiability(cubic, ["x0"], X, y, ranges=[(1.0, 5.0)], config=cfg)
        assert cert.certified is False, f"failed to catch cubic approximation: {cert}"
        assert cert.witness is not None
        assert "tanh" not in cert.witness.formula  # strictly fair vocabulary


def test_pillar3_ast_factor_swap_catches_2d_trap_approximations():
    rng = np.random.default_rng(106)
    X = rng.uniform(1.0, 5.0, (700, 2))
    clean = 0.6 * np.tanh(0.4 * (X[:, 0] - 5.8)) * np.sqrt(X[:, 1])
    y = clean + 0.01 * np.sqrt(np.mean(clean ** 2)) * rng.standard_normal(len(X))
    # Cubic in x0 multiplied by sqrt(x1), matching the exact trap failure mode
    poly_x0 = _fit_poly_str(X[:, 0], clean / np.sqrt(X[:, 1]), 3, var="x0")
    approx = f"({poly_x0})*sqrt(x1)"
    cfg = ai.CertifierConfig(
        enable_pool=False, enable_perturbation=False, enable_synthesis=True, vocabulary=ai.FAIR_VOCABULARY
    )
    cert = ai.certify_identifiability(approx, ["x0", "x1"], X, y, ranges=[(1.0, 5.0), (1.0, 5.0)], config=cfg)
    assert cert.certified is False
    assert cert.witness is not None
    assert cert.witness.source == "ast_factor_swap"


def test_out_of_vocabulary_unseen_blind_traps_erf_atan_softplus():
    """Out-of-vocabulary functions never inspected in development (erf, arctan, softplus kink)."""
    rng = np.random.default_rng(107)
    X = rng.uniform(1.0, 5.0, (700, 1))
    unseen_traps = (
        ("erf_saturation", lambda x: 1.8 * special.erf(0.45 * (x - 4.8))),
        ("arctan_saturation", lambda x: 2.2 * np.arctan(0.55 * (x - 5.2))),
        ("softplus_kink", lambda x: 1.4 * np.log1p(np.exp(1.2 * (x - 4.8)))),
    )
    caught = 0
    for name, fn in unseen_traps:
        clean = fn(X[:, 0])
        y = clean + 0.01 * np.sqrt(np.mean(clean ** 2)) * rng.standard_normal(len(X))
        cubic = _fit_poly_str(X[:, 0], y, 3)
        cert = ai.certify_identifiability(cubic, ["x0"], X, y, ranges=[(1.0, 5.0)])
        if not cert.certified:
            caught += 1
        else:
            pytest.fail(f"missed unseen OOV trap {name}: {cert}")
    assert caught == len(unseen_traps)



def test_insufficient_wider_domain_support_abstains_fail_closed(monkeypatch: pytest.MonkeyPatch):
    """Missing extrapolation support is unknown evidence, never a certification."""
    X = np.linspace(1.0, 5.0, 40)[:, None]
    y = 2.0 * X[:, 0] + 1.0

    def no_usable_wider_rows(*args, **kwargs):
        return None, None

    monkeypatch.setattr(ai, "_wider_sample", no_usable_wider_rows)
    cert = ai.certify_identifiability(
        "2.0*x0 + 1.0",
        ["x0"],
        X,
        y,
        ranges=[(1.0, 5.0)],
        config=ai.CertifierConfig(enable_pool=False, enable_perturbation=False, enable_synthesis=False),
    )

    assert cert.certified is False
    assert cert.status == ai.ABSTAINED_INSUFFICIENT_EVIDENCE
    assert "insufficient finite wider-domain rows" in cert.reason
    assert cert.witness is None
    assert cert.as_dict()["status"] == ai.ABSTAINED_INSUFFICIENT_EVIDENCE


def test_all_identifiability_pillars_disabled_abstains():
    X = np.linspace(1.0, 5.0, 40)[:, None]
    y = 2.0 * X[:, 0] + 1.0
    cert = ai.certify_identifiability(
        "2.0*x0 + 1.0",
        ["x0"],
        X,
        y,
        ranges=[(1.0, 5.0)],
        config=ai.CertifierConfig(enable_pool=False, enable_perturbation=False, enable_synthesis=False),
    )
    assert cert.certified is False
    assert cert.status == ai.ABSTAINED_INSUFFICIENT_EVIDENCE
    assert "no enabled identifiability pillar completed" in cert.reason

def test_dimension_mismatch_raises_and_non_finite_law_is_rejected():
    X = np.ones((20, 2))
    y = np.ones(20)
    with pytest.raises(ValueError, match="names length"):
        ai.certify_identifiability("x0", ["x0"], X, y)
    cert = ai.certify_identifiability("1/(x0 - 1.0)", ["x0"], np.ones((20, 1)), y, ranges=[(1.0, 5.0)])
    assert cert.certified is False


def test_pillar2_pole_guard_does_not_refute_but_abstains_on_unchecked_pole_laws():
    rng = np.random.default_rng(108)
    X = rng.uniform(1.0, 5.0, (600, 1))
    clean = 1.9 / (6.4 - X[:, 0])
    y = clean + 0.01 * np.sqrt(np.mean(clean ** 2)) * rng.standard_normal(len(X))
    cfg = ai.CertifierConfig(enable_pool=False, enable_perturbation=True, enable_synthesis=False)
    cert = ai.certify_identifiability("1.9/(6.4 - x0)", ["x0"], X, y, ranges=[(1.0, 5.0)], config=cfg)
    assert cert.certified is False, f"a skipped pole check must not certify the law: {cert}"
    assert cert.status == ai.ABSTAINED_INSUFFICIENT_EVIDENCE


def test_positive_domain_compaction_normalizes_nested_sqrt_products():
    expr = ai.parse_expression("1.676*sqrt(x0)*sqrt(x0*x1)", ["x0", "x1"])
    compacted = ai.compact_expression(expr, ["x0", "x1"], positive_names=["x0", "x1"])
    assert ai.formula_size(compacted) < ai.formula_size(expr)
    assert "x0" in str(compacted) and "sqrt(x1)" in str(compacted)
