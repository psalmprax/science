"""Scope-limited PDE discovery acceptance and adversarial manufactured controls."""

from dataclasses import replace

import numpy as np
import pytest

from apedp_dyn.epistemic.experiment_ledger import (
    FullLineageExperimentLedger,
    HoldoutContaminationError,
)
from apedp_dyn.pde.periodic_ns import (
    adjudicate_periodic_ns,
    discover_periodic_ns,
    manufacture_periodic_ns,
    symbolic_identity,
)
from apedp_dyn.pde.referee import PdeReferee


def controls():
    dev = manufacture_periodic_ns("taylor_green", 1, (0.87, 0.0, 0.0), 18, 0.071, 0.00017, 0.143)
    hold = manufacture_periodic_ns("abc_beltrami", 2, (0.71, 0.43, 0.19), 24, 0.281, 0.00013, 0.143)
    return dev, hold, discover_periodic_ns(dev)


@pytest.mark.parametrize(
    "nu,wave,n,t,h",
    [
        (0.067, 1, 16, 0.21, 0.00021),
        (0.217, 2, 24, 0.13, 0.00013),
        (0.33, 3, 24, 0.19, 0.00019),
        (0.113, 2, 20, 0.37, 0.00017),
    ],
)
def test_fresh_matched_holdout_pipeline(nu, wave, n, t, h):
    dev = manufacture_periodic_ns("abc_beltrami", 1, (0.56, 0.41, 0.27), 18, 0.051, h, nu)
    # Fresh family, grid, amplitudes, time and (often) wavenumber.  ν is shared.
    unseen = manufacture_periodic_ns("taylor_green", wave, (0.93, 0.0, 0.0), n, t, h, nu)
    fit = discover_periodic_ns(dev)
    assert fit.viscosity == pytest.approx(nu, abs=1e-8)
    receipt = PdeReferee().adjudicate_periodic_incompressible(fit, dev, unseen)
    assert receipt.accepted, receipt
    assert set(receipt.residuals) == {
        "observation",
        "divergence",
        "energy",
        "momentum",
        "pressure_poisson",
    }
    assert all(receipt.residuals[k] < receipt.numerical_envelopes[k] for k in receipt.residuals)


def test_symbolic_oracles_independent():
    assert symbolic_identity("taylor_green")
    assert symbolic_identity("abc_beltrami")


def test_energy_only_false_positives_are_rejected_by_referee():
    dev, hold, fit = controls()
    r = PdeReferee().adjudicate_periodic_incompressible(replace(fit, pressure=-1.0), dev, hold)
    assert not r.accepted
    assert r.residuals["energy"] < r.numerical_envelopes["energy"]
    assert r.residuals["momentum"] > r.numerical_envelopes["momentum"]
    flipped = replace(hold, pressure=-hold.pressure)
    r = PdeReferee().adjudicate_periodic_incompressible(fit, dev, flipped)
    assert not r.accepted
    assert r.residuals["energy"] < r.numerical_envelopes["energy"]
    assert r.residuals["pressure_poisson"] > r.numerical_envelopes["pressure_poisson"]


def test_wrong_viscosity_and_compressibility_rejected():
    dev, hold, fit = controls()
    ref = PdeReferee()
    assert not ref.adjudicate_periodic_incompressible(
        replace(fit, viscosity=0.18), dev, hold
    ).accepted
    x = np.arange(hold.velocity.shape[-1]) * 2 * np.pi / hold.velocity.shape[-1]
    u = hold.velocity.copy()
    u[:, 0] += 0.01 * np.sin(x)[None, :, None, None]
    bad = ref.adjudicate_periodic_incompressible(fit, dev, replace(hold, velocity=u))
    assert not bad.accepted and bad.residuals["divergence"] > bad.numerical_envelopes["divergence"]


def test_pressure_gauge_and_sealed_arrays():
    dev, hold, fit = controls()
    gauge = replace(hold, pressure=hold.pressure + np.arange(5)[:, None, None, None])
    assert PdeReferee().adjudicate_periodic_incompressible(fit, dev, gauge).accepted
    with pytest.raises(ValueError):
        hold.velocity.setflags(write=True)
    with pytest.raises(ValueError):
        hold.pressure.setflags(write=True)


def test_development_overlap_and_forged_hashes_refused():
    dev, hold, fit = controls()
    ref = PdeReferee()
    assert not ref.adjudicate_periodic_incompressible(fit, dev, dev).accepted
    different_grid = manufacture_periodic_ns(
        dev.family, dev.wave, dev.amplitudes, 24, dev.center_time, dev.dt, dev.reference_viscosity
    )
    assert not ref.adjudicate_periodic_incompressible(fit, dev, different_grid).accepted
    gauge = replace(dev, pressure=dev.pressure + 1)
    assert not ref.adjudicate_periodic_incompressible(fit, dev, gauge).accepted
    forged = replace(fit, training_velocity_hashes=("z" * 64,) * 5)
    assert not adjudicate_periodic_ns(forged, hold).accepted
    malformed = replace(fit, training_velocity_hashes=(5,) * 5)  # intentionally hostile type
    assert not adjudicate_periodic_ns(malformed, hold).accepted
    another = discover_periodic_ns(hold)
    assert not ref.adjudicate_periodic_incompressible(another, dev, hold).accepted


def test_tiny_zero_and_pressure_degenerate_refused():
    dev, _hold, fit = controls()
    ref = PdeReferee()
    tiny = manufacture_periodic_ns("abc_beltrami", 1, (1e-18, 2e-18, 3e-18), 12, 0.2, 0.001, 0.13)
    for c in (fit, replace(fit, viscosity=99.0)):
        assert not ref.adjudicate_periodic_incompressible(c, dev, tiny).accepted
        assert not ref.adjudicate_periodic_incompressible(
            c,
            dev,
            replace(
                tiny, velocity=np.zeros_like(tiny.velocity), pressure=np.zeros_like(tiny.pressure)
            ),
        ).accepted
    with pytest.raises(ValueError, match="unresolved"):
        discover_periodic_ns(tiny)
    shear = manufacture_periodic_ns("abc_beltrami", 1, (1.0, 0.0, 0.0), 16, 0.27, 0.0001, 0.143)
    # Exact constant-pressure Beltrami mode cannot identify pressure by this test.
    assert not ref.adjudicate_periodic_incompressible(fit, dev, shear).accepted


def test_bad_metadata_and_nonfinite_refused():
    dev, hold, fit = controls()
    for changes in (
        {"forcing": "nonzero"},
        {"domain": "R3"},
        {"wave": 99},
        {"dt": np.bool_(True)},
        {"reference_viscosity": float("nan")},
        {"velocity": hold.velocity.astype(np.float32)},
    ):
        with pytest.raises((ValueError, TypeError)):
            replace(hold, **changes)
    v = hold.velocity.copy()
    v[0, 0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        replace(hold, velocity=v)
    for c in (
        replace(fit, viscosity=float("nan")),
        replace(fit, viscosity=-1.0),
        replace(fit, pressure=np.bool_(True)),
        replace(fit, viscosity="invalid"),
    ):
        assert not adjudicate_periodic_ns(c, hold).accepted
        assert not PdeReferee().adjudicate_periodic_incompressible(c, dev, hold).accepted


def test_ledger_burns_failing_vector_pressure_holdout():
    dev, hold, fit = controls()
    ledger = FullLineageExperimentLedger(require_holdout_fingerprint=True)
    ref = PdeReferee(experiment_ledger=ledger)
    bad = ref.adjudicate_periodic_incompressible(
        replace(fit, pressure=-1.0),
        dev,
        hold,
        candidate_id="ns_bad",
        dataset_id="NS",
        slice_identifier="A",
    )
    assert not bad.accepted and ledger.is_holdout_burned("NS", "A")
    with pytest.raises(HoldoutContaminationError):
        ref.adjudicate_periodic_incompressible(
            fit, dev, hold, candidate_id="ns_reused", dataset_id="NS", slice_identifier="RENAMED"
        )
    with pytest.raises(HoldoutContaminationError):
        ref.adjudicate_periodic_incompressible(
            fit,
            dev,
            replace(hold, pressure=hold.pressure + 1),
            candidate_id="ns_gauge_retry",
            dataset_id="NS",
            slice_identifier="GAUGE_RENAMED",
        )


def test_near_resolution_floor_reports_uncertainty_not_exact_identification():
    dev = manufacture_periodic_ns("abc_beltrami", 1, (0.4, 0.6, 0.7), 12, 0.1, 0.001, 1e-10)
    hold = manufacture_periodic_ns("abc_beltrami", 1, (0.4, 0.6, 0.7), 12, 0.2, 0.001, 1e-10)
    fit = discover_periodic_ns(dev)
    receipt = PdeReferee().adjudicate_periodic_incompressible(
        replace(fit, viscosity=1.1e-10), dev, hold
    )
    assert receipt.accepted
    assert receipt.viscosity_consistency_radius is not None
    assert receipt.viscosity_consistency_radius >= 1e-11
    assert "residual consistency" in receipt.reason
