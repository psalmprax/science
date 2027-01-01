# Scoped mathematical PDE and invariant transfer (2027-01-01)

## Provenance and boundaries

Source investigation used the original OpenAI research repository commit
`a2bbc6fd79ca59f967fa6599169d1e688ca75185`, family 388 (five December
28 2026 Navier–Stokes manuscripts, 1,701 PDF pages). The first paper uses
prescribed retraced potential flow with exterior forcing, the second prescribed
local harmonic histories in forced Euler, and the third a modified periodic
viscous chamber and truncated kernel with primitive-norm (not pointwise)
perturbation control. The fourth claims stable first singularities for true
unforced Navier–Stokes on R³, the fifth claims returning profiles and
viscosity/amplitude-dependent outcomes. These distinct scopes must not be
substituted for each other. The source's Lean family documentation and theorem
wrappers were examined, not independently kernel-replayed. We make **no claim**
to have proved or independently validated general 3D Navier–Stokes blowup.

A small independent mathematical pilot addressed smooth periodic Taylor–Green
and ABC Beltrami fields. The APEDP transfer is a manufactured-control admission
path, not a general PDE solver, physical design or evidence of any singularity.

## API and admission contract

```python
from apedp_dyn.pde import (
    manufacture_periodic_ns, discover_periodic_ns, PdeReferee,
)
dev = manufacture_periodic_ns("abc_beltrami", 1, (0.56, 0.41, 0.27),
                              18, 0.051, 0.00017, 0.143)
hold = manufacture_periodic_ns("taylor_green", 2, (0.93, 0., 0.),
                               24, 0.37, 0.00017, 0.143)
candidate = discover_periodic_ns(dev)
receipt = PdeReferee().adjudicate_periodic_incompressible(candidate, dev, hold)
```

This specialized route does not change scalar `discover_pde` or its existing R²
thresholds. It accepts known analytic zero-forcing families with real float64
velocity and pressure at five equally spaced times on a 2π-periodic 3D grid,
limited to 12–64 points per axis and wavenumber ≤ n/6. Metadata defines an
independent manufactured oracle. ν is fitted from the sampled **development**
velocity derivatives, Laplacian, advection and pressure; reference metadata is
used for verification/resolution, not substituted in the regression. Fixed
unit advection and pressure normalization are part of the scope. It is not an
unrestricted equation search. The factory exposes the known ν because these
are manufactured controls; no blind external measured-data claim is made.

The holdout verifies symbolic analytic identities at unit wave then applies
independent sampled FFT spatial derivatives and a five-point temporal stencil.
Checks jointly evaluate observed-field agreement, divergence, pressure Poisson,
full momentum and energy balance. Pressure is gauge-invariant under spatially
constant shifts at each time. Numerical envelopes are based on the analytic
fifth-derivative truncation (absolute Taylor remainder ≤ M5 h⁴/18) plus a
conservative engineering float64 roundoff allowance scaled by grid and
cancellation. They are **not rigorous interval estimates** and are not borrowed
canonical statistical thresholds. Time-step resolution and two-sided
uncertainty separation reject low-signal and pressure-degenerate examples.

The candidate is frozen, and actual development velocity fingerprints are
matched by `PdeReferee`. Duplicate sample digests and overlapping analytic
control times across resolutions are refused; this does not prove external
acquisition independence. The optional existing `FullLineageExperimentLedger`
uses held-out velocity fingerprint, so a failed candidate cannot revive
identical velocity by renaming it or altering the pressure gauge. The returned
status is finite manufactured residual consistency; its viscosity consistency
radius `(momentum residual + numerical envelope)/max|Δu|` makes clear that
near the resolution floor two distinct ν values may be indistinguishable.
It is not a formal uncertainty interval nor proof of unique PDE identification.

## Actual validation

- Four fresh held-out Taylor–Green cases after ABC-family development; four
  distinct positive viscosities, resolutions/waves/times and amplitudes. All
  four passed. Maximum fitted coefficient discrepancy 1.713e−13; max holdout
  divergence 6.662e−15, pressure Poisson 2.221e−14, momentum 1.455e−12,
  energy 3.350e−13; max reported consistency radius 4.186e−11 in these cases.
- Both independent symbolic identities pass. Pressure-sign mutations keep the
  energy score below its allowance but violate full momentum and Poisson.
  Wrong viscosity, divergence, unresolved tiny/zero fields, pressure-degenerate
  mode, nonfinite/bool metadata, invalid hash syntax, training/holdout overlap,
  and renamed failed holdout are refused. Pressure gauge invariance passed.
- 13 new periodic PDE tests + three abstract numerical invariant controls +
  20 existing PDE/ODE safeguard regressions: **36 passed** on Python 3.12.
  Focused mypy for three changed PDE modules: zero issues.

## Abstract numerical invariant transfer (family 391)

Separate safe oscillator/cutoff controls reproduce the source audit's lesson:
exact rational kick–drift–kick multiplication gives a symplectic matrix,
reverse identity and modified quadratic invariant. Omitting the last kick
remains symplectic but fails the specified map and invariant; forward Euler
fails symplecticity. A normalized finite distribution 3/4 δ₀ + 1/4 δₙ shows
fixed-window-first mass 3/4 versus expanding-window-first mass 1. This is a
finite probability counterexample, not a quantum or gravitational assertion.
The incumbent generic ODE `simulate(..., backend="scipy")` LSODA path is
independently checked against exact harmonic sine/cosine trajectory and energy
with tight requested tolerance; no replacement or new solver is promoted.

The separate source-audit oscillator benchmark at t=100 found Verlet phase
error about .0422246 at h=.1 (1000 steps), RK4 about 8.3325e−5 with four
RHS evaluations per step, and DOP853 1.6623e−6 at equal atol/rtol 1e−7
(120 accepted steps, 1802 RHS evaluations including dense output). DOP853's
higher adaptive order and RK4's fourth-order global accuracy explain their
lower trajectory error on this smooth finite horizon, while Verlet is
second-order and can preserve a modified energy despite phase drift.
Exact symplectic/energy structure is not interchangeable with trajectory
accuracy. Solver costs and acceptance criteria differ, so this is not an
equal-cost runtime or general superiority claim. No automatic changes to
incumbent integrator policy or frozen research evidence.
