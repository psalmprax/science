# OVERMIND-X APEDP precision-aware contrast diagnostic 006

Status: post-hoc diagnostic and paired counterfactual; not confirmatory.

The six selected system/method cases are the same previously examined held-out
systems used in diagnostic 005 (systems 0, 7 and 9; expanded CV and expanded
stability selection). No new held-out family is claimed.

## Question

The current contrast confirmation estimates absolute measurement noise from
the development residuals. The ODE `WindowRows` representation also records a
per-component standard error of derivative estimates (`rate_sd`). This
diagnostic asks whether a rise in that independently estimated uncertainty on
the confirmation trajectories explains false rejections.

## Paired counterfactual

For every call to the existing contrast confirmation:
1. Run the existing contrast test unchanged and retain its result.
2. Clone each fitted candidate while preserving coefficients, basis and
   coefficient covariance inputs.
3. Scale only its stored development residual vector, when needed, so that
   the candidate's estimated absolute noise scale is at least the confirmation
   partition's `rate_sd` for that component.
4. Re-run the same contrast routine on the same recorded candidate pool and
   measurement callback.

The counterfactual result is recorded beside the original. It does not replace
the route result and is not passed back into the route. Confirmation targets
are deterministic values from the benchmark's already-recorded synthetic
trajectories; this is a paired retrospective analysis, not a second physical
measurement.

## Interpretation limits

A higher p-value after uncertainty inflation is not sufficient to adopt the
variant. The diagnostic is selected after observing integration-004 and uses
the same held-out systems. It does not establish type-I error calibration,
false-promotion control, or generalization. A separate preregistered seed
family, with coverage and calibration metrics, is required before any route
change. The production APEDP files and frozen specifications remain untouched.
