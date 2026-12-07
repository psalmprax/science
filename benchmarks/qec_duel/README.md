# QEC proposer-method duel — first milestone

This experiment compares two proposer methods on the same small CSS-code
construction family and the same site-dependent noise profiles. The APEDP
side is a narrow APEDP-native template/random-placement baseline; it is **not**
a full-system evaluation of APEDP. The independent side is a standalone
constructive search package. Results must not be generalised to overall
architecture superiority.

- **APEDP arm:** APEDP's existing CSS representation plus seeded random
  placement search over two asymmetric repetition-product orientations.
- **Constructive Universe arm:** a separately installable package with no
  APEDP imports. It constructs the same code worlds and uses row/column
  majority-fault witnesses to guide a beam search over code-to-site mappings.
- **Referee:** evaluator.py independently reconstructs the CSS conditions,
  computes k and both distances, and re-enumerates all X/Z errors for exact
  maximum-likelihood code-capacity failure rates.

## Scientific scope

The task uses 15 physical qubits, one logical qubit, and two code
orientations: 3 x 5 and 5 x 3. The physical noise profile assigns a different
X and Z error probability to each site. Syndrome information is perfect.
This is a code-capacity experiment only: no noisy syndrome extraction,
faulty gates, measurement errors, idle noise, leakage, temporal correlations,
or hardware routing are modeled.

The two product-code orientations are established asymmetric repetition
products. A lower logical failure rate from a particular site assignment is
a better noise-tailored realization, not a discovery of a new abstract code
family. Novelty requires a separate prior-art search.

## Reproduction

Install the independent arm with:

    python -m pip install -e constructive_qec

Then run:

    python scripts/run_qec_duel.py --profile development
    python scripts/run_qec_duel.py --profile heldout

Every candidate selected on each development profile is rescored against
every held-out profile (a full candidate-by-holdout cross-product). Neither
search engine sees held-out profiles. Equal exact-ML score calls are the
primary budget; proxy calls and wall time are reported separately, so this is
not an equal-total-compute comparison. The task manifest,
candidate budget, profile seeds and generation procedure are pinned in
task_v1.json.

The initial benchmark is an exploratory development corpus, not an
externally sealed competition. It compares proposer methods within a fixed
repetition-product CSS family; it does not establish that the independent
architecture is better than APEDP as a whole, nor does it establish a new
abstract code family. Its purpose is to verify the two build paths,
their shared task contract and the independent scoring path before expanding
to circuit-level QEC.


## Budget parity and outcome-neutral CI

The independent constructive proposer consumes the exact candidate-score budget recorded in `task_v1.json`. Its pair-swap frontier may become locally exhausted; deterministic, seed-recorded random restarts then generate additional unseen layouts. The runner reports proxy evaluations and random-restart proposals separately from exact ML evaluations.

CI tests budget compliance, deterministic replay, independent CSS validity and evaluator agreement. It intentionally does **not** require the challenger to beat the APEDP proposer on a fixed profile: relative performance is an experimental outcome, not a unit-test precondition.
