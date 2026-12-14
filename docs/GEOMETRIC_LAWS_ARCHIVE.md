# The geometric law archive: provenance and limits

`benchmarks/geometric_laws.zip` holds one comparison of `GeometricLawProposer` with a polynomial
baseline. **Status: audit-only.** On the owner's decision of 14 December 2026 its results are
**developer-generated evidence pending independent replication** (decision D-53). It changes no
route, threshold or decision, and it is not a validation of `GeometricLawProposer`.

## Where it came from

- It reached `stage` in commit `5243256` (13 December 2026, "Fix experiment evidence and
  confirmation replay, add opt-in geometric discovery lab"). The same commit added the proposer it
  tests, `apedp_dyn/proposers/geometric.py`. The commit is authored under the owner's identity,
  which the owner's other assistant also commits under.
- The comparison script names its designer and runner: "Codex (GPT-6, validation agent)". No other
  party designed, ran or checked it before this note.
- No plan was frozen for it (no `preregistration/DIGEST-*.json` names it), and no independent review
  is on record (no `preregistration/REVIEW-*.md`). The script states its expectation before the data,
  and the manifest says "the independent generator and implementations were fixed before this
  comparison". The repository cannot confirm either: the script, its adapter and its results entered
  the history together, after the run. The file times inside the archive (adapter 12 December
  23:48, script 13 December 00:23, results 04:17, manifest 04:45) were set by the machine that made
  the archive, so they do not establish an order either.

## What it holds

| File | Bytes | sha256 |
| --- | ---: | --- |
| `benchmarks/geometric_laws.zip` (the archive) | 121,652 | `230c5864d256e7a7b31f916f4fae554f71d66496b1d89987f17dc08af293fd5a` |
| `manifest.json` | 2,533 | `f613abae713a3fb3da1781ebc8cef5f27a6964884e75f758d2001e1a139c5636` |
| `comparison.py` | 6,886 | `4fe4d8ae07fbb53f046220ca552bf688ec67b7fa8b472e557c128235a78717b2` |
| `adapter.py` | 1,273 | `488fa3e237199db0fbd4c50dbeaa1ca1d3344075b2fe4961679218bdae10dde3` |
| `comparison.json` | 6,196 | `eb8c9eb4b6d5761d2a96092e690e2e5efdec55c5a4121981d959c3955c3e7e62` |
| `responses.npz` | 148,822 | `fa75733bc759fb88fa9415115b0ccb6bb8e94e13f16443df943dafbffb0a36bb` |

The manifest records the code it ran: `geometric.py` at `f4297d6f…` and `composed.py` at
`eca6edc3…` (the pinned version). The type-only corrections of 14 December changed the bytes of
`geometric.py` but not what it computes: a replay against the corrected tree gives the same
geometric predictions, bit for bit (below).

## What it compares

- Ten laws of four labelled points in 3D, and two null controls (`independent_normal`,
  `independent_edge_length`). One seed (88629472317), 128 training and 512 test configurations.
  Five laws have noisy training targets.
- The test configurations are drawn at 1.5 to 2.4 times the scale of the training ones (0.8 to
  1.35) and shifted further, so the test measures extrapolation in scale.
- Method: `GeometricLawProposer(oriented=True)` on the coordinates, at most three terms of its
  feature library. Baseline: `PolynomialLibraryProposer(degree=3)` on the six pairwise distances,
  84 terms fitted to 128 points.
- Metric: root mean square error divided by the population standard deviation of the fresh
  targets (NRMSE). Below 0.01 is a near-exact recovery; above 1 is worse than predicting the mean.

| Law | Noisy training | Geometric NRMSE | Polynomial NRMSE | Form in the proposer's feature library |
| --- | --- | ---: | ---: | --- |
| `squared_chord` | no | 0 | 2.2e-16 | one entry (squared distance) |
| `edge_length` | yes | 0.00084 | 0.00084 | one entry (distance) |
| `face_area` | no | 2.3e-16 | 0.158 | one entry (triangle area) |
| `cosine_at_vertex` | yes | 0.00050 | 4.96 | one entry (cosine) |
| `signed_volume` | no | 1.4e-16 | 6.78 | one entry (signed volume) |
| `squared_median` | yes | 0.173 | 0.0031 | six entries: beyond the three-term limit |
| `signed_height` | yes | 0.00038 | 18.06 | one entry (signed plane distance) |
| `dihedral_cosine` | no | 2.4e-16 | 8.83 | one entry (dihedral cosine) |
| `length_mismatch_energy` | no | 0.769 | 1.2e-14 | three entries (two squared distances, a product): within the limit |
| `potential_difference` | yes | 0.00083 | 6.46 | difference of two entries (inverse distances) |
| `independent_normal` (null) | no | abstained | 75.7 | none |
| `independent_edge_length` (null) | no | abstained | 26.7 | none |

As recorded, the geometric method is lower on 8 laws and the baseline on 2, with no ties. The
geometric method abstains on both nulls and the baseline predicts both. The manifest gives median
NRMSE 0.00044 for the geometric method and 2.56 for the baseline.

## Limits for independent validation

1. **The same developer built the method and the test.** See above.
2. **The laws are mostly in the method's vocabulary.** Eight of the ten laws are one entry of the
   proposer's feature library or the difference of two, and it recovers all eight (NRMSE at most
   0.001). Of the other two, `length_mismatch_energy` is a three-entry combination within its term
   limit, which it misses (0.77); `squared_median` needs six entries (0.17). The archive shows that
   the proposer fits laws written in its own vocabulary. It is not evidence that it recovers laws
   outside that vocabulary.
3. **The baseline is weak in ways that favour the method.** Distances carry no orientation, so the
   baseline cannot represent the two signed laws (`signed_volume`, `signed_height`) at all. It is an
   unregularised 84-term polynomial tested at a larger scale than it was fitted on, where
   polynomials extrapolate poorly; its NRMSE is above 1 on five laws. No strong baseline (PySR, or
   the route in force) was run.
4. **Ties count only on exact equality.** Two of the eight geometric wins differ by less than 4e-16:
   `squared_chord` (0 against 2.2e-16) and `edge_length` (0.000837100305845065 against
   0.000837100305845429). Read at floating-point precision, the method is clearly lower on six laws,
   the baseline on two, and two are equal.
5. **The nulls are not paired.** The baseline cannot abstain, so the null rows show the method
   abstaining; they do not compare the two.
6. **It is small.** One seed, ten synthetic laws and one family of configurations, with no
   intervals.

## Replay of 14 December 2026

Claude Opus 5.5 replayed the archive with the manifest's command, against `stage` at `1fc7630` and
against the corrected tree. The geometric predictions are bit-identical to the archived ones, and the
summary and every paired result are unchanged. The baseline's predictions differ by at most 1.4e-11
(at most 8e-13 relative in any per-law number) at NumPy 2.5.3, SciPy 1.18.1 and scikit-learn 1.9.1.
Every per-law NRMSE and the manifest's medians were recomputed from `responses.npz` and agree with
the recorded values. A replay with the developer's own code checks reproducibility. It is not an
independent replication.

## What independent replication would need

- A party other than the developer writes the laws and the generator without reading the proposer's
  feature library, and freezes them in a plan with a review on record (AGENTS.md 1.6) before any run.
- Laws outside the library's vocabulary as well as inside it, several seeds and families of
  configurations, and a strong baseline beside the polynomial one.

No replication is planned in this change. The owner's instruction of 14 December holds new research
until the consolidated baseline is verified.

## How to change this note

If the archive's bytes change, `tests/test_benchmark_archive_provenance.py` fails until this note
names the new sha256 and says what changed. To treat the archive as validation evidence, an
independent replication must be on record and the owner must agree.
