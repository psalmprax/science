# R5: geometry-aware positioning of a fixed 64-data/12-logical CSS code

This experimental track does **not** substitute a new stabilizer code or claim
improvement in the frozen iid benchmark. The existing code's exact check and
logical masks are pinned byte-for-byte in frozen-incumbent.json.

Let C(q) be the packed syndrome and logical character of a physical Z error at
site q. A layout is a permutation π of 64 code coordinates onto an 8×8 lattice.
A conditional burst chooses a region R uniformly and flips each of its 12 sites
independently with probability a/b. For any error subset E ⊂ R, its exact packed
label is XOR_{q∈E} C(π(q)). The integer mass for that outcome is
a^|E| (b-a)^(12-|E|). Aggregate masses by syndrome and logical class, then
subtract the highest logical-class mass at each syndrome. Division by
|regions| b^12 gives the exact Bayes-optimal conditional logical failure.
Multiple regions generating a common physical error are intentionally additive
under this generative model. No error-tail truncation. Independent Gray-code
enumeration and dictionary aggregation check the vectorized sorted reducer.

Permutation is a bijection of physical error masks preserving Hamming weights,
syndrome and logical labels after corresponding wire renaming. Therefore the
full iid independent code-capacity risk and its existing truncation certificates
are preserved mathematically; the conditional correlated channel changes.
No physical extraction or mixture of burst plus iid is claimed.

**Iteration 1:** 64 random placements and 192 two-point swap proposals on
3×4/4×3 regions. Selection risk falls 25.95%, but a fresh notched panel
worsens 1.73%; a cross panel improves 22.14%. Retain negative.

**Iteration 2:** 96 random and 384 two-point swap proposals, minimax risk
across those three development shapes at a/b=1/2. All three new shapes improve
1.34–25.35%. Under out-of-training intensity p=0.1 and 0.25, four of six
improve, two regress (up to 12.22%). Retain negative.

**Iteration 3:** 64 random and 512 swap proposals selected on the first three
shapes and all three intensities p=0.1, 0.25, 0.5. Six newly generated
connected shapes frozen by seed 550113; 18 new shape/intensity arms, 14 improved,
four regressed (worst regression 9.98%). Mean relative improvement 17.81%,
max 49.16%. Design is a channel-specific candidate, **not admitted as a
universal replacement**. All three stages' source and failure receipts are
retained. A real device requires measured correlations and noisy extraction,
including costs of routing the altered layout.

Reproduce with Python and NumPy:
```bash
python burst_layout.py frozen-incumbent.json --output results.json
python robust_layout.py frozen-incumbent.json robust-results.json
python weighted_audit.py frozen-incumbent.json robust-results.json weighted-results.json
python multi_channel_layout.py frozen-incumbent.json robust-results.json multi-results.json
python -m unittest -v
```
