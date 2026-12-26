# Elementary repeated noisy CSS extraction

Research-only comparison starting from APEDP
`b26f364fdae2279a83d8b19e87948097464aaeb1`. The real cyclic CSS
code has 63 active coordinates and one fixed spectator; the incumbent is the
64-coordinate unequal Shor family. Both allocate 64 data and 63 dedicated
syndrome ancillas (127 allocated physical qubits); the ancilla count is not
included in the previous 64-data-only budget.

## Circuit and channel

Each round prepares X-check ancillas in |+>, performs ancilla→data CNOTs,
and measures in X; then prepares Z-check ancillas in |0>, performs
data→ancilla CNOTs, and measures in Z. Checks of a given phase commute, so
arbitrary order and disjoint CNOT layers implement the same parity projectors
under ideal operation. Opposite-axis phases are separate except in the parity-zero combined arm, which initializes all ancillas together and measures both axes together. The combined schedule is independently checked to have the identical ideal CNOT Clifford as separated scheduling on all 254 single-site X/Z generators. Direct basis
prep/readout assumed; hardware decompositions may add Hadamards and errors.
All data and prepared phase ancillas (all 127 sites in combined arm) receive one idle location when not busy
during a tick. Unprepared/reset ancillas are inactive. No cross-talk, leakage,
routing, correlated faults, amplitude damping or hardware calibration.
Each active location independently suffers a fault with common probability
p, predeclared 1e-7 and 1e-8. Prep/readout faults are sign flips; CNOT fault
is a uniformly random one of 15 nonidentity two-site Paulis after the gate;
idle is a uniformly random X/Y/Z. This circuit channel is different from the
earlier independent biased data-only noise. p values are small enough to make
a rigorous one-location truncation useful, not asserted to be hardware rates.

Two decoding tasks are distinct. **Observed-only** records just the real
noisy syndrome history; target is the complete final data Pauli coset
(terminal syndrome plus logical characters), i.e. successful recovery returns
to the code and preserves the logical state. **Perfect-terminal** additionally
supplies a separately noiseless final syndrome, with target only logical class
relative to that syndrome. This extra syndrome is not included in the circuit
costs and is not a physical readout; it must not be hidden in observed-only
claims. Logical classes use commutation with fixed X/Z representatives;
rows and witnesses verified rank, commutation, nontriviality.

Backward linear maps enumerate every nonidentity Pauli outcome at every
single location. Independent integer-mask forward propagation verifies
17,928 sampled single outcomes and 560 sampled double faults across fourteen
circuits. Explicit layer lists are regenerated from stored matrices and
hashed in the receipt. The simulator is an exact Pauli propagation through
elementary Clifford check circuits, not a dense 2^127 statevector, and tracks
arbitrary input code states by their ideal syndrome and Pauli frame.

For each observation, aggregate exact integer weights in units of 1/15.
The MAP choice is the maximum class in each nonzero observed history, with
zero observation's zero class selected because no-fault weight dominates
all single-event mass. If L locations and F integer failure units, exact
truncated probability is F/15*p*(1-p)^(L-1). The unknown ≥2-location probability
is exactly 1-(1-p)^L-L*p*(1-p)^(L-1). The MAP failure of the full model is bounded
below by the truncated MAP risk and above by that risk plus the omitted tail
(fix the truncated decoder). All arithmetic prior to receipt decimal rendering
uses exact rational probabilities. Conditional exactly-two-location Monte
Carlo samples use the frozen <=1 decoder, assign logical/coset zero to unseen
observations, and are not an optimized two-fault decoder or an unconditional
failure estimate.

## Results (three rounds, p=1e-8)

| Arm | Support/round | Ticks | Locations | Observed-only failure interval | Perfect-terminal interval |
|---|---:|---:|---:|---:|---:|
| Original cyclic | 882 |174|13971|[2.886130e-5,2.887106e-5]|[0,9.757835e-9]|
| Incumbent ascending |223|75|5193|[6.712984e-6,6.714333e-6]|[5.039738e-7,5.053219e-7]|
| Cyclic min-support greedy |630|114|8997|[1.819769e-5,1.820175e-5]|[0,4.046608e-9]|
| Cyclic min-support balanced + exact edge coloring |630|81|5583|[7.452250e-6,7.453809e-6]|[0,1.558158e-9]|
| Incumbent interleaved X-check targets |223|75|5193|[7.033634e-6,7.034983e-6]|[0,1.348057e-9]|
| Cyclic combined parity-zero 15-layer schedule |630|51|4587|[4.044481e-6,4.045533e-6]|[0,1.051767e-9]|
| Incumbent combined parity-zero 19-layer schedule |223|63|7332|[1.085387e-5,1.085656e-5]|[0,2.687414e-9]|

The original cyclic code has much heavier checks. Exact minimum-support
replacement decreases total support 882→630; balanced basis and bipartite
König edge coloring attain 15 X and 8 Z CNOT layers per round, plus four
prep/readout ticks. Balanced cyclic reduces original circuit locations
13,971→5,583 (60.0%). It rejects all single-location faults in the
perfect-terminal logical decoding task. However, the initially apparent
benefit over the ascending incumbent disappears with a stronger scheduling
control: interleave the data targets of the two neighboring blocks in every
heavy incumbent X-check. It eliminates incumbent first-order logical failure
with no extra ticks or gates. Their rigorous perfect-terminal intervals
overlap; there is no superiority established, and the incumbent has a
smaller omitted tail. With only noisy observations, balanced cyclic's lower
bound is greater than either incumbent upper bound. It is still 7.5% more
locations than the stronger interleaved comparator, and ~5.95% worse at
observed-only full-coset recovery. The new parity-zero combined schedule is the positive candidate: 15 CNOT layers (the maximum check degree is itself 15, so this is a depth lower bound within direct check extraction), and 17 ticks/round including prep/readout for all ancillas. With all idles included, 4,587 locations, fewer than either incumbent separated schedule. Its observed-only interval is strictly below both incumbent separated intervals at both predeclared rates. At p=1e-8 this guarantees at least 39.74% lower failure than ascending incumbent and 42.48% lower than interleaved incumbent. Perfect-terminal single-fault failure remains zero for both cyclic combined and interleaved incumbent; their rigorous full-risk intervals overlap, so a smaller upper bound alone does not establish superiority in that task. The incumbent also receives a matched combined-axis exact-depth-lower-bound 19-layer schedule, with independent ideal Clifford replay: 63 ticks and 7,332 active locations over three rounds. It has zero first-order terminal-task failures; its observed-only risk is worse than both incumbent separated schedules and cyclic combined. Consequently cyclic combined strictly wins against all three tested incumbent schedules on observed-only risk under the stated model, and also uses fewer locations. This is a bounded schedule-dependent finding, not superiority over all possible schedules, other QEC families or hardware.

Across fourteen circuits, 361,536 single Pauli outcomes were enumerated. The
conditional two-fault frozen-decoder test samples 2,000 pairs per task and
circuit; for balanced cyclic 854/2000 terminal-task failures, compared to
473/2000 interleaved incumbent; 1957 and 1900 histories respectively absent
from the <=1 lookup. Combined cyclic has 768/2000 terminal-task failures versus 473/2000 interleaved incumbent and 320/2000 combined incumbent, using the frozen <=1 decoder on mostly unseen histories (1830, 1900, and 1508 respectively). This is diagnostic only. Next steps: actual multi-fault
decoder, repeated memory with a noisy terminal readout, higher realistic
location-dependent rates, and independent circuit simulator/physical device
verification. Hardware threshold, fault-tolerant logical gates and arbitrary
long-run performance remain unverified.

## Reproduction

From the geometry directory with the existing cyclic receipt and both basis
receipts alongside the script:

```bash
python qec64_noisy_extraction.py --cyclic-receipt qec64-cyclic-css.json \
  --optimized-basis cyclic-extraction-basis-greedy.json \
  --balanced-basis cyclic-extraction-basis.json \
  --combined-schedule cyclic-interleave-schedule.json \
  --incumbent-combined-schedule incumbent-interleave-schedule.json \
  --output qec64-noisy-extraction-final.json
python -m unittest -v test_qec64_noisy_extraction
```

Four focused independent tests pass, including schedule completeness and
disjointness, forward two-fault propagation, full single-fault mass and
receipt reproduction, and an exact toy MAP oracle.
