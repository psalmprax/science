"""Research-only indexed two-fault decoding followed by actual noisy Pauli recovery.

Exact zero/single-extraction contributions and conditional recovery probabilities
through one gate fault; held-out two-extraction-event statistics are sampled.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_multifault import IndexedDecoder, replay_circuit, tails
from qec64_noisy_extraction import commutation, forward
from qec64_recovery_lift import PauliLift

D = Path(__file__).parent
SOURCE = "4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967"
ARMS = ("cyclic_combined", "incumbent", "incumbent_interleaved", "incumbent_combined")
P = (Fraction(1, 10**8), Fraction(1, 10**7), Fraction(1, 10**5))
RATIOS = (0, 1, 5, 20)
SEED = 261231
N_SAMPLES = 2000
ROUNDS = 3
BITS = 63 * ROUNDS
SYNDROME_MASK = (1 << 63) - 1
METRICS = ("full_coset_failure", "logical_character_mismatch", "syndrome_clear_logical_failure")
# Each histogram row: mass, then failures per metric at zero and one recovery fault.
WIDTH = 1 + 2 * len(METRICS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def classify(label):
    require(type(label) is int and 0 <= label < 1 << 65, "invalid full coset label")
    logical = bool(label >> 63)
    return (label != 0, logical, logical and (label & SYNDROME_MASK) == 0)


class PhysicalRecovery:
    """Fixed deterministic physical Pauli representative of decoded full-coset label."""

    def __init__(self, code):
        self.code = code
        self.lifter = PauliLift(code)
        self.masks = {}
        self.outcome_cache = {}

    def mask(self, target):
        if target not in self.masks:
            x, z = self.lifter.lift(target)
            require(
                type(x) is int and type(z) is int and 0 <= x < 1 << 64 and 0 <= z < 1 << 64,
                "invalid physical recovery mask",
            )
            # Independent direct binary pairing against all checks and witnesses.
            sx, sz, lx, lz = self.code
            label = sum(((z & a).bit_count() & 1) << i for i, a in enumerate(sx))
            label |= sum(((x & a).bit_count() & 1) << (len(sx) + i) for i, a in enumerate(sz))
            label |= ((x & lz).bit_count() & 1) << 63
            label |= ((z & lx).bit_count() & 1) << 64
            require(label == target, "physical recovery does not lift target")
            require(target != 0 or (x, z) == (0, 0), "nontrivial zero-history correction")
            sites = tuple(q for q in range(64) if ((x | z) >> q) & 1)
            faults = tuple(
                commutation(1 << q, 0, *self.code)
                if p == 1
                else commutation(0, 1 << q, *self.code)
                if p == 2
                else commutation(1 << q, 1 << q, *self.code)
                for q in sites
                for p in (1, 2, 3)
            )
            self.masks[target] = (x, z, sites, faults)
        return self.masks[target]

    def outcomes(self, target, truth):
        key = target, truth
        if key not in self.outcome_cache:
            _x, _z, sites, faults = self.mask(target)
            residue = target ^ truth
            fail0 = classify(residue)
            fail1 = [0] * len(METRICS)
            for fault in faults:
                for i, failed in enumerate(classify(residue ^ fault)):
                    fail1[i] += failed
            self.outcome_cache[key] = (len(sites), [1, *list(map(int, fail0)), *fail1])
        return self.outcome_cache[key]


def histogram():
    return defaultdict(lambda: [0] * WIDTH)


def accumulate(hist, physical, target, truth, mass=1):
    w, counts = physical.outcomes(target, truth)
    for i, c in enumerate(counts):
        hist[w][i] += mass * c


def total(hist):
    return sum(row[0] for row in hist.values())


def exact_gate_mass(hist, pr):
    """Conditional masses with zero or one output stochastic Pauli recovery fault."""
    require(0 <= pr < 1, "recovery probability outside [0,1)")
    lower = [Fraction() for _ in METRICS]
    covered = Fraction()
    for w, row in hist.items():
        r0 = (1 - pr) ** w
        r1 = pr * (1 - pr) ** (w - 1) / 3 if w else Fraction()
        covered += row[0] * (r0 + 3 * w * r1)
        for i in range(len(METRICS)):
            require(
                0 <= row[1 + i] <= row[0] and 0 <= row[1 + len(METRICS) + i] <= 3 * w * row[0],
                "invalid recovery histogram",
            )
            lower[i] += row[1 + i] * r0 + row[1 + len(METRICS) + i] * r1
    omitted = total(hist) - covered
    require(omitted >= 0, "negative recovery tail")
    return lower, omitted


def gate_stats(hist):
    n = total(hist)
    return {
        "gates_histogram": {str(w): v[0] for w, v in sorted(hist.items())},
        "mean": sum(w * v[0] for w, v in hist.items()) / n,
        "max": max(hist),
        "zero_action_fraction": hist.get(0, [0])[0] / n,
        "ideal_full_coset_failures": sum(v[1] for v in hist.values()),
        "ideal_logical_character_mismatch": sum(v[2] for v in hist.values()),
        "ideal_syndrome_clear_logical_failure": sum(v[3] for v in hist.values()),
    }


def evidence_hashes():
    names = (
        "qec64-noisy-extraction-final.json",
        "qec64-noisy-benchmark-v1.json",
        "qec64_multifault.py",
        "qec64_recovery_lift.py",
        "qec64_noisy_extraction.py",
        "qec64-multifault.json",
        "qec64-recovery-lift.json",
    )
    return {name: hashlib.sha256((D / name).read_bytes()).hexdigest() for name in names}


def verify_code_sources(name, receipt, code, sigs):
    row = next(r for r in receipt["results"] if r["name"] == name and r["rounds"] == ROUNDS)
    require(len(sigs) == row["locations"], "location mismatch")
    require(
        (row["allocated_data"], row["dedicated_ancillas"], row["peak_allocated_qubits"])
        == (64, 63, 127),
        "resource mismatch",
    )
    return row


def paired_samples(sigs, ticks, code, n):
    rng = random.Random(SEED)
    values = []
    for i in range(n):
        a, b = rng.sample(sigs, 2)
        j = rng.randrange(len(a[2]))
        k = rng.randrange(len(b[2]))
        value = a[2][j] ^ b[2][k]
        if i < 128:
            require(
                forward(ticks, *code, ROUNDS, {a[:2]: j + 1, b[:2]: k + 1}) == value,
                "independent held-out physical propagation mismatch",
            )
        values.append(value)
    return values


def one_history_choices(d):
    """Exact 0/1 support decisions; conservative bound skips only unique unchanged winners."""
    zero_count = sum(d.single.get(0, {}).values())
    squares = sum(sum(cs.values()) ** 2 for obs, cs in d.single.items() if obs)
    proven = 0
    changed = [0] * len(P)
    for obs, cs in d.single.items():
        old = d.one_choice(obs)
        mass = sum(cs.values())
        if obs == 0:
            require(all((1 - p) ** d.L > Fraction(1, 2) for p in P), "zero winner not provable")
            choices = [0] * len(P)
        else:
            margin = cs[old] - max([0] + [v for k, v in cs.items() if k != old])
            bound = 2 * zero_count * mass + squares
            if all(
                30 * p.numerator * (p.denominator - p.numerator) * margin > p.numerator**2 * bound
                for p in P
            ):
                choices = [old] * len(P)
                proven += 1
            else:
                pair = d.double(obs)
                choices = [d.choice(obs, p, pair) for p in P]
        for i, w in enumerate(choices):
            changed[i] += w != old
        yield obs, cs, old, choices
    # Return counts through generator completion via separate audit accumulation at caller.


def summarize(hist1, hist2, L, p, pr):
    n2 = total(hist2)
    require(total(hist1) == 15 * L and n2 > 0, "incorrect conditional mass")
    p0, p1, p2, tail3 = tails(L, p)
    low1, omit1 = exact_gate_mass(hist1, pr)
    low2, omit2 = exact_gate_mass(hist2, pr)
    # Zero extraction history decodes to identity; it has no recovery gates and zero risk.
    one_scale = p1 / (15 * L)
    two_scale = p2 / n2
    exact_tail_recovery_one = one_scale * omit1
    # Simultaneous 95% across 4 arms ×3 rates ×4 ratios ×2 decoder policies ×3 metrics
    # ×2 one-sided inequalities, using union bound on bounded conditional sample means.
    family_size = 4 * 3 * 4 * 2 * 3
    epsilon = math.sqrt(math.log(2 * family_size / 0.05) / (2 * n2))
    report = {}
    for i, metric in enumerate(METRICS):
        known = one_scale * low1[i]
        # Rigorous all-event bounds for this *fixed* protocol, ignoring all >=2 extraction events.
        rigorous_upper = known + exact_tail_recovery_one + p2 + tail3
        # Held-out estimates of probability within conditional exactly-two extraction events;
        # recovery-tail interval is rigorous per sample, Hoeffding adds sampling uncertainty.
        c_lo = low2[i] / n2
        c_hi = (low2[i] + omit2) / n2
        conf_lo = max(0.0, float(c_lo) - epsilon)
        conf_hi = min(1.0, float(c_hi) + epsilon)
        report[metric] = {
            "exact_zero_one_extraction_recovery_le1_failure_lower": float(known),
            "rigorous_fixed_protocol_full_risk_bounds": [float(known), float(rigorous_upper)],
            "sample_conditional_two_extraction_recovery_le1_lower": float(c_lo),
            "sample_conditional_two_extraction_upper_with_recovery_tail": float(c_hi),
            "simultaneous_95_conditional_two_risk_bounds": [conf_lo, conf_hi],
            "simultaneous_95_full_risk_bounds_with_exact_high_order_tail": [
                max(float(known), float(known) + float(p2) * conf_lo),
                min(
                    float(rigorous_upper),
                    float(known + exact_tail_recovery_one + tail3) + float(p2) * conf_hi,
                ),
            ],
            "sample_conditional_two_truncated_risk_contribution": float(two_scale * low2[i]),
        }
    return {
        "p_extraction": float(p),
        "p_recovery_gate": float(pr),
        "exact_extraction_zero": float(p0),
        "exact_extraction_one": float(p1),
        "exact_extraction_two": float(p2),
        "exact_extraction_ge3": float(tail3),
        "exact_omitted_recovery_ge2_given_one_extraction_mass": float(exact_tail_recovery_one),
        "sample_conditional_two_recovery_ge2_tail": float(omit2 / n2),
        "simultaneous_95_hoeffding_epsilon": epsilon,
        "metrics": report,
    }


def evaluate(name, receipt, n):
    code, ticks, sigs = replay_circuit(receipt, name)
    row = verify_code_sources(name, receipt, code, sigs)
    decoder = IndexedDecoder(sigs, BITS)
    physical = PhysicalRecovery(code)
    require(physical.mask(0)[:2] == (0, 0), "zero action")
    one_old = histogram()
    one_new = [histogram() for _ in P]
    changed = [0] * len(P)
    for obs, truth, old, new in one_history_choices(decoder):
        for i, target in enumerate(new):
            changed[i] += target != old
        for t, mass in truth.items():
            accumulate(one_old, physical, old, t, mass)
            for h, target in zip(one_new, new, strict=True):
                accumulate(h, physical, target, t, mass)
    expected = row["observed_only"]["failure_intervals"][0]["single_fault_failure_units"]
    require(
        gate_stats(one_old)["ideal_full_coset_failures"] == expected,
        "old exact single failure mismatch",
    )
    require(
        all(gate_stats(h)["ideal_full_coset_failures"] == expected for h in one_new),
        "indexed decoder altered exact single-fault failure mass",
    )
    values = paired_samples(sigs, ticks, code, n)
    groups = defaultdict(Counter)
    for value in values:
        groups[value & decoder.mask][value >> BITS] += 1
    two_old = histogram()
    two_new = [histogram() for _ in P]
    fixed = [0] * len(P)
    regressed = [0] * len(P)
    for obs, truth in groups.items():
        pair = decoder.double(obs)
        require(
            all(pair.get(t, 0) > 0 for t in truth),
            "sampled actual pair lacks exact posterior support",
        )
        old = decoder.one_choice(obs)
        choices = [decoder.choice(obs, p, pair) for p in P]
        for t, mass in truth.items():
            accumulate(two_old, physical, old, t, mass)
            for i, (h, target) in enumerate(zip(two_new, choices, strict=True)):
                accumulate(h, physical, target, t, mass)
                fixed[i] += mass * (target == t and old != t)
                regressed[i] += mass * (target != t and old == t)
    require(
        total(two_old) == n and all(total(h) == n for h in two_new), "incomplete held-out histogram"
    )
    masks_digest = hashlib.sha256()
    for target, (x, z, _sites, _) in sorted(physical.masks.items()):
        masks_digest.update(target.to_bytes(9, "big"))
        masks_digest.update(x.to_bytes(8, "big"))
        masks_digest.update(z.to_bytes(8, "big"))
    result = {
        "name": name,
        "locations": len(sigs),
        "fault_outcomes": decoder.outcomes,
        "independently_verified_distinct_physical_masks": len(physical.masks),
        "physical_mask_digest_target9_x8_z8_big_endian": masks_digest.hexdigest(),
        "no_fault_recovery_mask": ["0", "0"],
        "fresh_conditional_sample_count": n,
        "forward_checks": min(128, n),
        "distinct_pair_observations": len(groups),
        "single_decisions_changed": changed,
        "one_fault_units": expected,
        "results": [],
    }
    for i, p in enumerate(P):
        result["results"].append(
            {
                "p": float(p),
                "one_fault_old": gate_stats(one_old),
                "one_fault_indexed": gate_stats(one_new[i]),
                "conditional_two_old": gate_stats(two_old),
                "conditional_two_indexed": gate_stats(two_new[i]),
                "conditional_two_ideal_fixed": fixed[i],
                "conditional_two_ideal_regressed": regressed[i],
                "old_recovery_risk": [
                    summarize(one_old, two_old, len(sigs), p, r * p) for r in RATIOS
                ],
                "indexed_recovery_risk": [
                    summarize(one_new[i], two_new[i], len(sigs), p, r * p) for r in RATIOS
                ],
            }
        )
    return result


def recovery_examples(receipt, n=8):
    """Concrete physical output commands for deterministic held-out pair histories."""
    result = {}
    for name in ARMS:
        code, ticks, sigs = replay_circuit(receipt, name)
        decoder = IndexedDecoder(sigs, BITS)
        physical = PhysicalRecovery(code)
        values = paired_samples(sigs, ticks, code, n)
        rows = []
        for i, value in enumerate(values):
            obs, truth = value & decoder.mask, value >> BITS
            target = decoder.choice(obs, P[-1])
            x, z, sites, _ = physical.mask(target)
            gates = [
                {
                    "site": q,
                    "gate": "Y" if (x >> q & 1) and (z >> q & 1) else "X" if x >> q & 1 else "Z",
                }
                for q in sites
            ]
            rows.append(
                {
                    "sample": i,
                    "obs": str(obs),
                    "true_coset": str(truth),
                    "chosen_coset": str(target),
                    "x_mask": str(x),
                    "z_mask": str(z),
                    "physical_pauli_gates": gates,
                    "residual_coset_before_gate_noise": str(truth ^ target),
                }
            )
        result[name] = rows
    return result


def run(output, n=N_SAMPLES):
    require(n > 0, "positive sample count required")
    receipt = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
    out = {
        "source_head": SOURCE,
        "source_sha256": evidence_hashes(),
        "rounds": ROUNDS,
        "allocated_data": 64,
        "dedicated_syndrome_ancillas": 63,
        "logical_qubits": 1,
        "seed": SEED,
        "samples_per_arm": n,
        "rates": [str(p) for p in P],
        "recovery_ratios": list(RATIOS),
        "scope": "Actual physical Pauli lifts (one 1q X/Y/Z gate per nonzero site), independent uniform XYZ recovery-gate output error. Exact 0/1 extraction mass and 0/1 conditional recovery gate outcomes, exact indexed <=2 per-observation posterior, sampled aggregate exactly-two extraction; omitted tails separate. No real hardware claim, no actual recovery timing/idle/routing cost or higher-order decoder.",
        "results": [],
    }
    for name in ARMS:
        r = evaluate(name, receipt, n)
        out["results"].append(r)
        output.write_text(json.dumps(out, indent=2) + "\n")
        print(
            name,
            r["one_fault_units"],
            r["results"][0]["conditional_two_old"]["ideal_full_coset_failures"],
            r["results"][0]["conditional_two_indexed"]["ideal_full_coset_failures"],
            flush=True,
        )
    out["example_physical_recoveries"] = recovery_examples(receipt, min(8, n))
    output.write_text(json.dumps(out, indent=2) + "\n")
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=D / "qec64-joint-recovery.json")
    parser.add_argument("--samples", type=int, default=N_SAMPLES)
    args = parser.parse_args()
    require(__debug__, "source decoder checks require Python asserts enabled")
    run(args.out, args.samples)
