"""Joint indexed-two-event decoder plus circuit-witness physical recovery lift.

Matched seeded conditional two-location samples. Exact per-observation posterior
and exact <=1 recovery gate fault mass; aggregate conditional-two risk is sampled.
"""

import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

from qec64_multifault import IndexedDecoder, replay_circuit
from qec64_witness_recovery import CircuitWitnessLift

D = Path(__file__).parent
P = Fraction(1, 100000)
SEED = 261231
SAMPLES = 2000
ARMS = ("cyclic_combined", "incumbent", "incumbent_interleaved", "incumbent_combined")


def recovery_row(lift, target, residual, improved):
    x, z = lift.lift(target) if improved else lift.base.lift(target)
    sites = [q for q in range(64) if (x | z) >> q & 1]
    w = len(sites)
    good = sum(label == residual for q in sites for label, _, _ in lift.base.single[q])
    return w, int(residual != 0), 3 * w - good


def risk(row, pr):
    w, bad0, bad1 = row
    no = (1 - pr) ** w
    single = pr * (1 - pr) ** (w - 1) / 3 if w else Fraction(0)
    low = bad0 * no + bad1 * single
    tail = 1 - no - 3 * w * single
    return low, low + tail


def evaluate(name, r):
    code, ticks, sigs = replay_circuit(r, name)
    d = IndexedDecoder(sigs, 189)
    lift = CircuitWitnessLift(ticks, code, sigs)
    rng = random.Random(SEED)
    cache = {}
    hist = [Counter(), Counter()]
    improved = tied = errors = 0
    for _ in range(SAMPLES):
        a, b = rng.sample(sigs, 2)
        v = rng.choice(a[2]) ^ rng.choice(b[2])
        obs = v & d.mask
        truth = v >> d.bits
        if obs not in cache:
            cache[obs] = d.choice(obs, P)
        target = cache[obs]
        residual = truth ^ target
        errors += int(bool(residual))
        old, new = (recovery_row(lift, target, residual, flag) for flag in (False, True))
        assert new[0] <= old[0] and new[1] == old[1]
        hist[0][old] += 1
        hist[1][new] += 1
        improved += int(new[0] < old[0])
        tied += int(new[0] == old[0])
    out = []
    for pr in (P, 5 * P, 20 * P):
        arms = []
        for h in hist:
            lo = hi = Fraction(0)
            for row, count in h.items():
                a, b = risk(row, pr)
                lo += count * a
                hi += count * b
            arms.append(
                {
                    "conditional_sample_risk_lower": float(lo / SAMPLES),
                    "conditional_sample_risk_upper": float(hi / SAMPLES),
                }
            )
        out.append({"p_recovery": float(pr), "previous_lift": arms[0], "witness_lift": arms[1]})
    return {
        "samples": SAMPLES,
        "unique_queries": len(cache),
        "decoder_failures_without_recovery_noise": errors,
        "paired_weight_improved": improved,
        "paired_weight_tied": tied,
        "previous_mean_gates": sum(row[0] * count for row, count in hist[0].items()) / SAMPLES,
        "witness_mean_gates": sum(row[0] * count for row, count in hist[1].items()) / SAMPLES,
        "previous_max_gates": max(row[0] for row in hist[0]),
        "witness_max_gates": max(row[0] for row in hist[1]),
        "conditional_recovery_gate_bounds": out,
        "histograms": [
            [
                {"weight": row[0], "bad0": row[1], "bad1": row[2], "samples": count}
                for row, count in sorted(h.items())
            ]
            for h in hist
        ],
    }


def run():
    r = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
    out = {}
    for name in ARMS:
        out[name] = evaluate(name, r)
        a = out[name]
        print(
            name,
            a["decoder_failures_without_recovery_noise"],
            a["previous_mean_gates"],
            a["witness_mean_gates"],
            flush=True,
        )
    return {
        "source_APEDP_head": "4f7598bc1e84c99bb39b6b0a6ef7c35f83f83967",
        "seed": SEED,
        "extraction_p": float(P),
        "samples_per_arm": SAMPLES,
        "arms": out,
        "scope": "Same actual 3-round circuit, indexed exact <=2 MAP per observation and two physical lift policies. Uniform conditional exactly two distinct faults, sampled aggregate; recovery <=1 exact per sample with >=2 recovery tail. No exact unconditional risk, noisy hardware, or timing claim.",
    }


if __name__ == "__main__":
    r = run()
    (D / "qec64-joint-witness.json").write_text(json.dumps(r, indent=2) + "\n")
