"""Independent forward physical residual oracle and recovery budget checks."""

import json
import random
import unittest
from fractions import Fraction
from pathlib import Path

from qec64_joint_witness import risk
from qec64_noise_stress import source_arms
from qec64_noisy_extraction import signatures
from qec64_witness_recovery import CircuitWitnessLift, mask_signatures

D = Path(__file__).parent


def forward_mask(ticks, faults):
    x = z = 0

    def flip(q, b):
        nonlocal x, z
        if b & 1:
            x ^= 1 << q
        if b & 2:
            z ^= 1 << q

    for ti, tick in enumerate(ticks):
        for oi, op in enumerate(tick):
            kind, q, *r = op
            fault = faults.get((ti, oi), 0)
            if kind == "cx":
                t = r[0]
                if x >> q & 1:
                    x ^= 1 << t
                if z >> t & 1:
                    z ^= 1 << q
                flip(q, fault & 3)
                flip(t, fault >> 2)
            elif kind == "idle":
                flip(q, fault)
            elif kind.startswith("prep"):
                x &= ~(1 << q)
                z &= ~(1 << q)
                if fault:
                    flip(q, 2 if kind == "prepx" else 1)
            else:
                x &= ~(1 << q)
                z &= ~(1 << q)
    mask = (1 << 64) - 1
    return (x & mask) | ((z & mask) << 64)


class WitnessTests(unittest.TestCase):
    def test_independent_forward_physical_masks(self):
        for _name, code, ticks in source_arms():
            sigs = signatures(ticks, *code, 3)
            masks = mask_signatures(ticks)
            rng = random.Random(261234)
            for ti, oi, _v in rng.sample(sigs, 80):
                for i, value in enumerate(masks[ti, oi], 1):
                    self.assertEqual(forward_mask(ticks, {(ti, oi): i}), value)
            for _ in range(40):
                a, b = rng.sample(sigs, 2)
                i = rng.randrange(len(a[2]))
                j = rng.randrange(len(b[2]))
                self.assertEqual(
                    forward_mask(ticks, {a[:2]: i + 1, b[:2]: j + 1}),
                    masks[a[:2]][i] ^ masks[b[:2]][j],
                )

    def test_no_correction_weight_regressions(self):
        for _name, code, ticks in source_arms():
            sig = signatures(ticks, *code, 3)
            lift = CircuitWitnessLift(ticks, code, sig)
            rng = random.Random(312)
            for _, _, v in rng.sample(sig, 20):
                for s in v:
                    t = s >> (63 * 3)
                    a, b = lift.base.lift(t)
                    x, z = lift.lift(t)
                    self.assertLessEqual((x | z).bit_count(), (a | b).bit_count())

    def test_bound_receipt(self):
        d = json.loads((D / "qec64-witness-recovery.json").read_text())["arms"]
        prior = json.loads((D / "qec64-recovery-lift.json").read_text())["arms"]
        for n, r in d.items():
            self.assertEqual(
                r["reference_mean_gates"],
                prior[n]["mean_recovery_gates_given_single_extraction_event"],
            )
            self.assertEqual(r["reference_max_gates"], prior[n]["max_recovery_gates"])
            self.assertLessEqual(r["optimized_mean_gates"], r["reference_mean_gates"])
            self.assertLessEqual(r["optimized_max_gates"], r["reference_max_gates"])
        self.assertLess(
            d["cyclic_combined"]["optimized_mean_gates"],
            d["cyclic_combined"]["reference_mean_gates"] / 2,
        )
        for i in range(4):
            self.assertLess(
                d["cyclic_combined"]["bounds"][i]["failure_upper"],
                min(
                    d[k]["bounds"][i]["failure_lower"]
                    for k in ("incumbent", "incumbent_interleaved", "incumbent_combined")
                ),
            )

    def test_joint_sample_physical_gate_cost_and_risk(self):
        d = json.loads((D / "qec64-joint-witness.json").read_text())
        self.assertEqual(d["seed"], 261231)
        self.assertEqual(d["samples_per_arm"], 2000)
        for a in d["arms"].values():
            self.assertEqual(a["paired_weight_improved"] + a["paired_weight_tied"], 2000)
            self.assertLessEqual(a["witness_mean_gates"], a["previous_mean_gates"])
            self.assertEqual(
                sum(r["samples"] * r["bad0"] for r in a["histograms"][0]),
                a["decoder_failures_without_recovery_noise"],
            )
            self.assertEqual(
                sum(r["samples"] * r["bad0"] for r in a["histograms"][1]),
                a["decoder_failures_without_recovery_noise"],
            )
            for h in a["histograms"]:
                self.assertEqual(sum(r["samples"] for r in h), 2000)
            for pr in a["conditional_recovery_gate_bounds"]:
                p = Fraction(str(pr["p_recovery"]))
                for j, k in enumerate(("previous_lift", "witness_lift")):
                    lo = hi = Fraction(0)
                    for r in a["histograms"][j]:
                        l, u = risk((r["weight"], r["bad0"], r["bad1"]), p)
                        lo += r["samples"] * l
                        hi += r["samples"] * u
                    self.assertEqual(float(lo / 2000), pr[k]["conditional_sample_risk_lower"])
                    self.assertEqual(float(hi / 2000), pr[k]["conditional_sample_risk_upper"])
        self.assertLess(
            d["arms"]["cyclic_combined"]["witness_mean_gates"],
            d["arms"]["cyclic_combined"]["previous_mean_gates"] / 2,
        )


if __name__ == "__main__":
    unittest.main()
