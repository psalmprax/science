"""Independent small probability and actual physical-mask controls."""

from __future__ import annotations

import itertools
import json
import random
import unittest
from fractions import Fraction

from qec64_joint_recovery import (
    METRICS,
    D,
    P,
    PhysicalRecovery,
    accumulate,
    classify,
    exact_gate_mass,
    gate_stats,
    histogram,
    one_history_choices,
    summarize,
)
from qec64_multifault import IndexedDecoder, replay_circuit
from qec64_noisy_extraction import commutation


class JointRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
        cls.code, _, _ = replay_circuit(cls.receipt, "cyclic_combined")

    def test_physical_actual_masks_and_faults(self):
        recovery = PhysicalRecovery(self.code)
        self.assertEqual(recovery.mask(0)[:2], (0, 0))
        rng = random.Random(67)
        for _ in range(32):
            x, z = rng.getrandbits(64), rng.getrandbits(64)
            target = commutation(x, z, *self.code)
            u, v, sites, faults = recovery.mask(target)
            self.assertEqual(commutation(x ^ u, z ^ v, *self.code), 0)
            self.assertEqual(len(faults), 3 * (u | v).bit_count())
            for q in sites:
                for a, b in ((1 << q, 0), (0, 1 << q), (1 << q, 1 << q)):
                    self.assertIn(commutation(x ^ u ^ a, z ^ v ^ b, *self.code), faults)
        with self.assertRaises(ValueError):
            recovery.mask(1 << 65)

    def test_exact_gate_probability_against_explicit_enumeration(self):
        recovery = PhysicalRecovery(self.code)
        x, z = 1 << 0, 1 << 1
        target = commutation(x, z, *self.code)
        _u, _v, sites, _ = recovery.mask(target)
        self.assertLessEqual(len(sites), 2)
        truths = [target, 0, target ^ commutation(0, 1 << 2, *self.code)]
        h = histogram()
        for truth in truths:
            accumulate(h, recovery, target, truth)
        p = Fraction(1, 7)
        low, tail = exact_gate_mass(h, p)
        brute = [Fraction() for _ in METRICS]
        covered = Fraction()
        for truth in truths:
            for states in itertools.product(range(4), repeat=len(sites)):
                if sum(bool(a) for a in states) > 1:
                    continue
                prob = Fraction(1)
                fx = fz = 0
                for q, a in zip(sites, states, strict=True):
                    prob *= p / 3 if a else 1 - p
                    fx ^= (a & 1) << q
                    fz ^= ((a >> 1) & 1) << q
                residual = target ^ truth ^ commutation(fx, fz, *self.code)
                covered += prob
                for i, bad in enumerate(classify(residual)):
                    brute[i] += bad * prob
        self.assertEqual(low, brute)
        self.assertEqual(tail, len(truths) - covered)
        self.assertEqual(gate_stats(h)["ideal_full_coset_failures"], 2)

    def test_single_history_acceleration_matches_exact_index(self):
        rng = random.Random(11)
        for _ in range(20):
            sigs = [
                (i, 0, [rng.randrange(128) for _ in range(rng.choice((1, 3, 15)))])
                for i in range(7)
            ]
            d = IndexedDecoder(sigs, 3)
            for obs, _, old, choices in one_history_choices(d):
                self.assertEqual(old, d.one_choice(obs))
                self.assertEqual(choices, [d.choice(obs, p) for p in P])

    def test_tail_and_conditional_zero_gate_oracle(self):
        # L=2 and 30 one-fault units, no physical gates, all correct.
        h1 = {0: [30, 0, 0, 0, 0, 0, 0]}
        # A sampled pair has a logical-only residue and no gate.
        h2 = {0: [1, 1, 1, 1, 0, 0, 0]}
        p = Fraction(1, 100)
        pr = Fraction(1, 50)
        r = summarize(h1, h2, 2, p, pr)
        self.assertEqual(r["exact_omitted_recovery_ge2_given_one_extraction_mass"], 0)
        self.assertEqual(r["sample_conditional_two_recovery_ge2_tail"], 0)
        for metric in METRICS:
            o = r["metrics"][metric]
            self.assertEqual(o["rigorous_fixed_protocol_full_risk_bounds"], [0.0, float(p * p)])
            self.assertEqual(o["sample_conditional_two_extraction_recovery_le1_lower"], 1.0)

    def test_receipt_existing_zero_one_preserved(self):
        path = D / "qec64-joint-recovery.json"
        if not path.exists():
            self.skipTest("full receipt not generated yet")
        r = json.loads(path.read_text())
        self.assertEqual(len(r["results"]), 4)
        self.assertEqual(r["seed"], 261231)
        for arm in r["results"]:
            self.assertEqual(arm["no_fault_recovery_mask"], ["0", "0"])
            for p in arm["results"]:
                self.assertEqual(
                    p["one_fault_old"]["ideal_full_coset_failures"], arm["one_fault_units"]
                )
                self.assertEqual(
                    p["one_fault_indexed"]["ideal_full_coset_failures"], arm["one_fault_units"]
                )
                for key in ("old_recovery_risk", "indexed_recovery_risk"):
                    for q in p[key]:
                        for risk in q["metrics"].values():
                            lo, up = risk["rigorous_fixed_protocol_full_risk_bounds"]
                            a, b = risk[
                                "simultaneous_95_full_risk_bounds_with_exact_high_order_tail"
                            ]
                            self.assertLessEqual(lo, a)
                            self.assertLessEqual(a, b)
                            self.assertLessEqual(b, up)

    def test_receipt_concrete_gate_commands(self):
        r = json.loads((D / "qec64-joint-recovery.json").read_text())
        for name, rows in r["example_physical_recoveries"].items():
            code, _, _ = replay_circuit(self.receipt, name)
            self.assertEqual(len(rows), 8)
            for row in rows:
                x = z = 0
                used = set()
                for gate in row["physical_pauli_gates"]:
                    q = gate["site"]
                    kind = gate["gate"]
                    self.assertNotIn(q, used)
                    used.add(q)
                    if kind in ("X", "Y"):
                        x |= 1 << q
                    if kind in ("Z", "Y"):
                        z |= 1 << q
                self.assertEqual((x, z), (int(row["x_mask"]), int(row["z_mask"])))
                self.assertEqual(commutation(x, z, *code), int(row["chosen_coset"]))
                self.assertEqual(
                    int(row["true_coset"]) ^ int(row["chosen_coset"]),
                    int(row["residual_coset_before_gate_noise"]),
                )


if __name__ == "__main__":
    unittest.main()
