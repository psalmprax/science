"""Exact heterogeneous-event and noisy terminal readout validation."""

import itertools
import json
import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_noise_stress import MODELS, events, exact_truncation, source_arms
from qec64_noisy_extraction import signatures

D = Path(__file__).parent


class NoiseStressTests(unittest.TestCase):
    def test_exact_fully_enumerated_toy_oracle(self):
        ev = [
            ("gate", ((1, 1), (2, 0), (3, 1))),
            ("idle", ((1, 0), (2, 1))),
            ("shock", ((2, 0), (3, 1))),
        ]
        rate = Fraction(1, 100)
        m = {"gate": 1, "idle": 2, "shock": Fraction(1, 2)}
        # Independently enumerate complete event subsets incl >=2.
        masses = [defaultdict(Counter), defaultdict(Counter)]
        for choices in itertools.product(*(range(len(vals) + 1) for _, vals in ev)):
            weight = Fraction(1)
            obs = target = 0
            count = 0
            for (kind, vals), i in zip(ev, choices, strict=False):
                p = rate * m[kind]
                if not i:
                    weight *= 1 - p
                else:
                    a, b = vals[i - 1]
                    obs ^= a
                    target ^= b
                    weight *= p / len(vals)
                    count += 1
            masses[1][obs][target] += weight
            if count <= 1:
                masses[0][obs][target] += weight
        risk = lambda z: sum(sum(c.values()) - max(c.values()) for c in z.values())
        r = exact_truncation(ev, rate, m)
        self.assertAlmostEqual(r["failure_lower"], float(risk(masses[0])), places=15)
        self.assertLessEqual(r["failure_lower"], float(risk(masses[1])))
        self.assertGreaterEqual(r["failure_upper"], float(risk(masses[1])))
        self.assertAlmostEqual(
            r["omitted_ge2_events"],
            float(1 - sum(sum(x.values()) for x in masses[0].values())),
            places=15,
        )

    def test_terminal_projection_and_readout_noise(self):
        for name, code, ticks in source_arms():
            if name != "cyclic_combined":
                continue
            sx, sz, lx, lz = code
            sigs = signatures(ticks, *code, 3)
            z = events(ticks, sigs, code, 3, "noisy_logical_Z_readout", False)
            x = events(ticks, sigs, code, 3, "noisy_logical_X_readout", False)
            self.assertEqual(len(z), len(sigs) + 64)
            self.assertEqual(len(x), len(sigs) + 64)
            for q in range(64):
                syn = sum(((m >> q) & 1) << i for i, m in enumerate(sz)) << (63 * 3)
                self.assertEqual(z[-64 + q], ("read", ((syn, (lz >> q) & 1),)))
                syn = sum(((m >> q) & 1) << i for i, m in enumerate(sx)) << (63 * 3)
                self.assertEqual(x[-64 + q], ("read", ((syn, (lx >> q) & 1),)))
            corr = events(ticks, sigs, code, 3, "observed_only", True)
            self.assertGreater(len(corr), len(sigs))

    def test_uniform_reproduces_frozen_noisy_extraction(self):
        old = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
        new = json.loads((D / "qec64-noise-stress.json").read_text())
        for name, d in new["arms"].items():
            ref = next(r for r in old["results"] if r["rounds"] == 3 and r["name"] == name)
            for mode in ("observed_only", "perfect_terminal"):
                x = d[mode]["uniform"][0]
                y = ref[mode]["failure_intervals"][0]
                self.assertEqual(x["base_p"], y["p"])
                self.assertEqual(x["failure_lower"], y["failure_lower"])
                self.assertEqual(x["failure_upper"], y["failure_upper"])

    def test_all_four_stress_channels_and_limitations(self):
        d = json.loads((D / "qec64-noise-stress.json").read_text())["arms"]
        for m in MODELS:
            a = d["cyclic_combined"]["observed_only"][m][0]
            self.assertLess(
                a["failure_upper"],
                min(
                    d[k]["observed_only"][m][0]["failure_lower"]
                    for k in ("incumbent", "incumbent_interleaved", "incumbent_combined")
                ),
            )
            for mode in ("noisy_logical_Z_readout", "noisy_logical_X_readout"):
                self.assertEqual(d["cyclic_combined"][mode][m][0]["failure_lower"], 0.0)


if __name__ == "__main__":
    unittest.main()
