import itertools
import random
import unittest
from collections import Counter, defaultdict
from fractions import Fraction

from qec64_weighted_multifault import Path as Path
from qec64_weighted_multifault import WeightedIndex as WeightedIndex
from qec64_weighted_multifault import evaluate as evaluate
from qec64_weighted_multifault import json as json


class WeightedTests(unittest.TestCase):
    def test_exact_independent_brute(self):
        rng = random.Random(67)
        for _ in range(100):
            ev = [
                (
                    rng.choice(("gate", "idle", "shock")),
                    tuple(
                        (rng.randrange(8), rng.randrange(4))
                        for i in range(rng.choice((1, 2, 3, 15)))
                    ),
                )
                for j in range(rng.randrange(2, 7))
            ]
            p = Fraction(1, 100)
            m = {"gate": 1, "idle": Fraction(1, 10), "shock": Fraction(3, 5)}
            d = WeightedIndex(ev, p, m)
            odds = [p * m[k] / (1 - p * m[k]) for k, _ in ev]
            one = defaultdict(Counter)
            two = defaultdict(Counter)
            for i, (_, a) in enumerate(ev):
                for s, t in a:
                    one[s][t] += odds[i] / len(a)
            for i, j in itertools.combinations(range(len(ev)), 2):
                a, b = ev[i][1], ev[j][1]
                w = odds[i] * odds[j] / len(a) / len(b)
                for s, t in a:
                    for v, u in b:
                        two[s ^ v][t ^ u] += w
            for s in range(8):
                self.assertEqual(
                    {k: Fraction(v, d.den * d.den) for k, v in d.double(s).items()}, dict(two[s])
                )
                expect = Counter(one[s])
                expect.update(two[s])
                if s == 0:
                    expect[0] += 1
                self.assertEqual(
                    {k: Fraction(v, d.den * d.den) for k, v in d.masses(s).items()}, dict(expect)
                )
            self.assertEqual(
                d.two / d.zero,
                sum(odds[i] * odds[j] for i, j in itertools.combinations(range(len(ev)), 2)),
            )
            self.assertEqual(d.zero + d.one + d.two + d.tail, 1)

    def test_same_location_excluded_and_shock_overlap(self):
        ev = [("idle", ((1, 0), (2, 0), (3, 0))), ("shock", ((1, 1), (2, 1)))]
        d = WeightedIndex(ev, Fraction(1, 10), {"idle": 1, "shock": 2})
        # Identical observation with different target can occur across distinct
        # independent event locations, including a shock sharing a physical site.
        self.assertEqual(d.double(0), {1: 2 * d.units["idle", 3] * d.units["shock", 2]})
        self.assertEqual(sum(sum(d.double(s).values()) for s in range(4)), d.pair_units)

    def test_exact_sampler_distinct_and_weighted(self):
        d = WeightedIndex(
            [("a", ((0, 0),)), ("b", ((1, 0),)), ("c", ((2, 0),))],
            Fraction(1, 10),
            {"a": 1, "b": 2, "c": 3},
        )
        rng = random.Random(42)
        n = 20000
        counts = Counter()
        for _ in range(n):
            _, i, j, _r = d.sample(rng)
            self.assertNotEqual(i, j)
            counts["+".join(sorted((d.ev[i][0], d.ev[j][0])))] += 1
        for key, p in d.exact_pair_categories().items():
            self.assertLess(abs(counts[key] / n - p), 0.015)

    def test_toy_truncation_against_full_enumeration(self):
        ev = [("a", ((1, 0), (1, 1))), ("b", ((1, 0),)), ("b", ((2, 1),))]
        m = {"a": 1, "b": 2}
        p = Fraction(1, 10)
        d = WeightedIndex(ev, p, m)
        full = defaultdict(Counter)
        le2 = defaultdict(Counter)
        for choice in itertools.product(*[range(len(v) + 1) for _, v in ev]):
            s = t = 0
            weight = Fraction(1)
            cnt = 0
            for (k, vs), i in zip(ev, choice, strict=False):
                q = p * m[k]
                if not i:
                    weight *= 1 - q
                else:
                    a, b = vs[i - 1]
                    s ^= a
                    t ^= b
                    weight *= q / len(vs)
                    cnt += 1
            full[s][t] += weight
            if cnt <= 2:
                le2[s][t] += weight
        for s, c in le2.items():
            self.assertEqual(
                {k: d.zero * Fraction(v, d.den * d.den) for k, v in d.masses(s).items()}, dict(c)
            )
        self.assertEqual(sum(sum(v.values()) for v in full.values()), 1)
        self.assertEqual(sum(sum(v.values()) for v in le2.values()), 1 - d.tail)

    def test_physical_joint_empirical_gate_mass(self):
        from qec64_noisy_extraction import commutation

        r = json.loads(Path(__file__).with_name("qec64-noisy-extraction-final.json").read_text())
        v = r["check_matrices"]["incumbent"]
        code = (
            list(map(int, v["x"])),
            list(map(int, v["z"])),
            int(v["logical_x"]),
            int(v["logical_z"]),
        )
        a = commutation(1, 0, *code)
        b = commutation(0, 1 << 9, *code)
        ev = [("a", ((1, a),)), ("b", ((2, b),))]
        x = evaluate(ev, Fraction(1, 10), {"a": 1, "b": 1}, 20, 3, code)
        j = x["physical_recovery_on_sampled_two_events"]
        self.assertEqual(x["new_failures"], 0)
        self.assertEqual(j["mean_correction_gates"], 2)
        self.assertAlmostEqual(j["rates"][0]["sample_empirical_risk_le1_recovery"], 0.18)
        self.assertAlmostEqual(j["rates"][0]["sample_exact_mean_omitted_ge2_recovery"], 0.01)


if __name__ == "__main__":
    unittest.main()
