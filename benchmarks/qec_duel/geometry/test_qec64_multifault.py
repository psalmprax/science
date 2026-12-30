import itertools
import math
import random
import unittest
from collections import Counter, defaultdict

from qec64_multifault import ARMS as ARMS
from qec64_multifault import Fraction as Fraction
from qec64_multifault import IndexedDecoder as IndexedDecoder
from qec64_multifault import Path as Path
from qec64_multifault import forward as forward
from qec64_multifault import json as json
from qec64_multifault import replay_circuit as replay_circuit
from qec64_multifault import tails as tails


class MultiFaultTests(unittest.TestCase):
    def brute(self, sigs, bits):
        mask = (1 << bits) - 1
        one = defaultdict(Counter)
        two = defaultdict(Counter)
        for _, _, vs in sigs:
            for v in vs:
                one[v & mask][v >> bits] += 15 // len(vs)
        for (_, _, a), (_, _, b) in itertools.combinations(sigs, 2):
            for x in a:
                for y in b:
                    v = x ^ y
                    two[v & mask][v >> bits] += (15 // len(a)) * (15 // len(b))
        return one, two

    def test_exact_random_brute(self):
        rng = random.Random(67)
        for _ in range(160):
            bits = rng.randint(1, 5)
            sigs = [
                (i, 0, [rng.randrange(1 << (bits + 3)) for _ in range(rng.choice((1, 3, 15)))])
                for i in range(rng.randint(2, 7))
            ]
            d = IndexedDecoder(sigs, bits)
            one, two = self.brute(sigs, bits)
            self.assertEqual(d.single, one)
            self.assertEqual(
                sum(sum(d.double(obs).values()) for obs in range(1 << bits)),
                225 * math.comb(len(sigs), 2),
            )
            for obs in range(1 << bits):
                self.assertEqual(d.double(obs), dict(two[obs]))
                for p in (Fraction(1, 10), Fraction(1, 1000), Fraction(1, 10**8)):
                    a, b = p.numerator, p.denominator - p.numerator
                    exp = {k: v * a * a for k, v in two[obs].items()}
                    for k, v in one[obs].items():
                        exp[k] = exp.get(k, 0) + 15 * a * b * v
                    if obs == 0:
                        exp[0] = exp.get(0, 0) + 225 * b * b
                    self.assertEqual(d.masses(obs, p), exp)

    def test_same_location_excluded_and_zero(self):
        d = IndexedDecoder([(0, 0, [1, 2, 3]), (0, 1, [1])], 2)
        self.assertEqual(d.double(0), {0: 75})
        self.assertEqual(d.double(1), {})
        self.assertEqual(d.double(2), {0: 75})
        self.assertEqual(d.double(3), {0: 75})
        with self.assertRaises(ValueError):
            IndexedDecoder([(0, 0, [1]), (0, 0, [2])], 2)

    def test_exact_tails(self):
        for L in (2, 3, 13):
            p = Fraction(1, 1000)
            tail = tails(L, p)
            self.assertEqual(sum(tail), 1)
            self.assertEqual(
                tail[3], sum(math.comb(L, i) * p**i * (1 - p) ** (L - i) for i in range(3, L + 1))
            )

    def test_frozen_circuit_replay(self):
        r = json.loads(Path(__file__).with_name("qec64-noisy-extraction-final.json").read_text())
        for name in ARMS:
            c, t, s = replay_circuit(r, name)
            d = IndexedDecoder(s, 189)
            rng = random.Random(90)
            for _ in range(4):
                a, b = rng.sample(s, 2)
                i = rng.randrange(len(a[2]))
                j = rng.randrange(len(b[2]))
                v = forward(t, *c, 3, {a[:2]: i + 1, b[:2]: j + 1})
                self.assertGreater(d.double(v & d.mask).get(v >> 189, 0), 0)


if __name__ == "__main__":
    unittest.main()
