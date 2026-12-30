import itertools
import math
import unittest

from local_axis_qec import BASE as BASE
from local_axis_qec import PX as PX
from local_axis_qec import PZ as PZ
from local_axis_qec import certificate as certificate
from local_axis_qec import exact_score as exact_score
from local_axis_qec import inner as inner
from local_axis_qec import outer_rate as outer_rate
from local_axis_qec import random as random
from local_axis_qec import swap as swap


class LocalAxisTests(unittest.TestCase):
    def test_exact_inner_brute(self):
        for m in range(2, 8):
            for h in range(m + 1):
                probs = [PZ] * h + [PX] * (m - h)
                mass = lambda bits: math.prod(
                    p if b else 1 - p for p, b in zip(probs, bits, strict=False)
                )
                exact = (
                    sum(
                        min(mass(bits), mass(tuple(1 - v for v in bits)))
                        for bits in itertools.product((0, 1), repeat=m)
                    )
                    / 2
                )
                self.assertEqual(inner(m, h), exact)

    def test_exact_outer_brute(self):
        b = ((3, 1), (4, 2), (4, 4))
        q = [outer_rate(*x) for x in b]
        mass = lambda bits: math.prod(p if v else 1 - p for p, v in zip(q, bits, strict=False))
        outer = (
            sum(
                min(mass(bits), mass(tuple(1 - v for v in bits)))
                for bits in itertools.product((0, 1), repeat=len(b))
            )
            / 2
        )
        total, fx, fz = exact_score(b)
        self.assertEqual(fx, outer)
        self.assertEqual(total, fx + fz - fx * fz)

    def test_incumbent_and_certificate(self):
        self.assertAlmostEqual(float(exact_score(BASE)[0]) / 2.516781252640176e-11, 1, places=14)
        self.assertTrue(certificate()["fixed_layout_all_nonzero_orientations_rejected"])
        self.assertTrue(certificate()["ge_13_blocks_rejected"])

    def test_frame_involution(self):
        rng = random.Random(1)
        h = 0b110110
        for _ in range(500):
            x, z = rng.randrange(64), rng.randrange(64)
            self.assertEqual(swap(*swap(x, z, h), h), (x, z))


if __name__ == "__main__":
    unittest.main()
