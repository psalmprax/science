"""Frozen independent QEC exploration: scope, exact interval, class masses."""

import hashlib
import itertools
import json
import unittest
from collections import Counter, defaultdict
from fractions import Fraction

from qec64_parity_extension import D, extension, orth


def read(f):
    return json.loads((D / f).read_text())


class BoundedQECFollowup(unittest.TestCase):
    def test_hash_binding_and_coverage(self):
        a = read("qec64-r4-local-search.json")
        b = read("qec64-r4-adaptive-local.json")
        self.assertEqual((a["physical_data"], a["logical"]), (64, 12))
        self.assertEqual((a["unique_screened"], b["unique_screened"]), (5331, 4541))
        self.assertEqual((a["direct_jobs"], b["direct_jobs"]), (1, 5))
        self.assertEqual(a["channel"]["pX"], "1/1000")
        self.assertEqual(a["channel"]["pZ"], "1/10000")
        self.assertFalse(a["strict_improvement"])
        self.assertFalse(b["strict_improvement"])
        for d in (a, b):
            for f, sha in d["source_sha256"].items():
                self.assertEqual(hashlib.sha256((D / f).read_bytes()).hexdigest(), sha)
        self.assertEqual(
            b["previous_receipt_sha256"],
            hashlib.sha256((D / "qec64-r4-local-search.json").read_bytes()).hexdigest(),
        )

    def test_independent_lower_mass_and_strict_losses(self):
        a = read("qec64-r4-local-search.json")
        b = read("qec64-r4-adaptive-local.json")
        ws = [read("qec64-r4-witness-lower.json")] + read("qec64-r4-adaptive-witnesses.json")[
            "rows"
        ]
        rows = {r["mask"]: r for r in a["direct_results"] + b["direct_results"]}
        old = read("qec64-highrate.json")["selected_k12"]
        base = tuple(list(map(int, old[k])) for k in ("sx", "sz", "lx", "lz"))
        incumbent = Fraction(a["incumbent_exact_upper"])
        for w in ws:
            with self.subTest(mask=w["mask"]):
                c = extension(base, int(w["mask"]))
                errs = set()
                for d, v, char in w["all_words"]:
                    self.assertEqual(v.bit_count(), d)
                    self.assertTrue(all(not orth(v, z) for z in c[1]))
                    self.assertEqual(sum(orth(v, z) << i for i, z in enumerate(c[3])), char)
                    sites = [i for i in range(64) if v >> i & 1]
                    for j in range(max(0, d - 5), min(5, d) + 1):
                        for pos in itertools.combinations(sites, j):
                            m = sum(1 << i for i in pos)
                            errs.update((m, v ^ m))
                self.assertEqual(len(errs), w["distinct_physical_errors"])
                tab = defaultdict(Counter)
                for m in errs:
                    syn = sum(orth(m, z) << i for i, z in enumerate(c[1]))
                    char = sum(orth(m, z) << i for i, z in enumerate(c[3]))
                    tab[syn][char] += 999 ** (5 - m.bit_count())
                u = sum(sum(v.values()) - max(v.values()) for v in tab.values())
                self.assertEqual(u, w["X_failure_lower_units"])
                x = Fraction(u * 999**59, 1000**64)
                z = Fraction(rows[w["mask"]]["exact_lower"])
                joint = x + z - x * z
                self.assertEqual(joint, Fraction(w["combined_exact_lower"]))
                self.assertGreater(joint, incumbent)
                self.assertLessEqual(joint, Fraction(rows[w["mask"]]["exact_upper"]))
                self.assertEqual(rows[w["mask"]]["X_logical_counts_0_14"][1], 0)

    def test_no_benchmark_promotion(self):
        a = read("qec64-r4-local-search.json")
        p = read("qec64-parity-next1112.json")["selected"]
        self.assertEqual(a["incumbent_mask"], p["mask"])
        self.assertEqual(a["incumbent_exact_upper"], p["exact_upper"])
        self.assertEqual(read("qec64-r4-adaptive-witnesses.json")["strict_losses"], 5)


if __name__ == "__main__":
    unittest.main()
