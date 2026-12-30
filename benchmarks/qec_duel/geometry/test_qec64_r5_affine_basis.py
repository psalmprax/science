import hashlib
import json
import unittest
from fractions import Fraction

from qec64_r5_affine_evaluation import D, gauss, parity
from qec64_r5_basis_optimization import greedy, stats, word
from qec64_r5_check_schedule import color


def load(name):
    return json.loads((D / name).read_text())


class R5ExactReceipts(unittest.TestCase):
    def test_affine_exhaustive_obstruction_arithmetic(self):
        d = load("qec64-r5-affine-obstruction.json")
        a = d["trace_parent"]
        c = d["cubic_family"]
        incumbent = Fraction(d["incumbent_exact_upper"])
        for v in (
            a["parent_Z_lower_exact"],
            c["X_weight8_branch_lower_exact"],
            c["no_X_weight8_branch_Z_lower_exact"],
        ):
            self.assertGreater(Fraction(v), incumbent)
        self.assertEqual(int(c["number_of_distinct_W"]), gauss(20, 11))
        self.assertEqual(
            c["max_decomposables_in_W_if_dual_decomposable_free"], (1395 + 511 * 115) // 512
        )
        self.assertEqual(c["no_X_weight8_branch_Z_units_lower"], 435141 - 117 * 280)
        self.assertEqual(sum(c["walsh_spectrum"].values()), 1 << 20)
        self.assertEqual(c["collision_panel"]["potential_rm3_merge_pairs"], 1395 * 280)
        self.assertEqual(a["all_constant_containing_rank33_hyperplanes_excluded"], (1 << 33) - 1)
        for f, sha in d["source_sha256"].items():
            self.assertEqual(hashlib.sha256((D / f).read_bytes()).hexdigest(), sha)

    def test_basis_span_and_exact_rank_certificate(self):
        d = load("qec64-r5-min-check-basis.json")
        old = []
        new = []
        for axis in ("X", "Z"):
            r = d["proof"][axis]
            a = list(map(int, r["old_basis"]))
            b = list(map(int, r["new_basis"]))
            q, ranks = greedy(a, r["span_witnesses"])
            self.assertEqual(q, b)
            self.assertEqual(ranks, r["cumulative_weight_span_rank"])
            self.assertEqual(sum(r["enumerated_weight_histogram"]), (1 << len(a)) - 1)
            self.assertEqual([word(a, int(x)) for x in r["new_rows_in_old_basis"]], b)
            self.assertEqual([word(b, int(x)) for x in r["old_rows_in_new_basis"]], a)
            old.append(a)
            new.append(b)
        self.assertEqual(stats(*old), d["before"])
        self.assertEqual(stats(*new), d["after"])
        self.assertFalse(any(parity(x, z) for x in new[0] for z in new[1]))
        self.assertEqual((d["before"]["direct_CNOTs"], d["after"]["direct_CNOTs"]), (932, 698))

    def test_schedule_exact_edge_coverage(self):
        d = load("qec64-r5-min-check-basis.json")
        s = load("qec64-r5-check-schedule.json")
        for phase in ("old", "new"):
            for axis in ("X", "Z"):
                b = list(map(int, d["proof"][axis][phase + "_basis"]))
                layers = s["schedules"][phase]["layers"][axis]
                self.assertEqual(color(b), layers)
                self.assertEqual(
                    sorted(tuple(x) for l in layers for x in l),
                    [(i, q) for i, m in enumerate(b) for q in range(64) if m >> q & 1],
                )
        self.assertEqual(
            (
                s["schedules"]["old"]["separate_axis_cnot_layers"],
                s["schedules"]["new"]["separate_axis_cnot_layers"],
            ),
            (49, 32),
        )


if __name__ == "__main__":
    unittest.main()
