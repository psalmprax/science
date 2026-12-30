import json
import random
import unittest
from pathlib import Path

from qec64_noisy_extraction import N as N
from qec64_noisy_extraction import class_table as class_table
from qec64_noisy_extraction import combined_circuit as combined_circuit
from qec64_noisy_extraction import forward as forward
from qec64_noisy_extraction import intervals as intervals
from qec64_noisy_extraction import make_circuit as make_circuit
from qec64_noisy_extraction import signatures as signatures

D = Path(__file__).parent


class ExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = D / "qec64-noisy-extraction-final.json"
        if not p.exists():
            p = D / "qec64-noisy-extraction.json"
        cls.r = json.loads(p.read_text())
        cls.codes = {
            k: (
                list(map(int, v["x"])),
                list(map(int, v["z"])),
                int(v["logical_x"]),
                int(v["logical_z"]),
            )
            for k, v in cls.r["check_matrices"].items()
        }

    def circuit(self, name, c, rounds):
        if name == "cyclic_combined":
            return combined_circuit(c, self.r["combined_layers"], rounds)
        if name == "incumbent_combined":
            return combined_circuit(c, self.r["incumbent_combined_layers"], rounds)
        return make_circuit(
            *c[:2],
            rounds,
            interleave=name.endswith("interleaved"),
            optimal=name.endswith("balanced"),
        )

    def test_schedule_complete(self):
        for name, c in self.codes.items():
            ticks = self.circuit(name, c, 1)
            pairs = []
            for tick in ticks:
                used = set()
                for op in tick:
                    qs = op[1:3] if op[0] == "cx" else op[1:2]
                    self.assertFalse(used.intersection(qs))
                    used.update(qs)
                    if op[0] == "cx":
                        pairs.append(tuple(qs))
            expect = [(N + i, q) for i, m in enumerate(c[0]) for q in range(N) if m >> q & 1] + [
                (q, N + len(c[0]) + i) for i, m in enumerate(c[1]) for q in range(N) if m >> q & 1
            ]
            self.assertEqual(sorted(pairs), sorted(expect))
            self.assertEqual(sum(op[0].startswith("prep") for t in ticks for op in t), 63)
            self.assertEqual(sum(op[0].startswith("read") for t in ticks for op in t), 63)

    def test_independent_forward(self):
        rng = random.Random(67)
        for name, c in self.codes.items():
            ticks = self.circuit(name, c, 1)
            sig = signatures(ticks, *c, 1)
            for _ in range(50):
                a, b = rng.sample(sig, 2)
                i = rng.randrange(len(a[2]))
                j = rng.randrange(len(b[2]))
                self.assertEqual(
                    forward(ticks, *c, 1, {a[:2]: i + 1, b[:2]: j + 1}), a[2][i] ^ b[2][j]
                )

    def test_truncated_mass_and_optimized_comparator(self):
        rows = {(r["name"], r["rounds"]): r for r in self.r["results"]}
        for name, c in self.codes.items():
            ticks = self.circuit(name, c, 3)
            sig = signatures(ticks, *c, 3)
            row = rows[name, 3]
            self.assertEqual(len(sig), row["locations"])
            for terminal in (False, True):
                fail, counts = class_table(sig, 3, terminal)
                self.assertEqual(sum(sum(cs.values()) for cs in counts.values()), len(sig) * 15)
                got = row["perfect_terminal" if terminal else "observed_only"]["failure_intervals"]
                self.assertEqual(fail, got[0]["single_fault_failure_units"])
                self.assertEqual(intervals(fail, len(sig)), got)
        self.assertEqual(
            rows["incumbent_interleaved", 3]["perfect_terminal"]["failure_intervals"][0][
                "single_fault_failure_units"
            ],
            0,
        )
        self.assertEqual(
            rows["cyclic_min_support_balanced", 3]["perfect_terminal"]["failure_intervals"][0][
                "single_fault_failure_units"
            ],
            0,
        )
        a = rows["cyclic_combined", 3]
        b = rows["incumbent_interleaved", 3]
        self.assertEqual(a["ideal_clifford_basis_checks"], 254)
        self.assertEqual(
            a["perfect_terminal"]["failure_intervals"][0]["single_fault_failure_units"], 0
        )
        for p, q in zip(
            a["observed_only"]["failure_intervals"],
            b["observed_only"]["failure_intervals"],
            strict=False,
        ):
            self.assertLess(p["failure_upper"], q["failure_lower"])

    def test_exact_toy_map_mass(self):
        # two weight classes share a syndrome and differ in a terminal character.
        # three-outcome locations have uniform 1/3; readout location certain bit flip.
        shift = 63
        signatures = [(0, 0, [1, 1 | (1 << shift), 2]), (0, 1, [1]), (0, 2, [0, 1 << shift, 2])]
        fail, counts = class_table(signatures, 1, False)
        self.assertEqual(fail, 10)
        self.assertEqual(sum(sum(cs.values()) for cs in counts.values()), 45)


if __name__ == "__main__":
    unittest.main()
