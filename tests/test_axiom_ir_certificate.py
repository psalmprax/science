"""Independent verifier controls; no GTC/LOOP imports."""

import hashlib
import json
import unittest
from copy import deepcopy
from pathlib import Path

from apedp_dyn.axiom_ir_certificate import verify_ff, verify_phase, verify_rev
from apedp_dyn.omega_field_isotopy_certificate import product


def ff(d, p):
    b = [1 << i for i in range(d)]
    T = [[product(x, y, p) for y in b] for x in b]
    terms = [[x, y, T[i][j]] for i, x in enumerate(b) for j, y in enumerate(b)]
    gates = [
        ["CCX", i, d + j, 2 * d + k]
        for i in range(d)
        for j in range(d)
        for k in range(d)
        if T[i][j] >> k & 1
    ]
    return {
        "schema": "axiom.ff.mul-xor/v1",
        "field": {
            "degree": d,
            "polynomial": p,
            "left_to_poly": b,
            "right_to_poly": b,
            "poly_to_out": b,
        },
        "source_tensor": T,
        "source_tensor_sha256": hashlib.sha256(
            json.dumps(T, separators=(",", ":")).encode()
        ).hexdigest(),
        "interface": {
            "inputs": ["left", "right", "target"],
            "outputs": ["left", "right", "target XOR product"],
            "bank_width": d,
            "scratch": 0,
            "target_initial_state": "arbitrary",
        },
        "terms": terms,
        "gates": gates,
        "resources": {"width": 3 * d, "scratch": 0, "ccx": len(gates), "cx": 0},
    }


class FieldTests(unittest.TestCase):
    def test_ff(self):
        for d, p in ((12, 4179), (24, 29681291)):
            with self.subTest(d=d):
                self.assertEqual(verify_ff(ff(d, p))["basis_pairs"], d * d)

    def test_interface(self):
        for key, value in (
            ("inputs", ["target", "right", "left"]),
            ("outputs", []),
            ("scratch", False),
            ("bank_width", 12.0),
            ("target_initial_state", "zero"),
            ("extra", True),
        ):
            bad = ff(12, 4179)
            bad["interface"][key] = value
            with self.assertRaises(ValueError):
                verify_ff(bad)
        for key in ("interface", "source_tensor_sha256"):
            bad = ff(12, 4179)
            del bad[key]
            with self.assertRaises(ValueError):
                verify_ff(bad)

    def test_ff_negative(self):
        for fault in ("basis", "type", "term", "target", "phase", "cost", "poly"):
            with self.subTest(fault=fault):
                c = ff(12, 4179)
                if fault == "basis":
                    c["field"]["poly_to_out"][1] = 1
                elif fault == "type":
                    c["source_tensor"][0][0] = True
                elif fault == "term":
                    c["terms"][0][2] ^= 2
                elif fault == "target":
                    c["gates"].pop()
                    c["resources"]["ccx"] -= 1
                elif fault == "phase":
                    c["gates"].append(["CZ", 0, 1])
                elif fault == "cost":
                    c["resources"]["ccx"] -= 1
                elif fault == "poly":
                    c["field"]["polynomial"] = 4097
                with self.assertRaises(ValueError):
                    verify_ff(c)

    def test_ff_gate_cost_contract(self):
        for verifier, payload in ((verify_ff, ff(12, 4179)), (verify_phase, self._phase_receipt())):
            with self.subTest(schema=payload["schema"]):
                # Signed ANF equivalence alone would accept these cancelling pairs.
                # FF v1 has no declared resource fields for them.
                for gate in (["CCZ", 0, 1, 2], ["X", 0], ["Z", 0], ["SWAP", 0, 1]):
                    bad = deepcopy(payload)
                    bad["gates"].extend([gate, gate])
                    with self.assertRaisesRegex(ValueError, "unsupported FF v1 gate"):
                        verifier(bad)
                bad = deepcopy(payload)
                bad["resources"]["ccz"] = 0
                with self.assertRaisesRegex(ValueError, "resource declaration"):
                    verifier(bad)
                for key in ("cx", "ccx", "width", "scratch"):
                    bad = deepcopy(payload)
                    bad["resources"][key] = float(bad["resources"][key])
                    with self.assertRaisesRegex(ValueError, "resource mismatch"):
                        verifier(bad)
                bad = deepcopy(payload)
                del bad["resources"]["cx"]
                with self.assertRaisesRegex(ValueError, "resource declaration"):
                    verifier(bad)
                for opcode, operands in (("CX", [0, 1]), ("CCX", [0, 1, 2])):
                    bad = deepcopy(payload)
                    bad["gates"].extend([[opcode, *operands], [opcode, *operands]])
                    with self.assertRaisesRegex(ValueError, "resource mismatch: " + opcode.lower()):
                        verifier(bad)
                    bad["resources"][opcode.lower()] += 2
                    self.assertEqual(
                        verifier(bad)["resources"]["gate_counts"][opcode],
                        bad["resources"][opcode.lower()],
                    )
                # A declared, genuine cancelling CZ pair is valid and counted.
                pair = deepcopy(payload)
                pair["gates"].extend([["CZ", 0, 1], ["CZ", 0, 1]])
                pair["resources"]["cz"] = payload["resources"].get("cz", 0) + 2
                self.assertEqual(
                    verifier(pair)["resources"]["gate_counts"]["CZ"], pair["resources"]["cz"]
                )
                missing = deepcopy(pair)
                del missing["resources"]["cz"]
                with self.assertRaisesRegex(ValueError, "resource declaration"):
                    verifier(missing)
                pair["resources"]["cz"] -= 1
                with self.assertRaisesRegex(ValueError, "resource mismatch: cz"):
                    verifier(pair)
        # Exact historical mul-xor declaration stays compatible at zero CZ.
        self.assertEqual(verify_ff(ff(12, 4179))["resources"]["gate_counts"]["CZ"], 0)
        # Phase never permits an omitted CZ field.
        missing = self._phase_receipt()
        del missing["resources"]["cz"]
        with self.assertRaisesRegex(ValueError, "resource declaration"):
            verify_phase(missing)

    @staticmethod
    def _phase_receipt():
        path = (
            Path(__file__).resolve().parents[1]
            / "benchmarks/quantum_compilation/axiom_ir_r1_inputs/reference12-phase.json"
        )
        return json.loads(path.read_bytes())

    def test_phase_interface_contract(self):
        base = self._phase_receipt()
        self.assertEqual(verify_phase(base)["status"], "EXACT_FF_PROJECTED_PHASE_UNITARY")
        for key, value in (
            ("inputs", ["right", "left"]),
            ("outputs", ["left"]),
            ("bank_width", 12.0),
            ("scratch", False),
            ("scratch", 999),
            ("phase", "identity"),
            ("requires_phase_only_consumer_proof", False),
            ("requires_phase_only_consumer_proof", 1),
            ("extra", True),
        ):
            with self.subTest(key=key, value=value):
                bad = deepcopy(base)
                bad["interface"][key] = value
                with self.assertRaisesRegex(ValueError, "phase interface"):
                    verify_phase(bad)
        for key in base["interface"]:
            bad = deepcopy(base)
            del bad["interface"][key]
            with self.assertRaisesRegex(ValueError, "phase interface"):
                verify_phase(bad)
        bad = deepcopy(base)
        del bad["interface"]
        with self.assertRaisesRegex(ValueError, "phase interface"):
            verify_phase(bad)
        bad = deepcopy(base)
        del bad["source_tensor_sha256"]
        with self.assertRaisesRegex(ValueError, "source digest"):
            verify_phase(bad)

    def test_all_frozen_ff_contracts(self):
        root = Path(__file__).resolve().parents[1] / "benchmarks/quantum_compilation"
        counts = {"axiom.ff.mul-xor/v1": 0, "axiom.ff.mul-phase/v1": 0}
        for path in sorted(root.glob("axiom_ir_r*/**/*.json")):
            obj = json.loads(path.read_bytes())
            if not isinstance(obj, dict) or obj.get("schema") not in counts:
                continue
            with self.subTest(path=path.name):
                schema = obj["schema"]
                verifier = verify_ff if schema == "axiom.ff.mul-xor/v1" else verify_phase
                result = verifier(obj)
                self.assertEqual(result["resources"]["gate_counts"]["CCZ"], 0)
                counts[schema] += 1
        self.assertGreaterEqual(counts["axiom.ff.mul-xor/v1"], 19)
        self.assertGreaterEqual(counts["axiom.ff.mul-phase/v1"], 2)


def rev():
    return {
        "schema": "axiom.rev.region/v1",
        "interface_width": 3,
        "scratch_slots": 1,
        "reference": [["CCX", 0, 1, 2]],
        "gates": [
            ["ALLOC_DIRTY", 3],
            ["CX", 3, 2],
            ["CCX", 0, 1, 3],
            ["CX", 3, 2],
            ["CCX", 0, 1, 3],
            ["RELEASE", 3],
            ["ALLOC_CLEAN", 3],
            ["CX", 0, 3],
            ["CX", 0, 3],
            ["RELEASE", 3],
        ],
        "resources": {"width": 4, "scratch": 1, "peak_live_scratch": 1, "ccx": 2, "cx": 4},
    }


class RevTests(unittest.TestCase):
    def test_rev(self):
        r = verify_rev(rev())
        self.assertEqual(
            r["resources"]["intervals"], [(3, 0, 5, "ALLOC_DIRTY"), (3, 6, 9, "ALLOC_CLEAN")]
        )

    def test_rev_negative(self):
        for fault in (
            "dirty",
            "clean",
            "collision",
            "phase",
            "lifetime",
            "false_peak",
            "measurement",
            "dirty_leak",
        ):
            with self.subTest(fault=fault):
                c = rev()
                if fault == "dirty":
                    c["gates"].pop(4)
                elif fault == "clean":
                    c["gates"].pop(8)
                elif fault == "collision":
                    c["gates"].insert(1, ["ALLOC_CLEAN", 3])
                elif fault == "phase":
                    c["gates"].insert(1, ["Z", 3])
                elif fault == "lifetime":
                    c["gates"].insert(6, ["CX", 3, 2])
                elif fault == "false_peak":
                    c["resources"]["peak_live_scratch"] = 0
                elif fault == "measurement":
                    c["gates"].insert(1, ["HMR", 3])
                else:
                    c["gates"].insert(1, ["CX", 3, 0])
                with self.assertRaises(ValueError):
                    verify_rev(c)


# Fixture-based integration controls are intentionally separate from proposer
# imports (pytest discovery and unittest discovery both find these).
class ReceiptTests(unittest.TestCase):
    def test_actual_proposer_receipts(self):
        from scripts.verify_axiom_ir_r1 import replay

        r = replay()
        self.assertEqual(r["ff"]["actual24"]["basis_pairs"], 576)
        self.assertEqual(r["ff"]["actual24"]["resources"]["ccx"], 99)
        self.assertEqual(r["scientia_alternate"]["resources"]["ccx"], 42)
        self.assertEqual(r["scientia_alternate"]["resources"]["cx"], 449)
        self.assertFalse(r["decoder_receipt_only"]["target_met"])
        self.assertEqual(r["loop"]["rev"][0]["states"], 5)

    def test_receipt_mutations(self):
        import json

        from apedp_dyn.axiom_ir_certificate import verify_loop_receipt, verify_phase
        from scripts.verify_axiom_ir_r1 import INPUT

        for fault in ("field_digest", "phase", "phase_cost", "DAG_dependency", "false_infeasible"):
            with self.subTest(fault=fault):
                if fault == "field_digest":
                    x = json.loads((INPUT / "actual24-mul.json").read_text())
                    x["source_tensor_sha256"] = "0" * 64
                    fn = verify_ff
                elif fault in ("phase", "phase_cost"):
                    x = json.loads((INPUT / "actual24-phase.json").read_text())
                    if fault == "phase":
                        x["gates"].append(["CZ", 0, 1])
                        x["resources"]["cz"] += 1
                    else:
                        x["resources"]["cz"] -= 1
                    fn = verify_phase
                else:
                    x = json.loads((INPUT / "axiom-ir-r1-local.json").read_text())
                    if fault == "DAG_dependency":
                        x["rev"][1]["plan"]["actions"][0] = ["toggle", 3]
                    else:
                        x["rev"][0]["budget"] = 3
                    fn = verify_loop_receipt
                with self.assertRaises(ValueError):
                    fn(x)


if __name__ == "__main__":
    unittest.main()
