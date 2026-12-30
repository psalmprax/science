"""Reproduce the exact regional certificates from immutable proposer receipts."""

import json
import sys
from hashlib import sha256
from pathlib import Path

from apedp_dyn.axiom_ir_certificate import verify_ff, verify_loop_receipt, verify_phase
from apedp_dyn.omega_field_isotopy_certificate import product

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "benchmarks/quantum_compilation/axiom_ir_r1_inputs"


def replay():
    hashes = {}

    def read(name):
        p = INPUT / (name + ".json")
        b = p.read_bytes()
        hashes[name] = sha256(b).hexdigest()
        return json.loads(b)

    ff, phase = {}, {}
    source = read("omega-r6-actual-tensor")
    for prefix in ("reference12", "actual24"):
        a = read(prefix + "-mul")
        b = read(prefix + "-phase")
        if a["source_tensor"] != b["source_tensor"]:
            raise ValueError("inconsistent source tensor")
        if prefix == "actual24" and a["source_tensor"] != source["tensor"]:
            raise ValueError("DQI source receipt mismatch")
        ff[prefix] = verify_ff(a)
        phase[prefix] = verify_phase(b)
    loop = verify_loop_receipt(read("axiom-ir-r1-local"))
    sci = read("gf4096-projective-receipt")
    d, p = 12, 4179
    b = [1 << i for i in range(d)]
    T = [[product(x, y, p) for y in b] for x in b]
    alt = sci["candidate"]
    g = alt["gates"]
    alt_payload = dict(
        schema="axiom.ff.mul-xor/v1",
        field=dict(degree=d, polynomial=p, left_to_poly=b, right_to_poly=b, poly_to_out=b),
        source_tensor=T,
        terms=alt["terms"],
        gates=g,
        resources=dict(
            width=36, scratch=0, cx=sum(r[0] == "CX" for r in g), ccx=sum(r[0] == "CCX" for r in g)
        ),
    )
    alt_payload["interface"] = dict(
        inputs=["left", "right", "target"],
        outputs=["left", "right", "target XOR product"],
        bank_width=d,
        scratch=0,
        target_initial_state="arbitrary",
    )
    alt_payload["source_tensor_sha256"] = sha256(
        json.dumps(T, separators=(",", ":")).encode()
    ).hexdigest()
    alternate = verify_ff(alt_payload)
    if alt["count"] != len(g):
        raise ValueError("SCIENTIA count")
    width = read("omega-r11-width")
    clean = read("omega-r11-r10-rebuilt-clean")
    r10 = read("omega-r11-r10-rebuild")
    fixed = width["fixed_registers"]
    peak = width["original"]["peak_slots"]
    target = width["width_target"]
    remaining = width["remaining"]
    c = width["coverage"]
    stats = clean["checker_stats"]
    s = r10["splice"]
    expected = 900
    if not (
        fixed + peak == expected == clean["qubits"] == s["num_qubits"] == stats["total_width"]
        and peak
        == remaining["peak_slots"]
        == stats["peak_scratch"]
        == c["original_peak"]
        == c["planned_peak"]
        and len(set(width["original"]["witness_wires"])) == peak
        and len(set(remaining["witness_wires"])) == peak
        and r10["candidate_sha256"] == clean["source_sha256"] == s["candidate_sha256"]
        and s["source_operations"] - s["candidate_operations"] == s["operations_saved"]
        and s["candidate_operations"] == clean["source_operations"]
        and clean["source_operations"] - clean["candidate_operations"]
        == clean["saved"]
        == sum(clean["removed_by_opcode"].values())
        and s["source_ccx_in_regions"] == s["new_ccx_in_regions"]
        and target == 889
        and fixed == 840
        and peak == 60
        and not width["narrower_circuit_emitted"]
    ):
        raise ValueError("receipt consistency")
    return {
        "status": "EXACT_REGIONAL_PROOFS_AND_RECEIPT_RECONCILIATION",
        "input_sha256": hashes,
        "ff": ff,
        "phase": phase,
        "loop": loop,
        "scientia_alternate": alternate,
        "decoder_receipt_only": {
            "binary_available": False,
            "raw_decoder_replayed": False,
            "fixed": fixed,
            "reported_peak_scratch": peak,
            "reported_width": fixed + peak,
            "target_width": target,
            "target_scratch": target - fixed,
            "required_scratch_saved": fixed + peak - target,
            "required_scratch_reduction_fraction": [fixed + peak - target, peak],
            "reported_R10_operations_saved": s["operations_saved"],
            "reported_clean_operations_saved": clean["saved"],
            "reported_total_operations_saved": s["source_operations"]
            - clean["candidate_operations"],
            "reported_optimistic_over_target_steps": width["optimistic"][
                "optimistic_over_capacity_steps"
            ],
            "reported_optimistic_peak": width["optimistic"]["optimistic_peak"],
            "target_met": False,
            "notes": "Receipt arithmetic and hashes only; interval witnesses not replayed; no official score or full decoder equivalence.",
        },
    }


if __name__ == "__main__":
    result = json.dumps(replay(), indent=2, sort_keys=True) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(result)
    else:
        print(result, end="")
