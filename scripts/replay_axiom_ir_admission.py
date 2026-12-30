"""Replay a constructed clean/dirty consumer on actual FF block receipts.

Nothing here claims that the raw DQI decoder contains the constructed pattern.
"""

import json
import sys
from pathlib import Path

from apedp_dyn.axiom_ir_admission import verify_phase_consumer
from apedp_dyn.axiom_ir_certificate import _digest

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "benchmarks/quantum_compilation/axiom_ir_r1_inputs"


def packet(prefix, *, arbitrary=False, preserve_dirty_phase=False):
    mul = json.loads((INPUT / (prefix + "-mul.json")).read_text())
    phase = json.loads((INPUT / (prefix + "-phase.json")).read_text())
    d = mul["field"]["degree"]
    width = 3 * d if arbitrary else 2 * d
    target = list(range(2 * d, 3 * d))
    scratch = [] if arbitrary else target
    projection = [q for i, q in enumerate(target) if phase["projection"] >> i & 1]
    ref = [["ALLOC_CLEAN", q] for q in scratch]
    ref += mul["gates"] + [["Z", q] for q in projection] + list(reversed(mul["gates"]))
    ref += [["RELEASE", q] for q in scratch]
    source = {"scratch_slots": len(scratch), "gates": ref}
    sid = _digest({"interface_width": width, "source": source})
    p = {
        "schema": "axiom.ir.phase-consumer-admission/v1",
        "interface_width": width,
        "source": source,
        "source_sha256": sid,
        "phase_artifact": phase,
        "phase_artifact_sha256": _digest(phase),
        "placement": list(range(2 * d)),
        "prefix": [],
        "suffix": [["Z", q] for q in projection] if preserve_dirty_phase else [],
        "scratch_slots": 0,
    }
    return p, sid


def run():
    rows = []
    for prefix in ("reference12", "actual24"):
        for arbitrary, preserve_dirty_phase in ((False, False), (True, True)):
            p, s = packet(prefix, arbitrary=arbitrary, preserve_dirty_phase=preserve_dirty_phase)
            # A constructed deterministic reference is pinned here, not a raw
            # decoder provenance pin.  Production users pin externally.
            rows.append(
                dict(
                    field_fixture=prefix,
                    arbitrary_target=arbitrary,
                    proof=verify_phase_consumer(p, expected_source_sha256=s),
                )
            )
    return {
        "scope": "constructed consumer patterns using actual and reference FF tensor receipts",
        "source_consumer_extracted_from_raw_decoder": False,
        "rows": rows,
        "complete_decoder_emitted": False,
        "global_width_target_established": False,
    }


if __name__ == "__main__":
    data = json.dumps(run(), indent=2, sort_keys=True) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(data)
    else:
        print(data, end="")
