"""Independent finite-field depth certificate, no GTC scheduler imports."""

import argparse
import hashlib
import json
from pathlib import Path

from apedp_dyn.axiom_ir_certificate import verify_ff


def read(p):
    b = Path(p).read_bytes()
    return json.loads(b), hashlib.sha256(b).hexdigest()


def depth_certificate(source, candidate, layers):
    g = source["gates"]
    h = candidate["gates"]
    width = source["resources"]["width"]
    if candidate["resources"]["width"] != width or len(g) != len(h):
        raise ValueError("depth scope")
    # Exact signed-map correctness measured independently of permutation.
    original = verify_ff(source)
    reordered = verify_ff(candidate)
    if original["source_tensor_sha256"] != reordered["source_tensor_sha256"]:
        raise ValueError("tensor changed")
    loc = {}
    flat = []
    for level, occurrences in enumerate(layers):
        if not occurrences:
            raise ValueError("empty layer")
        used = set()
        for i in occurrences:
            if type(i) is not int or not 0 <= i < len(g) or i in loc:
                raise ValueError("occurrence")
            gate = g[i]
            w = set(gate[1:])
            if used & w:
                raise ValueError("same-layer wire alias")
            used |= w
            loc[i] = level
            flat.append(gate)
    if len(loc) != len(g) or flat != h:
        raise ValueError("flattened candidate mismatch")
    # Compare every original potentially noncommuting pair. A sufficient
    # condition for controlled-X gates is no target hits other's controls.
    edges = 0
    critical = []
    loads = [0] * width
    wire_slot = [0] * width
    for j, gate in enumerate(g):
        if gate[0] not in ("CX", "CCX"):
            raise ValueError("unsupported gate")
        predecessor = 0
        for i in range(j):
            a = g[i]
            if a[-1] in gate[1:-1] or gate[-1] in a[1:-1]:
                edges += 1
                if loc[i] >= loc[j]:
                    raise ValueError("noncommuting gate order")
                predecessor = max(predecessor, critical[i])
        critical.append(predecessor + 1)
        z = 1 + max(wire_slot[q] for q in gate[1:])
        for q in gate[1:]:
            loads[q] += 1
            wire_slot[q] = z
    depth = len(layers)
    lower = max(max(critical), max(loads))
    if depth < lower or depth > max(wire_slot):
        raise ValueError("invalid depth bounds")
    return {
        "status": "EXACT_COMMUTING_LAYER_SCHEDULE_AND_FF_MAP",
        "source_payload_sha256": original["payload_sha256"],
        "candidate_payload_sha256": reordered["payload_sha256"],
        "basis_pairs": reordered["basis_pairs"],
        "gate_count": len(g),
        "width": width,
        "scratch": reordered["resources"]["scratch"],
        "source_fixed_order_depth": max(wire_slot),
        "candidate_depth": depth,
        "critical_path_bound": max(critical),
        "wire_load_bound": max(loads),
        "combined_lower_bound": lower,
        "noncommutation_edges": edges,
        "physical_hardware_depth_claimed": False,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("candidate")
    p.add_argument("schedule")
    a = p.parse_args()
    s, sd = read(a.source)
    c, cd = read(a.candidate)
    r, rd = read(a.schedule)
    out = depth_certificate(s, c, r["layers"])
    out.update({"source_file_sha256": sd, "candidate_file_sha256": cd, "schedule_sha256": rd})
    print(json.dumps(out, indent=2, sort_keys=True))
