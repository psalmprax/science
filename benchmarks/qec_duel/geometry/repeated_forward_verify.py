"""Independent forward signed-Clifford replay of every single location in one round."""

import json
from collections import Counter
from pathlib import Path

from repeated_fault_audit import first_round_locations
from signed_schedule import elementary, transform

N = 27
M = (1 << 15) - 1


def forward_locations(rows, layers):
    interactions = []
    locations = []

    def single(kind, q, at):
        locations.append((kind, at, [(1 << q, 0, 0), (0, 1 << q, 0), (1 << q, 1 << q, 1)]))

    for q in range(15):
        single("initial_data", q, 0)
    for i in range(12):
        single("ancilla_preparation", 15 + i, 0)
    for L in layers:
        used = set()
        for i, q in L:
            a = 15 + i
            used.update((a, q))
            interactions += elementary(rows[i], a, q)
            at = len(interactions)
            fault = []
            for mask in range(1, 16):
                x = ((mask & 1) << a) | (((mask >> 1) & 1) << q)
                z = (((mask >> 2) & 1) << a) | (((mask >> 3) & 1) << q)
                fault.append((x, z, 0))
            locations.append(("controlled_gate", at, fault))
        for q in range(N):
            if q not in used:
                single("idle", q, len(interactions))
    for a in range(15, 27):
        locations.append(("measurement_flip", len(interactions), [(0, 1 << a, 0)]))
    out = []
    for kind, at, vals in locations:
        v = []
        for e in vals:
            for gate in interactions[at:]:
                e = transform(e, gate)
            x, z, _ = e
            v.append(x | (z << N))
        out.append((kind, v))
    return out


def check(rows, layers):
    a = forward_locations(rows, layers)
    b = first_round_locations(rows, layers)
    key = lambda loc: Counter((kind, tuple(sorted(v))) for kind, v in loc)
    assert key(a) == key(b)
    return {
        "locations": len(a),
        "single_pauli_patterns": sum(len(v) for _, v in a),
        "all_final_pauli_masks_match": True,
    }


if __name__ == "__main__":
    x = json.loads(Path("higher-order-independent.json").read_text())
    data = check(x["basis"], x["fault_portfolio"]["selected"]["schedule"])
    print(data)
    Path("repeated-forward-verify.json").write_text(json.dumps(data, indent=2) + "\n")
