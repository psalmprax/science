"""Independent signed-Pauli tableau equivalence for ideal syndrome extraction."""

import json
from pathlib import Path

from balanced_checks import verify_layers


def transform(v, gate):
    x, z, p = v
    kind, a, b = gate
    if kind == "CX":
        x ^= ((x >> a) & 1) << b
        z ^= ((z >> b) & 1) << a
    elif kind == "CZ":
        u = (x >> a) & 1
        w = (x >> b) & 1
        p += 2 * u * w
        z ^= (u << b) | (w << a)
    elif kind == "S":
        u = (x >> b) & 1
        p += u
        z ^= u << b
    elif kind == "SDG":
        u = (x >> b) & 1
        p -= u
        z ^= u << b
    else:
        raise ValueError(gate)
    return x, z, p % 4


def elementary(row, ancilla, data):
    x = (row >> data) & 1
    z = (row >> (15 + data)) & 1
    if x and z:
        return [("SDG", -1, data), ("CX", ancilla, data), ("S", -1, data)]
    if x:
        return [("CX", ancilla, data)]
    if z:
        return [("CZ", ancilla, data)]
    raise ValueError("unsupported identity interaction")


def tableau(gates, n=27):
    rows = []
    for q in range(n):
        for v in [(1 << q, 0, 0), (0, 1 << q, 0)]:
            for gate in gates:
                v = transform(v, gate)
            rows.append(v)
    return rows


def verify(rows, layers, correction_pairs):
    verify_layers(rows, layers)
    original = [
        g
        for i, r in enumerate(rows)
        for q in range(15)
        if ((r | (r >> 15)) >> q) & 1
        for g in elementary(r, 15 + i, q)
    ]
    new = [g for L in layers for i, q in L for g in elementary(rows[i], 15 + i, q)] + [
        ("CZ", 15 + i, 15 + j) for i, j in correction_pairs
    ]
    if tableau(original) != tableau(new):
        raise ValueError("signed tableau mismatch")
    return {
        "checked_signed_pauli_generators": 54,
        "sequential_elementary_gate_count": len(original),
        "scheduled_elementary_gate_count": len(new),
        "check_data_interactions": sum(map(len, layers)),
        "ancilla_correction_cz": len(correction_pairs),
        "interaction_layers": len(layers),
        "exact_ideal_clifford_equivalent_up_to_global_phase": True,
    }


if __name__ == "__main__":
    d = json.loads(Path("balanced-checks.json").read_text())
    print("initial", verify(d["new_basis"], d["new_layers"], d["interleave_correction_pairs"]))
    p = Path("parity-schedule.json")
    if p.exists():
        r = json.loads(p.read_text())
        out = [
            verify(r["basis"], s["layers"], s["phase_pairs"])
            for s in r["schedules"]
            if "layers" in s
        ]
        print(out)
        Path("signed-schedule.json").write_text(json.dumps(out, indent=2) + "\n")
