"""Exact enumeration for one noisy ideal controlled-Pauli extraction round.
Single fault after one two-qubit controlled Pauli (15 equally weighted Pauli types).
No prep/readout/idle/single-qubit faults, no flags, no recovery circuit noise; not a threshold.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

from balanced_checks import extra_phases, verify_layers
from grassl_verify import anti, verify_structure

M = (1 << 15) - 1
N = 27
M27 = (1 << N) - 1


def syndrome(e, rows):
    return sum(anti(e, r) << i for i, r in enumerate(rows))


def decoder(rows):
    # First minimum-weight Pauli for each syndrome, independent of candidate schedule.
    dec = {}
    for w in range(16):
        for sites in itertools.combinations(range(15), w):
            for ls in itertools.product((1, 2, 3), repeat=w):
                p = sum(
                    ((l & 1) << i) | ((l >> 1) << (15 + i)) for i, l in zip(sites, ls, strict=False)
                )
                s = syndrome(p, rows)
                if s not in dec:
                    dec[s] = p
            if len(dec) == 4096:
                return dec
    raise RuntimeError("missing syndrome")


def fault_audit(rows, layers, dec=None):
    verify_layers(rows, layers)
    assert not extra_phases(rows, layers)
    S = verify_structure(rows)
    dec = decoder(rows) if dec is None else dec
    interactions = [
        (i, q, ((rows[i] >> q) & 1) | (((rows[i] >> (15 + q)) & 1) << 1))
        for L in layers
        for i, q in L
    ]
    # Suffix signed phases are irrelevant to Pauli fault classification; masks are linear.
    image = [1 << i for i in range(2 * N)]
    counts = Counter()
    Counter()
    faults = 0
    for i, q, P in reversed(interactions):
        a = 15 + i
        u = [image[a], image[q], image[N + a], image[N + q]]
        for mask in range(1, 16):
            e = 0
            for k, x in enumerate(u):
                if mask >> k & 1:
                    e ^= x
            obs = (e >> (N + 15)) & ((1 << 12) - 1)
            p = (e & M) | (((e >> N) & M) << 15)
            r = p ^ dec[obs]
            actual = syndrome(r, rows)
            outcome = (
                "residual_syndrome" if actual else "success" if r in S else "undetected_logical"
            )
            counts[outcome] += 1
            faults += 1
            cleaned = r ^ dec[actual]
            assert syndrome(cleaned, rows) == 0
            if cleaned not in S:
                counts["logical_after_ideal_final_cleanup"] += 1
        # Update images for backward propagation across controlled-P: control X acquires target P;
        # target Pauli anticommuting with P acquires control Z.
        olda = image[a]
        oldq = image[q]
        oldz = image[N + q]
        oldaz = image[N + a]
        image[a] = olda ^ (oldq if P & 1 else 0) ^ (oldz if P & 2 else 0)
        if P & 2:
            image[q] = oldq ^ oldaz
        if P & 1:
            image[N + q] = oldz ^ oldaz
    assert faults == len(interactions) * 15
    return {
        "interactions": len(interactions),
        "layers": len(layers),
        "single_fault_patterns": faults,
        "outcomes": dict(counts),
        "failure_fraction_per_single_fault": 1 - counts["success"] / faults,
        "first_order_failure_coefficient_uniform_interaction_faults": (faults - counts["success"])
        / 15,
        "first_order_logical_coefficient_after_ideal_cleanup": counts[
            "logical_after_ideal_final_cleanup"
        ]
        / 15,
        "scope": "perfect preparation and readout, one extraction round, one Pauli fault immediately after an ideal controlled interaction; min-weight syndrome decoder; residual syndrome is not automatically a logical error; perfect final syndrome cleanup is a separate reported proxy; no repeated noisy rounds",
    }


if __name__ == "__main__":
    old = json.loads(Path("prior-parity-schedule.json").read_text())
    new = json.loads(Path("parity-schedule.json").read_text())
    L = next(s["layers"] for s in new["schedules"] if s.get("phase_corrections") == 0)
    a = fault_audit(old["basis"], old["schedule"]["layers"])
    print("prior", a, flush=True)
    b = fault_audit(new["basis"], L)
    print("new", b, flush=True)
    Path("single-fault-audit.json").write_text(json.dumps({"prior": a, "new": b}, indent=2) + "\n")
