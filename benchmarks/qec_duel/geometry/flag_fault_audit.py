"""Exact restricted single-fault audit of ideal extraction with optional bracket flags.
Compare optimum decoder for enumerated single controlled-gate Pauli faults, with
observed check and flag readout and a separately declared perfect final syndrome.
This is not a full fault-tolerant gadget: preparation, measurement, idle and
multi-fault events are excluded and the check+flag schedule uses extra ancillas.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from balanced_checks import extra_phases, verify_layers
from css_subspace_search import basis, red
from grassl_verify import anti, verify_structure

M = (1 << 15) - 1


def audit(rows, layers, flags=False):
    verify_layers(rows, layers)
    assert not extra_phases(rows, layers)
    verify_structure(rows)
    B = basis(rows, 30)
    N = 39 if flags else 27
    core = [
        (15 + i, q, ((rows[i] >> q) & 1) | (((rows[i] >> (15 + q)) & 1) << 1))
        for L in layers
        for i, q in L
    ]
    bracket = [(15 + i, 27 + i, 1) for i in range(12)] if flags else []
    ops = bracket + core + bracket
    # The same control ancilla drives the flag bracket and stabilizer data Pauli;
    # both bracket CNOT sets commute through the ideal core and cancel (flag starts 0).
    im = [1 << i for i in range(2 * N)]
    groups = defaultdict(Counter)
    observed_only = defaultdict(Counter)
    Counter()
    tot = 0
    for a, q, P in reversed(ops):
        u = [im[a], im[q], im[N + a], im[N + q]]
        for mask in range(1, 16):
            e = 0
            for k, x in enumerate(u):
                if mask >> k & 1:
                    e ^= x
            obs = (e >> (N + 15)) & 4095
            flag = (e >> 27) & 4095 if flags else 0
            data = (e & M) | (((e >> N) & M) << 15)
            syn = sum(anti(data, g) << i for i, g in enumerate(rows))
            cls = red(data, B)
            groups[obs, flag, syn][cls] += 1
            observed_only[obs, flag][cls] += 1
            tot += 1
        olda, oldq, oldaz, oldz = im[a], im[q], im[N + a], im[N + q]
        im[a] = olda ^ (oldq if P & 1 else 0) ^ (oldz if P & 2 else 0)
        if P & 2:
            im[q] = oldq ^ oldaz
        if P & 1:
            im[N + q] = oldz ^ oldaz

    # Exact optimal decisions for uniformly distributed faults. Include zero-error no-fault outcome forced to identity for all-zero readout.
    def errors(g, zero):
        fail = 0
        for k, cs in g.items():
            count = sum(cs.values())
            success = cs[0] if k == zero else max(cs.values())
            fail += count - success
        return fail

    fl = errors(groups, (0, 0, 0))
    fo = errors(observed_only, (0, 0))
    assert tot == 15 * len(ops)
    return {
        "flags": flags,
        "extra_ancillas": 12 if flags else 0,
        "total_ancillas": N - 15,
        "controlled_gate_count": len(ops),
        "data_interaction_layers": len(layers),
        "total_controlled_gate_layers": len(layers) + (2 if flags else 0),
        "single_fault_patterns": tot,
        "optimal_failures_observed_only": fo,
        "optimal_logical_failures_with_ideal_final_syndrome": fl,
        "first_order_coefficient_with_ideal_final_syndrome": fl / 15,
        "syndrome_observation_groups": len(groups),
        "scope": "uniform single nonidentity 2qubit Pauli after one ideal controlled gate; exact conditional MAP by same enumerated channel; no-fault all-zero decision forced identity; perfect final syndrome separately granted; no prep/readout/idle/multiple faults, not hardware threshold",
    }


if __name__ == "__main__":
    old = json.loads(Path("prior-parity-schedule.json").read_text())
    new = json.loads(Path("parity-schedule.json").read_text())
    f = json.loads(Path("fault-schedule-portfolio.json").read_text())
    a = f["prior"]["selected"]["schedule"]
    b = f["new"]["selected"]["schedule"]
    out = {}
    for name, rows, L in [("prior", old["basis"], a), ("new", new["basis"], b)]:
        for flags in (False, True):
            k = name + ("_flagged" if flags else "_unflagged")
            out[k] = audit(rows, L, flags)
            print(k, out[k], flush=True)
    Path("flag-fault-audit.json").write_text(json.dumps(out, indent=2) + "\n")
