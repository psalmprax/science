"""Parity-constrained CSS combined CNOT extraction schedule search."""

import argparse
import itertools
import json
from pathlib import Path

from ortools.sat.python import cp_model

D = Path(__file__).parent


def schedule_checks(x, z, layers):
    rows = x + z
    edges = {(i, q) for i, r in enumerate(rows) for q in range(64) if r >> q & 1}
    at = {tuple(e): k for k, L in enumerate(layers) for e in L}
    if set(at) != edges or sum(map(len, layers)) != len(edges):
        raise ValueError("missing or duplicate interactions")
    for L in layers:
        if len({i for i, q in L}) != len(L) or len({q for i, q in L}) != len(L):
            raise ValueError("conflict")
    for i, a in enumerate(x):
        for j, b in enumerate(z, start=len(x)):
            q = [k for k in range(64) if (a & b) & (1 << k)]
            if sum(at[i, k] > at[j, k] for k in q) % 2:
                raise ValueError("ancilla cross-CNOT parity")

    # Independently propagate the full 254 binary Pauli generators through
    # actual CNOTs, comparing to X-check then Z-check sequential extraction.
    def tableau(seq):
        n = 64 + len(rows)
        xx = [1 << i for i in range(n)]
        zz = xx.copy()
        for i, q in seq:
            c, t = (64 + i, q) if i < len(x) else (q, 64 + i)
            xx[c] ^= xx[t]
            zz[t] ^= zz[c]
        # These are suffix-composed generator masks for reversed operation order.
        return xx, zz

    seq = [(i, q) for i, r in enumerate(rows) for q in range(64) if r >> q & 1]
    direct = [tuple(e) for L in layers for e in L]
    if tableau(list(reversed(seq))) != tableau(list(reversed(direct))):
        raise ValueError("independent Clifford tableau mismatch")
    return {
        "cnot_layers": len(layers),
        "interactions": len(edges),
        "checked_binary_pauli_generators": 2 * (64 + len(rows)),
        "extra_ancilla_cnot_parity_zero": True,
    }


def solve(x, z, depth, seconds, seed=261226):
    rows = x + z
    model = cp_model.CpModel()
    t = {
        (i, q): model.new_int_var(0, depth - 1, f"t{i}_{q}")
        for i, r in enumerate(rows)
        for q in range(64)
        if r >> q & 1
    }
    for i, r in enumerate(rows):
        model.add_all_different([t[i, q] for q in range(64) if r >> q & 1])
    for q in range(64):
        v = [t[i, q] for i, r in enumerate(rows) if r >> q & 1]
        if v:
            model.add_all_different(v)
    for i, a in enumerate(x):
        for j, b in enumerate(z, start=len(x)):
            overlap = a & b
            if not overlap:
                continue
            bits = []
            for q in range(64):
                if not overlap >> q & 1:
                    continue
                v = model.new_bool_var(f"v{i}_{j}_{q}")
                model.add(t[i, q] > t[j, q]).only_enforce_if(v)
                model.add(t[i, q] < t[j, q]).only_enforce_if(v.Not())
                bits.append(v)
            # Even crossings needed relative to separated X then Z order.
            model.add_bool_xor([*bits, True])
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = seconds
    s.parameters.num_search_workers = 8
    s.parameters.random_seed = seed
    r = s.solve(model)
    result = {"depth": depth, "status": s.status_name(r), "wall_seconds": s.wall_time}
    if r in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        L = [[] for _ in range(depth)]
        for p, v in t.items():
            L[s.value(v)].append(list(p))
        result["layers"] = L
        result["proof"] = schedule_checks(x, z, L)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--incumbent", action="store_true")
    a = p.parse_args()
    if a.incumbent:
        lengths = [9] * 6 + [10]
        bs = []
        k = 0
        for m in lengths:
            bs.append(list(range(k, k + m)))
            k += m
        x = [sum(1 << q for q in a + b) for a, b in itertools.pairwise(bs)]
        z = [(1 << i) | (1 << j) for b in bs for i, j in itertools.pairwise(b)]
        r = solve(x, z, 19, a.seconds)
        print(r["status"], r.get("proof"))
        (D / "incumbent-interleave-schedule.json").write_text(
            json.dumps(
                {
                    "arms": [r],
                    "source_incumbent_basis": {
                        "x_checks": [str(m) for m in x],
                        "z_checks": [str(m) for m in z],
                    },
                    "scope": "Matched parity-zero combined schedule search of previous rectangular 64/1 code.",
                },
                indent=2,
            )
            + "\n"
        )
    else:
        d = json.loads((D / "cyclic-extraction-basis.json").read_text())
        x = list(map(int, d["x_checks"]))
        z = list(map(int, d["z_checks"]))
        out = []
        for depth in (21, 19, 17, 15):
            r = solve(x, z, depth, a.seconds)
            out.append(r)
            print(depth, r["status"], r.get("proof"), flush=True)
            (D / "cyclic-interleave-schedule.json").write_text(
                json.dumps(
                    {
                        "arms": out,
                        "source_balanced_basis": {
                            "x_checks": d["x_checks"],
                            "z_checks": d["z_checks"],
                        },
                        "scope": "Actual disjoint CNOT layers with even pair parity and independent binary Clifford tableau equality; bounded solver, not infeasibility from UNKNOWN",
                    },
                    indent=2,
                )
                + "\n"
            )
