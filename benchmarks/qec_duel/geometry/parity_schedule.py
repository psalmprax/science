"""Optimize ideal controlled-Pauli syndrome-layer order with commutation-phase accounting.
No circuit-level fault-tolerance assertion. OR-Tools CP-SAT is an optional research dependency.
"""

import argparse
import itertools
import json
from pathlib import Path

from balanced_checks import extra_phases, support, verify_layers
from ortools.sat.python import cp_model

M = (1 << 15) - 1


def solve(rows, initial, depth, seconds, seed=20261226, randomize=False, excluded=()):
    model = cp_model.CpModel()
    T = {
        (i, j): model.NewIntVar(0, depth - 1, f"t_{i}_{j}")
        for i, r in enumerate(rows)
        for j in range(15)
        if support(r) >> j & 1
    }
    for i in range(len(rows)):
        model.AddAllDifferent([v for (k, j), v in T.items() if k == i])
    for j in range(15):
        model.AddAllDifferent([v for (k, q), v in T.items() if q == j])
    c = []
    for i, j in itertools.combinations(range(len(rows)), 2):
        x, z = rows[i] & M, rows[i] >> 15
        a, b = rows[j] & M, rows[j] >> 15
        anti = (x & b) ^ (z & a)
        if not anti:
            continue
        assert anti.bit_count() % 2 == 0
        orders = []
        for q in range(15):
            if anti >> q & 1:
                o = model.NewBoolVar(f"o_{i}_{j}_{q}")
                model.Add(T[i, q] > T[j, q]).OnlyEnforceIf(o)
                model.Add(T[i, q] < T[j, q]).OnlyEnforceIf(o.Not())
                orders.append(o)
        b = model.NewBoolVar(f"phase_{i}_{j}")
        model.AddBoolXOr([*orders, b.Not()])
        c.append(b)
    model.Minimize(sum(c))
    for schedule in excluded:
        lookup = {tuple(e): k for k, L in enumerate(schedule) for e in L}
        model.AddForbiddenAssignments(list(T.values()), [[lookup[e] for e in T]])
    times = {tuple(edge): k for k, L in enumerate(initial) for edge in L}
    for edge, v in T.items():
        model.AddHint(v, times[edge])
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = seconds
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = seed
    solver.parameters.randomize_search = randomize
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "status": solver.StatusName(status),
            "depth": depth,
            "wall_s": solver.WallTime(),
            "objective_bound": solver.BestObjectiveBound(),
        }
    layers = [[] for _ in range(depth)]
    for e, v in T.items():
        layers[solver.Value(v)].append(e)
    verify_layers(rows, layers)
    corr = extra_phases(rows, layers)
    assert len(corr) == round(solver.ObjectiveValue())
    return {
        "status": solver.StatusName(status),
        "depth": depth,
        "phase_corrections": len(corr),
        "phase_pairs": corr,
        "best_objective_bound": solver.BestObjectiveBound(),
        "wall_s": solver.WallTime(),
        "layers": layers,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=30)
    a = p.parse_args()
    d = json.loads(Path("balanced-checks.json").read_text())
    rows = d["new_basis"]
    out = []
    for dep in (7, 8, 9):
        r = solve(rows, d["new_layers"], dep, a.seconds)
        out.append(r)
        print({k: v for k, v in r.items() if k != "layers"}, flush=True)
        if r.get("phase_corrections") == 0:
            break
    Path("parity-schedule.json").write_text(
        json.dumps(
            {
                "basis": rows,
                "schedules": out,
                "scope": "ideal syndrome extraction scheduling; no hardware fault tolerance or correction cycles",
            },
            indent=2,
        )
        + "\n"
    )
