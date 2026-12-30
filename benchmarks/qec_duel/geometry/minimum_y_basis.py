"""Minimum-Y independent stabilizer basis at fixed minimum support and data degree."""

import json
from pathlib import Path

import numpy as np
from balanced_checks import degrees, edge_coloring, support
from css_subspace_search import basis
from elementary_temporal import search
from grassl_verify import verify_structure
from parity_schedule import solve
from scipy.optimize import Bounds, LinearConstraint, milp
from signed_schedule import verify


def optimize(rows, degree_cap=None):
    span = verify_structure(rows)
    w = min(support(x).bit_count() for x in span if x)
    pool = sorted(x for x in span if support(x).bit_count() == w)
    y = lambda x: ((x & 32767) & (x >> 15)).bit_count()
    costs = np.array([y(x) for x in pool])
    W = np.array([[bool(support(x) & (1 << j)) for x in pool] for j in range(15)], dtype=int)
    maxdegree = (12 * w + 14) // 15 if degree_cap is None else degree_cap
    constraints = [
        LinearConstraint(np.ones((1, len(pool))), 12, 12),
        LinearConstraint(W, 0, maxdegree),
    ]
    for cut in range(2000):
        r = milp(
            costs,
            integrality=np.ones(len(pool)),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"time_limit": 10, "mip_rel_gap": 0},
        )
        if not r.success:
            raise RuntimeError(r.message)
        chosen = np.flatnonzero(r.x > 0.5)
        out = [pool[i] for i in chosen]
        rank = len(basis(out, 30))
        if rank == 12:
            assert (
                verify_structure(out) == span and len(out) == 12 and max(degrees(out)) <= maxdegree
            )
            assert (
                abs(sum(y(x) for x in out) - r.fun) < 1e-8 and abs(r.fun - r.mip_dual_bound) < 1e-8
            )
            return out, {
                "before_y": sum(y(x) for x in rows),
                "after_y": sum(y(x) for x in out),
                "solver_lower_bound": float(r.mip_dual_bound),
                "minimum_weight": w,
                "degree_cap": maxdegree,
                "max_data_degree": int(max(degrees(out))),
                "rank_cuts": cut,
                "minimum_weight_pool": len(pool),
            }
        v = np.zeros(len(pool))
        v[chosen] = 1
        constraints.append(LinearConstraint(v, 0, rank))
    raise RuntimeError("rank-cut cap")


def portfolio(rows, count=20):
    out = []
    initial = edge_coloring(rows)
    for i in range(count):
        seed = 261226 + i
        s = solve(
            rows, initial, 7, 3, seed=seed, randomize=True, excluded=[x["schedule"] for x in out]
        )
        if s.get("phase_corrections") == 0:
            L = s["layers"]
            out.append({"seed": seed, "schedule": L, "proof": verify(rows, L, [])})
    if not out:
        raise RuntimeError("no ideal-equivalent schedule")
    return {"all": out, "selected": out[0], "attempts": count}


if __name__ == "__main__":
    d = Path(__file__).parent
    a = json.loads((d / "parity-schedule.json").read_text())
    b = json.loads((d / "higher-order-independent.json").read_text())
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--degree-cap", type=int)
    args = parser.parse_args()
    result = {}
    for name, basis0 in [("preceding", a["basis"]), ("higher_order", b["basis"])]:
        rows, proof = optimize(basis0, args.degree_cap)
        print(name, proof, flush=True)
        p = portfolio(rows)
        print("schedules", len(p["all"]), flush=True)
        r = search(rows, p)
        result[name] = {"basis": rows, "certificate": proof, "portfolio": p, "study": r}
        (
            d
            / (
                "minimum-y-basis.json"
                if args.degree_cap is None
                else f"minimum-y-basis-degree{args.degree_cap}.json"
            )
        ).write_text(json.dumps(result, separators=(",", ":")) + "\n")
