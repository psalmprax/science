"""Optimize the generator basis and exact conflict-free syndrome-interaction schedule."""

import itertools
import json
import time
from pathlib import Path

import numpy as np
from css_subspace_search import basis
from grassl_verify import verify_structure
from scipy.optimize import Bounds, LinearConstraint, milp

N = 15
M = (1 << 15) - 1


def support(x):
    return (x & M) | (x >> N)


def degrees(rows):
    return np.array([sum(bool(support(x) & (1 << j)) for x in rows) for j in range(N)])


def select_basis(g):
    span = verify_structure(g)
    w = min(support(x).bit_count() for x in span if x)
    pool = sorted(x for x in span if support(x).bit_count() == w)
    W = np.array([[int(bool(support(x) & (1 << i))) for x in pool] for i in range(N)])
    assert len(basis(pool, 30)) == 12
    # Feasibility at ceil(sum check weights / 15). Iteratively forbid each dependent selected subset by a valid rank cut.
    lower = (12 * w + N - 1) // N
    constraints = [LinearConstraint(np.ones((1, len(pool))), 12, 12), LinearConstraint(W, 0, lower)]
    cuts = 0
    start = time.monotonic()
    while cuts <= 2000:
        r = milp(
            np.zeros(len(pool)),
            integrality=np.ones(len(pool)),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"time_limit": 10},
        )
        if not r.success:
            raise RuntimeError("balanced basis not certified: " + r.message)
        idx = np.flatnonzero(r.x > 0.5)
        rows = [pool[i] for i in idx]
        rank = len(basis(rows, 30))
        assert len(rows) == 12
        if rank == 12:
            assert verify_structure(rows) == span and degrees(rows).max() == lower
            return rows, {
                "minimum_weight": w,
                "minimum_weight_pool": len(pool),
                "rank_cuts": cuts,
                "lower_bound_max_data_degree": lower,
                "achieved_max_data_degree": int(max(degrees(rows))),
                "degrees": degrees(rows).tolist(),
                "elapsed_s": time.monotonic() - start,
            }
        # The entire dependent chosen set cannot be a subset of a basis; sum selected <= rank of set is an exact valid matroid inequality.
        v = np.zeros(len(pool))
        v[idx] = 1
        constraints.append(LinearConstraint(v, 0, rank))
        cuts += 1
    raise RuntimeError("cut cap")


def edge_coloring(rows):
    # Bipartite edge coloring by regular-graph completion and perfect matchings.
    from scipy.optimize import linear_sum_assignment

    n = max(len(rows), N)
    adj = np.zeros((n, n), dtype=int)
    real = np.zeros((n, n), dtype=bool)
    for i, r in enumerate(rows):
        for j in range(N):
            if support(r) >> j & 1:
                adj[i, j] = 1
                real[i, j] = True
    delta = int(max(adj.sum(0).max(), adj.sum(1).max()))
    rd = delta - adj.sum(1)
    cd = delta - adj.sum(0)
    for i in range(n):
        for j in range(n):
            z = min(rd[i], cd[j])
            adj[i, j] += z
            rd[i] -= z
            cd[j] -= z
    assert not rd.any() and not cd.any()
    layers = []
    for _ in range(delta):
        a, b = linear_sum_assignment(np.where(adj > 0, 0, 1))
        assert np.all(adj[a, b] > 0)
        layer = []
        for i, j in zip(a, b, strict=False):
            if real[i, j]:
                layer.append((int(i), int(j)))
                real[i, j] = False
            adj[i, j] -= 1
        layers.append(layer)
    assert not real.any()
    verify_layers(rows, layers)
    return layers


def verify_layers(rows, layers):
    expected = {(i, j) for i, r in enumerate(rows) for j in range(N) if support(r) >> j & 1}
    actual = []
    for layer in layers:
        assert len({i for i, j in layer}) == len(layer) and len({j for i, j in layer}) == len(layer)
        actual.extend(tuple(x) for x in layer)
    assert len(actual) == len(set(actual)) and set(actual) == expected
    return True


def extra_phases(rows, layers):
    # Relative to measurement circuits in row order, swapping locally anticommuting controlled Pauli gates introduces CZ between their control ancillas.
    times = {tuple(e): k for k, L in enumerate(layers) for e in L}
    phases = []
    for i, j in itertools.combinations(range(len(rows)), 2):
        x, z = rows[i] & M, rows[i] >> N
        a, b = rows[j] & M, rows[j] >> N
        anti = (x & b) ^ (z & a)
        if sum(times[i, q] > times[j, q] for q in range(N) if anti >> q & 1) % 2:
            phases.append((i, j))
    return phases


def main():
    x = json.loads(Path("second-independent.json").read_text())
    g = x["selected"]["stabilizers"]
    old = x["minimum_support_basis"]
    r, stat = select_basis(g)
    L = edge_coloring(r)
    P = extra_phases(r, L)
    oldL = edge_coloring(old)
    oldP = extra_phases(old, oldL)
    out = {
        "old_basis": old,
        "old_data_degrees": degrees(old).tolist(),
        "old_max_data_degree": int(max(degrees(old))),
        "old_interaction_layers": len(oldL),
        "old_interleave_correction_pairs": oldP,
        "new_basis": r,
        "basis_certificate": stat,
        "total_support": sum(support(x).bit_count() for x in r),
        "new_interaction_layers": len(L),
        "new_layers": L,
        "interleave_correction_pairs": P,
        "scope": "Same stabilizer, ideal-syndrome schedule. Bipartite edge-color depth excludes any ancilla-ancilla correction layers and fault-tolerant gadget costs; correction pair formula accounts for relative order of anticommuting controlled Pauli factors.",
    }
    Path("balanced-checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k not in ("old_basis", "new_basis", "new_layers")})


if __name__ == "__main__":
    main()
