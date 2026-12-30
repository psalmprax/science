"""Exact optimal bipartite interaction edge coloring per CSS axis separately.

Each color is conflict-free matching of data/check ancilla. X and Z rounds
are separate, no claim of mixed-ancilla fault propagation equivalence.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def color(rows):
    n = 64
    real = Counter((i, q) for i, m in enumerate(rows) for q in range(n) if m >> q & 1)
    left = [0] * n
    right = [0] * n
    for (i, q), v in real.items():
        left[i] += v
        right[q] += v
    delta = max(max(left), max(right))
    edges = Counter(real)
    # Pad the bipartite graph to Delta-regular with dummy multiedges.
    for i in range(n):
        while left[i] < delta:
            q = next(j for j in range(n) if right[j] < delta)
            v = min(delta - left[i], delta - right[q])
            edges[i, q] += v
            left[i] += v
            right[q] += v
    assert min(left) == max(left) == min(right) == max(right) == delta
    layers = []
    for _ in range(delta):
        match = {}

        def dfs(i, seen):
            for q in range(n):
                if not edges[i, q] or q in seen:
                    continue
                seen.add(q)
                if q not in match or dfs(match[q], seen):
                    match[q] = i
                    return True
            return False

        for i in range(n):
            assert dfs(i, set())
        assert len(match) == n
        layer = []
        for q, i in sorted(match.items()):
            edges[i, q] -= 1
            if real[i, q]:
                real[i, q] -= 1
                layer.append([i, q])
        layers.append(layer)
    assert not any(real.values()) and not any(edges.values())
    assert all(len({i for i, q in l}) == len({q for i, q in l}) == len(l) for l in layers)
    assert sum(map(len, layers)) == sum(m.bit_count() for m in rows)
    return layers


def run(source):
    d = json.loads(source.read_text())
    out = {}
    for phase in ("old", "new"):
        layers = {}
        for axis in ("X", "Z"):
            rows = list(map(int, d["proof"][axis][phase + "_basis"]))
            layers[axis] = color(rows)
        out[phase] = {
            "separate_axis_cnot_layers": sum(map(len, layers.values())),
            "X_layers": len(layers["X"]),
            "Z_layers": len(layers["Z"]),
            "layers": layers,
        }
    return {
        "schema": "apedp.qec64-r5-separate-check-schedules/v1",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "schedules": out,
        "scope": "Exact conflict-free per-axis CNOT edge colorings, minimal layers per bipartite graph, X and Z kept separate. No mixed-axis interaction-order or real fault-tolerance claim.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(json.dumps(run(a.source), indent=2) + "\n")
