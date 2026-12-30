"""Independent basis-change and edge-coloring certificate audit."""

import argparse
import functools
import json
import operator
from collections import Counter
from pathlib import Path


def xor_basis(b, k):
    return functools.reduce(operator.xor, (v for i, v in enumerate(b) if k >> i & 1), 0)


def rank(b):
    B = {}
    for v in b:
        while v:
            p = v.bit_length() - 1
            if p not in B:
                B[p] = v
                break
            v ^= B[p]
    return len(B)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry")
    parser.add_argument("out")
    a = parser.parse_args()
    d = Path(a.geometry)
    incumbent = json.loads((d / "qec64-parity-next1112.json").read_text())
    m = json.loads((d / "qec64-r5-min-check-basis.json").read_text())
    s = json.loads((d / "qec64-r5-check-schedule.json").read_text())
    rows = []
    new = []
    for axis, source in (("X", "sx"), ("Z", "sz")):
        p = m["proof"][axis]
        orig = list(map(int, incumbent[source]))
        old = list(map(int, p["old_basis"]))
        b = list(map(int, p["new_basis"]))
        new.append(b)
        assert orig == old and rank(old) == rank(b) == len(b)
        assert [xor_basis(old, int(w)) for w in p["new_rows_in_old_basis"]] == b
        assert [xor_basis(b, int(w)) for w in p["old_rows_in_new_basis"]] == old
        for kind, basis in [("old", old), ("new", b)]:
            layers = s["schedules"][kind]["layers"][axis]
            edges = {(i, q) for i, v in enumerate(basis) for q in range(64) if v >> q & 1}
            seen = set()
            for l in layers:
                assert len({i for i, j in l}) == len({j for i, j in l}) == len(l)
                for edge in map(tuple, l):
                    assert edge not in seen
                    seen.add(edge)
            assert seen == edges
            deg = max(
                max(Counter(i for i, j in edges).values()),
                max(Counter(j for i, j in edges).values()),
            )
            assert len(layers) == deg
            rows.append(
                {
                    "axis": axis,
                    "kind": kind,
                    "basis_rank": rank(basis),
                    "interactions": len(edges),
                    "layers": len(layers),
                    "exact_same_span": True,
                }
            )
        # independently check the rank witnesses and reported minimum-support
        # sum from the provided complete enumeration histogram/rank receipt.
        hist = list(map(int, p["enumerated_weight_histogram"]))
        assert sum(hist) == (1 << len(b)) - 1
        witnesses = []
        for weight, count, r, *ww in p["span_witnesses"]:
            assert count == hist[weight] and rank(ww) == r
            assert all(xor_basis(old, w).bit_count() == weight for w in ww)
            witnesses.extend(ww)
            assert rank(witnesses) == p["cumulative_weight_span_rank"][weight]
        r = 0
        minsum = 0
        for i, k in enumerate(p["cumulative_weight_span_rank"]):
            minsum += i * (k - r)
            r = k
        assert minsum == sum(w.bit_count() for w in b) == p["minimum_support_sum"]
    assert all(not ((x & z).bit_count() & 1) for x in new[0] for z in new[1])
    for x in new[0]:
        assert all(not ((x & int(z)).bit_count() & 1) for z in incumbent["lz"])
    for z in new[1]:
        assert all(not ((z & int(x)).bit_count() & 1) for x in incumbent["lx"])
    out = {
        "rows": rows,
        "scope": "Basis equality, check edge sets, minimal fixed-graph per-axis edge coloring and enumerated rank witnesses independently audited; entire stabilizer census completeness is supplied by source-native exhaustive enumerator, not independently re-enumerated here.",
    }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
