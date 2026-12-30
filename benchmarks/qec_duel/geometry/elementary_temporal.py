"""Bounded search of two-round temporal extraction schedules with elementary S/CX/CZ faults.

Same basis and same two rounds per arm. All locations have equal independent p;
each elementary gate gets a uniformly random nonidentity Pauli on its support.
No recovery-gate, hardware timing, leakage or correlated fault claim.
"""

import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from css_subspace_search import basis, red
from grassl_verify import anti
from repeated_fault_audit import aggregate_keys, channel_bound, single_opt
from signed_schedule import elementary, transform, verify

N = 27
M = (1 << 15) - 1


def elementary_locations(rows, layers):
    """Propagate each elementary-gate fault backwards through the suffix tableau."""
    verify(rows, layers, [])
    im = [1 << i for i in range(2 * N)]
    out = []

    def single(kind, q):
        out.append((kind, [im[q], im[N + q], im[q] ^ im[N + q]]))

    for a in range(15, 27):
        out.append(("measurement_flip", [im[N + a]]))
    for layer in reversed(layers):
        used = {q for i, q in layer} | {15 + i for i, q in layer}
        for q in range(N):
            if q not in used:
                single("idle", q)
        for i, q in reversed(layer):
            for kind, a, b in reversed(elementary(rows[i], 15 + i, q)):
                if kind in ("S", "SDG"):
                    single("basis_change", b)
                    im[b] ^= im[N + b]
                else:
                    u = [im[a], im[b], im[N + a], im[N + b]]
                    out.append(
                        (
                            "two_qubit_gate",
                            [
                                u[0] * (m & 1 != 0)
                                ^ u[1] * (m & 2 != 0)
                                ^ u[2] * (m & 4 != 0)
                                ^ u[3] * (m & 8 != 0)
                                for m in range(1, 16)
                            ],
                        )
                    )
                    if kind == "CX":
                        im[a] ^= im[b]
                        im[N + b] ^= im[N + a]
                    elif kind == "CZ":
                        im[a] ^= im[N + b]
                        im[b] ^= im[N + a]
                    else:
                        raise ValueError(kind)
    for a in range(15, 27):
        single("ancilla_preparation", a)
    for q in range(15):
        single("initial_data", q)
    return out


def independent_forward(rows, layers):
    """Independent forward propagation; same event support, separate implementation."""
    gates = []
    locations = []

    def one(name, q):
        locations.append((name, len(gates), [(1 << q, 0, 0), (0, 1 << q, 0), (1 << q, 1 << q, 1)]))

    for q in range(15):
        one("initial_data", q)
    for a in range(15, 27):
        one("ancilla_preparation", a)
    for layer in layers:
        used = set()
        for i, q in layer:
            a = 15 + i
            used.update((a, q))
            for g in elementary(rows[i], a, q):
                gates.append(g)
                if g[0] in ("S", "SDG"):
                    one("basis_change", q)
                else:
                    locations.append(
                        (
                            "two_qubit_gate",
                            len(gates),
                            [
                                (
                                    ((m & 1) != 0) << a | ((m & 2) != 0) << q,
                                    ((m & 4) != 0) << a | ((m & 8) != 0) << q,
                                    0,
                                )
                                for m in range(1, 16)
                            ],
                        )
                    )
        for q in range(N):
            if q not in used:
                one("idle", q)
    for a in range(15, 27):
        locations.append(("measurement_flip", len(gates), [(0, 1 << a, 0)]))
    result = []
    for name, i, vals in locations:
        masks = []
        for v in vals:
            for g in gates[i:]:
                v = transform(v, g)
            masks.append(v[0] | (v[1] << N))
        result.append((name, masks))
    return result


def verify_forward(rows, L):
    a = elementary_locations(rows, L)
    b = independent_forward(rows, L)
    key = lambda loc: Counter((name, tuple(sorted(v))) for name, v in loc)
    assert key(a) == key(b)
    return {"locations": len(a), "patterns": sum(len(v) for _, v in a), "all_masks_match": True}


def encode_round(rows, loc, r):
    B = basis(rows, 30)
    pivots = {x.bit_length() - 1 for x in B}
    free = [j for j in range(30) if j not in pivots]
    out = []
    types = []
    for name, vals in loc:
        if r and name == "initial_data":
            continue
        lid = len(types)
        types.append(name)
        for e in vals:
            p = (e & M) | (((e >> N) & M) << 15)
            obs = (e >> (N + 15)) & 4095
            syn = sum(anti(p, s) << j for j, s in enumerate(rows))
            rem = red(p, B)
            cls = sum(((rem >> j) & 1) << i for i, j in enumerate(free))
            k = (obs | (syn << 12) if not r else obs << 12) | (syn << 24) | (cls << 36)
            out.append((lid, k, 15 // len(vals)))
    return np.array(out, dtype=np.uint64), types


def combine(a, b):
    e, t = a
    f, u = b
    f = f.copy()
    f[:, 0] += len(t)
    return np.concatenate([e, f]), t + u


def exact(events, types):
    k, h, count = aggregate_keys(events)
    L = len(types)
    assert h[0].sum() == 1 and h[1].sum() == 15 * L and h[2].sum() == 225 * math.comb(L, 2)
    return {
        "locations": L,
        "locations_by_type": dict(Counter(types)),
        "single_event_patterns": len(events),
        "two_event_patterns": count,
        "first_order_observed": single_opt(events, False),
        "first_order_terminal": single_opt(events, True),
        "bounds": [
            channel_bound(k, h, L, p, f)
            for p in (Fraction(1, 1000000), Fraction(1, 100000), Fraction(1, 10000))
            for f in (False, True)
        ],
    }


def search(rows, portfolio, shortlist=8):
    schedules = {x["seed"]: x["schedule"] for x in portfolio["all"]}
    old = portfolio["selected"]["seed"]
    assert old in schedules
    loc = {seed: elementary_locations(rows, L) for seed, L in schedules.items()}
    encoded = {seed: [encode_round(rows, l, r) for r in (0, 1)] for seed, l in loc.items()}
    ranks = []
    for a in sorted(schedules):
        for b in sorted(schedules):
            e, _ = combine(encoded[a][0], encoded[b][1])
            ranks.append(
                {
                    "seeds": [a, b],
                    "observed": single_opt(e, False)["weighted_failures"],
                    "terminal": single_opt(e, True)["weighted_failures"],
                }
            )
    ranks.sort(key=lambda x: (x["terminal"], x["observed"], x["seeds"]))
    # Equal fixed screening budget. Include original baseline and best static schedule,
    # then compare exact two-fault mass on first-order shortlist.
    static = next(x for x in ranks if x["seeds"][0] == x["seeds"][1])
    selected = {(old, old), tuple(static["seeds"])}
    selected.update(tuple(x["seeds"]) for x in ranks[:shortlist])
    assessed = []
    for a, b in sorted(selected):
        e, t = combine(encoded[a][0], encoded[b][1])
        v = exact(e, t)
        v.update(seeds=[a, b])
        assessed.append(v)
        print(
            "exact",
            a,
            b,
            v["first_order_observed"]["weighted_failures"],
            v["bounds"][2]["failure_lower"],
            v["bounds"][3]["failure_lower"],
            flush=True,
        )
    by_obs = min(
        assessed,
        key=lambda x: (
            x["bounds"][2]["failure_upper"],
            x["bounds"][3]["failure_upper"],
            x["seeds"],
        ),
    )
    by_terminal = min(
        assessed,
        key=lambda x: (
            x["bounds"][3]["failure_upper"],
            x["bounds"][2]["failure_upper"],
            x["seeds"],
        ),
    )
    verify_seeds = set(by_obs["seeds"] + by_terminal["seeds"] + [old])
    return {
        "schedule_count": len(schedules),
        "pairs_screened": len(ranks),
        "first_order_shortlist": shortlist,
        "screen": ranks,
        "exact_finalists": assessed,
        "baseline": next(x for x in assessed if x["seeds"] == [old, old]),
        "best_observed": by_obs,
        "best_terminal": by_terminal,
        "independent_forward": {
            s: verify_forward(rows, schedules[s]) for s in sorted(verify_seeds)
        },
    }


if __name__ == "__main__":
    d = Path(__file__).parent
    old = json.loads((d / "parity-schedule.json").read_text())
    p = json.loads((d / "fault-schedule-portfolio.json").read_text())
    new = json.loads((d / "higher-order-independent.json").read_text())
    result = {}
    for name, rows, portfolio in [
        ("preceding", old["basis"], p["new"]),
        ("higher_order", new["basis"], new["fault_portfolio"]),
    ]:
        print(name, flush=True)
        result[name] = search(rows, portfolio)
        (d / "elementary-temporal.json").write_text(
            json.dumps(result, separators=(",", ":")) + "\n"
        )
