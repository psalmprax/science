"""Two noisy extraction rounds + optional perfect terminal syndrome audit.
Enumerate 0/1/2 faults at distinct physical locations with independent identical
location probability p and uniform nonidentity Pauli per gate/idle/prep, readout flip.
Tail probability of >=3 faults rigorously bounds omitted mass. No hardware claim.
"""

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from balanced_checks import extra_phases, verify_layers
from css_subspace_search import basis, red
from grassl_verify import anti, verify_structure

M = (1 << 15) - 1
N = 27


def first_round_locations(rows, layers):
    verify_layers(rows, layers)
    assert not extra_phases(rows, layers)
    locations = []
    im = [1 << i for i in range(2 * N)]

    def single(q, kind):
        locations.append((kind, [im[q], im[N + q], im[q] ^ im[N + q]]))

    # A measurement outcome flip is equivalent to Z just before ideal X readout.
    for a in range(15, 27):
        locations.append(("measurement_flip", [im[N + a]]))
    for L in reversed(layers):
        used = {q for i, q in L} | {15 + i for i, q in L}
        for q in range(N):
            if q not in used:
                single(q, "idle")
        for i, q in L:
            a = 15 + i
            P = ((rows[i] >> q) & 1) | (((rows[i] >> (15 + q)) & 1) << 1)
            u = [im[a], im[q], im[N + a], im[N + q]]
            vals = []
            for mask in range(1, 16):
                e = 0
                for k, x in enumerate(u):
                    if mask >> k & 1:
                        e ^= x
                vals.append(e)
            locations.append(("controlled_gate", vals))
            oa, oq, oaz, oz = im[a], im[q], im[N + a], im[N + q]
            im[a] = oa ^ (oq if P & 1 else 0) ^ (oz if P & 2 else 0)
            if P & 2:
                im[q] = oq ^ oaz
            if P & 1:
                im[N + q] = oz ^ oaz
    for q in range(15, 27):
        single(q, "ancilla_preparation")
    # Initial quantum data faults only: no re-preparation of protected data in round 2.
    for q in range(15):
        single(q, "initial_data")
    return locations


def round_events(rows, layers):
    B = basis(rows, 30)
    pivots = {r.bit_length() - 1 for r in B}
    free = [j for j in range(30) if j not in pivots]
    assert len(free) == 18

    def map_class(e):
        r = red(e, B)
        return sum(((r >> j) & 1) << i for i, j in enumerate(free))

    loc = first_round_locations(rows, layers)
    events = []
    types = []
    lid = 0
    for round_idx in (0, 1):
        for name, vals in loc:
            if round_idx == 1 and name == "initial_data":
                continue
            types.append(name)
            weight = 15 // len(vals)
            assert 15 % len(vals) == 0
            for e in vals:
                obs = (e >> (N + 15)) & 4095
                p = (e & M) | (((e >> N) & M) << 15)
                syn = sum(anti(p, r) << i for i, r in enumerate(rows))
                cls = map_class(p)
                observed = obs | (syn << 12) if round_idx == 0 else obs << 12
                # key = two noisy syndrome strings (24 bits), final true syndrome (12 bits), 18-bit stabilizer coset.
                key = observed | (syn << 24) | (cls << 36)
                events.append((lid, key, weight))
            lid += 1
    return np.array(events, dtype=np.uint64), types


def aggregate_keys(events):
    loc, key, w = events.T
    keys = [np.array([0], dtype=np.uint64), key]
    order = [np.array([0], dtype=np.uint8), np.ones(len(key), dtype=np.uint8)]
    weights = [np.array([1], dtype=np.int64), w.astype(np.int64)]
    # Vectorized, bounded-memory enumeration of all unordered distinct-location pairs.
    pair_count = 0
    for a in range(0, len(key), 128):
        ix = np.arange(a, min(a + 128, len(key)))[:, None]
        j = np.arange(len(key))[None, :]
        ok = (j > ix) & (loc[j] != loc[ix])
        keys.append((key[ix] ^ key[j])[ok])
        weights.append((w[ix] * w[j])[ok].astype(np.int64))
        order.append(np.full(int(ok.sum()), 2, dtype=np.uint8))
        pair_count += int(ok.sum())
    k = np.concatenate(keys)
    f = np.concatenate(order)
    v = np.concatenate(weights)
    unique, inv = np.unique(k, return_inverse=True)
    hist = np.zeros((3, len(unique)), dtype=np.int64)
    for i in range(3):
        np.add.at(hist[i], inv[f == i], v[f == i])
    return unique, hist, pair_count


def channel_bound(k, h, L, p, final):
    # Scale by the shared mass of two locations and denominators 15^2.
    a, b = p.numerator, p.denominator
    mass = (15 * (b - a)) ** 2 * h[0] + 15 * a * (b - a) * h[1] + a * a * h[2]
    obs = k & ((1 << (36 if final else 24)) - 1)
    unique, inv = np.unique(obs, return_inverse=True)
    m = np.zeros(len(unique), dtype=np.int64)
    np.maximum.at(m, inv, mass)
    # If no syndrome information whatsoever, force identity correction to preserve no fault.
    identity = np.where(k == 0)[0]
    m[np.where(unique == 0)[0][0]] = mass[identity[0]]
    fail = int(mass.sum() - m.sum())
    total = int(mass.sum())
    scale = Fraction((b - a) ** (L - 2), 225 * b**L)
    low = fail * scale
    tail = 1 - total * scale
    assert tail >= 0
    # Cross-check total of exact zero/one/two location masses.
    exact_seen = sum(Fraction(math.comb(L, i)) * p**i * (1 - p) ** (L - i) for i in range(3))
    assert total * scale == exact_seen
    return {
        "p_location": float(p),
        "failure_lower": float(low),
        "failure_upper": float(low + tail),
        "omitted_ge3_fault_mass": float(tail),
        "observed_with_perfect_terminal_syndrome": final,
    }


def single_opt(events, final):
    _, k, w = events.T
    k, inv = np.unique(k, return_inverse=True)
    m = np.zeros(len(k), dtype=np.int64)
    np.add.at(m, inv, w.astype(np.int64))
    obs = k & ((1 << (36 if final else 24)) - 1)
    uniq, iv = np.unique(obs, return_inverse=True)
    maxs = np.zeros(len(uniq), dtype=np.int64)
    np.maximum.at(maxs, iv, m)
    z = np.where(uniq == 0)[0]
    if len(z):
        maxs[z[0]] = m[k == 0][0] if np.any(k == 0) else 0
    return {
        "failure_coefficient_per_location": float(Fraction(int(m.sum() - maxs.sum()), 15)),
        "weighted_failures": int(m.sum() - maxs.sum()),
        "final_syndrome": final,
    }


def assess(rows, layers):
    verify_structure(rows)
    events, types = round_events(rows, layers)
    h1 = single_opt(events, False)
    h2 = single_opt(events, True)
    k, h, pair_count = aggregate_keys(events)
    L = len(types)
    from collections import Counter

    assert (
        int(h[0].sum()) == 1
        and int(h[1].sum()) == 15 * L
        and int(h[2].sum()) == 225 * math.comb(L, 2)
    )
    return {
        "locations": L,
        "locations_by_type": dict(Counter(types)),
        "single_event_patterns": len(events),
        "distinct_location_two_event_patterns": pair_count,
        "unique_event_classes": len(k),
        "single_observed_only": h1,
        "single_perfect_terminal": h2,
        "bounds": [
            channel_bound(k, h, L, p, f)
            for p in (Fraction(1, 100000), Fraction(1, 10000))
            for f in (False, True)
        ],
        "scope": "Two noisy extraction rounds, uniform per-location fault p; gate 15 Pauli types, prep/idle/data 3, readout 1; faults at distinct locations, exact MAP on 0/1/2 faults; rigorous >=3 tail; no decoder implementation or hardware claim; ideal terminal syndrome optionally granted",
    }


if __name__ == "__main__":
    import argparse

    q = argparse.ArgumentParser()
    q.add_argument("--candidate", type=Path)
    q.add_argument("--out", type=Path, default=Path("repeated-fault-audit.json"))
    a = q.parse_args()
    d = json.loads(Path("fault-schedule-portfolio.json").read_text())
    o = json.loads(Path("prior-parity-schedule.json").read_text())
    n = json.loads(Path("parity-schedule.json").read_text())
    result = {}
    for k, rows in [("prior", o["basis"]), ("new", n["basis"])]:
        result[k] = assess(rows, d[k]["selected"]["schedule"])
        print(k, result[k], flush=True)
    if a.candidate:
        x = json.loads(a.candidate.read_text())
        result["higher_order"] = assess(x["basis"], x["fault_portfolio"]["selected"]["schedule"])
        print("higher_order", result["higher_order"], flush=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
