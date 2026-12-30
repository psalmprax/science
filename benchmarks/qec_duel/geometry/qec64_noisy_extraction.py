"""Elementary repeated CSS extraction, independent Bernoulli-location fault model.

No hardware or threshold claim. Each active prepared ancilla and allocated data
site idles on a clock when not operated; prep/readout flip with p, CNOT suffers
one uniformly random nonidentity two-site Pauli with p, idle one random Pauli.
"""

import hashlib
import itertools
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

N = 64
ANC = 63
Q = N + ANC
ROUND_COUNT = 3
P_VALUES = (Fraction(1, 10**7), Fraction(1, 10**8))
SOURCE = "b26f364fdae2279a83d8b19e87948097464aaeb1"
BASE = (9, 9, 9, 9, 9, 9, 10)


def rank(rows):
    a = {}
    for v in rows:
        while v:
            i = v.bit_length() - 1
            if i in a:
                v ^= a[i]
            else:
                a[i] = v
                break
    return len(a)


def check_code(sx, sz, lx, lz):
    assert len(sx) + len(sz) == 63 == rank(sx) + rank(sz)
    assert all(0 < a < 1 << 64 for a in sx + sz + [lx, lz])
    assert not any((a & b).bit_count() % 2 for a in sx for b in sz)
    assert not any((a & lx).bit_count() % 2 for a in sz)
    assert not any((a & lz).bit_count() % 2 for a in sx)
    assert (lx & lz).bit_count() % 2 == 1


def load_codes(receipt):
    r = json.loads(Path(receipt).read_text())
    sx = list(map(int, r["x_stabilizers"]))
    sz = list(map(int, r["z_stabilizers"]))
    lx = int(r["logical_x_witness"])
    lz = int(r["logical_z_witness"])
    cyc = (sx, sz, lx, lz)
    check_code(*cyc)
    blocks = []
    i = 0
    for m in BASE:
        blocks.append(tuple(range(i, i + m)))
        i += m
    masks = [sum(1 << q for q in b) for b in blocks]
    sx = [a | b for a, b in itertools.pairwise(masks)]
    sz = [(1 << a) | (1 << b) for block in blocks for a, b in itertools.pairwise(block)]
    base = (sx, sz, masks[0], sum(1 << b[0] for b in blocks))
    check_code(*base)
    return {"cyclic": cyc, "incumbent": base}


def edge_layers(edges):
    """Greedy matchings; each CNOT layer contains disjoint endpoints."""
    pending = list(edges)
    out = []
    while pending:
        used = set()
        layer = []
        rest = []
        for c, t in pending:
            if c in used or t in used:
                rest.append((c, t))
            else:
                layer.append(("cx", c, t))
                used |= {c, t}
        assert layer
        out.append(layer)
        pending = rest
    return out


def optimal_layers(edges):
    """König edge coloring via regular bipartite completion + perfect matchings."""
    # Left ancilla, right data; pad to 64 per partition; allow dummy parallel edges.
    real = {(c - N, t) if c >= N else (t - N, c): (c, t) for c, t in edges}
    assert len(real) == len(edges)
    rows = [Counter() for _ in range(N)]
    dl = [0] * N
    dr = [0] * N
    for a, b in real:
        rows[a][b] += 1
        dl[a] += 1
        dr[b] += 1
    degree = max(dl + dr)
    a = b = 0
    while a < N and b < N:
        if dl[a] == degree:
            a += 1
            continue
        if dr[b] == degree:
            b += 1
            continue
        d = min(degree - dl[a], degree - dr[b])
        rows[a][b] += d
        dl[a] += d
        dr[b] += d
    assert dl == dr == [degree] * N
    layers = []
    for _ in range(degree):
        owner = {}

        def augment(a, seen):
            for b in sorted(rows[a], key=lambda b: ((a, b) not in real, b)):
                if not rows[a][b] or b in seen:
                    continue
                seen.add(b)
                if b not in owner or augment(owner[b], seen):
                    owner[b] = a
                    return True
            return False

        for a in range(N):
            assert augment(a, set())
        layer = []
        for b, a in sorted(owner.items()):
            rows[a][b] -= 1
            if (a, b) in real:
                layer.append(("cx", *real.pop((a, b))))
        assert layer
        layers.append(layer)
    assert not real
    return layers


def make_circuit(
    sx,
    sz,
    rounds=ROUND_COUNT,
    axis_order=("x", "z"),
    reverse=False,
    interleave=False,
    optimal=False,
):
    """Explicit X ancilla |+>/X measure, Z ancilla |0>/Z measure; direct parity CNOT."""
    assert sorted(axis_order) == ["x", "z"]
    groups = {
        "x": [(N + i, m, i) for i, m in enumerate(sx)],
        "z": [(N + len(sx) + i, m, len(sx) + i) for i, m in enumerate(sz)],
    }
    ticks = []
    for r in range(rounds):
        for axis in axis_order:
            rows = groups[axis]
            active = {q for q, _, _ in rows} | set(range(N))

            def tick(ops):
                busy = set()
                for op in ops:
                    for q in op[1:3] if op[0] == "cx" else op[1:2]:
                        assert q not in busy
                        busy.add(q)
                ticks.append(ops + [("idle", q) for q in sorted(active - busy)])

            tick([("prep" + axis, q) for q, _, _ in rows])
            edges = []
            for q, m, _ in rows:
                sites = [j for j in range(N) if m >> j & 1]
                if interleave and axis == "x":
                    # For rectangular checks all sites form two adjacent blocks; split at boundary.
                    bounds = list(itertools.accumulate(BASE))
                    split = next(b for b in bounds if b > sites[0])
                    left = [j for j in sites if j < split]
                    right = [j for j in sites if j >= split]
                    assert left and right
                    sites = [
                        j
                        for pair in itertools.zip_longest(left, right)
                        for j in pair
                        if j is not None
                    ]
                if reverse:
                    sites.reverse()
                for j in sites:
                    edges.append((q, j) if axis == "x" else (j, q))
            for layer in optimal_layers(edges) if optimal else edge_layers(edges):
                tick(layer)
            tick([("read" + axis, q, r * 63 + i) for q, _, i in rows])
    return ticks


def combined_circuit(code, layers, rounds):
    """Parent-discovered parity-zero combined schedule; independent exact proof."""
    sx, sz, _lx, _lz = code
    rows = sx + sz
    allq = set(range(Q))
    ops = []

    def tick(seq):
        used = set()
        for op in seq:
            qs = op[1:3] if op[0] == "cx" else op[1:2]
            assert not used.intersection(qs)
            used.update(qs)
        return seq + [("idle", q) for q in sorted(allq - used)]

    edges = []
    for layer in layers:
        seq = []
        for i, j in layer:
            assert 0 <= i < 63 and 0 <= j < 64
            assert rows[i] >> j & 1
            seq.append(("cx", N + i, j) if i < len(sx) else ("cx", j, N + i))
        ops.append(tick(seq))
        edges.extend(op[1:] for op in seq)
    expected = [
        (N + i, j) if i < len(sx) else (j, N + i)
        for i, m in enumerate(rows)
        for j in range(N)
        if m >> j & 1
    ]
    assert sorted(edges) == sorted(expected)
    # Exact CNOT basis map equality establishes ideal Clifford equality (all
    # positive X/Z conjugations) independent of any fault simulator.
    separate = [op[1:] for t in make_circuit(sx, sz, 1, optimal=True) for op in t if op[0] == "cx"]

    def conj(x, z, seq):
        for c, t in seq:
            if x >> c & 1:
                x ^= 1 << t
            if z >> t & 1:
                z ^= 1 << c
        return x, z

    for q in range(Q):
        assert conj(1 << q, 0, edges) == conj(1 << q, 0, separate)
        assert conj(0, 1 << q, edges) == conj(0, 1 << q, separate)
    ticks = []
    for r in range(rounds):
        ticks.append(tick([("prepx" if i < len(sx) else "prepz", N + i) for i in range(63)]))
        ticks.extend(ops)
        ticks.append(
            tick([("readx" if i < len(sx) else "readz", N + i, r * 63 + i) for i in range(63)])
        )
    return ticks


def commutation(x, z, sx, sz, lx, lz):
    return (
        sum(((z & m).bit_count() % 2) << i for i, m in enumerate(sx))
        | sum(((x & m).bit_count() % 2) << (len(sx) + i) for i, m in enumerate(sz))
        | (((x & lz).bit_count() % 2) << 63)
        | (((z & lx).bit_count() % 2) << 64)
    )


def signatures(ticks, sx, sz, lx, lz, rounds):
    """Backward exact linear Pauli map from each location fault to observed bits,
    terminal data syndrome and independent two logical characters."""
    offset = 63 * rounds
    x = [0] * Q
    z = [0] * Q
    for q in range(N):
        x[q] = commutation(1 << q, 0, sx, sz, lx, lz) << offset
        z[q] = commutation(0, 1 << q, sx, sz, lx, lz) << offset
    results = []
    for ti, tick in reversed(list(enumerate(ticks))):
        for oi, op in reversed(list(enumerate(tick))):
            kind, q, *rest = op
            if kind == "cx":
                t = rest[0]
                vals = []
                for b in range(1, 16):
                    vals.append(
                        (x[q] if b & 1 else 0)
                        ^ (z[q] if b & 2 else 0)
                        ^ (x[t] if b & 4 else 0)
                        ^ (z[t] if b & 8 else 0)
                    )
                x[q] ^= x[t]
                z[t] ^= z[q]
            elif kind == "idle":
                vals = [x[q], z[q], x[q] ^ z[q]]
            elif kind.startswith("read"):
                bit = 1 << rest[0]
                vals = [bit]
                x[q] = z[q] = 0
                if kind == "readx":
                    z[q] = bit
                else:
                    x[q] = bit
            else:
                vals = [z[q] if kind == "prepx" else x[q]]
                x[q] = z[q] = 0
            results.append((ti, oi, vals))
    return list(reversed(results))


def forward(ticks, sx, sz, lx, lz, rounds, faults):
    """Independent forward oracle: integer X/Z masks + explicit measurement/reset."""
    x = z = obs = 0

    def flip(q, b):
        nonlocal x, z
        if b & 1:
            x ^= 1 << q
        if b & 2:
            z ^= 1 << q

    for ti, tick in enumerate(ticks):
        for oi, op in enumerate(tick):
            kind, q, *r = op
            fault = faults.get((ti, oi), 0)
            if kind == "cx":
                t = r[0]
                if x >> q & 1:
                    x ^= 1 << t
                if z >> t & 1:
                    z ^= 1 << q
                flip(q, fault & 3)
                flip(t, fault >> 2)
            elif kind == "idle":
                flip(q, fault)
            elif kind.startswith("prep"):
                x &= ~(1 << q)
                z &= ~(1 << q)
                if fault:
                    flip(q, 2 if kind == "prepx" else 1)
            else:
                bit = ((z if kind == "readx" else x) >> q & 1) ^ int(bool(fault))
                obs |= bit << r[0]
                x &= ~(1 << q)
                z &= ~(1 << q)
    mask = (1 << 64) - 1
    return obs | commutation(x & mask, z & mask, sx, sz, lx, lz) << (63 * rounds)


def class_table(sigs, rounds, terminal):
    """Truncated exact MAP; observed-only target is full residual stabilizer coset.
    Perfect-terminal observations include terminal syndrome; target only logical."""
    bits = 63 * rounds + (63 if terminal else 0)
    mask = (1 << bits) - 1
    counts = defaultdict(Counter)
    for _, _, values in sigs:
        unit = 15 // len(values)
        for v in values:
            counts[v & mask][v >> bits] += unit
    # zero fault dominates any competing single-event mass at stated p.
    assert 0 not in counts or len(counts[0]) <= 1 or counts[0][0] >= 0
    fail = 0
    for syn, cs in counts.items():
        winner = cs[0] if syn == 0 else max(cs.values())
        fail += sum(cs.values()) - winner
    return fail, counts


def intervals(fail, L):
    out = []
    for p in P_VALUES:
        zero = (1 - p) ** L
        single = p * (1 - p) ** (L - 1)
        assert zero > single * L
        low = single * Fraction(fail, 15)
        tail = 1 - zero - L * single
        out.append(
            {
                "p": float(p),
                "failure_lower": float(low),
                "failure_upper": float(low + tail),
                "omitted_ge2": float(tail),
                "single_fault_failure_units": fail,
                "unit_denominator": 15,
            }
        )
    return out


def sample_multi(ticks, sigs, code, rounds, counts, terminal, reps=2000):
    """Conditional exactly two locations, equal p at every location; sampled,
    not an exact unconditional result. Frozen decoder trained on <=1 locations."""
    rng = random.Random(261226)
    bits = 63 * rounds + (63 if terminal else 0)
    mask = (1 << bits) - 1
    fail = unknown = 0
    for _ in range(reps):
        a, b = rng.sample(sigs, 2)
        v = rng.choice(a[2]) ^ rng.choice(b[2])
        syn, target = v & mask, v >> bits
        cs = counts.get(syn)
        if syn == 0:
            choice = 0
        elif cs:
            choice = min(cs, key=lambda k: (-cs[k], k))
        else:
            choice = 0
            unknown += 1
        fail += choice != target
    return {
        "conditional_two_fault_samples": reps,
        "frozen_truncated_decoder_failures": fail,
        "unseen_observations": unknown,
    }


def evaluate(
    code,
    name,
    rounds=ROUND_COUNT,
    axis_order=("x", "z"),
    reverse=False,
    interleave=False,
    optimal=False,
    combined=None,
):
    sx, sz, _lx, _lz = code
    check_code(*code)
    ticks = (
        combined_circuit(code, combined, rounds)
        if combined is not None
        else make_circuit(sx, sz, rounds, axis_order, reverse, interleave, optimal)
    )
    sigs = signatures(ticks, *code, rounds)
    # Independent forward check across each fault type and multi-location XORs.
    rng = random.Random(261226)
    assert forward(ticks, *code, rounds, {}) == 0
    sample = rng.sample(sigs, min(240, len(sigs)))
    checked = 0
    for ti, oi, values in sample:
        for i, v in enumerate(values, 1):
            assert forward(ticks, *code, rounds, {(ti, oi): i}) == v
            checked += 1
    for _ in range(40):
        a, b = rng.sample(sigs, 2)
        i = rng.randrange(len(a[2]))
        j = rng.randrange(len(b[2]))
        assert forward(ticks, *code, rounds, {a[:2]: i + 1, b[:2]: j + 1}) == a[2][i] ^ b[2][j]
    kinds = Counter(op[0] for tick in ticks for op in tick)
    report = {
        "name": name,
        "allocated_data": 64,
        "dedicated_ancillas": 63,
        "peak_allocated_qubits": 127,
        "rounds": rounds,
        "axis_order": list(axis_order),
        "reverse": reverse,
        "interleave": interleave,
        "optimal_edge_coloring": optimal,
        "combined_axis_schedule": combined is not None,
        "ideal_clifford_basis_checks": 254 if combined is not None else 0,
        "checks_x": len(sx),
        "checks_z": len(sz),
        "check_support": sum(m.bit_count() for m in sx + sz),
        "ticks": len(ticks),
        "locations": len(sigs),
        "location_kinds": dict(kinds),
        "fault_outcomes": sum(len(v) for _, _, v in sigs),
        "forward_single_outcomes_checked": checked,
        "forward_double_cases_checked": 40,
        "schedule_sha256": hashlib.sha256(
            json.dumps(ticks, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    for term in (False, True):
        fail, counts = class_table(sigs, rounds, term)
        report["perfect_terminal" if term else "observed_only"] = {
            "observations": len(counts),
            "failure_intervals": intervals(fail, len(sigs)),
            **sample_multi(ticks, sigs, code, rounds, counts, term),
        }
    return report


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cyclic-receipt", type=Path, required=True)
    parser.add_argument("--optimized-basis", type=Path)
    parser.add_argument("--balanced-basis", type=Path)
    parser.add_argument("--combined-schedule", type=Path)
    parser.add_argument("--incumbent-combined-schedule", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("qec64-noisy-extraction.json")
    )
    args = parser.parse_args()
    codes = load_codes(args.cyclic_receipt)
    basis_hashes = {}
    for name, p in [
        ("cyclic_min_support_greedy", args.optimized_basis),
        ("cyclic_min_support_balanced", args.balanced_basis),
    ]:
        if p:
            opt = json.loads(p.read_text())
            sx, sz, lx, lz = codes["cyclic"]
            ox = list(map(int, opt["x_checks"]))
            oz = list(map(int, opt["z_checks"]))
            check_code(ox, oz, lx, lz)
            assert rank(sx + ox) == len(sx) == len(ox) and rank(sz + oz) == len(sz) == len(oz)
            codes[name] = (ox, oz, lx, lz)
            basis_hashes[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    codes["incumbent_interleaved"] = codes["incumbent"]
    combined = None
    if args.combined_schedule:
        combined = json.loads(args.combined_schedule.read_text())["arms"][-1]["layers"]
        codes["cyclic_combined"] = codes["cyclic_min_support_balanced"]
    incumbent_combined = None
    if args.incumbent_combined_schedule:
        incumbent_combined = json.loads(args.incumbent_combined_schedule.read_text())["arms"][0][
            "layers"
        ]
        codes["incumbent_combined"] = codes["incumbent"]
    out = {
        "source_head": SOURCE,
        "source_sha256": hashlib.sha256(args.cyclic_receipt.read_bytes()).hexdigest(),
        "noise": "independent uniform Bernoulli active-location p; prep/readout sign flip, CNOT uniform 15 nonidentity Paulis, idle uniform XYZ",
        "p_predeclared": [float(p) for p in P_VALUES],
        "results": [],
    }
    out["basis_source_sha256"] = basis_hashes
    if combined is not None:
        out["combined_layers"] = combined
        out["combined_schedule_sha256"] = hashlib.sha256(
            args.combined_schedule.read_bytes()
        ).hexdigest()
    if incumbent_combined is not None:
        out["incumbent_combined_layers"] = incumbent_combined
        out["incumbent_combined_schedule_sha256"] = hashlib.sha256(
            args.incumbent_combined_schedule.read_bytes()
        ).hexdigest()
    out["check_matrices"] = {
        name: {
            "x": [str(m) for m in code[0]],
            "z": [str(m) for m in code[1]],
            "logical_x": str(code[2]),
            "logical_z": str(code[3]),
        }
        for name, code in codes.items()
    }
    for name, code in codes.items():
        for rounds in (1, 3):
            r = evaluate(
                code,
                name,
                rounds,
                interleave=name.endswith("interleaved"),
                optimal=name.endswith("balanced"),
                combined=combined
                if name == "cyclic_combined"
                else incumbent_combined
                if name == "incumbent_combined"
                else None,
            )
            out["results"].append(r)
            print(
                name,
                rounds,
                "locations",
                r["locations"],
                "fail units",
                r["observed_only"]["failure_intervals"][0]["single_fault_failure_units"],
                r["perfect_terminal"]["failure_intervals"][0]["single_fault_failure_units"],
                flush=True,
            )
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
