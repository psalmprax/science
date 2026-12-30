"""Frozen seven-arm elementary extraction research gate; decoder unchanged."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "qec64-noisy-benchmark-v1.json"
MANIFEST_SHA256 = "c30ef66a8a20f7f6a4b4a274be14126946b1dddb09e436083ee1ce37f2b6fa78"
ARMS = (
    "cyclic",
    "incumbent",
    "cyclic_min_support_greedy",
    "cyclic_min_support_balanced",
    "incumbent_interleaved",
    "cyclic_combined",
    "incumbent_combined",
)
P_VALUES = (Fraction(1, 10**7), Fraction(1, 10**8))
N, ANC, Q = 64, 63, 127


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(root=HERE):
    root = root.resolve()
    require(digest(root / MANIFEST) == MANIFEST_SHA256, "manifest hash mismatch")
    manifest = json.loads((root / MANIFEST).read_text())
    for name, expected in manifest["files"].items():
        path = root / name
        require(path.resolve().parent == root, f"invalid evidence path: {name}")
        require(digest(path) == expected, f"evidence hash mismatch: {name}")
    return manifest


def fraction_digest(x):
    """SHA256 of two unsigned canonical integers, each with 8-byte byte-count prefix."""
    h = hashlib.sha256()
    for val in (x.numerator, x.denominator):
        require(val >= 0, "nonnegative mass required")
        data = val.to_bytes(max(1, (val.bit_length() + 7) // 8), "big")
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def rank(rows):
    pivots = {}
    for v in rows:
        while v:
            k = (v & -v).bit_length() - 1
            if k not in pivots:
                pivots[k] = v
                break
            v ^= pivots[k]
    return len(pivots)


def parity(a, b):
    return (a & b).bit_count() & 1


def check_code(code):
    x, z, lx, lz = code
    require(
        all(type(m) is int and 0 < m < 1 << N for m in x + z + [lx, lz]),
        "matrix mask outside 64 coordinates",
    )
    require(
        len(x) + len(z) == ANC and rank(x) == len(x) and rank(z) == len(z), "wrong stabilizer rank"
    )
    require(not any(parity(a, b) for a in x for b in z), "noncommuting stabilizers")
    require(
        not any(parity(lx, m) for m in z)
        and not any(parity(lz, m) for m in x)
        and parity(lx, lz) == 1,
        "logical witness commutation failure",
    )
    require(
        rank([*x, lx]) == len(x) + 1 and rank([*z, lz]) == len(z) + 1,
        "logical witness inside stabilizer",
    )


def verify_matrices(receipt):
    codes = {
        name: (
            list(map(int, v["x"])),
            list(map(int, v["z"])),
            int(v["logical_x"]),
            int(v["logical_z"]),
        )
        for name, v in receipt["check_matrices"].items()
    }
    require(set(codes) == set(ARMS), "missing or unexpected benchmark arm")
    for code in codes.values():
        check_code(code)
    for name in ("cyclic_min_support_greedy", "cyclic_min_support_balanced", "cyclic_combined"):
        x, z, lx, lz = codes[name]
        a, b, la, lb = codes["cyclic"]
        require(
            rank(x + a) == rank(x) == rank(a)
            and rank(z + b) == rank(z) == rank(b)
            and (lx, lz) == (la, lb),
            "cyclic subgroup changed",
        )
    for name in ("incumbent_interleaved", "incumbent_combined"):
        require(codes[name] == codes["incumbent"], "incumbent matrix changed")
    require(
        codes["cyclic_combined"] == codes["cyclic_min_support_balanced"], "combined basis changed"
    )
    require(codes["cyclic"][1][-1] == 1 << 63, "missing fixed spectator")
    return codes


def audit_ticks(ticks, code, rounds):
    x, z, _, _ = code
    expected = [(N + i, q) for i, m in enumerate(x) for q in range(N) if m >> q & 1]
    expected += [(q, N + len(x) + i) for i, m in enumerate(z) for q in range(N) if m >> q & 1]
    require(len(ticks) % rounds == 0, "unequal per-round ticks")
    depth = len(ticks) // rounds
    for r in range(rounds):
        active = set(range(N))
        prepared = set()
        read = set()
        edges = []
        for tick in ticks[r * depth : (r + 1) * depth]:
            prep = {op[1] for op in tick if op[0].startswith("prep")}
            require(not (prep & active), "preparation of active site")
            active |= prep
            used = set()
            retire = set()
            for op in tick:
                kind, q, *rest = op
                require(
                    kind in ("prepx", "prepz", "readx", "readz", "cx", "idle"), "unknown operation"
                )
                qs = {q, rest[0]} if kind == "cx" else {q}
                require(not (used & qs) and qs <= active, "overlap or inactive fault location")
                require(all(0 <= q < Q for q in qs), "out-of-range location")
                if kind == "cx":
                    require(len(qs) == 2 and len(rest) == 1, "invalid CNOT operands")
                    edges.append((q, rest[0]))
                elif kind.startswith("prep") or kind.startswith("read"):
                    require(
                        N <= q < Q and kind[-1] == ("x" if q < N + len(x) else "z"),
                        "wrong ancilla role",
                    )
                    if kind.startswith("prep"):
                        require(q not in prepared and len(rest) == 0, "repeated preparation")
                        prepared.add(q)
                    else:
                        require(
                            q in prepared and q not in read and rest == [r * ANC + q - N],
                            "wrong readout identity",
                        )
                        read.add(q)
                        retire.add(q)
                else:
                    require(not rest, "invalid idle operands")
                used.update(qs)
            require(used == active, "active idle location omitted or duplicated")
            active -= retire
        require(
            active == set(range(N)) and prepared == read == set(range(N, Q)),
            "incomplete ancilla cycle",
        )
        require(Counter(edges) == Counter(expected), "check interaction set mismatch")


def ideal_map(ticks, rounds):
    """Independent forward symplectic basis maps of the CNOT-only first round."""
    edges = [op[1:] for t in ticks[: len(ticks) // rounds] for op in t if op[0] == "cx"]
    out = []
    for site in range(Q):
        x, z = 1 << site, 1 << site
        for c, t in edges:
            if x >> c & 1:
                x ^= 1 << t
            if z >> t & 1:
                z ^= 1 << c
        out.extend((x, z))
    return out


def map_mass(sigs, rounds, terminal, p_values=P_VALUES):
    bits = ANC * rounds + (ANC if terminal else 0)
    mask = (1 << bits) - 1
    counts = defaultdict(Counter)
    L = len(sigs)
    for _ti, _oi, values in sigs:
        require(len(values) in (1, 3, 15), "wrong location fault cardinality")
        for value in values:
            counts[value & mask][value >> bits] += 15 // len(values)
    require(
        sum(sum(cs.values()) for cs in counts.values()) == L * 15,
        "wrong total single-location mass",
    )
    fail = sum(
        sum(cs.values()) - (cs[0] if obs == 0 else max(cs.values())) for obs, cs in counts.items()
    )
    projected = []
    exact = []
    for p in p_values:
        zero = (1 - p) ** L
        one = p * (1 - p) ** (L - 1)
        require(zero > L * one, "no-fault does not dominate single faults")
        low = Fraction(fail, 15) * one
        tail = 1 - zero - L * one
        require(0 <= low <= low + tail <= 1, "invalid bounded failure interval")
        projected.append(
            {
                "p": float(p),
                "failure_lower": float(low),
                "failure_upper": float(low + tail),
                "omitted_ge2": float(tail),
                "single_fault_failure_units": fail,
                "unit_denominator": 15,
            }
        )
        exact.append(
            {
                "p": str(p),
                "L": L,
                "F": fail,
                "denominator_units": 15,
                "lower_sha256": fraction_digest(low),
                "upper_sha256": fraction_digest(low + tail),
                "tail_sha256": fraction_digest(tail),
            }
        )
    return counts, projected, exact


def conditional_two(sigs, rounds, terminal, counts, reps=2000):
    """Reproduce only exactly-two conditional diagnostic, no unconditional claim."""
    rng = random.Random(261226)
    bits = ANC * rounds + (ANC if terminal else 0)
    mask = (1 << bits) - 1
    errors = unknown = 0
    for _ in range(reps):
        a, b = rng.sample(sigs, 2)
        value = a[2][rng.randrange(len(a[2]))] ^ b[2][rng.randrange(len(b[2]))]
        obs, target = value & mask, value >> bits
        cs = counts.get(obs)
        choice = 0
        if obs:
            if cs is None:
                unknown += 1
            else:
                choice = sorted(cs, key=lambda k: (-cs[k], k))[0]
        errors += choice != target
    return {
        "conditional_two_fault_samples": reps,
        "frozen_truncated_decoder_failures": errors,
        "unseen_observations": unknown,
    }


def exact_interval(record, locations):
    p = Fraction(str(record["p"]))
    one = p * (1 - p) ** (locations - 1)
    low = Fraction(record["single_fault_failure_units"], 15) * one
    tail = 1 - (1 - p) ** locations - locations * one
    return low, low + tail


def compare(cand, baseline):
    # Strictly separated observed-only interval admission; no claim on terminal mode.
    require(cand["p"] == baseline["p"], "channel mismatch")
    require(
        0
        <= cand["failure_lower"]
        <= cand["failure_upper"]
        < baseline["failure_lower"]
        <= baseline["failure_upper"]
        <= 1,
        "interval overlap or regression",
    )
    return 100 * (1 - cand["failure_upper"] / baseline["failure_lower"])


def verify_source_identity(receipt):
    pairs = [
        ("source_sha256", "qec64-cyclic-css.json"),
        ("combined_schedule_sha256", "cyclic-interleave-schedule.json"),
        ("incumbent_combined_schedule_sha256", "incumbent-interleave-schedule.json"),
    ]
    for key, path in pairs:
        require(receipt[key] == digest(HERE / path), f"source hash mismatch: {path}")
    for name, path in (
        ("cyclic_min_support_greedy", "cyclic-extraction-basis-greedy.json"),
        ("cyclic_min_support_balanced", "cyclic-extraction-basis.json"),
    ):
        require(
            receipt["basis_source_sha256"][name] == digest(HERE / path),
            f"basis hash mismatch: {path}",
        )
        basis = json.loads((HERE / path).read_text())
        require(
            receipt["check_matrices"][name]["x"] == basis["x_checks"]
            and receipt["check_matrices"][name]["z"] == basis["z_checks"],
            "basis mask receipt mismatch",
        )
    cyclic = json.loads((HERE / "qec64-cyclic-css.json").read_text())
    expected = {
        "x": cyclic["x_stabilizers"],
        "z": cyclic["z_stabilizers"],
        "logical_x": cyclic["logical_x_witness"],
        "logical_z": cyclic["logical_z_witness"],
    }
    require(receipt["check_matrices"]["cyclic"] == expected, "cyclic receipt matrix mismatch")
    for key, path, index, depth in (
        ("combined_layers", "cyclic-interleave-schedule.json", -1, 15),
        ("incumbent_combined_layers", "incumbent-interleave-schedule.json", 0, 19),
    ):
        layers = json.loads((HERE / path).read_text())["arms"][index]["layers"]
        require(receipt[key] == layers and len(layers) == depth, "combined schedule mismatch")


def calculate(receipt, full_forward=False):
    require(__debug__, "source checks require Python assertions enabled")
    from qec64_noisy_extraction import combined_circuit, forward, make_circuit, signatures

    verify_source_identity(receipt)
    codes = verify_matrices(receipt)
    rows = {(r["name"], r["rounds"]): r for r in receipt["results"]}
    require(
        len(rows) == 14 and set(rows) == set(itertools.product(ARMS, (1, 3))),
        "missing or duplicate benchmark results",
    )
    exact = []
    audited = []
    total_single = total_double = 0
    for name in ARMS:
        code = codes[name]
        for rounds in (1, 3):
            r = rows[name, rounds]
            require(
                (r["allocated_data"], r["dedicated_ancillas"], r["peak_allocated_qubits"])
                == (N, ANC, Q),
                "budget mismatch",
            )
            combined = name in ("cyclic_combined", "incumbent_combined")
            layers = (
                receipt["combined_layers"]
                if name == "cyclic_combined"
                else receipt["incumbent_combined_layers"]
            )
            ticks = (
                combined_circuit(code, layers, rounds)
                if combined
                else make_circuit(
                    *code[:2],
                    rounds,
                    interleave=name.endswith("interleaved"),
                    optimal=name.endswith("balanced"),
                )
            )
            require(
                r["schedule_sha256"]
                == hashlib.sha256(json.dumps(ticks, separators=(",", ":")).encode()).hexdigest(),
                "schedule digest mismatch",
            )
            audit_ticks(ticks, code, rounds)
            if combined:
                reference = make_circuit(*code[:2], 1, optimal=True)
                require(
                    ideal_map(ticks, rounds) == ideal_map(reference, 1)
                    and r["ideal_clifford_basis_checks"] == 254,
                    "combined Clifford map mismatch",
                )
            sigs = signatures(ticks, *code, rounds)
            expected_locations = [
                (ti, oi, 15 if op[0] == "cx" else 3 if op[0] == "idle" else 1)
                for ti, tick in enumerate(ticks)
                for oi, op in enumerate(tick)
            ]
            require(
                [(ti, oi, len(values)) for ti, oi, values in sigs] == expected_locations,
                "signature location identity or cardinality mismatch",
            )
            kinds = Counter(op[0] for tick in ticks for op in tick)
            require(
                len(ticks) == r["ticks"]
                and len(sigs) == r["locations"]
                and dict(kinds) == r["location_kinds"],
                "recorded active locations differ",
            )
            require(sum(len(v) for _, _, v in sigs) == r["fault_outcomes"], "fault outcomes differ")
            require(
                r["checks_x"] == len(code[0])
                and r["checks_z"] == len(code[1])
                and r["check_support"] == sum(m.bit_count() for m in code[0] + code[1]),
                "check support differs",
            )
            require(forward(ticks, *code, rounds, {}) == 0, "no-fault syndrome nonzero")
            rng = random.Random(261226)
            locations = rng.sample(sigs, min(240 if full_forward else 8, len(sigs)))
            single_count = 0
            for ti, oi, values in locations:
                for i, v in enumerate(values, 1):
                    require(
                        forward(ticks, *code, rounds, {(ti, oi): i}) == v,
                        "independent forward single mismatch",
                    )
                    single_count += 1
            double_count = 40 if full_forward else 8
            for _ in range(double_count):
                a, b = rng.sample(sigs, 2)
                i, j = rng.randrange(len(a[2])), rng.randrange(len(b[2]))
                require(
                    forward(ticks, *code, rounds, {a[:2]: i + 1, b[:2]: j + 1})
                    == a[2][i] ^ b[2][j],
                    "independent forward double mismatch",
                )
            if full_forward:
                require(
                    single_count == r["forward_single_outcomes_checked"]
                    and double_count == r["forward_double_cases_checked"],
                    "full forward sample receipt mismatch",
                )
            total_single += single_count
            total_double += double_count
            for terminal, label in ((False, "observed_only"), (True, "perfect_terminal")):
                counts, projected, endpoints = map_mass(sigs, rounds, terminal)
                diag = conditional_two(sigs, rounds, terminal, counts)
                require(
                    {"observations": len(counts), "failure_intervals": projected, **diag}
                    == r[label],
                    f"mass or conditional diagnostic mismatch: {name}/{rounds}/{label}",
                )
                exact.append(
                    {"name": name, "rounds": rounds, "task": label, "endpoints": endpoints}
                )
            audited.append(
                {
                    "name": name,
                    "rounds": rounds,
                    "ticks": r["ticks"],
                    "locations": len(sigs),
                    "fault_outcomes": r["fault_outcomes"],
                }
            )
    candidate = rows["cyclic_combined", 3]
    comparisons = {}
    for name in ("incumbent", "incumbent_interleaved", "incumbent_combined"):
        baseline = rows[name, 3]
        require(
            candidate["locations"] < baseline["locations"], "candidate location count regression"
        )
        pairs = list(
            zip(
                candidate["observed_only"]["failure_intervals"],
                baseline["observed_only"]["failure_intervals"],
                strict=True,
            )
        )
        comparisons[name] = []
        for a, b in pairs:
            compare(a, b)
            _, upper = exact_interval(a, candidate["locations"])
            lower, _ = exact_interval(b, baseline["locations"])
            require(upper < lower, "exact interval overlap or regression")
            comparisons[name].append(float(100 * (1 - upper / lower)))
        if name != "incumbent":
            for a, b in zip(
                candidate["perfect_terminal"]["failure_intervals"],
                baseline["perfect_terminal"]["failure_intervals"],
                strict=True,
            ):
                al, au = exact_interval(a, candidate["locations"])
                bl, bu = exact_interval(b, baseline["locations"])
                require(max(al, bl) <= min(au, bu), "frozen terminal interval relation differs")
    return exact, {
        "rows": audited,
        "comparisons": comparisons,
        "forward_single_outcomes_checked": total_single,
        "forward_double_cases_checked": total_double,
        "full_forward": full_forward,
    }


def replay(full_forward=False):
    m = identity()
    receipt = json.loads((HERE / "qec64-noisy-extraction-final.json").read_text())
    require(receipt == m["receipt"], "frozen receipt mismatch")
    endpoints, report = calculate(receipt, full_forward)
    require(endpoints == m["exact_endpoints"], "exact endpoint digest drift")
    return {
        "status": "FROZEN_RESEARCH_REFERENCE_REPLAYED",
        "source_commit": m["source_commit"],
        "manifest_sha256": MANIFEST_SHA256,
        **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-forward",
        action="store_true",
        help="replay all original forward-propagation samples",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.full_forward), sort_keys=True))
    except (ValueError, AssertionError, OSError, KeyError) as exc:
        print(f"QEC64 noisy benchmark REJECTED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
