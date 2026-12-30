"""Opt-in frozen allocated-64 cyclic CSS code-capacity benchmark replay."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "qec64-cyclic-benchmark-v1.json"
MANIFEST_SHA256 = "23232821192d6405a16d8ea8d732e1f35bd362d27af7e306422e901d20d55698"
N = 63
CHANNELS = [
    (Fraction(1, 1000), Fraction(1, 10000)),
    (Fraction(1, 2000), Fraction(1, 20000)),
    (Fraction(1, 500), Fraction(1, 5000)),
    (Fraction(1, 1000), Fraction(1, 1000)),
    (Fraction(1, 10000), Fraction(1, 1000)),
]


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


def parity(a, b):
    return (a & b).bit_count() & 1


def rank(rows):
    # Independent least-significant-pivot elimination.
    pivots = {}
    for value in rows:
        while value:
            pivot = (value & -value).bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = value
                break
            value ^= pivots[pivot]
    return len(pivots)


def gf_mul(a, b):
    product = 0
    for bit in range(6):
        if (b >> bit) & 1:
            product ^= a << bit
    for bit in range(10, 5, -1):
        if (product >> bit) & 1:
            product ^= 0x43 << (bit - 6)
    return product


def generator_certificate(poly, roots, consecutive):
    powers = [1]
    for _ in range(N):
        powers.append(gf_mul(powers[-1], 2))
    require(powers[-1] == 1 and len(set(powers[:-1])) == N, "GF(64) primitive element")
    start, count = consecutive
    require(all((start + i) % N in roots for i in range(count)), "missing consecutive roots")
    require(len(roots) == len(set(roots)) == poly.bit_length() - 1, "wrong generator degree")
    actual = []
    for exp in range(N):
        acc = 0
        for bit in range(poly.bit_length()):
            if (poly >> bit) & 1:
                acc ^= powers[(exp * bit) % N]
        if acc == 0:
            actual.append(exp)
    require(actual == roots, "generator root set mismatch")
    return [poly << i for i in range(N - (poly.bit_length() - 1))]


def dual(rows):
    # Canonical pivot-column ordering reproduces the source selector definitions.
    remaining = list(rows)
    pivots = []
    for col in range(N):
        hit = next((i for i in range(len(pivots), len(remaining)) if remaining[i] >> col & 1), None)
        if hit is None:
            continue
        j = len(pivots)
        remaining[j], remaining[hit] = remaining[hit], remaining[j]
        for k, row in enumerate(remaining):
            if k != j and row >> col & 1:
                remaining[k] ^= remaining[j]
        pivots.append(col)
    out = [
        (1 << q) | sum(((remaining[i] >> q) & 1) << p for i, p in enumerate(pivots))
        for q in range(N)
        if q not in pivots
    ]
    require(rank(out) + rank(rows) == N, "dual rank mismatch")
    require(not any(parity(a, b) for a in out for b in rows), "dual orthogonality")
    return out


def family_structure(cert):
    cx = generator_certificate(int(cert["gx"], 16), cert["x_roots"], cert["consecutive_X_roots"])
    cz = generator_certificate(int(cert["gz"], 16), cert["z_roots"], cert["consecutive_Z_roots"])
    require(
        cert["distance_x_lower"] == cert["consecutive_X_roots"][1] + 1, "X distance certificate"
    )
    require(
        cert["distance_z_lower"] == cert["consecutive_Z_roots"][1] + 1, "Z distance certificate"
    )
    sx, sz = dual(cz), dual(cx)
    require(
        len(cx) + len(cz) - N == 5 and not any(parity(x, z) for x in sx for z in sz),
        "family is not commuting rank-five CSS quotient",
    )
    chosen = []
    for word in cx:
        if rank(sx + chosen + [word]) > len(sx) + len(chosen):
            chosen.append(word)
    require(len(chosen) == 5, "quotient basis mismatch")
    return sx, sz, cx, cz, chosen


def selectors(sx, quotient, p):
    """Integer histogram of each fixed logical quotient character, all 31."""
    import numpy as np

    sig = [sum(((g >> q) & 1) << i for i, g in enumerate(sx + quotient)) for q in range(N)]
    r = len(sx)
    by_weight = []
    for w in range(5):
        h = Counter()
        for positions in itertools.combinations(range(N), w):
            v = 0
            for q in positions:
                v ^= sig[q]
            h[v] += 1
        require(sum(h.values()) == math.comb(N, w), "incomplete selector enumeration")
        by_weight.append(
            (np.fromiter(h.keys(), dtype=np.int64), np.fromiter(h.values(), dtype=np.int64))
        )
    a, b = p.numerator, p.denominator
    character = np.array([i.bit_count() & 1 for i in range(32)])
    tail = binomial_tail(N, p, 5)
    results = []
    for selector in range(1, 32):
        h = np.zeros((2, 1 << r), dtype=np.int64)
        for w, (keys, counts) in enumerate(by_weight):
            np.add.at(
                h,
                (character[(keys >> r) & selector], keys & ((1 << r) - 1)),
                counts * a**w * (b - a) ** (4 - w),
            )
        require(
            int(h.sum()) == sum(math.comb(N, w) * a**w * (b - a) ** (4 - w) for w in range(5)),
            "selector mass mismatch",
        )
        low = int(np.minimum(h[0], h[1]).sum()) * Fraction((b - a) ** (N - 4), b**N)
        results.append((low + tail, low, selector))
    return sorted(results)


def binomial_tail(n, p, start):
    return sum(math.comb(n, w) * p**w * (1 - p) ** (n - w) for w in range(start, n + 1))


def direct_z(sx, lx, probabilities):
    """Independent dictionary selected-logical-X syndrome oracle; exact rational mass."""
    sig = [
        sum(((g >> q) & 1) << i for i, g in enumerate(sx)) | (((lx >> q) & 1) << len(sx))
        for q in range(N)
    ]
    groups = defaultdict(lambda: [[0] * 5, [0] * 5])
    counts = []
    for w in range(5):
        total = 0
        for positions in itertools.combinations(range(N), w):
            v = 0
            for q in positions:
                v ^= sig[q]
            groups[v & ((1 << len(sx)) - 1)][v >> len(sx)][w] += 1
            total += 1
        counts.append(total)
    require(counts == [math.comb(N, w) for w in range(5)], "direct pattern counts mismatch")
    result = {}
    for p in set(probabilities):
        a, b = p.numerator, p.denominator
        weights = [a**w * (b - a) ** (4 - w) for w in range(5)]
        minimum = sum(
            min(
                sum(x * y for x, y in zip(group[0], weights, strict=False)),
                sum(x * y for x, y in zip(group[1], weights, strict=False)),
            )
            for group in groups.values()
        )
        low = minimum * Fraction((b - a) ** (N - 4), b**N)
        result[p] = (low, low + binomial_tail(N, p, 5))
    return counts, result


def rectangular(lengths, px, pz):
    # Independent direct complementary-pair enumeration, no grouped multiplicity algorithm.
    inner = []
    for n in lengths:
        value = binomial_tail(n, px, n // 2 + 1)
        if n % 2 == 0:
            value += math.comb(n, n // 2) * px ** (n // 2) * (1 - px) ** (n // 2) / 2
        inner.append(value)
    fz = (1 - math.prod(1 - 2 * v for v in inner)) / 2
    rates = [(1 - (1 - 2 * pz) ** n) / 2 for n in lengths]
    fx = Fraction()
    for bits in itertools.product((0, 1), repeat=len(lengths) - 1):
        mask = (*bits, 0)
        left = math.prod(q if bit else 1 - q for bit, q in zip(mask, rates, strict=False))
        right = math.prod(1 - q if bit else q for bit, q in zip(mask, rates, strict=False))
        fx += min(left, right)
    return fx + fz - fx * fz


def selected_structure(receipt, sx, sz, cx, cz, quotient):
    x = list(map(int, receipt["x_stabilizers"]))
    z = list(map(int, receipt["z_stabilizers"]))
    lx, lz = int(receipt["logical_x_witness"]), int(receipt["logical_z_witness"])
    require(
        (receipt["allocated_data_qubits"], receipt["active_data_qubits"], receipt["logical_qubits"])
        == (64, 63, 1),
        "allocated budget mismatch",
    )
    require(
        x == sx and z[-1] == 1 << 63 and all(0 < a < 1 << 63 for a in x + z[:-1] + [lx, lz]),
        "spectator / basis mismatch",
    )
    require(
        len(x) == rank(x) == 19
        and len(z) == rank(z) == 44
        and not any(parity(a, b) for a in x for b in z),
        "rank or commutation failure",
    )
    require(
        rank(z[:-1] + sz) == 43 and rank(z[:-1] + cz) == rank(cz),
        "Z extension outside certified quotient",
    )
    require(
        rank([*cx, lx]) == rank(cx) and rank([*cz, lz]) == rank(cz),
        "logical outside classical code",
    )
    require(
        not any(parity(lx, a) for a in z) and not any(parity(lz, a) for a in x) and parity(lx, lz),
        "logical witness commutation failure",
    )
    require(rank([*x, lx]) == 20 and rank([*z, lz]) == 45, "logical witness is a stabilizer")
    target = 0
    for i, mask in enumerate(quotient):
        if receipt["winner_selector"] >> i & 1:
            target ^= mask
    require(
        target == lx and list(map(int, receipt["five_logical_quotient_masks"])) == quotient,
        "selector witness mismatch",
    )
    return x, z, lx, lz


def compare(candidate_upper, reference_lower):
    require(0 < candidate_upper < reference_lower <= 1, "invalid bound, overlap or regression")
    return reference_lower / candidate_upper


def recompute(receipt, incumbent):
    best = []
    count = 0
    for family in receipt["families"]:
        cert = family["certificate"]
        structure = family_structure(cert)
        sx, _sz, _cx, _cz, quotient = structure
        require(len(sx) == family["x_stabilizer_rank"], "family rank mismatch")
        results = selectors(sx, quotient, CHANNELS[0][1])
        require(
            len(results) == 31
            and [v[2] for v in results] == [v["selector"] for v in family["selector_panel"]],
            "selector ranking mismatch",
        )
        require(
            all(
                float(lo) == v["z_lower"] and float(up) == v["z_upper"]
                for (up, lo, _), v in zip(results, family["selector_panel"], strict=False)
            ),
            "selector bounds mismatch",
        )
        up, lo, selector = results[0]
        xt = binomial_tail(N, CHANNELS[0][0], (cert["distance_x_lower"] - 1) // 2 + 1)
        upper = up + xt - up * xt
        require(
            selector == family["best_selector"]
            and float(upper) == family["total_upper"]
            and float(lo) == family["total_lower"],
            "family winner mismatch",
        )
        count += len(results)
        best.append((upper, cert, structure, selector))
    upper, cert, structure, selector = min(best, key=lambda t: t[0])
    require(
        count == receipt["selectors_tested"] == 62
        and cert == receipt["certificate"]
        and selector == receipt["winner_selector"],
        "global finite portfolio mismatch",
    )
    x, _z, lx, _lz = selected_structure(receipt, *structure)
    counts, selected = direct_z(x, lx, [q for _, q in CHANNELS])
    require(counts == receipt["patterns_by_weight"], "selected pattern counts")
    lengths = incumbent["block_lengths"]
    require(
        sum(lengths) == 64 and len(lengths) == 7 and not incumbent["global_hadamard"],
        "incumbent geometry mismatch",
    )
    panel = []
    for (p, q), expected in zip(CHANNELS, receipt["noise_panel"], strict=True):
        lo, up = selected[q]
        xt = binomial_tail(N, p, (cert["distance_x_lower"] - 1) // 2 + 1)
        total_upper = up + xt - up * xt
        reference = rectangular(lengths, p, q)
        ratio = compare(total_upper, reference)
        projected = {
            "px": float(p),
            "pz": float(q),
            "candidate_failure_lower": float(lo),
            "candidate_failure_upper": float(total_upper),
            "x_tail_upper": float(xt),
            "z_failure_lower": float(lo),
            "z_failure_upper": float(up),
            "incumbent_failure": float(reference),
            "guaranteed_ratio": float(ratio),
        }
        require(projected == expected, "fixed channel receipt mismatch")
        panel.append(
            {
                "px": str(p),
                "pz": str(q),
                "z_lower": str(lo),
                "z_upper": str(up),
                "x_tail_upper": str(xt),
                "total_lower": str(lo),
                "total_upper": str(total_upper),
                "reference": str(reference),
                "ratio": str(ratio),
            }
        )
    row = panel[0]
    require(
        Fraction(row["reference"])
        == Fraction(int(incumbent["exact_numerator"]), int(incumbent["exact_denominator"])),
        "incumbent exact receipt mismatch",
    )
    require(
        row["z_lower"] == receipt["exact_z_failure_lower"]
        and row["z_upper"] == receipt["exact_z_failure_upper"]
        and row["x_tail_upper"] == receipt["exact_x_tail_upper"],
        "selected exact endpoint mismatch",
    )
    require(
        Fraction(row["total_upper"]) == upper, "selector vs independent selected oracle mismatch"
    )
    return panel


def virtual_replay(manifest, gtc):
    require(__debug__, "source virtual replay requires assertions enabled")
    gtc = gtc.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(gtc), "rev-parse", "HEAD"], text=True
    ).strip()
    require(commit == manifest["external_gtc"]["commit"], "GTC revision mismatch")
    dirty = subprocess.check_output(
        ["git", "-C", str(gtc), "status", "--porcelain", "--", "src/axiom_gtc"], text=True
    )
    require(not dirty, "GTC source checkout is not clean")
    for path, sha in manifest["external_gtc"]["files"].items():
        require(digest(gtc / path) == sha, f"GTC source hash mismatch: {path}")
    sys.path.insert(0, str(gtc / "src"))
    from qec64_cyclic_css import sparse_virtual

    r = manifest["selected"]
    computed = sparse_virtual(
        list(map(int, r["x_stabilizers"])),
        list(map(int, r["z_stabilizers"]))[:-1],
        int(r["logical_x_witness"]),
        int(r["logical_z_witness"]),
    )
    require(computed == r["virtual"], "physical sparse / compact virtual receipt mismatch")
    return computed


def replay(gtc=None):
    m = identity()
    r = m["selected"]
    receipt = json.loads((HERE / "qec64-cyclic-css.json").read_text())
    require(all(receipt[k] == v for k, v in r.items()), "selected manifest mismatch")
    incumbent = json.loads((HERE / "qec64-rectangular.json").read_text())["selected"]
    require(incumbent == m["incumbent"], "incumbent manifest mismatch")
    panel = recompute(receipt, incumbent)
    require(panel == m["exact_channel_panel"], "exact panel drift")
    return {
        "status": "FROZEN_RESEARCH_REFERENCE_REPLAYED",
        "manifest_sha256": MANIFEST_SHA256,
        "source_commit": m["source_commit"],
        "selectors": 62,
        "patterns_by_weight": receipt["patterns_by_weight"],
        "target_ratio": float(Fraction(panel[0]["ratio"])),
        "channels": panel,
        "virtual": virtual_replay(m, gtc) if gtc else "not run (optional pinned GTC checkout)",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gtc", type=Path, help="optional exact pinned GTC checkout for physical sparse replay"
    )
    args = parser.parse_args()
    try:
        result = replay(args.gtc)
    except (ValueError, AssertionError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"QEC64 benchmark REJECTED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(json.dumps(result, sort_keys=True))
