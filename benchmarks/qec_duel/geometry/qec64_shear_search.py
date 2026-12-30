"""Reproducible bounded exact CSS CNOT-shear search and actual GTC validation.

No hardware or general-code optimality claim. One/two active-coordinate shears
conjugate the CSS subgroup; lower bounds on classical X distance decrease at
most one per CNOT. Z truncated maximum-likelihood risk computed exactly.
"""

import hashlib
import itertools
import json
import math
import random
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from fractions import Fraction as Fraction
from pathlib import Path

import numpy as np

N = 63
PX = Fraction(1, 1000)
PZ = Fraction(1, 10000)
APEDP = "aab065c2b8dfabc96e9dd1ca5919216f588310af"
GTC = "fc92e33e0c4e0645009e5d03c9249d63c7413e76"
D = Path(__file__).parent
BEAM = 4


def x_cx(v, c, t):
    return v ^ (((v >> c) & 1) << t)


def z_cx(v, c, t):
    return v ^ (((v >> t) & 1) << c)


def transform(code, seq):
    sx, sz, lx, lz = code
    for c, t in seq:
        if not (0 <= c < N and 0 <= t < N and c != t):
            raise ValueError("active CX domain")
        sx = [x_cx(v, c, t) for v in sx]
        sz = [z_cx(v, c, t) for v in sz]
        lx = x_cx(lx, c, t)
        lz = z_cx(lz, c, t)
    return sx, sz, lx, lz


def cols(code):
    sx, _, lx, _ = code
    return [sum(((v >> q) & 1) << i for i, v in enumerate([*sx, lx])) for q in range(N)]


def oracle(code):
    """Independent Python exact integer dictionary oracle, every wt<=4 pattern."""
    sig = cols(code)
    mass = defaultdict(lambda: [0, 0])
    total = 0
    for w in range(5):
        coefficient = 9999 ** (4 - w)
        for pos in itertools.combinations(range(N), w):
            v = 0
            for q in pos:
                v ^= sig[q]
            mass[v & ((1 << 19) - 1)][v >> 19] += coefficient
            total += 1
    assert total == 637393
    return sum(min(a, b) for a, b in mass.values()), total


def tail(p, w):
    return 1 - sum(Fraction(math.comb(N, i)) * p**i * (1 - p) ** (N - i) for i in range(w + 1))


def exact_bounds(units, steps):
    lower = Fraction(units * 9999**59, 10000**63)
    tz = tail(PZ, 4)
    d = 15 - steps
    tx = tail(PX, (d - 1) // 2)
    uz = lower + tz
    upper = uz + tx - uz * tx
    return lower, upper, tx, tz, d


def source(receipt):
    r = json.loads(receipt.read_text())
    code = (
        list(map(int, r["x_stabilizers"])),
        list(map(int, r["z_stabilizers"])),
        int(r["logical_x_witness"]),
        int(r["logical_z_witness"]),
    )
    return r, code


def run_screen(code):
    with tempfile.TemporaryDirectory() as td:
        binary = Path(td) / "screen"
        subprocess.run(
            ["g++", "-O3", "-std=c++17", str(D / "qec64_shear_screen.cpp"), "-o", str(binary)],
            check=True,
        )
        p = subprocess.run(
            [str(binary), str(BEAM)],
            input=" ".join(map(str, cols(code))) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
    lines = p.stdout.splitlines()
    b = lines[0].split()
    assert b[0] == "BASE"
    one = []
    two = []
    for line in lines[1:]:
        kind, s, *g = line.split()
        row = (int(s), tuple(zip(map(int, g[::2]), map(int, g[1::2]), strict=False)))
        (one if kind == "ONE" else two).append(row)
    one.sort()
    two.sort()
    assert len(one) == 63 * 62 and len(two) == BEAM * 63 * 62
    return int(b[2]), one, two, hashlib.sha256(p.stdout.encode()).hexdigest()


def row(score, seq):
    l, u, x, z, d = exact_bounds(score, len(seq))
    return {
        "shears": [list(s) for s in seq],
        "z_integer_min_mass": score,
        "failure_lower": float(l),
        "failure_upper": float(u),
        "exact_lower": str(l),
        "exact_upper": str(u),
        "distance_x_lower": d,
        "distance_z_lower": 8 - len(seq),
        "x_tail_upper": float(x),
        "z_omitted_tail": float(z),
    }


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def candidate_header(code, gtc):
    sx, sz, lx, lz = code
    matrix = json.dumps([sx, sz, lx, lz], separators=(",", ":")).encode()
    h = "/* Local research candidate geometry; not official pinned native artifact. */\n#ifndef AXIOM_CSS64_GEOMETRY_H\n#define AXIOM_CSS64_GEOMETRY_H\n#include <stdint.h>\n"
    h += f'#define CSS64_PY_SHA "{sha(gtc / "src/axiom_gtc/css_code_sector.py")}"\n#define CSS64_APEDP_SHA "{APEDP}"\n#define CSS64_RECEIPT_SHA "{hashlib.sha256(matrix).hexdigest()}"\n'
    for name, rows in [("sx", sx), ("sz", sz)]:
        h += (
            f"static const uint64_t {name}[]={{\n"
            + "\n".join("    UINT64_C(0x%016x)," % v for v in rows)
            + "\n};\n"
        )
    h += "static const uint64_t lx=UINT64_C(0x%016x), lz=UINT64_C(0x%016x);\n#endif\n" % (lx, lz)
    return h


def native_run(binary, commands):
    p = subprocess.run(
        [str(binary)],
        input="\n".join(commands) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return p.stdout.splitlines()


def native_compare(binary, commands, expected):
    out = native_run(binary, commands)
    assert len(out) == len(expected)
    err = 0.0
    for a, b in zip(out, expected, strict=False):
        fields = a.split()
        if isinstance(b, str):
            assert a == b, (a, b)
        elif b[0] == "SYN":
            assert fields[0] == "SYN" and tuple(map(int, fields[1:])) == b[1]
        elif b[0] == "AMP":
            assert fields[0] == "AMP"
            err = max(err, abs(complex(float(fields[1]), float(fields[2])) - b[1]))
        else:
            assert fields[0] == "STATE" and tuple(map(int, fields[5:])) == b[1][2:]
            err = max(
                err,
                abs(complex(float(fields[1]), float(fields[2])) - b[1][0]),
                abs(complex(float(fields[3]), float(fields[4])) - b[1][1]),
            )
    assert err < 1e-12
    return err


def get(q):
    return (q.state[0], q.state[1], q.x, q.z, q.sign)


def validate(base, candidate, seq, gtc):
    from axiom_gtc.css_code_sector import CSSCode, CSSCodeSector, LowWeightCSSDecoder

    b = CSSCode(64, *base)
    c = CSSCode(64, *candidate)
    assert b == CSSCode.cyclic64()
    assert len(c.sx) == 19 and len(c.sz) == 44 and c.sz[-1] == 1 << 63

    def mapx(v, steps):
        for a, b in steps:
            v = x_cx(v, a, b)
        return v

    def mapz(v, steps):
        for a, b in steps:
            v = z_cx(v, a, b)
        return v

    # Compare both complete affine branch supports (524288 each) to an
    # actual basis permutation of the original engine's support words.
    for k in (0, 1):
        cand = c.support_words(k)
        orig = b.support_words(k)
        assert len(cand) == len(orig) == 524288
        assert all(v == mapx(w, seq) for v, w in zip(cand, orig, strict=False))
    rng = random.Random(261227)
    state = np.array([0.6, 0.8j])
    native = gtc / "native/css64"
    decoder = LowWeightCSSDecoder(c)
    commands = []
    expected = []
    cases = []
    for q in range(64):
        for p in (1, 2, 3):
            cases.append(((1 << q) if p & 1 else 0, (1 << q) if p & 2 else 0, 1))
    for w in (2, 3, 4, 8):
        for _ in range(80):
            x = z = 0
            for q in rng.sample(range(64), w):
                p = rng.randrange(1, 4)
                x |= (p & 1) << q
                z |= (p >> 1) << q
            cases.append((x, z, w))
    recovered = Counter()
    abstained = Counter()
    wrong = Counter()
    amplitudes = 0
    for x, z, w in cases:
        q = CSSCodeSector(c, state).pauli(x, z)
        qb = CSSCodeSector(b, state).pauli(mapx(x, seq[::-1]), mapz(z, seq[::-1]))
        assert q.syndrome() == qb.syndrome()
        commands.extend(["STATE .6 0 0 .8", f"PAULI {x} {z}", "SYNDROME"])
        expected.extend(["OK", "OK", ("SYN", q.syndrome())])
        for k in range(4):
            word = c.lx if k & 1 else 0
            for v in c.sx:
                if rng.randrange(2):
                    word ^= v
            if k == 3:
                word ^= 1 << 63
            index = word ^ x
            v = q.amplitude(index)
            assert abs(v - qb.amplitude(mapx(index, seq[::-1]))) < 1e-12
            commands.append(f"AMP {index}")
            expected.append(("AMP", v))
            amplitudes += 1
        syn = q.correct(decoder)
        commands.extend(["CORRECT", "GET"])
        expected.extend(["ABSTAIN" if syn is None else ("SYN", syn), ("STATE", get(q))])
        if syn is None:
            abstained[w] += 1
        elif abs(np.vdot(state, q.state)) ** 2 > 1 - 1e-12:
            recovered[w] += 1
        else:
            wrong[w] += 1
    assert recovered[1] == 192 and recovered[2] == 80 and not wrong[1] and not wrong[2]
    # Logical gates on arbitrary phase-bearing encoded state.
    q = CSSCodeSector(c, state)
    commands.append("STATE .6 0 0 .8")
    expected.append("OK")
    gates = {
        "H": np.array([[1, 1], [1, -1]], complex) / np.sqrt(2),
        "X": np.array([[0, 1], [1, 0]], complex),
        "Z": np.diag([1, -1]).astype(complex),
        "S": np.diag([1, 1j]),
        "T": np.diag([1, np.exp(1j * np.pi / 4)]),
    }
    for _ in range(128):
        k = rng.choice(list(gates))
        q.logical(gates[k])
        commands.extend(["LOGICAL " + k, "GET"])
        expected.extend(["OK", ("STATE", get(q))])
    # Compile identical native C engine with explicit candidate header, never
    # overwrite the committed fixed-geometry executable.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shutil.copy(native / "css64.c", td / "css64.c")
        (td / "geometry.h").write_text(candidate_header(candidate, gtc))
        exe = td / "candidate"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(exe),
                str(td / "css64.c"),
                "-lm",
            ],
            check=True,
        )
        err = native_compare(exe, commands, expected)
        native_hash = sha(exe)
        header_hash = sha(td / "geometry.h")
    # Direct committed native baseline binary queried in inverse coordinates.
    pinned = native / "bin/linux-x86_64/css64"
    manifest = json.loads((native / "binary-manifest.json").read_text())
    assert sha(pinned) == manifest["binary_sha256"]
    cmds = []
    exp = []
    for _ in range(64):
        x, z = rng.getrandbits(64), rng.getrandbits(64)
        q = CSSCodeSector(c, state).pauli(x, z)
        cmds.extend(
            ["STATE .6 0 0 .8", f"PAULI {mapx(x, seq[::-1])} {mapz(z, seq[::-1])}", "SYNDROME"]
        )
        exp.extend(["OK", "OK", ("SYN", q.syndrome())])
        for k in range(8):
            word = c.lx if k & 1 else 0
            for v in c.sx:
                if rng.randrange(2):
                    word ^= v
            if k % 4 == 3:
                word ^= 1 << 63
            index = word ^ x
            cmds.append(f"AMP {mapx(index, seq[::-1])}")
            exp.append(("AMP", q.amplitude(index)))
    native_base_err = native_compare(pinned, cmds, exp)
    # Negative: a real logical X has syndrome zero but changes chosen state.
    q = CSSCodeSector(c, state).pauli(c.lx, 0)
    assert q.syndrome() == (0, 0)
    q.canonicalize()
    assert abs(np.vdot(state, q.state)) ** 2 < 0.95
    return {
        "code_rank": 63,
        "active_data": 63,
        "allocated_data": 64,
        "logical_qubits": 1,
        "affine_branch_support": 524288,
        "complete_support_permutation_words_checked": 1048576,
        "candidate_native_source_sha256": sha(native / "css64.c"),
        "candidate_generated_header_sha256": header_hash,
        "candidate_local_binary_sha256": native_hash,
        "candidate_native_max_complex_error": err,
        "candidate_native_command_count": len(commands),
        "committed_native_binary_sha256": sha(pinned),
        "committed_native_inverse_coordinate_commands": len(cmds),
        "committed_native_inverse_coordinate_max_complex_error": native_base_err,
        "compact_amplitudes_checked": amplitudes,
        "recovery_cases_by_weight": dict(Counter(w for _, _, w in cases)),
        "corrected_by_weight": dict(recovered),
        "abstained_by_weight": dict(abstained),
        "wrong_by_weight": dict(wrong),
        "logical_steps": 128,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, default=D / "qec64-cyclic-css.json")
    parser.add_argument("--gtc", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=D / "qec64-shear-search.json")
    args = parser.parse_args()
    import sys

    sys.path.insert(0, str(args.gtc / "src"))
    r, base = source(args.receipt)
    b, one, two, digest = run_screen(base)
    assert oracle(base)[0] == b
    best1 = one[0]
    best2 = two[0]
    for s, seq in (best1, best2):
        assert oracle(transform(base, seq))[0] == s
    prior = Fraction(r["exact_z_failure_lower"])
    assert exact_bounds(b, 0)[0] == prior
    assert exact_bounds(b, 0)[1] == Fraction(r["exact_z_failure_upper"]) + Fraction(
        r["exact_x_tail_upper"]
    ) - Fraction(r["exact_z_failure_upper"]) * Fraction(r["exact_x_tail_upper"])
    # Compare exact bounds rather than floats.
    best = min((best1, best2), key=lambda q: exact_bounds(q[0], len(q[1]))[1])
    s, seq = best
    selected = transform(base, seq)
    assert exact_bounds(s, len(seq))[1] < prior
    _l, u, _, _, _ = exact_bounds(s, len(seq))
    out = {
        "APEDP_head": APEDP,
        "GTC_head": GTC,
        "source_receipt_sha256": sha(args.receipt),
        "screen_cpp_sha256": sha(D / "qec64_shear_screen.cpp"),
        "screen_full_ranking_sha256": digest,
        "patterns": 637393,
        "one_shears_exact": len(one),
        "two_shears_exact_within_beam": len(two),
        "beam": BEAM,
        "base": row(b, ()),
        "one_best": row(*best1),
        "two_best": row(*best2),
        "one_ties": sum(s == best1[0] for s, _ in one),
        "two_ties": sum(s == best2[0] for s, _ in two),
        "one_top20": [row(s, q) for s, q in one[:20]],
        "two_top20": [row(s, q) for s, q in two[:20]],
        "selected": row(*best),
        "guaranteed_improvement_fraction": float(1 - u / prior),
        "x_stabilizers": [str(v) for v in selected[0]],
        "z_stabilizers": [str(v) for v in selected[1]],
        "logical_x_witness": str(selected[2]),
        "logical_z_witness": str(selected[3]),
        "virtual": validate(base, selected, seq, args.gtc),
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
