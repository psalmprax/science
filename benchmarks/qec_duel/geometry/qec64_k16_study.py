"""Reproducible 64/16 rate/error study, exact Z4/X7 certificate."""

import argparse as argparse
import os as os
import subprocess as subprocess
import tempfile as tempfile

from qec64_k16 import PAR as PAR
from qec64_k16 import PX as PX
from qec64_k16 import PZ as PZ
from qec64_k16 import SOURCE as SOURCE
from qec64_k16 import Counter as Counter
from qec64_k16 import Fraction as Fraction
from qec64_k16 import Path as Path
from qec64_k16 import add_x_check as add_x_check
from qec64_k16 import as_json as as_json
from qec64_k16 import basis as basis
from qec64_k16 import hashlib as hashlib
from qec64_k16 import independent_z as independent_z
from qec64_k16 import itertools as itertools
from qec64_k16 import json as json
from qec64_k16 import make_family as make_family
from qec64_k16 import math as math
from qec64_k16 import np as np
from qec64_k16 import orth as orth
from qec64_k16 import pattern_panel as pattern_panel
from qec64_k16 import random as random
from qec64_k16 import span_screen as span_screen
from qec64_parity_extension import extension as extension
from qec64_parity_extension import independent_z as oracle64
from qec64_parity_extension import score_extension, screen_panel
from qec64_parity_next910 import coeff
from qec64_parity_optimized import permutation

GTC = "4e4c4b0665a2116e52fe9109626788a7d5257faa"
D = Path(__file__).parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hist(rows, n):
    words = [0]
    for v in rows:
        words += [x ^ v for x in words]
    c = Counter(w.bit_count() for w in words)
    return [c[i] for i in range(n + 1)]


def macwilliams(B, n):
    size = sum(B)
    A = []
    for w in range(n + 1):
        z = 0
        for j, m in enumerate(B):
            if not m:
                continue
            K = sum(
                (-1) ** a * math.comb(j, a) * math.comb(n - j, w - a)
                for a in range(max(0, w - (n - j)), min(w, j) + 1)
            )
            z += m * K
        assert z % size == 0 and z >= 0
        A.append(z // size)
    assert sum(A) * size == 1 << n
    return A


def xbound(A, n, exact6=None):
    f = [sum(A[d] * coeff(d, w, n) for d in range(2, 2 * w + 1)) for w in range(1, 8)]
    if exact6 is not None:
        assert exact6 <= f[5]
        f[5] = exact6
    tail = 1 - sum(math.comb(n, w) * PX**w * (1 - PX) ** (n - w) for w in range(8))
    return tail + sum(v * PX**w * (1 - PX) ** (n - w) for w, v in enumerate(f, 1)), f


def zbound(u, n):
    lo = Fraction(u * 9999 ** (n - 4), 10000**n)
    tail = 1 - sum(math.comb(n, w) * PZ**w * (1 - PZ) ** (n - w) for w in range(5))
    return lo, lo + tail


def virtual(code):
    from axiom_gtc import multi_css_sector
    from axiom_gtc.multi_css_sector import MultiCSSCode, MultiCSSDecoder, MultiCSSSector

    sx, sz, lx, lz = code
    c = MultiCSSCode(64, tuple(sx), tuple(sz), tuple(lx), tuple(lz))
    dec = MultiCSSDecoder(c, 3, 3)
    rng = np.random.default_rng(261227)
    state = rng.normal(size=1 << 16) + 1j * rng.normal(size=1 << 16)
    state /= np.linalg.norm(state)
    rr = random.Random(67)
    cases = []
    for i in range(64):
        for k in (1, 2, 3):
            cases.append(((1 << i) if k & 1 else 0, (1 << i) if k & 2 else 0))
    for w in (2, 3):
        for _ in range(64):
            x = z = 0
            for i in rr.sample(range(64), w):
                v = rr.randrange(1, 4)
                x |= (v & 1) << i
                z |= (v >> 1) << i
            cases.append((x, z))
    err = 0.0
    for x, z in cases:
        q = MultiCSSSector(c, state).pauli(x, z)
        s = (
            sum(orth(x, a) << i for i, a in enumerate(sz)),
            sum(orth(z, a) << i for i, a in enumerate(sx)),
        )
        assert q.syndrome() == s and q.correct(dec) == s
        err = max(err, abs(1 - abs(np.vdot(state, q.state)) ** 2))
        assert err < 1e-12
    q = MultiCSSSector(c, state)
    for _ in range(512):
        i = rr.randrange(1 << 16)
        word = 0
        for j, m in enumerate(lx):
            if i >> j & 1:
                word ^= m
        for m in sx:
            if rr.randrange(2):
                word ^= m
        assert abs(q.amplitude(word) - state[i] / math.sqrt(c.basis_support)) < 1e-12
    q.pauli(lx[0], 0)
    assert q.syndrome() == (0, 0)
    q.canonicalize()
    assert abs(np.vdot(state, q.state)) ** 2 < 0.99
    return {
        "engine_sha256": sha(multi_css_sector.__file__),
        "logical_coefficients": len(state),
        "basis_support": c.basis_support,
        "recovery_cases": len(cases),
        "max_infidelity": float(err),
        "amplitude_queries": 512,
        "undetectable_logical_control": True,
    }


def orbit(T):
    p = [q for q in range(63) if T >> q & 1]
    if len(p) == 1:
        return 1
    d = p[1] - p[0]
    return 1 << (min(min((d * 2**j) % 63, (-d * 2**j) % 63) for j in range(6))) | 1


def run(work, existing=False):
    base = make_family(PAR)
    panel = pattern_panel()
    fixed, g, _risk = span_screen(base, panel)
    text = f"{len(base[2])} {len(g)} {fixed}\n" + "".join(
        " ".join(map(str, (n, len(rows), *rows))) + "\n" for rows, n in sorted(g.items())
    )
    if existing:
        assert (work / "groups.txt").read_text() == text
    else:
        (work / "groups.txt").write_text(text)
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "8")}
    if not existing:
        for name, src in [
            ("selector", "qec64_k16_selector.cpp"),
            ("weight", "qec64_k16_weight_enum.cpp"),
            ("xambiguity", "qec64_k16_x_ambiguity.cpp"),
            ("parityweight", "qec64_k16_parity_weight.cpp"),
        ]:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-march=native",
                    "-fopenmp",
                    "-std=c++17",
                    str(D / src),
                    "-o",
                    str(work / name),
                ],
                check=True,
            )

    def command(name, inp, path):
        if not existing:
            with path.open("w") as f:
                subprocess.run(
                    [str(work / name)], input=inp, text=True, stdout=f, check=True, env=env
                )
        return path.read_text()

    rank = [
        tuple(map(int, l.split()))
        for l in command("selector", text, work / "selector.log").splitlines()
    ]
    assert len(rank) == 131071
    units, sel = rank[0]
    initial = add_x_check(base, sel)
    assert independent_z(initial) == units
    sx, sz, lx, lz = initial
    assert sz[-1] == 1 << 63
    B = list(
        map(
            int,
            command(
                "weight", " ".join(map(str, [len(sz) - 1, *sz[:-1]])) + "\n", work / "zweight.log"
            ).split(),
        )
    )
    A = macwilliams(B, 63)
    assert macwilliams(A, 63) == B
    S = hist(sx, 63)
    L = [a - b for a, b in zip(A, S, strict=False)]
    assert (
        min(L) >= 0
        and not any(L[:12])
        and L[12] == 24570
        and min(i for i, v in enumerate(S) if i and v) == 16
    )
    sig = [sum(((x >> q) & 1) << i for i, x in enumerate(sz[:-1])) for q in range(63)]
    atext = " ".join(map(str, sx + lx)) + "\n" + " ".join(map(str, sig)) + "\n"
    amb = command("xambiguity", atext, work / "xambig.log").splitlines()
    head = amb[0].split()
    f6 = int(head[7])
    assert f6 == 10553697
    groups = {int(l.split()[0]): int(l.split()[1]) for l in amb[1:-1]}
    assert sum((k - 1) * v for k, v in groups.items()) == f6
    witness = int(amb[-1].split()[1])
    assert (
        witness.bit_count() == 12
        and not any(orth(witness, x) for x in sz)
        and any(orth(witness, z) for z in lz)
    )
    xlo = f6 * PX**6 * (1 - PX) ** 57
    xhi, fail = xbound(L, 63, f6)
    zl, zu = zbound(units, 63)
    zl + xlo - zl * xlo
    zu + xhi - zu * xhi
    prior = json.loads((D / "qec64-parity-next1112.json").read_text())["selected"]

    def out(code, u, n, xl, xu, lc, fc, virt):
        zl, zu = zbound(u, n)
        lo = zl + xl - zl * xl
        hi = zu + xu - zu * xu
        return {
            "z_units": u,
            "X_logical_weights_0_through_14": lc[:15],
            "X_failure_count_upper_weights_1_through_7": fc,
            "X_failure_lower": float(xl),
            "X_failure_upper": float(xu),
            "failure_lower": float(lo),
            "failure_upper": float(hi),
            "exact_lower": str(lo),
            "exact_upper": str(hi),
            "allocated_per_logical": 4,
            "strictly_worse_block_failure_than_T12": lo > Fraction(prior["exact_upper"]),
            **as_json(code),
            "virtual": virt,
        }

    first = out(initial, units, 63, xlo, xhi, L, fail, virtual(initial))
    first.update(
        {
            "selector": sel,
            "X_classical_weight_histogram": A,
            "X_dual_weight_histogram": B,
            "X_stabilizer_weight_histogram": S,
            "exact_weight6_ML_failure_patterns": f6,
            "ambiguity_syndrome_group_histogram": groups,
            "weight12_logical_witness": str(witness),
        }
    )
    # Exact Z screen all T1/T2 (no assumption that added logical check preserves cyclic symmetry).
    p = screen_panel(initial)
    picks = []
    for w in (1, 2):
        rows = []
        for pos in itertools.combinations(range(63), w):
            T = sum(1 << q for q in pos)
            rows.append((score_extension(p, T), T))
        rows.sort()
        picks.extend(rows[:24])
    if existing:
        assert picks == [
            tuple(map(int, l.split())) for l in (work / "parity-top.txt").read_text().splitlines()
        ]
    else:
        (work / "parity-top.txt").write_text("\n".join(f"{u} {T}" for u, T in picks) + "\n")
    # Only the X centralizer (old Z checks) is cyclic/Frobenius invariant.
    active = sz[:-1]
    for a, b in ((1, 1), (2, 0)):
        assert len(basis(active + [permutation(v, a, b) for v in active])) == len(active)
    ors = sorted({orbit(T) for _, T in picks})
    inp = " ".join(map(str, [len(active), len(ors), *active, *ors])) + "\n"
    wb = command("parityweight", inp, work / "parityweight.log").splitlines()
    weights = {T: macwilliams(list(map(int, l.split())), 64) for T, l in zip(ors, wb, strict=False)}
    shortlist = []
    for u, T in picks:
        A = weights[orbit(T)].copy()
        A[0] -= 1
        A[T.bit_count() + 1] -= 1
        # Original X stabilizer min16, transformed by T<=2 plus spectator
        # cannot introduce another physical stabilizer <=14.
        xu, fc = xbound(A, 64)
        zl, zu = zbound(u, 64)
        h = zu + xu - zu * xu
        shortlist.append((h, T, u, A, fc, xu))
    shortlist.sort()
    h, T, u, A, fc, xu = shortlist[0]
    selected = extension(initial, T)
    assert oracle64(selected) == u
    # Direct actual selected dual histogram, not merely orbit-equivalent one.
    B2 = list(
        map(
            int,
            command(
                "parityweight",
                " ".join(map(str, [len(active), 1, *active, T])) + "\n",
                work / "selectedweight.log",
            ).split(),
        )
    )
    C2 = macwilliams(B2, 64)
    assert macwilliams(C2, 64) == B2
    S2 = hist(selected[0], 64)
    L2 = [a - b for a, b in zip(C2, S2, strict=False)]
    assert L2[:15] == A[:15]
    xu, fc = xbound(L2, 64)
    # Active-only wt6 ambiguity events and their exact logical distinctions
    # are preserved in physical spectator-X=0 sector.
    xl = f6 * PX**6 * (1 - PX) ** 58
    fin = out(selected, u, 64, xl, xu, L2, fc, virtual(selected))
    fin.update(
        {
            "attachment_sites": [q for q in range(63) if T >> q & 1],
            "attachment_mask": str(T),
            "X_classical_weight_histogram": C2,
            "X_dual_weight_histogram": B2,
            "X_stabilizer_weight_histogram": S2,
            "active_only_X6_failure_lower_patterns": f6,
        }
    )
    return {
        "source_APEDP_head": SOURCE,
        "source_GTC_head": GTC,
        "frozen_T12_exact_lower": prior["exact_lower"],
        "frozen_T12_exact_upper": prior["exact_upper"],
        "physical_allocated": 64,
        "logical_qubits": 16,
        "logical_capacity_increase_fraction": Fraction(16 - 12, 12).__float__(),
        "base_root_parameters": PAR,
        "logical_selectors_exactly_scored": len(rank),
        "selector_minimum_ties": sum(s == units for s, _ in rank),
        "initial": first,
        "spectator_Z_exact_candidates": {"T1": 63, "T2": 1953},
        "spectator_X_shortlist_per_size": 24,
        "selected": fin,
        "digests": {
            p.name: sha(p)
            for p in (
                work / "groups.txt",
                work / "selector.log",
                work / "zweight.log",
                work / "xambig.log",
                work / "parity-top.txt",
                work / "parityweight.log",
                work / "selectedweight.log",
            )
        },
        "scope": "64/16 research rate/error option, ideal iid biased code-capacity X7/Z4. Exact selected block-failure intervals; both candidate-specific strictly worse than frozen 64/12 block failure despite higher logical capacity. No hardware/circuit threshold or global optimum claim.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-artifacts", type=Path)
    args = parser.parse_args()
    if args.reuse_artifacts:
        r = run(args.reuse_artifacts, True)
    else:
        with tempfile.TemporaryDirectory() as td:
            r = run(Path(td))
    (D / "qec64-k16-study.json").write_text(json.dumps(r, indent=2) + "\n")
