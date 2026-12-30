"""Actual GTC SparseQuantum physical Clifford encoding/recovery for selected k12.

One encoded basis branch and a two-branch logical Bell state fit existing
sparse cap. Full arbitrary 12-logical state is explicitly not materialized.
"""

import hashlib
import itertools
import json
import math
import random
import subprocess
from collections import Counter
from pathlib import Path

from qec64_highrate import make_family, orth

D = Path(__file__).parent


def rref(rows):
    a = list(rows)
    j = 0
    cols = []
    for q in range(64):
        i = next((i for i in range(j, len(a)) if a[i] >> q & 1), None)
        if i is None:
            continue
        a[i], a[j] = a[j], a[i]
        for k in range(len(a)):
            if k != j and a[k] >> q & 1:
                a[k] ^= a[j]
        cols.append(q)
        j += 1
    assert j == len(a)
    for i, p in enumerate(cols):
        assert all((v >> p & 1) == (k == i) for k, v in enumerate(a))
    return list(zip(cols, a, strict=False))


def wordspan(rows):
    words = [0]
    for v in rows:
        words += [w ^ v for w in words]
    return set(words)


def prepare(rows):
    from axiom_gtc.sparse_quantum import SparseQuantum

    q = SparseQuantum(64, max_support=1_000_000, max_steps=4096)
    for pivot, row in rref(rows):
        q.gate("H", pivot)
        for t in range(64):
            if t != pivot and row >> t & 1:
                q.gate("CNOT", pivot, t)
    assert q.support == 1 << len(rows) and q.h == len(rows)
    assert set(q._state) == wordspan(rows) and set(q._state.values()) == {(1, 0)}
    return q


def label(mask, rows):
    return sum(orth(mask, r) << i for i, r in enumerate(rows))


def make_decoder(checks, logicals):
    table = {}
    for w in range(4):
        for pos in itertools.combinations(range(64), w):
            m = sum(1 << q for q in pos)
            s = label(m, checks)
            l = label(m, logicals)
            if s in table:
                assert table[s][1] == l
            else:
                table[s] = (m, l)
    return table


def pauli(q, x, z):
    for p in range(64):
        if z >> p & 1:
            q.gate("Z", p)
        if x >> p & 1:
            q.gate("X", p)


def run(receipt):
    r = json.loads(receipt.read_text())["selected_k12"]
    code = tuple(list(map(int, r[k])) for k in ("sx", "sz", "lx", "lz"))
    sx, sz, lx, lz = code
    assert code == make_family(tuple(r["root_parameters"]))
    q = prepare(sx)
    basis_steps = q.steps
    assert {label(v, lz) for v in q._state} == {0}
    assert all(not label(v, sz) for v in q._state)
    del q
    q = prepare([*sx, lx[0] ^ lx[1]])
    bell_steps = q.steps
    labels = Counter(label(v, lz) for v in q._state)
    assert labels == {0: 1 << 18, 3: 1 << 18}
    assert all(not label(v, sz) for v in q._state)
    # Apply physical logical Z0, verify exact Bell phase, then restore.
    pauli(q, 0, lz[0])
    assert all(a == ((-1 if label(v, lz) & 1 else 1), 0) for v, a in q._state.items())
    pauli(q, 0, lz[0])
    assert set(q._state.values()) == {(1, 0)}
    # Apply physical logical X0; Bell label changes 0,3→1,2 with same support.
    pauli(q, lx[0], 0)
    assert Counter(label(v, lz) for v in q._state) == {1: 1 << 18, 2: 1 << 18}
    pauli(q, lx[0], 0)
    assert Counter(label(v, lz) for v in q._state) == labels
    # Actual syndrome decoder tables verify every <=3 bit-component pattern
    # has no different-logical-label ambiguity, including fixed spectator.
    xt = make_decoder(sz, lz)
    zt = make_decoder(sx, lx)
    rng = random.Random(261229)
    cases = []
    for site in range(64):
        for kind in (1, 2, 3):
            cases.append(((1 << site) if kind & 1 else 0, (1 << site) if kind & 2 else 0))
    for _ in range(128):
        x = z = 0
        for site in rng.sample(range(64), 2):
            k = rng.randrange(1, 4)
            x |= (k & 1) << site
            z |= (k >> 1) << site
        cases.append((x, z))
    for x, z in cases:
        a = xt[label(x, sz)][0]
        b = zt[label(z, sx)][0]
        assert label(x ^ a, sz + lz) == 0 and label(z ^ b, sx + lx) == 0
    # Two actual physical frame/recovery tests on encoded sparse Bell state.
    for x, z in (cases[31], cases[-1]):
        pauli(q, x, z)
        a = xt[label(x, sz)][0]
        b = zt[label(z, sx)][0]
        pauli(q, a, b)
        assert Counter(label(v, lz) for v in q._state) == labels
        assert set(q._state.values()) in ({(1, 0)}, {(-1, 0)})
    # A true encoded logical phase is undetectable by checks but changes Bell.
    assert label(lz[0], sx) == 0 and label(lz[0], lx) == 1
    pauli(q, 0, lz[0])
    assert len(set(q._state.values())) == 2
    # Full dense logical superposition would exceed physical sparse limit.
    assert (1 << (len(sx) + len(lx))) > q.max_support
    from axiom_gtc import sparse_quantum

    engine = Path(sparse_quantum.__file__)
    try:
        gtc_head = subprocess.check_output(
            ["git", "-C", str(engine.parent), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        gtc_head = None
    return {
        "source_GTC_head": gtc_head,
        "sparse_engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "source_APEDP_head": r.get("source_APEDP_head", "c2859609db5596bbd2c5037c6385560a8172f414"),
        "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
        "physical_allocated": 64,
        "logical_qubits": 12,
        "basis_branch_support": 1 << 18,
        "full_arbitrary_logical_support": 1 << 30,
        "actual_sparse_bell_support": q.support,
        "actual_encoded_basis_gates": basis_steps,
        "actual_encoded_bell_gates": bell_steps,
        "actual_total_bell_physical_gates": q.steps,
        "basis_and_bell_all_words_checked": (1 << 18) + (1 << 19),
        "bit_component_patterns_per_axis": sum(math.comb(64, w) for w in range(4)),
        "decoder_x_syndromes": len(xt),
        "decoder_z_syndromes": len(zt),
        "algebraic_recovery_cases": len(cases),
        "actual_physical_bell_recoveries": 2,
        "actual_physical_logical_XZ_controls": 5,
        "undetectable_logical_control": True,
        "scope": "Actual GTC sparse physical Clifford encoder and encoded two-branch Bell state, not generic dense 12-logical state; ideal syndrome lookup and physical Pauli gates. No noisy extraction, hardware or threshold.",
    }


if __name__ == "__main__":
    r = run(D / "qec64-highrate.json")
    (D / "qec64-highrate-sparse.json").write_text(json.dumps(r, indent=2) + "\n")
