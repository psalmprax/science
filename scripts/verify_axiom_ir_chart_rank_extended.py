"""Fresh finite high-weight panels to refute fixed low-degree carry invariants.
All words have weight 34/35 and legitimate RS syndromes. Each native prefix
row is repeated on the official-source runtime. No distribution or score claim.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from scripts.verify_axiom_ir_legal_chart import (
    ALPHA,
    EXPECTED,
    KICKMIX_SHA,
    MODULUS,
    extract_prefix,
    gf_mul,
    native_carry,
    sha,
    unpack,
)


def gf2rank(xs):
    b = {}
    for x in xs:
        while x:
            k = x.bit_length() - 1
            if k in b:
                x ^= b[k]
            else:
                b[k] = x
                break
    return len(b)


def quadratic(v, n):
    bits = [(v >> j) & 1 for j in range(n)]
    out = v
    idx = n
    for i in range(n):
        for j in range(i + 1, n):
            out |= (bits[i] & bits[j]) << idx
            idx += 1
    return out


def features_rank(v, n, d):
    f = v if d == 1 else [quadratic(x, n) for x in v]
    if not f:
        return 0
    return gf2rank([x ^ f[0] for x in f])


def run(source, native, batches=8):
    import kickmix as km

    if sha(km.__file__) != KICKMIX_SHA:
        raise ValueError("runtime digest")
    field = km.GF2Field(12)
    if field.modulus != MODULUS or field.primitive_element != ALPHA:
        raise ValueError("field convention")
    # Independent log table; vectorized RS formula and multiplication
    # independently checked against the simple scalar replay in earlier panel.
    ex = [1]
    for _ in range(4094):
        ex.append(gf_mul(ex[-1], ALPHA))
    if len(set(ex)) != 4095 or gf_mul(ex[-1], ALPHA) != 1:
        raise ArithmeticError("primitive")
    ex = np.array(ex, dtype=np.int64)
    log = np.zeros(4096, dtype=np.int64)
    log[ex] = np.arange(4095)
    gen = np.random.default_rng(2026122901)
    rows = []
    rare = []
    ordinary = []
    checked = []
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "prefix.kmb"
        meta = extract_prefix(source, path)
        c = km.Circuit.from_file(str(path))
        regs = c.register_data
        sq = km.array([b for i in range(70) for b in regs[f"S{i}"]])
        eb = km.array([b for i in range(4095) for b in regs[f"E{i}"]])
        carry = km.array([km.q(i) for i in range(840, 864)] + [km.q(874)])
        for batch in range(batches):
            cases = []
            s = []
            for l in range(64):
                k = 34 + (l % 2)
                p = gen.choice(4095, size=k, replace=False)
                v = gen.integers(1, 4096, size=k)
                cases.append(sorted((int(a), int(b)) for a, b in zip(p, v)))
                s.append(
                    np.bitwise_xor.reduce(
                        ex[(log[v][None, :] + np.arange(1, 71)[:, None] * p[None, :]) % 4095],
                        axis=1,
                    )
                )
            s = np.array(s, dtype=np.int64)
            mseed = 301 + batch
            hseed = 501 + batch
            m = np.random.default_rng(mseed).integers(0, 4096, size=(64, 4095), dtype=np.int64)
            nr = native_carry(native, source, c, s, m, hseed, d)
            sim = km.Simulator(batch_size=64, seed=hseed)
            sim.use_same_registers_as(c)
            sim.write_across_shots(sq, unpack(s))
            sim.write_across_shots(eb, unpack(m))
            sim.do(c)
            r = sim.read_across_shots(carry).astype(np.int64)
            x = r[:12].T @ (1 << np.arange(12))
            y = r[12:24].T @ (1 << np.arange(12))
            g = r[24]
            rr = [[int(a), int(b), int(z)] for a, b, z in zip(x, y, g)]
            if rr != nr:
                raise ArithmeticError("native prefix differs")
            for i, (a, b, flag) in enumerate(rr):
                if flag != (a == 0):
                    raise ArithmeticError("chart flag mismatch")
                if not a and b:
                    rare.append(
                        {
                            "batch": batch,
                            "lane": i,
                            "x": a,
                            "y": b,
                            "flag": flag,
                            "error_word": cases[i],
                            "syndromes": s[i].tolist(),
                            "mbuc_seed": mseed,
                            "runtime_seed": hseed,
                        }
                    )
                if a and not flag:
                    ordinary.append((a << 12) | b)
            rows.extend(rr)
            checked.append(
                {
                    "batch": batch,
                    "mbuc_seed": mseed,
                    "runtime_seed": hseed,
                    "native_equals_runtime": True,
                    "error_words_sha256": __import__("hashlib")
                    .sha256(json.dumps(cases, separators=(",", ":")).encode())
                    .hexdigest(),
                }
            )
    highs = [x & 4095 for x in ordinary]
    return {
        "status": "ACTUAL_LEGAL_PREFIX_FEATURE_RANK",
        "artifact_sha256": EXPECTED,
        "runtime_sha256": KICKMIX_SHA,
        "prefix": meta,
        "sparse_error_seed": 2026122901,
        "rows": rows,
        "shot_count": len(rows),
        "legal_weights": [34, 35],
        "ordinary_count": len(ordinary),
        "high_affine_rank": features_rank(highs, 12, 1),
        "pair_affine_rank": features_rank(ordinary, 24, 1),
        "high_quadratic_affine_rank": features_rank(highs, 12, 2),
        "pair_quadratic_affine_rank": features_rank(ordinary, 24, 2),
        "high_degree2_feature_count": 78,
        "pair_degree2_feature_count": 300,
        "rare_chart_one_nonzero_high": rare,
        "zero_carry_count": sum(a == b == 0 for a, b, g in rows),
        "batch_controls": checked,
        "official_score_run": False,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("native")
    p.add_argument("--batches", type=int, default=8)
    a = p.parse_args()
    print(json.dumps(run(a.source, a.native, a.batches), indent=2, sort_keys=True))
