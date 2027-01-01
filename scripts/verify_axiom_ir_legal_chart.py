"""Finite legal-error counterexample panel against a chart-marker premise.

This tool uses only a hash-pinned prefix of the published KMB, not the
competitor generator code. Reconstructs columnar prefix with balanced guards,
runs the official-source runtime and builds legitimate RS syndromes independently
from explicit sparse errors. This is a falsification test, not a DQI score.
"""

import argparse
import hashlib
import json
import mmap
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

EXPECTED = "3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3"
KICKMIX_SHA = "d965e0ad42e7e3a147d4b28d6971a517f772dd79795cfc364be2fe9ffe3a7b80"
CUT = 15160278  # exclusive; first CSWAP is at this event
MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
MODULUS = 0x1053
ALPHA = 2


def sha(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def gf_mul(a, b):
    if not (0 <= a < 4096 and 0 <= b < 4096):
        raise ValueError("GF input")
    out = 0
    while b:
        if b & 1:
            out ^= a
        a <<= 1
        if a & 4096:
            a ^= MODULUS
        b >>= 1
    return out


def rs_syndromes(errors):
    """S_i=sum e_j alpha^((i+1)j), i=0..69."""
    if len(errors) > 35 or len({p for p, v in errors}) != len(errors):
        raise ValueError("invalid error weight/positions")
    exp = [1]
    for _ in range(4094):
        exp.append(gf_mul(exp[-1], ALPHA))
    if len(set(exp)) != 4095 or gf_mul(exp[-1], ALPHA) != 1:
        raise ArithmeticError("primitive power table")
    out = [0] * 70
    for p, v in errors:
        if not (type(p) is int and type(v) is int and 0 <= p < 4095 and 0 < v < 4096):
            raise ValueError("invalid sparse error")
        for i in range(70):
            out[i] ^= gf_mul(v, exp[((i + 1) * p) % 4095])
    return out


def extract_prefix(source, target):
    if sha(source) != EXPECTED:
        raise ValueError("public source digest mismatch")
    with open(source, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:16] != MAGIC:
            raise ValueError("magic")
        version, nq, nb, nr, *counts = struct.unpack_from("<4I9Q", mm, 16)
        if (version, nq, nb, nr) != (2, 889, 155314, 4165):
            raise ValueError("headers")
        p = 104
        for _ in range(nr):
            k, n = struct.unpack_from("<QQ", mm, p)
            if k != 0 or p + 16 + n > len(mm):
                raise ValueError("register section")
            p += 16 + n
        reg_end = p
        sec = {}
        while p < len(mm):
            k, n = struct.unpack_from("<QQ", mm, p)
            p += 16
            if k in sec or p + n > len(mm):
                raise ValueError("columns")
            sec[k] = (p, n)
            p += n
        if set(sec) != set(range(1, 12)) or sec[10][1] != 0 or mm[sec[11][0] :] != bytes(8):
            raise ValueError("unexpected metadata")
        op = np.frombuffer(mm, dtype="u1", count=CUT, offset=sec[1][0])
        if mm[sec[1][0] + CUT] != 50:
            raise ValueError("cut is not unguarded CSWAP")
        depth = np.cumsum((op == 129).astype(np.int32) - (op == 1))
        if min(depth) < 0 or depth[-1] != 0:
            raise ValueError("cut has unbalanced guards")
        h = np.bincount(op, minlength=256)
        del op, depth
        c3, c2, c1 = (int(sum(h[k] for k in range(256) if k & 48 == j * 16)) for j in (3, 2, 1))
        cb = int(sum(h[k] for k in range(256) if k & 64))
        cc = int(sum(h[k] for k in range(256) if k & 128))
        lengths = {
            1: CUT,
            2: 4 * c3,
            3: 4 * c3,
            4: 4 * c3,
            5: 4 * c2,
            6: 4 * c2,
            7: 4 * c1,
            8: 4 * cb,
            9: 4 * cc,
            10: 0,
            11: 8,
        }
        prefix_nb = (
            max(
                49139,
                max(
                    int(
                        np.frombuffer(
                            mm, dtype="<u4", count=lengths[k] // 4, offset=sec[k][0]
                        ).max()
                    )
                    for k in (8, 9)
                ),
            )
            + 1
        )
        with open(target, "wb") as out:
            out.write(MAGIC)
            out.write(
                struct.pack("<4I9Q", version, nq, prefix_nb, nr, CUT, c3, c2, c1, cb, cc, 0, 0, 0)
            )
            out.write(mm[104:reg_end])
            for k, n in lengths.items():
                a, old = sec[k]
                if n > old:
                    raise ValueError("prefix column bounds")
                out.write(struct.pack("<QQ", k, n))
                for start in range(0, n, 1 << 20):
                    out.write(mm[a + start : a + min(start + (1 << 20), n)])
    return {
        "prefix_sha256": sha(target),
        "prefix_exclusive_event": CUT,
        "opcode_histogram": {str(i): int(v) for i, v in enumerate(h) if v},
        "prefix_bytes": Path(target).stat().st_size,
    }


def sample_cases(high_weight=False):
    # Weight stratification: these are legal verifier-domain words, but not a
    # probabilistic confidence panel and not an estimate of contest frequency.
    rng = np.random.default_rng(20261228 if high_weight else 20261227)
    rows = []
    for k in (34, 35) if high_weight else (0, 1, 2, 3, 7, 17, 34, 35):
        for j in range(32 if high_weight else 8):
            pos = rng.choice(4095, size=k, replace=False)
            val = rng.integers(1, 4096, size=k)
            rows.append(sorted((int(p), int(v)) for p, v in zip(pos, val)))
    return rows


def unpack(v):
    return (((v[:, :, None] >> np.arange(12)) & 1) == 1).transpose(1, 2, 0).reshape(-1, len(v))


def pack_native_input(c, s, m, seed, path):
    """Physical register IDs from pinned parsed prefix; no presumed layout."""
    words = np.zeros(889 + 155314, dtype="<u8")
    reg = c.register_data
    sqids = np.array([q.id for i in range(70) for q in reg[f"S{i}"]])
    ebids = np.array([b.id for i in range(4095) for b in reg[f"E{i}"]])
    words[sqids] = np.packbits(unpack(s), axis=1, bitorder="little").copy().view("<u8").ravel()
    words[889 + ebids] = (
        np.packbits(unpack(m), axis=1, bitorder="little").copy().view("<u8").ravel()
    )
    with open(path, "wb") as w:
        w.write(struct.pack("<Q", seed))
        w.write(words.tobytes())


def native_carry(executable, source, c, s, m, seed, root):
    inp = Path(root) / "packed-in.bin"
    out = Path(root) / "packed-out.bin"
    pack_native_input(c, s, m, seed, inp)
    subprocess.run([executable, str(source), str(inp), str(out)], check=True)
    w = np.fromfile(out, dtype="<u8")
    if len(w) != 25:
        raise ValueError("native output size")
    x = []
    for l in range(64):
        bits = [int(a) >> l & 1 for a in w]
        x.append(
            [
                sum(v << j for j, v in enumerate(bits[:12])),
                sum(v << j for j, v in enumerate(bits[12:24])),
                bits[24],
            ]
        )
    return x


def run(source, native=None, high_weight=False, full_check=False):
    import kickmix as km

    if sha(km.__file__) != KICKMIX_SHA:
        raise ValueError("runtime digest mismatch")
    f = km.GF2Field(12)
    if f.modulus != MODULUS or f.primitive_element != ALPHA:
        raise ValueError("field convention")
    # Exhaust per-element multiplication by alpha against the reference.
    if any(gf_mul(v, ALPHA) != f.mul(v, ALPHA) for v in range(4096)):
        raise ArithmeticError("field convention validation")
    cases = sample_cases(high_weight)
    s = np.array([rs_syndromes(e) for e in cases], dtype=np.int64)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "gauge-prefix.kmb"
        meta = extract_prefix(source, path)
        c = km.Circuit.from_file(str(path))
        if len(c) != CUT or c.num_qubits != 889:
            raise ValueError("runtime prefix shape")
        regs = c.register_data
        sq = km.array([b for i in range(70) for b in regs[f"S{i}"]])
        eb = km.array([b for i in range(4095) for b in regs[f"E{i}"]])
        all_carry = km.array([km.q(i) for i in range(840, 864)] + [km.q(874)])
        panels = []
        for m_seed, h_seed in [(11, 12), (21, 22), (31, 32)]:
            m = np.random.default_rng(m_seed).integers(
                0, 4096, size=(len(cases), 4095), dtype=np.int64
            )
            sim = km.Simulator(batch_size=len(cases), seed=h_seed)
            sim.use_same_registers_as(c)
            sim.write_across_shots(sq, unpack(s))
            sim.write_across_shots(eb, unpack(m))
            sim.do(c)
            r = sim.read_across_shots(all_carry).astype(np.int64)
            x = r[:12].T @ (1 << np.arange(12))
            y = r[12:24].T @ (1 << np.arange(12))
            flag = r[24]
            witnesses = [
                {
                    "index": i,
                    "weight": len(cases[i]),
                    "sparse_errors": cases[i],
                    "syndromes": s[i].tolist(),
                    "low": int(x[i]),
                    "high": int(y[i]),
                    "flag": int(flag[i]),
                }
                for i in range(len(cases))
                if x[i] and y[i] & 2048
            ]
            actual_rows = [[int(a), int(b), int(g)] for a, b, g in zip(x, y, flag)]
            native_rows = native_carry(native, source, c, s, m, h_seed, d) if native else None
            if native_rows is not None and native_rows != actual_rows:
                raise ArithmeticError("independent native basis replay disagrees")
            panels.append(
                {
                    "native_basis_replay_matches": native_rows == actual_rows if native else None,
                    "mbuc_seed": m_seed,
                    "runtime_seed": h_seed,
                    "carry_rows": actual_rows,
                    "zero_carry_count": int(np.count_nonzero((x == 0) & (y == 0))),
                    "flag_matches_low_zero": bool(np.all(flag == (x == 0))),
                    "forbidden_high_msb_count": len(witnesses),
                    "first_counterexample": witnesses[0] if witnesses else None,
                }
            )
    full_report = None
    if full_check:
        full = km.Circuit.from_file(str(source))
        regs = full.register_data
        sq = km.array([b for i in range(70) for b in regs[f"S{i}"]])
        eb = km.array([b for i in range(4095) for b in regs[f"E{i}"]])
        anc = km.array([km.q(i) for i in range(full.num_qubits) if km.q(i) not in set(sq)])
        m = np.random.default_rng(11).integers(0, 4096, size=(len(cases), 4095), dtype=np.int64)
        expected = np.array(
            [
                sum((v & int(m[l, p])).bit_count() for p, v in errors) & 1
                for l, errors in enumerate(cases)
            ],
            dtype=bool,
        )
        sim = km.Simulator(batch_size=len(cases), seed=12)
        sim.use_same_registers_as(full)
        sim.write_across_shots(sq, unpack(s))
        sim.write_across_shots(eb, unpack(m))
        sim.do(full)
        val_err = (sim.read_across_shots(sq) != unpack(s)).any(axis=0) | sim.read_across_shots(
            anc
        ).any(axis=0)
        ph_err = (sim.read_phase_flipped_across_shots() != expected) & ~val_err
        full_report = {
            "value_errors": np.flatnonzero(val_err).tolist(),
            "phase_errors": np.flatnonzero(ph_err).tolist(),
            "shots": len(cases),
            "mbuc_seed": 11,
            "runtime_seed": 12,
            "official_score_run": False,
        }
    return {
        "status": "FALSIFIED_ON_LEGAL_RS_WORD"
        if any(p["forbidden_high_msb_count"] for p in panels)
        else "NO_COUNTEREXAMPLE_ON_FINITE_PANEL_ONLY",
        "full_decoder_control": full_report,
        "source_sha256": EXPECTED,
        "runtime_sha256": KICKMIX_SHA,
        "prefix": meta,
        "legal_weight_max": 35,
        "field_modulus": MODULUS,
        "primitive_element": ALPHA,
        "panel_cases": cases,
        "panels": panels,
        "measurement_and_mbuC_dependency_not_proven": True,
        "official_score_run": False,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--native")
    p.add_argument("--high-weight", action="store_true")
    p.add_argument("--full-check", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(run(a.source, a.native, a.high_weight, a.full_check), indent=2, sort_keys=True)
    )
