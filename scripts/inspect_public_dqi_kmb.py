"""Static bounded KMB v2 integrity check (no external code execution, no score)."""

import argparse
import hashlib
import json
import mmap
import struct
from pathlib import Path

import numpy as np

MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
S_NAMES = {f"S{i}" for i in range(70)}
E_NAMES = {f"E{i}" for i in range(4095)}


def inspect(path, expected_sha):
    path = Path(path)
    with path.open("rb") as f:
        digest_state = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest_state.update(chunk)
        digest = digest_state.hexdigest()
        if digest != expected_sha:
            raise ValueError("file digest mismatch")
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            if len(mm) < 104 or mm[:16] != MAGIC:
                raise ValueError("magic or header")
            version, nq, nb, nr, *counts = struct.unpack_from("<4I9Q", mm, 16)
            if version != 2 or nq < 840 or nb < 49140 or nr != 4165:
                raise ValueError("version or DQI register shape")
            pos = 104
            names = {}
            quantum = set()
            classical = set()
            for _ in range(nr):
                if pos + 16 > len(mm):
                    raise ValueError("register truncation")
                kind, n = struct.unpack_from("<QQ", mm, pos)
                pos += 16
                if kind != 0 or n < 8 or pos + n > len(mm):
                    raise ValueError("register section")
                sl, nv = struct.unpack_from("<II", mm, pos)
                if nv != 12 or 8 + sl + 4 * nv != n:
                    raise ValueError("register width")
                name = mm[pos + 8 : pos + 8 + sl].decode("ascii")
                if name in names or name not in S_NAMES | E_NAMES:
                    raise ValueError("register name")
                vals = struct.unpack_from("<12I", mm, pos + 8 + sl)
                for v in vals:
                    is_q = bool(v & 0x80000000)
                    v = v & 0x7FFFFFFF
                    target = quantum if name in S_NAMES else classical
                    limit = nq if name in S_NAMES else nb
                    if is_q != (name in S_NAMES) or v >= limit or v in target:
                        raise ValueError("register type, bounds or overlap")
                    target.add(v)
                names[name] = 1
                pos += n
            if set(names) != S_NAMES | E_NAMES or len(quantum) != 840 or len(classical) != 49140:
                raise ValueError("register contract")
            sections = {}
            while pos < len(mm):
                if pos + 16 > len(mm):
                    raise ValueError("section header")
                kind, n = struct.unpack_from("<QQ", mm, pos)
                pos += 16
                if kind not in range(1, 12) or kind in sections or pos + n > len(mm):
                    raise ValueError("section type or length")
                sections[kind] = (pos, n)
                pos += n
            if set(sections) != set(range(1, 12)):
                raise ValueError("missing sections")
            nops, c3, c2, c1, cbit, ccond, *extra = counts
            expected = {
                1: nops,
                2: 4 * c3,
                3: 4 * c3,
                4: 4 * c3,
                5: 4 * c2,
                6: 4 * c2,
                7: 4 * c1,
                8: 4 * cbit,
                9: 4 * ccond,
            }
            if any(sections[k][1] != v for k, v in expected.items()):
                raise ValueError("column size")
            # Header and instruction flags independently agree. This checks
            # storage encoding, not gate semantics or verifier shot outcomes.
            hist = np.zeros(256, dtype=np.int64)
            for i in range(0, nops, 1 << 20):
                count = min(1 << 20, nops - i)
                hist += np.bincount(
                    np.frombuffer(mm, dtype="u1", count=count, offset=sections[1][0] + i),
                    minlength=256,
                )
            h = {i: int(v) for i, v in enumerate(hist) if v}
            if [sum(v for k, v in h.items() if k & 48 == j * 16) for j in (3, 2, 1)] != [
                c3,
                c2,
                c1,
            ]:
                raise ValueError("arity counts")
            if (
                sum(v for k, v in h.items() if k & 64) != cbit
                or sum(v for k, v in h.items() if k & 128) != ccond
            ):
                raise ValueError("conditional/classical flag counts")
            for k in range(2, 10):
                p, n = sections[k]
                limit = nq if k <= 7 else nb
                for i in range(0, n, 1 << 22):
                    arr = np.frombuffer(
                        mm, dtype="<u4", count=min(1 << 22, n - i) // 4, offset=p + i
                    )
                    if len(arr) and int(arr.max()) >= limit:
                        del arr
                        raise ValueError("operand bounds")
                    del arr
            return {
                "status": "STATIC_KMB_V2_DQI_REGISTER_AND_COLUMN_COMPATIBLE",
                "sha256": digest,
                "bytes": len(mm),
                "width": nq,
                "fixed_syndrome_wires": len(quantum),
                "scratch_wires": nq - len(quantum),
                "classical_bits": nb,
                "mbuc_register_bits": len(classical),
                "num_ops": nops,
                "static_opcode_histogram": h,
                "scope": "hash, register shape, column lengths, flag and operand bounds only; no dynamic or official score verification",
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("sha")
    a = p.parse_args()
    print(json.dumps(inspect(a.path, a.sha), indent=2, sort_keys=True))
