"""Static independent public chart motif and exact cardinality certificate.

No external generator execution. Full KMB hash and source-member hashes
pin the actual public artifact; pressure coordinates are inherited from
a separately pinned lifetime receipt, not a phase-correct global rewrite.
"""

import argparse
import ast
import hashlib
import io
import json
import mmap
import struct
import zipfile
from pathlib import Path

import numpy as np

from apedp_dyn.axiom_ir_chart_admission import (
    cardinality_bound,
    chart,
    hmr_drop_counterexample,
    inverse,
)

EXPECTED = "3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3"
ARCHIVE = "9fe082e0d22e3b95b802b0c0ba548c6798ebd869cff503446af2fb82ea11148e"
MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
FLAG = 874
START, END = 15160245, 45514654
GAP = (15160290, 45514641)


def sha(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def source_evidence(archive):
    if sha(archive) != ARCHIVE:
        raise ValueError("archive hash mismatch")
    caller = "generators/dqi/repo/tools/dqi_pair_v12/confluent_ext.py"
    nested = "generators/dqi/repo/tools/dqi_public_syed_v12/dqi_source_zip"
    member = "dqi_source/src/controller_work/night_c27/controller/rolling_tail.py"
    with zipfile.ZipFile(archive) as z, zipfile.ZipFile(io.BytesIO(z.read(nested))) as inner:
        code = z.read(caller)
        rt = inner.read(member)
    # Parse only: never import or execute the third-party source.
    tree = ast.parse(rt.decode())
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for fn, required in (
        ("gauge_prefix", {"zero_xor", "cswap"}),
        ("gauge_return", {"cswap", "erase_zero_flag"}),
    ):
        names = {
            n.func.id
            if isinstance(n.func, ast.Name)
            else n.func.attr
            if isinstance(n.func, ast.Attribute)
            else None
            for n in ast.walk(defs[fn])
            if isinstance(n, ast.Call)
        }
        if not required <= names:
            raise ValueError("source gauge operations")
    for fragment in (
        b"zero_xor(builder, carry[:12], flag[0])",
        b"builder.cswap(flag[0], carry[:12], carry[12:])",
        b"builder.cswap(record.flag, carry[:12], carry[12:])",
        b"erase_zero_flag(builder, carry[:12], record.flag)",
    ):
        if fragment not in rt:
            raise ValueError("source chart motif")
    for fragment in (
        b"gauge = Tail.gauge_prefix(builder, carry)",
        b"Tail.gauge_return(builder, carry, gauge)",
    ):
        if fragment not in code:
            raise ValueError("source caller")
    return {
        caller: hashlib.sha256(code).hexdigest(),
        nested + ":" + member: hashlib.sha256(rt).hexdigest(),
    }


def binary_evidence(path):
    if sha(path) != EXPECTED:
        raise ValueError("KMB hash mismatch")
    with Path(path).open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:16] != MAGIC:
            raise ValueError("KMB magic")
        version, nq, nb, nr, *counts = struct.unpack_from("<4I9Q", mm, 16)
        if version != 2 or nq != 889 or nr != 4165:
            raise ValueError("KMB header")
        pos = 104
        for _ in range(nr):
            k, n = struct.unpack_from("<QQ", mm, pos)
            if k != 0 or pos + 16 + n > len(mm):
                raise ValueError("register section")
            pos += 16 + n
        sections = {}
        while pos < len(mm):
            k, n = struct.unpack_from("<QQ", mm, pos)
            pos += 16
            if k in sections or pos + n > len(mm):
                raise ValueError("column")
            sections[k] = (pos, n)
            pos += n
        if set(sections) != set(range(1, 12)) or sections[1][1] != counts[0]:
            raise ValueError("column inventory")
        # Count arity ordinals from event zero. Retrieve only actual native
        # operands of relevant events, independently of LOOP's parser.
        ordinal = [0, 0, 0, 0]
        uses = []
        touched = np.zeros(nq, dtype=bool)
        for start in range(0, END, 1 << 20):
            end = min(start + (1 << 20), END)
            op = np.frombuffer(mm, dtype="u1", count=end - start, offset=sections[1][0] + start)
            for ar, cols in ((1, (7,)), (2, (5, 6)), (3, (2, 3, 4))):
                idx = np.flatnonzero(((op >> 4) & 3) == ar)
                begin = ordinal[ar]
                ordinal[ar] += len(idx)
                if end <= START:
                    continue
                values = [
                    np.frombuffer(
                        mm, dtype="<u4", count=len(idx), offset=sections[c][0] + 4 * begin
                    )
                    for c in cols
                ]
                flag = np.zeros(len(idx), dtype=bool)
                for col in values:
                    flag |= col == FLAG
                for j in np.flatnonzero(flag):
                    e = start + int(idx[j])
                    if e >= START:
                        uses.append([e, int(op[idx[j]]), [int(col[j]) for col in values]])
                a = np.searchsorted(idx, max(0, GAP[0] - start))
                b = np.searchsorted(idx, max(0, GAP[1] - start))
                if b > a:
                    for col in values:
                        touched[np.unique(col[a:b])] = True
                del values, col
            del op
    uses.sort()
    expected = (
        [[START, 49, [885, 851, FLAG]]]
        + [[15160278 + k, 50, [FLAG, 840 + k, 852 + k]] for k in range(12)]
        + [[45514641 + k, 50, [FLAG, 840 + k, 852 + k]] for k in range(12)]
        + [[45514653, 80, [FLAG]]]
    )
    if uses != expected:
        raise ValueError("flag motif mismatch")
    return {
        "chart_flag_wire": FLAG,
        "uses": uses,
        "idle_gap": list(GAP),
        "idle_gap_events": GAP[1] - GAP[0],
        "untouched_registered": [i for i in range(840) if not touched[i]],
        "untouched_scratch": [i for i in range(840, nq) if not touched[i]],
    }


def run(binary, archive, peak_receipt):
    src = source_evidence(archive)
    bin_info = binary_evidence(binary)
    r = json.loads(Path(peak_receipt).read_text())
    if r["binary_sha256"] != EXPECTED or r["peak_scratch"] != 49:
        raise ValueError("peak receipt provenance")
    ranges = r["peak_regions"]
    prior = -1
    for a, b in ranges:
        if not prior <= a < b:
            raise ValueError("peak interval order")
        prior = b
    total = sum(b - a for a, b in ranges)
    if total != r["peak_total_coordinates"]:
        raise ValueError("peak interval sum")
    covered = sum(max(0, min(b, GAP[1]) - max(a, GAP[0])) for a, b in ranges)
    for x in range(1, 4096):
        a, b = chart(x, 0), chart(0, x)
        if a[:2] != b[:2] or a[2] == b[2] or inverse(*a) != (x, 0) or inverse(*b) != (0, x):
            raise ValueError("fiber witness")
    return {
        "status": "EXACT_STATIC_CHART_MOTIF_AND_CARDINALITY_OBSTRUCTION",
        "binary_sha256": EXPECTED,
        "archive_sha256": ARCHIVE,
        "source_member_sha256": src,
        "actual_motif": bin_info,
        "inherited_peak_receipt_sha256": sha(peak_receipt),
        "inherited_peak_coords": total,
        "inherited_peak_coords_in_idle_gap": covered,
        "exact_chart_cardinality": cardinality_bound(),
        "collision_pairs_exhausted": 4095,
        "hmr_flag_drop_counterexample": hmr_drop_counterexample(1),
        "legal_DQI_reachability_proved": False,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary")
    p.add_argument("archive")
    p.add_argument("peak_receipt")
    a = p.parse_args()
    print(json.dumps(run(a.binary, a.archive, a.peak_receipt), indent=2, sort_keys=True))
