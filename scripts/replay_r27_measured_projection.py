"""Replay the exact pinned R27 terminal evidence locally, no archive code run."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import zipfile

from apedp_dyn.measured_projection_certificate import verify_measured_projection

_MEMBERS = {
    "r27/A-measured-schedule.json.gz": (
        20778466,
        "5e484067537d439172129fb72e625ddd9a6f4d27f57479258c070088af32c35b",
    ),
    "r27/A-measured.json": (
        42644,
        "6909e1baa96f2832342acfce56476e31132537d1646e84d4907d8093c42d5c0e",
    ),
    "r27/A-terminal-only.kmx": (
        2535411,
        "f884ac44654e6e2f4f1f15f2280548201a3c07431464a6b787b0011c2f771c4e",
    ),
}
_ARITY = {
    "X": 1,
    "CX": 2,
    "SWAP": 2,
    "CCX": 3,
    "NEG": 0,
    "Z": 1,
    "CZ": 2,
    "HMR": 1,
    "BIT_STORE0": 0,
    "BIT_INVERT": 0,
}


def parse_kmx(lines):
    out = []
    for line in lines.splitlines():
        if not line.strip():
            continue
        t = line.split()
        op = t[0]
        if op not in _ARITY:
            raise ValueError(f"unsupported gate {op}")
        k = _ARITY[op]
        if len(t) < k + 1 or any(not re.fullmatch(r"q[0-9]+", s) for s in t[1 : k + 1]):
            raise ValueError("invalid quantum operands")
        q = tuple(int(s[1:]) for s in t[1 : k + 1])
        tail = t[k + 1 :]
        b = g = None
        if op in ("HMR", "BIT_STORE0", "BIT_INVERT"):
            if not tail or not re.fullmatch(r"b[0-9]+", tail[0]):
                raise ValueError("invalid classical destination")
            b = int(tail.pop(0)[1:])
        if op in ("NEG", "Z", "CZ", "BIT_INVERT"):
            if len(tail) != 2 or tail[0] != "if" or not re.fullmatch(r"b[0-9]+", tail[1]):
                raise ValueError("invalid classical guard")
            g = int(tail[1][1:])
            tail = []
        if tail:
            raise ValueError("extra operands")
        out.append((op, q, b, g))
    return out


def replay(archive):
    with zipfile.ZipFile(archive) as z:
        data = {}
        for name, (size, digest) in _MEMBERS.items():
            if z.namelist().count(name) != 1 or z.getinfo(name).file_size != size:
                raise ValueError(f"member identity mismatch: {name}")
            raw = z.read(name)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"member hash mismatch: {name}")
            data[name] = raw
    # Size and exact hash checked before decompressing the pinned gzip member.
    schedule = json.loads(gzip.decompress(data["r27/A-measured-schedule.json.gz"]))
    meta = json.loads(data["r27/A-measured.json"])
    ops = parse_kmx(data["r27/A-terminal-only.kmx"].decode())
    result = verify_measured_projection(868, 900, 901, schedule, meta["trace"], ops)
    i = next(
        i
        for i, o in enumerate(ops)
        if o[0] == "Z" and o[3] is not None and i < meta["trace"][0]["start"]
    )
    mutant = ops.copy()
    mutant[i] = ("NEG", (), None, ops[i][3])
    try:
        verify_measured_projection(868, 900, 901, schedule, meta["trace"], mutant)
    except AssertionError:
        result["phase_mutant_rejected"] = True
    else:
        raise AssertionError("phase mutant accepted")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    print(json.dumps(replay(parser.parse_args().archive), indent=2))
