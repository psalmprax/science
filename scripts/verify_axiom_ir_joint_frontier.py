"""Reproduce independent joint SCIENTIA witness instrument/schedule check.

The raw DQI source is absent: the supplied R4 projected trace is prior
receipt data. This proves native local stream and phase instrument only.
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from apedp_dyn.omega_qdc_certificate import digest
from apedp_dyn.omega_qdc_measurement import Algebra, _instrument

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "benchmarks/quantum_compilation/axiom_ir_r1_inputs/scientia_joint_frontier.json"


def verify_joint(fixture, source):
    joint = fixture["frontier"]
    j = joint["same_endpoint_joint_instruments"][0]
    p = j["proof"]
    A = Algebra(4096)
    inputs = [A.atom() for _ in range(p["data"])]
    outcomes = [A.atom() for _ in range(p["measurements"])]

    def replay(g):
        return _instrument(p["source_width"], p["data"], g, A, inputs, outcomes)

    if replay(j["source"]) != replay(j["candidate"]) or A.opaque:
        raise ValueError("joint instrument mismatch")
    if (
        digest([p["source_width"], j["source"]]) != p["source_sha256"]
        or digest([p["candidate_width"], j["candidate"]]) != p["candidate_sha256"]
    ):
        raise ValueError("instrument digest mismatch")
    correction = next(i for i, g in enumerate(j["candidate"]) if g[0] == "IF")
    bad = j["candidate"][:correction] + j["candidate"][correction + 1 :]
    if replay(j["source"]) == replay(bad):
        raise ValueError("omitted phase unexpectedly admitted")
    row = next(r for r in source["rows"] if r["witness"] == fixture["witness"])
    raw = []
    for s in row["proposal"]["steps"]:
        raw += s["pre"] + s["body"]
    raw += row["proposal"]["tail"]
    if digest(raw) != fixture["trace_sha256"]:
        raise ValueError("saved trace digest mismatch")
    schedule = defaultdict(list)
    sel = {(r["q"], *r["gap"]): r for r in joint["selected"]}
    bybit = {}
    active = set()
    out = []
    bits = {v for e in raw for v in e[2:] if v is not None}
    nat = joint["native_schedule"]
    for i, t, q, b in nat["schedule"]:
        schedule[i].append((t, q, b))
    for i in range(len(raw) + 1):
        for t, q, b in schedule[i]:
            if t == "measure":
                if q in active or b in bits or b in bybit:
                    raise ValueError("measurement collision")
                bybit[b] = (q, i)
                active.add(q)
                out.append((80, (q,), b, None))
            elif t == "restore":
                if q not in active or b not in bybit:
                    raise ValueError("restore without measurement")
                qq, start = bybit[b]
                if q != qq:
                    raise ValueError("measurement identity")
                r = sel[(q, start, i)]
                for m in r["after"]:
                    cs = tuple(j for j in range(m.bit_length()) if m >> j & 1)
                    if active.intersection(cs):
                        raise ValueError("restore reads unavailable control")
                    out.append(({0: 17, 1: 33, 2: 49}[len(cs)], cs + (q,), None, None))
                out.append((144, (q,), None, b))
                active.remove(q)
            else:
                raise ValueError("schedule event")
        if i < len(raw):
            if active.intersection(raw[i][1]):
                raise ValueError("source gate touches released wire")
            out.append(raw[i])
    if (
        active
        or digest(out) != nat["candidate_sha256"]
        or len(out) != nat["candidate_events"]
        or len(out) - len(raw) != nat["extra_instructions"]
        or sum(e[0] == 49 for e in out) - sum(e[0] == 49 for e in raw) != nat["extra_ccx"]
    ):
        raise ValueError("native stream or cost mismatch")
    return {
        "status": "EXACT_LOCAL_JOINT_STREAM_AND_INSTRUMENT",
        "source_trace_sha256": fixture["trace_sha256"],
        "candidate_stream_sha256": digest(out),
        "measurements": p["measurements"],
        "data": p["data"],
        "opaque": len(A.opaque),
        "restore_order": [q for t, q, b in schedule[17123] if t == "restore"],
        "extra_ccx": nat["extra_ccx"],
        "extra_instructions": nat["extra_instructions"],
        "omitted_phase_rejected": True,
        "scope": "saved R4 trace and joint endpoint only, not global decoder or independently verified raw source",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("r4_gzip", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            verify_joint(json.loads(FIXTURE.read_text()), json.load(gzip.open(a.r4_gzip))),
            indent=2,
            sort_keys=True,
        )
    )
