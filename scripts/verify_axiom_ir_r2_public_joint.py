"""Re-read joint public-prefix proof receipts, conditional on pinned clean starts.
GTC is used only as proposer. APEDP verifies every emitted local signed step.
Independently sweep interval coverage in source coordinates, not emitted layout.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from apedp_dyn.omega_qdc_virtual import verify_virtual

EXPECTED = "3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3"


def sha(p):
    with open(p, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def sweep(ranges, p, end):
    delta = np.zeros(end - p + 1, dtype=np.int16)
    by = defaultdict(list)
    for q, a, b in ranges:
        if not a <= b:
            raise ValueError("range")
        by[q].append((a, b))
        x = max(p, a)
        y = min(end, b)
        if x < y:
            delta[x - p] += 1
            delta[y - p] -= 1
    for intervals in by.values():
        z = sorted(intervals)
        if any(b > c for (a, b), (c, d) in zip(z, z[1:])):
            raise ValueError("same-wire overlap")
    counts = np.cumsum(delta)[:-1]
    if min(counts) < 0 or delta.sum() != 0:
        raise ValueError("interval sweep")
    positive = counts > 0
    cuts = np.flatnonzero(np.diff(np.r_[False, positive, False]))
    runs = [[int(a + p), int(b + p)] for a, b in cuts.reshape(-1, 2)]
    return dict(
        distinct_peak_coordinates_relieved=int(positive.sum()),
        wire_event_coordinates_relieved=int(counts.sum()),
        longest_contiguous_relief=max((b - a for a, b in runs), default=0),
        max_simultaneous_virtual=int(counts.max()),
        pointwise_min_local_scratch=49 - int(counts.max()),
        union=runs,
    )


def run(source, life, peak_path, receipt_path):
    from axiom_gtc.omega_qdc_virtual import propose
    from omega_qdc_dirty_lifetime import window

    peak = json.loads(Path(peak_path).read_text())
    r = json.loads(Path(receipt_path).read_text())
    if (
        sha(source) != EXPECTED
        or r["binary_sha256"] != EXPECTED
        or sha(life) != r["lifetime_sha256"]
        or sha(peak_path) != r["peak_receipt_sha256"]
        or peak["lifetime_sha256"] != r["lifetime_sha256"]
    ):
        raise ValueError("hash binding")
    life_set = {
        (int(q), int(a), int(b), kind)
        for q, a, b, kind in map(str.split, Path(life).read_text().splitlines())
    }
    outputs = []
    negative = False
    for j, row in enumerate(r["rows"]):
        p, end = row["peak_region"]
        lo, hi = row["screened_source_prefix"]
        if [p, end] != peak["peak_longest_regions"][j] or not lo <= p < end:
            raise ValueError("peak bounds")
        actual = {x for x in life_set if x[1] <= p < x[2] and x[0] >= 864 and x[0] != 874}
        legal = {tuple(x) for x in row["clean_source_lifetimes"]}
        if actual != legal or len(legal) != 24 or lo != min(a for q, a, b, k in legal):
            raise ValueError("inherited clean-start mismatch")
        if hi != min(end, lo + r["prefix_events_limit"]):
            raise ValueError("window endpoint")
        ev, dep = window(Path(source), lo, hi)
        if dep[0] != 0:
            raise ValueError("guard")
        starts = defaultdict(list)
        for q, a, b, k in legal:
            starts[a - lo].append(q)
        # Reproduce original start order exactly; proof is independent.
        starts = defaultdict(list)
        for q, a, b, k in row["clean_source_lifetimes"]:
            starts[a - lo].append(q)
        candidate = propose(ev, dict(starts), r["cap"])
        cert = verify_virtual(ev, dict(starts), candidate)
        out = cert.pop("output")
        if cert != row["verification"] or cert["source_sha256"] != row["source_digest"]:
            raise ValueError("replay certificate mismatch")
        abs_ranges = [[q, a + lo, b + lo] for q, a, b in candidate["ranges"]]
        if abs_ranges != row["absolute_ranges"]:
            raise ValueError("range origin")
        if any(
            not any(q == w and c <= a <= b <= d for w, c, d, k in legal) for q, a, b in abs_ranges
        ):
            raise ValueError("range exceeds lifetime")
        profile = sweep(abs_ranges, p, end)
        if any(row[k] != v for k, v in profile.items()):
            raise ValueError("profile mismatch")
        if (
            len(out) - len(ev) != row["added_instructions"]
            or sum(g[0] & 127 == 49 for g in out) - sum(g[0] & 127 == 49 for g in ev)
            != row["added_ccx"]
        ):
            raise ValueError("cost mismatch")
        h = [g for g in ev if g[0] & 127 == 80]
        if h != [g for g in out if g[0] & 127 == 80] or len(h) != row["hmr_events_preserved"]:
            raise ValueError("HMR changed")
        if j == 0:
            bad = dict(starts)
            bad.pop(next(iter(bad)))
            try:
                verify_virtual(ev, bad, candidate)
            except ValueError:
                negative = True
            else:
                raise ArithmeticError("removed clean premise accepted")
        outputs.append(
            {
                "peak_region": [p, end],
                "source_sha256": cert["source_sha256"],
                "candidate_sha256": cert["candidate_sha256"],
                "clean_start_premises": len(legal),
                **profile,
            }
        )
    for k in ("distinct_peak_coordinates_relieved", "wire_event_coordinates_relieved"):
        if r[k] != sum(o[k] for o in outputs):
            raise ValueError("sum")
    for k in ("max_simultaneous_virtual", "longest_contiguous_relief"):
        if r[k] != max(o[k] for o in outputs):
            raise ValueError("max")
    if not negative or r["whole_decoder_emitted"] or r["entire_peak_coverage"]:
        raise ValueError("scope")
    return {
        "status": "INDEPENDENT_EXACT_LOCAL_JOINT_REPLAY",
        "source_sha256": EXPECTED,
        "receipt_sha256": sha(receipt_path),
        "inherited_lifetime_sha256": sha(life),
        "rows": outputs,
        "removed_clean_premise_rejected": negative,
        "distinct_peak_coordinates_relieved": r["distinct_peak_coordinates_relieved"],
        "wire_event_coordinates_relieved": r["wire_event_coordinates_relieved"],
        "max_simultaneous_virtual": r["max_simultaneous_virtual"],
        "longest_contiguous_relief": r["longest_contiguous_relief"],
        "all_clean_source_starts_are_conditional_on_inherited_scanner_receipt": True,
        "global_width_claimed": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source", "life", "peak", "receipt"):
        p.add_argument(n)
    a = p.parse_args()
    print(json.dumps(run(a.source, a.life, a.peak, a.receipt), indent=2, sort_keys=True))
