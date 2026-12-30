"""Compositional checker for complete contiguous chart packets.
The false branch is identity; active branch proof must return identical
representation. Reject any gap, extra physical slot or unproved join.
"""

from .omega_chart_certificate import COSTED, chart, gate, verify_chart


def verify_packets(n, initial, source, candidate, *, slots=None):
    w = candidate["width"]
    start = chart(candidate["initial"], n, w)
    expected = chart(
        {
            "slots": list(slots)
            if slots is not None
            else [q for q in range(n) if q not in initial],
            "relations": [[q, p] for q, p in initial.items()],
        },
        n,
        w,
    )
    if start != expected or type(candidate["complete"]) is not bool:
        raise ValueError("initial packet chart")
    c = start
    pos = 0
    ops = []
    checks = []
    seen = set()
    rb = candidate.get("random_base")
    if rb is not None and (
        type(rb) is not int or any(v is not None and v >= rb for g in source for v in g[2:])
    ):
        raise ValueError("reservoir overlap")
    for p in candidate["packets"]:
        a, b = p["start"], p["end"]
        r = p["proof"]
        if a != pos or not a < b <= len(source):
            raise ValueError("packet gap")
        if chart(r["initial"], n, w) != c or (not r["complete"] and b != candidate["source_steps"]):
            raise ValueError("packet entry")
        if p["kind"] == "guard":
            if source[a][0] != "PUSH_CONDITION" or source[b - 1][0] != "POP_CONDITION":
                raise ValueError("guard boundary")
            depth = 0
            for i, g in enumerate(source[a:b], a):
                depth += (g[0] == "PUSH_CONDITION") - (g[0] == "POP_CONDITION")
                if depth < 0 or (i < b - 1 and not depth):
                    raise ValueError("guard packet")
            if depth:
                raise ValueError("guard imbalance")
            sub = source[a + 1 : b - 1]
            off = a + 1
            chunk = [source[a]] + r["operations"] + [source[b - 1]]
        elif p["kind"] == "plain":
            if any(g[0] in ("PUSH_CONDITION", "POP_CONDITION") for g in source[a:b]):
                raise ValueError("plain packet")
            sub = source[a:b]
            off = a
            chunk = r["operations"]
        else:
            raise ValueError("kind")
        if r["source_steps"] != len(sub) or r.get("random_base") != (
            None if rb is None else rb + off
        ):
            raise ValueError("packet identity")
        rr = dict(r["initial"]["relations"])
        checks.append(verify_chart(n, rr, sub, r, slots=r["initial"]["slots"]))
        nc = chart(r["final"], n, w)
        if p["kind"] == "guard" and nc != c:
            raise ValueError("active/false chart join")
        for _, id_, _ in r.get("reservoir", []):
            if id_ in seen:
                raise ValueError("random outcome reuse")
            seen.add(id_)
        c = nc
        pos = b
        ops.extend(chunk)
    if (
        pos != candidate["source_steps"]
        or candidate["complete"] != (pos == len(source))
        or c != chart(candidate["final"], n, w)
    ):
        raise ValueError("incomplete chain")
    if [gate(g, w) for g in ops] != [gate(g, w) for g in candidate["operations"]]:
        raise ValueError("serialized operation mismatch")
    costed = sum(g[0] in COSTED for g in ops)
    if (
        costed != candidate["costed"]
        or sum(g[0] in COSTED for g in source[:pos]) != candidate["source_costed"]
    ):
        raise ValueError("cost")
    return {
        "status": "EXACT_CONTIGUOUS_PACKET_CHAIN_ON_ENTRY_DOMAIN",
        "packets": len(checks),
        "source_steps": pos,
        "width": w,
        "costed": costed,
        "independent_random_outcomes": len(seen),
        "complete": candidate["complete"],
    }
