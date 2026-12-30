"""Independent symbolic verification of measured terminal projection.

Checks the emitted gates over input symbols, independent product tags, and
independent HMR outcomes. The caller separately proves the source tensor and
entry domain. This checker does not import circuit synthesis.
"""

from __future__ import annotations


def _ids(x):
    while x:
        t = x & -x
        yield t.bit_length() - 1
        x ^= t


def _xor(xs):
    a = 0
    for x in xs:
        a ^= x
    return a


def _basis(xs):
    b = {}
    r = []
    for x in xs:
        v = x
        c = 1 << len(r)
        while v:
            k = v.bit_length() - 1
            if k not in b:
                b[k] = (v, c)
                r.append(x)
                break
            y, z = b[k]
            v ^= y
            c ^= z
    return b, r


def _rep(x, b):
    c = 0
    while x:
        k = x.bit_length() - 1
        if k not in b:
            raise AssertionError("nonlinear control not in source parity span")
        y, z = b[k]
        x ^= y
        c ^= z
    return c


def _index(x):
    return type(x) is int and x >= 0


def _validate_contract(n, constant_index, product_offset, schedule, trace, operations):
    assert _index(n) and n > 0 and _index(constant_index) and constant_index >= n
    assert _index(product_offset) and product_offset > constant_index
    W = schedule["peak"]
    assert _index(W) and W >= n
    allowed = ((1 << n) - 1) | (1 << constant_index)

    def parsed(x):
        return int(x, 16) if isinstance(x, str) else x

    rows = [parsed(x) for x in schedule["linear_outputs"]]
    assert all(_index(x) and not x & ~allowed for x in rows)
    N = len(rows)
    sv = list(schedule["source_survivors"])
    ms = list(schedule["source_measurements"])
    assert len(sv) <= W and all(_index(q) and q < N for q in sv)
    assert all(_index(q) and q < N and _index(b) for q, b in ms)
    coords = sv + [q for q, b in ms]
    assert len(coords) == N and set(coords) == set(range(N))
    assert len({b for q, b in ms}) == len(ms)
    ts = [tuple(parsed(x) for x in t) for t in schedule["terms"]]
    for i, (a, b, w) in enumerate(ts):
        controls = allowed | (((1 << i) - 1) << product_offset)
        assert _index(a) and not a & ~controls and _index(b) and not b & ~controls
        assert _index(w) and w < 1 << N
    assert len(trace) == len(ts)
    prev = 0
    for i, t in enumerate(trace):
        start, end = t["start"], t["end"]
        assert _index(start) and _index(end) and prev <= start <= end <= len(operations)
        assert "index" not in t or t["index"] == i
        prev = end
    arity = {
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
    for op, q, b, g in operations:
        assert op in arity and len(q) == arity[op] and len(set(q)) == len(q)
        assert all(_index(x) and x < W for x in q)
        assert (b is not None) == (op in ("HMR", "BIT_STORE0", "BIT_INVERT"))
        assert (g is not None) == (op in ("NEG", "Z", "CZ", "BIT_INVERT"))
        assert b is None or _index(b)
        assert g is None or _index(g)


def verify_measured_projection(n, constant_index, product_offset, schedule, trace, operations):
    if not __debug__:
        raise RuntimeError("Assertions required")
    operations = list(operations)
    _validate_contract(n, constant_index, product_offset, schedule, trace, operations)
    C = 1 << constant_index
    B = product_offset
    W = schedule["peak"]
    ts = [tuple(int(s, 16) if isinstance(s, str) else s for s in t) for t in schedule["terms"]]
    rows = [int(s, 16) if isinstance(s, str) else s for s in schedule["linear_outputs"]]
    sv = schedule["source_survivors"]
    ms = schedule["source_measurements"]
    v = [1 << i for i in range(n)] + [0] * (W - n)
    cl = {}
    phase = {}
    outcomes = 0
    ti = 0
    events = 0

    def addphase(bits, x):
        for k in _ids(bits):
            phase[k] = phase.get(k, 0) ^ x

    def prod(x, y, i):
        assert 0 <= i < len(ts)
        a, b, _ = ts[i]
        forms = [a & ~C, b & ~C]
        basis, r = _basis(forms)
        assert len(r) <= 2
        u, w, aa, bb = (_rep(z & ~C, basis) for z in (x, y, a, b))
        vals = []
        pvals = []
        for z in range(1 << len(r)):

            def ev(c, j, z=z):
                return ((c & z).bit_count() % 2) ^ bool(j & C)

            vals.append(int(ev(u, x) & ev(w, y)))
            pvals.append(int(ev(aa, a) & ev(bb, b)))

        def affine(v):
            c = v[0]
            co = [v[1 << i] ^ c for i in range(len(r))]
            if any(v[k] != (c ^ _xor(co[i] for i in _ids(k))) for k in range(len(v))):
                return None
            return (C if c else 0) ^ _xor(r[i] for i, x in enumerate(co) if x)

        d = affine(vals)
        if d is not None:
            return d
        d = affine([a ^ b for a, b in zip(vals, pvals, strict=False)])
        assert d is not None
        return d ^ (1 << (B + i))

    assert len(trace) == len(ts)
    for k, (op, q, b, g) in enumerate(operations):
        while ti < len(trace) and k >= trace[ti]["end"]:
            ti += 1
        in_term = ti < len(trace) and trace[ti]["start"] <= k < trace[ti]["end"]
        assert all(0 <= a < W for a in q) and len(set(q)) == len(q)
        if op == "X":
            assert g is None
            v[q[0]] ^= C
        elif op == "CX":
            assert g is None
            v[q[1]] ^= v[q[0]]
        elif op == "SWAP":
            assert g is None
            v[q[0]], v[q[1]] = v[q[1]], v[q[0]]
        elif op == "CCX":
            assert g is None and in_term
            v[q[2]] ^= prod(v[q[0]], v[q[1]], ti)
            events += 1
        elif op in ("NEG", "Z", "CZ"):
            assert g is not None and g in cl
            x = C if op == "NEG" else v[q[0]] if op == "Z" else prod(v[q[0]], v[q[1]], ti)
            if op == "CZ":
                assert in_term
                events += 1
            addphase(cl[g], x)
        elif op == "HMR":
            assert g is None and b is not None and b not in cl
            cl[b] = 1 << outcomes
            addphase(cl[b], v[q[0]])
            v[q[0]] = 0
            outcomes += 1
        elif op == "BIT_STORE0":
            assert g is None
            cl[b] = 0
        elif op == "BIT_INVERT":
            assert g is not None and g in cl and b in cl
            cl[b] ^= cl[g]
        else:
            raise AssertionError(op)
    for i, (_, _, w) in enumerate(ts):
        for q in _ids(w):
            rows[q] ^= 1 << (B + i)
    assert v[: len(sv)] == [rows[q] for q in sv] and not any(v[len(sv) :])
    expected = {}
    for q, b in ms:
        assert b in cl
        for k in _ids(cl[b]):
            expected[k] = expected.get(k, 0) ^ rows[q]
    assert {k: v for k, v in phase.items() if v} == {k: v for k, v in expected.items() if v}
    _, r = _basis([cl[b] for q, b in ms])
    assert len(r) == len(ms)
    return {
        "verified": True,
        "width": W,
        "gates_checked": len(operations),
        "product_events": events,
        "independent_hmr_outcomes": outcomes,
        "original_measurement_rank": len(r),
        "all_symbolic_outputs": True,
        "all_symbolic_phases": True,
    }
