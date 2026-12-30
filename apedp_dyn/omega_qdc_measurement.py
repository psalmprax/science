"""Audit-only exact branchwise signed-monomial HMR/reset certificates.
HMR is an X-basis measurement followed by reset: for a basis value v and
outcome b its branch amplitude is (-1)^(b*v)/sqrt(2). We compare basis-column
Kraus amplitudes symbolically, not assume outcomes are uniform on arbitrary
superpositions. Opaque expression interning is a conservative abstraction.
"""

from .omega_qdc_certificate import digest

ZERO = frozenset()
ONE = frozenset({0})


class Algebra:
    def __init__(self, cap=96):
        self.cap = cap
        self.next = 0
        self.opaque = {}

    def atom(self):
        a = frozenset({1 << self.next})
        self.next += 1
        return a

    def hide(self, op, a, b):
        k = (op, frozenset((a, b)))
        if k not in self.opaque:
            self.opaque[k] = self.atom()
        return self.opaque[k]

    def xor(self, a, b):
        t = a ^ b
        return t if len(t) <= self.cap else self.hide("xor", a, b)

    def mul(self, a, b):
        if not a or not b:
            return ZERO
        if a == ONE:
            return b
        if b == ONE or a == b:
            return a
        if len(a) * len(b) > self.cap * 4:
            return self.hide("mul", a, b)
        t = set()
        for x in a:
            for y in b:
                z = x | y
                if z in t:
                    t.remove(z)
                else:
                    t.add(z)
        return frozenset(t) if len(t) <= self.cap else self.hide("mul", a, b)


def _span_correction(target, terms):
    """GF2 span over exact/opaque symbolic monomials; no fabricated equalities."""
    basis = {}
    for i, t in enumerate(terms):
        s = set(t)
        m = 1 << i
        while s:
            p = max(s)
            if p in basis:
                b, tag = basis[p]
                s ^= b
                m ^= tag
            else:
                basis[p] = (s, m)
                break
    s = set(target)
    m = 0
    while s:
        p = max(s)
        if p not in basis:
            return None
        b, tag = basis[p]
        s ^= b
        m ^= tag
    return [i for i in range(len(terms)) if m >> i & 1]


def _validate_events(events):
    if not isinstance(events, (list, tuple)) or len(events) > 300000:
        raise ValueError("event bounds")
    for ev in events:
        if not isinstance(ev, (list, tuple)) or len(ev) != 4:
            raise ValueError("event shape")
        o, qs, b, c = ev
        if (
            type(o) is not int
            or not 0 <= o < 256
            or (o & 127) not in (0, 1, 16, 17, 32, 33, 34, 48, 49, 50, 64, 65, 66, 80)
        ):
            raise ValueError("event opcode")
        if (
            not isinstance(qs, (list, tuple))
            or len(qs) != (o & 48) // 16
            or any(type(q) is not int or q < 0 for q in qs)
            or len(set(qs)) != len(qs)
        ):
            raise ValueError("event wires")
        if (
            (bool(o & 64) != (b is not None))
            or (bool(o & 128) != (c is not None))
            or any(x is not None and (type(x) is not int or x < 0) for x in (b, c))
        ):
            raise ValueError("event classical operands")


def check_dirty(events, scratch, depth=0, cap=96, allow_correction=True):
    """Single lifetime substitution with original clean-start/end contract.
    Other wires may carry any basis values and be entangled. All HMR outcomes
    are coupled branchwise and included in phase. HMR on borrowed wire refuses.
    An optional correction uses only extant classical bits and restored dirty
    value at the end, and only at guard depth zero. No global remap inferred.
    """
    if (
        type(scratch) is not int
        or scratch < 0
        or type(depth) is not int
        or not 0 <= depth <= 64
        or type(cap) is not int
        or not 16 <= cap <= 1024
        or len(events) > 300000
    ):
        raise ValueError("bounds")
    _validate_events(events)
    A = Algebra(cap)
    xor, mul = A.xor, A.mul
    dirty = A.atom()
    boundary = {}
    bits = {}
    states = [{}, {}]
    phase = [ZERO, ZERO]
    guards = [ONE] + [A.atom() for _ in range(depth)]
    hmr = 0

    def val(side, q):
        if q == scratch:
            return states[side].setdefault(q, dirty if side else ZERO)
        if q not in boundary:
            boundary[q] = A.atom()
        return states[side].setdefault(q, boundary[q])

    def cv(b):
        if b not in bits:
            bits[b] = A.atom()
        return bits[b]

    def prod(xs):
        a = ONE
        for x in xs:
            a = mul(a, x)
        return a

    for k, (o, qs, b, c) in enumerate(events):
        base = o & 127
        guard = mul(guards[-1], cv(c)) if o & 128 else guards[-1]
        if o == 129:
            guards.append(guard)
            continue
        if o == 1:
            if len(guards) == 1:
                return {"status": "UNSUPPORTED_GUARD", "event": k}
            guards.pop()
            continue
        if base not in (0, 16, 17, 32, 33, 34, 48, 49, 50, 64, 65, 66, 80):
            return {"status": "UNSUPPORTED_OPCODE", "event": k, "opcode": o}
        if base == 80:
            q = qs[0]
            if q == scratch:
                return {"status": "BORROWED_WIRE_MEASURED", "event": k}
            outcome = A.atom()
            old = cv(b)
            bits[b] = xor(old, mul(guard, xor(old, outcome)))
            hmr += 1
            for s in (0, 1):
                v = val(s, q)
                phase[s] = xor(phase[s], prod((guard, outcome, v)))
                states[s][q] = xor(v, mul(guard, v))
            continue
        if base in (64, 65, 66):
            old = cv(b)
            d = old if base == 64 else xor(old, ONE) if base == 65 else ONE
            bits[b] = xor(old, mul(guard, d))
            continue
        for s in (0, 1):
            v = [val(s, q) for q in qs]

            def toggle(q, d, s=s, guard=guard):
                states[s][q] = xor(val(s, q), mul(guard, d))

            if base == 17:
                toggle(qs[0], ONE)
            elif base == 33:
                toggle(qs[1], v[0])
            elif base == 49:
                toggle(qs[2], mul(*v[:2]))
            elif base == 34:
                d = xor(*v)
                toggle(qs[0], d)
                toggle(qs[1], d)
            elif base == 50:
                d = mul(v[0], xor(v[1], v[2]))
                toggle(qs[1], d)
                toggle(qs[2], d)
            elif base in (16, 32, 48):
                phase[s] = xor(phase[s], prod((guard, *v)))
    both = states[0].keys() | states[1].keys()
    bad = [q for q in both if xor(val(0, q), val(1, q)) != (dirty if q == scratch else ZERO)]
    delta = xor(*phase)
    common = {
        "hmr_branches": hmr,
        "opaque": len(A.opaque),
        "mismatched_wires": sorted(bad),
        "phase_terms": len(delta),
        "end_guard_depth": len(guards) - 1,
    }
    if bad:
        return {"status": "VALUE_RESTORATION_NOT_PROVED", **common}
    if not delta:
        return {
            "status": "EXACT_DIRTY_BRANCHWISE",
            **common,
            "correction_bits": [],
            "unconditional_z": False,
        }
    if not allow_correction or len(guards) != 1:
        return {"status": "PHASE_NOT_PROVED", **common}
    keys = sorted(b for b in bits if b is not None)
    tt = [dirty] + [mul(dirty, bits[b]) for b in keys]
    sol = _span_correction(delta, tt)
    # Recheck with the same conservative operations rather than trusting span solution.
    if sol is not None:
        d = delta
        for i in sol:
            d = xor(d, tt[i])
        if not d:
            return {
                "status": "EXACT_DIRTY_WITH_BRANCH_PHASE_CORRECTION",
                **common,
                "correction_bits": [keys[i - 1] for i in sol if i],
                "unconditional_z": 0 in sol,
            }
    return {"status": "PHASE_NOT_PROVED", **common}


def _instrument(n, data, g, A, inputs, branches):
    v = list(inputs) + [ZERO] * (n - data)
    p = ZERO
    bits = {}
    at = 0
    for item in g:
        if not isinstance(item, (tuple, list)) or not item or type(item[0]) is not str:
            raise ValueError("instrument gate")
        op, *q = item
        cond = ONE
        if op == "IF":
            if len(q) < 2 or type(q[0]) is not int or q[0] not in bits:
                raise ValueError("guard reference")
            cond = bits[q[0]]
            op, *q = q[1:]
            if op in ("HMR", "RANDOM"):
                raise ValueError("guarded measurement unsupported in generic instrument")
        if op in ("HMR", "RANDOM"):
            if len(q) != (2 if op == "HMR" else 1) or at >= len(branches):
                raise ValueError("measurement shape")
            b = q[-1]
            if type(b) is not int or b < 0 or b in bits:
                raise ValueError("measurement labels must be fresh")
            bits[b] = branches[at]
            at += 1
            if op == "HMR":
                a = q[0]
                if type(a) is not int or not 0 <= a < n:
                    raise ValueError("measurement wire")
                p = A.xor(p, A.mul(v[a], bits[b]))
                v[a] = ZERO
            continue
        ar = {"X": 1, "CX": 2, "CCX": 3, "Z": 1, "CZ": 2, "CCZ": 3}
        if (
            op not in ar
            or len(q) != ar[op]
            or any(type(i) is not int or not 0 <= i < n for i in q)
            or len(set(q)) != len(q)
        ):
            raise ValueError("instrument operation")
        prod = cond
        for i in q[:-1] if op in ("X", "CX", "CCX") else q:
            prod = A.mul(prod, v[i])
        if op in ("X", "CX", "CCX"):
            v[q[-1]] = A.xor(v[q[-1]], prod)
        else:
            p = A.xor(p, prod)
    if at != len(branches) or any(v[data:]):
        raise ValueError("measurement count or clean restoration")
    return v[:data], p, bits


def verify_instrument(data, source_width, source, candidate_width, candidate):
    if (
        type(data) is not int
        or not 1 <= data <= 128
        or any(type(w) is not int or not data <= w <= 256 for w in (source_width, candidate_width))
        or any(not isinstance(g, (tuple, list)) or len(g) > 20000 for g in (source, candidate))
    ):
        raise ValueError("instrument bounds")

    def branches(g):
        return sum(
            bool(isinstance(x, (list, tuple)) and x and x[0] in ("HMR", "RANDOM")) for x in g
        )

    k = branches(source)
    if k != branches(candidate) or k > 2048:
        raise ValueError("branch shape")
    A = Algebra()
    inputs = [A.atom() for _ in range(data)]
    outcomes = [A.atom() for _ in range(k)]
    if _instrument(source_width, data, source, A, inputs, outcomes) != _instrument(
        candidate_width, data, candidate, A, inputs, outcomes
    ):
        raise ValueError("branchwise quantum instrument mismatch")
    return {
        "status": "EXACT_BRANCHWISE_KRAUS_COLUMNS",
        "data": data,
        "source_width": source_width,
        "candidate_width": candidate_width,
        "measurements": k,
        "opaque": len(A.opaque),
        "source_sha256": digest([source_width, source]),
        "candidate_sha256": digest([candidate_width, candidate]),
    }


def verify_schedule(events, order):
    """Check a permutation under wire/bit order and guard-scope barriers.
    Disjoint monomial operations commute, including independent X-measurements
    when branch outcomes are labelled by event identity. Every classical read
    and write stays ordered; guard push/pop is not crossed. This is branchwise
    equivalence modulo measurement-event relabelling, not RNG draw order.
    """
    if (
        not isinstance(events, (list, tuple))
        or len(events) > 300000
        or not isinstance(order, (tuple, list))
        or len(order) != len(events)
        or any(type(i) is not int for i in order)
        or set(order) != set(range(len(events)))
    ):
        raise ValueError("schedule permutation")
    _validate_events(events)

    def sig(seq):
        per = {}
        bar = []
        segment = 0
        counts = []
        count = 0
        for i in seq:
            op, qs, b, c = events[i]
            if op in (1, 129):
                bar.append(i)
                counts.append(count)
                count = 0
                segment += 1
                continue
            count += 1
            for q in qs:
                per.setdefault((segment, "q", q), []).append(i)
            for k in {v for v in (b, c) if v is not None}:
                per.setdefault((segment, "b", k), []).append(i)
        counts.append(count)
        return per, bar, counts

    if sig(range(len(events))) != sig(order):
        raise ValueError("dependency/guard scope order changed")
    return {
        "status": "EXACT_DISJOINT_COMMUTATION_WITH_BRANCH_EVENT_LABELS",
        "events": len(events),
        "order_sha256": digest(order),
        "source_events_sha256": digest(events),
    }


def mandatory_live(events, lifetimes, witness):
    """Lower bound at a chosen source event for the restricted trace-DAG
    schedule class. Each listed lifetime uses source event indices (inclusive
    first/last touch); guards are strict barriers. Does not bound rewrites or
    more permissive commutation relations.
    """
    if type(witness) is not int or not 0 <= witness < len(events) or len(events) > 300000:
        raise ValueError("witness")
    _validate_events(events)
    prior = [[] for _ in events]
    after = [[] for _ in events]
    last = {}
    boundary = -1

    def edge(a, b):
        if a >= 0:
            prior[b].append(a)
            after[a].append(b)

    for i, (op, q, b, c) in enumerate(events):
        if op in (1, 129):
            # Every previous operation in this scope precedes the barrier.
            for j in range(boundary + 1, i):
                edge(j, i)
            edge(boundary, i)
            last.clear()
            boundary = i
            continue
        edge(boundary, i)
        for k in [("q", j) for j in q] + [("b", j) for j in {b, c} if j is not None]:
            edge(last.get(k, -1), i)
            last[k] = i

    def closure(graph):
        seen = {witness}
        stack = [witness]
        while stack:
            i = stack.pop()
            for j in graph[i]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return seen

    ancestors = closure(prior)
    descendants = closure(after)
    forced = []
    for q, a, b in lifetimes:
        if not (
            type(q) is int
            and type(a) is int
            and type(b) is int
            and 0 <= a <= b < len(events)
            and q in events[a][1]
            and q in events[b][1]
        ):
            raise ValueError("lifetime endpoint")
        if a in ancestors and b in descendants:
            forced.append([q, a, b])
    if len({r[0] for r in forced}) != len(forced):
        raise ValueError("overlapping forced wire")
    return {
        "status": "MANDATORY_LIVE_RESTRICTED_TRACE_DAG",
        "witness": witness,
        "forced_count": len(forced),
        "forced_lifetimes": forced,
        "ancestor_count": len(ancestors),
        "descendant_count": len(descendants),
    }
