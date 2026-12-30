"""AXIOM-IR R1 independent, exact verification of finite-field and REV regions.

No optimizer/compiler imports. Arbitrary computational basis inputs and dirty
ancillas are indeterminates in the Boolean ANF ring (x*x=x). Supported unitary
gates are permutation gates and diagonal +/-1 phase gates. Unknown opcodes,
unbounded intermediate expansion and measurement/reset are rejected, not
assumed safe. This certifies a region, not a global decoder or hardware score.
"""

import json
from collections import Counter
from hashlib import sha256

from .omega_field_isotopy_certificate import verify as verify_isotopy
from .omega_field_isotopy_certificate import verify_terms


def _integer(v, lo, hi):
    return type(v) is int and lo <= v <= hi


def _seq(v):
    return isinstance(v, (list, tuple))


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _product(a, b):
    if len(a) * len(b) > 1_000_000:
        raise ValueError("ANF resource bound, not a verification result")
    z = set()
    for x in a:
        for y in b:
            m = x | y
            z.symmetric_difference_update((m,))
    return z


def _execute(width, gates, scratch_slots=0):
    """Scratch addresses are zero-based physical addresses after interface."""
    if not _integer(width, 1, 128) or not _integer(scratch_slots, 0, 128):
        raise ValueError("width bound")
    if not _seq(gates) or len(gates) > 100_000:
        raise ValueError("gate bound")
    wires = {i: {1 << i} for i in range(width)}
    live = {}
    counts = Counter(dict.fromkeys(("X", "CX", "CCX", "SWAP", "Z", "CZ", "CCZ"), 0))
    phase = set()
    peak = 0
    peak_at = None
    intervals = []
    next_var = width
    for step, gate in enumerate(gates):
        if not _seq(gate) or not gate or type(gate[0]) is not str:
            raise ValueError("gate shape")
        op, *q = gate
        if op in ("ALLOC_CLEAN", "ALLOC_DIRTY"):
            if len(q) != 1 or not _integer(q[0], width, width + scratch_slots - 1) or q[0] in live:
                raise ValueError("allocation collision or slot range")
            if next_var > 1024:
                raise ValueError("allocation variable bound")
            initial = set() if op == "ALLOC_CLEAN" else {1 << next_var}
            next_var += 1
            live[q[0]] = (initial.copy(), step, op)
            wires[q[0]] = initial
            if len(live) > peak:
                peak, peak_at = len(live), step
        elif op == "RELEASE":
            if (
                len(q) != 1
                or not _integer(q[0], width, width + scratch_slots - 1)
                or q[0] not in live
            ):
                raise ValueError("release without allocation")
            initial, start, kind = live.pop(q[0])
            if wires.pop(q[0]) != initial:
                raise ValueError("clean/dirty restoration failed")
            intervals.append((q[0], start, step, kind))
        else:
            arities = {"X": 1, "CX": 2, "CCX": 3, "SWAP": 2, "Z": 1, "CZ": 2, "CCZ": 3}
            if (
                op not in arities
                or len(q) != arities[op]
                or any(type(i) is not int or i not in wires for i in q)
                or len(q) != len(set(q))
            ):
                raise ValueError("unsupported operation, alias or operand lifetime violation")
            counts[op] += 1
            if op == "X":
                wires[q[0]] ^= {0}
            elif op == "CX":
                wires[q[1]] ^= wires[q[0]]
            elif op == "CCX":
                wires[q[2]] ^= _product(wires[q[0]], wires[q[1]])
            elif op == "SWAP":
                wires[q[0]], wires[q[1]] = wires[q[1]], wires[q[0]]
            else:
                z = {0}
                for i in q:
                    z = _product(z, wires[i])
                phase ^= z
            if len(phase) > 100_000 or any(len(wires[i]) > 100_000 for i in q):
                raise ValueError("ANF expansion bound")
    if live:
        raise ValueError("unreleased scratch")
    used_slots = {i for i, *_ in intervals}
    return (
        wires,
        phase,
        {
            "width": width + (max(used_slots) - width + 1 if used_slots else 0),
            "scratch": len(used_slots),
            "peak_live_scratch": peak,
            "peak_gate": peak_at,
            "ccx": counts["CCX"],
            "cx": counts["CX"],
            "gate_counts": dict(counts),
            "intervals": intervals,
        },
    )


def _expected_tensor(T):
    n = len(T)
    out = {j: {1 << j} for j in range(3 * n)}
    for i, row in enumerate(T):
        for j, v in enumerate(row):
            for b in range(n):
                if v >> b & 1:
                    out[2 * n + b].add((1 << i) | (1 << (n + j)))
    return out


# FF v1 is the existing GTC interchange alphabet, not the general REV
# alphabet. Other gates require a new cost-bearing schema; even cancelling
# pairs must be rejected rather than silently omitted from the cost.
_FF_V1_GATES = {"CX", "CCX", "CZ"}


def _execute_ff_v1(width, gates):
    if (
        not _seq(gates)
        or len(gates) > 100_000
        or any(
            not _seq(g) or not g or type(g[0]) is not str or g[0] not in _FF_V1_GATES for g in gates
        )
    ):
        raise ValueError("unsupported FF v1 gate (CX, CCX, CZ only)")
    return _execute(width, gates)


def _verify_ff_v1_resources(declared, actual, *, allow_legacy_no_cz=False):
    """Compare every gate kind that FF v1 can emit, not merely nonzero counts.

    Historical mul-xor constructors omitted the CZ field. Accept that exact
    legacy shape only at zero actual CZ; phase always declares all counters.
    """
    required = {"width", "scratch", "cx", "ccx", "cz"}
    legacy = required - {"cz"}
    if not isinstance(declared, dict) or (
        set(declared) != required
        and not (
            allow_legacy_no_cz and set(declared) == legacy and actual["gate_counts"]["CZ"] == 0
        )
    ):
        raise ValueError("unsupported FF v1 resource declaration")
    expected = {k: actual[k] for k in ("width", "scratch")}
    expected.update({op.lower(): actual["gate_counts"][op] for op in _FF_V1_GATES})
    for key, value in declared.items():
        if type(value) is not int or value != expected[key]:
            raise ValueError("resource mismatch: " + key)


def verify_ff(payload):
    """GTC R1 interchange contract. Certifies actual tensor, not just terms."""
    if payload.get("schema") != "axiom.ff.mul-xor/v1":
        raise ValueError("unsupported FF schema")
    field, T, terms = payload["field"], payload["source_tensor"], payload["terms"]
    d = field["degree"]
    if type(d) is not int or d not in (12, 24) or not _seq(T) or len(T) != d:
        raise ValueError("field degree")
    interface = payload.get("interface")
    if (
        not isinstance(interface, dict)
        or set(interface) != {"inputs", "outputs", "scratch", "bank_width", "target_initial_state"}
        or interface["inputs"] != ["left", "right", "target"]
        or interface["outputs"] != ["left", "right", "target XOR product"]
        or interface["target_initial_state"] != "arbitrary"
        or not _integer(interface["bank_width"], d, d)
        or not _integer(interface["scratch"], 0, 0)
    ):
        raise ValueError("unsupported FF interface or target initialization")
    if not _integer(field["polynomial"], (1 << d) + 1, (1 << (d + 1)) - 1):
        raise ValueError("polynomial")
    for row in T:
        if not _seq(row) or len(row) != d or any(not _integer(x, 0, (1 << d) - 1) for x in row):
            raise ValueError("tensor shape/range")
    for key in ("left_to_poly", "right_to_poly", "poly_to_out"):
        cols = field[key]
        if not _seq(cols) or len(cols) != d or any(not _integer(x, 0, (1 << d) - 1) for x in cols):
            raise ValueError("basis shape/range")
    if (
        not _seq(terms)
        or len(terms) > 4096
        or any(
            not _seq(t) or len(t) != 3 or any(not _integer(x, 1, (1 << d) - 1) for x in t)
            for t in terms
        )
    ):
        raise ValueError("term shape/range")
    if payload.get("source_tensor_sha256") != _digest(T):
        raise ValueError("source tensor digest")
    iso = verify_isotopy(T, field)
    dec = verify_terms(T, terms)
    wires, phase, actual = _execute_ff_v1(3 * d, payload["gates"])
    if wires != _expected_tensor(T) or phase:
        raise ValueError("compiled arbitrary-input or exact phase mismatch")
    _verify_ff_v1_resources(payload.get("resources"), actual, allow_legacy_no_cz=True)
    return {
        "status": "EXACT_FF_ISOTOPY_TENSOR_AND_UNITARY",
        "degree": d,
        "basis_pairs": iso["basis_pairs"],
        "rank_upper": dec["rank"],
        "resources": actual,
        "source_tensor_sha256": _digest(T),
        "payload_sha256": _digest(payload),
    }


def verify_rev(payload):
    """Independent REV identity/equivalence certificate for bounded regions.

    Body uses physical scratch IDs, live intervals explicit. Compare reference
    circuit with candidate on all interface values and scratch initial values.
    Global phase is checked exactly; no ignored sign or hidden dirty leakage.
    """
    if payload.get("schema") != "axiom.rev.region/v1":
        raise ValueError("unsupported REV schema")
    width, slots = payload["interface_width"], payload["scratch_slots"]
    ref, ref_phase, _ = _execute(width, payload["reference"])
    wires, phase, actual = _execute(width, payload["gates"], slots)
    if wires != ref or phase != ref_phase:
        raise ValueError("region unitary mismatch")
    for k in ("width", "scratch", "peak_live_scratch", "ccx", "cx"):
        v = payload["resources"][k]
        if type(v) is not int or v != actual[k]:
            raise ValueError("resource mismatch: " + k)
    return {
        "status": "EXACT_REV_REGION_UNITARY_AND_LIFETIMES",
        "resources": actual,
        "payload_sha256": _digest(payload),
    }


def verify_phase(payload):
    """Certify phase-only FF projection, NOT a phase-only consumer rewrite."""
    if payload.get("schema") != "axiom.ff.mul-phase/v1":
        raise ValueError("unsupported phase schema")
    T, field = payload["source_tensor"], payload["field"]
    d = field["degree"]
    if type(d) is not int or d not in (12, 24) or not _seq(T) or len(T) != d:
        raise ValueError("field degree")
    if any(
        not _seq(row) or len(row) != d or any(not _integer(x, 0, (1 << d) - 1) for x in row)
        for row in T
    ):
        raise ValueError("tensor shape/range")
    interface = payload.get("interface")
    if (
        not isinstance(interface, dict)
        or set(interface)
        != {
            "inputs",
            "outputs",
            "bank_width",
            "scratch",
            "phase",
            "requires_phase_only_consumer_proof",
        }
        or interface["inputs"] != ["left", "right"]
        or interface["outputs"] != ["left", "right"]
        or not _integer(interface["bank_width"], d, d)
        or not _integer(interface["scratch"], 0, 0)
        or interface["phase"] != "(-1)^parity(projection & product)"
        or interface["requires_phase_only_consumer_proof"] is not True
    ):
        raise ValueError("unsupported phase interface or missing consumer-proof requirement")
    if payload.get("source_tensor_sha256") != _digest(T):
        raise ValueError("source digest")
    if not _integer(payload["projection"], 1, (1 << d) - 1):
        raise ValueError("projection")
    if not _integer(field["polynomial"], (1 << d) + 1, (1 << (d + 1)) - 1):
        raise ValueError("polynomial")
    for key in ("left_to_poly", "right_to_poly", "poly_to_out"):
        cols = field[key]
        if not _seq(cols) or len(cols) != d or any(not _integer(x, 0, (1 << d) - 1) for x in cols):
            raise ValueError("basis shape/range")
    iso = verify_isotopy(T, field)
    wires, phase, actual = _execute_ff_v1(2 * d, payload["gates"])
    expected = {
        (1 << i) | (1 << (d + j))
        for i, row in enumerate(T)
        for j, v in enumerate(row)
        if (v & payload["projection"]).bit_count() & 1
    }
    if wires != {i: {1 << i} for i in range(2 * d)} or phase != expected:
        raise ValueError("phase polynomial mismatch")
    _verify_ff_v1_resources(payload.get("resources"), actual)
    return {
        "status": "EXACT_FF_PROJECTED_PHASE_UNITARY",
        "degree": d,
        "basis_pairs": iso["basis_pairs"],
        "scope": "phase only; separate consumer equivalence required",
        "resources": actual,
        "payload_sha256": _digest(payload),
    }


def _verify_loop_circuit(c, expected):
    """Independent static-clean circuit, including arbitrary targets."""
    width = len(expected)
    if (
        any(type(q) is not int for q in c["wires"] + c["clean"])
        or c["wires"] != list(range(len(c["wires"])))
        or c["clean"] != list(range(width, len(c["wires"])))
    ):
        raise ValueError("LOOP interface/clean contract")
    slots = len(c["clean"])
    gates = (
        [["ALLOC_CLEAN", q] for q in c["clean"]] + c["gates"] + [["RELEASE", q] for q in c["clean"]]
    )
    result, phase, actual = _execute(width, gates, slots)
    if result != expected or phase:
        raise ValueError("LOOP circuit mismatch")
    levels = [0] * len(c["wires"])
    for _op, *q in c["gates"]:
        depth = 1 + max(levels[i] for i in q)
        for i in q:
            levels[i] = depth
    n = len(c["wires"])
    t = actual["ccx"] + actual["gate_counts"]["CCZ"]
    return {
        "qubits": n,
        "toffoli": t,
        "dependency_depth": max(levels),
        "gates": len(c["gates"]),
        "cost": n * n * t,
    }


def verify_loop_receipt(x):
    """Read LOOP R1 concrete output circuits and independently compute semantics."""
    from collections import deque

    from .omega_field_isotopy_certificate import product

    if x["schema"] != "axiom.ir.r1.local/v1":
        raise ValueError("LOOP schema")
    d, p = x["field"]["degree"], x["field"]["modulus"]
    if not _integer(d, 12, 24) or d not in (12, 24):
        raise ValueError("degree")
    b = [1 << i for i in range(d)]
    T = [[product(a, v, p) for v in b] for a in b]
    verify_isotopy(
        T, {"degree": d, "polynomial": p, "left_to_poly": b, "right_to_poly": b, "poly_to_out": b}
    )
    verify_terms(T, x["terms"])
    ff = []
    for row in x["ff"]:
        actual = _verify_loop_circuit(row["circuit"], _expected_tensor(T))
        if actual != row["plan"]["resources"]:
            raise ValueError("LOOP FF resource mismatch")
        if len(row["circuit"]["clean"]) > row["budget"]:
            raise ValueError("LOOP FF scratch budget")
        ff.append(actual)
    program = x["program"]
    n = program["inputs"]
    nodes = program["nodes"]
    outputs = program["outputs"]
    if not _integer(n, 1, 16) or len(nodes) > 16 or len(outputs) > 16:
        raise ValueError("DAG bound")
    values = [{1 << i} for i in range(n)]
    deps = []
    for i, node in enumerate(nodes, n):
        a, b = node["lhs"], node["rhs"]
        if not _integer(a, 0, i - 1) or not _integer(b, 0, i - 1):
            raise ValueError("DAG dependency")
        if node["op"] == "and":
            values.append(_product(values[a], values[b]))
        elif node["op"] == "xor":
            values.append(values[a] ^ values[b])
        else:
            raise ValueError("node operation")
        deps.append({j - n for j in (a, b) if j >= n})
    expected = {i: {1 << i} for i in range(n + len(outputs))}
    for i, v in enumerate(outputs):
        if not _integer(v, 0, len(values) - 1):
            raise ValueError("output")
        # Input variables use 0..n-1; targets use n.. separately.
        expected[n + i] ^= values[v]
    rev = []
    for row in x["rev"]:
        budget = row["budget"]
        if not _integer(budget, 0, 16):
            raise ValueError("budget")
        if "circuit" in row:
            actual = _verify_loop_circuit(row["circuit"], expected)
            if actual != row["certificate"]["resources"] or len(row["circuit"]["clean"]) > budget:
                raise ValueError("LOOP REV resource mismatch")
            live = set()
            copied = set()
            peak = 0
            for op, v in row["plan"]["actions"]:
                if op == "toggle" and _integer(v, 0, len(nodes) - 1) and deps[v] <= live:
                    live.symmetric_difference_update((v,))
                elif (
                    op == "copy"
                    and _integer(v, 0, len(outputs) - 1)
                    and v not in copied
                    and (outputs[v] < n or outputs[v] - n in live)
                ):
                    copied.add(v)
                else:
                    raise ValueError("invalid plan dependency or copy")
                peak = max(peak, len(live))
                if peak > budget:
                    raise ValueError("plan exceeds budget")
            if live or copied != set(range(len(outputs))):
                raise ValueError("incomplete plan")
            rev.append(dict(actual, peak_plan_scratch=peak))
        else:
            if row["plan"]["status"] != "INFEASIBLE":
                raise ValueError("missing circuit")
            initial = (frozenset(), frozenset())
            queue = deque((initial,))
            seen = {initial}
            while queue:
                live, copied = queue.popleft()
                if not live and len(copied) == len(outputs):
                    raise ValueError("false infeasibility")
                possibilities = [
                    (live ^ {v}, copied)
                    for v, de in enumerate(deps)
                    if de <= live and (v in live or len(live) < budget)
                ]
                possibilities += [
                    (live, copied | {i})
                    for i, v in enumerate(outputs)
                    if i not in copied and (v < n or v - n in live)
                ]
                for state in possibilities:
                    if state not in seen:
                        seen.add(state)
                        queue.append(state)
                if len(seen) > 100_000:
                    raise ValueError("infeasibility bound")
            rev.append(
                {"budget": budget, "status": "EXACT_FIXED_DAG_INFEASIBLE", "states": len(seen)}
            )
    return {
        "status": "EXACT_LOOP_CONCRETE_CIRCUIT_REPLAY",
        "field_basis_pairs": d * d,
        "ff": ff,
        "rev": rev,
        "payload_sha256": _digest(x),
    }
