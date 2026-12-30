"""Heterogeneous/correlated circuit noise and destructive noisy logical readout.

Research-only extension of frozen extraction circuits: exact zero/one independent
event mass, rigorous >=2 event tail. Correlated shocks are independent *events*
with two physical Pauli impacts, not real calibrated device data. Logical X/Z
readout is operational single logical bit measurement, not full quantum recovery.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from qec64_noisy_extraction import combined_circuit, commutation, forward, make_circuit, signatures

D = Path(__file__).parent
P = (Fraction(1, 10_000_000), Fraction(1, 100_000))
MODELS = {
    "uniform": {"gate": 1, "idle": 1, "prep": 1, "read": 1, "shock": 0},
    "gate_readout_dominated": {
        "gate": 1,
        "idle": Fraction(1, 10),
        "prep": 3,
        "read": 5,
        "shock": 0,
    },
    "idle_dominated": {"gate": 1, "idle": 5, "prep": 1, "read": 1, "shock": 0},
    "correlated_idle_pairs": {
        "gate": 1,
        "idle": Fraction(1, 10),
        "prep": 3,
        "read": 5,
        "shock": Fraction(1, 5),
    },
}
ARMS = ("incumbent", "incumbent_interleaved", "incumbent_combined", "cyclic_combined")


def projection(v, rounds, sx, sz, mode):
    """Project full-coset fault label into observed/readout target label."""
    k = 63 * rounds
    obs = v & ((1 << k) - 1)
    term = v >> k
    if mode == "observed_only":
        return obs, term
    if mode == "perfect_terminal":
        return obs | ((term & ((1 << 63) - 1)) << k), term >> 63
    if mode == "noisy_logical_Z_readout":
        # Raw data Z measurement → Z-check parities and one noisy logical-Z parity.
        syn = (term >> len(sx)) & ((1 << len(sz)) - 1)
        return obs | (syn << k), (term >> 63) & 1
    if mode == "noisy_logical_X_readout":
        syn = term & ((1 << len(sx)) - 1)
        return obs | (syn << k), (term >> 64) & 1
    raise ValueError(mode)


def events(ticks, sigs, code, rounds, mode, shocks):
    sx, sz, lx, lz = code
    out = []
    idle = {}
    for ti, oi, vals in sigs:
        op = ticks[ti][oi]
        kind = op[0]
        group = (
            "gate"
            if kind == "cx"
            else "idle"
            if kind == "idle"
            else "prep"
            if kind.startswith("prep")
            else "read"
        )
        out.append((group, tuple(projection(v, rounds, sx, sz, mode) for v in vals)))
        if kind == "idle" and op[1] < 64:
            idle[ti, op[1]] = vals
    if shocks:
        for (ti, q), a in idle.items():
            b = idle.get((ti, q + 1)) if q < 63 else None
            if b is not None:
                # One physical-model shock: equally probable adjacent X-X or Z-Z on
                # two simultaneously idle data coordinates. No device calibration.
                out.append(
                    (
                        "shock",
                        (
                            projection(a[0] ^ b[0], rounds, sx, sz, mode),
                            projection(a[1] ^ b[1], rounds, sx, sz, mode),
                        ),
                    )
                )
    if mode.startswith("noisy_logical"):
        # Terminal data readout has 64 independent sign-flip locations. A readout
        # flip is equivalent to X before Z measurement or Z before X measurement.
        for q in range(64):
            x, z = (1 << q, 0) if mode == "noisy_logical_Z_readout" else (0, 1 << q)
            v = commutation(x, z, sx, sz, lx, lz) << (63 * rounds)
            out.append(("read", (projection(v, rounds, sx, sz, mode),)))
    return out


def exact_truncation(ev, rate, multipliers):
    """Compute complete 0/1-event MAP interval with independent heterogeneous rates."""
    count = Counter(k for k, _ in ev)
    p = {k: rate * multipliers[k] for k in count}
    assert all(0 <= v < 1 for v in p.values())
    odds = {k: v / (1 - v) for k, v in p.items()}
    zero = math.prod((1 - p[k]) ** c for k, c in count.items())
    # Normalize every mass by common no-fault probability, use integer units.
    weights = {(k, len(v)): odds[k] / len(v) for k, v in ev}
    den = math.lcm(*(w.denominator for w in weights.values()))
    units = {k: int(w * den) for k, w in weights.items()}
    obs = defaultdict(Counter)
    obs[0][0] = den
    for k, vals in ev:
        unit = units[k, len(vals)]
        for a, b in vals:
            obs[a][b] += unit
    total = sum(sum(c.values()) for c in obs.values())
    fail = sum(sum(c.values()) - max(c.values()) for c in obs.values())
    norm = Fraction(total, den) * zero
    assert norm == zero * (1 + sum(count[k] * odds[k] for k in count))
    lower = Fraction(fail, den) * zero
    tail = 1 - norm
    assert lower >= 0 and tail >= 0
    return {
        "event_locations": sum(count.values()),
        "locations_by_type": dict(count),
        "conditional_event_outcomes": sum(len(v) for _, v in ev),
        "failure_lower": float(lower),
        "failure_upper": float(lower + tail),
        "omitted_ge2_events": float(tail),
    }


def source_arms():
    r = json.loads((D / "qec64-noisy-extraction-final.json").read_text())
    for name in ARMS:
        d = r["check_matrices"][name]
        code = (
            list(map(int, d["x"])),
            list(map(int, d["z"])),
            int(d["logical_x"]),
            int(d["logical_z"]),
        )
        if name == "cyclic_combined":
            ticks = combined_circuit(code, r["combined_layers"], 3)
        elif name == "incumbent_combined":
            ticks = combined_circuit(code, r["incumbent_combined_layers"], 3)
        else:
            ticks = make_circuit(*code[:2], 3, interleave=name.endswith("interleaved"))
        yield name, code, ticks


def run():
    result = {}
    for name, code, ticks in source_arms():
        sigs = signatures(ticks, *code, 3)
        result[name] = {}
        # Verify one physical pair shock's XOR against independent forward replay.
        loc = {
            (ti, ticks[ti][oi][1]): (ti, oi, vals)
            for ti, oi, vals in sigs
            if ticks[ti][oi][0] == "idle" and ticks[ti][oi][1] < 64
        }
        ncheck = 0
        for (ti, q), a in loc.items():
            b = loc.get((ti, q + 1)) if q < 63 else None
            if b:
                for i in (0, 1):
                    assert (
                        forward(ticks, *code, 3, {a[:2]: i + 1, b[:2]: i + 1}) == a[2][i] ^ b[2][i]
                    )
                    ncheck += 1
                if ncheck >= 40:
                    break
        result[name]["independent_correlated_outcomes_checked"] = ncheck
        for mode in (
            "observed_only",
            "perfect_terminal",
            "noisy_logical_Z_readout",
            "noisy_logical_X_readout",
        ):
            result[name][mode] = {}
            for label, model in MODELS.items():
                ev = events(ticks, sigs, code, 3, mode, bool(model["shock"]))
                result[name][mode][label] = [
                    {"base_p": float(p), **exact_truncation(ev, p, model)} for p in P
                ]
        print("arm", name, "locations", len(sigs), "shock checks", ncheck, flush=True)
    return {
        "source_APEDP_head": "f80aa3149783b24f35122d35ecf992c0626b7b75",
        "rounds": 3,
        "models": {k: {j: str(v) for j, v in m.items()} for k, m in MODELS.items()},
        "rates": [float(x) for x in P],
        "arms": result,
        "scope": "Same actual frozen schedules, exact heterogeneous independent event odds and synthetic neighboring data-idle XX/ZZ pair shocks. Destructive noisy terminal logical-basis readout only (64 measurement sign-flip locations), not unknown-state quantum recovery. Exact 0/1 event mass and rigorous >=2 tail; no real hardware noise/threshold claim.",
    }


if __name__ == "__main__":
    r = run()
    (D / "qec64-noise-stress.json").write_text(json.dumps(r, indent=2) + "\n")
