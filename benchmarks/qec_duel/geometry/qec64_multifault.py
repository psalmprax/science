"""Research-only indexed exact truncated 0/1/2-location MAP decoder.

Independent Bernoulli noise on the already frozen elementary extraction circuit.
No O(L^2) stored pairs; each query uses XOR of observed single-event signatures,
subtracting same-location products before dividing ordered mass by two.
"""

import hashlib
import json as json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction as Fraction
from pathlib import Path as Path

from qec64_noisy_extraction import check_code, combined_circuit, make_circuit, signatures
from qec64_noisy_extraction import forward as forward

SOURCE = "f80aa3149783b24f35122d35ecf992c0626b7b75"
SEED = 261229
SAMPLES = 2000
P_VALUES = (Fraction(1, 10**8), Fraction(1, 10**7), Fraction(1, 10**5))
ARMS = ("cyclic_combined", "incumbent", "incumbent_interleaved", "incumbent_combined")
ROUND_COUNT = 3


class IndexedDecoder:
    def __init__(self, sigs, bits):
        self.bits = bits
        self.mask = (1 << bits) - 1
        self.L = len(sigs)
        if len({(i, j) for i, j, _ in sigs}) != self.L:
            raise ValueError("duplicate locations")
        self.single = defaultdict(Counter)
        self.same = defaultdict(Counter)
        self.outcomes = 0
        for _, _, vs in sigs:
            if len(vs) not in (1, 3, 15):
                raise ValueError("fault alphabet")
            local = Counter(vs)
            unit = 15 // len(vs)
            self.outcomes += len(vs)
            for v, c in local.items():
                self.single[v & self.mask][v >> bits] += unit * c
            # This includes repeated identical events and two different outcomes
            # from the same location. Both are impossible as separate faults.
            for a, ca in local.items():
                for b, cb in local.items():
                    v = a ^ b
                    self.same[v & self.mask][v >> bits] += unit * unit * ca * cb
        assert sum(sum(c.values()) for c in self.single.values()) == 15 * self.L
        assert sum(sum(c.values()) for c in self.same.values()) == 225 * self.L
        self.keys = tuple(self.single)
        self.nonzero_queries = 0

    def double(self, obs):
        """Unordered distinct-location pair mass, exact integer units 1/225."""
        result = Counter()
        groups = self.single
        for a in self.keys:
            b = obs ^ a
            if a > b:
                continue
            second = groups.get(b)
            if second is None:
                continue
            scale = 1 if a == b else 2
            for x, c in groups[a].items():
                for y, d in second.items():
                    result[x ^ y] += scale * c * d
        result.subtract(self.same.get(obs, {}))
        assert all(v >= 0 and v % 2 == 0 for v in result.values())
        return {k: v // 2 for k, v in result.items() if v}

    def masses(self, obs, p, double=None):
        """Exact relative integer weights ∝ all <=2 event probabilities.
        Factor common (1-p)^(L-2)/(225*denominator^2).
        """
        p = Fraction(p)
        if not 0 < p < 1:
            raise ValueError("probability")
        a, b = p.numerator, p.denominator - p.numerator
        if double is None:
            double = self.double(obs)
        result = Counter({k: v * a * a for k, v in double.items()})
        for k, v in self.single.get(obs, {}).items():
            result[k] += 15 * a * b * v
        if obs == 0:
            result[0] += 225 * b * b
        return dict(result)

    @staticmethod
    def choose(masses):
        return min(masses, key=lambda k: (-masses[k], k)) if masses else 0

    def one_choice(self, obs):
        return 0 if obs == 0 else self.choose(self.single.get(obs, {}))

    def choice(self, obs, p, double=None):
        return self.choose(self.masses(obs, p, double))


def wilson(k, n):
    z = 1.959963984540054
    f = k / n
    d = 1 + z * z / n
    c = (f + z * z / (2 * n)) / d
    r = z * math.sqrt(f * (1 - f) / n + z * z / (4 * n * n)) / d
    return [max(0, c - r), min(1, c + r)]


def tails(L, p):
    p = Fraction(p)
    zero = (1 - p) ** L
    one = L * p * (1 - p) ** (L - 1)
    two = math.comb(L, 2) * p * p * (1 - p) ** (L - 2)
    return zero, one, two, 1 - zero - one - two


def replay_circuit(receipt, name):
    v = receipt["check_matrices"][name]
    code = list(map(int, v["x"])), list(map(int, v["z"])), int(v["logical_x"]), int(v["logical_z"])
    check_code(*code)
    if name == "cyclic_combined":
        ticks = combined_circuit(code, receipt["combined_layers"], ROUND_COUNT)
    elif name == "incumbent_combined":
        ticks = combined_circuit(code, receipt["incumbent_combined_layers"], ROUND_COUNT)
    else:
        ticks = make_circuit(*code[:2], ROUND_COUNT, interleave=name.endswith("interleaved"))
    row = next(x for x in receipt["results"] if x["name"] == name and x["rounds"] == ROUND_COUNT)
    assert (
        hashlib.sha256(json.dumps(ticks, separators=(",", ":")).encode()).hexdigest()
        == row["schedule_sha256"]
    )
    sigs = signatures(ticks, *code, ROUND_COUNT)
    assert len(sigs) == row["locations"]
    return code, ticks, sigs


def samples(sigs, ticks, code, n=SAMPLES):
    # Independent location pair, uniform conditional exactly-two, one outcome
    # per distinct location. Distinct from previous choice of seed.
    rng = random.Random(SEED)
    values = []
    for i in range(n):
        a, b = rng.sample(sigs, 2)
        j = rng.randrange(len(a[2]))
        k = rng.randrange(len(b[2]))
        v = a[2][j] ^ b[2][k]
        if i < 128:
            assert forward(ticks, *code, ROUND_COUNT, {a[:2]: j + 1, b[:2]: k + 1}) == v
        values.append(v)
    return values


def evaluate(sigs, values, terminal):
    bits = 63 * ROUND_COUNT + (63 if terminal else 0)
    d = IndexedDecoder(sigs, bits)
    # Exact per-observation posterior, queried once for each sample observation,
    # then reused across the three p values. No learning on sampled labels.
    group = defaultdict(Counter)
    for v in values:
        group[v & d.mask][v >> bits] += 1
    old_fail = 0
    unknown = 0
    new_fail = [0] * len(P_VALUES)
    fixed = [0] * len(P_VALUES)
    regressed = [0] * len(P_VALUES)
    no_support = 0
    for obs, truth in group.items():
        double = d.double(obs)
        if not double:
            no_support += sum(truth.values())
        old = d.one_choice(obs)
        if obs != 0 and obs not in d.single:
            unknown += sum(truth.values())
        old_fail += sum(n for k, n in truth.items() if k != old)
        for i, p in enumerate(P_VALUES):
            new = d.choice(obs, p, double)
            new_fail[i] += sum(n for k, n in truth.items() if k != new)
            fixed[i] += sum(n for k, n in truth.items() if k == new and k != old)
            regressed[i] += sum(n for k, n in truth.items() if k != new and k == old)
    assert no_support == 0
    # Exhaustively recompute ≤1 risk for each p, including all histories, not just
    # those in held-out two-fault samples. Compute exact single-event mass units.
    fail1_old = 0
    fail1 = [0] * len(P_VALUES)
    changed = [0] * len(P_VALUES)
    count0 = sum(d.single.get(0, {}).values())
    squares = sum(sum(c.values()) ** 2 for o, c in d.single.items() if o != 0)
    bound_skips = 0
    for obs, single in d.single.items():
        old = d.one_choice(obs)
        total = sum(single.values())
        fail1_old += total - single[old]
        # At zero syndrome no-fault dominates all other mass for these p.
        if obs == 0:
            assert all((1 - p) ** d.L > 1 - (1 - p) ** d.L for p in P_VALUES)
            for i, p in enumerate(P_VALUES):
                fail1[i] += total - single[0]
            continue
        # For obs != 0, Cauchy-Schwarz bounds the ordered pair mass after
        # removing the zero group by sum of squares. Add 2*c0*cobs, then
        # divide by 2. Same-location subtraction can only decrease this.
        # If the unique single winner's relative integer margin beats this
        # bound at each predeclared p, its MAP choice is unchanged exactly.
        margin = single[old] - max([0] + [v for k, v in single.items() if k != old])
        upper2 = 2 * count0 * total + squares
        if all(
            30 * p.numerator * (p.denominator - p.numerator) * margin > p.numerator**2 * upper2
            for p in P_VALUES
        ):
            bound_skips += 1
            for i, p in enumerate(P_VALUES):
                fail1[i] += total - single[old]
            continue
        double = d.double(obs)
        for i, p in enumerate(P_VALUES):
            new = d.choice(obs, p, double)
            fail1[i] += total - single[new]
            changed[i] += new != old
    n = len(values)
    results = []
    for i, p in enumerate(P_VALUES):
        _zero, one, two, tail = tails(d.L, p)
        # Exact zero + single contribution, conditional-two estimated separately.
        # Full probability is NOT certified by a Wilson interval; report sampled
        # truncated estimate and separate exact omitted tail.
        one_err = one * Fraction(fail1[i], 15 * d.L)
        old_one_err = one * Fraction(fail1_old, 15 * d.L)
        results.append(
            {
                "p": float(p),
                "old_two_fault_failures": old_fail,
                "new_two_fault_failures": new_fail[i],
                "fixed_by_new": fixed[i],
                "regressed_by_new": regressed[i],
                "old_conditional_failure": old_fail / n,
                "new_conditional_failure": new_fail[i] / n,
                "old_conditional_wilson_95": wilson(old_fail, n),
                "new_conditional_wilson_95": wilson(new_fail[i], n),
                "old_single_fault_failure_units": fail1_old,
                "new_single_fault_failure_units": fail1[i],
                "single_history_decisions_changed": changed[i],
                "exact_zero_one_failure_old": float(old_one_err),
                "exact_zero_one_failure_new": float(one_err),
                "exact_two_location_probability": float(two),
                "exact_omitted_ge3_probability": float(tail),
                "rigorous_full_map_risk_interval_from_le1": [
                    float(old_one_err),
                    float(one_err + two + tail),
                ],
                "estimated_truncated_new_wilson_95": [
                    float(one_err) + float(two) * v for v in wilson(new_fail[i], n)
                ],
                "estimated_truncated_failure_old": float(old_one_err) + float(two) * old_fail / n,
                "estimated_truncated_failure_new": float(one_err) + float(two) * new_fail[i] / n,
            }
        )
    return {
        "terminal": terminal,
        "distinct_single_observations": len(d.single),
        "single_target_cells": sum(len(v) for v in d.single.values()),
        "same_location_correction_cells": sum(len(v) for v in d.same.values()),
        "heldout_two_fault_samples": n,
        "heldout_distinct_observations": len(group),
        "unknown_old_observations": unknown,
        "unknown_new_observations": no_support,
        "single_histories_proven_unchanged_by_bound": bound_skips,
        "results": results,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--receipt",
        type=Path,
        default=Path(__file__).with_name("qec64-noisy-extraction-final.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("qec64-multifault.json")
    )
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    r = json.loads(args.receipt.read_text())
    out = {
        "source_head": SOURCE,
        "source_sha256": hashlib.sha256(args.receipt.read_bytes()).hexdigest(),
        "seed": SEED,
        "rounds": ROUND_COUNT,
        "sample_count": args.samples,
        "p_values": [float(p) for p in P_VALUES],
        "results": [],
    }
    if args.resume and args.output.exists():
        prior = json.loads(args.output.read_text())
        if any(
            prior[k] != out[k]
            for k in ("source_head", "source_sha256", "seed", "rounds", "sample_count", "p_values")
        ):
            raise ValueError("incompatible resume")
        out = prior
    done = {v["name"] for v in out["results"]}
    for name in ARMS:
        if name in done:
            continue
        code, ticks, sigs = replay_circuit(r, name)
        values = samples(sigs, ticks, code, args.samples)
        arm = {
            "name": name,
            "locations": len(sigs),
            "independent_forward_two_fault_checks": min(128, len(values)),
        }
        for terminal in (False, True):
            arm["perfect_terminal" if terminal else "observed_only"] = evaluate(
                sigs, values, terminal
            )
            print(
                name,
                terminal,
                [
                    (x["old_two_fault_failures"], x["new_two_fault_failures"])
                    for x in arm["perfect_terminal" if terminal else "observed_only"]["results"]
                ],
                flush=True,
            )
        out["results"].append(arm)
        args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
