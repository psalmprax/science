"""Read-only receipt checker for the QEC equation and comparison ledger."""

from __future__ import annotations

import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

from replay_qec64_cyclic_benchmark import (
    CHANNELS,
    binomial_tail,
    direct_z,
    family_structure,
    rank,
    rectangular,
    selected_structure,
)

D = Path(__file__).parent
SOURCE = "aab065c2b8dfabc96e9dd1ca5919216f588310af"
GX_EXP = (0, 5, 8, 11, 17, 22, 23, 25, 27, 28, 31, 33, 34, 36, 37, 38, 39)
GZ_EXP = (0, 4, 6, 8, 9, 10, 15, 19)
FILES = (
    "qec64-rectangular.json",
    "qec64-cyclic-css.json",
    "qec64-cyclic-benchmark-v1.json",
    "higher-order-independent.json",
    "qec-extraction-benchmark-v1.json",
    "qec64-noisy-extraction-final.json",
    "qec64-noisy-benchmark-v1.json",
    "qec64-multifault.json",
    "qec64-joint-recovery.json",
    "qec64-witness-recovery.json",
    "qec64-joint-witness.json",
    "qec64-weighted-multifault.json",
    "qec64-weighted-joint-recovery.json",
    "qec64-weighted-readout.json",
    "qec64_weighted_multifault.py",
    "qec64_recovery_lift.py",
    "qec64_witness_recovery.py",
)


def load(name):
    return json.loads((D / name).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def span(rows):
    out = {0}
    for r in rows:
        out |= {s ^ r for s in out}
    return out


def anti15(a, b):
    mask = (1 << 15) - 1
    return (((a & mask) & (b >> 15)).bit_count() + ((b & mask) & (a >> 15)).bit_count()) & 1


def block_masks(lengths):
    starts = [0, *itertools.accumulate(lengths)]
    b = [((1 << m) - 1) << a for a, m in zip(starts, lengths, strict=False)]
    zs = [
        (1 << j) | (1 << (j + 1))
        for a, end in itertools.pairwise(starts)
        for j in range(a, end - 1)
    ]
    xs = [a | b for a, b in itertools.pairwise(b)]
    lx = b[lengths.index(min(lengths))]
    lz = sum(1 << s for s in starts[:-1])
    require(sum(lengths) == 64 and rank(xs) + rank(zs) == 63, "block rank")
    require(not any((x & z).bit_count() % 2 for x in xs for z in zs), "block commutation")
    require(
        not any((lx & z).bit_count() % 2 for z in zs)
        and not any((lz & x).bit_count() % 2 for x in xs)
        and (lx & lz).bit_count() % 2 == 1,
        "block logical witnesses",
    )
    return lx, lz


def core():
    old = load("qec64-rectangular.json")
    frozen = load("qec64-cyclic-benchmark-v1.json")
    c = load("qec64-cyclic-css.json")
    cert = c["certificate"]
    require(sum(1 << i for i in GX_EXP) == int(cert["gx"], 16), "X polynomial expansion")
    require(sum(1 << i for i in GZ_EXP) == int(cert["gz"], 16), "Z polynomial expansion")
    structure = family_structure(cert)
    sx, _sz, lx, _lz = selected_structure(c, *structure)
    require(
        frozen["selected"]["x_stabilizers"] == c["x_stabilizers"]
        and frozen["selected"]["z_stabilizers"] == c["z_stabilizers"],
        "frozen mask identity",
    )
    counts, selected = direct_z(sx, lx, [CHANNELS[0][1]])
    require(counts == c["patterns_by_weight"], "selected pattern count")
    lo, up = selected[CHANNELS[0][1]]
    xt = binomial_tail(63, CHANNELS[0][0], 8)
    upper = up + xt - up * xt
    require(
        lo == Fraction(c["exact_z_failure_lower"])
        and up == Fraction(c["exact_z_failure_upper"])
        and xt == Fraction(c["exact_x_tail_upper"]),
        "selected independent endpoint mismatch",
    )
    require(
        Fraction(frozen["exact_channel_panel"][0]["total_upper"]) == upper,
        "frozen exact total upper",
    )
    px, pz = CHANNELS[0]
    baseline = rectangular(old["baseline"]["block_lengths"], px, pz)
    unequal = rectangular(old["selected"]["block_lengths"], px, pz)
    for result, value in ((old["baseline"], baseline), (old["selected"], unequal)):
        require(
            value == Fraction(int(result["exact_numerator"]), int(result["exact_denominator"])),
            "independent matched rectangular exact score mismatch",
        )
    bmask = block_masks(old["baseline"]["block_lengths"])
    umask = block_masks(old["selected"]["block_lengths"])
    extract = load("qec-extraction-benchmark-v1.json")
    original = extract["arms"]["baseline"]["basis"]
    new = extract["arms"]["candidate"]["basis"]
    h = load("higher-order-independent.json")
    witness = h["independent"][0]["candidate"]["weight5_logical_witness"]
    require(
        len(span(original)) == len(span(new)) == 4096
        and span(original) == span(new) == span(h["selected"]["stabilizers"]),
        "15/3 basis subgroup mismatch",
    )
    require(
        not any(anti15(a, b) for a, b in itertools.combinations(new, 2)), "15/3 commuting basis"
    )
    require(
        witness not in span(new) and not any(anti15(witness, a) for a in new),
        "15/3 logical witness",
    )
    require(((witness & 32767) | (witness >> 15)).bit_count() == 5, "15/3 witness weight")
    require(0 < lo <= upper < unequal < baseline, "strict comparison")
    return {
        "c": c,
        "old": old,
        "baseline": baseline,
        "unequal": unequal,
        "lo": lo,
        "up": upper,
        "bmask": bmask,
        "umask": umask,
        "extract": extract,
        "higher": h,
        "witness": witness,
    }


def fmt(x):
    return f"{float(x):.12g}"


def render():
    k = core()
    c = k["c"]
    b = k["baseline"]
    u = k["unequal"]
    lo = k["lo"]
    up = k["up"]
    lines = [
        "### Exact matched 64-data/one-logical scores, pX=1/1000, pZ=1/10000",
        "",
        "| Construction | X/Z distance | Any logical failure |",
        "|---|---:|---:|",
        f"| Balanced 8×8 | 8/8 | {fmt(b)} (exact) |",
        f"| Unequal 9,9,9,9,9,9,10 | 9/7 | {fmt(u)} (exact) |",
        f"| Selected cyclic | >=15/>=8 | [{fmt(lo)}, {fmt(up)}] |",
        "",
        f"- Balanced/unequal = {float(b / u):.12f}× exactly derived.",
        f"- Unequal/cyclic conservative minimum ratio ≈ {float(u / up):.12f}×.",
        f"- Balanced/cyclic conservative minimum ratio ≈ {float(b / up):.12f}×; minimum reduction ≈ {float(100 * (1 - up / b)):.12f}%.",
        f"- Physical X/Z witness masks for balanced: {k['bmask'][0]}, {k['bmask'][1]}; unequal: {k['umask'][0]}, {k['umask'][1]}.",
        "",
        "### Complete selected cyclic basis (decimal bit masks)",
        "",
        "```text",
        "X (" + str(len(c["x_stabilizers"])) + " rows):",
        ", ".join(c["x_stabilizers"]),
        "Z (" + str(len(c["z_stabilizers"])) + " rows, last is spectator):",
        ", ".join(c["z_stabilizers"]),
        f"logical X = {c['logical_x_witness']}; logical Z = {c['logical_z_witness']}",
        "five quotient X masks = " + ", ".join(c["five_logical_quotient_masks"]),
        f"selector (binary) = {c['winner_selector']:05b}",
        "gX exponents = " + ", ".join(map(str, GX_EXP)),
        "gZ exponents = " + ", ".join(map(str, GZ_EXP)),
        "```",
        "",
        "### Separate [[15,3,5]] extraction code",
        "",
        "```text",
        "Original basis packed X|(Z<<15):",
        ", ".join(map(str, k["extract"]["arms"]["baseline"]["basis"])),
        "Frozen degree-7 basis packed X|(Z<<15):",
        ", ".join(map(str, k["extract"]["arms"]["candidate"]["basis"])),
        f"Independent weight-five logical witness = {k['witness']}; Pauli string = {k['higher']['independent'][0]['candidate']['weight5_logical_pauli']}",
        "```",
        "",
    ]
    e = k["extract"]["arms"]
    lines += [
        "| Two rounds at p=1e-5 | Old | Frozen degree-7 |",
        "|---|---:|---:|",
        f"| Elementary gates/round | {e['baseline']['elementary_gates_per_round']} | {e['candidate']['elementary_gates_per_round']} |",
        f"| Active locations | {e['baseline']['expected']['locations']} | {e['candidate']['expected']['locations']} |",
    ]
    for i, label in ((2, "Observed-only full recovery"), (3, "Perfect-terminal logical")):
        vals = [a["expected"]["bounds"][i] for a in (e["baseline"], e["candidate"])]
        lines.append(
            f"| {label} | [{fmt(vals[0]['failure_lower'])}, {fmt(vals[0]['failure_upper'])}] | [{fmt(vals[1]['failure_lower'])}, {fmt(vals[1]['failure_upper'])}] |"
        )
    weighted = load("qec64-weighted-multifault.json")
    joint = load("qec64-weighted-joint-recovery.json")
    arms = weighted["arms"]
    cyc = arms["cyclic_combined"]["observed_only"]
    lines += [
        "",
        "### Weighted decoder: 1,000 conditional exactly-two underlying-event samples per cell",
        "",
        "| Profile | Base p | Cyclic old→new | Best tested incumbent new | Rigorous strict cyclic win? |",
        "|---|---:|---:|---:|---|",
    ]
    for profile in weighted["models"]:
        for i, row in enumerate(cyc[profile]):
            best = min(
                a["observed_only"][profile][i]["new_failures"]
                for n, a in arms.items()
                if n != "cyclic_combined"
            )
            lower = min(
                a["observed_only"][profile][i]["rigorous_full_map_risk_interval_from_le1"][0]
                for n, a in arms.items()
                if n != "cyclic_combined"
            )
            win = row["rigorous_full_map_risk_interval_from_le1"][1] < lower
            lines.append(
                f"| {profile} | {row['p']:g} | {row['old_failures']}→{row['new_failures']} | {best} | {'Yes' if win else 'No, overlap'} |"
            )
    noisy = load("qec64-noisy-extraction-final.json")
    r = [x for x in noisy["results"] if x["rounds"] == 3]
    lines += [
        "",
        "### Circuit layer and active-location resource comparison",
        "",
        "| Arm | Ticks (3 rounds) | Active locations | CNOT support/round |",
        "|---|---:|---:|---:|",
    ]
    for row in r:
        lines.append(
            f"| {row['name']} | {row['ticks']} | {row['locations']} | {row['check_support']} |"
        )
    lines += [
        "",
        "### Weighted joint extraction+recovery sample, p=1e-5 and pR=5p",
        "",
        "| Profile | Cyclic sample interval | Best incumbent sample lower | Cyclic intended gates (mean) |",
        "|---|---:|---:|---:|",
    ]
    for profile in joint["models"]:
        row = joint["arms"]["cyclic_combined"]["observed_only"][profile][1][
            "physical_recovery_on_sampled_two_events"
        ]
        rate = row["rates"][1]
        lower = min(
            a["observed_only"][profile][1]["physical_recovery_on_sampled_two_events"]["rates"][1][
                "sample_empirical_risk_le1_recovery"
            ]
            for n, a in joint["arms"].items()
            if n != "cyclic_combined"
        )
        lines.append(
            f"| {profile} | [{fmt(rate['sample_empirical_risk_le1_recovery'])}, {fmt(rate['sample_empirical_upper_with_ge2_recovery_tail'])}] | {fmt(lower)} | {row['mean_correction_gates']:.6g} |"
        )
    witness = load("qec64-joint-witness.json")["arms"]["cyclic_combined"]
    lines += [
        "",
        "### Actual recovery witness optimization (same 2,000 extraction pairs)",
        "",
        f"- Intended gates mean: {witness['previous_mean_gates']} → {witness['witness_mean_gates']}; maximum {witness['previous_max_gates']} → {witness['witness_max_gates']}; strictly improved frames {witness['paired_weight_improved']}; same indexed-decoder failures {witness['decoder_failures_without_recovery_noise']}.",
        f"- pR=5e-5 prior sample interval [{fmt(witness['conditional_recovery_gate_bounds'][1]['previous_lift']['conditional_sample_risk_lower'])}, {fmt(witness['conditional_recovery_gate_bounds'][1]['previous_lift']['conditional_sample_risk_upper'])}], new interval [{fmt(witness['conditional_recovery_gate_bounds'][1]['witness_lift']['conditional_sample_risk_lower'])}, {fmt(witness['conditional_recovery_gate_bounds'][1]['witness_lift']['conditional_sample_risk_upper'])}].",
        "",
        "### Pinned source receipt and implementation hashes (SHA-256)",
        "",
    ]
    for name in FILES:
        lines.append(f"- [{name}]({name}): `{hashlib.sha256((D / name).read_bytes()).hexdigest()}`")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
