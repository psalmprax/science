"""Fault-witness-guided search over constructive QEC worlds."""
from __future__ import annotations

import random
import time
from collections.abc import Sequence
from itertools import combinations

from .core import build_product_code, evaluate_code_capacity, fault_witness_proxy


def _search_one_orientation(
    a: int,
    b: int,
    p_x: Sequence[float],
    p_z: Sequence[float],
    budget: int,
    beam_width: int,
    seed: int,
) -> tuple[dict, int]:
    code = build_product_code(a, b)
    n = code.n
    rng = random.Random(seed)
    starts = [tuple(range(n)), tuple(reversed(range(n)))]
    population: list[tuple[float, tuple[int, ...], float]] = []
    proxy_evaluations = 0
    random_restart_proposals = 0
    seen: set[tuple[int, ...]] = set()
    evaluations = 0

    for permutation in starts:
        score = evaluate_code_capacity(code, permutation, p_x, p_z)["logical_failure"]
        proxy = fault_witness_proxy(code, permutation, p_x, p_z)
        proxy_evaluations += 1
        population.append((float(score), permutation, proxy))
        seen.add(permutation)
        evaluations += 1
        if evaluations >= budget:
            break

    best = min(population, key=lambda row: row[0])
    while evaluations < budget:
        needed = min(beam_width, budget - evaluations)
        proposals: list[tuple[float, tuple[int, ...]]] = []
        for _exact, parent, _proxy in sorted(
            population, key=lambda row: (row[0], row[2])
        )[:beam_width]:
            for left, right in combinations(range(n), 2):
                candidate = list(parent)
                candidate[left], candidate[right] = candidate[right], candidate[left]
                permutation = tuple(candidate)
                if permutation in seen:
                    continue
                seen.add(permutation)
                proxy = fault_witness_proxy(code, permutation, p_x, p_z)
                proxy_evaluations += 1
                proposals.append((proxy, permutation))

        # A local pair-swap neighbourhood can become exhausted even though the
        # global permutation space is enormous. Deterministic random restarts
        # fill the remaining exact-evaluation budget without relaxing the
        # preregistered budget or evaluating duplicate layouts.
        attempts = 0
        max_attempts = max(256, 32 * budget)
        while len(proposals) < needed:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    "unable to produce enough unseen QEC layouts to consume "
                    f"the declared budget ({evaluations}/{budget} evaluations)"
                )
            candidate = list(range(n))
            rng.shuffle(candidate)
            permutation = tuple(candidate)
            if permutation in seen:
                continue
            seen.add(permutation)
            proxy = fault_witness_proxy(code, permutation, p_x, p_z)
            proxy_evaluations += 1
            random_restart_proposals += 1
            proposals.append((proxy, permutation))

        proposals.sort(key=lambda row: (row[0], row[1]))
        batch = proposals[:needed]
        new_population = []
        for proxy, permutation in batch:
            exact = float(
                evaluate_code_capacity(code, permutation, p_x, p_z)["logical_failure"]
            )
            row = (exact, permutation, proxy)
            new_population.append(row)
            evaluations += 1
            if exact < best[0]:
                best = row
        population = sorted(
            population + new_population,
            key=lambda row: (row[0], row[2], row[1]),
        )[:beam_width]

    candidate = {
        "schema_version": 1,
        "family": code.name,
        "a": a,
        "b": b,
        "n": n,
        "k": code.k,
        "hx": list(code.hx),
        "hz": list(code.hz),
        "code_to_site": list(best[1]),
        "search_method": "fault-witness-hypergraph-beam-with-deterministic-restarts",
        "search_proxy": best[2],
        "internal_logical_failure": best[0],
        "proxy_evaluations": proxy_evaluations,
        "random_restart_proposals": random_restart_proposals,
    }
    return candidate, evaluations


def search(
    p_x_by_site: Sequence[float],
    p_z_by_site: Sequence[float],
    *,
    budget: int = 128,
    beam_width: int = 8,
    seed: int = 0,
) -> dict:
    """Discover a layout using exact ML scoring and a structural fault proxy.

    This engine searches the same 15-qubit product-code family as the APEDP
    comparator, but explores arbitrary code-to-site bijections. The proxy
    orders mutations; every exact-scored candidate is unique within its
    orientation. If the local mutation frontier becomes exhausted, seeded
    random restarts maintain the declared exact-score budget. The independent
    benchmark referee redoes the final calculation from the emitted checks.
    """
    if len(p_x_by_site) != 15 or len(p_z_by_site) != 15:
        raise ValueError("the first experiment is fixed to 15 physical sites")
    if budget < 4:
        raise ValueError("budget must permit at least two starts per orientation")
    if beam_width < 1:
        raise ValueError("beam_width must be positive")

    started = time.perf_counter()
    orientations = [(3, 5), (5, 3)]
    budgets = [budget // 2, budget - budget // 2]
    outcomes = [
        _search_one_orientation(
            a, b, p_x_by_site, p_z_by_site, share, beam_width, seed + index
        )
        for index, ((a, b), share) in enumerate(zip(orientations, budgets, strict=True))
    ]
    total_evaluations = sum(count for _, count in outcomes)
    if total_evaluations != budget:
        raise AssertionError(
            f"constructive QEC search consumed {total_evaluations} exact evaluations; "
            f"expected {budget}"
        )
    winner = min(
        (candidate for candidate, _ in outcomes),
        key=lambda item: float(item["internal_logical_failure"]),
    )
    return {
        "engine": "constructive-universe",
        "budget": budget,
        "candidate_evaluations": total_evaluations,
        "proxy_evaluations": sum(
            int(candidate["proxy_evaluations"]) for candidate, _ in outcomes
        ),
        "random_restart_proposals": sum(
            int(candidate["random_restart_proposals"]) for candidate, _ in outcomes
        ),
        "search_wall_seconds": time.perf_counter() - started,
        "seed": seed,
        "candidate": winner,
        "scope": {
            "code_family": "asymmetric repetition-product CSS",
            "physical_qubits": 15,
            "noise_model": "independent site-dependent X and Z Pauli errors",
            "syndrome_model": "perfect code-capacity syndrome",
            "search_space": "all code-to-site permutations reached by pair-swap beam search and seeded random restarts",
        },
    }
