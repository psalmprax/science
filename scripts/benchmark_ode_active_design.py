"""Run the frozen OVERMIND-X active-design smoke benchmark.

This is a deterministic implementation check, not a blind scientific benchmark.
"""
from __future__ import annotations

import json

import numpy as np

from apedp_dyn.ode.active_design import select_active_points, select_random_points


def run() -> dict[str, object]:
    observed = np.linspace(-0.15, 0.15, 31)[:, None]
    rivals = ["x", "x**3"]
    active = select_active_points(
        rivals, ["x"], observed, noise_sd=0.03, count=3, cloud_size=4096,
        seed=17, trust_radius=0.8, jitter_scale=0.8, min_separation=0.05,
    )
    random = select_random_points(
        rivals, ["x"], observed, count=3, cloud_size=4096,
        seed=17, trust_radius=0.8, jitter_scale=0.8, min_separation=0.05,
    )
    if len(active) != 3 or len(random) != 3:
        raise SystemExit("FAIL: could not construct both three-point batches")
    active_gap = float(np.mean([abs(p.point[0] - p.point[0] ** 3) for p in active]))
    random_gap = float(np.mean([abs(p[0] - p[0] ** 3) for p in random]))
    result = {
        "benchmark": "OVERMIND-X-ACTIVE-DESIGN-001",
        "active_points": [list(p.point) for p in active],
        "random_points": [list(p) for p in random],
        "active_mean_rival_gap": active_gap,
        "random_mean_rival_gap": random_gap,
        "active_beats_random": active_gap > random_gap,
        "all_active_points_supported": all(p.support_distance <= 0.8 for p in active),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["active_beats_random"] or not result["all_active_points_supported"]:
        raise SystemExit("FAIL: frozen active-design expectation missed")
    return result


if __name__ == "__main__":
    run()
