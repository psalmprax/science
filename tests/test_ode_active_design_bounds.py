"""Bounds of the trust-region measurement selector (``apedp_dyn/ode/active_design.py``).

Added when the experiment was merged into ``stage`` (5 December 2026, Claude
Fable 5.2, on review): the distance from each candidate point to its nearest
observed state was computed in one piece, an array of cloud points x observed
states x dimensions. With the eight observed states of the experiment's own
benchmark that is nothing; with the rows of a real trajectory it is gigabytes.
It is now computed a block of points at a time. These tests hold the two things
that change must keep: the same numbers to the last bit, and bounded memory.
"""
from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from apedp_dyn.ode import active_design as ad


def _in_one_piece(points: np.ndarray, states: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The computation as the experiment first had it."""
    delta = (points[:, None, :] - states[None, :, :]) / scale
    result: np.ndarray = np.sqrt(np.min(np.sum(delta * delta, axis=2), axis=1))
    return result


@pytest.mark.parametrize(
    ("n_points", "n_states", "dimensions", "block_numbers"),
    [
        (4096, 8, 1, 4_000_000),      # the experiment's benchmark: one block
        (257, 40, 3, 600),            # five points to a block, a short last block
        (64, 300, 3, 100),            # fewer numbers allowed than one point needs
        (500, 33, 9, 3_000),          # nine dimensions: a pairwise sum inside
        (200, 21, 20, 8_400),         # twenty dimensions
        (1, 2, 1, 1),                 # the smallest input the selector admits
    ],
)
def test_the_distance_in_blocks_is_the_distance_in_one_piece_to_the_last_bit(
    monkeypatch: pytest.MonkeyPatch, n_points: int, n_states: int, dimensions: int,
    block_numbers: int,
) -> None:
    rng = np.random.default_rng(n_points * 7919 + n_states * 31 + dimensions)
    states = rng.normal(size=(n_states, dimensions)) * rng.uniform(0.01, 100.0, size=dimensions)
    points = states[rng.integers(0, n_states, size=n_points)] + rng.normal(
        size=(n_points, dimensions)
    )
    scale = np.std(states, axis=0)
    monkeypatch.setattr(ad, "_DISTANCE_BLOCK_NUMBERS", block_numbers)

    in_blocks = ad._support_distance(points, states, scale)

    assert in_blocks.shape == (n_points,)
    assert in_blocks.tobytes() == _in_one_piece(points, states, scale).tobytes()


def test_the_selection_does_not_depend_on_the_size_of_a_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(20261205)
    states = rng.normal(size=(60, 2))
    rivals = ["0.8*x0 - 0.3*x1", "0.8*x0 - 0.3*x1 + 0.05*x0*x1"]
    names = ["x0", "x1"]

    whole = ad.select_active_points(
        rivals, names, states, noise_sd=0.01, count=6, cloud_size=512, seed=3
    )
    whole_random = ad.select_random_points(rivals, names, states, count=6, cloud_size=512, seed=3)
    monkeypatch.setattr(ad, "_DISTANCE_BLOCK_NUMBERS", 250)
    in_blocks = ad.select_active_points(
        rivals, names, states, noise_sd=0.01, count=6, cloud_size=512, seed=3
    )
    in_blocks_random = ad.select_random_points(rivals, names, states, count=6, cloud_size=512, seed=3)

    assert len(whole) == 6
    assert in_blocks == whole
    assert in_blocks_random == whole_random


def test_many_observed_states_do_not_take_memory_in_proportion() -> None:
    """20,000 states in three dimensions: 2 GB twice in one piece, under 200 MB in blocks."""
    rng = np.random.default_rng(1)
    states = rng.normal(size=(20_000, 3))
    points = rng.normal(size=(4096, 3))
    scale = np.std(states, axis=0)

    tracemalloc.start()
    try:
        distance = ad._support_distance(points, states, scale)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert distance.shape == (4096,)
    assert np.all(np.isfinite(distance))
    assert np.all(distance >= 0)
    assert peak < 200 * 1024 * 1024, f"peak {peak / 1024 / 1024:.0f} MB"
