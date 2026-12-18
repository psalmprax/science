"""Audit-only tests of geometric proposals on synthetic development frames."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest

from apedp_dyn.discovery_l2 import contrast_confirmation as cc
from apedp_dyn.grammar.proposer_interface import CandidateProposal, StrategyArchetype
from apedp_dyn.proposers.composed import CompositeProposer
from apedp_dyn.proposers.geometric import GeometricLawProposer


def _points(d=3, count=4):
    return tuple(tuple(f"p{i}{c}" for c in "xyz"[:d]) for i in range(count))


def _frame(x):
    labels = [c for p in _points(x.shape[2], x.shape[1]) for c in p]
    return pd.DataFrame(x.reshape(len(x), -1), columns=labels)


def _values(x):
    u, v, w = (x[:, i] - x[:, 0] for i in range(1, 4))
    a, b = (np.linalg.norm(edge, axis=1) for edge in (u, v))
    cross = np.cross(u, v)
    cosine = (u * v).sum(axis=1) / (a * b)
    area = np.linalg.norm(cross, axis=1) / 2
    return {
        "distance": a,
        "inverse_square": 1 / a**2,
        "cosine": cosine,
        "angle": np.arccos(cosine),
        "ratio": a / b,
        "area": area,
        "signed_volume": (cross * w).sum(axis=1) / 6,
        "combination": a + b + area,
    }


@pytest.mark.parametrize(
    "kind",
    [
        "distance",
        "inverse_square",
        "cosine",
        "angle",
        "ratio",
        "area",
        "signed_volume",
        "combination",
    ],
)
def test_exports_formulas_that_transfer_to_unseen_coordinate_frames(kind):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(128, 4, 3))
    query = rng.normal(size=(29, 4, 3)) * 2
    rotation, _ = np.linalg.qr(rng.normal(size=(len(query), 3, 3)))
    moved = query @ rotation + rng.normal(size=(len(query), 1, 3))
    stage = GeometricLawProposer(_points(), oriented=True)
    (proposal,) = stage.fit_and_propose(
        _frame(x).assign(response=_values(x)[kind]), target_col="response"
    )
    assert isinstance(proposal, CandidateProposal)
    assert proposal.strategy_archetype is StrategyArchetype.PHYSICAL_INVARIANT
    assert proposal.metadata["selection_pool_size"] >= proposal.metadata["feature_count"]
    assert proposal.metadata["orientation_sensitive"] == (kind == "signed_volume")
    assert "response" not in proposal.formula
    test = _frame(moved)
    np.testing.assert_allclose(
        proposal.compute_score(test[test.columns[::-1]]), _values(query)[kind]
    )
    moved[:, :, 0] *= -1
    np.testing.assert_allclose(proposal.compute_score(_frame(moved)), _values(moved)[kind])


def test_planar_ambiguity_retains_each_combination_of_signs():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(180, 4, 2))
    x[:, 0] = 0
    x[:, 1, 0] = rng.uniform(1, 3, len(x))
    x[:, 1, 1] = 0
    x[:, 2, 1] = rng.uniform(0, 2, len(x))
    x[:, 3, 1] = rng.uniform(0, 2, len(x))
    y = x[:, 1, 0] * (x[:, 2, 1] + 3 * x[:, 3, 1]) / 2
    cases = GeometricLawProposer(_points(2), oriented=True, max_terms=2).fit_and_propose(
        _frame(x).assign(target=y)
    )
    assert len(cases) == 4
    mirror = x.copy()
    mirror[:, :, 1] *= -1
    expected = [
        x[:, 1, 0] * (i * x[:, 2, 1] + 3 * j * x[:, 3, 1]) / 2
        for i, j in product((-1, 1), repeat=2)
    ]
    for p in cases:
        assert p.metadata["mirror_ambiguous"]
        np.testing.assert_allclose(p.compute_score(_frame(x)), y)
        seen = p.compute_score(_frame(mirror))
        index = next(k for k, values in enumerate(expected) if np.allclose(seen, values))
        expected.pop(index)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_separate_referee_can_resolve_handedness_with_fresh_mirrored_points(sign):
    rng = np.random.default_rng(23)
    x = rng.normal(size=(140, 4, 3))
    x[_values(x)["signed_volume"] * sign < 0, :, 0] *= -1
    y = _values(x)["signed_volume"] + rng.normal(0, 0.001, len(x))
    stage = CompositeProposer([GeometricLawProposer(_points(), oriented=True)])
    contenders = stage.fit_and_propose(_frame(x).assign(target=y))
    assert len(contenders) == 2 and not stage.failures
    assert all(c.metadata["mirror_ambiguous"] for c in contenders)
    assert len({c.candidate_id for c in contenders}) == 2
    # The proposer only receives development measurements. The referee owns the new rows.
    pool = rng.normal(size=(90, 4, 3))
    pool[_values(pool)["signed_volume"] * sign > 0, :, 0] *= -1
    observed = _values(pool)["signed_volume"]

    def fitted(c):
        def basis(a):
            return c.compute_score(_frame(a.reshape(-1, 4, 3)))[:, None]

        return cc.fit_candidate(c.candidate_id, basis, x.reshape(len(x), -1), y, "absolute")

    out = cc.contrast_confirm(
        [fitted(c) for c in contenders],
        pool.reshape(len(pool), -1),
        lambda rows: observed[rows],
        noise="absolute",
    )
    assert out.verdict == cc.UNIQUE
    assert out.survivor == next(
        c.candidate_id for c in contenders if c.metadata["orientation_sensitive"]
    )


def test_reflection_invariant_default_does_not_invent_handedness():
    x = np.random.default_rng(9).normal(size=(80, 4, 3))
    x = np.concatenate((x, x * np.array([-1, 1, 1])))
    assert not GeometricLawProposer(_points()).fit_and_propose(
        _frame(x).assign(target=_values(x)["signed_volume"])
    )


def test_coincident_points_and_irrelevant_columns_do_not_break_distance_selection():
    x = np.random.default_rng(504).normal(size=(96, 2, 2))
    x[0, 0] = x[0, 1]
    y = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
    stage = GeometricLawProposer(_points(2, 2))
    (p,) = stage.fit_and_propose(_frame(x).assign(unrelated=y, target=y))
    assert p.metadata["geometry_terms"] == ["distance(0,1)"]
    np.testing.assert_allclose(p.compute_score(_frame(x)), y)
    assert not stage.fit_and_propose(_frame(x).assign(target=3))
    assert not stage.fit_and_propose(_frame(x * 0).assign(target=y))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1j])
def test_invalid_development_values_are_refused(bad):
    df = _frame(np.ones((8, 2, 2))).assign(target=bad)
    with pytest.raises(ValueError):
        GeometricLawProposer(_points(2, 2)).fit_and_propose(df)


def test_column_identity_and_budget_contracts():
    for points in [
        (("a", "b"), ("a", "d")),
        (("a", "b"), ("c", "d", "e")),
        (("a", "b"), ("c", "d()")),
    ]:
        with pytest.raises(ValueError):
            GeometricLawProposer(points)
    for options in ({"max_terms": 0}, {"beam_width": 0}, {"oriented": "false"}):
        with pytest.raises(ValueError):
            GeometricLawProposer(_points(), **options)
    with pytest.raises(ValueError, match="target"):
        GeometricLawProposer(_points(2, 2)).fit_and_propose(
            _frame(np.ones((8, 2, 2))), target_col="p0x"
        )


@pytest.mark.parametrize("vertex", range(4))
def test_shape_and_plane_distance_for_each_choice_of_origin(vertex):
    rng = np.random.default_rng(744)
    x = rng.normal(size=(120, 4, 3))
    others = [j for j in range(4) if j != vertex]
    u, v, w = (x[:, j] - x[:, vertex] for j in others)
    triple = np.linalg.det(np.stack([u, v, w], axis=1))
    norm = np.prod([np.linalg.norm(edge, axis=1) for edge in (u, v, w)], axis=0)
    a, b, c = (x[:, j] for j in others)
    normal = np.cross(b - a, c - a)
    distance = ((x[:, vertex] - a) * normal).sum(axis=1) / np.linalg.norm(normal, axis=1)
    stage = GeometricLawProposer(_points(), oriented=True)
    for y, power in [(triple / norm, 0), (distance, 1)]:
        (law,) = stage.fit_and_propose(_frame(x).assign(target=y))
        factors = rng.uniform(0.1, 10, len(x))
        changed = x * factors[:, None, None] * np.array([-1, 1, 1])
        np.testing.assert_allclose(law.compute_score(_frame(changed)), -y * factors**power)


def test_normalized_planar_orientation_and_perpendicular_distance():
    x = np.random.default_rng(22).normal(size=(72, 3, 2))
    a, b, c = (x[:, i] for i in range(3))
    cross = np.linalg.det(np.stack([b - a, c - a], axis=1))
    stage = GeometricLawProposer(_points(2, 3), oriented=True)
    for denominator in (
        np.linalg.norm(c - b, axis=1),
        np.linalg.norm(b - a, axis=1) * np.linalg.norm(c - a, axis=1),
    ):
        y = cross / denominator
        (law,) = stage.fit_and_propose(_frame(x).assign(target=y))
        np.testing.assert_allclose(law.compute_score(_frame(x[:, :, [1, 0]])), -y)


def test_surface_angles_and_logarithmic_stretch_survive_coordinate_changes():
    x = np.random.default_rng(92).normal(size=(144, 4, 3))
    u, v, w = (x[:, j] - x[:, 0] for j in (1, 2, 3))

    def unit(a):
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    def dot(a, b):
        return np.sum(a * b, axis=1)

    n, m = unit(np.cross(u, v)), unit(np.cross(u, w))
    a, b, c = map(unit, (u, v, w))
    y = {
        "dihedral_cosine": dot(n, m),
        "signed_dihedral_angle": np.arctan2(dot(a, np.cross(n, m)), dot(n, m)),
        "signed_solid_angle": 2
        * np.arctan2(
            np.linalg.det(np.stack([a, b, c], axis=1)), 1 + dot(a, b) + dot(a, c) + dot(b, c)
        ),
        "log_stretch": np.log(np.linalg.norm(u, axis=1) / np.linalg.norm(w - v, axis=1)),
    }
    for label, values in y.items():
        (p,) = GeometricLawProposer(_points(), oriented=True).fit_and_propose(
            _frame(x).assign(target=values)
        )
        assert p.metadata["geometry_terms"][0].startswith(label)
        negative = label.startswith("signed")
        np.testing.assert_allclose(
            p.compute_score(_frame(x[:, :, [1, 0, 2]] * 9)), -values if negative else values
        )


def test_noisy_volume_fit_can_use_physical_zero_and_preserve_units():
    rng = np.random.default_rng(53)
    x = rng.normal(size=(144, 4, 3))
    volume = _values(x)["signed_volume"]
    y = volume + 0.01 * rng.normal(size=len(volume))
    (p,) = GeometricLawProposer(_points(), oriented=True).fit_and_propose(
        _frame(x).assign(target=y)
    )
    assert p.metadata["geometry_terms"] == ["signed_volume(0,1,2,3)"]
    np.testing.assert_allclose(p.compute_score(_frame(x / 10)), p.compute_score(_frame(x)) / 1000)
