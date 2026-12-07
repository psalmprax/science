"""Controlled QEC search duel tests with an independent exact evaluator."""
from __future__ import annotations

import ast
import importlib.util
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CUE_SRC = ROOT / "constructive_qec" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CUE_SRC))

from apedp_dyn.vqc.qec_duel.arm import build_product_code as apedp_product_code
from apedp_dyn.vqc.qec_duel.arm import score_candidate as apedp_score
from apedp_dyn.vqc.qec_duel.arm import search as apedp_search
from constructive_qec.core import build_product_code as universe_product_code
from constructive_qec.core import evaluate_code_capacity as universe_score
from constructive_qec.search import search as universe_search


def _profile(seed: int) -> tuple[list[float], list[float]]:
    rng = random.Random(seed)
    px = [10.0 ** rng.uniform(-3.7, -1.7) for _ in range(15)]
    pz = [10.0 ** rng.uniform(-4.2, -2.0) for _ in range(15)]
    return px, pz


def _independent_evaluator():
    path = ROOT / "benchmarks" / "qec_duel" / "evaluator.py"
    spec = importlib.util.spec_from_file_location("qec_duel_test_evaluator", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate_candidate


def test_product_code_parameters_are_exact_and_asymmetric():
    evaluate = _independent_evaluator()
    for a, b in ((3, 5), (5, 3)):
        code = universe_product_code(a, b)
        candidate = {
            "n": code.n,
            "hx": list(code.hx),
            "hz": list(code.hz),
            "code_to_site": list(range(code.n)),
        }
        result = evaluate(candidate, [0.001] * 15, [0.0002] * 15)
        assert result["valid_css"] is True
        assert result["k"] == 1
        assert result["distance_x"] == a
        assert result["distance_z"] == b
        assert apedp_product_code(a, b).hx == code.hx
        assert apedp_product_code(a, b).hz == code.hz


def test_both_internal_scorers_match_the_independent_referee():
    evaluate = _independent_evaluator()
    px, pz = _profile(800)
    apedp_code = apedp_product_code(3, 5)
    universe_code = universe_product_code(3, 5)
    permutation = tuple(range(15))
    candidate = {
        "n": 15,
        "hx": list(apedp_code.hx),
        "hz": list(apedp_code.hz),
        "code_to_site": list(permutation),
    }
    external = evaluate(candidate, px, pz)["logical_failure"]
    assert apedp_score(apedp_code, permutation, px, pz) == pytest.approx(
        external, rel=1e-11, abs=1e-14
    )
    internal = universe_score(universe_code, permutation, px, pz)["logical_failure"]
    assert internal == pytest.approx(external, rel=1e-11, abs=1e-14)


def test_constructive_search_improves_dev_and_heldout_profile_over_apedp_arm():
    evaluate = _independent_evaluator()
    px_dev, pz_dev = _profile(800)
    arm_a = apedp_search(px_dev, pz_dev, budget=128, seed=21)
    arm_b = universe_search(px_dev, pz_dev, budget=128, beam_width=8)

    assert arm_a["candidate_evaluations"] == 128
    assert arm_b["candidate_evaluations"] == 128
    assert arm_a["proposal_evaluations"] == 128
    assert arm_b["proxy_evaluations"] >= 128

    a_dev = evaluate(arm_a["candidate"], px_dev, pz_dev)
    b_dev = evaluate(arm_b["candidate"], px_dev, pz_dev)
    assert b_dev["logical_failure"] < 0.9 * a_dev["logical_failure"]

    # Separate deterministic regression profile; the tournament held-outs are
    # the fresh, preregistered seeds in task_v1.json.
    px_holdout, pz_holdout = _profile(900)
    a_holdout = evaluate(arm_a["candidate"], px_holdout, pz_holdout)
    b_holdout = evaluate(arm_b["candidate"], px_holdout, pz_holdout)
    assert b_holdout["logical_failure"] < a_holdout["logical_failure"]


def test_constructive_universe_has_no_apedp_runtime_imports():
    forbidden = {"apedp", "apedp_dyn", "apedp_referee"}
    package = CUE_SRC / "constructive_qec"
    for path in package.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] not in forbidden for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden
