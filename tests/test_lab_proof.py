"""Audit-only tests for exact lab identities. No observations enter this path."""

import json
import os
from pathlib import Path
from subprocess import TimeoutExpired

import pytest

from apedp_dyn.lab import proof
from apedp_dyn.lab.proof import prove_identity, verify_identity


def test_squared_distance_proof_can_be_replayed_and_detects_tampering():
    left = "(ax - bx)**2 + (ay - by)**2"
    right = "ax**2 + ay**2 + bx**2 + by**2 - 2*(ax*bx + ay*by)"
    report = prove_identity(left, right, ("ax", "ay", "bx", "by"))
    assert report["status"] == "proved"
    assert report["method"] == "rational_polynomial"
    restored = json.loads(json.dumps(report, allow_nan=False))
    assert verify_identity(restored)
    assert not verify_identity(dict(restored, left="0"))
    assert not verify_identity(dict(restored, status="disproved"))
    restored["certificate"]["left"][0][-1] = "999"
    assert not verify_identity(restored)


def test_refutation_carries_exact_nonzero_witness():
    report = prove_identity("(x-y)**2", "x**2+y**2", ["x", "y"])
    assert report["status"] == "disproved"
    values = report["certificate"]["counterexample"]
    x, y = values["x"], values["y"]
    assert (x - y) ** 2 != x**2 + y**2
    assert verify_identity(report)
    values["x"] = 0
    assert not verify_identity(report)


@pytest.mark.parametrize(
    ("a", "b", "result"),
    [
        ("0.1+0.2", "3/10", "proved"),
        ("1.00000000000000000001", "1", "disproved"),
        ("1e-500", "0", "disproved"),
        ("1/(-2+4)", "0.5", "proved"),
    ],
)
def test_rational_constants_have_no_float_rounding(a, b, result):
    report = prove_identity(a, b, [])
    assert report["status"] == result
    assert verify_identity(report)


@pytest.mark.parametrize(
    "expr",
    [
        "1/(2-2)",
        "x/x",
        "1/(x-x+1)",
        "x ** (-1)",
        "x**(1/2)",
        "x ** y",
        "sqrt(x)",
        "unknown",
        "x.__class__",
        "x or y",
        "__import__('os')",
        "1//3",
        "x ^ 2",
        "x +",
        "True",
        "0xFF",
        "1e999999999",
        "x ** 99999999",
        "(x + y + z + a + b)**64",
        "x+" * 1500 + "x",
        "x; print(0)",
    ],
)
def test_out_of_grammar_or_over_budget_is_never_promoted(expr):
    report = prove_identity(expr, expr, ("x", "y", "z", "a", "b"))
    assert report["status"] == "unsupported"
    assert not verify_identity(report)


@pytest.mark.parametrize("variables", ["x", ["x", "x"], ["for"], ["this; bad"], ["λ"], [42]])
def test_variables_must_be_distinct_ascii_identifiers(variables):
    assert prove_identity("1", "1", variables)["status"] == "unsupported"


def test_replay_never_runs_caller_source(monkeypatch):
    report = prove_identity("x", "x", ["x"])
    report["certificate"]["lean_source"] = "untrusted"

    def unexpected(_source):
        pytest.fail("the altered report reached the kernel")

    monkeypatch.setattr(proof, "_kernel", unexpected)
    assert not verify_identity(report, lean=True)


@pytest.mark.parametrize("error", [FileNotFoundError(), TimeoutExpired("lean", 30)])
def test_requested_kernel_failure_is_explicit(monkeypatch, error):
    def failed(source):
        raise error

    monkeypatch.setattr(proof, "_kernel", failed)
    report = prove_identity("x", "x", ["x"], lean=True)
    assert report["status"] == "unknown"
    assert not verify_identity(prove_identity("x", "x", ["x"]), lean=True)


def test_pinned_lean_checks_the_rational_identity_and_counterexample():
    root = Path(__file__).resolve().parents[1]
    pin = root / "lean_checked" / "lean-toolchain"
    if not pin.is_file():
        pytest.skip("Lean toolchain pin unavailable")
    version = pin.read_text().strip()
    home = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    if not (
        home / "toolchains" / version.replace("/", "--").replace(":", "---") / "bin" / "lean"
    ).is_file():
        pytest.skip("local Lean toolchain unavailable")
    r = prove_identity("(x/2-y/3)**2", "x**2/4-x*y/3+y**2/9", ["x", "y"], lean=True)
    assert r["method"] == "lean4" and r["status"] == "proved"
    assert r["certificate"]["toolchain"] == version
    assert verify_identity(r)
    other = prove_identity("x*y", "0", ["x", "y"])
    assert other["status"] == "disproved"
    assert verify_identity(other, lean=True)
    assert prove_identity("x", "x", ["x", "unused"], lean=True)["status"] == "proved"
    assert prove_identity("x", "x+1", ["x", "unused"], lean=True)["status"] == "disproved"
