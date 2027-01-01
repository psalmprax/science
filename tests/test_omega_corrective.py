import pytest

from apedp_dyn.omega_interval_certificate import verify_allocation


def test_clean_allocation():
    assert (
        verify_allocation(
            [(1, 0, 2, "ZERO")],
            {"allocation": [(1, 0, 2, "ZERO", 0)], "slots": 1, "peak": 1, "witness": 0},
        )["peak_slots"]
        == 1
    )


@pytest.mark.parametrize(
    "row",
    [
        (1, 0.5, 2, "ZERO", 0),
        (1, 0, 2, "UNKNOWN", 0),
        (1, 0, 2, "ZERO", 0.0),
        (-1, 0, 2, "ZERO", 0),
        (True, 0, 2, "ZERO", 0),
    ],
)
def test_bad_certificate(row):
    with pytest.raises(ValueError):
        verify_allocation([row[:4]], {"allocation": [row], "slots": 1, "peak": 1, "witness": 1})


def test_overlap_same_wire_outside_clique():
    rows = [(1, 0, 3, "ZERO", 0), (1, 1, 3, "HMR", 1), (2, 4, 5, "ZERO", 0), (3, 4, 5, "END", 1)]
    with pytest.raises(ValueError):
        verify_allocation(
            [r[:4] for r in rows], {"allocation": rows, "slots": 2, "peak": 2, "witness": 4}
        )


def test_proof_manifest():
    import json
    import re
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "proofs"
    match = re.search(
        r"^defaultTargets\s*=\s*(\[[^\n]+\])$", (p / "lakefile.toml").read_text(), re.M
    )
    assert match is not None
    targets = json.loads(match.group(1))
    assert len(targets) == len(set(targets)) and targets
    assert set(targets) == {f.stem for f in p.glob("Omega*.lean")}


def test_unknown_schema():
    with pytest.raises(ValueError):
        verify_allocation(
            [], {"schema": "future", "allocation": [], "slots": 0, "peak": 0, "witness": None}
        )


def test_legacy_report_output(monkeypatch, capsys):
    import importlib.util
    import sys
    from pathlib import Path
    from types import ModuleType

    monkeypatch.setitem(sys.modules, "apedp_kernel", ModuleType("apedp_kernel"))
    path = Path(__file__).resolve().parents[1] / "benchmarks/openai_math_sandbox/run_sandbox.py"
    spec = importlib.util.spec_from_file_location("omega_audit_sandbox", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._print_report(
        {"results": [], "counts": {"verified": 0, "failed": 0, "unavailable": 0, "unsupported": 0}}
    )
    assert "attempted=0" in capsys.readouterr().out
