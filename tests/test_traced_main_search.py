# Tests of the traced copy (decision D-51): the squashed version of tests/test_main_search.py, pointed at the traced modules.
"""PySR as a proposer, and the main search path around it (first pass, search, confirmation, adequacy)."""
from __future__ import annotations

import functools
import sys
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import sympy as sp

from apedp_dyn.discovery_l2 import traced_main_search as main_search
from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace
from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase
from apedp_dyn.proposers import pysr_proposer
from apedp_dyn.proposers.fit_guard import FitGuardProposer
from apedp_dyn.proposers.hard_exit import HardExit
from apedp_dyn.proposers.portfolio import PortfolioProposer
from apedp_dyn.proposers.pysr_proposer import PySRProposer, PySRUnavailableError, hall_of_fame
from apedp_dyn.proposers.structure_memory import Memory, StructureMemoryProposer
from apedp_dyn.proposers.traced_composed import CompositeProposer


class FakeRegressor:
    """Stands in for ``PySRRegressor``: returns a fixed hall of fame and records what it was given."""

    def __init__(self, equations, **settings):
        self.settings = settings
        self._equations = equations
        self.fitted_with = None

    def fit(self, X, y, variable_names=None):
        self.fitted_with = (X.shape, list(variable_names))
        self.equations_ = pd.DataFrame([{"sympy_format": sp.sympify(text), "complexity": c, "loss": loss, "score": score}
                                        for text, c, loss, score in self._equations])
        return self


def _factory(equations, made):
    def build(**settings):
        made.append(FakeRegressor(equations, **settings))
        return made[-1]
    return build


def test_hall_of_fame_puts_pysrs_pick_first_then_orders_by_loss():
    model = FakeRegressor([("x0", 1, 5.0, 0.0), ("x0*x1", 3, 0.011, 2.0), ("x0*x1 + 0.01*x0", 7, 0.010, 0.1),
                           ("x0 + x1", 3, 2.0, 0.4)]).fit(np.zeros((2, 2)), np.zeros(2), ["x0", "x1"])
    order = [str(r["expr"]) for r in hall_of_fame(model)]
    assert order[0] == "x0*x1"  # within 1.5 times the lowest loss, and the highest score
    assert [sp.sympify(o) for o in order[1:]] == [sp.sympify(t) for t in ("x0*x1 + 0.01*x0", "x0 + x1", "x0")]


def test_proposer_emits_candidates_in_the_callers_feature_names_and_decides_nothing():
    made: list[FakeRegressor] = []
    proposer = PySRProposer(budget_seconds=5, max_proposals=2,
                            regressor_factory=_factory([("x0*exp(-0.5*x1)", 6, 0.01, 1.0), ("x0", 1, 3.0, 0.0), ("x1", 1, 4.0, 0.0)], made))
    frame = pd.DataFrame({"mass": [1.0, 2.0, 3.0], "sin": [0.0, 1.0, 2.0], "target": [1.0, 1.2, 1.1]})
    proposals = proposer.fit_and_propose(frame, guesses=["mass/sin"])
    assert made[0].fitted_with == ((3, 2), ["x0", "x1"])  # neutral names: a column called "sin" cannot collide
    assert made[0].settings["guesses"] == ["x0/x1"] and made[0].settings["budget_seconds"] == 5.0
    assert len(proposals) == 2 and all(isinstance(p, CandidateProposal) for p in proposals)
    best = proposals[0]
    assert best.proposer_id == "pysr_proposer" and "mass" in best.formula and "x0" not in best.formula
    assert best.compute_score(frame) == pytest.approx(frame["mass"] * np.exp(-0.5 * frame["sin"]))
    assert best.metadata["selection_pool_size"] == 3 and best.parameters["complexity"] == 6
    assert not hasattr(best, "accepted")


def test_seeds_are_written_as_julia_and_a_seed_pysr_rejects_does_not_cost_the_search():
    made: list[FakeRegressor] = []
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 4.0], "target": [1.0, 2.0, 3.0]})
    PySRProposer(regressor_factory=_factory([("x0", 1, 1.0, 0.0)], made)).fit_and_propose(frame, guesses=["0.5*a/b**2 - 0.1"])
    assert "^" in made[0].settings["guesses"][0] and "**" not in made[0].settings["guesses"][0]

    class Picky(FakeRegressor):
        def fit(self, X, y, variable_names=None):
            if self.settings.get("guesses"):
                raise RuntimeError("ParseError: cannot read the seed")
            return super().fit(X, y, variable_names)

    built: list[Picky] = []

    def factory(**settings):
        built.append(Picky([("x0*x1", 3, 0.1, 1.0)], **settings))
        return built[-1]

    proposals = PySRProposer(regressor_factory=factory).fit_and_propose(frame, guesses=["a/b"])
    assert len(built) == 2 and built[1].settings["guesses"] is None
    assert proposals[0].metadata["seeded_with"] == 0 and "ParseError" in proposals[0].metadata["seed_rejected"]


def test_missing_pysr_is_an_explicit_error_not_a_silent_fallback(monkeypatch):
    monkeypatch.setitem(sys.modules, "pysr", None)
    with pytest.raises(PySRUnavailableError):
        pysr_proposer.default_regressor(budget_seconds=1, binary=("+",), unary=(), seed=0, guesses=None)


class _Ledger:
    def __init__(self):
        self.records = []

    def record_trial(self, **fields):
        self.records.append(fields)


class _Scripted(ProposerBase):
    """A proposer that returns fixed formulas, or fails the test if it is called at all."""

    def __init__(self, formulas=None):
        self.formulas, self.calls = formulas, []

    @property
    def proposer_id(self) -> str:
        return "scripted"

    def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
        if self.formulas is None:
            raise AssertionError("the search stage must not run after a confirmed early stop")
        self.calls.append({"columns": list(train_data.columns), "guesses": list(guesses or ())})
        return tuple(CandidateProposal(proposer_id="scripted", candidate_id=f"s{i}", formula=f, strategy_archetype=None,
                                       declared_scale_invariant=False) for i, f in enumerate(self.formulas))


def _problem(law, noise=0.01, seed=0, n=300):
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.0, 5.0, (n, 2))
    pool = rng.uniform(1.0, 5.0, (600, 2))
    fn = sp.lambdify([sp.Symbol("a"), sp.Symbol("b")], sp.sympify(law), "numpy")
    y = fn(*X.T) * (1 + noise * rng.standard_normal(n))
    read: list[int] = []

    def measure(rows):
        read.extend(int(r) for r in rows)
        return fn(*pool[rows].T) * (1 + noise * np.random.default_rng(seed + 1).standard_normal(len(rows)))

    return {"a": X[:, 0], "b": X[:, 1]}, y, pool, measure, read


def _same_shape(law: str, truth: str) -> bool:
    """True when ``law`` is ``truth`` up to a scale and an offset (which the searches fit)."""
    grid = np.random.default_rng(9).uniform(1.0, 5.0, (200, 2))
    symbols = [sp.Symbol("a"), sp.Symbol("b")]
    u = sp.lambdify(symbols, sp.sympify(law), "numpy")(*grid.T)
    v = sp.lambdify(symbols, sp.sympify(truth), "numpy")(*grid.T)
    return bool(abs(np.corrcoef(u, v)[0, 1]) > 0.999999)


def test_first_pass_settles_a_law_the_enumeration_can_express_without_calling_the_search():
    X, y, pool, measure, read = _problem("a/(a + b)")
    ledger = _Ledger()
    result = main_search.discover(X, y, pool, measure, proposer=_Scripted(None), ledger=ledger, search_id="t1", domain="chemistry")
    assert result.action in ("confirmed", "unchallenged") and result.found_by == "first_pass"
    assert _same_shape(result.law, "a/(a + b)")
    assert result.first_pass["stopped_early"] and not result.search["ran"]
    assert result.adequacy["passed"]
    record = ledger.records[0]
    assert record["status"] == result.action and record["proposer_id"] == "main_search"
    assert record["metadata"]["resolved_by"] == "contrast" and record["metadata"]["domain"] == "chemistry"
    assert len(read) == len(set(read))  # every confirmation target was read once


def test_search_is_seeded_by_the_first_pass_and_its_law_is_confirmed_against_a_rival():
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)")  # a constant inside: outside the enumeration
    proposer = _Scripted(["a*exp(-0.37*b)", "a/b"])
    result = main_search.discover(X, y, pool, measure, proposer=proposer, always_search=True)
    assert proposer.calls and proposer.calls[0]["columns"] == ["a", "b", "__target__"] and len(proposer.calls[0]["guesses"]) == 1
    assert result.search == {"ran": True, "proposals": 2, "proposer_id": "scripted"}
    assert result.action in ("confirmed", "equivalent_class", "unchallenged")
    assert result.found_by == "search" and _same_shape(result.law, "a*exp(-0.37*b)")
    assert result.adequacy["passed"]


def test_a_wrong_law_that_wins_the_contest_is_still_refused_when_its_residuals_have_structure():
    """With the true law absent, confirmation alone names the least bad rival; the adequacy check refuses it."""
    X, y, pool, measure, _read = _problem("a*sin(3*b)", noise=0.005)
    result = main_search.discover(X, y, pool, measure, proposer=_Scripted(["a + b", "a*b"]), always_search=True)
    assert result.action == "widen_search" and result.law is None
    if result.adequacy:
        assert result.adequacy["passed"] is False and result.rejected_law is not None


def test_without_a_proposer_the_path_is_the_first_pass_alone():
    X, y, pool, measure, _read = _problem("a/b")
    result = main_search.discover(X, y, pool, measure)
    assert result.search == {"ran": False, "proposals": 0}
    assert result.found_by == "first_pass" and result.action in ("confirmed", "unchallenged")


def test_competition_runs_the_main_search_and_no_longer_runs_the_retired_engine(monkeypatch):
    from apedp_dyn.orchestration import competition

    rng = np.random.default_rng(0)
    X = {"a": rng.uniform(1, 5, 120), "b": rng.uniform(1, 5, 120)}
    Y = X["a"] / X["b"]
    monkeypatch.setitem(sys.modules, "pysr", None)  # as on a machine without PySR
    results = {r.engine: r for r in competition.run_competition(X, Y)}
    assert list(results) == list(competition.ENGINE_IDS) and "pysr" in results
    assert results["pysr"].status == competition.NOT_APPLICABLE and "PySR could not be loaded" in results["pysr"].reason
    assert results["rime_ad"].status == competition.NOT_APPLICABLE and "retired" in results["rime_ad"].reason
    assert "PREREG-SRBENCH" in competition.RETIRED_ENGINES["rime_ad"]


def test_among_laws_that_cannot_be_told_apart_the_simplest_is_reported():
    """A long search returns accurate approximations beside the law; on the domain they are equal."""
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.02)
    padded = "a*exp(-0.37*b)*(1 + 0.00001*sin(a))"  # the same predictions to five decimals, more operations
    result = main_search.discover(X, y, pool, measure, proposer=_Scripted([padded, "a*exp(-0.37*b)"]), always_search=True)
    assert result.action == "equivalent_class"
    assert "sin" not in result.law and _same_shape(result.law, "a*exp(-0.37*b)")
    assert result.adequacy["passed"]


def test_noise_free_data_confirms_an_exact_law_directly_and_refuses_a_close_approximation():
    X, y, pool, measure, read = _problem("a/(a + b)", noise=0.0)
    exact = main_search.discover(X, y, pool, measure)
    assert exact.action == "confirmed" and _same_shape(exact.law, "a/(a + b)")
    assert exact.adequacy["exact_fit"] and exact.contrast is None and exact.rows_read == len(set(read)) == 30
    # an exact first pass settles the matter: the search stage is not run, and a formula in unknown names is ignored
    settled = main_search.discover(X, y, pool, measure, proposer=_Scripted(None))
    assert settled.first_pass["settled"] and not settled.search["ran"] and settled.action == "confirmed"
    stray = main_search.discover(X, y, pool, measure, proposer=_Scripted(["a*zeta", "a/(a + b)"]), always_search=True)
    assert stray.action in ("confirmed", "equivalent_class") and "zeta" not in stray.law
    # the law has a constant the enumeration cannot write; the only candidates are close approximations
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.0)
    close = main_search.discover(X, y, pool, measure, proposer=_Scripted(["a*(-0.35 + 3.9/(b + 2.72))", "a/(b + 1.5)"]),
                                 always_search=True)
    assert close.action == "widen_search" and close.law is None


def test_adequacy_passes_a_true_law_and_refuses_one_a_smoother_beats():
    rng = np.random.default_rng(5)
    X = rng.uniform(1.0, 5.0, (400, 2))
    truth = X[:, 0] * np.sin(X[:, 1])
    y = truth + 0.05 * rng.standard_normal(400)
    good = main_search.adequacy(y - truth, X, y, k=8)
    assert good["passed"] and good["error_vs_smoother"] < 1.0
    flat = main_search.adequacy(y - y.mean(), X, y, k=8)  # a constant "law": the smoother predicts far better
    assert not flat["passed"] and flat["error_vs_smoother"] > 1.0


def test_constants_from_the_search_are_refitted_so_a_true_law_is_exact_on_noise_free_data():
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.0)
    names = ["a", "b"]
    dev_X = np.column_stack([X["a"], X["b"]])
    rough = sp.sympify("a*exp(-0.3702*b)")  # right to three digits, as a search might leave it
    refit = main_search.polish(rough, names, dev_X, y)
    assert float(next(iter(refit.atoms(sp.Float)))) == pytest.approx(-0.37, abs=1e-9)
    assert main_search.polish(sp.sympify("a/b"), names, dev_X, y) == sp.sympify("a/b")  # nothing to refit
    result = main_search.discover(X, y, pool, measure, proposer=_Scripted(["a*exp(-0.3702*b)", "a/(b + 1.5)"]), always_search=True)
    assert result.action == "confirmed" and result.adequacy["exact_fit"] and _same_shape(result.law, "a*exp(-0.37*b)")


def test_run_budget_arguments_are_recorded_as_declared_not_enforced():
    X, y, pool, measure, _read = _problem("a/(a + b)", noise=0.0)
    trace = SearchTrace(run_id="declared-budget-not-enforced")
    main_search.discover(
        X,
        y,
        pool,
        measure,
        trace=trace,
        run_budget_wall_seconds=5.0,
        dataset_id="synthetic-budget-test",
        split_id="dev-pool-v1",
        dataset_version="fixture-v1",
        source_revision="a" * 40,
    )
    assert trace.events[0]["run_budget_policy"] == "declared_unenforced"
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"
    assert audit["replayable"] is False
    assert any("does not enforce it" in warning for warning in audit["warnings"])


def test_opt_in_trace_preserves_search_result_and_records_candidate_lifecycle(tmp_path):
    """Tracing is observational: the selected result is unchanged."""
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.01)
    plain = main_search.discover(
        X, y, pool, measure, proposer=_Scripted(["a*exp(-0.37*b)", "a/b"]), always_search=True,
    )

    X2, y2, pool2, measure2, _read2 = _problem("a*exp(-0.37*b)", noise=0.01)
    path = tmp_path / "trace" / "search.jsonl"
    trace = SearchTrace(path, run_id="trace-parity")
    traced = main_search.discover(
        X2, y2, pool2, measure2, proposer=_Scripted(["a*exp(-0.37*b)", "a/b"]),
        always_search=True, trace=trace, dataset_id="synthetic-main-search", split_id="dev-confirmation-v1",
        dataset_version="fixture-v1", source_revision="a" * 40,
    )

    assert (traced.action, traced.law, traced.found_by, traced.rows_read) == (
        plain.action, plain.law, plain.found_by, plain.rows_read,
    )
    assert traced.candidates == plain.candidates
    assert traced.search == plain.search
    assert _read2 == _read  # tracing did not change confirmation row selection
    if plain.contrast is not None:
        assert traced.contrast is not None
        assert traced.contrast.verdict == plain.contrast.verdict
        assert traced.contrast.design_sha256 == plain.contrast.design_sha256
    events = trace.events
    names = [event["event"] for event in events]
    run_event = next(event for event in events if event["event"] == "run_started")
    assert run_event["input_names"] == ["a", "b"]
    assert run_event["first_pass_max_nodes"] == 6
    assert run_event["first_pass_grammar"]["max_complexity"] == 6
    assert {"*", "+", "-", "/"} == set(run_event["first_pass_grammar"]["binary_operators"])
    assert "sqrt" in run_event["first_pass_grammar"]["unary_operators"]
    assert run_event["proposer_type"] == "_Scripted"
    first_pass_receipts = [
        event for event in events
        if event["event"] == "candidate_received" and event.get("proposer_id") == "first_pass"
    ]
    assert len(first_pass_receipts) == 1
    assert first_pass_receipts[0]["candidate_id"] == "first_pass"
    for required in (
        "run_started",
        "first_pass_completed",
        "proposer_completed",
        "candidate_received",
        "candidate_selected_for_pool",
        "candidate_pool_finalized",
        "contrast_started",
        "contrast_completed",
        "search_completed",
    ):
        assert required in names
    assert names[-1] == "search_completed"
    assert path.exists()
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(events)
    assert len(run_event["development_data_sha256"]) == 64
    assert len(run_event["first_pass_grammar_sha256"]) == 64
    assert len(run_event["search_implementation_sha256"]) == 64
    assert len(run_event["proposer_implementation_sha256"]) == 64
    manifest = run_event["proposer_component_manifest"]
    assert manifest["schema"] == "apedp.search-proposer-components/v1"
    assert manifest["complete"] is True
    assert manifest["component_count"] == 1
    assert manifest["components"][0]["component_type"].endswith("._Scripted")
    assert run_event["confirmation_budget_rows"] == 30
    audit = audit_search_trace(events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["replayable"] is True
    assert audit["dataset_id"] == "synthetic-main-search"
    assert audit["split_id"] == "dev-confirmation-v1"
    assert audit["candidate_pool_size"] == len(traced.candidates)
    assert audit["candidate_outcomes_missing"] == []
    if traced.contrast is not None:
        assert audit["confirmation_designs"]["contrast"]["row_indices"]
        assert audit["confirmation_designs"]["contrast"]["design_sha256"] == traced.contrast.design_sha256
    forbidden = {"x", "y", "dev_x", "dev_y", "pool_x", "target_values", "targets", "measurements"}
    for event in events:
        assert forbidden.isdisjoint(event)


def test_trace_records_exact_confirmation_without_recording_measurement_values():
    X, y, pool, measure, _read = _problem("a/(a + b)", noise=0.0)
    trace = SearchTrace(run_id="exact-confirmation")
    result = main_search.discover(
        X, y, pool, measure, trace=trace,
        dataset_id="synthetic-main-search", split_id="exact-confirmation-v1",
        dataset_version="fixture-v1", source_revision="a" * 40,
    )

    assert result.action in ("confirmed", "equivalent_class")
    names = [event["event"] for event in trace.events]
    assert "exact_confirmation_started" in names
    assert "exact_confirmation_completed" in names
    started = next(event for event in trace.events if event["event"] == "exact_confirmation_started")
    assert len(started["row_indices"]) == started["rows_read"]
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["confirmation_designs"]["exact"]["row_indices"] == started["row_indices"]
    assert names[-1] == "search_completed"


def test_trace_metadata_keeps_representation_provenance_and_drops_unapproved_fields():
    metadata = {
        "search": "pairwise_coordinate_lift",
        "coordinate_type": "affine",
        "coordinate_pair": ["a", "b"],
        "coordinate_profile_score": 0.42,
        "target_view": "log",
        "target_values": [1.0, 2.0],
        "unreviewed_blob": {"anything": "not for trace"},
    }

    safe = main_search._safe_proposer_metadata(metadata)

    assert safe == {
        "search": "pairwise_coordinate_lift",
        "coordinate_type": "affine",
        "coordinate_pair": ["a", "b"],
        "coordinate_profile_score": 0.42,
        "target_view": "log",
    }
    assert "target_values" not in safe
    assert "unreviewed_blob" not in safe


def test_trace_captures_bounded_proposer_run_report_without_arbitrary_payloads():
    class DummyProposer:
        last_run: ClassVar[dict] = {
            "status": "no_candidates",
            "coordinates_retained": 1,
            "coordinates_searched": [{
                "pair": ["a", "b"],
                "weights": [0.7, -0.7],
                "coordinate_type": "affine",
                "profile_score": 0.4,
                "context": ["c"],
                "candidates": 0,
                "seconds": 0.03,
                "view_seconds": 0.01,
                "budget_exhausted": None,
                "raw_values": [1.0, 2.0],
            }],
            "failures": ["RuntimeError: test failure"],
            "function_vocabulary": ["sqrt", "exp"],
            "raw_targets": [1.0, 2.0],
        }

    safe = main_search._safe_proposer_report(DummyProposer())

    assert safe["status"] == "no_candidates"
    assert safe["coordinates_retained"] == 1
    assert safe["coordinates_searched"] == [{
        "pair": ["a", "b"],
        "weights": [0.7, -0.7],
        "coordinate_type": "affine",
        "profile_score": 0.4,
        "context": ["c"],
        "candidates": 0,
        "seconds": 0.03,
        "view_seconds": 0.01,
        "budget_exhausted": None,
    }]
    assert safe["failure_count"] == 1
    assert safe["failure_types"] == ["RuntimeError"]
    assert safe["function_vocabulary"] == ["sqrt", "exp"]
    assert "raw_targets" not in safe
    assert "raw_values" not in safe["coordinates_searched"][0]
    assert "failure_type" not in safe["coordinates_searched"][0]

def test_trace_records_proposer_exception_and_bounded_diagnostics():
    class FailingProposer(_Scripted):
        @property
        def last_run(self):
            return {"status": "failed", "failures": ["RuntimeError: private detail must not be copied"]}

        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
            raise RuntimeError("private detail must not be copied")

    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.01)
    trace = SearchTrace(run_id="proposer-failure")
    with pytest.raises(RuntimeError, match="private detail"):
        main_search.discover(
            X, y, pool, measure, proposer=FailingProposer(), always_search=True, trace=trace,
        )
    failure = next(event for event in trace.events if event["event"] == "proposer_failed")
    assert failure["error_type"] == "RuntimeError"
    assert failure["proposer_report"]["status"] == "failed"
    assert failure["proposer_report"]["failure_types"] == ["RuntimeError"]
    assert "private detail" not in repr(failure)
    audit = audit_search_trace(trace.events)
    assert audit["valid"] and not audit["complete"]


def test_trace_records_proposer_mapping_failure_as_terminal(monkeypatch):
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.01)
    trace = SearchTrace(run_id="mapping-failure")

    def fail_polish(*args, **kwargs):
        raise ValueError("private mapping detail")

    monkeypatch.setattr(main_search, "polish", fail_polish)
    with pytest.raises(ValueError, match="private mapping"):
        main_search.discover(
            X, y, pool, measure, proposer=_Scripted(["a*exp(-0.37*b)"]),
            always_search=True, trace=trace,
        )
    failure = next(event for event in trace.events if event["event"] == "candidate_mapping_failed")
    assert failure["proposer_id"] == "scripted"
    assert failure["source_candidate_id"] == "s0"
    assert failure["error_type"] == "ValueError"
    audit = audit_search_trace(trace.events)
    assert audit["candidate_proposals_with_terminal_event"] == 1
    assert audit["valid"] and not audit["complete"]



def test_first_pass_fit_failure_is_linked_to_candidate_and_stage(monkeypatch):
    X, y, pool, measure, _read = _problem("a*exp(-0.37*b)", noise=0.01)
    trace = SearchTrace(run_id="first-pass-fit-failure")

    def fail_fit(*args, **kwargs):
        raise ArithmeticError("private numerical failure")

    monkeypatch.setattr(main_search.cr, "fitted_candidate", fail_fit)
    with pytest.raises(ArithmeticError, match="private numerical failure"):
        main_search.discover(
            X, y, pool, measure, trace=trace,
            dataset_id="synthetic-main-search", split_id="fit-failure-v1",
            dataset_version="fixture-v1", source_revision="a" * 40,
        )

    failure = next(
        event for event in trace.events
        if event["event"] == "candidate_fit_failed"
    )
    assert failure["proposer_id"] == "first_pass"
    assert failure["source_candidate_id"] == "first_pass"
    assert failure["candidate_id"] == "first_pass"
    assert failure["error_type"] == "ArithmeticError"
    audit = audit_search_trace(trace.events)
    assert audit["valid"] is True
    assert audit["first_pass_candidate_terminal"] is True
    assert any(
        item["stage"] == "first_pass_fit" and item["status"] == "FAILED"
        for item in audit["stage_lifecycle"]
    )


def test_exact_refutation_and_contrast_keep_independent_measurement_phases(monkeypatch):
    from types import SimpleNamespace

    rng = np.random.default_rng(20261207)
    dev = rng.uniform(1.0, 5.0, (120, 2))
    dev_y = dev[:, 0]  # the mocked first-pass law a is exact on development data
    pool = rng.uniform(1.0, 5.0, (300, 2))
    exact_rows = np.sort(np.random.default_rng(13).choice(len(pool), size=30, replace=False))
    pool[:, 1] = 100.0
    pool[exact_rows, 1] = 0.1
    read_rows: list[int] = []
    calls: list[list[int]] = []

    def measure(rows):
        indices = [int(row) for row in rows]
        calls.append(indices)
        read_rows.extend(indices)
        return pool[indices, 0] / pool[indices, 1]

    def first_pass(_guided, _X, _y, _names, _max_nodes):
        return SimpleNamespace(
            best=main_search.es.Scored(
                expression="a", terms=("a",), complexity=1, n_params=2,
                rss=0.0, description_length=0.0, coef=(1.0, 0.0),
            ),
            evaluated=1, candidates=1, stopped_early=False,
        )

    monkeypatch.setattr(main_search, "search_confirmed", first_pass)
    trace = SearchTrace(run_id="independent-measurement-phases")
    result = main_search.discover(
        {"a": dev[:, 0], "b": dev[:, 1]}, dev_y, pool, measure,
        proposer=_Scripted(["a/b", "a/(b + 0.5)"]), always_search=True, budget=30, seed=13,
        trace=trace, dataset_id="synthetic-independent-phase-test", split_id="dev-pool-v1",
        dataset_version="fixture-v1", source_revision="a" * 40,
    )

    exact = next(event for event in trace.events if event["event"] == "exact_confirmation_started")
    contrast_batches = [
        event for event in trace.events if event["event"] == "contrast_measurement_batch"
    ]
    assert len(calls) == 2
    assert len(exact["row_indices"]) == 30
    assert contrast_batches
    assert exact["row_indices"] == [int(row) for row in exact_rows]
    assert set(calls[0]) == set(exact["row_indices"])
    assert set(calls[1]) == set(contrast_batches[0]["row_indices"])
    assert set(contrast_batches[0]["row_indices"]) == set(exact["row_indices"])
    assert set(contrast_batches[0]["newly_measured_row_indices"]) == set(exact["row_indices"])
    assert len(read_rows) == result.rows_read == 60
    assert len(set(read_rows)) == 30
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"
    assert audit["unique_measurement_row_count"] == 30
    assert audit["unique_measurement_row_indices"] == exact["row_indices"]


def test_trace_write_failure_cannot_change_search_or_confirmation(monkeypatch):
    class FailingTrace(SearchTrace):
        def emit(self, event, **fields):
            if event == "first_pass_completed":
                raise OSError("trace sink unavailable")
            return super().emit(event, **fields)

    X, y, pool, measure, plain_reads = _problem("a*exp(-0.37*b)", noise=0.01, seed=31)
    plain = main_search.discover(
        X, y, pool, measure,
        proposer=_Scripted(["a*exp(-0.37*b)", "a/b"]),
        always_search=True, seed=11,
    )

    X2, y2, pool2, measure2, traced_reads = _problem("a*exp(-0.37*b)", noise=0.01, seed=31)
    trace = FailingTrace(run_id="trace-failure")
    traced = main_search.discover(
        X2, y2, pool2, measure2,
        proposer=_Scripted(["a*exp(-0.37*b)", "a/b"]),
        always_search=True, seed=11, trace=trace,
    )

    assert trace.recording_error == "OSError: trace recording disabled"
    assert (traced.action, traced.law, traced.found_by, traced.rows_read) == (
        plain.action, plain.law, plain.found_by, plain.rows_read,
    )
    assert traced.candidates == plain.candidates
    assert traced.search == plain.search
    assert traced_reads == plain_reads
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_INCOMPLETE"

def test_trace_audits_exact_confirmation_measurement_exception(monkeypatch):
    X, y, pool, _measure, _read = _problem("a/(a + b)", noise=0.0)
    trace = SearchTrace(run_id="exact-measurement-failure")

    def fail_measure(_rows):
        raise RuntimeError("private instrument failure")

    with pytest.raises(RuntimeError, match="private instrument failure"):
        main_search.discover(
            X, y, pool, fail_measure, trace=trace,
            dataset_id="synthetic-main-search", split_id="exact-measurement-failure-v1",
            dataset_version="fixture-v1", source_revision="a" * 40,
        )

    audit = audit_search_trace(trace.events)
    assert audit["valid"] is True
    assert audit["complete"] is False
    assert audit["confirmation_stage_failures"] == [{
        "stage": "exact_confirmation_measure",
        "error_type": "RuntimeError",
        "sequence": next(
            event["sequence"] for event in trace.events
            if event["event"] == "stage_failed"
        ),
    }]
    assert "private instrument failure" not in repr(trace.events)


def test_trace_audits_experiment_ledger_exception_as_a_failed_stage():
    X, y, pool, measure, _read = _problem("a/(a + b)", noise=0.0)
    trace = SearchTrace(run_id="ledger-stage-failure")

    class FailingLedger:
        def record_trial(self, **_kwargs):
            raise OSError("private ledger failure")

    with pytest.raises(OSError, match="private ledger failure"):
        main_search.discover(
            X, y, pool, measure, trace=trace, ledger=FailingLedger(),
            dataset_id="synthetic-main-search", split_id="ledger-failure-v1",
            dataset_version="fixture-v1", source_revision="a" * 40,
        )

    audit = audit_search_trace(trace.events)
    assert audit["valid"] is True
    assert audit["complete"] is False
    ledger_stage = next(item for item in audit["stage_lifecycle"]
                        if item["stage"] == "experiment_ledger")
    assert ledger_stage["status"] == "FAILED"
    assert ledger_stage["error_type"] == "OSError"
    assert "private ledger failure" not in repr(trace.events)

def test_trace_preserves_separate_exact_and_contrast_measurement_phase_semantics():
    def run(traced: bool):
        X, y, pool, base_measure, _read = _problem("a/(a + b)", noise=0.0)
        batches = []

        def phase_sensitive_measure(rows):
            indices = np.asarray(rows, dtype=int).reshape(-1)
            batches.append(indices.tolist())
            targets = np.asarray(base_measure(indices), dtype=float)
            # Simulate one exact-confirmation batch that disagrees with a later
            # independent contrast-phase reading of overlapping pool rows.
            return targets + 0.1 if len(batches) == 1 else targets

        trace = SearchTrace(run_id="phase-semantics") if traced else None
        result = main_search.discover(
            X, y, pool, phase_sensitive_measure,
            proposer=_Scripted(["a + b"]), always_search=True, noise="absolute",
            trace=trace,
            dataset_id="synthetic-main-search" if traced else None,
            split_id="phase-semantics-v1" if traced else None,
            dataset_version="fixture-v1" if traced else None,
            source_revision="a" * 40 if traced else None,
        )
        return result, batches, trace

    plain, plain_batches, _ = run(False)
    traced, traced_batches, trace = run(True)

    assert len(plain_batches) == len(traced_batches) == 2
    assert plain_batches == traced_batches
    assert set(plain_batches[0]) == set(plain_batches[1])
    assert plain.rows_read == traced.rows_read == sum(map(len, plain_batches))
    assert (plain.action, plain.law, plain.found_by, plain.rows_read) == (
        traced.action, traced.law, traced.found_by, traced.rows_read,
    )
    audit = audit_search_trace(trace.events)
    assert audit["status"] == "VALID_COMPLETE"



def test_proposer_manifest_fingerprints_nested_wrappers_and_member_factories():
    portfolio = PortfolioProposer(
        [HardExit(functools.partial(_Scripted, formulas=["a + b"]))],
        parallel=False,
    )
    proposer = FitGuardProposer(portfolio)
    first = main_search._proposer_component_manifest(proposer)
    second = main_search._proposer_component_manifest(proposer)

    assert first is not None and second is not None
    assert first == second
    assert first["complete"] is True
    component_types = {
        item["component_type"].rsplit(".", 1)[-1]
        for item in first["components"]
        if "component_type" in item
    }
    assert {"FitGuardProposer", "PortfolioProposer", "HardExit", "_Scripted"} <= component_types
    assert len(main_search._proposer_manifest_sha256(first)) == 64
    portfolio_component = next(
        item for item in first["components"]
        if item.get("component_type", "").endswith(".PortfolioProposer")
    )
    assert portfolio_component["configuration"]["max_proposals"] == 10
    scripted_factory = next(
        item for item in first["components"]
        if item.get("component_type", "").endswith("._Scripted")
    )
    assert scripted_factory["configuration"]["partial_positional_argument_count"] == 0



def test_proposer_manifest_fingerprints_callable_regressor_factories():
    proposer = PySRProposer(
        budget_seconds=7.0,
        max_proposals=3,
        regressor_factory=_factory([("x0", 1, 0.1, 1.0)], []),
    )
    manifest = main_search._proposer_component_manifest(proposer)

    assert manifest is not None
    assert manifest["complete"] is False
    factory_component = next(
        item for item in manifest["components"]
        if item.get("path") == "root._factory"
        and item.get("component_type", "").endswith(".build")
    )
    captures = factory_component["configuration"]["callable_captures"]
    assert {item["name"] for item in captures} == {"equations", "made"}
    assert all(item["captured"] is False for item in captures)


def test_callable_manifest_captures_immutable_factory_configuration():
    vocabulary = ("sin", "cos")

    def factory():
        return vocabulary

    captures, complete = main_search._callable_capture_manifest(factory)
    assert complete is True
    assert captures == [{
        "name": "vocabulary",
        "value": ["sin", "cos"],
        "captured": True,
    }]



def test_composite_proposer_runtime_report_preserves_member_budget_and_vocabulary():
    class BudgetScripted(_Scripted):
        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
            proposals = super().fit_and_propose(
                train_data, target_col=target_col, guesses=guesses, **kwargs
            )
            self.last_run = {
                "seconds": 2.5,
                "budget_exhausted": True,
                "function_vocabulary": ["cos", "sin"],
            }
            return proposals

    member = BudgetScripted(["a + b"])
    composite = CompositeProposer([member])
    frame = pd.DataFrame({
        "a": [1.0, 2.0, 3.0],
        "b": [2.0, 3.0, 4.0],
        "target": [3.0, 5.0, 7.0],
    })
    proposals = composite.fit_and_propose(frame, target_col="target")
    report = main_search._safe_proposer_report(composite)

    assert len(proposals) == 1
    assert report["member_proposal_counts"] == [1]
    member_report = report["member_runs"][0]
    assert member_report["proposer_id"] == "scripted"
    assert member_report["proposal_count"] == 1
    assert member_report["run"]["budget_exhausted"] is True
    assert member_report["run"]["seconds"] == 2.5
    assert member_report["run"]["function_vocabulary"] == ["cos", "sin"]



def test_composite_proposer_does_not_reuse_stale_member_report_after_failure():
    class FailingAfterPriorRun(ProposerBase):
        def __init__(self):
            self.last_run = {"budget_exhausted": False, "seconds": 1.0}

        @property
        def proposer_id(self) -> str:
            return "failing_after_prior_run"

        def fit_and_propose(self, train_data, target_col=None, guesses=None, **kwargs):
            raise RuntimeError("controlled member failure")

    composite = CompositeProposer([FailingAfterPriorRun()])
    frame = pd.DataFrame({"a": [1.0, 2.0], "target": [1.0, 2.0]})
    assert composite.fit_and_propose(frame, target_col="target") == ()
    report = main_search._safe_proposer_report(composite)
    member = report["member_runs"][0]

    assert member["failure_type"] == "RuntimeError"
    assert member["proposal_count"] == 0
    assert "run" not in member



def test_proposer_manifest_includes_operator_vocabulary_of_remembered_laws():
    memory = Memory()
    memory.learn("tanh(x0) + exp(x0)")
    proposer = StructureMemoryProposer(memory)
    manifest = main_search._proposer_component_manifest(proposer)

    assert manifest is not None
    assert manifest["complete"] is True
    component = next(
        item for item in manifest["components"]
        if item.get("component_type", "").endswith(".StructureMemoryProposer")
    )
    vocabulary = component["configuration"]["remembered_operator_vocabulary"]
    assert {"tanh", "exp", "+"} <= set(vocabulary)
    assert len(component["configuration"]["remembered_memory_sha256"]) == 64
    assert "tanh(x0)" not in repr(component["configuration"])

    memory.learn("sin(x1)")
    expanded = main_search._proposer_component_manifest(proposer)
    expanded_component = next(
        item for item in expanded["components"]
        if item.get("component_type", "").endswith(".StructureMemoryProposer")
    )
    assert (
        expanded_component["configuration"]["remembered_memory_sha256"]
        != component["configuration"]["remembered_memory_sha256"]
    )
