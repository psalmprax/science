# Traced copy, kept beside a pinned original (decision D-51, owner's decision of 14 December 2026).
# `apedp_dyn/discovery_l2/main_search.py` is held byte for byte by the recorded plans that measured it. This copy carries the
# SearchTrace hooks and the changes that came with them in pull request 87 (as squashed in 5ad5bb2). Experimental
# scripts and tests import it; nothing in force calls it.
"""The main search path: a cheap exhaustive first pass, then PySR, then contrast confirmation.

Status: experimental

Order of work, chosen from the benchmark results (PREREG-SRBENCH-BASELINE,
-EXTERNAL and PREREG-MMLM-L, 2026-11):

1. **First pass.** The exhaustive search in the order of a prior, with the
   confirmed early stop (``confirmed_stop.search_confirmed``). Seconds, and it
   returns laws the enumeration can express.
2. **PySR.** Run when the first pass did not settle the matter (or always, with
   ``always_search=True``), seeded with the first pass's best expression. Any
   ``ProposerBase`` can stand in; ``None`` means the first pass alone. The
   numeric constants inside each returned expression are refitted on the
   development rows (``polish``).
3. **Confirmation.** Exact-fit confirmation and contrast confirmation are
   independent measurement phases. Each phase reads each selected pool row at
   most once within its own design; a row independently selected by both phases
   is measured once in each. Contrast rows are chosen where candidates disagree,
   and the survivor has to match its own development error. The outcome is one
   of ``confirmed``, ``equivalent_class``, ``unchallenged`` or ``widen_search``.
   When several candidates cannot be told apart on the domain, the simplest of
   them is the one reported: a search run for minutes returns accurate
   approximations beside the law, and on the rows available they are equal.
4. **Adequacy.** Confirmation is relative to the candidates it was given: with
   the true law missing it named a wrong one alone in 19 of 80 runs of
   PREREG-CONTRAST-2026-11. So the survivor also has to leave no structure in
   its development residuals (the residual check of the guided search). If it
   does, the outcome is ``widen_search`` and the law is reported as rejected,
   not as found. The residual check alone has little power on clustered rows
   (a law with test R^2 0.95 passed it on a Strogatz trajectory set), so the
   survivor must also predict the development targets at least as well as a
   model-free smoother does (each target from its nearest neighbours' targets).
   A true law's error is the noise; the smoother's is the noise plus its own
   bias, so a true law is not refused by this, and a law that a smoother beats
   is missing something. These checks only ever turn a confirmation into a
   refusal, and the first pass settles the search only if its law passes them.

Data without noise is handled before step 3. A candidate whose development
residual is below ``NUMERIC_FLOOR`` (relative) fits to numerical precision;
contrast confirmation has no noise level to work with there. Such candidates
are checked directly on ``budget`` pool rows, and those that stay exact are
confirmed (the simplest is reported). An approximation that is merely close is
not exact, and on noise-free data its residuals have structure, so step 4
refuses it.

The searches see the development rows only. Targets of the pool are read only by
the confirmation step. This path does not call the template search or the
referee's sole-survivor rule, which promoted a wrong law in 62.7 % of its
promotions on SRBench (audit M-10).

What this path has not been measured on is recorded in the audit (M-11): the
three stages were each tested separately; the path as a whole has no
preregistered result yet.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import platform
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sympy as sp
from scipy.optimize import least_squares

from apedp_dyn.discovery_l2 import contrast_resolution as cr
from apedp_dyn.discovery_l2 import exhaustive_search as es
from apedp_dyn.discovery_l2 import traced_contrast_confirmation as cc
from apedp_dyn.discovery_l2.confirmed_stop import search_confirmed
from apedp_dyn.discovery_l2.guided_search import GuidedSearch, neighbours, residual_structure
from apedp_dyn.discovery_l2.search_trace import SearchTrace, audit_search_trace
from apedp_dyn.grammar.proposer_interface import ProposerBase

PROPOSER_ID = "main_search"
ADEQUACY_ROWS = 1500  # the residual check compares every pair of rows; larger samples are subsampled
NUMERIC_FLOOR = 1e-6  # relative residual below which a fit is exact to numerical precision


def adequacy(resid: np.ndarray, X: np.ndarray, y: np.ndarray, k: int, seed: int = 0) -> dict[str, Any]:
    """Whether residuals show no structure and the fit is at least as good as a nearest-neighbour smoother."""
    rows = (np.arange(len(y)) if len(y) <= ADEQUACY_ROWS
            else np.sort(np.random.default_rng(seed).choice(len(y), ADEQUACY_ROWS, replace=False)))
    nn = neighbours(X[rows], min(k, len(rows) - 1))
    structure = residual_structure(resid[rows], nn)
    smoother = y[rows] - y[rows][nn].mean(axis=1)
    ratio = float(np.sqrt(np.mean(resid[rows] ** 2)) / max(float(np.sqrt(np.mean(smoother ** 2))), 1e-300))
    return {"residual_structure": structure, "error_vs_smoother": ratio, "passed": bool(structure <= 0.0 and ratio <= 1.0)}


def polish(expr: sp.Expr, names: list[str], X: np.ndarray, y: np.ndarray, max_constants: int = 12) -> sp.Expr:
    """Refit the numeric constants inside a searched expression on the development rows.

    A search stops refining constants at its own tolerance. On noise-free data a
    true law with a constant right to five digits then looks like an
    approximation, and would be refused. Returns the expression unchanged when
    there is nothing to refit, too much to refit, or the refit is not better.
    """
    floats = sorted(expr.atoms(sp.Float), key=str)
    if not floats or len(floats) > max_constants:
        return expr
    params = [sp.Symbol(f"_c{i}") for i in range(len(floats))]
    fn = sp.lambdify([*(sp.Symbol(n) for n in names), *params], expr.xreplace(dict(zip(floats, params, strict=True))), "numpy")
    scale = float(np.sqrt(np.mean(y ** 2))) or 1.0

    def resid(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            r = np.asarray(fn(*X.T, *theta), dtype=float) * np.ones(len(y)) - y
        out: np.ndarray = np.where(np.isfinite(r), r, 1e6 * scale)
        return out

    start = np.array([float(v) for v in floats])
    try:
        fit = least_squares(resid, start, max_nfev=200)
    except (ValueError, TypeError, FloatingPointError):
        return expr
    if not np.all(np.isfinite(fit.x)) or float(np.sum(fit.fun ** 2)) >= float(np.sum(resid(start) ** 2)):
        return expr
    return expr.xreplace({old: sp.Float(float(new)) for old, new in zip(floats, fit.x, strict=True)})


def _relative(resid: np.ndarray, y: np.ndarray) -> float:
    scale = float(np.sqrt(np.mean(np.asarray(y, dtype=float) ** 2)))
    return float(np.sqrt(np.mean(np.asarray(resid, dtype=float) ** 2))) / max(scale, 1e-300)


def size_prior(node: es.Node) -> float:
    """Shorter expressions first: the order used when no learned prior is supplied."""
    return float(1 if node[0] == "x" else 1 + sum(size_prior(child) for child in node[1:]))


@dataclass
class MainSearchResult:
    action: str                      # confirmed | equivalent_class | unchallenged | widen_search
    law: str | None
    found_by: str | None             # first_pass | search
    candidates: list[dict[str, str]] = field(default_factory=list)
    first_pass: dict[str, Any] = field(default_factory=dict)
    search: dict[str, Any] = field(default_factory=dict)
    contrast: cc.ContrastResult | None = None
    adequacy: dict[str, Any] = field(default_factory=dict)
    rejected_law: str | None = None
    rows_read: int = 0


def _emit_trace(trace: SearchTrace | None, event: str, **fields: Any) -> None:
    """Best-effort metadata emission that can never abort the scientific search."""
    if trace is None or trace.recording_error is not None:
        return
    try:
        trace.emit(event, **fields)
    except Exception as exc:  # noqa: BLE001 - tracing must never abort scientific discovery
        # A failed recorder produces an incomplete trace, never a changed search
        # result or a partially altered confirmation design.
        trace.recording_error = f"{type(exc).__name__}: trace recording disabled"


_TRACE_PROPOSER_METADATA = {
    "search",
    "coordinate",
    "coordinate_type",
    "coordinate_pair",
    "coordinate_weights",
    "coordinate_profile_score",
    "context_variables",
    "target_view",
    "function_vocabulary",
    "development_table_error",
    "description_bits",
}


def _safe_proposer_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only scalar/list provenance fields useful for representation diagnosis."""
    safe: dict[str, Any] = {}
    for key in sorted(_TRACE_PROPOSER_METADATA):
        if key not in metadata:
            continue
        value = metadata[key]
        item = getattr(value, "item", None)
        if callable(item):
            try:
                value = item()
            except (TypeError, ValueError):
                continue
        if isinstance(value, (str, bool, int, float)) or value is None:
            safe[key] = value
        elif isinstance(value, (list, tuple)):
            values = []
            valid = True
            for element in value:
                element_item = getattr(element, "item", None)
                if callable(element_item):
                    try:
                        element = element_item()
                    except (TypeError, ValueError):
                        valid = False
                        break
                if not isinstance(element, (str, bool, int, float)) and element is not None:
                    valid = False
                    break
                values.append(element)
            if valid:
                safe[key] = values
    return safe



def _source_sha256(*objects: Any) -> str:
    """Hash the source of the implementation components that determine a search."""
    digest = hashlib.sha256()
    for obj in objects:
        try:
            source = inspect.getsource(obj)
        except (OSError, TypeError):
            source = f"unavailable:{getattr(obj, '__module__', '')}:{getattr(obj, '__qualname__', type(obj).__name__)}"
        digest.update(source.encode("utf-8"))
        digest.update(b"\\0")
    return digest.hexdigest()


def _development_data_sha256(names: list[str], X: np.ndarray, y: np.ndarray) -> str:
    """Fingerprint development rows without persisting any input or target values."""
    digest = hashlib.sha256()
    for name in names:
        encoded = name.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    for values in (X, y):
        canonical = np.asarray(values, dtype="<f8", order="C")
        digest.update(repr(canonical.shape).encode("ascii"))
        digest.update(b"\\0")
        digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()




def _confirmation_pool_sha256(names: list[str], pool_X: np.ndarray) -> str:
    """Fingerprint the confirmation input pool without recording its observations."""
    digest = hashlib.sha256()
    for name in names:
        encoded = name.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
    canonical = np.asarray(pool_X, dtype="<f8", order="C")
    digest.update(repr(canonical.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()

_PROPOSER_COMPONENT_CONFIGURATION_FIELDS = {
    "_budget": "wall_budget_seconds",
    "budget_seconds": "wall_budget_seconds",
    "binary": "binary_operators",
    "unary": "unary_operators",
    "_max_proposals": "max_proposals",
    "max_proposals": "max_proposals",
    "_max_coordinates": "max_coordinates",
    "_max_context_variables": "max_context_variables",
    "_max_seconds": "cpu_budget_seconds",
    "_seed": "seed",
    "seed": "seed",
    "_functions": "function_vocabulary",
    "_binary": "binary_operators",
    "_unary": "unary_operators",
    "_max": "max_proposals",
    "_parallel": "parallel",
    "_timeout": "timeout_seconds",
    "_beam": "beam_width",
    "_max_motifs": "max_motifs",
    "_seconds": "cpu_budget_seconds",
    "_depths": "depths_by_variable_count",
    "_target_col": "target_column",
    "_strategy_archetype": "strategy_archetype",
    "_units": "input_units",
    "_target_units": "target_units",
    "_formulas": "fixed_formulas",
    "formulas": "fixed_formulas",
    "_degree": "polynomial_degree",
    "_max_features": "max_features",
    "_own_first_pass": "own_first_pass",
    "_fail": "configured_failure",
}


def _safe_manifest_value(value: Any, depth: int = 0) -> Any:
    """Return small JSON-safe configuration values without serializing learned data."""
    if depth > 3:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, sp.Number):
        return str(value)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            scalar = item()
        except (TypeError, ValueError):
            scalar = value
        if scalar is not value:
            return _safe_manifest_value(scalar, depth + 1)
    if isinstance(value, (list, tuple)) and len(value) <= 64:
        result = []
        for element in value:
            safe_element = _safe_manifest_value(element, depth + 1)
            if safe_element is None and element is not None:
                return None
            result.append(safe_element)
        return result
    if isinstance(value, Mapping) and len(value) <= 64:
        output: dict[str, Any] = {}
        for key, element in value.items():
            if not isinstance(key, (str, int)):
                return None
            safe_element = _safe_manifest_value(element, depth + 1)
            if safe_element is None and element is not None:
                return None
            output[str(key)] = safe_element
        return dict(sorted(output.items()))
    return None


def _candidate_archive_fingerprint(value: Any) -> dict[str, Any] | None:
    """Fingerprint a bounded immutable candidate archive without copying its formulas into the manifest."""
    if not isinstance(value, (list, tuple)) or len(value) > 10000:
        return None
    safe_archive: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            return None
        safe_item = _safe_manifest_value(item)
        if not isinstance(safe_item, Mapping):
            return None
        safe_archive.append(dict(safe_item))
    try:
        payload = json.dumps(
            safe_archive, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError):
        return None
    return {
        "candidate_archive_count": len(safe_archive),
        "candidate_archive_sha256": hashlib.sha256(payload).hexdigest(),
    }


def _immutable_manifest_value(value: Any, depth: int = 0) -> Any:
    """Serialize only immutable closure/default values; mutable captures are not replay-safe."""
    if depth > 3:
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, sp.Number):
        return str(value)
    if isinstance(value, tuple) and len(value) <= 64:
        result = []
        for element in value:
            safe_element = _immutable_manifest_value(element, depth + 1)
            if safe_element is None and element is not None:
                return None
            result.append(safe_element)
        return result
    return None


def _callable_capture_manifest(function: Any) -> tuple[list[dict[str, Any]], bool]:
    """Describe a function's closure and defaults without copying mutable state."""
    captures: list[dict[str, Any]] = []
    complete = True
    if inspect.ismethod(function) and getattr(function, "__self__", None) is not None:
        bound = function.__self__
        if not inspect.isclass(bound):
            captures.append({
                "name": "__self__",
                "value_type": f"{type(bound).__module__}.{type(bound).__qualname__}",
                "captured": False,
            })
            complete = False
    closure = getattr(function, "__closure__", None) or ()
    code = getattr(function, "__code__", None)
    names = getattr(code, "co_freevars", ())
    for name, cell in zip(names, closure, strict=True):
        try:
            value = cell.cell_contents
        except ValueError:
            captures.append({"name": name, "value_type": "empty_cell", "captured": False})
            complete = False
            continue
        safe_value = _immutable_manifest_value(value)
        if safe_value is None and value is not None:
            captures.append({
                "name": name,
                "value_type": f"{type(value).__module__}.{type(value).__qualname__}",
                "captured": False,
            })
            complete = False
        else:
            captures.append({"name": name, "value": safe_value, "captured": True})
    defaults = getattr(function, "__defaults__", None)
    if defaults:
        safe_defaults = _immutable_manifest_value(tuple(defaults))
        if safe_defaults is None:
            captures.append({"name": "__defaults__", "captured": False})
            complete = False
        else:
            captures.append({"name": "__defaults__", "value": safe_defaults, "captured": True})
    kwdefaults = getattr(function, "__kwdefaults__", None)
    if kwdefaults:
        safe_kwdefaults = _immutable_manifest_value(kwdefaults)
        if safe_kwdefaults is None:
            captures.append({"name": "__kwdefaults__", "captured": False})
            complete = False
        else:
            captures.append({"name": "__kwdefaults__", "value": safe_kwdefaults, "captured": True})
    return captures, complete


def _proposer_component_manifest(
    proposer: ProposerBase | None,
    *,
    max_components: int = 64,
    max_depth: int = 8,
) -> dict[str, Any] | None:
    """Fingerprint known proposer wrappers and their nested search engines.

    Traversal is intentionally allowlisted: it follows only the repository's
    composition attributes and never walks arbitrary object state or learned
    candidate/memory contents. An unknown, truncated or source-unavailable
    component marks the manifest incomplete.
    """
    if proposer is None:
        return None

    visited: dict[int, str] = {}
    components: list[dict[str, Any]] = []
    complete = True

    def visit(component: Any, path: str, depth: int) -> None:
        nonlocal complete
        if component is None:
            return
        if len(components) >= max_components or depth > max_depth:
            complete = False
            return
        identity = id(component)
        if identity in visited:
            components.append({"path": path, "alias_of": visited[identity]})
            return
        visited[identity] = path

        is_partial = isinstance(component, functools.partial)
        is_function = inspect.isfunction(component) or inspect.ismethod(component)
        target = (
            component.func if is_partial
            else component if is_function
            else type(component)
        )
        target_name = (
            f"{getattr(target, '__module__', '')}.{getattr(target, '__qualname__', type(target).__name__)}"
        )
        module = inspect.getmodule(target) or inspect.getmodule(type(component))
        source_objects: list[Any] = []
        if module is not None:
            source_objects.append(module)
        source_objects.append(target)
        method_owner = target if inspect.isclass(target) or inspect.isfunction(target) or inspect.ismethod(target) else type(component)
        fit_method = getattr(method_owner, "fit_and_propose", None)
        call_method = None
        if not inspect.isfunction(method_owner) and not inspect.ismethod(method_owner):
            try:
                call_method = method_owner.__call__
            except AttributeError:
                pass
        if callable(fit_method):
            source_objects.append(fit_method)
        elif callable(call_method) and getattr(call_method, "__module__", "") != "builtins":
            source_objects.append(call_method)

        source_available = True
        for source_object in source_objects:
            try:
                inspect.getsource(source_object)
            except (OSError, TypeError):
                source_available = False
                break
        implementation_sha256 = (
            _source_sha256(*source_objects) if source_available else None
        )
        if implementation_sha256 is None:
            complete = False

        raw_configuration: dict[str, Any] = {}
        callable_target = component.func if is_partial else component
        if inspect.isfunction(callable_target) or inspect.ismethod(callable_target):
            captures, captures_complete = _callable_capture_manifest(callable_target)
            if captures:
                raw_configuration["callable_captures"] = captures
            if not captures_complete:
                complete = False
        if is_partial:
            keywords = component.keywords or {}
            for key, output_name in _PROPOSER_COMPONENT_CONFIGURATION_FIELDS.items():
                if key in keywords:
                    value = (
                        bool(keywords[key]) if key == "_fail"
                        else _safe_manifest_value(keywords[key])
                    )
                    if value is not None or keywords[key] is None:
                        raw_configuration[output_name] = value
                    else:
                        complete = False
            if set(keywords) - set(_PROPOSER_COMPONENT_CONFIGURATION_FIELDS):
                complete = False
            raw_configuration["partial_positional_argument_count"] = len(component.args)
            if component.args:
                complete = False
        else:
            try:
                state = vars(component)
            except TypeError:
                state = {}
            for attribute, output_name in _PROPOSER_COMPONENT_CONFIGURATION_FIELDS.items():
                if attribute in state:
                    value = (
                        bool(state[attribute]) if attribute == "_fail"
                        else _safe_manifest_value(state[attribute])
                    )
                    if value is not None or state[attribute] is None:
                        raw_configuration[output_name] = value
                    else:
                        complete = False
            if "_candidates" in state:
                archive_fingerprint = _candidate_archive_fingerprint(state["_candidates"])
                if archive_fingerprint is None:
                    complete = False
                else:
                    raw_configuration.update(archive_fingerprint)

            remembered = state.get("_memory")
            if remembered is not None:
                try:
                    memory_state = vars(remembered)
                except TypeError:
                    memory_state = {}
                for source_name, output_name in (
                    ("laws", "remembered_laws"),
                    ("motifs", "remembered_motifs"),
                    ("skeletons", "remembered_skeletons"),
                ):
                    value = memory_state.get(source_name)
                    if isinstance(value, (dict, list, tuple)):
                        raw_configuration[output_name] = len(value)
                    elif isinstance(value, int) and not isinstance(value, bool):
                        raw_configuration[output_name] = value

                laws_count = memory_state.get("laws")
                motifs_state = memory_state.get("motifs")
                skeletons_state = memory_state.get("skeletons")
                if (
                    not isinstance(laws_count, int) or isinstance(laws_count, bool) or laws_count < 0
                    or not isinstance(motifs_state, Mapping)
                    or not isinstance(skeletons_state, Mapping)
                    or len(motifs_state) > 10000 or len(skeletons_state) > 10000
                    or any(
                        not isinstance(key, str)
                        or isinstance(value, bool) or not isinstance(value, int) or value < 0
                        for mapping in (motifs_state, skeletons_state)
                        for key, value in mapping.items()
                    )
                ):
                    complete = False
                else:
                    memory_snapshot = {
                        "laws": laws_count,
                        "motifs": dict(sorted(motifs_state.items())),
                        "skeletons": dict(sorted(skeletons_state.items())),
                    }
                    memory_bytes = json.dumps(
                        memory_snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False
                    ).encode("utf-8")
                    raw_configuration["remembered_memory_sha256"] = hashlib.sha256(
                        memory_bytes
                    ).hexdigest()

                # Memory contributes generator reachability: capture only the
                # operator vocabulary of stored motifs/law skeletons, never
                # the formulas themselves.
                remembered_operators: set[str] = set()
                memory_inventory_complete = True
                for source_name in ("motifs", "skeletons"):
                    values = memory_state.get(source_name)
                    if not isinstance(values, Mapping) or len(values) > 10000:
                        memory_inventory_complete = False
                        continue
                    for expression_text in values:
                        try:
                            expression = sp.sympify(str(expression_text))
                        except (sp.SympifyError, TypeError, SyntaxError, ValueError):
                            memory_inventory_complete = False
                            continue
                        for node in sp.preorder_traversal(expression):
                            if node.func is sp.Add:
                                remembered_operators.add("+")
                            elif node.func is sp.Mul:
                                remembered_operators.add("*")
                            elif node.func is sp.Pow:
                                remembered_operators.add("**")
                            elif isinstance(node, sp.Function):
                                remembered_operators.add(str(node.func.__name__))
                raw_configuration["remembered_operator_vocabulary"] = sorted(
                    remembered_operators
                )
                if not memory_inventory_complete:
                    complete = False

            known_state_fields = set(_PROPOSER_COMPONENT_CONFIGURATION_FIELDS) | {
                "_inner", "_members", "_factory", "_searches", "_generator",
                "_memory", "_candidates", "last_run", "_last_run", "failures", "_failures",
                "dropped", "calls", "killed_processes",
            }
            for attribute in state:
                if attribute not in known_state_fields:
                    # An unrecorded field may change how this search behaves.
                    # Mark it incomplete instead of silently omitting its configuration.
                    complete = False

        descriptor: dict[str, Any] = {
            "path": path,
            "component_type": target_name,
            "implementation_sha256": implementation_sha256,
            "configuration": dict(sorted(raw_configuration.items())),
        }
        components.append(descriptor)

        if is_partial:
            return

        child_attributes = (
            ("_members",),
            ("_inner",),
            ("_factory",),
            ("_searches",),
            ("_generator",),
        )
        if "_members" in locals().get("state", {}):
            members = state["_members"]
            if not isinstance(members, (list, tuple)) or len(members) > 32:
                complete = False
            else:
                for index, member in enumerate(members):
                    visit(member, f"{path}._members[{index}]", depth + 1)
            return
        for (attribute,) in child_attributes[1:]:
            if attribute in state:
                visit(state[attribute], f"{path}.{attribute}", depth + 1)

    visit(proposer, "root", 0)
    return {
        "schema": "apedp.search-proposer-components/v1",
        "complete": complete,
        "component_count": sum("component_type" in item for item in components),
        "components": components,
    }


def _proposer_manifest_sha256(manifest: Mapping[str, Any] | None) -> str | None:
    if manifest is None:
        return None
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _safe_proposer_configuration(proposer: ProposerBase | None) -> dict[str, Any]:
    """Record bounded configuration values from known proposer attributes."""
    if proposer is None:
        return {}
    fields = {
        "_budget": "wall_budget_seconds",
        "budget_seconds": "wall_budget_seconds",
        "_max_proposals": "max_proposals",
        "max_proposals": "max_proposals",
        "_max_coordinates": "max_coordinates",
        "_max_context_variables": "max_context_variables",
        "_max_seconds": "wall_cpu_budget_seconds",
        "_seed": "seed",
        "seed": "seed",
        "_functions": "function_vocabulary",
        "_binary": "binary_operators",
        "_unary": "unary_operators",
    }
    configuration: dict[str, Any] = {}
    for attribute, output_name in fields.items():
        available = True
        try:
            value = getattr(proposer, attribute)
        except Exception:  # noqa: BLE001 - diagnostics must never change the search result
            available = False
        if not available:
            continue
        if isinstance(value, (str, bool, int, float)) or value is None:
            configuration[output_name] = value
        elif isinstance(value, (list, tuple)) and len(value) <= 64 and all(
            isinstance(item, (str, bool, int, float)) or item is None for item in value
        ):
            configuration[output_name] = list(value)
    return configuration


_TRACE_COORDINATE_REPORT_KEYS = {
    "pair", "weights", "coordinate_type", "profile_score", "context",
    "candidates", "seconds", "view_seconds", "budget_exhausted", "failure_type",
}


_RUNTIME_SCALAR_FIELDS = frozenset({
    "status", "ran", "variables", "depth", "fitted", "stopped_early",
    "seconds", "cpu_seconds", "total_seconds", "view_seconds", "budget_seconds",
    "cpu_budget_seconds", "budget_exhausted", "plain_budget_exhausted",
    "view_budget_exhausted", "coordinates_retained", "coordinates_attempted",
    "candidates", "members", "distinct", "merged", "parallel", "laws_remembered",
    "proposed", "reduced", "variables_before", "variables_after",
    "member_index", "proposer_id", "component_type", "proposal_count",
    "failure_type", "diagnostic_read_error_type",
})
_RUNTIME_NESTED_FIELDS = frozenset({"run", "generator", "searches", "member_runs"})
_RUNTIME_MAPPING_FIELDS = frozenset({"groups", "views"})
_RUNTIME_LIST_FIELDS = frozenset({"function_vocabulary", "proposed", "merged_from", "coordinates_searched"})


def _safe_nested_runtime_report(value: Any, *, depth: int = 0) -> Any:
    """Retain bounded per-member runtime evidence without copying raw search data."""
    if depth > 4:
        return None
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for raw_key, item in value.items():
            if not isinstance(raw_key, str):
                continue
            key = raw_key
            if key in _RUNTIME_SCALAR_FIELDS:
                if isinstance(item, (str, bool, int)) or item is None:
                    if not isinstance(item, str) or len(item) <= 1024:
                        result[key] = item
                elif isinstance(item, float) and np.isfinite(item):
                    result[key] = item
            elif key in _RUNTIME_NESTED_FIELDS:
                nested = _safe_nested_runtime_report(item, depth=depth + 1)
                if nested is not None:
                    result[key] = nested
            elif key in _RUNTIME_MAPPING_FIELDS and isinstance(item, Mapping):
                if len(item) <= 64:
                    mapped: dict[str, Any] = {}
                    for subkey, subvalue in item.items():
                        if not isinstance(subkey, str) or len(subkey) > 128:
                            continue
                        if isinstance(subvalue, (str, bool, int)) or subvalue is None:
                            if not isinstance(subvalue, str) or len(subvalue) <= 1024:
                                mapped[subkey] = subvalue
                        elif isinstance(subvalue, float) and np.isfinite(subvalue):
                            mapped[subkey] = subvalue
                    result[key] = dict(sorted(mapped.items()))
            elif key == "failures" and isinstance(item, (list, tuple)):
                failure_types = []
                for failure in item[:64]:
                    if isinstance(failure, str):
                        parts = [part.strip() for part in failure.split(":")]
                        failure_types.append(next(
                            (part for part in parts if part.endswith(("Error", "Exception"))),
                            "RecordedFailure",
                        ))
                    else:
                        failure_types.append("RecordedFailure")
                result["failure_count"] = len(item)
                result["failure_types"] = failure_types
            elif key in _RUNTIME_LIST_FIELDS and isinstance(item, (list, tuple)):
                bounded = item[:64]
                if key == "function_vocabulary" and all(
                    isinstance(part, str) and len(part) <= 128 for part in bounded
                ):
                    result[key] = list(bounded)
                elif key in {"proposed", "merged_from"} and all(
                    isinstance(part, int) and not isinstance(part, bool) for part in bounded
                ):
                    result[
                        "member_proposal_counts" if key == "proposed" else "proposal_member_indices"
                    ] = list(bounded)
                elif key == "coordinates_searched":
                    coordinates = []
                    for coordinate in bounded:
                        if not isinstance(coordinate, Mapping):
                            continue
                        record: dict[str, Any] = {}
                        for coord_key in sorted(_TRACE_COORDINATE_REPORT_KEYS):
                            coord_value = coordinate.get(coord_key)
                            if isinstance(coord_value, (str, bool, int)) or coord_value is None:
                                if not isinstance(coord_value, str) or len(coord_value) <= 256:
                                    record[coord_key] = coord_value
                            elif isinstance(coord_value, float) and np.isfinite(coord_value):
                                record[coord_key] = coord_value
                            elif isinstance(coord_value, (list, tuple)) and len(coord_value) <= 32:
                                if all(
                                    isinstance(part, (str, bool, int, float)) or part is None
                                    for part in coord_value
                                ):
                                    record[coord_key] = list(coord_value)
                        coordinates.append(record)
                    result[key] = coordinates
        return result
    if isinstance(value, (list, tuple)) and len(value) <= 64:
        return [
            item for item in (
                _safe_nested_runtime_report(entry, depth=depth + 1)
                for entry in value
            ) if isinstance(item, dict)
        ]
    return None


def _safe_proposer_report(proposer: ProposerBase) -> dict[str, Any]:
    """Copy bounded, allowlisted diagnostics exposed by a proposer after its run."""
    try:
        raw = getattr(proposer, "last_run", None)
    except Exception as exc:  # noqa: BLE001 - diagnostics must never change the search result
        return {"diagnostic_read_error": type(exc).__name__}
    if not isinstance(raw, Mapping):
        return {}

    report: dict[str, Any] = {}
    nested_runtime = _safe_nested_runtime_report(raw)
    if isinstance(nested_runtime, Mapping):
        if isinstance(nested_runtime.get("member_runs"), list):
            report["member_runs"] = nested_runtime["member_runs"]
        for nested_name in ("generator", "searches"):
            nested_report = nested_runtime.get(nested_name)
            if isinstance(nested_report, Mapping):
                report[f"{nested_name}_run"] = dict(nested_report)
    scalar_fields = {
        "status": "status",
        "ran": "ran",
        "variables": "variables",
        "depth": "depth",
        "fitted": "fitted",
        "stopped_early": "stopped_early",
        "seconds": "seconds",
        "coordinates_retained": "coordinates_retained",
        "coordinates_attempted": "coordinates_attempted",
        "candidates": "candidates",
        "budget_seconds": "budget_seconds",
        "cpu_seconds": "cpu_seconds",
        "budget_exhausted": "budget_exhausted",
        "members": "member_count",
        "distinct": "distinct_candidate_count",
        "merged": "merged_candidate_count",
        "parallel": "parallel_search",
        "fit_guard_dropped": "fit_guard_dropped",
        "laws_remembered": "laws_remembered",
        "proposed": "proposed",
    }
    for source_name, output_name in scalar_fields.items():
        value = raw.get(source_name)
        if isinstance(value, (str, bool, int, float)) or value is None:
            report[output_name] = value
        elif source_name in {"proposed", "merged_from"} and isinstance(value, (list, tuple)):
            if len(value) <= 64 and all(
                isinstance(item, int) and not isinstance(item, bool)
                for item in value
            ):
                report["member_proposal_counts" if source_name == "proposed" else "proposal_member_indices"] = list(value)

    vocabulary = raw.get("function_vocabulary")
    if isinstance(vocabulary, (list, tuple)) and all(isinstance(item, str) for item in vocabulary):
        report["function_vocabulary"] = list(vocabulary[:64])

    failures = raw.get("failures")
    if isinstance(failures, (list, tuple)):
        failure_types = []
        for failure in failures[:64]:
            if isinstance(failure, str):
                tokens = [part.strip() for part in failure.split(":")]
                error_type = next(
                    (part for part in tokens if part.endswith(("Error", "Exception"))),
                    "RecordedFailure",
                )
            else:
                error_type = "RecordedFailure"
            failure_types.append(error_type)
        report["failure_count"] = len(failures)
        report["failure_types"] = failure_types

    coordinates = raw.get("coordinates_searched")
    if isinstance(coordinates, (list, tuple)):
        searched = []
        for coordinate in coordinates[:64]:
            if not isinstance(coordinate, Mapping):
                continue
            item: dict[str, Any] = {}
            for key in sorted(_TRACE_COORDINATE_REPORT_KEYS):
                if key not in coordinate:
                    continue
                value = coordinate[key]
                if isinstance(value, (str, bool, int, float)) or value is None:
                    item[key] = value
                elif isinstance(value, (list, tuple)):
                    if all(isinstance(part, (str, bool, int, float)) or part is None for part in value):
                        item[key] = list(value[:32])
            searched.append(item)
        report["coordinates_searched"] = searched
    return report


def discover(
    X: Mapping[str, np.ndarray], y: np.ndarray, pool_X: np.ndarray, measure: Callable[[np.ndarray], np.ndarray], *,
    proposer: ProposerBase | None = None, structure_bits: Callable[[es.Node], float] | None = None,
    guided: GuidedSearch | None = None, always_search: bool = False, noise: str = "relative", budget: int = 30,
    limit: int = 12, seed: int = 0, ledger: Any = None, search_id: str | None = None, domain: str | None = None,
    trace: SearchTrace | None = None, dataset_id: str | None = None, split_id: str | None = None,
    dataset_version: str | None = None, source_revision: str | None = None,
    run_budget_cpu_seconds: float | None = None, run_budget_wall_seconds: float | None = None,
) -> MainSearchResult:
    """Run the path on development rows; pool_X columns follow the order of X.

    The optional trace records candidate lifecycle metadata only. It never
    receives development arrays, pool rows, predictions or measured target
    values. Omitting it preserves the ordinary execution path.
    """
    run_started = time.perf_counter() if trace is not None else None
    run_cpu_started = time.process_time() if trace is not None else None
    names = list(X)
    dev_X = np.column_stack([np.asarray(X[n], dtype=float) for n in names])
    dev_y = np.asarray(y, dtype=float)
    first_pass_max_nodes = 6 if len(names) <= 5 else 5
    grammar_sha256: str | None
    implementation_sha256: str | None
    proposer_sha256: str | None
    trace_implementation_sha256: str | None
    data_sha256: str | None
    pool_sha256: str | None
    if trace is not None:
        grammar_sha256 = _source_sha256(es, inspect.getmodule(GuidedSearch), GuidedSearch)
        implementation_sha256 = _source_sha256(
            discover, _confirmation_pool_sha256, polish, adequacy, cc, cr,
        )
        try:
            proposer_component_manifest = _proposer_component_manifest(proposer)
        except Exception as exc:  # noqa: BLE001 - provenance collection must not change scientific search
            proposer_component_manifest = {
                "schema": "apedp.search-proposer-components/v1",
                "complete": False,
                "component_count": 0,
                "components": [],
                "inventory_error_type": type(exc).__name__,
            }
        proposer_sha256 = _proposer_manifest_sha256(proposer_component_manifest)
        trace_implementation_sha256 = _source_sha256(
            inspect.getmodule(SearchTrace), SearchTrace, audit_search_trace,
        )
        data_sha256 = _development_data_sha256(names, dev_X, dev_y)
        pool_array = np.asarray(pool_X, dtype=float)
        pool_sha256 = _confirmation_pool_sha256(names, pool_array)
    else:
        grammar_sha256 = implementation_sha256 = proposer_sha256 = trace_implementation_sha256 = data_sha256 = pool_sha256 = None
        proposer_component_manifest = None
        pool_array = np.asarray(pool_X, dtype=float)
    _emit_trace(
        trace, "run_started", search_id=search_id, domain=domain,
        dataset_id=dataset_id, split_id=split_id, dataset_version=dataset_version,
        source_revision=source_revision,
        # These arguments are provenance declarations only. main_search does not
        # yet enforce a run-wide deadline across all proposer and confirmation paths.
        run_budget_policy=(
            "declared_unenforced"
            if run_budget_cpu_seconds is not None or run_budget_wall_seconds is not None
            else "caller_unspecified"
        ),
        run_budget_cpu_seconds=run_budget_cpu_seconds,
        run_budget_wall_seconds=run_budget_wall_seconds,
        confirmation_pool_sha256=pool_sha256,
        confirmation_pool_row_count=int(pool_array.shape[0]),
        confirmation_pool_column_count=int(pool_array.shape[1]) if pool_array.ndim == 2 else None,
        trace_implementation_sha256=trace_implementation_sha256,
        row_count=len(dev_y),
        input_names=names, input_count=len(names), noise_model=noise, seed=int(seed),
        always_search=bool(always_search), confirmation_budget_rows=int(budget), candidate_limit=int(limit),
        first_pass_max_nodes=first_pass_max_nodes,
        first_pass_grammar={
            "binary_operators": sorted(str(operator) for operator in es.BINARY),
            "unary_operators": sorted(str(operator) for operator in es.UNARY),
            "max_complexity": first_pass_max_nodes,
            "implementation_sha256": grammar_sha256,
        },
        proposer_id=proposer.proposer_id if proposer is not None else None,
        proposer_type=type(proposer).__name__ if proposer is not None else None,
        proposer_configuration=_safe_proposer_configuration(proposer) if trace is not None else {},
        development_data_sha256=data_sha256,
        first_pass_grammar_sha256=grammar_sha256,
        search_implementation_sha256=implementation_sha256,
        proposer_implementation_sha256=proposer_sha256,
        proposer_component_manifest=proposer_component_manifest,
        cpu_count=os.cpu_count(),
        available_cpu_count=(
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        ),
        runtime_python=platform.python_version(),
        runtime_platform=platform.platform(),
        runtime_numpy=np.__version__,
        runtime_pandas=pd.__version__,
        runtime_scipy=scipy.__version__,
        runtime_sympy=sp.__version__,
    )

    guided = guided or GuidedSearch(structure_bits or size_prior)
    first_started = time.perf_counter() if trace is not None else None
    _emit_trace(trace, "stage_started", stage="first_pass")
    try:
        first = search_confirmed(guided, dev_X, dev_y, names, first_pass_max_nodes)
    except Exception as exc:
        _emit_trace(trace, "stage_failed", stage="first_pass", error_type=type(exc).__name__)
        raise
    try:
        first_expr = sp.sympify(es.model_string(first.best), locals={n: sp.Symbol(n) for n in names})
    except Exception as exc:
        _emit_trace(
            trace, "stage_failed", stage="first_pass", error_type=type(exc).__name__,
        )
        raise
    _emit_trace(
        trace, "first_pass_completed", formula=str(first_expr), evaluated=int(first.evaluated),
        candidates=int(first.candidates), stopped_early=bool(first.stopped_early),
        duration_seconds=round(time.perf_counter() - first_started, 6) if first_started is not None else None,
    )
    _emit_trace(
        trace, "candidate_received", proposer_id="first_pass",
        candidate_id="first_pass", source_candidate_id="first_pass",
        proposal_index=0, source="first_pass", formula=str(first_expr),
        representation="bounded_exhaustive_grammar",
    )

    sources: list[tuple[str, sp.Expr, dict[str, Any]]] = [
        ("first_pass", first_expr, {
            "source_candidate_id": "first_pass", "proposal_index": None, "proposal_proposer_id": "first_pass"
        })
    ]
    report: dict[str, Any] = {"ran": False, "proposals": 0}
    # On noise-free data the residual check sees rounding error and may never stop early; a first-pass
    # law that fits to numerical precision settles the first pass all the same.
    first_fit = None
    first_adequacy: dict[str, Any] | None = None
    first_relative_error: float | None = None
    if first_expr.free_symbols:
        first_fit_started = time.perf_counter() if trace is not None else None
        _emit_trace(trace, "stage_started", stage="first_pass_fit")
        try:
            first_fit = cr.fitted_candidate(first_expr, names, dev_X, dev_y, noise)
        except Exception as exc:
            _emit_trace(
                trace, "candidate_fit_failed",
                proposer_id="first_pass", source_candidate_id="first_pass",
                candidate_id="first_pass", source="first_pass",
                stage="settlement", error_type=type(exc).__name__,
            )
            _emit_trace(trace, "stage_failed", stage="first_pass_fit", error_type=type(exc).__name__)
            raise
        fit_is_finite = bool(np.all(np.isfinite(first_fit.coef)) and np.all(np.isfinite(first_fit.dev_pred)))
        _emit_trace(
            trace, "first_pass_fit_completed",
            finite=fit_is_finite,
            relative_error=_relative(first_fit.dev_resid, dev_y) if fit_is_finite else None,
            duration_seconds=(
                round(time.perf_counter() - first_fit_started, 6)
                if first_fit_started is not None else None
            ),
        )
    settled = False
    settled_reason = "not_settled"
    if first_fit is not None and bool(np.all(np.isfinite(first_fit.dev_pred))):
        first_relative_error = _relative(first_fit.dev_resid, dev_y)
        if first_relative_error < NUMERIC_FLOOR:
            settled = True
            settled_reason = "numerically_exact"
        elif bool(first.stopped_early):
            first_adequacy = adequacy(first_fit.dev_resid, dev_X, dev_y, guided.k, seed)
            settled = bool(first_adequacy["passed"])
            settled_reason = "early_stop_adequacy_passed" if settled else "early_stop_adequacy_failed"
    _emit_trace(
        trace, "first_pass_settlement", settled=settled, reason=settled_reason,
        relative_error=first_relative_error, adequacy=first_adequacy,
    )

    if proposer is not None and (always_search or not settled):
        frame = pd.DataFrame({**{n: dev_X[:, i] for i, n in enumerate(names)}, "__target__": dev_y})
        proposer_started = time.perf_counter() if trace is not None else None
        _emit_trace(trace, "stage_started", stage="proposer", proposer_id=proposer.proposer_id)
        try:
            proposals = proposer.fit_and_propose(frame, target_col="__target__", guesses=[str(first_expr)])
        except Exception as exc:
            _emit_trace(
                trace, "proposer_failed", proposer_id=proposer.proposer_id,
                error_type=type(exc).__name__,
                proposer_report=_safe_proposer_report(proposer) if trace is not None else {},
                duration_seconds=round(time.perf_counter() - proposer_started, 6) if proposer_started is not None else None,
            )
            _emit_trace(
                trace, "stage_failed", stage="proposer", proposer_id=proposer.proposer_id,
                error_type=type(exc).__name__,
            )
            raise
        report = {"ran": True, "proposals": len(proposals), "proposer_id": proposer.proposer_id}
        _emit_trace(
            trace, "proposer_completed", proposer_id=proposer.proposer_id,
            proposal_count=len(proposals),
            proposer_report=_safe_proposer_report(proposer) if trace is not None else {},
            duration_seconds=round(time.perf_counter() - proposer_started, 6) if proposer_started is not None else None,
        )
        searched: list[tuple[str, sp.Expr, dict[str, Any]]] = []
        known_symbols = {sp.Symbol(n) for n in names}
        for proposal_index, proposal in enumerate(proposals):
            raw_formula = str(proposal.formula)
            proposal_meta = {
                "source_candidate_id": str(proposal.candidate_id),
                "proposal_index": int(proposal_index),
                "proposal_proposer_id": str(proposal.proposer_id),
            }
            if trace is not None:
                _emit_trace(
                    trace, "candidate_received", proposer_id=str(proposal.proposer_id),
                    candidate_id=str(proposal.candidate_id), source_candidate_id=str(proposal.candidate_id),
                    proposal_index=int(proposal_index), formula=raw_formula,
                    declared_dependencies=list(proposal.declared_nominal_dependencies),
                    proposer_metadata=_safe_proposer_metadata(proposal.metadata),
                )
            try:
                parsed = sp.sympify(proposal.formula, locals={n: sp.Symbol(n) for n in names})
            except (sp.SympifyError, TypeError, SyntaxError) as exc:
                report["unparseable"] = report.get("unparseable", 0) + 1
                _emit_trace(
                    trace, "candidate_parse_failed", proposer_id=str(proposal.proposer_id),
                    source_candidate_id=str(proposal.candidate_id), candidate_id=str(proposal.candidate_id),
                    proposal_index=int(proposal_index), error_type=type(exc).__name__,
                )
                continue
            unknown_symbols = sorted(str(symbol) for symbol in parsed.free_symbols - known_symbols)
            if not unknown_symbols:
                before_polish = str(parsed)
                polish_started = time.perf_counter() if trace is not None else None
                try:
                    parsed = polish(parsed, names, dev_X, dev_y)
                except Exception as exc:
                    _emit_trace(
                        trace, "candidate_mapping_failed", proposer_id=str(proposal.proposer_id),
                        source_candidate_id=str(proposal.candidate_id),
                        candidate_id=str(proposal.candidate_id),
                        proposal_index=int(proposal_index), error_type=type(exc).__name__,
                    )
                    raise
                _emit_trace(
                    trace, "candidate_mapped_and_polished", proposer_id=str(proposal.proposer_id),
                    source_candidate_id=str(proposal.candidate_id), candidate_id=str(proposal.candidate_id),
                    proposal_index=int(proposal_index), input_symbols=sorted(str(s) for s in parsed.free_symbols),
                    formula=str(parsed), pre_polish_formula=before_polish,
                    polish_changed=(str(parsed) != before_polish),
                    duration_seconds=round(time.perf_counter() - polish_started, 6) if polish_started is not None else None,
                )
            else:
                _emit_trace(
                    trace, "candidate_parse_succeeded_but_unmapped", proposer_id=str(proposal.proposer_id),
                    source_candidate_id=str(proposal.candidate_id), candidate_id=str(proposal.candidate_id),
                    proposal_index=int(proposal_index), unknown_symbols=unknown_symbols,
                    formula=str(parsed),
                )
            searched.append(("search", parsed, proposal_meta))
        # An early stop keeps its place at the head; otherwise the search's own pick leads.
        sources = [*sources, *searched] if settled else [*searched, *sources]
    else:
        _emit_trace(
            trace, "proposer_skipped", reason="no_proposer" if proposer is None else "first_pass_settled",
        )

    usable: list[cc.FittedCandidate] = []
    known = {sp.Symbol(n) for n in names}
    origin: dict[str, str] = {}
    size: dict[str, int] = {}
    for source, expr, source_meta in sources:
        formula = str(expr)
        source_candidate_id = source_meta.get("source_candidate_id")
        raw_proposal_index = source_meta.get("proposal_index")
        candidate_proposal_index = (
            raw_proposal_index
            if isinstance(raw_proposal_index, int) and not isinstance(raw_proposal_index, bool)
            else None
        )
        if len(usable) >= limit:
            _emit_trace(
                trace, "candidate_excluded", source=source, proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
                source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
                formula=formula, reason="candidate_pool_limit",
            )
            continue
        if not expr.free_symbols:
            _emit_trace(
                trace, "candidate_excluded", source=source, proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
                source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
                formula=formula, reason="constant_only",
            )
            continue
        unknown_symbols = sorted(str(symbol) for symbol in expr.free_symbols - known)
        if unknown_symbols:
            _emit_trace(
                trace, "candidate_excluded", source=source, proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
                source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
                formula=formula, reason="unknown_input_symbols",
                unknown_symbols=unknown_symbols,
            )
            continue
        fit_started = time.perf_counter() if trace is not None else None
        _emit_trace(
            trace, "candidate_fit_started",
            proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
            source_candidate_id=source_candidate_id, source=source, formula=formula,
        )
        try:
            cand = cr.fitted_candidate(expr, names, dev_X, dev_y, noise)
        except Exception as exc:
            _emit_trace(
                trace, "candidate_fit_failed", source=source,
                proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
                source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
                formula=formula, error_type=type(exc).__name__,
            )
            raise
        candidate_id = str(cand.candidate_id)
        finite = bool(np.all(np.isfinite(cand.coef)) and np.all(np.isfinite(cand.dev_pred)))
        candidate_size = int(sp.count_ops(expr)) + len(expr.atoms(sp.Float))
        relative_error = _relative(cand.dev_resid, dev_y) if finite and trace is not None else None
        fit_duration = round(time.perf_counter() - fit_started, 6) if fit_started is not None else None
        if not finite:
            _emit_trace(
                trace, "candidate_excluded", source=source,
                proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
                source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
                candidate_id=candidate_id, formula=formula,
                reason="non_finite_fit", duration_seconds=fit_duration,
            )
            continue
        if cand.candidate_id in origin:
            _emit_trace(
                trace, "candidate_deduplicated", source=source,
                proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
                source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
                candidate_id=candidate_id, formula=formula,
                retained_source=origin[cand.candidate_id], duration_seconds=fit_duration,
            )
            continue
        origin[cand.candidate_id] = source
        size[cand.candidate_id] = candidate_size
        usable.append(cand)
        _emit_trace(
            trace, "candidate_selected_for_pool", source=source,
            proposer_id=str(source_meta.get("proposal_proposer_id") or ""),
            source_candidate_id=source_candidate_id, proposal_index=candidate_proposal_index,
            candidate_id=candidate_id, formula=formula,
            pool_rank=len(usable) - 1, pool_limit=int(limit), formula_size=candidate_size,
            parameter_count=int(cand.n_params), development_relative_error=relative_error,
            duration_seconds=fit_duration,
        )

    first_report = {
        "expression": str(first_expr), "evaluated": first.evaluated, "candidates": first.candidates,
        "stopped_early": bool(first.stopped_early), "settled": settled,
    }
    listed = [{"source": origin[c.candidate_id], "formula": c.candidate_id} for c in usable]
    pool = np.asarray(pool_X, dtype=float)
    result = MainSearchResult("widen_search", None, None, listed, first_report, report, None)
    pool_candidate_ids = [str(candidate.candidate_id) for candidate in usable]
    confirmation_outcomes: dict[str, dict[str, Any]] = {}
    law: str | None = None
    _emit_trace(
        trace, "candidate_pool_finalized", candidate_count=len(usable),
        candidate_limit=int(limit), candidate_ids=pool_candidate_ids,
    )

    exact = [c for c in usable if _relative(c.dev_resid, dev_y) < NUMERIC_FLOOR]
    _emit_trace(trace, "exact_fit_check", exact_candidate_count=len(exact), numeric_floor=NUMERIC_FLOOR)
    if exact:
        rows = np.sort(np.random.default_rng(seed).choice(len(pool), size=min(budget, len(pool)), replace=False))
        design_sha256 = hashlib.sha256(np.ascontiguousarray(rows, dtype="<i8").tobytes()).hexdigest() if trace is not None else None
        _emit_trace(
            trace, "exact_confirmation_started", candidate_ids=[str(c.candidate_id) for c in exact],
            rows_read=len(rows), row_indices=[int(row) for row in rows], design_sha256=design_sha256,
        )
        try:
            targets = np.asarray(measure(np.asarray(rows, dtype=np.int64)), dtype=float).reshape(-1)
            if len(targets) != len(rows):
                raise ValueError("measure must return exactly one target per requested row")
        except Exception as exc:
            _emit_trace(trace, "stage_failed", stage="exact_confirmation_measure", error_type=type(exc).__name__)
            raise
        result.rows_read = len(rows)
        with np.errstate(all="ignore"):
            errors = {c.candidate_id: _relative(c.predict(pool[rows]) - targets, targets) for c in exact}
        held = [
            c.candidate_id for c in exact
            if np.isfinite(errors[c.candidate_id]) and errors[c.candidate_id] < 10 * NUMERIC_FLOOR
        ]
        _emit_trace(
            trace, "exact_confirmation_completed", candidates_checked=len(exact), survivors=len(held),
            candidate_relative_errors={str(key): float(value) for key, value in errors.items()},
            rows_read=result.rows_read, design_sha256=design_sha256,
        )
        for candidate in exact:
            candidate_id = str(candidate.candidate_id)
            confirmation_outcomes[candidate_id] = {
                "outcome": "exact_refuted" if candidate_id not in held else "exact_survivor",
                "method": "exact_pool_check",
                "relative_error": float(errors[candidate.candidate_id]),
            }
        if held:
            law = min(held, key=lambda m: (size[m], held.index(m)))
            result.action = "confirmed" if len(held) == 1 else "equivalent_class"
            result.law, result.found_by = law, origin[law]
            result.adequacy = {"exact_fit": True, "pool_relative_error": errors[law], "passed": True}
            for candidate_id in held:
                confirmation_outcomes[candidate_id]["outcome"] = (
                    "selected_exact" if candidate_id == law else "equivalent_exact"
                )
            for candidate in usable:
                candidate_id = str(candidate.candidate_id)
                if candidate_id not in confirmation_outcomes:
                    confirmation_outcomes[candidate_id] = {
                        "outcome": "not_compared_exact_candidate_passed",
                        "method": "exact_pool_check",
                    }
        else:  # exact on development rows but not on fresh ones; remaining candidates may still survive
            _emit_trace(trace, "exact_candidates_refuted", candidate_count=len(exact))
            usable = [c for c in usable if c not in exact]

    if result.law is None and usable:
        _emit_trace(
            trace, "contrast_started", candidate_ids=[str(c.candidate_id) for c in usable],
            candidate_count=len(usable), rows_budget=int(budget), noise_model=noise,
        )
        try:
            measurement_batch_index = 0

            def trace_measurement(rows: np.ndarray) -> np.ndarray:
                nonlocal measurement_batch_index
                row_indices = [int(row) for row in np.asarray(rows).reshape(-1)]
                newly_measured = list(dict.fromkeys(row_indices))
                if trace is not None:
                    _emit_trace(
                        trace, "contrast_measurement_batch",
                        batch_index=measurement_batch_index, row_indices=row_indices,
                        newly_measured_row_indices=newly_measured,
                        row_count=len(row_indices),
                    )
                    measurement_batch_index += 1
                measured_values: np.ndarray = np.asarray(
                    measure(np.asarray(newly_measured, dtype=np.int64)), dtype=float
                ).reshape(-1)
                return measured_values

            outcome = cc.contrast_confirm(
                usable, pool, trace_measurement, noise=noise, budget=budget, seed=seed,
            )
        except ValueError as exc:  # no candidate with finite pool predictions and a positive development error
            _emit_trace(trace, "contrast_unavailable", error_type=type(exc).__name__)
            outcome = None
            for candidate in usable:
                confirmation_outcomes[str(candidate.candidate_id)] = {
                    "outcome": "confirmation_unavailable",
                    "method": "contrast",
                    "reason_type": type(exc).__name__,
                }
        except Exception as exc:
            _emit_trace(trace, "stage_failed", stage="contrast_confirmation", error_type=type(exc).__name__)
            raise
        if outcome is not None:
            for eliminated in outcome.eliminated:
                confirmation_outcomes[str(eliminated["candidate"])] = {
                    "outcome": "eliminated_by_contrast",
                    "method": "contrast",
                    "eliminated_by": str(eliminated["by"]),
                    "disagreement_sigma": float(eliminated["disagreement_sigma"]),
                    "log_likelihood_ratio": float(eliminated["log_likelihood_ratio"]),
                    "rows": int(eliminated["rows"]),
                }
            for candidate_id in outcome.equivalent:
                confirmation_outcomes[str(candidate_id)] = {
                    "outcome": "equivalent_after_contrast",
                    "method": "contrast",
                }
            for candidate_id in outcome.not_compared:
                confirmation_outcomes[str(candidate_id)] = {
                    "outcome": "not_comparable_on_pool",
                    "method": "contrast",
                }
            if outcome.rejected_candidate is not None:
                confirmation_outcomes[str(outcome.rejected_candidate)] = {
                    "outcome": "rejected_by_global_fit_check",
                    "method": "contrast",
                    "survivor_fit": dict(outcome.survivor_fit),
                }
            for candidate_id in outcome.unresolved_equivalents:
                confirmation_outcomes[str(candidate_id)] = {
                    "outcome": "unresolved_equivalent_after_global_fit_refusal",
                    "method": "contrast",
                }
            original_survivor = outcome.survivor
            law = original_survivor
            if law is not None and outcome.verdict == cc.EQUIVALENT_CLASS:
                members = [m for m in dict.fromkeys([law, *outcome.equivalent]) if m in size]
                law = min(members, key=lambda m: (size[m], members.index(m)))
                if original_survivor != law:
                    confirmation_outcomes[str(original_survivor)] = {
                        "outcome": "equivalent_after_contrast",
                        "method": "contrast",
                    }
            result.action, result.law, result.found_by = cr.ACTIONS[outcome.verdict], law, origin.get(law) if law else None
            result.contrast, result.rows_read = outcome, result.rows_read + outcome.rows_read
            if law is not None:
                confirmation_outcomes[str(law)] = {
                    "outcome": "survivor_after_contrast",
                    "method": "contrast",
                    "verdict": str(outcome.verdict),
                }
            else:
                for candidate in usable:
                    candidate_id = str(candidate.candidate_id)
                    if candidate_id not in confirmation_outcomes:
                        confirmation_outcomes[candidate_id] = {
                            "outcome": "unresolved_contrast_disposition",
                            "method": "contrast",
                        }
            _emit_trace(
                trace, "contrast_completed", verdict=outcome.verdict,
                survivor_candidate_id=str(law) if law is not None else None,
                equivalent_candidate_ids=[str(item) for item in outcome.equivalent],
                not_comparable_candidate_ids=[str(item) for item in outcome.not_compared],
                rejected_candidate_id=str(outcome.rejected_candidate) if outcome.rejected_candidate is not None else None,
                unresolved_equivalent_candidate_ids=[str(item) for item in outcome.unresolved_equivalents],
                eliminated_count=len(outcome.eliminated),
                eliminated_candidates=[dict(item) for item in outcome.eliminated],
                survivor_fit=dict(outcome.survivor_fit),
                rows_read=int(outcome.rows_read), design_sha256=outcome.design_sha256,
            )
            survivor = next((c for c in usable if c.candidate_id == law), None)
            if survivor is not None and _relative(survivor.dev_resid, dev_y) >= NUMERIC_FLOOR:
                result.adequacy = adequacy(survivor.dev_resid, dev_X, dev_y, guided.k, seed)
                _emit_trace(trace, "adequacy_checked", candidate_id=str(law), **result.adequacy)
                if not result.adequacy["passed"]:
                    _emit_trace(trace, "candidate_refused_by_adequacy", candidate_id=str(law))
                    confirmation_outcomes[str(law)] = {
                        "outcome": "rejected_by_adequacy",
                        "method": "development_residual_adequacy",
                    }
                    result.action, result.rejected_law, result.law, result.found_by = "widen_search", result.law, None, None
    elif result.law is not None:
        _emit_trace(trace, "contrast_skipped", reason="exact_candidate_confirmed")
    else:
        _emit_trace(trace, "contrast_skipped", reason="no_usable_candidates")

    for candidate_id in pool_candidate_ids:
        candidate_outcome_details = confirmation_outcomes.get(candidate_id, {
            "outcome": "unresolved_missing_outcome",
            "method": "none",
        })
        _emit_trace(
            trace, "candidate_final_outcome", candidate_id=candidate_id,
            outcome=candidate_outcome_details["outcome"], method=candidate_outcome_details.get("method"),
            details={
                key: value for key, value in candidate_outcome_details.items()
                if key not in {"outcome", "method"}
            },
            selected=(candidate_id == str(result.law)) if result.law is not None else False,
        )

    if ledger is not None:
        contrast = result.contrast
        metadata: dict[str, Any] = {
            "search_id": search_id, "resolved_by": "contrast", "found_by": result.found_by,
            "adequacy": result.adequacy, "rejected_law": result.rejected_law,
            "selection_pool_size": max(1, first.evaluated + report["proposals"]),
            "rows_read": result.rows_read,
            "design_sha256": contrast.design_sha256 if contrast else None,
        }
        if domain is not None:
            metadata["domain"] = domain
        _emit_trace(trace, "stage_started", stage="experiment_ledger")
        try:
            ledger.record_trial(
                candidate_id=f"{search_id}:{result.law or 'none'}", proposer_id=PROPOSER_ID, formula=result.law or "",
                strategy_archetype="equation_discovery", in_sample_sharpe=0.0, n_bars=len(dev_y), status=result.action,
                selection_statistic=float("nan"), metadata=metadata,
            )
        except Exception as exc:
            _emit_trace(trace, "stage_failed", stage="experiment_ledger", error_type=type(exc).__name__)
            raise
        _emit_trace(trace, "experiment_ledger_recorded", status=result.action)

    _emit_trace(
        trace, "search_completed", action=result.action, found_by=result.found_by,
        selected_candidate_id=str(result.law) if result.law is not None else None,
        rejected_candidate_id=str(result.rejected_law) if result.rejected_law is not None else None,
        candidate_count=len(usable), rows_read=int(result.rows_read),
        duration_seconds=round(time.perf_counter() - run_started, 6) if run_started is not None else None,
        cpu_duration_seconds=round(time.process_time() - run_cpu_started, 6) if run_cpu_started is not None else None,
    )
    return result
