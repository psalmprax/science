"""PySR as a proposer, with no function inside its own kind and its candidates handed over across sizes.

Status: experimental

**Not in force. Development only: nothing here has been tested blind.** PySR
does not run where this was written. It ran once on GitHub's runners as the
fourth search of ``discovery_l2/search_stage_repaired.py`` (see there): PySR
took the constraints, and no gain in laws was shown. That run does not tell
these two changes from the stage's other repairs.

**Why (an outside review of 28 November 2026, checked in
``docs/OUTSIDE_REVIEW_OF_THE_SEARCH_2026-11-28.md``, claim 2).** The frozen
``pysr_proposer`` asks PySR for a search with nothing ruled out, and hands over
PySR's own pick and then the rest of its equations by falling loss.

* *Nothing ruled out.* On the recorded run of the four searches
  (PREREG-PORTFOLIO-SEARCH-2026-11, 266 runs) a trigonometric function inside
  another was among the search's candidates in 66 of the 77 runs that missed the
  law and in 100 of the 189 that found it; an exponential inside an exponential
  in 22 and 35; a logarithm inside a logarithm in 7 and 7. None of the
  benchmark's 133 laws has any of the three.
* *By falling loss.* PySR keeps one equation for each size. The lowest losses
  belong to the longest ones, which follow the rows' noise. Eight places filled
  by falling loss are the eight longest.

**What.** ``PySRAcrossSizes`` is the frozen proposer's search with two changes.

1. ``NESTING`` is given to PySR as its ``nested_constraints``: no sine or cosine
   inside a sine or cosine, no exponential inside an exponential, no logarithm
   inside a logarithm. PySR then never builds such an expression.
2. After PySR's own pick, the rest are handed over by a description length:
   ``rows * ln(loss) + size * ln(rows)``, smallest first (``across_sizes``). That
   is the Bayesian information criterion with PySR's size standing in for the
   number of constants. A longer equation comes ahead of a shorter one only if
   it lowers the loss by more than ``ln(rows) / rows`` for each node it adds:
   1.5 % a node on 400 rows, 0.9 % on 700. So among the long equations that
   follow the law, each a little longer and a little closer to the rows, the
   shorter are handed over first, where the frozen order hands over the longest
   first. The short equations that leave most of the target unexplained come
   last under both. The rule has no threshold of its own.

Everything else is the frozen module's: the operators, the wall-clock budget,
one process, a fixed seed, neutral variable names, seeds for the search.

**What it rules out that is real.** A phase that is itself modulated,
``cos(a*t + b*sin(c*t))``, has a sine inside a cosine, and a Gompertz curve,
``exp(-b*exp(-c*t))``, an exponential inside an exponential. This proposer
cannot find either. It is written as one member of four, beside searches that
rule nothing out, and should not be the only search.

``hall_dir``, where given, receives the whole table of PySR's equations for each
search as a JSON file, for a development run to read.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp

from apedp_dyn.grammar.proposer_interface import CandidateProposal, ProposerBase, StrategyArchetype
from apedp_dyn.proposers.pysr_proposer import BINARY, UNARY, PySRUnavailableError

#: for each function, what may never appear inside it (PySR's ``nested_constraints``: 0 is never)
NESTING: Mapping[str, Mapping[str, int]] = {
    "sin": {"sin": 0, "cos": 0},
    "cos": {"sin": 0, "cos": 0},
    "exp": {"exp": 0},
    "log": {"log": 0},
}


def nesting_for(unary: Sequence[str], nesting: Mapping[str, Mapping[str, int]] = NESTING) -> dict[str, dict[str, int]]:
    """The constraints that concern the operators in use: PySR refuses one that names an operator it was not given."""
    used = set(unary)
    out = {outer: {inner: int(depth) for inner, depth in inside.items() if inner in used}
           for outer, inside in nesting.items() if outer in used}
    return {outer: inside for outer, inside in out.items() if inside}


def constrained_regressor(*, budget_seconds: float, binary: Sequence[str], unary: Sequence[str], seed: int,
                          guesses: Sequence[str] | None, nesting: Mapping[str, Mapping[str, int]]) -> Any:
    """A ``PySRRegressor`` with the frozen proposer's settings and the nesting ruled out."""
    try:
        from pysr import PySRRegressor
    except Exception as exc:  # noqa: BLE001 - a missing package and a failed Julia start are the same answer
        raise PySRUnavailableError(f"PySR could not be loaded ({type(exc).__name__}); install it with `pip install pysr`") from exc
    options: dict[str, Any] = {}
    if guesses:
        options["guesses"] = list(guesses)
    constraints = nesting_for(unary, nesting)
    if constraints:
        options["nested_constraints"] = constraints
    return PySRRegressor(
        niterations=10**7, timeout_in_seconds=budget_seconds, binary_operators=list(binary), unary_operators=list(unary),
        model_selection="best", parallelism="serial", deterministic=True, random_state=seed,
        progress=False, verbosity=0, temp_equation_file=True, **options,
    )


def equations(model: Any) -> list[dict[str, Any]]:
    """The fitted model's equations with a finite loss: expression, size, loss and PySR's score."""
    frame = model.equations_
    rows = [{"expr": sp.sympify(row["sympy_format"]), "complexity": int(row["complexity"]), "loss": float(row["loss"]),
             "score": float(row["score"]) if "score" in frame.columns else float("nan")}
            for _, row in frame.iterrows()]
    return [r for r in rows if np.isfinite(r["loss"])]


def description_length(loss: float, complexity: int, rows: int) -> float:
    """``rows * ln(loss) + size * ln(rows)``: what an equation costs to state and what it leaves unexplained."""
    return rows * math.log(max(float(loss), 1e-300)) + int(complexity) * math.log(max(int(rows), 2))


def across_sizes(hall: Sequence[dict[str, Any]], rows: int) -> list[dict[str, Any]]:
    """PySR's own pick first, as in the frozen proposer; then the rest by description length, smallest first."""
    if not hall:
        return []
    floor = min(r["loss"] for r in hall)
    near = [r for r in hall if r["loss"] <= 1.5 * floor]
    best = max(near, key=lambda r: (r["score"] if np.isfinite(r["score"]) else -np.inf, -r["loss"]))
    rest = sorted((r for r in hall if r is not best),
                  key=lambda r: (description_length(r["loss"], r["complexity"], rows), r["complexity"]))
    return [best, *rest]


class PySRAcrossSizes(ProposerBase):
    """PySR's equations as candidate proposals: nothing nested in its own kind, handed over across sizes."""

    def __init__(self, budget_seconds: float = 240.0, max_proposals: int = 8, binary: Sequence[str] = BINARY,
                 unary: Sequence[str] = UNARY, seed: int = 0, target_col: str = "target",
                 nesting: Mapping[str, Mapping[str, int]] = NESTING, hall_dir: str | None = None,
                 strategy_archetype: StrategyArchetype = StrategyArchetype.TACTICAL,
                 regressor_factory: Callable[..., Any] = constrained_regressor) -> None:
        self._budget = float(budget_seconds)
        self._max_proposals = int(max_proposals)
        self._binary, self._unary = tuple(binary), tuple(unary)
        self._seed = int(seed)
        self._target_col = target_col
        self._nesting = {outer: dict(inside) for outer, inside in nesting.items()}
        self._hall_dir = hall_dir
        self._strategy_archetype = strategy_archetype
        self._factory = regressor_factory
        #: what the last search gave: how many equations, and the order they were handed over in
        self.last_run: dict[str, Any] = {}

    @property
    def proposer_id(self) -> str:
        return "pysr_across_sizes"

    def _model(self, guesses: Sequence[str] | None) -> Any:
        return self._factory(budget_seconds=self._budget, binary=self._binary, unary=self._unary, seed=self._seed,
                             guesses=guesses, nesting=self._nesting)

    def fit_and_propose(self, train_data: Any, target_col: str | None = None, guesses: Sequence[str] | None = None,
                        **kwargs: Any) -> Sequence[CandidateProposal]:
        """Search on the development rows. ``guesses`` (expressions in the feature names) seed the search."""
        frame = train_data if isinstance(train_data, pd.DataFrame) else pd.DataFrame(train_data)
        target = target_col or self._target_col
        features = [c for c in frame.columns if c != target]
        X = frame[features].to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        # PySR is given neutral names, so a column called ``sin`` or ``E`` cannot collide with a function or a constant
        internal = [f"x{i}" for i in range(len(features))]
        to_internal = {sp.Symbol(f): sp.Symbol(x) for f, x in zip(features, internal, strict=True)}
        to_feature = {sp.Symbol(x): sp.Symbol(f) for f, x in zip(features, internal, strict=True)}
        # PySR parses a seed as Julia, where a power is written ^
        seeds = [str(sp.sympify(g, locals={f: sp.Symbol(f) for f in features}).xreplace(to_internal)).replace("**", "^")
                 for g in guesses or ()]
        model = self._model(seeds or None)
        seed_rejected = ""
        try:
            model.fit(X, y, variable_names=internal)
        except Exception as exc:  # noqa: BLE001 - a seed PySR cannot use must not cost the search; anything else is re-raised below
            if not seeds:
                raise
            seed_rejected = f"{type(exc).__name__}: {exc}"[:200]
            model = self._model(None)
            model.fit(X, y, variable_names=internal)
        hall = equations(model)
        ordered = across_sizes(hall, len(y))
        self.last_run = {"equations": len(hall), "rows": len(y), "nesting": nesting_for(self._unary, self._nesting),
                         "handed_over": [{"complexity": r["complexity"], "loss": r["loss"],
                                          "description_length": description_length(r["loss"], r["complexity"], len(y))}
                                         for r in ordered[: self._max_proposals]]}
        if self._hall_dir:
            self._write_hall(hall, features, to_feature, len(y))
        proposals, seen = [], set()
        for rank, row in enumerate(ordered):
            expr = row["expr"].xreplace(to_feature)
            text = str(expr)
            if text in seen:
                continue
            seen.add(text)
            fn = sp.lambdify([sp.Symbol(f) for f in features], expr, "numpy")

            def compute_score(df: pd.DataFrame, fn: Any = fn, features: list[str] = features) -> np.ndarray:
                values = df[features].to_numpy(dtype=float)
                with np.errstate(all="ignore"):
                    out: np.ndarray = np.asarray(fn(*values.T), dtype=float) * np.ones(len(df))
                return out

            proposals.append(CandidateProposal(
                proposer_id=self.proposer_id, candidate_id="pysr:" + hashlib.sha256(text.encode()).hexdigest()[:16],
                formula=text, strategy_archetype=self._strategy_archetype, declared_scale_invariant=False,
                compute_score=compute_score,
                parameters={"dev_loss": row["loss"], "complexity": row["complexity"], "score": row["score"]},
                metadata={"engine": "PySR", "handed_over_rank": rank, "selection_pool_size": max(1, len(hall)),
                          "budget_seconds": self._budget, "seeded_with": 0 if seed_rejected else len(seeds),
                          "seed_rejected": seed_rejected, "seed": self._seed},
            ))
            if len(proposals) >= self._max_proposals:
                break
        return tuple(proposals)

    def _write_hall(self, hall: Sequence[dict[str, Any]], features: Sequence[str], to_feature: Mapping[Any, Any], rows: int) -> None:
        """The whole table of equations, for a development run. A failure to write it costs nothing."""
        try:
            folder = Path(str(self._hall_dir))
            folder.mkdir(parents=True, exist_ok=True)
            table = [{"formula": str(r["expr"].xreplace(dict(to_feature))), "complexity": r["complexity"], "loss": r["loss"],
                      "score": r["score"] if np.isfinite(r["score"]) else None,
                      "description_length": description_length(r["loss"], r["complexity"], rows)} for r in hall]
            key = hashlib.sha256(json.dumps([list(features), rows, self._seed, [t["formula"] for t in table]]).encode()).hexdigest()[:16]
            (folder / f"hall_{self._seed}_{key}.json").write_text(
                json.dumps({"seed": self._seed, "rows": rows, "features": list(features), "equations": table}), encoding="utf-8")
        except OSError:
            return
