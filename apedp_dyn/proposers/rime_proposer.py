"""RIME symbolic-mechanism proposer (Stage-2 adapter).

Wraps the native RIME engine (``rust/apedp-kernel/src/rime/``, spec
``docs/RIME_V01_MASTER_SPEC.md``) behind the standard proposer interface, so a
symbolically discovered mechanism competes with the statistical proposers and is
adjudicated by the same frozen referee.

Boundary discipline (AGENTS.md §1.1, RIME spec §11):

  * This module only *proposes*. It fits on development data, emits
    ``CandidateProposal`` objects, and never scores itself against a holdout
    slice, promotes itself, or touches the referee's thresholds.
  * A proposal carries a **closed-form equation** (the RIME graph rendered as a
    string) plus the content-addressed ``graph_id``, so the referee can hash,
    re-evaluate and audit exactly what was proposed.
  * ``compute_score`` re-evaluates the *same* graph through the native kernel on
    whatever frame it is handed, which makes the proposal causally usable on
    unseen rows (the referee's out-of-sample check) rather than a fitted
    in-sample vector.

Fitting summary: the mechanism is discovered on dev data with a
ridge least-squares readout (``scale``, ``intercept``) which is reported in
``parameters`` so the equation is exactly executable.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from apedp_dyn.grammar.proposer_interface import (
    CandidateProposal,
    ProposerBase,
    StrategyArchetype,
)
from apedp_dyn.kernel_shim import NativeKernelUnavailableError

try:  # pragma: no cover - exercised by the import guard test
    import apedp_kernel

    _RIME_AVAILABLE = hasattr(apedp_kernel, "rime_search_json")
except ImportError:  # pragma: no cover - `apedp_kernel` stays unbound; uses are flag-gated
    _RIME_AVAILABLE = False


def is_rime_available() -> bool:
    """True when the native kernel exposing the RIME entry points is loaded."""
    return _RIME_AVAILABLE


def _require_rime(action: str) -> None:
    """Raise unless the native RIME engine is loaded.

    RIME has no Python implementation. Without the kernel ``fit_and_propose``
    used to return ``[]``, which is exactly what it returns when it searches a
    null world and correctly abstains: a machine without the build reported "no
    mechanism found" for a planted ``y = 3x``, and every test that pins an
    abstention passed there without a search having run.
    """
    if not _RIME_AVAILABLE:
        raise NativeKernelUnavailableError(
            f"RIME cannot {action}: the native apedp_kernel RIME engine is not loaded, and there "
            "is no Python fallback. This is not an abstention. Build the kernel with "
            "`maturin develop --release --manifest-path rust/apedp-kernel/Cargo.toml`."
        )


# Algebraic input transforms (v0.1.2 grammar extension). The RIME graph grammar
# is lag/state only — no polynomial, root or log primitives exist in the kernel's
# node set. Static scaling laws (y = C·x^k over an order-structured axis) are
# therefore OUT OF GRAMMAR unless the caller supplies algebraic columns. These
# transforms do exactly that at the input layer: each transform of a base
# feature becomes an additional candidate input column, and the discovered
# graph reads them like any other column. Deterministic, NaN-preserving, and
# computed identically at fit time (here) and eval time (`compute_score`),
# so a proposal re-evaluated on unseen frames reconstructs the same features.
_ALGEBRAIC_TRANSFORMS: dict[str, str] = {
    "sq": "x * x",
    "cub": "x * x * x",
    "ssqrt": "sign(x) * sqrt(|x|)",
    "slog": "sign(x) * log1p(|x|)",
    "sat": "sign(x) * |x| / (1 + |x|)",
    "sat_sq": "sign(x) * (x * x) / (1 + (x * x))",
    "sat_norm": "sign(x) * (|x| / s) / (1 + |x| / s)",
    "sat_sq_norm": "sign(x) * (x / s)^2 / (1 + (x / s)^2)",
}

_QUANTUM_TRANSFORMS: dict[str, str] = {
    "inv": "sign(x) / (1e-6 + |x|)",
    "inv_sq": "1 / (1e-6 + x * x)",
    "lor_norm": "1 / (1 + (x / s)^2)",
    "floor": "floor(x)",
    "ceil": "ceil(x)",
    "arrh": "exp(-1 / |x|)",
    "bose": "x / expm1(x)",
    "planck": "x^3 / expm1(x)",
    "expm1": "expm1(x)",
}

_STEM_TRANSFORMS: dict[str, str] = {
    "sin": "sin(x)",
    "cos": "cos(x)",
    "cos2": "cos(2 * x)",
    "sin2": "sin(2 * x)",
    "exp": "exp(clip(x, -60, 60))",
    "log": "log1p(|x|)",
    "diff": "diff(x)",
}

_ALL_TRANSFORMS: dict[str, str] = {**_ALGEBRAIC_TRANSFORMS, **_STEM_TRANSFORMS, **_QUANTUM_TRANSFORMS}


def _apply_transform(kind: str, x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Apply one algebraic transform. NaN-safe by construction (IEEE)."""
    if kind == "raw":
        return x
    if kind == "sq":
        _out: np.ndarray = np.asarray(np.asarray(np.asarray(x * x)))
        return _out
    if kind == "cub":
        _out = np.asarray(np.asarray(np.asarray(x * x * x)))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "ssqrt":
        _out = np.sign(x) * np.sqrt(np.abs(x))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "slog":
        _out = np.sign(x) * np.log1p(np.abs(x))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "sat":
        ax = np.abs(x)
        _out = np.sign(x) * (ax / (1.0 + ax))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "sat_sq":
        x2 = x * x
        _out = np.asarray(np.asarray(np.asarray(np.sign(x) * (x2 / (1.0 + x2)))))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "sat_norm":
        s = scale if (scale > 1e-12 and np.isfinite(scale)) else 1.0
        ax = np.abs(x) / s
        _out = np.sign(x) * (ax / (1.0 + ax))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "sat_sq_norm":
        s = scale if (scale > 1e-12 and np.isfinite(scale)) else 1.0
        u = (x / s) ** 2
        _out = np.sign(x) * (u / (1.0 + u))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "inv":
        ax = np.abs(x)
        safe_x = np.where(ax < 1e-9, 1e-9, ax)
        _out = np.sign(x) / safe_x
        return cast(np.ndarray, np.asarray(_out))
    if kind == "inv_sq":
        x2 = x * x
        safe_x2 = np.where(x2 < 1e-18, 1e-18, x2)
        _out = 1.0 / safe_x2
        return cast(np.ndarray, np.asarray(_out))
    if kind == "lor_norm":
        s = scale if (scale > 1e-12 and np.isfinite(scale)) else 1.0
        u = (x / s) ** 2
        _out = 1.0 / (1.0 + u)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "floor":
        _out = np.floor(x)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "ceil":
        _out = np.ceil(x)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "arrh":
        safe_x = np.where(np.abs(x) < 1e-12, 1e-12, np.abs(x))
        _out = np.exp(-np.clip(1.0 / safe_x, -50.0, 50.0))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "bose":
        safe_x = np.where(np.abs(x) < 1e-12, 1e-12, x)
        _out = np.where(np.abs(x) < 1e-9, 1.0, safe_x / np.expm1(np.clip(safe_x, -50.0, 50.0)))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "planck":
        safe_x = np.where(np.abs(x) < 1e-12, 1e-12, x)
        _out = np.where(np.abs(x) < 1e-9, 0.0, (safe_x**3) / np.expm1(np.clip(safe_x, -50.0, 50.0)))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "expm1":
        _out = np.asarray(np.asarray(np.asarray(np.expm1(np.clip(x, -50.0, 50.0)))))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "sin":
        _out = np.sin(x)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "cos":
        _out = np.cos(x)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "cos2":
        _out = np.cos(2.0 * x)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "sin2":
        _out = np.sin(2.0 * x)
        return cast(np.ndarray, np.asarray(_out))
    if kind == "exp":
        _out = np.asarray(np.exp(np.clip(x, -60.0, 60.0)))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "log":
        _out = np.log1p(np.abs(x))
        return cast(np.ndarray, np.asarray(_out))
    if kind == "diff":
        out = np.full_like(x, np.nan, dtype=float)
        if len(x) > 1:
            out[1:] = x[1:] - x[:-1]
        _out = out
        return cast(np.ndarray, np.asarray(_out))
    raise ValueError(f"unknown algebraic transform kind: {kind}")


class RimeProposer(ProposerBase):
    """Search typed mechanism graphs, then emit the accepted mechanisms.

    Parameters
    ----------
    feature_cols:
        Columns used as mechanism inputs. RIME's seed catalogue is calibrated
        for one or two inputs (it truncates at 60 forms); more inputs still work
        but the tail families are dropped, so pass the two you actually intend.
    target_col:
        Column the mechanism must predict. Use a *forward* quantity (e.g. a
        forward return or change), never a level that contains its own past.
    max_depth / beam / budget:
        Search shape (spec §7/§8). Defaults: depth 2, beam 8, 200 candidates.
    rel_penalty:
        Complexity penalty as a fraction of the target variance per charged
        degree of freedom (edge or readout parameter). Ignored when `gamma` is
        set. The audit's failure was a penalty that was either far above or far
        below every achievable MSE change; scaling to the target keeps the
        charge comparable to signal.
    gamma:
        Sample-size-aware penalty per charged degree of freedom:
        ``gamma * var(y_dev) / n_dev``. Preferred over ``rel_penalty`` because
        it moves with the sample size; 1.5 is a safety factor calibration.
    per_frame_envs:
        When True and a dict of frames is passed, score each frame as a SEPARATE
        development environment (spec §8 "mean loss reduction across dev
        environments") instead of pooling them. Use with ``aggregation``.
    aggregation:
        Frozen multi-environment rule: ``"mean"`` (equal weight per env — the
        literal §8 reading) or ``"median_worst_gated"`` (median of env MSEs plus
        a worst-environment improvement gate, so no env's raw size can outvote
        another). Fixed before scoring; see ``search_envs`` docs.
    algebraic_transforms:
        Algebraic input transforms appended as EXTRA candidate columns after
        the raw features (fixed catalogue: ``sq``, ``cub``, ``ssqrt``,
        ``slog`` — see ``_ALGEBRAIC_TRANSFORMS``). None (default) keeps the
        pre-v0.1.2 behaviour of raw columns only. This is what gives RIME
        reach into STATIC scaling laws (y = C·x² over a log-spaced axis), a
        family otherwise out of grammar (the measured QEC boundary).
    max_transform_inputs:
        Cap on how many leading features receive transforms. The kernel's seed
        catalogue truncates at 60 forms and collapses tail families for many
        inputs, so transforms are deliberately limited to the first few
        features (and matter most for 1–2 inputs).
    static_mode:
        Kernel-side ``static`` search mode: temporal primitives (lags, memory
        cells) are removed from the grammar entirely, both seeds and rewrites.
        Use for STATIC laws over an order-structured axis, where a lagged
        level fits grid order rather than physics (the QEC failure class):
        static mode makes that failure unrepresentable instead of gating it.
        Kill switch prudence: default False, the frozen §7/§8 grammar.
    seed_order:
        Family-2 (delayed levels) ordering when the 60-form seed catalogue
        must be truncated (many inputs). ``"legacy"`` (default) is input-major
        and can drop whole inputs' shortest lag — measured 3/22 on the
        trading-signal frame. ``"coverage_first"`` emits one lag per input
        across all inputs first, so every input keeps lag-1 inside the same
        budget. Opt-in: the frozen catalogue is unchanged for existing callers;
        see ``tests/test_dyn_rime_coverage_funnel.py``.
    rational_ops:
        When True, enables rational division primitives (safe division
        `safediv(x, y) = x / (1 + |y|)`) in both rewrites and candidate search.
        Permits learning Padé rational approximants directly in the symbolic
        mechanism graph. Default False (preserves frozen polynomial/transcendental
        grammar).
    stem_ops:
        When True, enables elementary STEM primitives (sin, cos, safe exponential,
        safe log, and first difference) in both rewrites and candidate search.
        Default False (preserves frozen v0.1 grammar byte identity).
    max_proposals:
        Cap on emitted candidates, best first.
    """

    def __init__(
        self,
        feature_cols: Sequence[str] | None = None,
        target_col: str = "target",
        max_depth: int = 2,
        beam: int = 8,
        budget: int = 200,
        rel_penalty: float | None = 0.01,
        gamma: float | None = None,
        per_frame_envs: bool = False,
        aggregation: str = "mean",
        gamma_gate: float = 1.5,
        ridge: float = 1e-9,
        seed: int = 0,
        max_proposals: int = 5,
        min_r2: float = 0.0,
        strategy_archetype: StrategyArchetype = StrategyArchetype.TACTICAL,
        algebraic_transforms: Sequence[str] | None = None,
        max_transform_inputs: int = 4,
        static_mode: bool = False,
        seed_order: str = "legacy",
        # square_seeds is default-ON under the operator release gate: it earned
        # +1.00 recall on the lag-zero-square battery (which the frozen grammar
        # cannot express at all) at system-level FPR 0 and 1.01x cost, per
        # tests/test_dyn_rime_operator_release_gate.py. The other opt-ins stay
        # off because they bought no recall on either battery.
        square_seeds: bool = True,
        rational_ops: bool = False,
        stem_ops: bool = False,
        power_ops: bool = False,
        harmonic_seeds: bool = False,
        min_rows: int = 30,
        identifiability_band: float = 0.002,
        check_derivatives: bool = False,
        diverse_beam: bool = False,
        additive_terms: int = 1,
        max_seeds: int | None = None,
        lagged_products: bool = False,
    ) -> None:
        self._feature_cols = list(feature_cols) if feature_cols else None
        self._target_col = target_col
        self._max_depth = int(max_depth)
        self._beam = int(beam)
        self._budget = int(budget)
        self._rel_penalty = None if rel_penalty is None else float(rel_penalty)
        self._gamma = None if gamma is None else float(gamma)
        self._per_frame_envs = bool(per_frame_envs)
        self._aggregation = str(aggregation)
        self._gamma_gate = float(gamma_gate)
        self._ridge = float(ridge)
        self._seed = int(seed)
        self._max_proposals = int(max_proposals)
        self._min_r2 = float(min_r2)
        self._archetype = strategy_archetype
        self._square_seeds = bool(square_seeds)
        self._power_ops = bool(power_ops)
        self._harmonic_seeds = bool(harmonic_seeds)
        self._min_rows = int(min_rows)
        self._identifiability_band = float(identifiability_band)
        self._check_derivatives = bool(check_derivatives)
        self._diverse_beam = bool(diverse_beam)
        self._additive_terms = int(additive_terms)
        self._max_seeds = None if max_seeds is None else int(max_seeds)
        self._lagged_products = bool(lagged_products)
        if algebraic_transforms is not None:
            unknown = [k for k in algebraic_transforms if k not in _ALL_TRANSFORMS]
            if unknown:
                raise ValueError(
                    f"unknown algebraic transform(s) {unknown}; "
                    f"available: {sorted(_ALL_TRANSFORMS)}"
                )
        self._algebraic_transforms = (
            tuple(algebraic_transforms) if algebraic_transforms else None
        )
        self._max_transform_inputs = int(max_transform_inputs)
        self._static_mode = bool(static_mode)
        if seed_order not in ("legacy", "coverage_first"):
            raise ValueError(
                f"unknown seed_order {seed_order!r}; expected 'legacy' or 'coverage_first'"
            )
        self._seed_order = str(seed_order)
        self._rational_ops = bool(rational_ops)
        self._stem_ops = bool(stem_ops)

    @property
    def proposer_id(self) -> str:
        return "rime_symbolic_mechanism_search"

    # ── design-matrix assembly ───────────────────────────────────────────────

    def _frames(self, train_data: Any) -> list[pd.DataFrame]:
        if isinstance(train_data, pd.DataFrame):
            return [train_data]
        return [df for df in train_data.values() if isinstance(df, pd.DataFrame)]

    def _feats(self, first: pd.DataFrame) -> list[str]:
        return self._feature_cols or [
            c
            for c in first.columns
            if c != self._target_col and pd.api.types.is_numeric_dtype(first[c])
        ]

    @staticmethod
    def _labels(feats: list[str], specs: list[tuple[str, str, str, float]]) -> list[str]:
        """Column labels handed to the kernel (base names + transform labels)."""
        return [label for label, _, _, _ in specs] if specs else list(feats)

    def _specs(
        self, feats: list[str], first: pd.DataFrame | None = None
    ) -> list[tuple[str, str, str, float]]:
        """Expanded column specs: (label, base column, transform kind, scale).

        Raw features first (legacy order), then the algebraic transforms of the
        first ``max_transform_inputs`` features, in deterministic catalogue
        order. With transforms disabled this is exactly the legacy column list,
        so pre-v0.1.2 behaviour (ordering, dedup, seed-catalogue lights) is
        unchanged.
        """
        specs: list[tuple[str, str, str, float]] = [(f, f, "raw", 1.0) for f in feats]
        if self._algebraic_transforms:
            for f in feats[: self._max_transform_inputs]:
                s = 1.0
                if first is not None and f in first.columns:
                    col_vals = first[f].to_numpy(dtype=float)
                    s_est = float(np.nanstd(col_vals))
                    if np.isfinite(s_est) and s_est > 1e-12:
                        s = s_est
                for kind in self._algebraic_transforms:
                    specs.append((f"{kind}({f})", f, kind, s))
        return specs

    def _columns(
        self, frames: list[pd.DataFrame]
    ) -> tuple[list[str], list[np.ndarray], np.ndarray, list[str]] | None:
        """Assemble the pooled dev matrix with NaN frame separators.

        Returns ``(labels, cols, target, base_feats)``; ``base_feats`` are the
        RAW column names a downstream frame must expose for `compute_score` to
        rebuild the transforms.
        """
        first = frames[0]
        feats = self._feats(first)
        if not feats or self._target_col not in first.columns:
            return None
        specs = self._specs(feats, first)
        labels = self._labels(feats, specs)

        cols: list[list[float]] = [[] for _ in specs]
        target: list[float] = []
        n_specs = len(specs)
        for df in frames:
            if self._target_col not in df.columns:
                continue
            base = {
                f: (df[f].to_numpy(dtype=float) if f in df.columns else np.full(len(df), np.nan))
                for f in feats
            }
            y = df[self._target_col].to_numpy(dtype=float)
            if len(y) < min(10, self._min_rows):
                continue
            for idx, (_label, base_name, kind, scale) in enumerate(specs):
                cols[idx].extend(_apply_transform(kind, base[base_name], scale).tolist())
            target.extend(y.tolist())
            # Frame separator: one NaN row so that a lag can never read across a
            # dataset boundary. The scorer skips (and counts) NaN rows, so this
            # is a boundary, not an imputation.
            for idx in range(n_specs):
                cols[idx].append(float("nan"))
            target.append(float("nan"))
        if not target:
            return None
        return (
            labels,
            [np.asarray(c, dtype=float) for c in cols],
            np.asarray(target, dtype=float),
            feats,
        )

    # ── proposal construction ────────────────────────────────────────────────

    def _scorer(
        self,
        specs: list[tuple[str, str, str, float]],
        base_feats: list[str],
        graph_json: str,
        scale: float,
        intercept: float,
    ) -> Any:
        def compute_score(df: pd.DataFrame) -> np.ndarray:
            """Evaluate the discovered mechanism on a frame.

            The signal is PAST-INFORMATION-ONLY with respect to the row it is
            computed on: the graph reads only the feature columns at lags the
            search discovered (or the current value, explicitly, when the
            mechanism contains a contemporaneous `Input`), and the readout
            (``scale``, ``intercept``) is refrozen on development data. This is
            a *temporal* property — it prevents look-ahead in the signal path —
            NOT a causal claim: an association that survives out-of-sample
            placement is not evidence of intervention, and the referee decides
            what the proposal is evidence of.

            Columns are rebuilt from the RAW features (``base_feats``) through
            the same transform catalogue used at fit time, so the proposal is
            causally usable on unseen frames without the caller pre-computing
            anything.
            """
            n = len(df)
            if n == 0:
                return cast(np.ndarray, np.asarray(np.zeros(n)))
            _require_rime("score a frame")
            base: dict[str, np.ndarray] = {}
            for f in base_feats:
                base[f] = (
                    df[f].to_numpy(dtype=float)
                    if f in df.columns
                    else np.full(n, np.nan)
                )
            cols = [
                _apply_transform(kind, base[base_name], scale_feat)
                for _label, base_name, kind, scale_feat in specs
            ]
            out = np.asarray(apedp_kernel.rime_evaluate_series_json(graph_json, cols), dtype=float)
            _out: np.ndarray = scale * out + intercept
            return _out

        return compute_score

    def _env_frames(
        self, frames: list[pd.DataFrame]
    ) -> tuple[list[str], list[tuple[list[np.ndarray], np.ndarray]]]:
        """Per-frame environment assembly with the expanded column specs.

        Returns ``(labels, envs)``; the kernel adds the NaN boundary rows.
        """
        first = frames[0]
        feats = self._feats(first)
        specs = self._specs(feats, first)
        labels = self._labels(feats, specs)
        out: list[tuple[list[np.ndarray], np.ndarray]] = []
        for df in frames:
            if self._target_col not in df.columns or len(df) < min(10, self._min_rows):
                continue
            base = {
                f: (df[f].to_numpy(dtype=float) if f in df.columns else np.full(len(df), np.nan))
                for f in feats
            }
            out.append(
                (
                    [_apply_transform(kind, base[base_name], scale) for _label, base_name, kind, scale in specs],
                    df[self._target_col].to_numpy(dtype=float),
                )
            )
        return labels, (out or [])

    def fit_and_propose(
        self,
        train_data: Any,
        feature_cols: Sequence[str] | None = None,
        target_col: str | None = None,
    ) -> Sequence[CandidateProposal]:
        """Search on development data and emit the accepted mechanisms.

        An empty list is a valid, meaningful answer: RIME abstains when no
        candidate beats the mean predictor by more than its complexity charge
        (spec §8), which is the behaviour the referee expects on a null world.

        With ``per_frame_envs=True`` and a dict of frames, each frame is scored
        as its own development environment under the frozen ``aggregation``
        rule, so one long frame cannot outvote the others (the pooled-scoring
        dominance trap).
        """
        if feature_cols:
            self._feature_cols = list(feature_cols)
        if target_col:
            self._target_col = target_col
        _require_rime("search")

        frames = self._frames(train_data)
        if not frames:
            return []

        use_envs = self._per_frame_envs and len(frames) > 1
        labels: list[str] = []
        base_feats: list[str] = []
        if use_envs:
            labels, env_frames = self._env_frames(frames)
            if len(env_frames) < 2:
                use_envs = False
        if use_envs:
            feats = base_feats = self._feats(frames[0])
            envs_json = json.dumps([
                {"cols": [c.tolist() for c in cols], "target": y.tolist()}
                for cols, y in env_frames
            ])
            config = {
                "max_depth": self._max_depth,
                "beam": self._beam,
                "budget": self._budget,
                "ridge": self._ridge,
                "seed": self._seed,
                "aggregation": self._aggregation,
                "gamma_gate": self._gamma_gate,
            }
            if self._static_mode:
                config["static"] = True
            if self._seed_order != "legacy":
                config["seed_order"] = self._seed_order
            if self._square_seeds:
                config["square_seeds"] = True
            if self._rational_ops:
                config["rational_ops"] = True
            if self._stem_ops:
                config["stem_ops"] = True
            if self._power_ops:
                config["power_ops"] = True
            if self._harmonic_seeds:
                config["harmonic_seeds"] = True
            if self._diverse_beam:
                config["diverse_beam"] = True
            if self._additive_terms > 1:
                config["additive_terms"] = self._additive_terms
            if self._max_seeds is not None:
                config["max_seeds"] = self._max_seeds
            if self._lagged_products:
                config["lagged_products"] = True
            if self._gamma is not None:
                config["gamma"] = self._gamma
            packet = json.loads(apedp_kernel.rime_search_envs_json(envs_json, json.dumps(config), labels))
        else:
            assembled = self._columns(frames)
            if assembled is None:
                return []
            labels, cols, target, feats = assembled
            base_feats = feats
            finite = np.isfinite(target)
            if int(finite.sum()) < self._min_rows:
                return []
            config = {
                "max_depth": self._max_depth,
                "beam": self._beam,
                "budget": self._budget,
                "ridge": self._ridge,
                "seed": self._seed,
            }
            if self._static_mode:
                config["static"] = True
            if self._seed_order != "legacy":
                config["seed_order"] = self._seed_order
            if self._square_seeds:
                config["square_seeds"] = True
            if self._rational_ops:
                config["rational_ops"] = True
            if self._stem_ops:
                config["stem_ops"] = True
            if self._power_ops:
                config["power_ops"] = True
            if self._harmonic_seeds:
                config["harmonic_seeds"] = True
            if self._diverse_beam:
                config["diverse_beam"] = True
            if self._additive_terms > 1:
                config["additive_terms"] = self._additive_terms
            if self._max_seeds is not None:
                config["max_seeds"] = self._max_seeds
            if self._lagged_products:
                config["lagged_products"] = True
            if self._gamma is not None:
                config["gamma"] = self._gamma
            elif self._rel_penalty is not None:
                config["rel_penalty"] = self._rel_penalty
            packet = json.loads(
                apedp_kernel.rime_search_json(cols, target, json.dumps(config), labels)
            )

        # The complexity charge actually used, recorded in every packet.
        if use_envs:
            # The kernel computes gamma * pooled_var / pooled_n internally.
            lambda_used = (self._gamma if self._gamma is not None else 0.0) * float(
                packet["baseline_mse"]
            ) / max(int(packet["evaluated"]), 1)
        elif self._gamma is not None:
            lambda_used = self._gamma * float(np.var(target[finite])) / int(finite.sum())
        else:
            lambda_used = float(self._rel_penalty or 0.0) * float(np.var(target[finite]))

        specs = self._specs(base_feats, frames[0])
        proposals: list[CandidateProposal] = []
        raw_list = packet.get("proposals", [])
        valid_proposals = [p for p in raw_list if float(p["dev_evidence"]["r2"]) >= self._min_r2]
        max_r2 = max((float(p["dev_evidence"]["r2"]) for p in valid_proposals), default=-float("inf"))
        equiv_set = [
            p for p in valid_proposals
            if max_r2 - float(p["dev_evidence"]["r2"]) <= self._identifiability_band
        ]
        equiv_equations = [p["equation"] for p in equiv_set]
        equiv_count = len(equiv_set)

        for rank, p in enumerate(valid_proposals):
            if len(proposals) >= self._max_proposals:
                break
            ev = p["dev_evidence"]
            r2_val = float(ev["r2"])
            lead_delta_r2 = max_r2 - r2_val
            in_band = lead_delta_r2 <= self._identifiability_band
            if in_band:
                ident_status = "AMBIGUOUS_EQUIVALENCE_SET" if equiv_count > 1 else "UNIQUE_WINNER"
            else:
                ident_status = "SUB_OPTIMAL"

            scale = float(ev["scale"])
            intercept = float(ev["intercept"])
            # The kernel ships the runnable graph with the packet, so the
            # proposal never has to re-derive the arena from the canonical form.
            graph_json = p["graph_json"]
            formula = f"{scale:+.6g} * ({p['equation']}) {intercept:+.6g}"
            dep_vars = tuple(base_feats)
            scorer_fn = self._scorer(specs, base_feats, graph_json, scale, intercept)

            grad_alignment = 1.0
            if self._check_derivatives and len(frames[0]) > 2:
                try:
                    df_first = frames[0]
                    y_first = df_first[self._target_col].to_numpy(dtype=float)
                    pred_first = scorer_fn(df_first)
                    fin_mask = np.isfinite(y_first) & np.isfinite(pred_first)
                    if int(fin_mask.sum()) > 2:
                        dy = np.diff(y_first[fin_mask])
                        dpred = np.diff(pred_first[fin_mask])
                        std_dy = float(np.std(dy))
                        std_dp = float(np.std(dpred))
                        if std_dy > 1e-12 and std_dp > 1e-12:
                            corr = np.corrcoef(dy, dpred)[0, 1]
                            if np.isfinite(corr):
                                grad_alignment = float(corr)
                except Exception:  # noqa: BLE001, S110 - optional probe may fail silently by design (best-effort stage skip)  # noqa: BLE001 - deliberate catch-all: best-effort probe path reports or skips the failure, never crashes
                    pass

            proposals.append(
                CandidateProposal(
                    proposer_id=self.proposer_id,
                    candidate_id=f"rime_{p['graph_id'][:12]}_{rank}",
                    formula=formula,
                    strategy_archetype=self._archetype,
                    declared_scale_invariant=True,
                    declared_nominal_dependencies=dep_vars,
                    compute_score=scorer_fn,
                    parameters={
                        "scale": scale,
                        "intercept": intercept,
                        "dev_mse": float(ev["mse"]),
                        "dev_r2": float(ev["r2"]),
                        "complexity": float(ev["complexity"]),
                        "n_eff": int(ev["n_eff"]),
                        "identifiability_status": ident_status,
                        "lead_delta_r2": float(lead_delta_r2),
                        "gradient_alignment": float(grad_alignment),
                    },
                    metadata={
                        "graph_id": p["graph_id"],
                        "parent_id": p["parent_id"],
                        "rewrite_op": p["rewrite_op"],
                        "depth": int(p["depth"]),
                        "equation": p["equation"],
                        "dev_score": float(ev["score"]),
                        "ref_score": float(ev["ref_score"]),
                        "baseline_mse": float(packet["baseline_mse"]),
                        "evaluated": int(packet["evaluated"]),
                        "accepted": int(packet["accepted"]),
                        # Funnel instrumentation (v0.1.2 diagnostics, additive):
                        # where generated candidates went. Absent on older
                        # packets (e.g. the multi-env assembly path) -> None.
                        "rejected_score": int(packet["rejected_score"]) if "rejected_score" in packet else None,
                        "dropped_dedup": int(packet["dropped_dedup"]) if "dropped_dedup" in packet else None,
                        "dropped_scope": int(packet["dropped_scope"]) if "dropped_scope" in packet else None,
                        # Structural input usage (graph arena walk, not string
                        # mining): indices into the feature list, plus names.
                        "inputs_used_idx": list(p.get("inputs_used", [])),
                        "inputs_used_names": [base_feats[k] for k in p.get("inputs_used", [])
                                              if isinstance(k, int) and 0 <= k < len(base_feats)],
                        "lambda_c": lambda_used,
                        "engine": "rime_v0.2.0",
                        "signal_semantics": "past_information_only_not_causal",
                        "algebraic_transforms": (
                            list(self._algebraic_transforms) if self._algebraic_transforms else None
                        ),
                        "static_mode": bool(self._static_mode),
                        "rational_ops": bool(self._rational_ops),
                        "stem_ops": bool(self._stem_ops),
                        "power_ops": bool(self._power_ops),
                        "min_rows": int(self._min_rows),
                        "diverse_beam": bool(self._diverse_beam),
                        "identifiability_status": ident_status,
                        "equivalence_band_size": equiv_count,
                        "lead_delta_r2": float(lead_delta_r2),
                        "competing_hypotheses": equiv_equations if in_band else [],
                        "gradient_alignment": float(grad_alignment),
                        "seed_order": self._seed_order,
                        "per_frame_envs": bool(use_envs),
                        "aggregation": str(packet.get("aggregation", self._aggregation))
                        if use_envs
                        else "single_dev_pool",
                        "worst_env_mse": float(packet["worst_env_mse"])
                        if "worst_env_mse" in packet
                        else None,
                        "worst_env_passed": bool(packet["worst_env_passed"])
                        if "worst_env_passed" in packet
                        else None,
                    },
                )
            )
        return proposals


