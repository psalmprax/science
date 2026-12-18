"""Development: does the differential-form proposer name the law's family, with and without noise?

Status: audit-only

The question behind the "middle route" (9 December 2026): when rows are too noisy
for the weak form to give an exact equation, do the equations that come closest
still name the right family? Laws of one input with two to four constants, from
families the proposer can solve and two it cannot (a logistic curve and ``tanh``,
which satisfy no linear equation with polynomial coefficients), at noise 0, 0.1 %,
1 % and 5 % of the law's spread, 200 rows drawn uniformly over the range.

**Counted per table.** The place of the first proposal in the law's own form, by
refitting the proposal's numbers to the law without noise on its own range and
asking for R^2 >= 1 - 1e-9 on rows from a range twice as wide (the wider rows'
reading of "the law's own form", done here with dense rows); whether the first
proposal carries ``exact=True``, and whether it is then the law.

**The comparison.** A library search that is told the answer is among its
families: twenty templates, the laws' own families among them, each fitted by
least squares from five starts and ranked by BIC. It is generous on purpose: a
real search does not have the law's family in a list of twenty.

Development, not a result: the laws and the library are the builder's; reviewed
by nobody but its author. ``--seeds`` (default 5), ``--out``.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sympy as sp
from scipy.optimize import least_squares

from apedp_dyn.proposers.differential_form import DifferentialFormProposer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "outside_proposals" / "dev_differential_form.json"
NOISES = (0.0, 0.001, 0.01, 0.05)
ROWS = 200
SAME_FORM = 1e-9          # 1 - R^2 on the wider rows below which a refitted proposal is the law's own form
x = sp.Symbol("x")
a, b, c, d = sp.symbols("a b c d")

#: name -> (law, range, family in the library, within the proposer's reach)
LAWS: dict[str, tuple[str, tuple[float, float], str, bool]] = {
    "power": ("1.7*x**1.5", (0.5, 4.0), "power", True),
    "power plus constant": ("2*x**0.7 + 1.3", (0.5, 4.0), "power+c", True),
    "exponential decay": ("3*exp(-0.8*x)", (0.2, 4.0), "exp", True),
    "exponential plus constant": ("2*exp(-1.1*x) + 0.5", (0.2, 4.0), "exp+c", True),
    "logarithm plus constant": ("1.5*log(x) + 2", (0.5, 5.0), "log+c", True),
    "sine": ("2*sin(1.3*x + 0.4)", (0.0, 6.0), "sine", True),
    "damped oscillation": ("2*exp(-0.3*x)*cos(2*x)", (0.0, 6.0), "damped", True),
    "gaussian": ("1.2*exp(-0.5*x**2)", (-3.0, 3.0), "gauss", True),
    "reciprocal": ("3/(x + 0.7)", (0.2, 4.0), "rational", True),
    "saturation": ("2*x/(0.8 + x)", (0.1, 6.0), "michaelis", True),
    "quadratic": ("0.5*x**2 - 1.2*x + 0.3", (-2.0, 3.0), "quadratic", True),
    "power times exponential": ("2*x**1.5*exp(-0.7*x)", (0.2, 6.0), "gamma", True),
    "square root of a sum": ("sqrt(x**2 + 1.5)", (-2.0, 3.0), "sqrt", True),
    "logistic": ("2/(1 + exp(-1.5*(x - 1)))", (-2.0, 4.0), "logistic", False),
    "hyperbolic tangent": ("1.5*tanh(0.9*x) + 0.2", (-3.0, 3.0), "tanh", False),
}

LIBRARY: dict[str, sp.Expr] = {
    "power": a * x ** b, "power+c": a * x ** b + c, "exp": a * sp.exp(b * x), "exp+c": a * sp.exp(b * x) + c,
    "log+c": a * sp.log(x) + c, "sine": a * sp.sin(b * x + c), "damped": a * sp.exp(b * x) * sp.cos(c * x + d),
    "gauss": a * sp.exp(b * x ** 2), "rational": a / (x + b), "rational+c": a / (x + b) + c,
    "michaelis": a * x / (b + x), "quadratic": a * x ** 2 + b * x + c, "linear": a * x + b,
    "gamma": a * x ** b * sp.exp(c * x), "sqrt": a * sp.sqrt(x ** 2 + b), "logistic": a / (1 + sp.exp(b * (x - c))),
    "tanh": a * sp.tanh(b * x) + c, "atan": a * sp.atan(b * x) + c, "cubic": a * x ** 3 + b * x ** 2 + c * x + d,
    "two exponentials": a * sp.exp(b * x) + c * sp.exp(d * x),
}


def _quiet_fit(fn: Any, start: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, float] | None:
    def residual(theta: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            v = np.asarray(fn(xs, *theta), dtype=complex) * np.ones(len(xs))
        r = v.real - ys
        r[~np.isfinite(r)] = 1e6
        return r + 1e6 * np.abs(v.imag)
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            fit = least_squares(residual, start, max_nfev=400)
    except (ValueError, FloatingPointError):
        return None
    rss = float(np.sum(residual(fit.x) ** 2))
    return (fit.x, rss) if math.isfinite(rss) else None


def same_form(formula: str, law: sp.Expr, lo: float, hi: float) -> bool:
    """Refit the proposal's numbers to the law without noise on its range; the law's own form if it holds twice as wide."""
    expr = sp.sympify(formula, locals={"x": x})
    numbers = sorted(expr.atoms(sp.Float), key=sp.default_sort_key)
    params = sp.symbols(f"q0:{len(numbers)}")
    template = expr.xreplace(dict(zip(numbers, params, strict=True)))
    fn = sp.lambdify([x, *params], template, "numpy")
    truth = sp.lambdify(x, law, "numpy")
    dense = np.linspace(lo, hi, 400)
    fitted = _quiet_fit(fn, np.array([float(n) for n in numbers]), dense, truth(dense) * np.ones(400))
    if fitted is None:
        return False
    width = hi - lo
    wide_lo = lo - width / 2 if lo - width / 2 > 0 or lo <= 0 else lo / 2
    wide = np.linspace(wide_lo, hi + width / 2, 800)
    with np.errstate(all="ignore"):
        t = truth(wide) * np.ones(800)
        v = np.asarray(fn(wide, *fitted[0]), dtype=complex) * np.ones(800)
    ok = np.isfinite(t) & np.isfinite(v.real)
    if ok.sum() < 400 or np.max(np.abs(v.imag[ok])) > 1e-6 * (np.max(np.abs(t[ok])) + 1e-12):
        return False
    r2 = 1 - np.sum((v.real[ok] - t[ok]) ** 2) / np.sum((t[ok] - t[ok].mean()) ** 2)
    return bool(1 - r2 <= SAME_FORM)


def library_ranking(xs: np.ndarray, ys: np.ndarray, rng: np.random.Generator) -> list[str]:
    """The library's families by BIC on the rows (best fit of five starts each)."""
    scored = []
    n = len(ys)
    floor = (1e-6 * float(np.std(ys))) ** 2
    for name, template in LIBRARY.items():
        params = sorted(template.free_symbols - {x}, key=str)
        fn = sp.lambdify([x, *params], template, "numpy")
        best = None
        for start in range(5):
            theta0 = rng.normal(0, 1, len(params)) if start else np.ones(len(params))
            fit = _quiet_fit(fn, theta0, xs, ys)
            if fit is not None and (best is None or fit[1] < best):
                best = fit[1]
        if best is not None:
            scored.append((n * math.log(best / n + floor) + len(params) * math.log(n), name))
    return [name for _, name in sorted(scored)]


def run(seeds: int) -> dict[str, Any]:
    rows = []
    for name, (law_text, (lo, hi), family, reach) in LAWS.items():
        law = sp.sympify(law_text)
        truth = sp.lambdify(x, law, "numpy")
        for noise in NOISES:
            for seed in range(seeds):
                rng = np.random.default_rng([seed, round(noise * 1e4), len(name)])
                xs = rng.uniform(lo, hi, ROWS)
                clean = truth(xs) * np.ones(ROWS)
                ys = clean + noise * float(np.std(clean)) * rng.standard_normal(ROWS)
                start = time.perf_counter()
                proposer = DifferentialFormProposer()
                proposals = list(proposer.fit_and_propose(pd.DataFrame({"x": xs, "target": ys}), "target"))
                seconds = time.perf_counter() - start
                place = next((i + 1 for i, p in enumerate(proposals) if same_form(p.formula, law, lo, hi)), None)
                first_exact = bool(proposals and proposals[0].metadata.get("exact"))
                library = library_ranking(xs, ys, rng)
                lib_place = library.index(family) + 1 if family in library else None
                rows.append({"law": name, "noise": noise, "seed": seed, "within_reach": reach,
                             "proposed": len(proposals), "place_of_law": place, "first_exact": first_exact,
                             "first_exact_is_law": first_exact and place == 1, "seconds": round(seconds, 3),
                             "library_place": lib_place,
                             "first": proposals[0].formula if proposals else None})
        print(f"{name}: done", flush=True)
    return {"rows": rows, "summary": summarise(rows)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for reach in (True, False):
        for noise in NOISES:
            sel = [r for r in rows if r["within_reach"] == reach and r["noise"] == noise]
            if not sel:
                continue
            n = len(sel)

            def share(pred: Any, sel: list[dict[str, Any]] = sel) -> float:
                return sum(1 for r in sel if pred(r)) / len(sel)
            exact = [r for r in sel if r["first_exact"]]
            out[f"{'reach' if reach else 'outside'} noise={noise}"] = {
                "tables": n,
                "first_is_law": share(lambda r: r["place_of_law"] == 1),
                "law_in_first_3": share(lambda r: r["place_of_law"] is not None and r["place_of_law"] <= 3),
                "law_proposed": share(lambda r: r["place_of_law"] is not None),
                "first_flagged_exact": len(exact) / n,
                "flagged_exact_and_law": (sum(1 for r in exact if r["first_exact_is_law"]) / len(exact)) if exact else None,
                "library_first_is_law": share(lambda r: r["library_place"] == 1),
                "library_law_in_first_3": share(lambda r: r["library_place"] is not None and r["library_place"] <= 3),
                "median_seconds": float(np.median([r["seconds"] for r in sel])),
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    record = run(args.seeds)
    record["about"] = ("Development probe of apedp_dyn/proposers/differential_form.py; the laws and the library "
                       "are the builder's; not a blind test.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1, default=str))
    for key, value in record["summary"].items():
        print(key, json.dumps(value))


if __name__ == "__main__":
    main()
