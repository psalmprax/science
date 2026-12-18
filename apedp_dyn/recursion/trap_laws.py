"""Laws built to be fitted well on a table and mistaken beyond it: the red-team arm of the wrong-report loop.

Status: experimental

AGENTS.md 1.6 asks a blind test of a check to include traps the check was not developed against: an arm drawn from a
red-team search aimed at it, or from a generator other than the development one. The development generator is
``apedp_dyn.recursion.curriculum``. This generator is another one, aimed at the failure the wrong-report loop is about
(``docs/WRONG_REPORTS_LEDGER.md``): a law whose table, on the curriculum's range ``[LOW, HIGH]``, is matched closely by
something simpler that parts from it on the range twice as wide by which a report is counted.

Each family puts its turn just beyond the table:

* **saturation**: ``a*tanh(b*(x - c))`` with the knee past the table's top, so the table looks straight or curved;
* **late peak**: ``a*x*exp(-x/b)``, with its peak at ``b`` past the table's top;
* **onset**: a logistic step ``a/(1 + exp(-(x - c)/s))`` that starts rising at the table's edge;
* **slow wave**: ``a*sin(b*x + p)`` with less than half a period on the table;
* **far pole**: ``a/(c - x)`` with the pole between the table's top and the edge of the wider range;
* **low log**: ``a*log(x - c)`` with its singularity below the table, inside the wider range's lower part;
* **two inputs**: products of one of the above in ``x0`` with a plain factor in ``x1``.

Laws are drawn by a seeded generator, so a key gives the same law everywhere; the rows come from
``curriculum.Problem``, so every runner reads them as it reads the curriculum's. Constants are rounded to one decimal
place, as the curriculum's are.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable

import numpy as np

from apedp_dyn.recursion import curriculum

FAMILIES = ("saturation", "late peak", "onset", "slow wave", "far pole", "low log")


def _c(rng: np.random.Generator, low: float, high: float) -> float:
    return round(float(rng.uniform(low, high)), 1)


def _one(family: str, rng: np.random.Generator, x: str) -> str:
    top = curriculum.HIGH
    a = _c(rng, 0.5, 3.0)
    if family == "saturation":
        return f"{a}*tanh({_c(rng, 0.3, 0.8)}*({x} - {_c(rng, top + 0.5, top + 2.0)}))"
    if family == "late peak":
        return f"{a}*{x}*exp(-{x}/{_c(rng, top + 0.2, top + 1.0)})"
    if family == "onset":
        return f"{a}/(1 + exp(-({x} - {_c(rng, top - 0.5, top + 1.0)})/{_c(rng, 0.8, 1.5)}))"
    if family == "slow wave":
        return f"{a}*sin({_c(rng, 0.2, 0.5)}*{x} + {_c(rng, 0.0, 1.5)})"
    if family == "far pole":
        return f"{a}/({_c(rng, top + 1.1, top + 1.9)} - {x})"
    if family == "low log":
        return f"{a}*log({x} - {_c(rng, 0.0, 0.5)})"
    raise ValueError(f"no family {family!r}")


_PLAIN: tuple[Callable[[np.random.Generator], str], ...] = (
    lambda rng: f"x1*{_c(rng, 0.3, 1.5)}", lambda rng: f"(x1 + {_c(rng, 0.5, 2.0)})", lambda rng: "sqrt(x1)",
)


def draw(key: str) -> tuple[str, int]:
    """The trap law of ``key`` and its number of inputs."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"trap|{key}".encode()).digest()[:8], "big"))
    family = FAMILIES[int(rng.integers(len(FAMILIES)))]
    if rng.random() < 0.5:
        return _one(family, rng, "x0"), 1
    plain = _PLAIN[int(rng.integers(len(_PLAIN)))](rng)
    return f"({_one(family, rng, 'x0')})*{plain}", 2


def batch(count: int, purpose: str, noises: tuple[float, ...] = (0.0, 0.01)) -> list[curriculum.Problem]:
    """``count`` trap tables for ``purpose``, noise levels taken in turn; each law is one the generator gives for its key."""
    out = []
    for index in range(count):
        key = f"{purpose}|trap|{index}"
        text, inputs = draw(key)
        out.append(curriculum.Problem(key, text, inputs, -1, noises[index % len(noises)]))
    return out
