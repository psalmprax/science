"""MMLM Track S with ternary weights (experimental, not in force)."""
from __future__ import annotations

import random

import numpy as np
import pytest
import sympy as sp
import torch

from apedp_mmlm.equation_language import EquationLanguageModel, to_tree
from apedp_mmlm.ternary_equation_model import (
    TernaryEquationLM,
    TernaryLinear,
    _ternary_ste,
    sequence,
)


def _corpus(n: int, seed: int = 0) -> list:
    x, y = sp.symbols("x y")
    rng = random.Random(seed)
    forms = [x * y, x / y, x ** 2 * y, sp.exp(-x) * y, sp.sqrt(x * y), sp.sin(x) * y]
    return [to_tree(rng.choice(forms) * sp.Float(rng.uniform(0.5, 3))) for _ in range(n)]


def test_weights_are_ternary_times_a_row_scale() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 16, requires_grad=True)
    q = _ternary_ste(w)
    scale = w.abs().mean(dim=1, keepdim=True)
    assert set(torch.unique(torch.round(q / scale)).tolist()) <= {-1.0, 0.0, 1.0}
    q.sum().backward()                                          # straight through: the gradient reaches w
    assert w.grad is not None and torch.all(w.grad == 1)


def test_a_layer_can_be_kept_at_full_precision() -> None:
    layer = TernaryLinear(4, 3, ternary=False)
    x = torch.randn(2, 4)
    assert torch.allclose(layer(x), x @ layer.weight.T)


def test_it_learns_a_small_language_better_than_the_unigram_code() -> None:
    trees = _corpus(160)
    train, held = trees[:140], trees[140:]
    model = TernaryEquationLM(width=32, layers=1, heads=2, steps=150, batch=32, lr=1e-2).fit(train, validation=held[:5])
    unigram = EquationLanguageModel("unigram").fit(train)
    assert np.mean([model.bits(t) for t in held]) < np.mean([unigram.bits(t) for t in held])
    assert model.validation_bits and model.history[-1] < model.history[0]


def test_bits_charge_the_whole_expression_and_its_end() -> None:
    model = TernaryEquationLM(width=16, layers=1, heads=1, steps=2, batch=4).fit(_corpus(8))
    tree = _corpus(1, seed=3)[0]
    assert model.bits(tree) > 0
    short = TernaryEquationLM(width=16, layers=1, heads=1, steps=2, batch=4, context=4).fit(_corpus(8))
    if len(sequence(tree)) > 4:
        with pytest.raises(ValueError):
            short.bits(tree)


def test_ternary_storage_is_far_below_16_bit() -> None:
    trees = _corpus(8)
    ternary = TernaryEquationLM(width=32, layers=1, heads=1, steps=1, batch=4).fit(trees)
    full = TernaryEquationLM(width=32, layers=1, heads=1, steps=1, batch=4, ternary=False).fit(trees)
    assert ternary.stored_bytes() < 0.5 * full.stored_bytes()
