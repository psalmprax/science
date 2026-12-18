"""MMLM Track S with ternary weights: a small transformer over the language of equations, every weight -1, 0 or +1.

Status: experimental

**Not in force.** Nothing calls it but its tests and ``notebooks/mmlm_ternary_equation_colab.ipynb``.

**Why.** Track S (``equation_language``) gives a candidate law a code length before
any data is seen, and the search uses it as a prior. Its engines count contexts
(a weighted automaton, a Dirichlet model, a tensor train). The owner allowed a
small network trained on a CPU as an extra expert in MMLM (19 November 2026);
MMLM-CM's LSTM is one, for text. This one is for Track S, with the weights of
every linear layer rounded to -1, 0 or +1 times a row scale in each forward pass
and trained straight-through (BitNet b1.58 style), so that it stays small enough
to run beside the search: 2 layers of width 64 hold about 100,000 linear weights,
about 25 kB at 2 bits each (44 kB with the rest at 16 bits, against 213 kB for
the same network at 16 bits). Whether it joins Track S's engines is the owner's
decision (AGENTS.md 1.5).

**What.** ``TernaryEquationLM`` reads an expression in Track S's dialect
(``equation_language.tokens``: prefix order, variables renamed by first
appearance, constants one token) between ``<s>`` and ``</s>``, and predicts each
token from those before it. ``bits(tree)`` is the code length in bits, charged
exactly as the sequence engines are (the prefix string and its end marker), so
the numbers compare with ``EquationLanguageModel.bits``. ``fit`` trains from
scratch on a list of trees.

**Development** (``scripts/study_ternary_equation_model.py``, 9 December 2026; the
133 SRBench formulas and the five folds of ``scripts/study_equation_language.py``):
it does **not** beat the counting automaton. Mean bits per held-out equation:
automaton 33.7, the 16-bit network 34.8, the ternary network 36.8, unigram 40.8.
On a tenth of the training folds set aside, the best weights came after 50 or 100
of 1,500 steps in every fold: with about 96 expressions to learn from, the
network overfits almost at once, and the corpus, not the network's size, is the
likelier limit. Ternary weights cost 2 bits per equation against 16-bit ones.
How early it would put a held-out law in a search (the other study's question)
was not measured.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from apedp_mmlm.equation_language import VOCAB, Tree, tokens

ID = {t: i for i, t in enumerate(VOCAB)}
EPS = 1e-8
EVAL_EVERY = 50      #: steps between checks of the validation expressions, when given


def _ternary_ste(weight: torch.Tensor) -> torch.Tensor:
    scale = weight.abs().mean(dim=1, keepdim=True).clamp_min(EPS)
    quantized = torch.clamp(torch.round(weight / scale), -1, 1) * scale
    return weight + (quantized - weight).detach()


class TernaryLinear(nn.Linear):
    """A linear layer whose weights are ternary times a row scale in every forward pass (straight-through)."""

    def __init__(self, in_features: int, out_features: int, ternary: bool = True) -> None:
        super().__init__(in_features, out_features, bias=False)
        self.ternary = ternary

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = _ternary_ste(self.weight) if self.ternary else self.weight
        return F.linear(x, weight)


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, ternary: bool) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = TernaryLinear(width, 3 * width, ternary)
        self.out = TernaryLinear(width, width, ternary)
        self.norm2 = nn.LayerNorm(width)
        self.up = TernaryLinear(width, 4 * width, ternary)
        self.down = TernaryLinear(4 * width, width, ternary)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        q, k, v = self.qkv(self.norm1(h)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.out(att.transpose(1, 2).reshape(b, t, d))
        out: torch.Tensor = h + self.down(F.gelu(self.up(self.norm2(h))))
        return out


class _Network(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, context: int, ternary: bool) -> None:
        super().__init__()
        self.embed = nn.Embedding(len(VOCAB), width)
        self.position = nn.Embedding(context, width)
        self.blocks = nn.ModuleList([_Block(width, heads, ternary) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, len(VOCAB), bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            h = block(h)
        logits: torch.Tensor = self.head(self.norm(h))
        return logits


def sequence(tree: Tree) -> list[int]:
    """The expression as token ids between the start and end markers."""
    return [ID["<s>"], *(ID[t] for t in tokens(tree)), ID["</s>"]]


class TernaryEquationLM:
    """Code lengths of expressions under a small ternary transformer trained on a list of expressions."""

    def __init__(self, width: int = 64, layers: int = 2, heads: int = 2, context: int = 64, steps: int = 1500,
                 batch: int = 64, lr: float = 3e-3, seed: int = 0, ternary: bool = True, device: str = "cpu") -> None:
        self.width, self.layers, self.heads, self.context = width, layers, heads, context
        self.steps, self.batch, self.lr, self.seed, self.ternary = steps, batch, lr, seed, ternary
        self.device = torch.device(device)
        self.network: _Network | None = None
        self.history: list[float] = []
        self.validation_bits: list[tuple[int, float]] = []

    def fit(self, trees: Sequence[Tree], validation: Sequence[Tree] | None = None) -> TernaryEquationLM:
        """Train from scratch. With ``validation``, keep the weights of the step that coded it in fewest bits."""
        torch.manual_seed(self.seed)
        rows = [sequence(t)[: self.context] for t in trees]
        rows = [r for r in rows if len(r) >= 2]
        if not rows:
            raise ValueError("no expression to learn from")
        net = _Network(self.width, self.layers, self.heads, self.context, self.ternary).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=0.01)
        rng = np.random.default_rng(self.seed)
        pad = ID["</s>"]
        best: tuple[float, dict[str, torch.Tensor]] | None = None
        self.validation_bits = []
        for step in range(self.steps):
            for group in opt.param_groups:
                group["lr"] = self.lr * min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / self.steps))
            picked = [rows[i] for i in rng.integers(0, len(rows), self.batch)]
            longest = max(len(r) for r in picked)
            ids = torch.full((len(picked), longest), pad, dtype=torch.long)
            mask = torch.zeros((len(picked), longest), dtype=torch.bool)
            for i, r in enumerate(picked):
                ids[i, : len(r)] = torch.tensor(r)
                mask[i, 1: len(r)] = True
            ids, mask = ids.to(self.device), mask.to(self.device)
            logits = net(ids[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, len(VOCAB)), ids[:, 1:].reshape(-1), reduction="none")
            loss = (loss * mask[:, 1:].reshape(-1)).sum() / mask[:, 1:].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            self.history.append(float(loss.detach()))
            if validation and ((step + 1) % EVAL_EVERY == 0 or step + 1 == self.steps):
                self.network = net.eval()
                held = float(np.mean([self.bits(t) for t in validation]))
                net.train()
                self.validation_bits.append((step + 1, held))
                if best is None or held < best[0]:
                    best = (held, copy.deepcopy(net.state_dict()))
        if best is not None:
            net.load_state_dict(best[1])
        self.network = net.eval()
        return self

    @torch.no_grad()
    def bits(self, tree: Tree) -> float:
        """Code length in bits of the prefix string and its end marker."""
        if self.network is None:
            raise RuntimeError("fit first")
        seq = sequence(tree)
        if len(seq) > self.context:
            raise ValueError(f"an expression of {len(seq)} tokens is longer than the context ({self.context})")
        ids = torch.tensor([seq], device=self.device)
        logp = F.log_softmax(self.network(ids[:, :-1]), dim=-1)[0]
        picked = logp.gather(1, ids[0, 1:, None]).squeeze(1)
        return float(-picked.sum() / math.log(2))

    def stored_bytes(self, bits_per_weight: float = 2.0) -> float:
        """Linear weights at ``bits_per_weight`` (ternary) or 2 bytes each (16-bit), the rest at 2 bytes."""
        if self.network is None:
            raise RuntimeError("fit first")
        linear = sum(m.weight.numel() for m in self.network.modules() if isinstance(m, TernaryLinear))
        other = sum(p.numel() for p in self.network.parameters()) - linear
        per = bits_per_weight / 8 if self.ternary else 2.0
        rows = sum(m.weight.shape[0] for m in self.network.modules() if isinstance(m, TernaryLinear))
        return linear * per + 2.0 * other + (2.0 * rows if self.ternary else 0.0)
