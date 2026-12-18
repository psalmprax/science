"""Development study: the ternary Track S network against the counting engines, in bits per held-out equation.

Status: audit-only

    python scripts/study_ternary_equation_model.py [--steps 1500] [--width 64] [--layers 2] [--seeds 1] [--device cpu]

NOT a preregistered result. The corpus and folds of ``scripts/study_equation_language.py``
(the 133 formulas of SRBench's ground-truth track, five-fold cross-validation with
its seed), so the numbers compare with that study's record. In each fold, the
unigram and automaton engines, ``TernaryEquationLM`` with ternary weights and the
same network with 16-bit weights are trained on the other four folds; a tenth of
those, drawn with a fixed seed, is set aside, and the network keeps the weights of
the step that coded that tenth in fewest bits. The held-out fold is used for
nothing but the final count. The network's settings are the module's defaults,
fixed before the run; ``--width``, ``--layers`` and ``--seeds`` (networks trained
from more starting points, every one counted) are for the Colab notebook
(``notebooks/mmlm_ternary_equation_colab.ipynb``), where a GPU makes them cheap.

**Not measured:** how early a held-out law appears in a search ordered by the
network (the other study's second question). Scoring every candidate of the search
one tree at a time with a network is too slow on this CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import study_equation_language as sel  # noqa: E402

from apedp_mmlm import equation_language as el  # noqa: E402
from apedp_mmlm.ternary_equation_model import TernaryEquationLM  # noqa: E402

OUT = ROOT / "benchmarks" / "ternary_equation_model_dev_study.json"
VALIDATION_SHARE = 0.1
NAMES = ("unigram", "automaton", "ternary", "16-bit")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    defaults = TernaryEquationLM()
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--width", type=int, default=defaults.width)
    parser.add_argument("--layers", type=int, default=defaults.layers)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rows = sel.corpus()
    order = np.random.default_rng(sel.SEED).permutation(len(rows))
    fold_of = {int(i): k % sel.FOLDS for k, i in enumerate(order)}
    bits: dict[str, list[float]] = {name: [] for name in NAMES}
    stored: dict[str, float] = {}
    chosen_steps: dict[str, list[int]] = {"ternary": [], "16-bit": []}
    started = time.time()
    for fold in range(sel.FOLDS):
        train_index = [i for i in range(len(rows)) if fold_of[i] != fold]
        test = [i for i in range(len(rows)) if fold_of[i] == fold]
        shuffled = np.random.default_rng(fold).permutation(train_index)
        cut = max(1, round(VALIDATION_SHARE * len(shuffled)))
        validation = [rows[int(i)]["tree"] for i in shuffled[:cut]]
        fit_on = [rows[int(i)]["tree"] for i in shuffled[cut:]]
        train = [rows[i]["tree"] for i in train_index]
        counting = {"unigram": el.EquationLanguageModel("unigram").fit(train),
                    "automaton": el.EquationLanguageModel("automaton").fit(train)}
        for i in test:
            for name, model in counting.items():
                bits[name].append(model.bits(rows[i]["tree"]))
        for start in range(args.seeds):
            for name, ternary in (("ternary", True), ("16-bit", False)):
                net = TernaryEquationLM(width=args.width, layers=args.layers, steps=args.steps,
                                        seed=fold + 100 * start, ternary=ternary, device=args.device)
                net.fit(fit_on, validation)
                chosen_steps[name].append(min(net.validation_bits, key=lambda sb: sb[1])[0])
                stored[name] = net.stored_bytes()
                bits[name].extend(net.bits(rows[i]["tree"]) for i in test)
        print(f"fold {fold}: done ({time.time() - started:.0f} s)", flush=True)
    summary = {
        "equations": len(rows),
        "steps": args.steps, "width": args.width, "layers": args.layers, "seeds": args.seeds, "device": args.device,
        "mean_bits_per_held_out_equation": {name: float(np.mean(v)) for name, v in bits.items()},
        "median_bits_per_held_out_equation": {name: float(np.median(v)) for name, v in bits.items()},
        "steps_chosen_on_validation": chosen_steps,
        "network_stored_bytes": stored,
        "seconds": round(time.time() - started, 1),
    }
    args.out.write_text(json.dumps({"status": "development study, not preregistered", "summary": summary,
                                    "bits": bits}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
