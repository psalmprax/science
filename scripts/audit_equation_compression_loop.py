#!/usr/bin/env python3
"""Run/replay experimental exact-expression compression of 247 frozen H4 reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from apedp_dyn.equation_compression_checker import equivalent
from apedp_dyn.equation_compression_loop import compress, evaluate, parse
from apedp_dyn.independent_equation_audit import PINS, Expression, load_cases

ROOT = Path(__file__).resolve().parents[1]
SEED_TAG = 'apedp-equation-compression-loop-v1'


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def numerical_check(source, candidate, inputs, key):
    rng = random.Random(int(digest([SEED_TAG, key]), 16))
    rows = [tuple(rng.uniform(lo, hi) for _ in range(inputs))
            for lo, hi in [(1., 5.), (.01, 10.), (-2., 2.)] for _ in range(8)]
    rows.extend([tuple([0.] * inputs), tuple([1e-8] * inputs), tuple([-1e-8] * inputs)])
    baseline, converted = Expression(source, inputs), Expression(candidate, inputs)
    dag = parse(candidate, inputs)
    result = {'points': len(rows), 'finite_pairs': 0, 'nonfinite_pairs': 0,
              'high_domain_disagreements': 0, 'float_domain_disagreements': 0,
              'max_high_scaled_difference': 0., 'max_float_scaled_difference': 0.}
    for row in rows:
        a, b = baseline.high(row), converted.high(row)
        c, d = baseline(row), evaluate(dag, row)
        for left, right, mode in [(a, b, 'high'), (c, d, 'float')]:
            if math.isfinite(left) != math.isfinite(right):
                result[f'{mode}_domain_disagreements'] += 1
            elif math.isfinite(left):
                result[f'max_{mode}_scaled_difference'] = max(
                    result[f'max_{mode}_scaled_difference'], abs(left-right)/max(1., abs(left), abs(right)))
                if mode == 'high':
                    result['finite_pairs'] += 1
            elif mode == 'high':
                result['nonfinite_pairs'] += 1
    return result


def run() -> dict:
    cases, coverage = load_cases(ROOT)
    rows = []
    # No truth label, source truth or confirmation data reaches the optimizer.
    for case in cases:
        source, n, key = case['law'], case['inputs'], case['problem_key']
        item = compress(source, n)
        item['problem_key'] = key
        item['exact'] = equivalent(source, item['final'], n)
        item['coefficient_offset_control_rejected'] = not equivalent(source, f'({item["final"]})+1', n)
        item['domain_hole_control_rejected'] = not equivalent(source, f'({item["final"]})+(x0/x0)-1', n)
        item['numerical'] = numerical_check(source, item['final'], n, key)
        rows.append(item)
    summary = {k: sum(row[k] for row in rows) for k in ('baseline_tree_ops', 'baseline_dag_ops', 'final_tree_ops', 'final_dag_ops')}
    summary.update({'cases': len(rows), 'plateaux': sum(r['plateau'] for r in rows),
                    'exact_equivalent': sum(r['exact'] for r in rows),
                    'strictly_improved_dag': sum(r['final_dag_ops'] < r['baseline_dag_ops'] for r in rows),
                    'strictly_improved_vs_tree': sum(r['final_dag_ops'] < r['baseline_tree_ops'] for r in rows),
                    'accepted_rewrites': sum(p['accepted'] for r in rows for p in r['rounds']),
                    'explored_neighbours': sum(p['neighbours'] for r in rows for p in r['rounds']),
                    'rejected_cheaper': sum(p['rejected_cheaper'] for r in rows for p in r['rounds']),
                    'maximum_accepted_rounds': max(sum(p['accepted'] for p in r['rounds']) for r in rows),
                    'negative_coefficient_rejections': sum(r['coefficient_offset_control_rejected'] for r in rows),
                    'negative_domain_rejections': sum(r['domain_hole_control_rejected'] for r in rows)})
    for k in rows[0]['numerical']:
        values = [row['numerical'][k] for row in rows]
        summary[k] = max(values) if k.startswith('max_') else sum(values)
    return {'status': 'AUDIT_ONLY_EXACT_REAL_COMPRESSION', 'coverage': coverage, 'pinned_sources': PINS,
            'baseline_identity': digest([[r['problem_key'], r['inputs'], r['source']] for r in rows]),
            'final_identity': digest([[r['problem_key'], r['inputs'], r['final']] for r in rows]),
            'plateau_criterion': 'No strictly cheaper independently proven expression among all one-subtree pairwise common-factor/denominator moves; positive integer powers 1..8 decomposable while proposing; measured cost is structurally distinct scalar arithmetic/function nodes; maximum accepted rounds bounded by the initial DAG cost.',
            'limitations': ['Synthetic archived reports; compression preserves even wrong formulas; not new law discovery.', 'Exact real arithmetic proof, floating and finite numerical probes only; does not establish a floating-point universal error bound.', 'No runtime or memory acceleration claimed from operation counts.', 'Conservative opaque-atom domain preservation, limited grammar and proof resource caps; finite neighbourhood plateau is not a global optimum.', 'No production or referee changes.'],
            'summary': summary, 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', type=Path)
    group.add_argument('--verify', type=Path)
    args = parser.parse_args()
    receipt = run()
    if args.out:
        args.out.write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + '\n')
    elif json.loads(args.verify.read_bytes()) != receipt:
        raise SystemExit('receipt replay disagrees')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
