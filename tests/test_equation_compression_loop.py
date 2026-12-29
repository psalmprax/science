"""Independent exact/domain counterexamples and end-to-end loop regression."""
import json
from pathlib import Path

import pytest

from apedp_dyn.equation_compression_checker import equivalent
from apedp_dyn.equation_compression_loop import compress, costs, evaluate, neighbours, parse
from apedp_dyn.independent_equation_audit import Expression, load_cases

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(('original', 'candidate'), [
    ('x0*x1+x0*x0', 'x0*(x1+x0)'),
    ('sin(x0)/x1+cos(x0)/x1', '(sin(x0)+cos(x0))/x1'),
    ('0.2*x0**3+0.3*x0**2', 'x0**2*(0.2*x0+0.3)'),
    ('sqrt(x0*x1+x0*x0)', 'sqrt(x0*(x1+x0))'),
    ('0.1*x0+0.2*x0', '0.3*x0'),
])
def test_exact_identities(original, candidate):
    assert equivalent(original, candidate, 2)


@pytest.mark.parametrize(('original', 'candidate'), [
    ('x0/x0', '1'),
    ('0*log(x0)', '0'),
    ('(x0+x1)/(x0+x1)', '1'),
    ('sqrt(x0**2)', 'x0'),
    ('x0**0.5', 'x0'),
    ('sin(x0+x1)', 'sin(x0)+sin(x1)'),
    ('0.3*x0', '0.30000000000000004*x0'),
    ('x0*x1+x0', 'x0*(x1+2)'),
    ('x0', '__import__("os").system("bad")'),
])
def test_reject_values_domains_and_unsupported(original, candidate):
    assert not equivalent(original, candidate, 2)


def test_multi_round_actual_archived_law_and_plateau():
    cases, _ = load_cases(ROOT)
    results = [compress(c['law'], c['inputs']) for c in cases]
    assert len(results) == 247
    assert all(r['plateau'] for r in results)
    assert max(sum(p['accepted'] for p in r['rounds']) for r in results) >= 2
    for result in results:
        assert equivalent(result['source'], result['final'], result['inputs'])
        final = parse(result['final'], result['inputs'])
        for candidate in neighbours(final):
            if costs(candidate)[1] < costs(final)[1]:
                # Current run has no proof-rejected cheaper proposals; this
                # independently checks its measured finite neighbourhood.
                pytest.fail('cheaper neighbour at archived plateau')
        for step in result['rounds']:
            if step['accepted']:
                assert step['after'] < step['before']
                assert equivalent(result['source'], step['expression'], result['inputs'])


def test_memoized_execution_and_invalid_intermediate():
    result = compress('x0*log(x1)+x0*log(x1)+x0**2', 2)
    tree = parse(result['final'], 2)
    ref = Expression(result['source'], 2)
    assert evaluate(tree, (2., 3.)) == pytest.approx(ref((2., 3.)))
    assert str(evaluate(tree, (0., -1.))) == 'nan'


def test_frozen_run_receipt():
    r = json.loads((ROOT / 'benchmarks/equation_compression_loop/receipt.json').read_text())
    s = r['summary']
    assert len(r['rows']) == s['cases'] == s['plateaux'] == s['exact_equivalent'] == 247
    assert s['baseline_tree_ops'] == 2364 and s['baseline_dag_ops'] == 1947
    assert s['final_dag_ops'] == 1874 and s['accepted_rewrites'] == 73
    assert s['negative_coefficient_rejections'] == s['negative_domain_rejections'] == 247
    assert s['high_domain_disagreements'] == s['float_domain_disagreements'] == 0
    assert s['points'] == 6669 and s['finite_pairs'] + s['nonfinite_pairs'] == s['points']


def test_proposal_resource_refusal():
    # Balanced shape exercises the explicit bound, not parser depth rejection.
    def doubling(expr, times):
        return expr if times == 0 else doubling(f'({expr}+{expr})', times - 1)

    with pytest.raises(ValueError, match='resource bound'):
        compress(doubling('x0', 8), 1)
