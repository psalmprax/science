"""Experimental expression compression; never proposes or promotes new laws."""
from __future__ import annotations

import ast
import math
import operator
from fractions import Fraction
from functools import cache

from apedp_dyn.equation_compression_checker import equivalent
from apedp_dyn.independent_equation_audit import Expression

_BINARY = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.Pow: '**'}
_FUNC = {'sin', 'cos', 'exp', 'log', 'sqrt', 'tanh'}
_OPERATORS = {'+': operator.add, '-': operator.sub, '*': operator.mul,
              '/': operator.truediv, '**': math.pow}


def parse(source: str, inputs: int) -> tuple:
    Expression(source, inputs)

    def visit(node):
        if isinstance(node, ast.Constant):
            return ('constant', ast.get_source_segment(source, node))
        if isinstance(node, ast.Name):
            return ('input', node.id)
        if isinstance(node, ast.BinOp):
            return (_BINARY[type(node.op)], visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            return ('neg' if isinstance(node.op, ast.USub) else 'pos', visit(node.operand))
        return (node.func.id, visit(node.args[0]))

    return visit(ast.parse(source, mode='eval').body)


def render(tree: tuple) -> str:
    op = tree[0]
    if op in {'constant', 'input'}:
        return tree[1]
    if op in _OPERATORS:
        return f'({render(tree[1])}{op}{render(tree[2])})'
    if op in {'neg', 'pos'}:
        return f"({'-' if op == 'neg' else '+'}{render(tree[1])})"
    return f'{op}({render(tree[1])})'


def _children(tree):
    return () if tree[0] in {'constant', 'input'} else tree[1:]


def costs(tree: tuple) -> tuple[int, int]:
    """Unshared source operation count and structurally unique DAG operation count."""
    seen = set()

    def count(t):
        children = _children(t)
        if not children:
            return 0
        seen.add(t)
        return 1 + sum(count(c) for c in children)

    total = count(tree)
    return total, len(seen)


def _factors(tree):
    if tree[0] == '*':
        return _factors(tree[1]) + _factors(tree[2])
    if tree[0] == '**' and tree[2][0] == 'constant':
        n = Fraction(tree[2][1])
        if n.denominator == 1 and 1 <= n <= 8:
            return [tree[1]] * int(n)
    return [tree]


def _product(factors):
    if not factors:
        return ('constant', '1')
    head, *rest = factors
    for n in rest:
        head = ('*', head, n)
    return head


def _terms(tree, sign=1):
    if tree[0] in {'+', '-'}:
        return _terms(tree[1], sign) + _terms(tree[2], sign if tree[0] == '+' else -sign)
    return [(tree, sign)]


def _sum(terms):
    (head, sign), *rest = terms
    if sign == -1:
        head = ('neg', head)
    for term, sign in rest:
        head = ('+' if sign == 1 else '-', head, term)
    return head


def neighbours(tree: tuple) -> set[tuple]:
    """Finite one-edge neighbourhood: pairwise common-factor or denominator merge.

    Each proposal changes one additive subtree by merging two terms; descendants
    can also be rewritten. No CAS heuristics or data-dependent fitting.
    """
    out = set()
    if tree[0] in {'+', '-'}:
        terms = _terms(tree)
        for i, (left, lsign) in enumerate(terms):
            for j in range(i + 1, len(terms)):
                right, rsign = terms[j]
                if left[0] == right[0] == '/' and left[2] == right[2]:
                    inner = _sum([(left[1], 1), (right[1], rsign * lsign)])
                    merged = (('/', inner, left[2]), lsign)
                    out.add(_sum([*terms[:i], merged, *terms[i + 1:j], *terms[j + 1:]]))
                a, b = _factors(left), _factors(right)
                for factor in set(a).intersection(b):
                    aa, bb = a.copy(), b.copy()
                    aa.remove(factor)
                    bb.remove(factor)
                    inner = _sum([(_product(aa), 1), (_product(bb), rsign * lsign)])
                    merged = (('*', factor, inner), lsign)
                    out.add(_sum([*terms[:i], merged, *terms[i + 1:j], *terms[j + 1:]]))
    for i, node in enumerate(_children(tree), 1):
        for changed in neighbours(node):
            out.add((*tree[:i], changed, *tree[i + 1:]))
    return out


def compress(source: str, inputs: int) -> dict:
    root = parse(source, inputs)
    current = root
    receipt = {'source': source, 'inputs': inputs, 'baseline_tree_ops': costs(root)[0],
               'baseline_dag_ops': costs(root)[1], 'rounds': []}
    # Integer costs strictly decrease, bounding the number of accepted moves.
    for _ in range(costs(root)[1] + 1):
        tree_cost, current_cost = costs(current)
        if tree_cost > 192:
            raise ValueError('proposal neighbourhood resource bound; no plateau claim')
        candidates = sorted(neighbours(current), key=render)
        cheaper = [(costs(x)[1], render(x), x) for x in candidates if costs(x)[1] < current_cost]
        cheaper.sort(key=lambda v: (v[0], v[1]))
        proven = [(cost, expr, x) for cost, expr, x in cheaper if equivalent(source, expr, inputs)]
        row = {'before': current_cost, 'neighbours': len(candidates), 'cheaper': len(cheaper),
               'proven_cheaper': len(proven), 'rejected_cheaper': len(cheaper) - len(proven)}
        if not proven:
            row.update({'after': current_cost, 'accepted': False, 'reason': 'finite_neighbourhood_plateau'})
            receipt['rounds'].append(row)
            break
        cost, expr, current = proven[0]
        row.update({'after': cost, 'accepted': True, 'expression': expr})
        receipt['rounds'].append(row)
    final = render(current)
    if not equivalent(source, final, inputs):
        raise ValueError('final exact verification failed')
    receipt.update({'final': final, 'final_tree_ops': costs(current)[0], 'final_dag_ops': costs(current)[1],
                    'plateau': not receipt['rounds'][-1]['accepted']})
    return receipt


def evaluate(tree: tuple, row: tuple[float, ...]) -> float:
    """Lazy memoized DAG, checks every intermediate as the archived evaluator does."""
    @cache
    def run(node):
        op = node[0]
        if op == 'constant':
            value = float(node[1])
        elif op == 'input':
            index = int(node[1][1:])
            if index >= len(row):
                raise ValueError('missing input')
            value = row[index]
        elif op in _OPERATORS:
            value = _OPERATORS[op](run(node[1]), run(node[2]))
        elif op == 'neg':
            value = -run(node[1])
        elif op == 'pos':
            value = +run(node[1])
        elif op in _FUNC:
            value = getattr(math, op)(run(node[1]))
        else:
            raise ValueError('unknown DAG opcode')
        if not math.isfinite(value):
            raise ArithmeticError('nonfinite intermediate')
        return value

    try:
        return run(tree)
    except (ArithmeticError, ValueError, TypeError):
        return math.nan
