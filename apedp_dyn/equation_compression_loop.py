"""Experimental expression compression; never proposes or promotes new laws."""
from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from typing import TypeAlias, TypedDict

from apedp_dyn.equation_compression_checker import equivalent
from apedp_dyn.independent_equation_audit import Expression

_BINARY: dict[type[ast.operator], str] = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/', ast.Pow: '**'}
_FUNC: dict[str, Callable[[float], float]] = {
    'sin': math.sin, 'cos': math.cos, 'exp': math.exp,
    'log': math.log, 'sqrt': math.sqrt, 'tanh': math.tanh,
}
_OPERATORS: dict[str, Callable[[float, float], float]] = {'+': operator.add, '-': operator.sub, '*': operator.mul,
              '/': operator.truediv, '**': math.pow}


Leaf: TypeAlias = tuple[str, str]
Unary: TypeAlias = tuple[str, "Tree"]
Binary: TypeAlias = tuple[str, "Tree", "Tree"]
Tree: TypeAlias = Leaf | Unary | Binary
Term: TypeAlias = tuple[Tree, int]


class _RoundFields(TypedDict):
    before: int
    after: int
    neighbours: int
    cheaper: int
    proven_cheaper: int
    rejected_cheaper: int
    accepted: bool


class RoundReceipt(_RoundFields, total=False):
    reason: str
    expression: str


class CompressionReceipt(TypedDict):
    source: str
    inputs: int
    baseline_tree_ops: int
    baseline_dag_ops: int
    rounds: list[RoundReceipt]
    final: str
    final_tree_ops: int
    final_dag_ops: int
    plateau: bool


def parse(source: str, inputs: int) -> Tree:
    Expression(source, inputs)

    def visit(node: ast.expr) -> Tree:
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(source, node)
            if token is None:
                raise ValueError('missing constant source token')
            return ('constant', token)
        if isinstance(node, ast.Name):
            return ('input', node.id)
        if isinstance(node, ast.BinOp):
            return (_BINARY[type(node.op)], visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            return ('neg' if isinstance(node.op, ast.USub) else 'pos', visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            return (node.func.id, visit(node.args[0]))
        raise ValueError('unsupported expression node')

    return visit(ast.parse(source, mode='eval').body)


def render(tree: Tree) -> str:
    op = tree[0]
    if len(tree) == 3:
        return f'({render(tree[1])}{op}{render(tree[2])})'
    argument = tree[1]
    if isinstance(argument, str):
        return argument
    if op in {'neg', 'pos'}:
        return f"({'-' if op == 'neg' else '+'}{render(argument)})"
    return f'{op}({render(argument)})'


def _children(tree: Tree) -> tuple[Tree, ...]:
    if len(tree) == 3:
        return tree[1], tree[2]
    argument = tree[1]
    return () if isinstance(argument, str) else (argument,)


def costs(tree: Tree) -> tuple[int, int]:
    """Unshared source operation count and structurally unique DAG operation count."""
    seen: set[Tree] = set()

    def count(t: Tree) -> int:
        children = _children(t)
        if not children:
            return 0
        seen.add(t)
        return 1 + sum(count(c) for c in children)

    total = count(tree)
    return total, len(seen)


def _factors(tree: Tree) -> list[Tree]:
    if len(tree) == 3:
        if tree[0] == '*':
            return _factors(tree[1]) + _factors(tree[2])
        exponent = tree[2]
        if tree[0] == '**' and len(exponent) == 2 and exponent[0] == 'constant' and isinstance(exponent[1], str):
            n = Fraction(exponent[1])
            if n.denominator == 1 and 1 <= n <= 8:
                return [tree[1]] * int(n)
    return [tree]


def _product(factors: list[Tree]) -> Tree:
    if not factors:
        return ('constant', '1')
    head, *rest = factors
    for n in rest:
        head = ('*', head, n)
    return head


def _terms(tree: Tree, sign: int = 1) -> list[Term]:
    if len(tree) == 3 and tree[0] in {'+', '-'}:
        return _terms(tree[1], sign) + _terms(tree[2], sign if tree[0] == '+' else -sign)
    return [(tree, sign)]


def _sum(terms: list[Term]) -> Tree:
    (head, sign), *rest = terms
    if sign == -1:
        head = ('neg', head)
    for term, sign in rest:
        head = ('+' if sign == 1 else '-', head, term)
    return head


def neighbours(tree: Tree) -> set[Tree]:
    """Finite one-edge neighbourhood: pairwise common-factor or denominator merge.

    Each proposal changes one additive subtree by merging two terms; descendants
    can also be rewritten. No CAS heuristics or data-dependent fitting.
    """
    out: set[Tree] = set()
    if tree[0] in {'+', '-'}:
        terms = _terms(tree)
        for i, (left, lsign) in enumerate(terms):
            for j in range(i + 1, len(terms)):
                right, rsign = terms[j]
                if len(left) == len(right) == 3 and left[0] == right[0] == '/' and left[2] == right[2]:
                    inner = _sum([(left[1], 1), (right[1], rsign * lsign)])
                    merged: Term = (('/', inner, left[2]), lsign)
                    out.add(_sum([*terms[:i], merged, *terms[i + 1:j], *terms[j + 1:]]))
                a, b = _factors(left), _factors(right)
                for factor in set(a).intersection(b):
                    aa, bb = a.copy(), b.copy()
                    aa.remove(factor)
                    bb.remove(factor)
                    inner = _sum([(_product(aa), 1), (_product(bb), rsign * lsign)])
                    merged = (('*', factor, inner), lsign)
                    out.add(_sum([*terms[:i], merged, *terms[i + 1:j], *terms[j + 1:]]))
    op = tree[0]
    if len(tree) == 3:
        out.update((op, changed, tree[2]) for changed in neighbours(tree[1]))
        out.update((op, tree[1], changed) for changed in neighbours(tree[2]))
    elif not isinstance(tree[1], str):
        out.update((op, changed) for changed in neighbours(tree[1]))
    return out


def compress(source: str, inputs: int) -> CompressionReceipt:
    root = parse(source, inputs)
    current = root
    rounds: list[RoundReceipt] = []
    # Integer costs strictly decrease, bounding the number of accepted moves.
    for _ in range(costs(root)[1] + 1):
        tree_cost, current_cost = costs(current)
        if tree_cost > 192:
            raise ValueError('proposal neighbourhood resource bound; no plateau claim')
        candidates = sorted(neighbours(current), key=render)
        cheaper = [(costs(x)[1], render(x), x) for x in candidates if costs(x)[1] < current_cost]
        cheaper.sort(key=lambda v: (v[0], v[1]))
        proven = [(cost, expr, x) for cost, expr, x in cheaper if equivalent(source, expr, inputs)]
        row: RoundReceipt = {'before': current_cost, 'neighbours': len(candidates), 'cheaper': len(cheaper),
                             'proven_cheaper': len(proven), 'rejected_cheaper': len(cheaper) - len(proven),
                             'after': current_cost, 'accepted': False}
        if not proven:
            row['reason'] = 'finite_neighbourhood_plateau'
            rounds.append(row)
            break
        cost, expr, current = proven[0]
        row['after'] = cost
        row['accepted'] = True
        row['expression'] = expr
        rounds.append(row)
    final = render(current)
    if not equivalent(source, final, inputs):
        raise ValueError('final exact verification failed')
    return {'source': source, 'inputs': inputs, 'baseline_tree_ops': costs(root)[0],
            'baseline_dag_ops': costs(root)[1], 'rounds': rounds, 'final': final,
            'final_tree_ops': costs(current)[0], 'final_dag_ops': costs(current)[1],
            'plateau': not rounds[-1]['accepted']}


def evaluate(tree: Tree, row: tuple[float, ...]) -> float:
    """Lazy memoized DAG, checks every intermediate as the archived evaluator does."""
    @cache
    def run(node: Tree) -> float:
        op = node[0]
        if len(node) == 3:
            if op not in _OPERATORS:
                raise ValueError('unknown binary DAG opcode')
            value = _OPERATORS[op](run(node[1]), run(node[2]))
        else:
            argument = node[1]
            if isinstance(argument, str):
                if op == 'constant':
                    value = float(argument)
                elif op == 'input':
                    index = int(argument[1:])
                    if index >= len(row):
                        raise ValueError('missing input')
                    value = row[index]
                else:
                    raise ValueError('unknown leaf DAG opcode')
            elif op == 'neg':
                value = -run(argument)
            elif op == 'pos':
                value = +run(argument)
            elif op in _FUNC:
                value = _FUNC[op](run(argument))
            else:
                raise ValueError('unknown unary DAG opcode')
        if not math.isfinite(value):
            raise ArithmeticError('nonfinite intermediate')
        return value

    try:
        return run(tree)
    except (ArithmeticError, ValueError, TypeError):
        return math.nan
