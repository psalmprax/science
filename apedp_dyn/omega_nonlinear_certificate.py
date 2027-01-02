"""Independent finite certificate checker and Lean proof source generation."""

from collections.abc import Mapping, Sequence
from itertools import combinations
from math import factorial


def check_distances(n: int, dist: Mapping[tuple[int, ...], tuple[int, int]]) -> dict[str, object]:
    if not 1 <= n <= 3:
        raise ValueError("certificate width")
    N = 1 << n
    root = tuple(range(N))
    count = 0
    maximum = (0, 0)
    if len(dist) != factorial(N) or dist.get(root) != (0, 0):
        raise ValueError("incomplete graph")
    # Independently construct involutions by transposing basis states.
    actions = []
    for target in range(n):
        others = [i for i in range(n) if i != target]
        for k in range(min(2, len(others)) + 1):
            for controls in combinations(others, k):
                p = list(range(N))
                for x in range(N):
                    if x & (1 << target) == 0 and all(x & (1 << i) for i in controls):
                        y = x | (1 << target)
                        p[x], p[y] = p[y], p[x]
                actions.append((tuple(p), int(k == 2)))
    for i, j in combinations(range(n), 2):
        p = list(range(N))
        for x in range(N):
            if x & (1 << i) and not x & (1 << j):
                y = x ^ (1 << i) ^ (1 << j)
                p[x], p[y] = p[y], p[x]
        actions.append((tuple(p), 0))
    for perm, d in dist.items():
        if (
            sorted(perm) != list(range(N))
            or type(d) is not tuple
            or len(d) != 2
            or any(type(v) is not int or v < 0 for v in d)
        ):
            raise ValueError("malformed state/cost")
        tight = perm == root
        for a, w in actions:
            q = tuple(a[x] for x in perm)
            c = (d[0] + w, d[1] + 1)
            count += 1
            if q not in dist or dist[q] > c:
                raise ValueError("edge inequality")
            e = dist[q]
            if d == (e[0] + w, e[1] + 1):
                tight = True
        if not tight:
            raise ValueError("no descending witness")
        maximum = max(maximum, d)
    return {
        "states": len(dist),
        "edge_checks": count,
        "maximum_lexicographic_cost": maximum,
        "proved": "optimal permutation Toffoli then primitive gate count in declared graph",
    }


# A separate bit-level semantics in Lean, with no imported candidate truth table.
LEAN_HEADER = """import Std
namespace OmegaR2
inductive Gate where
  | x (a : Nat)
  | cx (a b : Nat)
  | ccx (a b c : Nat)
  | swap (a b : Nat)
  | z (a : Nat)
  | cz (a b : Nat)
  | ccz (a b c : Nat)
  | neg
  deriving Repr
def flip (x a : Nat) : Nat := x ^^^ (2^a)
def bit (x a : Nat) : Bool := (x / (2^a)) % 2 == 1
def applyGate (s : Nat × Bool) (g : Gate) : Nat × Bool :=
  let (x,p) := s
  match g with
  | .x a => (flip x a,p)
  | .cx a b => (if bit x a then flip x b else x,p)
  | .ccx a b c => (if bit x a && bit x b then flip x c else x,p)
  | .swap a b => (if bit x a != bit x b then flip (flip x a) b else x,p)
  | .z a => (x,p != bit x a)
  | .cz a b => (x,p != (bit x a && bit x b))
  | .ccz a b c => (x,p != (bit x a && bit x b && bit x c))
  | .neg => (x,!p)
def run (gs : List Gate) (x : Nat) : Nat × Bool := gs.foldl applyGate (x,false)
"""


def lean_source(
    rewrites: Sequence[tuple[int, Sequence[Sequence[str | int]], Sequence[Sequence[str | int]]]],
) -> str:
    """Generate kernel-checkable goals for *actual* circuits; not a Lean receipt."""
    allowed = {"X": 1, "CX": 2, "CCX": 3, "SWAP": 2, "Z": 1, "CZ": 2, "CCZ": 3, "NEG": 0}
    out = [LEAN_HEADER]

    def render(gs: Sequence[Sequence[str | int]], n: int) -> str:
        gates = []
        for op, *q in gs:
            if (
                not isinstance(op, str)
                or op not in allowed
                or len(q) != allowed[op]
                or len(set(q)) != len(q)
                or any(type(v) is not int or not 0 <= v < n for v in q)
            ):
                raise ValueError("invalid proof gate")
            gates.append("." + op.lower() + (" " + " ".join(map(str, q)) if q else ""))
        return "[" + ", ".join(gates) + "]"

    for i, (n, src, dst) in enumerate(rewrites):
        if not 1 <= n <= 4:
            raise ValueError("proof width")
        a, b = render(src, n), render(dst, n)
        # List equality of concrete evaluations; decide uses kernel reduction.
        out.append(
            f"theorem rewrite_{i} : (List.range {1 << n}).map (run {a}) = (List.range {1 << n}).map (run {b}) := by decide\n"
        )
    return "\n".join(out) + "\nend OmegaR2\n"
