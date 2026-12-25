"""Generate concrete tensor basis-pair theorems from a compiler-independent
reference polynomial multiplication. Run with both repository packages.
"""
from pathlib import Path
from axiom_gtc.omega_tower_field import tensor
from apedp_dyn.omega_tower_certificate import product
from apedp_dyn.omega_nonlinear_certificate import LEAN_HEADER
from scientia_x.omega_nonlinear_discovery import shortest_path
def generate():
    lines=[LEAN_HEADER.replace('namespace OmegaR2','namespace OmegaR5'),
    'def tensorEntry (ts : List (Nat × Nat × Nat)) (i j : Nat) : Nat :=\n  ts.foldl (fun v t => if bit t.1 i && bit t.2.1 j then v ^^^ t.2.2 else v) 0\n',
    'def cp (a : Bool) (x z : Bool) : Bool × Bool := if a then (z,x) else (x,z)\n',
    'theorem pivot_involution (a x z : Bool) : cp a (cp a x z).1 (cp a x z).2 = (x,z) := by cases a <;> cases x <;> cases z <;> decide\n']
    for d in (2,3,6,12):
        ts=tensor(d)
        lines.append(f'def t{d} : List (Nat × Nat × Nat) := ['+', '.join(f'({a},{b},{c})' for a,b,c in ts)+']')
        for i in range(d):
            for j in range(d):
                lines.append(f'theorem t{d}_{i}_{j} : tensorEntry t{d} {i} {j} = {product(1<<i,1<<j,d)} := by decide')
    inv=(0,1,5,6,7,2,3,4);path=shortest_path(inv)
    g='['+', '.join('.'+o.lower()+' '+' '.join(map(str,q)) for o,*q in path)+']'
    lines.append(f'theorem gf8_inverse : (List.range 8).map (fun x => (run {g} x).1) = {list(inv)} := by decide')
    return '\n'.join(lines)+'\nend OmegaR5\n'
if __name__=='__main__':Path(__file__).with_name('OmegaR5Tower.lean').write_text(generate())
