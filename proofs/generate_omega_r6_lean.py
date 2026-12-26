"""Generate basis-pair theorems for an extracted, actual 24-bit source tensor.
Input model and coordinates must originate from the pinned source extraction.
"""
import json,sys
from pathlib import Path
from axiom_gtc.omega_actual_tower import recover_terms
from scientia_x.omega_field_isotopy import discover
from apedp_dyn.omega_field_isotopy_certificate import verify,verify_terms
def generate(T):
    c=discover(T);verify(T,c);tr=recover_terms(c);verify_terms(T,tr);n=len(T)
    lines=['import Std','namespace OmegaR6','def bit (x i : Nat) : Bool := (x / 2^i) % 2 == 1',
      'def entry (ts : List (Nat × Nat × Nat)) (i j : Nat) : Nat := ts.foldl (fun v t => if bit t.1 i && bit t.2.1 j then v ^^^ t.2.2 else v) 0',
      'def ts : List (Nat × Nat × Nat) := ['+', '.join(f'({a},{b},{z})' for a,b,z in tr)+']']
    for i in range(n):
        for j in range(n):lines.append(f'theorem actual_{i}_{j} : entry ts {i} {j} = {T[i][j]} := by decide')
    lines+=['theorem zero_control (a b t : Bool) (h : a = false) : (t != (a && b)) = t := by cases a <;> cases b <;> cases t <;> simp_all',
      'theorem zero_phase (a b c : Bool) (h : a = false) : (a && b && c) = false := by cases a <;> cases b <;> cases c <;> simp_all',
      'end OmegaR6']
    return '\n'.join(lines)+'\n'
if __name__=='__main__':
    p=Path(sys.argv[1]);T=json.loads(p.read_text())['tensor'];Path(__file__).with_name('OmegaR6ActualField.lean').write_text(generate(T))
