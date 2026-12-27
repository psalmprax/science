"""Generate reproducible Lean certificates for the R11 exploratory evaluation chains.

An arbitrary associative operation with two-sided identity is used, not only
integer multiplication. Proofs establish computed exponents, not optimality.
"""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
HEADER='''import Lean
namespace OmegaR11
def power {A : Type} (mul : A → A → A) (one x : A) : Nat → A
  | 0 => one
  | n+1 => mul (power mul one x n) x

theorem power_add {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (right : ∀ a, mul a one = a) (m n : Nat) :
    mul (power mul one x m) (power mul one x n) = power mul one x (m+n) := by
  induction n with
  | zero => simp [power, right]
  | succ n ih =>
    simp only [power]
    rw [← assoc, ih]
    rfl

theorem combine {A : Type} (mul : A → A → A) (one x : A)
    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))
    (right : ∀ a, mul a one = a)
    {a b : A} {m n : Nat} (ha : a = power mul one x m)
    (hb : b = power mul one x n) :
    mul a b = power mul one x (m+n) := by
  rw [ha, hb, power_add mul one x assoc right]

'''

def generate(rows):
    out=[HEADER]
    seen=set()
    for row in rows:
        exponent=row['exponent']
        if type(exponent) is not int or exponent in seen or not 1<=exponent<=65535:raise ValueError('exponent')
        seen.add(exponent);steps=row['steps'];values=[1]
        if len(steps)>64:raise ValueError('step limit')
        lets=['let v0 := x']
        for k,pair in enumerate(steps,1):
            if len(pair)!=2 or any(type(i) is not int or not 0<=i<k for i in pair):raise ValueError('edge')
            i,j=pair;v=values[i]+values[j]
            if not values[-1]<v<=exponent:raise ValueError('invalid step')
            values.append(v);lets.append(f'let v{k} := mul v{i} v{j}')
        if values[-1]!=exponent:raise ValueError('wrong target')
        out.extend([f'theorem chain_{exponent} {{A : Type}} (mul : A → A → A) (one x : A)',
            '    (assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c))',
            '    (left : ∀ a, mul one a = a) (right : ∀ a, mul a one = a) :',
            '    ('+lets[0],
            *['     '+a for a in lets[1:]], f'     v{len(steps)}) = power mul one x {exponent} := by',
            *['  '+a for a in lets],
            '  have h0 : v0 = power mul one x 1 := by simp [v0, power, left]'])
        for k,(i,j) in enumerate(steps,1):
            out.append(f'  have h{k} : v{k} = power mul one x {values[k]} := combine mul one x assoc right h{i} h{j}')
        out.extend([f'  exact h{len(steps)}',''])
    return '\n'.join(out)+'end OmegaR11\n'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args()
    text=generate(json.loads((ROOT/'omega-r11-chains.json').read_text()))
    dst=ROOT/'OmegaR11Chains.lean'
    if a.check:
        if dst.read_text()!=text:raise SystemExit('R11 chain source differs from input')
    else:dst.write_text(text)
