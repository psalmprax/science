"""Regenerate proof statements from the committed rulebook, then run Lean.
A missing executable is a failure, never a proof pass.
Run from the root of science: python proofs/check_omega_lean.py.
"""
import json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from apedp_dyn.omega_nonlinear_certificate import lean_source

rules=json.loads((ROOT/'omega-r2-rules.json').read_text())['rules']
source=ROOT/'OmegaR2Generated.lean'
if source.read_text()!=lean_source(rules):
    raise SystemExit('Generated source does not match the rulebook')
lean=shutil.which('lean')
if not lean:
    raise SystemExit('Lean executable unavailable; kernel NOT checked')
subprocess.run([lean,'--version'],cwd=ROOT,check=True)
subprocess.run([lean,str(source)],cwd=ROOT,check=True)
print(f'Kernel checked {len(rules)} exact finite signed-permutation theorems')
