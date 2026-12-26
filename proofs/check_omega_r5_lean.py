"""Fail closed unless the actual Lean executable accepts every theorem."""
import shutil,subprocess
from pathlib import Path
p=Path(__file__).with_name('OmegaR5Tower.lean')
s=p.read_text()
if any(w in s.split() for w in ('sorry','admit','axiom')):raise SystemExit('unproved declaration')
lean=shutil.which('lean')
if not lean:raise SystemExit('Lean executable unavailable; kernel verification NOT performed')
subprocess.run([lean,str(p)],check=True,cwd=p.parent)
print('LEAN_KERNEL_PASS',p.name)
