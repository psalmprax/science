import shutil,subprocess
from pathlib import Path
p=Path(__file__).with_name('OmegaR6ActualField.lean')
if any(w in p.read_text().split() for w in ('sorry','admit','axiom')):raise SystemExit('unproved declaration')
lean=shutil.which('lean')
if not lean:raise SystemExit('Lean unavailable; kernel NOT checked')
subprocess.run([lean,str(p)],cwd=p.parent,check=True)
print('LEAN_KERNEL_PASS',p.name)
