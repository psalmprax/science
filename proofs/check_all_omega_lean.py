"""Reproduce generated sources and run every registered OMEGA Lean file."""
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    targets = tomllib.loads((ROOT / "lakefile.toml").read_text())["defaultTargets"]
    sources = {p.stem for p in ROOT.glob("Omega*.lean")}
    if set(targets) != sources or len(set(targets)) != len(targets):
        raise SystemExit("OMEGA proof coverage mismatch")
    lean = shutil.which("lean")
    if not lean:
        raise SystemExit("Lean unavailable; kernel NOT checked")
    for target in targets:
        p = ROOT / (target + ".lean")
        if re.search(r"\b(?:sorry|admit|axiom)\b", p.read_text()):
            raise SystemExit(f"Unproved declaration in {p.name}")
    subprocess.run([sys.executable, str(ROOT / "generate_omega_r11_lean.py"), "--check"], check=True, cwd=ROOT.parent)
    for checker in ("check_omega_lean.py", "check_omega_r5_lean.py", "check_omega_r6_lean.py"):
        subprocess.run([sys.executable, str(ROOT / checker)], check=True, cwd=ROOT.parent)
    for target in targets:
        if target not in ("OmegaR2Generated", "OmegaR5Tower", "OmegaR6ActualField"):
            subprocess.run([lean, str(ROOT / (target+".lean"))], check=True, cwd=ROOT)
    print("LEAN_KERNEL_PASS", ", ".join(targets))

if __name__ == "__main__":
    main()
