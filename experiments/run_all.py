"""Reproduce everything: training, noise analysis, figures (and a local report, if any)."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["experiments/main.py", "experiments/noise.py", "experiments/figures.py",
         "report/build_report.py"]

for step in STEPS:
    if not (ROOT / step).exists():  # the report sources are kept out of the repository
        continue
    start = time.time()
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, str(ROOT / step)], check=True)
    print(f"--- {time.time() - start:.0f}s", flush=True)
