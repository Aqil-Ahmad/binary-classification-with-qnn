"""Shared settings. Import this before NumPy so worker processes stay single-threaded."""
import json
import os
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SEEDS = range(5)
WORKERS = max(1, (os.cpu_count() or 2) - 1)


def save_json(name: str, data) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, separators=(",", ":")))


def load_json(name: str):
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(
            f"Missing {path}. Run `uv run python experiments/run_all.py` first to generate all results."
        )
    return json.loads(path.read_text())
