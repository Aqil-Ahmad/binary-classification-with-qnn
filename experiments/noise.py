"""Effect of simulated noise on the trained circuits (trained without noise).

Gate noise uses exact Aer density-matrix simulation, the shot sweep uses Aer
sampling and readout error uses its exact formula (verified in the tests).
Writes results/noise.json and results/noise.csv.
"""
import csv
import time
from concurrent.futures import ProcessPoolExecutor

from common import RESULTS, SEEDS, WORKERS, load_json, save_json

import numpy as np

from qnn import noise
from qnn.circuits import ModelConfig
from qnn.data import Scaler, load_split
from qnn.model import QNN

GATE_LEVELS = {"depolarizing": [0, 0.005, 0.01, 0.02, 0.05, 0.1],
               "amplitude_damping": [0, 0.01, 0.02, 0.05, 0.1]}
READOUT_SYM = [0, 0.02, 0.05, 0.1, 0.2]
READOUT_ASYM = [0, 0.05, 0.1, 0.2, 0.3]  # P(read 0 | 1), with P(read 1 | 0) = 0.02
ASYM_P01 = 0.02
SHOTS = [16, 64, 256, 1024, 4096, 8192]
SHOTS_DEPOL = 0.1  # CNOT error used for the combined shot-noise sweep


def retune(z_val, y_val):
    """Threshold on <Z_0> with the best validation accuracy (closest to 0 on ties)."""
    v = np.sort(z_val)
    candidates = np.concatenate([[0.0], (v[1:] + v[:-1]) / 2])
    scores = [np.mean((z_val > t) == y_val) for t in candidates]
    best = max(scores)
    return min((t for t, s in zip(candidates, scores) if s == best), key=abs)


def record(kind, level, z_val, z_test, split):
    t = retune(z_val, split.y_val)
    return {"kind": kind, "level": level,
            "accuracy": float(np.mean((z_test > 0) == split.y_test)),
            "accuracy_retuned": float(np.mean((z_test > t) == split.y_test)),
            "mean_abs_z": float(np.mean(np.abs(z_test))),
            "class1_rate": float(np.mean(z_test > 0))}


def run(run_data):
    cfg = ModelConfig(**run_data["config"])
    model, theta = QNN(cfg), np.array(run_data["theta"])
    split = load_split(run_data["dataset"], run_data["seed"])
    scaler = Scaler.from_dict(run_data["scaler"])
    val = noise.bound_circuits(model, theta, scaler.transform(split.X_val))
    test = noise.bound_circuits(model, theta, scaler.transform(split.X_test))
    records = []

    for kind, levels in GATE_LEVELS.items():
        for level in levels:
            nm = noise.noise_model(kind, level)
            records.append(record(kind, level, noise.aer_expval(val, model.n, nm),
                                  noise.aer_expval(test, model.n, nm), split))

    z_val, z_test = noise.aer_expval(val, model.n), noise.aer_expval(test, model.n)
    for kind, levels in (("readout_symmetric", READOUT_SYM), ("readout_asymmetric", READOUT_ASYM)):
        for level in levels:
            if level == 0:
                p01 = p10 = 0.0
            else:
                p01, p10 = (level, level) if kind == "readout_symmetric" else (ASYM_P01, level)
            records.append(record(kind, level, noise.apply_readout(z_val, p01, p10),
                                  noise.apply_readout(z_test, p01, p10), split))

    # shot noise alone, then together with strong depolarizing noise, which shrinks
    # <Z_0> and so should need more shots to resolve its sign
    for kind, nm in (("shots", None),
                     ("shots_depolarizing", noise.noise_model("depolarizing", SHOTS_DEPOL))):
        for shots in SHOTS:
            sample = lambda circuits, offset: 2 * noise.aer_sample_zeros(
                circuits, shots, nm, seed=1000 * run_data["seed"] + offset) / shots - 1
            records.append(record(kind, shots, sample(val, 1), sample(test, 2), split))

    meta = {k: run_data[k] for k in ("dataset", "seed", "model")}
    return [{**meta, **r} for r in records]


def main():
    summary = load_json("summary.json")
    wanted = {d: dict.fromkeys([summary["core"], v["best"], v["best_reupload"]])
              for d, v in summary["datasets"].items()}
    jobs = [r for r in load_json("runs.json")
            if r["model"] in wanted[r["dataset"]] and r["seed"] in SEEDS]
    print(f"Noise analysis of {len(jobs)} trained circuits on {WORKERS} processes")
    start = time.perf_counter()
    with ProcessPoolExecutor(WORKERS) as pool:
        records = [r for chunk in pool.map(run, jobs) for r in chunk]
    print(f"  done in {time.perf_counter() - start:.0f}s")

    groups = {}
    for r in records:
        groups.setdefault((r["dataset"], r["model"], r["kind"], r["level"]), []).append(r)
    rows = []
    for (dataset, model, kind, level), items in groups.items():
        row = {"dataset": dataset, "model": model, "kind": kind, "level": level}
        for key in ("accuracy", "accuracy_retuned", "mean_abs_z", "class1_rate"):
            row[key] = float(np.mean([i[key] for i in items]))
        row["accuracy_std"] = float(np.std([i["accuracy"] for i in items]))
        rows.append(row)
    save_json("noise.json", rows)
    with open(RESULTS / "noise.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
