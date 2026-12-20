"""Train every quantum configuration and classical baseline on both datasets.

Writes results/{runs,summary,models}.json and results/{main,architecture}.csv.
"""
import csv
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from common import RESULTS, SEEDS, WORKERS, save_json

import numpy as np

from qnn.baselines import BASELINES, LABELS, fit_baseline
from qnn.circuits import ModelConfig, circuit_resources
from qnn.data import DATASET_NAMES, load_split
from qnn.model import QNN
from qnn.train import fit, fit_cobyla

CORE = ModelConfig(2, 2, "linear")

LAYER_SWEEP = [ModelConfig(n, L, "linear") for n in (2, 4) for L in (1, 2, 3, 4)]
QUBIT_SWEEP = [ModelConfig(n, 2, "linear") for n in (2, 3, 4)]
ENTANGLEMENT_SWEEP = [ModelConfig(n, 2, e) for n in (3, 4) for e in ("none", "linear", "ring", "full")]
REUPLOAD_SWEEP = [ModelConfig(2, L, "linear", reupload=True) for L in (1, 2, 3, 4)]
CONFIGS = list(dict.fromkeys([CORE, *LAYER_SWEEP, *QUBIT_SWEEP, *ENTANGLEMENT_SWEEP,
                              *REUPLOAD_SWEEP]))


def run_quantum(dataset, seed, cfg):
    result = fit(cfg, load_split(dataset, seed), seed)
    result["history"] = {k: [round(v, 4) for v in vals] for k, vals in result["history"].items()}
    return {"dataset": dataset, "seed": seed, "model": cfg.key, "config": cfg.to_dict(), **result}


def run_baseline(dataset, seed, name):
    result = fit_baseline(name, load_split(dataset, seed), seed)
    return {"dataset": dataset, "seed": seed, "model": name, **result}


def run_cobyla(dataset, seed, s):
    return {"dataset": dataset, "seed": seed, **fit_cobyla(CORE, load_split(dataset, seed), seed, s)}


def parallel(pool, jobs):
    futures = [pool.submit(fn, *args) for fn, *args in jobs]
    start = time.perf_counter()
    for i, _ in enumerate(as_completed(futures), 1):
        if i % 25 == 0 or i == len(futures):
            print(f"  {i}/{len(futures)} runs, {time.perf_counter() - start:.0f}s", flush=True)
    return [f.result() for f in futures]


def mean_std(values):
    return {"mean": float(np.mean(values)), "std": float(np.std(values))}


def aggregate(runs):
    keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
    out = {k: mean_std([r["test"][k] for r in runs]) for k in keys}
    out["val_accuracy"] = mean_std([r["val_accuracy"] for r in runs])
    out["val_loss"] = mean_std([r["val_loss"] for r in runs])
    out["train_accuracy"] = mean_std([r["train_accuracy"] for r in runs])
    out["confusion"] = np.sum([r["test"]["confusion"] for r in runs], axis=0).tolist()
    if "train_seconds" in runs[0]:
        out["train_seconds"] = mean_std([r["train_seconds"] for r in runs])
    return out


def select(summary, keys):
    """Highest mean validation accuracy, ties broken by lower validation loss."""
    return max(keys, key=lambda k: (round(summary[k]["val_accuracy"]["mean"], 6),
                                    -summary[k]["val_loss"]["mean"]))


def main():
    print(f"Training {len(CONFIGS)} circuits and {len(BASELINES)} baselines on {WORKERS} processes")
    with ProcessPoolExecutor(WORKERS) as pool:
        quantum = parallel(pool, [(run_quantum, d, s, c) for c in CONFIGS
                                  for d in DATASET_NAMES for s in SEEDS])
        classical = parallel(pool, [(run_baseline, d, s, n) for n in BASELINES
                                    for d in DATASET_NAMES for s in SEEDS])
        core_scale = {(r["dataset"], r["seed"]): r["scaler"]["s"] for r in quantum
                      if r["model"] == CORE.key}
        cobyla = parallel(pool, [(run_cobyla, d, s, core_scale[d, s])
                                 for d in DATASET_NAMES for s in SEEDS])
    runs = quantum + classical

    info = {}
    for cfg in CONFIGS:
        info[cfg.key] = {"config": cfg.to_dict(), "params": cfg.n_params,
                         "effective_params": QNN(cfg).effective_params(),
                         **circuit_resources(cfg)}

    summary = {"info": info, "core": CORE.key, "seeds": len(SEEDS), "datasets": {}}
    standard = [c.key for c in CONFIGS if not c.reupload]
    reupload = [c.key for c in REUPLOAD_SWEEP]
    for dataset in DATASET_NAMES:
        by_model = {}
        for key in [c.key for c in CONFIGS] + list(BASELINES):
            by_model[key] = aggregate([r for r in runs
                                       if r["dataset"] == dataset and r["model"] == key])
        mine = [r for r in cobyla if r["dataset"] == dataset]
        summary["datasets"][dataset] = {
            "models": by_model,
            "best": select(by_model, standard),
            "best_reupload": select(by_model, reupload),
            "cobyla": {"accuracy": mean_std([r["test"]["accuracy"] for r in mine]),
                       "loss_evaluations": float(np.mean([r["loss_evaluations"] for r in mine]))},
        }

    save_json("runs.json", runs)
    save_json("summary.json", summary)
    save_models(runs, summary)
    write_tables(summary)
    for dataset, d in summary["datasets"].items():
        print(f"\n{dataset}: best={d['best']}, best re-upload={d['best_reupload']}")
        for key in dict.fromkeys([summary["core"], d["best"], d["best_reupload"], *BASELINES]):
            a = d["models"][key]["accuracy"]
            print(f"  {key:22s} test accuracy {a['mean']:.3f} ± {a['std']:.3f}")


def model_roles(summary, dataset):
    """Models shown in figures and the app, as (role, key, label)."""
    d = summary["datasets"][dataset]
    roles = [("core", summary["core"], "QNN core (2 qubits)"),
             ("best", d["best"], "QNN best"),
             ("reupload", d["best_reupload"], "QNN re-uploading")]
    if d["best"] == summary["core"]:
        roles.pop(1)
    return roles + [("classical", k, LABELS[k]) for k in ("logreg", "mlp2", "mlp4")]


def save_models(runs, summary):
    """Seed-0 parameters of the headline models, used by the web app."""
    models = {}
    for dataset in DATASET_NAMES:
        models[dataset] = []
        for role, key, label in model_roles(summary, dataset):
            run = next(r for r in runs
                       if (r["dataset"], r["model"], r["seed"]) == (dataset, key, 0))
            keep = ("config", "theta", "weights", "scaler", "test", "history")
            models[dataset].append({"id": key, "role": role, "label": label,
                                    **{k: run[k] for k in keep if k in run}})
    save_json("models.json", models)


def write_tables(summary):
    header = ["dataset", "model", "params", "effective_params", "test_accuracy", "std",
              "precision", "recall", "f1", "roc_auc", "val_accuracy", "depth", "cnots",
              "transpiled_depth", "transpiled_cnots", "train_seconds"]
    rows_main, rows_arch = [], []
    for dataset, d in summary["datasets"].items():
        headline = [key for _, key, _ in model_roles(summary, dataset)]
        for key, m in d["models"].items():
            info = summary["info"].get(key, {"params": BASELINES.get(key, (0, ""))[1]})
            row = [dataset, key, info["params"], info.get("effective_params", ""),
                   round(m["accuracy"]["mean"], 4), round(m["accuracy"]["std"], 4),
                   *[round(m[k]["mean"], 4) for k in ("precision", "recall", "f1", "roc_auc",
                                                      "val_accuracy")],
                   *[info.get(k, "") for k in ("depth", "cnots", "transpiled_depth",
                                               "transpiled_cnots")],
                   round(m["train_seconds"]["mean"], 2) if "train_seconds" in m else ""]
            if key in headline:
                rows_main.append(row)
            if key in summary["info"]:
                rows_arch.append(row)
    for name, rows in (("main.csv", rows_main), ("architecture.csv", rows_arch)):
        with open(RESULTS / name, "w", newline="") as f:
            csv.writer(f).writerows([header, *rows])


if __name__ == "__main__":
    main()
