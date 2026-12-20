"""Every figure used in the report, drawn from the saved results."""
from common import FIGURES, load_json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from qiskit import ClassicalRegister

from qnn.baselines import BASELINES, predict_from_weights
from qnn.circuits import ModelConfig, build_circuit
from qnn.data import DATASET_NAMES, Scaler, load_split, make_dataset
from qnn.model import QNN

CLASS = ("#257de0", "#f47230")  # class 0, class 1
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
ROLE_COLOR = {"core": SERIES[0], "best": SERIES[1], "reupload": SERIES[2]}
ROLE_MARKER = {"core": "o", "best": "s", "reupload": "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
FIELD = LinearSegmentedColormap.from_list("field", [CLASS[0], "#f4f4f4", CLASS[1]])

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "axes.titlesize": 10,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
})

SUMMARY = load_json("summary.json")
MODELS = load_json("models.json")
RUNS = load_json("runs.json")
NOISE = load_json("noise.json")


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def datasets():
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    for ax, name in zip(axes, DATASET_NAMES):
        X, y = make_dataset(name, 0)
        for c, marker in enumerate("os"):
            ax.scatter(*X[y == c].T, s=11, c=CLASS[c], marker=marker, edgecolors="white",
                       linewidths=0.4, label=f"class {c}")
        ax.set(title=name.capitalize(), xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
    save(fig, "datasets")


def circuits():
    style = {
        "backgroundcolor": "#ffffff",
        "displaycolor": {
            "ry": ("#cce3fd", INK),
            "rz": ("#fde3d3", INK),
            "cx": ("#257de0", "#ffffff"),
            "measure": ("#2b3142", "#ffffff"),
        },
    }
    drawings = {
        "circuit_core": ModelConfig(2, 2, "linear"),
        "circuit_best": ModelConfig(4, 2, "linear"),
        "circuit_reupload": ModelConfig(2, 2, "linear", reupload=True),
        **{f"entangle_{e}": ModelConfig(4, 1, e) for e in ("none", "linear", "ring", "full")},
    }
    for name, cfg in drawings.items():
        qc, _, _ = build_circuit(cfg)
        qc.add_register(ClassicalRegister(1, "c"))
        qc.measure(0, 0)
        fig = qc.draw("mpl", style=style, fold=24, scale=0.8)
        fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def probability(entry, X_scaled):
    if "weights" in entry:
        return predict_from_weights(entry["weights"], X_scaled)
    model = QNN(ModelConfig(**entry["config"]))
    return model.predict_proba(np.array(entry["theta"]), X_scaled)


def boundaries():
    for name in DATASET_NAMES:
        split = load_split(name, 0)
        entries = list(MODELS[name])
        lo, hi = split.X_train.min(0) - 0.2, split.X_train.max(0) + 0.2
        xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 180), np.linspace(lo[1], hi[1], 180))
        grid = np.c_[xx.ravel(), yy.ravel()]
        fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.8), sharex=True, sharey=True)
        for ax, entry in zip(axes.flat, entries):
            p = probability(entry, Scaler.from_dict(entry["scaler"]).transform(grid))
            p = p.reshape(xx.shape)
            mesh = ax.pcolormesh(xx, yy, p, cmap=FIELD, vmin=0, vmax=1, rasterized=True,
                                 alpha=0.75)
            ax.contour(xx, yy, p, levels=[0.5], colors=INK, linewidths=1.4)
            for c, marker in enumerate("os"):
                ax.scatter(*split.X_test[split.y_test == c].T, s=9, c=CLASS[c], marker=marker,
                           edgecolors="white", linewidths=0.4)
            ax.set_title(f"{entry['label']}\ntest accuracy {entry['test']['accuracy']:.1%}",
                         fontsize=8.5)
        for ax in axes[1]:
            ax.set_xlabel("$x_1$")
        for ax in axes[:, 0]:
            ax.set_ylabel("$x_2$")
        for ax in axes.flat[len(entries):]:
            ax.axis("off")
        fig.colorbar(mesh, ax=axes, shrink=0.6, label="p(class 1)")
        save(fig, f"boundaries_{name}")


def headline(name):
    return [e for e in MODELS[name] if e["role"] != "classical"]


def learning_curves():
    for name in DATASET_NAMES:
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
        epochs = np.arange(1, 201)
        for entry in headline(name):
            runs = [r for r in RUNS if r["dataset"] == name and r["model"] == entry["id"]]
            for ax, metric in zip(axes, ("loss", "acc")):
                for split, style in (("train", "-"), ("val", "--")):
                    values = np.array([r["history"][f"{split}_{metric}"] for r in runs])
                    mean, std = values.mean(0), values.std(0)
                    color = ROLE_COLOR[entry["role"]]
                    ax.plot(epochs, mean, style, color=color, linewidth=1.6,
                            label=f"{entry['label']}, {split}")
                    if split == "val":
                        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.10)
        axes[0].set(title="Cross-entropy loss", xlabel="epoch")
        axes[1].set(title="Accuracy", xlabel="epoch")
        for ax in axes:
            ax.grid(axis="y")
        axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=3, fontsize=7.5)
        save(fig, f"learning_{name}")


def confusion():
    fig, axes = plt.subplots(2, 6, figsize=(9.6, 4.6))
    for row, name in enumerate(DATASET_NAMES):
        entries = list(MODELS[name])
        for ax, entry in zip(axes[row], entries):
            m = np.array(SUMMARY["datasets"][name]["models"][entry["id"]]["confusion"])
            share = m / m.sum(1, keepdims=True)
            ax.imshow(share, cmap=LinearSegmentedColormap.from_list("b", ["#f7fbff", "#1b64be"]),
                      vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center",
                            fontsize=8, color="white" if share[i, j] > 0.55 else INK)
            ax.set(xticks=[0, 1], yticks=[0, 1])
            ax.set_title(entry["label"].replace(" (", "\n("), fontsize=7.5, pad=6)
        axes[row][0].set_ylabel(f"{name.capitalize()}\ntrue class")
        for ax in axes[row][len(entries):]:
            ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("predicted")
    fig.tight_layout(h_pad=2.8, w_pad=0.8)
    save(fig, "confusion")


def accuracy(name, key):
    a = SUMMARY["datasets"][name]["models"][key]["accuracy"]
    return a["mean"], a["std"]


def layers():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3), sharey=True)
    series = [("2 qubits", "q2-L{}-linear", SERIES[0], "o"),
              ("4 qubits", "q4-L{}-linear", SERIES[1], "s"),
              ("2 qubits, re-uploading", "q2-L{}-linear-reup", SERIES[2], "^")]
    for ax, name in zip(axes, DATASET_NAMES):
        for offset, (label, key, color, marker) in enumerate(series):
            stats = np.array([accuracy(name, key.format(L)) for L in (1, 2, 3, 4)])
            upper = np.minimum(stats[:, 1], 1.0 - stats[:, 0])
            ax.errorbar(np.arange(1, 5) + 0.05 * (offset - 1), stats[:, 0], [stats[:, 1], upper],
                        color=color, marker=marker, markersize=6, capsize=3, label=label)
        ax.set(title=name.capitalize(), xlabel="layers", xticks=[1, 2, 3, 4], ylim=(0.48, 1.03))
        ax.grid(axis="y")
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=3)
    save(fig, "layers")


def entanglement():
    patterns = ("none", "linear", "ring", "full")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3), sharey=True)
    for ax, name in zip(axes, DATASET_NAMES):
        for offset, (n, color) in enumerate(((3, SERIES[0]), (4, SERIES[1]))):
            stats = np.array([accuracy(name, f"q{n}-L2-{e}") for e in patterns])
            x = np.arange(4) + (offset - 0.5) * 0.36
            ax.bar(x, stats[:, 0], 0.33, yerr=stats[:, 1], color=color, label=f"{n} qubits",
                   error_kw={"elinewidth": 1, "capsize": 2, "ecolor": MUTED})
        ax.set(title=name.capitalize(), xticks=range(4), xticklabels=patterns, ylim=(0, 1.05))
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2)
    save(fig, "entanglement")


def noise_series(name, key, kind, field="accuracy"):
    rows = sorted((r for r in NOISE if (r["dataset"], r["model"], r["kind"]) == (name, key, kind)),
                  key=lambda r: r["level"])
    return [r["level"] for r in rows], [r[field] for r in rows]


def noise_figures():
    panels = [("depolarizing", "Depolarizing", "CNOT error probability"),
              ("amplitude_damping", "Amplitude damping", "damping per CNOT"),
              ("shots", "Finite shots", "shots"),
              ("readout_symmetric", "Readout, symmetric", "flip probability"),
              ("readout_asymmetric", "Readout, asymmetric", "P(read 0 | true 1)"),
              ("shots_depolarizing", "Shots + 10% depolarizing", "shots")]
    for name in DATASET_NAMES:
        fig, axes = plt.subplots(2, 3, figsize=(8.4, 5), sharey=True)
        for ax, (kind, title, xlabel) in zip(axes.flat, panels):
            for entry in headline(name):
                style = dict(color=ROLE_COLOR[entry["role"]], marker=ROLE_MARKER[entry["role"]],
                             markersize=4.5, linewidth=1.6)
                ax.plot(*noise_series(name, entry["id"], kind), label=entry["label"], **style)
                if kind == "readout_asymmetric":
                    ax.plot(*noise_series(name, entry["id"], kind, "accuracy_retuned"), ":",
                            color=style["color"], linewidth=1.6,
                            label=f"{entry['label']}, re-tuned threshold")
            ax.set(title=title, xlabel=xlabel)
            ax.grid(axis="y")
            if "shots" in kind:
                ax.set_xscale("log")
                ax.set_xticks([16, 64, 256, 1024, 8192], ["16", "64", "256", "1k", "8k"])
                ax.minorticks_off()
        axes[0, 0].set_ylabel("test accuracy")
        axes[1, 0].set_ylabel("test accuracy")
        handles, labels = axes[1, 1].get_legend_handles_labels()
        fig.tight_layout()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=3)
        save(fig, f"noise_{name}")

    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), sharey=True)
    for row, name in zip(axes, DATASET_NAMES):
        for ax, (kind, title, xlabel) in zip(row, panels[:2]):
            for entry in headline(name):
                ax.plot(*noise_series(name, entry["id"], kind, "mean_abs_z"),
                        color=ROLE_COLOR[entry["role"]], marker=ROLE_MARKER[entry["role"]],
                        markersize=4.5, label=entry["label"])
            ax.set(title=f"{name.capitalize()}: {title.lower()}", xlabel=xlabel)
            ax.grid(axis="y")
        row[0].set_ylabel(r"mean $|\langle Z_0\rangle|$")
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.01), ncol=3)
    save(fig, "noise_signal")


def params_comparison():
    """Test accuracy versus trainable parameter count for QNN families and classical baselines."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), sharey=True)
    q_groups = [
        ("QNN 2q (linear)", [f"q2-L{L}-linear" for L in (1, 2, 3, 4)], SERIES[0], "o", "-"),
        ("QNN 4q (linear)", [f"q4-L{L}-linear" for L in (1, 2, 3, 4)], SERIES[1], "s", "-"),
        ("QNN 2q (re-upload)", [f"q2-L{L}-linear-reup" for L in (1, 2, 3, 4)], SERIES[2], "^", "-"),
    ]
    c_keys = ("logreg", "mlp2", "mlp4")
    for ax, name in zip(axes, DATASET_NAMES):
        for label, keys, color, marker, ls in q_groups:
            xs = [SUMMARY["info"][k]["params"] for k in keys]
            stats = np.array([accuracy(name, k) for k in keys])
            upper = np.minimum(stats[:, 1], 1.0 - stats[:, 0])
            ax.errorbar(xs, stats[:, 0], [stats[:, 1], upper], color=color, marker=marker,
                        linestyle=ls, markersize=5.5, capsize=2.5, linewidth=1.6, label=label)
        c_xs = [BASELINES[k][1] for k in c_keys]
        c_stats = np.array([accuracy(name, k) for k in c_keys])
        c_upper = np.minimum(c_stats[:, 1], 1.0 - c_stats[:, 0])
        ax.errorbar(c_xs, c_stats[:, 0], [c_stats[:, 1], c_upper], color=INK, marker="D",
                    linestyle="--", markersize=5.5, capsize=2.5, linewidth=1.5,
                    label="Classical (LogReg / MLP)")
        ax.set(title=name.capitalize(), xlabel="trainable parameters", xlim=(0, 36), ylim=(0.42, 1.03))
        ax.grid(axis="y")
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, fontsize=8)
    save(fig, "params_vs_acc")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for draw in (datasets, circuits, boundaries, learning_curves, confusion, layers,
                 entanglement, params_comparison, noise_figures):
        draw()
    print(f"Wrote {len(list(FIGURES.glob('*.png')))} figures to {FIGURES}")


if __name__ == "__main__":
    main()
