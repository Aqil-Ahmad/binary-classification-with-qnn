# Binary classification with a quantum neural network

CS 420, Project 2. A small variational quantum circuit (Qiskit) classifies 2D points,
is compared with classical baselines and is tested under simulated noise.

## Run the demo

```bash
uv sync
uv run python app.py        # opens http://127.0.0.1:8420
```

The results are included, so nothing needs to be trained first.
[`uv`](https://docs.astral.sh/uv/) installs Python 3.12 and the pinned packages.

## Reproduce everything

```bash
uv run pytest
uv run python experiments/run_all.py    # training, noise analysis, figures
```

The full run takes a few minutes on an 8-core laptop. On a Mac, prefix it with
`caffeinate -i` so the machine does not sleep part-way through.

## Results (test accuracy, mean of 5 seeds)

| Model | Parameters | Circles | Moons |
|---|---|---|---|
| QNN, 2 qubits, 2 layers | 9 | 89.2% | 86.8% |
| QNN, 4 qubits, 4 layers | 33 | 99.5% | 91.5% |
| QNN, 2 qubits, 4 layers, data re-uploading (extension) | 17 | 99.3% | 97.8% |
| Logistic regression | 3 | 46.6% | 88.2% |
| Neural network, 2 hidden units | 9 | 73.9% | 93.1% |
| Neural network, 4 hidden units | 17 | 98.2% | 97.1% |

No quantum advantage is claimed: a small classical network does about as well.

## Layout

| Path | Contents |
|---|---|
| `src/qnn/` | data, circuits, simulator and gradients, training, baselines, noise |
| `experiments/` | training, noise analysis, figures, `run_all.py` |
| `tests/` | checks against Qiskit, Aer, finite differences and theory |
| `app.py`, `web/` | the demo web app |
| `results/` | metrics and trained parameters used by the web app |

Figures and CSV tables are written to `results/` by the full run and are not committed.
