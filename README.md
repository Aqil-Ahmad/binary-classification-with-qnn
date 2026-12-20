# Binary Classification with a Quantum Neural Network

**CS 420 — Introduction to Quantum Computing · Design Project 2**

- **Group members:** Aqil Ahmad (`454880`), Muhammad Abdullah Waqar (`458785`), Mian Muhammad Umair Naeem (`479984`), Muhammad Zuraiz (`481961`)
- **Instructor:** Ms. Madiha Khalid

A family of 2–4-qubit variational quantum circuits (Qiskit 2.x) classifies two-dimensional nonlinear data (`circles` and `moons`), is benchmarked against parameter-matched classical baselines, and is evaluated under six simulated hardware noise regimes in Qiskit Aer.

## Run the live demo

```bash
uv sync
uv run python app.py        # opens http://127.0.0.1:8420
```

Pre-trained parameters and metrics are included in `results/`, so the demo launches immediately with live decision boundaries, live Qiskit Aer shot-based measurement, live SVG circuit inspection, and interactive noise + threshold recalibration.

## Reproduce everything (tests, training, noise, figures, LaTeX PDFs)

```bash
uv run pytest                            # 76 automated verification checks
uv run python experiments/run_all.py     # training, Aer noise sweeps, figures, LaTeX report & slides
```

The full experiment pipeline takes ~3 minutes on a multi-core laptop (note that `experiments/noise.py` and `experiments/figures.py` read `results/runs.json` created by `experiments/main.py`). On macOS, prefix long runs with `caffeinate -i`.

## Headline Results (held-out test accuracy, mean ± std over 5 seeds)

| Model | Parameters | Circles | Moons |
|---|---:|---:|---:|
| QNN core (`q2-L2-linear`) | 9 | 89.2% ± 3.3% | 86.8% ± 2.6% |
| QNN best (`q4-L4-linear`) | 33 | 99.5% ± 0.4% | 91.5% ± 1.8% |
| QNN re-uploading (`q2-L4-linear-reup`, extension) | 17 | 99.3% ± 0.5% | 97.8% ± 1.2% |
| Logistic regression | 3 | 46.6% ± 1.3% | 88.2% ± 2.0% |
| Neural network, 2 hidden (`tanh`) | 9 | 73.9% ± 1.8% | 93.2% ± 5.9% |
| Neural network, 4 hidden (`tanh`) | 17 | 97.8% ± 1.0% | 97.5% ± 1.2% |

- **COBYLA vs. parameter-shift Adam (`q2-L2-linear`):** COBYLA reaches 84.2% (`circles`) and 86.7% (`moons`) in ~1,800 loss evaluations (3 starts), compared with Adam's 89.2% / 86.8%.
- **Noise & mitigation (Qiskit Aer):** Exact density-matrix accuracy changes by `<0.4` pp up to 10% CNOT depolarizing error, but signal attenuation (`mean |<Z_0>|` drops ~70% on 12-CNOT circuits) degrades low-shot accuracy unless circuits stay shallow (`q2-L4-linear-reup` uses only 4 CNOTs). Under 30% asymmetric readout error, core `circles` accuracy drops from 89.2% to 60.3%, and validation-set threshold recalibration recovers it to **90.5%**.

## Assumptions and Simulator Limitations

- All quantum circuits, density matrices, and shots run on classical simulators (compiled NumPy verified to `1e-10` against Qiskit `StatevectorEstimator`, plus Qiskit Aer); no real QPU hardware is used.
- **No quantum advantage is claimed:** small 2–4-qubit circuits on synthetic 2D datasets are matched by a 17-parameter classical MLP.
- Gate noise acts at the logical `{RY, RZ, CX}` level (`p_1q = 0.1 * p_2q`, virtual noiseless `RZ`) during inference only; $T_2$ dephasing, crosstalk, drift, and noise-aware training are not modeled.

## Repository Layout

| Path | Contents |
|---|---|
| `src/qnn/` | Datasets & scaling, Qiskit circuits, compiled simulator & parameter-shift gradients, Adam/COBYLA training, classical baselines, Aer & Kraus noise models |
| `experiments/` | Multi-seed training (`main.py`), Aer noise sweeps (`noise.py`), Matplotlib/Qiskit figure generator (`figures.py`), full pipeline (`run_all.py`) |
| `tests/` | 76 automated checks against Qiskit `StatevectorEstimator`, Qiskit Aer, finite differences, Fourier theory, CNOT non-cancellation, and web API |
| `report/` | LaTeX sources (`report_template.tex`, `presentation_template.tex`) and automated builder (`build_report.py`) generating the technical report and Beamer slides PDFs |
| `app.py`, `web/` | Local interactive demonstration web app |
| `results/` | Saved metrics (`summary.json`, `noise.json`, `models.json`) and generated CSVs/figures |
