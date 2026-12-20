"""Noisy simulation: Aer agreement, readout formula and shot convergence."""
import numpy as np
import pytest

from qnn import noise
from qnn.baselines import BASELINES, fit_baseline, predict_from_weights
from qnn.data import Scaler, load_split


def test_zero_noise_aer_matches_statevector(model, sample):
    theta, X = sample
    circuits = noise.bound_circuits(model, theta, X)
    assert np.allclose(noise.aer_expval(circuits, model.n), model.expval(theta, X), atol=1e-10)


@pytest.mark.parametrize("kind", noise.GATE_NOISE)
def test_fast_noisy_simulation_matches_aer(model, sample, kind):
    theta, X = sample
    aer = noise.aer_expval(noise.bound_circuits(model, theta, X), model.n,
                           noise.noise_model(kind, 0.07))
    assert np.allclose(noise.fast_expval(model, theta, X, kind, 0.07), aer, atol=1e-9)


def test_depolarizing_noise_shrinks_the_signal(model, sample):
    theta, X = sample
    clean = np.abs(model.expval(theta, X)).mean()
    noisy = np.abs(noise.fast_expval(model, theta, X, "depolarizing", 0.2)).mean()
    assert noisy < clean


def test_readout_formula_matches_aer_sampling(model, sample):
    theta, X = sample
    p01, p10, shots = 0.05, 0.2, 200_000
    zeros = noise.aer_sample_zeros(noise.bound_circuits(model, theta, X), shots,
                                   noise.noise_model(readout=(p01, p10)))
    expected = noise.apply_readout(model.expval(theta, X), p01, p10)
    assert np.allclose(2 * zeros / shots - 1, expected, atol=0.01)


def test_shot_estimates_converge(model, sample):
    theta, X = sample
    circuits = noise.bound_circuits(model, theta, X)
    exact = model.predict_proba(theta, X)
    zeros = noise.aer_sample_zeros(circuits, 100_000)
    assert np.allclose(zeros / 100_000, exact, atol=0.01)


@pytest.mark.parametrize("name", list(BASELINES))
def test_saved_baseline_weights_reproduce_the_model(name):
    split = load_split("moons", 0)
    result = fit_baseline(name, split, seed=0, restarts=1)
    scaler = Scaler.from_dict(result["scaler"])
    p = predict_from_weights(result["weights"], scaler.transform(split.X_test))
    assert np.mean((p > 0.5) == split.y_test) == pytest.approx(result["test"]["accuracy"])
