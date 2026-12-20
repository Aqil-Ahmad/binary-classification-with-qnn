"""Gradients, the optimiser, the data pipeline and reproducibility."""
import numpy as np
import pytest

from qnn.circuits import ModelConfig
from qnn.data import N_TEST, N_TRAIN, N_VAL, Scaler, load_split
from qnn.metrics import evaluate
from qnn.train import fit, fit_cobyla, loss_and_grad


def test_parameter_shift_matches_finite_differences(model, sample):
    theta, X = sample
    _, jac = model.expval_and_jacobian(theta, X)
    h = 1e-5
    for k in range(model.cfg.n_params):
        step = np.zeros_like(theta)
        step[k] = h
        numeric = (model.expval(theta + step, X) - model.expval(theta - step, X)) / (2 * h)
        assert np.allclose(jac[:, k], numeric, atol=1e-8)


def test_parameter_shift_matches_literal_shifts_in_qiskit(model, sample):
    theta, X = sample
    _, jac = model.expval_and_jacobian(theta, X)
    for k in (0, model.cfg.n_params - 1):
        step = np.zeros_like(theta)
        step[k] = np.pi / 2
        shifted = (model.qiskit_expval(theta + step, X) - model.qiskit_expval(theta - step, X)) / 2
        assert np.allclose(jac[:, k], shifted, atol=1e-10)


def test_loss_gradient(model, sample):
    theta, X = sample
    y = np.array([0, 1, 0, 1, 1, 0])
    _, grad, _ = loss_and_grad(model, theta, X, y)
    h = 1e-6
    k = 1
    step = np.zeros_like(theta)
    step[k] = h
    numeric = (loss_and_grad(model, theta + step, X, y)[0]
               - loss_and_grad(model, theta - step, X, y)[0]) / (2 * h)
    assert grad[k] == pytest.approx(numeric, abs=1e-6)


@pytest.mark.parametrize("name", ["circles", "moons"])
def test_splits_are_disjoint_balanced_and_reproducible(name):
    s = load_split(name, seed=3)
    assert [len(s.X_train), len(s.X_val), len(s.X_test)] == [N_TRAIN, N_VAL, N_TEST]
    rows = [tuple(r) for X in (s.X_train, s.X_val, s.X_test) for r in X]
    assert len(set(rows)) == len(rows)
    assert s.y_test.mean() == pytest.approx(0.5, abs=0.01)
    assert np.array_equal(s.X_test, load_split(name, seed=3).X_test)


def test_scaler_is_fitted_on_training_data_only():
    train = np.array([[0.0, 10.0], [2.0, 30.0]])
    scaler = Scaler.fit(train, np.pi)
    assert np.allclose(scaler.transform(train), [[-np.pi, -np.pi], [np.pi, np.pi]])
    assert np.allclose(scaler.transform(np.array([[-9.0, 99.0]])), [[-np.pi, np.pi]])  # clipped


def test_training_improves_and_repeats_exactly():
    split = load_split("circles", 0)
    kwargs = dict(seed=0, scales=(np.pi,), restarts=1, epochs=40)
    first = fit(ModelConfig(2, 2), split, **kwargs)
    second = fit(ModelConfig(2, 2), split, **kwargs)
    history = first["history"]["train_loss"]
    assert history[-1] < history[0]
    assert first["theta"] == second["theta"]
    assert first["test"]["accuracy"] > 0.7


def test_cobyla_trains_core_model():
    split = load_split("moons", 0)
    res = fit_cobyla(ModelConfig(2, 2), split, seed=0, s=np.pi, restarts=1, maxiter=120)
    assert res["loss_evaluations"] > 0
    assert res["test"]["accuracy"] > 0.7


def test_evaluate_metrics_bounds_and_confusion():
    y = np.array([0, 0, 1, 1])
    perfect = evaluate(np.array([0.1, 0.2, 0.8, 0.9]), y)
    assert perfect["accuracy"] == 1.0
    assert perfect["f1"] == 1.0
    assert perfect["roc_auc"] == 1.0
    assert perfect["confusion"] == [[2, 0], [0, 2]]
    all_zero = evaluate(np.array([0.1, 0.2, 0.3, 0.4]), y)
    assert all_zero["accuracy"] == 0.5
    assert all_zero["precision"] == 0.0 and all_zero["recall"] == 0.0
