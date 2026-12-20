"""Classical optimisation loop: our own Adam, plus COBYLA for comparison."""
import time

import numpy as np
from scipy.optimize import minimize

from .circuits import ModelConfig
from .data import SCALES, Scaler, Split
from .metrics import EPS, accuracy, bce, evaluate
from .model import QNN

EPOCHS, LEARNING_RATE, RESTARTS = 200, 0.1, 3


def loss_and_grad(model: QNN, theta: np.ndarray, X: np.ndarray, y: np.ndarray):
    """Cross-entropy, its gradient (chain rule over parameter shift) and probabilities."""
    z, jac = model.expval_and_jacobian(theta, X)
    p = (1 + z) / 2
    q = np.clip(p, EPS, 1 - EPS)
    dloss_dp = (q - y) / (q * (1 - q)) / len(y)
    return bce(p, y), (dloss_dp / 2) @ jac, p


def adam(model, theta, X, y, X_val, y_val, epochs=EPOCHS, lr=LEARNING_RATE,
         beta1=0.9, beta2=0.999):
    """Full-batch Adam. Returns the parameters with the lowest validation loss."""
    theta = np.array(theta, dtype=float)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = (np.inf, theta.copy(), 0)
    for epoch in range(1, epochs + 1):
        loss, grad, p = loss_and_grad(model, theta, X, y)
        p_val = model.predict_proba(theta, X_val)
        val_loss = bce(p_val, y_val)
        history["train_loss"].append(loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(accuracy(p, y))
        history["val_acc"].append(accuracy(p_val, y_val))
        if val_loss < best[0]:
            best = (val_loss, theta.copy(), epoch)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad**2
        theta = theta - lr * (m / (1 - beta1**epoch)) / (np.sqrt(v / (1 - beta2**epoch)) + 1e-8)
    return best[1], best[0], best[2], history


def initial_theta(cfg: ModelConfig, seed: int, restart: int) -> np.ndarray:
    """Reproducible uniform initial angles in [-pi, pi] for a (seed, restart) pair."""
    return np.random.default_rng([seed, restart]).uniform(-np.pi, np.pi, cfg.n_params)


def fit(cfg: ModelConfig, split: Split, seed: int, scales=SCALES, restarts=RESTARTS,
        epochs=EPOCHS) -> dict:
    """Train with every input scale and random start; select on validation loss only."""
    model = QNN(cfg)
    start = time.perf_counter()
    best = None
    for s in scales:
        scaler = Scaler.fit(split.X_train, s)
        X, X_val = scaler.transform(split.X_train), scaler.transform(split.X_val)
        for r in range(restarts):
            theta, val_loss, epoch, history = adam(
                model, initial_theta(cfg, seed, r), X, split.y_train, X_val, split.y_val,
                epochs=epochs,
            )
            if best is None or val_loss < best["val_loss"]:
                best = {"theta": theta, "val_loss": val_loss, "best_epoch": epoch,
                        "history": history, "scaler": scaler}
    seconds = time.perf_counter() - start
    scaler, theta = best["scaler"], best["theta"]
    p_train = model.predict_proba(theta, scaler.transform(split.X_train))
    p_val = model.predict_proba(theta, scaler.transform(split.X_val))
    p_test = model.predict_proba(theta, scaler.transform(split.X_test))
    return {
        "theta": theta.tolist(),
        "scaler": scaler.to_dict(),
        "best_epoch": best["best_epoch"],
        "history": best["history"],
        "train_accuracy": accuracy(p_train, split.y_train),
        "val_accuracy": accuracy(p_val, split.y_val),
        "val_loss": best["val_loss"],
        "test": evaluate(p_test, split.y_test),
        "train_seconds": seconds,
    }


def fit_cobyla(cfg: ModelConfig, split: Split, seed: int, s: float, restarts=RESTARTS,
               maxiter=600) -> dict:
    """Gradient-free comparison using the same starting points as Adam."""
    model = QNN(cfg)
    scaler = Scaler.fit(split.X_train, s)
    X, X_val = scaler.transform(split.X_train), scaler.transform(split.X_val)
    best, evaluations = None, 0
    for r in range(restarts):
        res = minimize(lambda t: bce(model.predict_proba(t, X), split.y_train),
                       initial_theta(cfg, seed, r), method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 1.0})
        evaluations += res.nfev
        val_loss = bce(model.predict_proba(res.x, X_val), split.y_val)
        if best is None or val_loss < best[0]:
            best = (val_loss, res.x)
    p_test = model.predict_proba(best[1], scaler.transform(split.X_test))
    return {"test": evaluate(p_test, split.y_test), "loss_evaluations": evaluations}
