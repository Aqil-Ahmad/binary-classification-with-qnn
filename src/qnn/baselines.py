"""Classical baselines: logistic regression and small neural networks.

They get the same splits, input scales, number of restarts and validation-based
selection as the quantum model.
"""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from .data import SCALES, Scaler, Split
from .metrics import accuracy, bce, evaluate

# name -> (hidden units, trainable parameters). 2-h-1 networks have 4h + 1 parameters.
BASELINES = {"logreg": (0, 3), "mlp2": (2, 9), "mlp4": (4, 17)}
LABELS = {"logreg": "Logistic regression", "mlp2": "Neural net (2 hidden)",
          "mlp4": "Neural net (4 hidden)"}


def _candidates(name: str, restarts: int, seed: int):
    hidden, _ = BASELINES[name]
    if not hidden:
        yield LogisticRegression()
        return
    for r in range(restarts):
        yield MLPClassifier((hidden,), activation="tanh", solver="lbfgs", alpha=1e-4,
                            max_iter=3000, random_state=100 * seed + r)


def fit_baseline(name: str, split: Split, seed: int, restarts: int = 3) -> dict:
    """Fit a classical baseline across both input scales and restarts; select on validation loss."""
    best = None
    for s in SCALES:
        scaler = Scaler.fit(split.X_train, s)
        X, X_val = scaler.transform(split.X_train), scaler.transform(split.X_val)
        for clf in _candidates(name, restarts, seed):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf.fit(X, split.y_train)
            val_loss = bce(clf.predict_proba(X_val)[:, 1], split.y_val)
            if best is None or val_loss < best[0]:
                best = (val_loss, clf, scaler)
    val_loss, clf, scaler = best
    proba = lambda Z: clf.predict_proba(scaler.transform(Z))[:, 1]
    if BASELINES[name][0]:
        weights = {"coefs": [c.tolist() for c in clf.coefs_],
                   "intercepts": [b.tolist() for b in clf.intercepts_]}
    else:
        weights = {"coefs": [clf.coef_.T.tolist()], "intercepts": [clf.intercept_.tolist()]}
    return {
        "weights": weights,
        "scaler": scaler.to_dict(),
        "train_accuracy": accuracy(proba(split.X_train), split.y_train),
        "val_accuracy": accuracy(proba(split.X_val), split.y_val),
        "val_loss": val_loss,
        "test": evaluate(proba(split.X_test), split.y_test),
    }


def predict_from_weights(weights: dict, X_scaled: np.ndarray) -> np.ndarray:
    """p(class 1) from saved weights (tanh hidden layers, sigmoid output)."""
    a = X_scaled
    layers = list(zip(weights["coefs"], weights["intercepts"]))
    for i, (w, b) in enumerate(layers):
        a = a @ np.array(w) + np.array(b)
        if i < len(layers) - 1:
            a = np.tanh(a)
    return 1 / (1 + np.exp(-a[:, 0]))
