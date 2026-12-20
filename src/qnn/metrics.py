"""Binary-classification metrics."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

EPS = 1e-6


def bce(p: np.ndarray, y: np.ndarray) -> float:
    """Binary cross-entropy with probabilities clipped away from 0 and 1."""
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    """Classification accuracy using the p > 0.5 decision threshold."""
    return float(np.mean((p > 0.5).astype(int) == y))


def evaluate(p: np.ndarray, y: np.ndarray) -> dict:
    """Compute held-out binary classification metrics and 2x2 confusion matrix."""
    pred = (p > 0.5).astype(int)
    return {
        "accuracy": accuracy(p, y),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "loss": bce(p, y),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }
