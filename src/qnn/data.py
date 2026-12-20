"""Datasets, stratified splits and input scaling."""
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_circles, make_moons
from sklearn.model_selection import train_test_split

N_TRAIN, N_VAL, N_TEST = 200, 100, 200
N_SAMPLES = N_TRAIN + N_VAL + N_TEST
DATASET_NAMES = ("circles", "moons")
SCALES = (np.pi / 2, np.pi)  # candidate input ranges [-s, s], chosen on validation data


@dataclass(frozen=True)
class Split:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def make_dataset(name: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a balanced two-class 2D dataset with N_SAMPLES points."""
    if name == "circles":
        return make_circles(N_SAMPLES, noise=0.1, factor=0.5, random_state=seed)
    if name == "moons":
        return make_moons(N_SAMPLES, noise=0.15, random_state=seed)
    raise ValueError(f"unknown dataset: {name}")


def load_split(name: str, seed: int) -> Split:
    """Stratified train / validation / test split of the unscaled data."""
    X, y = make_dataset(name, seed)
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=N_TEST, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=N_VAL, stratify=y_rest, random_state=seed
    )
    return Split(X_train, y_train, X_val, y_val, X_test, y_test)


@dataclass(frozen=True)
class Scaler:
    """Min-max scaling of each feature to [-s, s], fitted on training data only."""

    lo: np.ndarray
    hi: np.ndarray
    s: float

    @classmethod
    def fit(cls, X_train: np.ndarray, s: float) -> "Scaler":
        """Fit min-max bounds on training features for target range [-s, s]."""
        return cls(X_train.min(axis=0), X_train.max(axis=0), float(s))

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale features to [-s, s], clipping unseen points outside train bounds."""
        unit = (np.asarray(X, dtype=float) - self.lo) / (self.hi - self.lo)
        return np.clip(2 * unit - 1, -1, 1) * self.s

    def to_dict(self) -> dict:
        """Serialize scaler bounds and target angle range to JSON-safe dict."""
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist(), "s": self.s}

    @classmethod
    def from_dict(cls, d: dict) -> "Scaler":
        """Reconstruct a fitted Scaler from a serialized dictionary."""
        return cls(np.array(d["lo"]), np.array(d["hi"]), d["s"])
