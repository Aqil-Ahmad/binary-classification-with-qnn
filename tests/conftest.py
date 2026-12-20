import numpy as np
import pytest

from qnn.circuits import ModelConfig
from qnn.model import QNN

CONFIGS = [
    ModelConfig(2, 2, "linear"),
    ModelConfig(3, 2, "ring"),
    ModelConfig(4, 2, "full"),
    ModelConfig(2, 3, "linear", reupload=True),
]


@pytest.fixture(params=CONFIGS, ids=lambda c: c.key)
def model(request):
    return QNN(request.param)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def sample(model, rng):
    theta = rng.uniform(-np.pi, np.pi, model.cfg.n_params)
    X = rng.uniform(-np.pi, np.pi, (6, 2))
    return theta, X
