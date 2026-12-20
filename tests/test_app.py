"""The web server's API, using the saved results."""
import json
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

import app
from qnn.circuits import ModelConfig
from qnn.data import Scaler
from qnn.model import QNN


@pytest.fixture(scope="module")
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get(url, path):
    with urlopen(url + path) as response:
        return response.read()


def test_pages_are_served(url):
    assert b"Quantum Neural Classifier" in get(url, "/")
    assert get(url, "/app.js") and get(url, "/style.css")


def test_saved_models_reproduce_their_reported_accuracy(url):
    boot = json.loads(get(url, "/api/bootstrap"))
    for dataset, data in boot["datasets"].items():
        for model in data["models"]:
            result = app.surface(dataset, model["id"], "none", 0.0, False, 16)
            saved = next(m for m in app.MODELS[dataset] if m["id"] == model["id"])
            assert result["accuracy"] == pytest.approx(saved["test"]["accuracy"])


def test_prediction_and_shots(url):
    boot = json.loads(get(url, "/api/bootstrap"))
    model = boot["datasets"]["circles"]["models"][0]["id"]
    query = f"dataset=circles&model={model}&x1=0.1&x2=0.2&noise=depolarizing&strength=0.05"
    prediction = json.loads(get(url, f"/api/predict?{query}"))
    assert 0 <= prediction["p"] <= 1
    assert sum(prediction["states"]) == pytest.approx(1, abs=1e-3)
    shots = json.loads(get(url, f"/api/shots?{query}&shots=4096"))
    assert shots["class0"] + shots["class1"] == 4096
    assert shots["class1"] / 4096 == pytest.approx(prediction["p"], abs=0.04)


def test_recalibration_recovers_from_biased_readout():
    model = app.SUMMARY["core"]
    args = ("circles", model, "readout_asymmetric", 0.3)
    assert app.surface(*args, True, 16)["accuracy"] > app.surface(*args, False, 16)["accuracy"] + 0.1


@pytest.mark.parametrize("dataset", ["circles", "moons"])
def test_saved_quantum_models_match_qiskit_statevector_estimator(dataset):
    """Verify every saved trained quantum model directly against Qiskit StatevectorEstimator."""
    split = app.SPLITS[dataset]
    for entry in app.MODELS[dataset]:
        if "config" not in entry:
            continue
        qnn = QNN(ModelConfig(**entry["config"]))
        theta = np.array(entry["theta"])
        X_test = Scaler.from_dict(entry["scaler"]).transform(split.X_test)
        z_fast = qnn.expval(theta, X_test)
        z_qiskit = qnn.qiskit_expval(theta, X_test)
        assert np.allclose(z_fast, z_qiskit, atol=1e-10)
        qiskit_acc = float(np.mean(((1 + z_qiskit) / 2 > 0.5) == split.y_test))
        assert qiskit_acc == pytest.approx(entry["test"]["accuracy"])


@pytest.mark.parametrize("path", [
    "/api/predict?dataset=nope&model=logreg&x1=0&x2=0",
    "/api/predict?dataset=circles&model=nope&x1=0&x2=0",
    "/api/predict?dataset=circles&model=logreg&x1=nan&x2=0",
    "/api/shots?dataset=circles&model=logreg&x1=0&x2=0",
])
def test_bad_requests_are_rejected(url, path):
    with pytest.raises(HTTPError) as error:
        get(url, path)
    assert error.value.code == 400


def test_unknown_paths_are_not_served(url):
    for path in ("/results/summary.json", "/../app.py", "/api/other"):
        with pytest.raises(HTTPError) as error:
            get(url, path)
        assert error.value.code == 404
