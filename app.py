"""Live demo: a small local web server for the trained classifiers.

    uv run python app.py            # then open http://127.0.0.1:8420

It loads the saved parameters from results/, so nothing is trained here.
"""
import argparse
import json
import threading
import webbrowser
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from qnn import noise
from qnn.baselines import BASELINES, predict_from_weights
from qnn.circuits import ModelConfig
from qnn.data import DATASET_NAMES, Scaler, load_split
from qnn.model import QNN

ROOT = Path(__file__).resolve().parent
PAGES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         "/app.js": ("app.js", "text/javascript")}
NOISE_KINDS = ("none", "depolarizing", "amplitude_damping", "readout_asymmetric")
ASYM_P01 = 0.02  # matches the noise experiment
LOCK = threading.Lock()


def read_results(name):
    path = ROOT / "results" / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: uv run python experiments/run_all.py")
    return json.loads(path.read_text())


SUMMARY = read_results("summary.json")
MODELS = read_results("models.json")
NOISE = read_results("noise.json")
SPLITS = {name: load_split(name, 0) for name in DATASET_NAMES}


@lru_cache(maxsize=None)
def get_model(dataset, model_id):
    entry = next(e for e in MODELS[dataset] if e["id"] == model_id)
    qnn = None if model_id in BASELINES else QNN(ModelConfig(**entry["config"]))
    return entry, qnn, Scaler.from_dict(entry["scaler"])


def expval(dataset, model_id, X_raw, kind, strength):
    """2 p(class 1) - 1 for raw inputs, under the chosen noise."""
    entry, qnn, scaler = get_model(dataset, model_id)
    X = scaler.transform(X_raw)
    if qnn is None:  # classical models are not affected by quantum noise
        return 2 * predict_from_weights(entry["weights"], X) - 1
    theta = np.array(entry["theta"])
    if kind == "readout_asymmetric" and strength > 0:
        return noise.apply_readout(qnn.expval(theta, X), ASYM_P01, strength)
    return noise.fast_expval(qnn, theta, X, kind if kind in noise.GATE_NOISE else None, strength)


@lru_cache(maxsize=256)
def surface(dataset, model_id, kind, strength, recalibrate, res):
    split = SPLITS[dataset]
    lo, hi = extent(dataset)
    xs, ys = np.linspace(lo[0], hi[0], res), np.linspace(lo[1], hi[1], res)
    grid = np.array([(x, y) for y in ys for x in xs])
    z = expval(dataset, model_id, grid, kind, strength)
    z_test = expval(dataset, model_id, split.X_test, kind, strength)
    cut = 0.0
    if recalibrate:
        z_val = expval(dataset, model_id, split.X_val, kind, strength)
        v = np.sort(z_val)
        candidates = np.concatenate([[0.0], (v[1:] + v[:-1]) / 2])
        scores = [np.mean((z_val > t) == split.y_val) for t in candidates]
        cut = float(min((t for t, s in zip(candidates, scores) if s == max(scores)), key=abs))
    return {
        "res": res,
        "p": np.round((1 + z) / 2, 4).tolist(),
        "test_p": np.round((1 + z_test) / 2, 4).tolist(),
        "cut": (1 + cut) / 2,
        "accuracy": float(np.mean((z_test > cut) == split.y_test)),
        "signal": float(np.mean(np.abs(z_test))),
    }


def extent(dataset):
    X = np.vstack([SPLITS[dataset].X_train, SPLITS[dataset].X_test])
    lo, hi = X.min(0), X.max(0)
    center, half = (lo + hi) / 2, (hi - lo).max() / 2 * 1.12  # square window
    return center - half, center + half


def predict(dataset, model_id, x, kind, strength):
    entry, qnn, scaler = get_model(dataset, model_id)
    X = np.array([x])
    out = {
        "p": float((1 + expval(dataset, model_id, X, kind, strength)[0]) / 2),
        "ideal": float((1 + expval(dataset, model_id, X, "none", 0)[0]) / 2),
        "angles": scaler.transform(X)[0].tolist(),
    }
    if qnn is not None:
        state = qnn.states(np.array(entry["theta"]), scaler.transform(X))[0]
        out["states"] = (np.abs(state) ** 2).round(5).tolist()
    return out


def sample_shots(dataset, model_id, x, kind, strength, shots, seed):
    """Real shot-based simulation on Qiskit Aer."""
    entry, qnn, scaler = get_model(dataset, model_id)
    if qnn is None:
        raise ValueError("shots apply to quantum models only")
    circuits = noise.bound_circuits(qnn, np.array(entry["theta"]), scaler.transform(np.array([x])))
    if kind == "readout_asymmetric":
        model = noise.noise_model(readout=(ASYM_P01, strength)) if strength > 0 else None
    else:
        model = noise.noise_model(kind if kind != "none" else None, strength)
    zeros = int(noise.aer_sample_zeros(circuits, shots, model, seed=seed)[0])
    return {"shots": shots, "class1": zeros, "class0": shots - zeros}


def bootstrap():
    datasets = {}
    for name in DATASET_NAMES:
        split = SPLITS[name]
        lo, hi = extent(name)
        models = []
        for entry in MODELS[name]:
            model_id = entry["id"]
            stats = SUMMARY["datasets"][name]["models"][model_id]["accuracy"]
            item = {"id": model_id, "role": entry["role"], "label": entry["label"],
                    "mean": stats["mean"], "std": stats["std"]}
            if model_id in BASELINES:
                item["params"] = BASELINES[model_id][1]
            else:
                info = SUMMARY["info"][model_id]
                qnn = get_model(name, model_id)[1]
                item.update(
                    params=info["params"], effective=info["effective_params"],
                    qubits=qnn.n, layers=qnn.cfg.n_layers, depth=info["depth"],
                    cnots=info["cnots"], theta=entry["theta"], history=entry["history"],
                    ops=[{"gate": "cx", "control": op[1], "target": op[2]} if op[0] == "cx"
                         else {"gate": op[1], "qubit": op[2], "source": op[0], "index": op[3]}
                         for op in qnn.ops],
                )
            models.append(item)
        datasets[name] = {
            "points": [[float(a), float(b), int(c)] for (a, b), c in
                       zip(split.X_test, split.y_test)],
            "extent": [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])],
            "models": models,
        }
    return {"datasets": datasets, "noise": NOISE}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in PAGES:
            name, mime = PAGES[url.path]
            return self.reply((ROOT / "web" / name).read_bytes(), mime)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            with LOCK:
                payload = self.api(url.path, query)
        except (KeyError, ValueError, StopIteration) as error:
            return self.reply(json.dumps({"error": str(error)}).encode(), "application/json",
                              HTTPStatus.BAD_REQUEST)
        if payload is None:
            return self.reply(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
        self.reply(json.dumps(payload).encode(), "application/json")

    def api(self, path, q):
        if path == "/api/bootstrap":
            return bootstrap()
        if path not in ("/api/surface", "/api/predict", "/api/shots"):
            return None
        dataset, model_id = q["dataset"], q["model"]
        kind = q.get("noise", "none")
        if dataset not in DATASET_NAMES or kind not in NOISE_KINDS:
            raise ValueError("unknown dataset or noise type")
        strength = min(max(float(q.get("strength", 0)), 0.0), 0.3)
        if path == "/api/surface":
            res = min(max(int(q.get("res", 72)), 16), 96)
            return surface(dataset, model_id, kind, strength, q.get("recalibrate") == "1", res)
        x = (float(q["x1"]), float(q["x2"]))
        if not all(np.isfinite(x)):
            raise ValueError("coordinates must be finite numbers")
        if path == "/api/predict":
            return predict(dataset, model_id, x, kind, strength)
        shots = min(max(int(q.get("shots", 1024)), 1), 8192)
        return sample_shots(dataset, model_id, x, kind, strength, shots, int(q.get("seed", 0)))

    def reply(self, body, mime, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Quantum Neural Classifier running at {address}  (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
