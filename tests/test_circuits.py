"""Encoding, qubit order, label convention and structural properties."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector

from qnn.circuits import ModelConfig, build_circuit, circuit_resources, cnot_pairs
from qnn.model import QNN, apply, cnot_matrix


def test_encoding_matches_hand_calculation():
    x1, x2 = 0.7, -1.3
    qc = QuantumCircuit(2)
    qc.ry(x1, 0)
    qc.ry(x2, 1)
    q0 = np.array([np.cos(x1 / 2), np.sin(x1 / 2)])
    q1 = np.array([np.cos(x2 / 2), np.sin(x2 / 2)])
    assert np.allclose(Statevector(qc).data, np.kron(q1, q0))

    model = QNN(ModelConfig(2, 1, "none"))
    theta = np.zeros(model.cfg.n_params)  # trainable part is then the identity
    assert np.allclose(model.states(theta, np.array([[x1, x2]]))[0], np.kron(q1, q0))


def test_class_one_means_measuring_zero():
    model = QNN(ModelConfig(2, 1, "none"))
    theta = np.zeros(model.cfg.n_params)
    assert model.predict_proba(theta, np.array([[0.0, 0.0]]))[0] == pytest.approx(1.0)
    assert model.predict_proba(theta, np.array([[np.pi, 0.0]]))[0] == pytest.approx(0.0)
    # flipping qubit 1 must not change the prediction
    assert model.predict_proba(theta, np.array([[0.0, np.pi]]))[0] == pytest.approx(1.0)


def test_fast_simulator_matches_qiskit(model, sample):
    theta, X = sample
    assert np.allclose(model.expval(theta, X), model.qiskit_expval(theta, X), atol=1e-10)


def test_cnot_controlled_by_measured_qubit_changes_nothing(model, sample):
    theta, X = sample
    before = model.states(theta, X)
    after = apply(cnot_matrix(0, 1, model.n), before)
    assert np.allclose((np.abs(after) ** 2) @ model.z_signs, model.expval(theta, X))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_entanglement_patterns_cover_expected_edges(n):
    assert cnot_pairs(n, "none") == []
    assert len(cnot_pairs(n, "linear")) == n - 1
    assert all(c > t for c, t in cnot_pairs(n, "linear"))
    assert len(cnot_pairs(n, "ring")) == n
    full = cnot_pairs(n, "full")
    assert len(full) == n * (n - 1) // 2
    expected_pairs = {(i, j) for i in range(n) for j in range(i + 1, n)}
    assert {tuple(sorted(edge)) for edge in full} == expected_pairs


def test_four_qubit_full_entanglement_avoids_cnot_cancellation(rng):
    """4-qubit full entanglement must not collapse to linear, reverse-linear, or ring."""
    def block_unitary(pairs):
        qc = QuantumCircuit(4)
        for c, t in pairs:
            qc.cx(c, t)
        return Operator(qc).data

    u_full = block_unitary(cnot_pairs(4, "full"))
    for ref in (
        cnot_pairs(4, "linear"),
        [(i + 1, i) for i in range(3)],
        cnot_pairs(4, "ring"),
    ):
        assert not np.allclose(u_full, block_unitary(ref))

    # Every qubit's encoding angle must influence <Z_0> at L=2 for linear, ring, and full.
    obs = SparsePauliOp("IIIZ")
    theta = rng.uniform(-np.pi, np.pi, ModelConfig(4, 2, "full").n_params)
    base = [0.3, 0.7, 1.1, 1.5]
    for pattern in ("linear", "ring", "full"):
        def eval_angles(angles):
            qc = QuantumCircuit(4)
            for q, a in enumerate(angles):
                qc.ry(a, q)
            k = 0
            for _ in range(2):
                for q in range(4):
                    qc.ry(theta[k], q)
                    qc.rz(theta[k + 1], q)
                    k += 2
                for c, t in cnot_pairs(4, pattern):
                    qc.cx(c, t)
            qc.ry(theta[k], 0)
            return Statevector(qc).expectation_value(obs).real

        e0 = eval_angles(base)
        for q in range(4):
            mod = list(base)
            mod[q] += 1.2
            assert abs(eval_angles(mod) - e0) > 1e-3

    assert QNN(ModelConfig(4, 2, "full")).effective_params() > QNN(ModelConfig(4, 2, "linear")).effective_params()


def test_circuit_resources_reports_logical_and_native_counts():
    res = circuit_resources(ModelConfig(4, 2, "full"))
    assert res["cnots"] == 12
    assert res["transpiled_cnots"] == 12
    assert res["depth"] > 0 and res["transpiled_depth"] >= res["depth"]
    assert res["transpiled_gates"] >= res["transpiled_cnots"]


def test_parameter_count():
    for cfg in (ModelConfig(2, 2), ModelConfig(4, 3, "ring"), ModelConfig(2, 3, reupload=True)):
        _, x, theta = build_circuit(cfg)
        assert len(theta) == cfg.n_params == 2 * cfg.n_qubits * cfg.n_layers + 1
        assert len(x) == 2


def test_rz_before_final_cnot_is_ineffective():
    model = QNN(ModelConfig(2, 2, "linear"))
    assert model.effective_params() < model.cfg.n_params


@pytest.mark.parametrize("n_qubits, n_functions", [(2, 9), (3, 15), (4, 25)])
def test_output_lies_in_the_predicted_fourier_space(n_qubits, n_functions, rng):
    """One encoding layer: <Z0> is a combination of a fixed set of trig functions."""
    model = QNN(ModelConfig(n_qubits, 3, "linear"))
    X = rng.uniform(-np.pi, np.pi, (300, 2))
    reps = [(n_qubits + 1) // 2, n_qubits // 2]  # how often each feature is encoded

    def basis(x, degree):
        return [np.ones_like(x)] + [f(k * x) for k in range(1, degree + 1) for f in (np.cos, np.sin)]

    A = np.stack([a * b for a in basis(X[:, 0], reps[0]) for b in basis(X[:, 1], reps[1])], 1)
    assert A.shape[1] == n_functions
    z = model.expval(rng.uniform(-np.pi, np.pi, model.cfg.n_params), X)
    coef = np.linalg.lstsq(A, z, rcond=None)[0]
    assert np.allclose(A @ coef, z, atol=1e-10)
    if n_qubits == 2:
        # Tr(W^dagger Z_0 W) = 0 forbids a constant bias term for 2-qubit single encoding.
        assert abs(coef[0]) < 1e-14
