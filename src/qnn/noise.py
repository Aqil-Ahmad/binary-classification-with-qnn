"""Noise models and noisy evaluation.

Noise convention: a channel follows every RY (single-qubit) and every CNOT
(two-qubit). RZ is treated as a virtual, noiseless frame change, as on IBM
hardware. Readout error acts on the measurement of qubit 0.

`aer_expval` uses Qiskit Aer and is what the experiments report.
`fast_expval` is an equivalent NumPy implementation (checked against Aer in the
tests) that is quick enough to redraw a decision surface in the web app.
"""
import numpy as np
from qiskit import ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, amplitude_damping_error, depolarizing_error
from qiskit.quantum_info import Kraus, SparsePauliOp

from .model import QNN, dagger, embed

GATE_NOISE = ("depolarizing", "amplitude_damping")
SINGLE_QUBIT_RATIO = 0.1  # single-qubit depolarizing / damping is 10x weaker


def gate_errors(kind: str, strength: float):
    """(single-qubit error, two-qubit error) for a CNOT error strength."""
    weak = strength * SINGLE_QUBIT_RATIO
    if kind == "depolarizing":
        return depolarizing_error(weak, 1), depolarizing_error(strength, 2)
    if kind == "amplitude_damping":
        strong = amplitude_damping_error(strength)
        return amplitude_damping_error(weak), strong.tensor(strong)
    raise ValueError(f"unknown gate noise: {kind}")


def noise_model(kind: str | None = None, strength: float = 0.0,
                readout: tuple[float, float] | None = None) -> NoiseModel | None:
    """Aer noise model. `readout` is (P(read 1 | 0), P(read 0 | 1))."""
    if (kind is None or strength == 0) and readout is None:
        return None
    model = NoiseModel(basis_gates=["ry", "rz", "cx"])
    if kind is not None and strength > 0:
        single, double = gate_errors(kind, strength)
        model.add_all_qubit_quantum_error(single, ["ry"])
        model.add_all_qubit_quantum_error(double, ["cx"])
    if readout is not None:
        p01, p10 = readout
        model.add_all_qubit_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]))
    return model


def apply_readout(z: np.ndarray, p01: float, p10: float) -> np.ndarray:
    """Effect of readout error on <Z_0>: shrink by (1-p01-p10), shift by (p10-p01)."""
    return (1 - p01 - p10) * z + (p10 - p01)


def bound_circuits(model: QNN, theta: np.ndarray, X: np.ndarray) -> list:
    return [model.circuit.assign_parameters({model.x: row, model.theta: theta}) for row in X]


def aer_expval(circuits: list, n_qubits: int, noise: NoiseModel | None = None) -> np.ndarray:
    """Exact density-matrix <Z_0> for each bound circuit."""
    observable = SparsePauliOp("I" * (n_qubits - 1) + "Z")
    prepared = []
    for circuit in circuits:
        c = circuit.copy()
        c.save_expectation_value(observable, list(range(n_qubits)))
        prepared.append(c)
    sim = AerSimulator(method="density_matrix", noise_model=noise, max_parallel_threads=1)
    result = sim.run(prepared, shots=1).result()
    return np.array([result.data(i)["expectation_value"] for i in range(len(prepared))])


def aer_sample_zeros(circuits: list, shots: int, noise: NoiseModel | None = None,
                     seed: int = 0) -> np.ndarray:
    """Shot-based simulation: how many of `shots` measured qubit 0 as 0 (class 1)."""
    measured = []
    for circuit in circuits:
        c = circuit.copy()
        c.add_register(ClassicalRegister(1, "c"))
        c.measure(0, 0)
        measured.append(c)
    sim = AerSimulator(noise_model=noise, max_parallel_threads=1, seed_simulator=seed)
    result = sim.run(measured, shots=shots).result()
    return np.array([result.get_counts(i).get("0", 0) for i in range(len(measured))])


def _kraus_operators(model: QNN, kind: str, strength: float) -> dict:
    """Full-register Kraus operators for every gate position in the circuit."""
    single, double = gate_errors(kind, strength)
    k1 = [np.asarray(k) for k in Kraus(single).data]
    k2 = [np.asarray(k) for k in Kraus(double).data]
    n, dim = model.n, model.dim
    cache = {}
    for op in model.ops:
        if op[0] == "cx":
            a, b = op[1], op[2]
            lifted = []
            for k in k2:  # k acts on (a, b) with a as the low bit
                full = np.zeros((dim, dim), dtype=complex)
                for col in range(dim):
                    cin = ((col >> a) & 1) | (((col >> b) & 1) << 1)
                    for cout in range(4):
                        row = col & ~((1 << a) | (1 << b))
                        row |= ((cout & 1) << a) | ((cout >> 1) << b)
                        full[row, col] += k[cout, cin]
                lifted.append(full)
            cache[("cx", a, b)] = np.array(lifted)
        elif op[1] == "ry":
            cache[("ry", op[2])] = np.array([embed(k, op[2], n) for k in k1])
    return cache


def fast_expval(model: QNN, theta: np.ndarray, X: np.ndarray, kind: str | None = None,
                strength: float = 0.0) -> np.ndarray:
    """Noisy <Z_0> in the Heisenberg picture: pull Z_0 back through the circuit."""
    if kind is None or strength == 0:
        return model.expval(theta, X)
    kraus = _kraus_operators(model, kind, strength)
    observable = np.diag(model.z_signs).astype(complex)
    for op in reversed(model.ops):
        channel = kraus.get(("cx", op[1], op[2]) if op[0] == "cx" else (op[1], op[2]))
        if channel is not None:  # forward order is gate then noise, so undo noise first
            observable = sum(dagger(k) @ observable @ k for k in channel)
        g = model.gate(op, theta, X)
        observable = dagger(g) @ observable @ g
    return np.broadcast_to(observable[..., 0, 0].real, (len(X),)).copy()
