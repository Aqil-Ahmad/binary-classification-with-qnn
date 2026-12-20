"""Batched statevector model with parameter-shift gradients.

A Qiskit circuit is compiled into a list of gate matrices so that all samples
are simulated together with NumPy. Qubit 0 is the least significant bit, as in
Qiskit. `qiskit_expval` provides the pure-Qiskit reference used by the tests.
"""
import numpy as np
from qiskit.circuit import ParameterVectorElement
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

from .circuits import ModelConfig, build_circuit

SHIFT = np.pi / 2


def rotation(axis: str, angle) -> np.ndarray:
    """RY or RZ matrix; an array of N angles gives a stack of shape (N, 2, 2)."""
    a = np.asarray(angle, dtype=float) / 2
    m = np.zeros(a.shape + (2, 2), dtype=complex)
    if axis == "ry":
        m[..., 0, 0] = m[..., 1, 1] = np.cos(a)
        m[..., 1, 0] = np.sin(a)
        m[..., 0, 1] = -np.sin(a)
    elif axis == "rz":
        m[..., 0, 0] = np.exp(-1j * a)
        m[..., 1, 1] = np.exp(1j * a)
    else:
        raise ValueError(f"unsupported gate: {axis}")
    return m


def embed(gate: np.ndarray, qubit: int, n_qubits: int) -> np.ndarray:
    """Lift a (stack of) single-qubit gate(s) to the full register."""
    left = np.eye(2 ** (n_qubits - 1 - qubit))
    right = np.eye(2**qubit)
    out = np.einsum("ab,...cd,ef->...acebdf", left, gate, right)
    dim = 2**n_qubits
    return out.reshape(gate.shape[:-2] + (dim, dim))


def cnot_matrix(control: int, target: int, n_qubits: int) -> np.ndarray:
    dim = 2**n_qubits
    m = np.zeros((dim, dim), dtype=complex)
    for basis in range(dim):
        m[basis ^ (((basis >> control) & 1) << target), basis] = 1
    return m


def apply(gate: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Apply a shared (D, D) or per-sample (N, D, D) gate to states of shape (N, D)."""
    if gate.ndim == 2:
        return states @ gate.T
    return np.matmul(gate, states[:, :, None])[:, :, 0]


def dagger(m: np.ndarray) -> np.ndarray:
    return m.conj().swapaxes(-1, -2)


class QNN:
    """p(class 1 | x) = (1 + <Z_0>) / 2 for the circuit described by `cfg`."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.n = cfg.n_qubits
        self.dim = 2**self.n
        self.circuit, self.x, self.theta = build_circuit(cfg, barriers=False)
        self.ops = self._compile()
        self.z_signs = 1.0 - 2.0 * (np.arange(self.dim) & 1)  # Z on qubit 0

    def _compile(self) -> list[tuple]:
        """('theta'|'x', axis, qubit, index) or ('cx', control, target, matrix)."""
        ops = []
        for inst in self.circuit.data:
            name = inst.operation.name
            qubits = [self.circuit.find_bit(q).index for q in inst.qubits]
            if name == "cx":
                ops.append(("cx", *qubits, cnot_matrix(*qubits, self.n)))
                continue
            param = inst.operation.params[0]
            if not isinstance(param, ParameterVectorElement):
                raise ValueError("only plain parameters are supported")
            source = "x" if param.vector.name == "x" else "theta"
            ops.append((source, name, qubits[0], param.index))
        return ops

    def gate(self, op: tuple, theta: np.ndarray, X: np.ndarray, shift: float = 0.0):
        if op[0] == "cx":
            return op[3]
        source, axis, qubit, index = op
        angle = X[:, index] if source == "x" else theta[index] + shift
        return embed(rotation(axis, angle), qubit, self.n)

    def _initial_states(self, n_samples: int) -> np.ndarray:
        states = np.zeros((n_samples, self.dim), dtype=complex)
        states[:, 0] = 1
        return states

    def states(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Final statevectors, shape (N, 2**n), for already-scaled inputs X."""
        psi = self._initial_states(len(X))
        for op in self.ops:
            psi = apply(self.gate(op, theta, X), psi)
        return psi

    def expval(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """<Z_0> for every sample."""
        return (np.abs(self.states(theta, X)) ** 2) @ self.z_signs

    def predict_proba(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """p(class 1), the probability of measuring qubit 0 as 0."""
        return (1 + self.expval(theta, X)) / 2

    def expval_and_jacobian(self, theta: np.ndarray, X: np.ndarray):
        """<Z_0> and d<Z_0>/d(theta), shape (N, P), by the parameter-shift rule.

        dE/dθ_k = [E(θ_k + π/2) - E(θ_k - π/2)] / 2. Instead of re-running the
        whole circuit for each shift, one forward pass stores the state before
        every gate and one backward pass propagates the observable, so each
        shifted expectation costs a single gate application.
        """
        gates = [self.gate(op, theta, X) for op in self.ops]
        before = []
        psi = self._initial_states(len(X))
        for g in gates:
            before.append(psi)
            psi = apply(g, psi)
        expval = (np.abs(psi) ** 2) @ self.z_signs

        jac = np.zeros((len(X), self.cfg.n_params))
        observable = np.diag(self.z_signs).astype(complex)
        for op, g, state in zip(self.ops[::-1], gates[::-1], before[::-1]):
            if op[0] == "theta":
                values = []
                for shift in (SHIFT, -SHIFT):
                    phi = apply(self.gate(op, theta, X, shift), state)
                    values.append(np.sum(phi.conj() * apply(observable, phi), axis=1).real)
                jac[:, op[3]] += (values[0] - values[1]) / 2
            observable = dagger(g) @ observable @ g  # Heisenberg picture
        return expval, jac

    def effective_params(self, seed: int = 0) -> int:
        """Rank of the Jacobian at a random point: parameters that really matter."""
        rng = np.random.default_rng(seed)
        theta = rng.uniform(-np.pi, np.pi, self.cfg.n_params)
        X = rng.uniform(-np.pi, np.pi, (300, 2))
        _, jac = self.expval_and_jacobian(theta, X)
        singular = np.linalg.svd(jac, compute_uv=False)
        return int(np.sum(singular > 1e-8 * singular[0]))

    def qiskit_expval(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Reference implementation using Qiskit's StatevectorEstimator."""
        observable = SparsePauliOp("I" * (self.n - 1) + "Z")
        order = list(self.circuit.parameters)
        values = []
        for row in X:
            bound = {self.x: row, self.theta: theta}
            flat = {p: bound[p.vector][p.index] for p in order}
            values.append([flat[p] for p in order])
        result = StatevectorEstimator().run([(self.circuit, observable, values)]).result()
        return np.asarray(result[0].data.evs)
