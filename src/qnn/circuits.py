"""Qiskit definitions of the encoding and trainable circuits.

These QuantumCircuit objects are the single source of truth for the model. The
fast simulator in `model.py` is compiled from them and tested against Qiskit.
"""
from dataclasses import asdict, dataclass

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector

ENTANGLEMENTS = ("none", "linear", "ring", "full")


@dataclass(frozen=True)
class ModelConfig:
    n_qubits: int = 2
    n_layers: int = 2
    entanglement: str = "linear"
    reupload: bool = False  # extension: repeat the encoding before every layer

    def __post_init__(self):
        if not 2 <= self.n_qubits <= 4:
            raise ValueError("the project uses 2 to 4 qubits")
        if self.n_layers < 1:
            raise ValueError("at least one layer is required")
        if self.entanglement not in ENTANGLEMENTS:
            raise ValueError(f"unknown entanglement pattern: {self.entanglement}")

    @property
    def n_params(self) -> int:
        """RY and RZ on every qubit in every layer, plus the final RY on qubit 0."""
        return 2 * self.n_qubits * self.n_layers + 1

    @property
    def key(self) -> str:
        suffix = "-reup" if self.reupload else ""
        return f"q{self.n_qubits}-L{self.n_layers}-{self.entanglement}{suffix}"

    def to_dict(self) -> dict:
        return asdict(self)


def cnot_pairs(n_qubits: int, pattern: str) -> list[tuple[int, int]]:
    """(control, target) pairs of one entangling block, in execution order.

    CNOTs in the linear chain point towards qubit 0 because only qubit 0 is
    measured. For ``full`` entanglement, placing non-ring chords before the
    ring covers every unordered qubit pair once while avoiding the GF(2) CNOT
    cancellation that collapses a strictly upper-triangular CNOT list to a
    reverse-linear chain.
    """
    if pattern == "none":
        return []
    chain = [(i + 1, i) for i in reversed(range(n_qubits - 1))]
    if pattern == "linear":
        return chain
    ring = [(0, n_qubits - 1)] + chain
    if pattern == "ring":
        return ring
    if pattern == "full":
        if n_qubits == 2:
            return chain
        chords = [
            (j, i)
            for i in range(n_qubits)
            for j in range(i + 2, n_qubits)
            if not (i == 0 and j == n_qubits - 1)
        ]
        return chords + ring
    raise ValueError(f"unknown entanglement pattern: {pattern}")


def _encode(qc: QuantumCircuit, x: ParameterVector) -> None:
    for q in range(qc.num_qubits):
        qc.ry(x[q % 2], q)  # features alternate across qubits: x1, x2, x1, x2


def build_circuit(cfg: ModelConfig, barriers: bool = True):
    """Return (circuit, x, theta) implementing U(theta) U_enc(x)."""
    x = ParameterVector("x", 2)
    theta = ParameterVector("θ", cfg.n_params)
    qc = QuantumCircuit(cfg.n_qubits, name=cfg.key)
    k = 0
    for layer in range(cfg.n_layers):
        if layer == 0 or cfg.reupload:
            _encode(qc, x)
            if barriers:
                qc.barrier()
        for q in range(cfg.n_qubits):
            qc.ry(theta[k], q)
            qc.rz(theta[k + 1], q)
            k += 2
        for control, target in cnot_pairs(cfg.n_qubits, cfg.entanglement):
            qc.cx(control, target)
        if barriers:
            qc.barrier()
    qc.ry(theta[k], 0)
    return qc, x, theta


def circuit_resources(cfg: ModelConfig) -> dict:
    """Depth and gate counts, logical and transpiled to a hardware-style basis."""
    qc, _, _ = build_circuit(cfg, barriers=False)
    native = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1,
                       seed_transpiler=0)
    return {
        "depth": qc.depth(),
        "cnots": qc.count_ops().get("cx", 0),
        "transpiled_depth": native.depth(),
        "transpiled_cnots": native.count_ops().get("cx", 0),
        "transpiled_gates": sum(native.count_ops().values()),
    }
