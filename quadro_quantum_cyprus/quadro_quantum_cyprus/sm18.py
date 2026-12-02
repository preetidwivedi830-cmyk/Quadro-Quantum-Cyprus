"""
terminate
"""
# ============================================================
# ANJAY AI — SM18
# QUANTUM SIMULATION + QUANTUM LINEAR ALGEBRA ENGINE
# ============================================================

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np


# ============================================================
# CONSTANTS
# ============================================================

HBAR = 1.054571817e-34
PI = math.pi


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM18Config:
    dtype: type = np.complex128
    normalization_tolerance: float = 1e-10
    probability_tolerance: float = 1e-10
    max_qubits: int = 24


# ============================================================
# QUANTUM STATES
# ============================================================

class QuantumState:

    def __init__(
        self,
        amplitudes,
        config=None
    ):
        self.config = config or SM18Config()

        amplitudes = np.asarray(
            amplitudes,
            dtype=self.config.dtype
        ).reshape(-1)

        if len(amplitudes) == 0:
            raise ValueError("State cannot be empty.")

        if len(amplitudes) & (len(amplitudes) - 1):
            raise ValueError(
                "State dimension must be a power of two."
            )

        norm = np.linalg.norm(amplitudes)

        if norm == 0:
            raise ValueError(
                "Quantum state cannot have zero norm."
            )

        self.amplitudes = amplitudes / norm

    @property
    def dimension(self):
        return len(self.amplitudes)

    @property
    def qubits(self):
        return int(math.log2(self.dimension))

    def probabilities(self):
        return np.abs(self.amplitudes) ** 2

    def normalize(self):
        norm = np.linalg.norm(
            self.amplitudes
        )

        if norm == 0:
            raise ValueError(
                "Cannot normalize zero state."
            )

        self.amplitudes /= norm
        return self

    def copy(self):
        return QuantumState(
            self.amplitudes.copy(),
            self.config
        )

    def basis_probabilities(self):
        return {
            format(i, f"0{self.qubits}b"):
            float(p)
            for i, p in enumerate(
                self.probabilities()
            )
            if p > self.config.probability_tolerance
        }


# ============================================================
# QUANTUM GATES
# ============================================================

class QuantumGates:

    I = np.array([
        [1, 0],
        [0, 1]
    ], dtype=np.complex128)

    X = np.array([
        [0, 1],
        [1, 0]
    ], dtype=np.complex128)

    Y = np.array([
        [0, -1j],
        [1j, 0]
    ], dtype=np.complex128)

    Z = np.array([
        [1, 0],
        [0, -1]
    ], dtype=np.complex128)

    H = (
        1 / math.sqrt(2)
    ) * np.array([
        [1, 1],
        [1, -1]
    ], dtype=np.complex128)

    S = np.array([
        [1, 0],
        [0, 1j]
    ], dtype=np.complex128)

    T = np.array([
        [1, 0],
        [0, np.exp(1j * PI / 4)]
    ], dtype=np.complex128)

    CNOT = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0]
    ], dtype=np.complex128)

    CZ = np.diag([
        1, 1, 1, -1
    ]).astype(np.complex128)

    @staticmethod
    def phase(theta):
        return np.array([
            [1, 0],
            [0, np.exp(1j * theta)]
        ], dtype=np.complex128)

    @staticmethod
    def rotation_x(theta):
        c = math.cos(theta / 2)
        s = math.sin(theta / 2)

        return np.array([
            [c, -1j * s],
            [-1j * s, c]
        ], dtype=np.complex128)

    @staticmethod
    def rotation_y(theta):
        c = math.cos(theta / 2)
        s = math.sin(theta / 2)

        return np.array([
            [c, -s],
            [s, c]
        ], dtype=np.complex128)

    @staticmethod
    def rotation_z(theta):
        return np.array([
            [np.exp(-1j * theta / 2), 0],
            [0, np.exp(1j * theta / 2)]
        ], dtype=np.complex128)


# ============================================================
# QUANTUM OPERATORS
# ============================================================

class QuantumOperators:

    @staticmethod
    def kron(*operators):
        result = np.array(
            [[1]],
            dtype=np.complex128
        )

        for operator in operators:
            result = np.kron(
                result,
                operator
            )

        return result

    @staticmethod
    def dagger(matrix):
        return np.conjugate(
            matrix.T
        )

    @staticmethod
    def commutator(A, B):
        return A @ B - B @ A

    @staticmethod
    def anticommutator(A, B):
        return A @ B + B @ A

    @staticmethod
    def expectation(
        state,
        operator
    ):
        psi = state.amplitudes

        return np.vdot(
            psi,
            operator @ psi
        )

    @staticmethod
    def is_hermitian(
        matrix,
        tolerance=1e-10
    ):
        return bool(
            np.allclose(
                matrix,
                QuantumOperators.dagger(matrix),
                atol=tolerance
            )
        )

    @staticmethod
    def is_unitary(
        matrix,
        tolerance=1e-10
    ):
        identity = np.eye(
            matrix.shape[0],
            dtype=matrix.dtype
        )

        return bool(
            np.allclose(
                QuantumOperators.dagger(matrix) @ matrix,
                identity,
                atol=tolerance
            )
        )


# ============================================================
# QUANTUM CIRCUIT
# ============================================================

class QuantumCircuit:

    def __init__(
        self,
        qubits,
        config=None
    ):
        self.config = config or SM18Config()

        if qubits < 1:
            raise ValueError(
                "At least one qubit is required."
            )

        if qubits > self.config.max_qubits:
            raise ValueError(
                f"Qubit count exceeds configured "
                f"limit of {self.config.max_qubits}."
            )

        self.qubits = qubits
        self.dimension = 2 ** qubits

        self.state = QuantumState(
            self._zero_state(),
            self.config
        )

        self.operations = []

    def _zero_state(self):
        state = np.zeros(
            self.dimension,
            dtype=self.config.dtype
        )

        state[0] = 1
        return state

    def reset(self):
        self.state = QuantumState(
            self._zero_state(),
            self.config
        )

    def apply_single_qubit(
        self,
        gate,
        target
    ):
        if target < 0 or target >= self.qubits:
            raise IndexError(
                "Invalid target qubit."
            )

        full_operator = self._single_operator(
            gate,
            target
        )

        self.state.amplitudes = (
            full_operator @
            self.state.amplitudes
        )

        self.state.normalize()

        self.operations.append({
            "type": "single",
            "target": target,
            "gate": gate.tolist()
        })

        return self

    def _single_operator(
        self,
        gate,
        target
    ):
        operators = []

        for q in range(self.qubits):
            if q == target:
                operators.append(gate)
            else:
                operators.append(
                    QuantumGates.I
                )

        return QuantumOperators.kron(
            *operators
        )

    def apply_two_qubit(
        self,
        gate,
        control,
        target
    ):
        if control == target:
            raise ValueError(
                "Control and target must differ."
            )

        if not (
            0 <= control < self.qubits
            and
            0 <= target < self.qubits
        ):
            raise IndexError(
                "Invalid qubit index."
            )

        full = self._two_qubit_embedding(
            gate,
            control,
            target
        )

        self.state.amplitudes = (
            full @
            self.state.amplitudes
        )

        self.state.normalize()

        self.operations.append({
            "type": "two",
            "control": control,
            "target": target
        })

        return self

    def _two_qubit_embedding(
        self,
        gate,
        q1,
        q2
    ):
        dimension = self.dimension
        result = np.zeros(
            (dimension, dimension),
            dtype=self.config.dtype
        )

        for basis in range(dimension):

            b1 = (
                basis >>
                (self.qubits - 1 - q1)
            ) & 1

            b2 = (
                basis >>
                (self.qubits - 1 - q2)
            ) & 1

            local_input = (
                (b1 << 1) |
                b2
            )

            for output_local in range(4):

                o1 = (
                    output_local >> 1
                ) & 1

                o2 = (
                    output_local
                ) & 1

                output = basis

                mask1 = (
                    1 <<
                    (self.qubits - 1 - q1)
                )

                mask2 = (
                    1 <<
                    (self.qubits - 1 - q2)
                )

                if o1:
                    output |= mask1
                else:
                    output &= ~mask1

                if o2:
                    output |= mask2
                else:
                    output &= ~mask2

                result[
                    output,
                    basis
                ] = gate[
                    output_local,
                    local_input
                ]

        return result

    def x(self, qubit):
        return self.apply_single_qubit(
            QuantumGates.X,
            qubit
        )

    def y(self, qubit):
        return self.apply_single_qubit(
            QuantumGates.Y,
            qubit
        )

    def z(self, qubit):
        return self.apply_single_qubit(
            QuantumGates.Z,
            qubit
        )

    def h(self, qubit):
        return self.apply_single_qubit(
            QuantumGates.H,
            qubit
        )

    def s(self, qubit):
        return self.apply_single_qubit(
            QuantumGates.S,
            qubit
        )

    def t(self, qubit):
        return self.apply_single_qubit(
            QuantumGates.T,
            qubit
        )

    def rx(self, qubit, theta):
        return self.apply_single_qubit(
            QuantumGates.rotation_x(theta),
            qubit
        )

    def ry(self, qubit, theta):
        return self.apply_single_qubit(
            QuantumGates.rotation_y(theta),
            qubit
        )

    def rz(self, qubit, theta):
        return self.apply_single_qubit(
            QuantumGates.rotation_z(theta),
            qubit
        )

    def cnot(self, control, target):
        return self.apply_two_qubit(
            QuantumGates.CNOT,
            control,
            target
        )

    def cz(self, control, target):
        return self.apply_two_qubit(
            QuantumGates.CZ,
            control,
            target
        )


# ============================================================
# QUANTUM MEASUREMENT
# ============================================================

class QuantumMeasurement:

    @staticmethod
    def probability(
        state,
        basis_index
    ):
        if not (
            0 <= basis_index <
            state.dimension
        ):
            raise IndexError(
                "Invalid basis index."
            )

        return float(
            abs(
                state.amplitudes[
                    basis_index
                ]
            ) ** 2
        )

    @staticmethod
    def most_likely(state):
        probabilities = (
            state.probabilities()
        )

        index = int(
            np.argmax(probabilities)
        )

        return {
            "state":
                format(
                    index,
                    f"0{state.qubits}b"
                ),
            "index":
                index,
            "probability":
                float(probabilities[index])
        }

    @staticmethod
    def sample(
        state,
        shots=1000,
        seed=None
    ):
        if shots <= 0:
            raise ValueError(
                "Shots must be positive."
            )

        rng = np.random.default_rng(seed)

        probabilities = state.probabilities()

        samples = rng.choice(
            state.dimension,
            size=shots,
            p=probabilities
        )

        counts = {}

        for index in samples:
            label = format(
                int(index),
                f"0{state.qubits}b"
            )

            counts[label] = (
                counts.get(label, 0) + 1
            )

        return dict(
            sorted(
                counts.items(),
                key=lambda x: x[1],
                reverse=True
            )
        )


# ============================================================
# DENSITY MATRIX
# ============================================================

class DensityMatrix:

    @staticmethod
    def from_state(state):
        psi = state.amplitudes

        return np.outer(
            psi,
            np.conjugate(psi)
        )

    @staticmethod
    def purity(rho):
        return float(
            np.real(
                np.trace(rho @ rho)
            )
        )

    @staticmethod
    def von_neumann_entropy(
        rho,
        tolerance=1e-14
    ):
        eigenvalues = np.linalg.eigvalsh(
            rho
        )

        eigenvalues = eigenvalues[
            eigenvalues > tolerance
        ]

        return float(
            -np.sum(
                eigenvalues *
                np.log2(eigenvalues)
            )
        )

    @staticmethod
    def trace(rho):
        return np.trace(rho)

    @staticmethod
    def is_valid(
        rho,
        tolerance=1e-10
    ):
        hermitian = np.allclose(
            rho,
            rho.conj().T,
            atol=tolerance
        )

        trace_one = np.isclose(
            np.trace(rho),
            1.0,
            atol=tolerance
        )

        eigenvalues = np.linalg.eigvalsh(
            rho
        )

        positive = np.all(
            eigenvalues >= -tolerance
        )

        return bool(
            hermitian and
            trace_one and
            positive
        )


# ============================================================
# QUANTUM FOURIER TRANSFORM
# ============================================================

class QuantumFourier:

    @staticmethod
    def matrix(qubits):
        dimension = 2 ** qubits

        n = np.arange(dimension)

        omega = np.exp(
            2j * PI / dimension
        )

        matrix = (
            omega **
            np.outer(n, n)
        )

        return matrix / math.sqrt(
            dimension
        )

    @staticmethod
    def transform(state):
        matrix = QuantumFourier.matrix(
            state.qubits
        )

        transformed = (
            matrix @
            state.amplitudes
        )

        return QuantumState(
            transformed,
            state.config
        )

    @staticmethod
    def inverse(state):
        matrix = QuantumFourier.matrix(
            state.qubits
        )

        transformed = (
            matrix.conj().T @
            state.amplitudes
        )

        return QuantumState(
            transformed,
            state.config
        )


# ============================================================
# HAMILTONIAN SIMULATION
# ============================================================

class HamiltonianSimulator:

    @staticmethod
    def evolve(
        state,
        hamiltonian,
        time_value,
        hbar=HBAR
    ):
        eigenvalues, eigenvectors = (
            np.linalg.eigh(
                hamiltonian
            )
        )

        phases = np.exp(
            -1j *
            eigenvalues *
            time_value /
            hbar
        )

        evolved = (
            eigenvectors @
            (
                phases *
                (
                    eigenvectors.conj().T @
                    state.amplitudes
                )
            )
        )

        return QuantumState(
            evolved,
            state.config
        )

    @staticmethod
    def energy_expectation(
        state,
        hamiltonian
    ):
        return complex(
            QuantumOperators.expectation(
                state,
                hamiltonian
            )
        )


# ============================================================
# QUANTUM ENTANGLEMENT
# ============================================================

class EntanglementAnalyzer:

    @staticmethod
    def schmidt_coefficients(
        state,
        subsystem_qubits
    ):
        total = state.qubits

        if not (
            0 < subsystem_qubits < total
        ):
            raise ValueError(
                "Subsystem must be smaller than total system."
            )

        a = 2 ** subsystem_qubits
        b = 2 ** (total - subsystem_qubits)

        matrix = state.amplitudes.reshape(
            a,
            b
        )

        singular_values = np.linalg.svd(
            matrix,
            compute_uv=False
        )

        return singular_values

    @staticmethod
    def entropy(
        state,
        subsystem_qubits
    ):
        singular_values = (
            EntanglementAnalyzer.schmidt_coefficients(
                state,
                subsystem_qubits
            )
        )

        probabilities = (
            singular_values ** 2
        )

        probabilities = probabilities[
            probabilities > 1e-14
        ]

        return float(
            -np.sum(
                probabilities *
                np.log2(probabilities)
            )
        )

    @staticmethod
    def is_entangled(
        state,
        tolerance=1e-10
    ):
        for subsystem in range(
            1,
            state.qubits
        ):
            entropy = (
                EntanglementAnalyzer.entropy(
                    state,
                    subsystem
                )
            )

            if entropy > tolerance:
                return True

        return False


# ============================================================
# QUANTUM ANALYSIS
# ============================================================

class SM18Analysis:

    @staticmethod
    def norm(state):
        return float(
            np.linalg.norm(
                state.amplitudes
            )
        )

    @staticmethod
    def max_probability(state):
        return float(
            np.max(
                state.probabilities()
            )
        )

    @staticmethod
    def state_fidelity(
        state_a,
        state_b
    ):
        if state_a.dimension != state_b.dimension:
            raise ValueError(
                "States must have equal dimension."
            )

        overlap = np.vdot(
            state_a.amplitudes,
            state_b.amplitudes
        )

        return float(
            abs(overlap) ** 2
        )

    @staticmethod
    def orthogonal(
        state_a,
        state_b,
        tolerance=1e-10
    ):
        overlap = np.vdot(
            state_a.amplitudes,
            state_b.amplitudes
        )

        return bool(
            abs(overlap) < tolerance
        )

    @staticmethod
    def finite(state):
        return bool(
            np.all(
                np.isfinite(
                    state.amplitudes.real
                )
            )
            and
            np.all(
                np.isfinite(
                    state.amplitudes.imag
                )
            )
        )


# ============================================================
# EXTREME QUANTUM ENGINE
# ============================================================

class SM18ExtremeQuantumEngine:

    def __init__(
        self,
        qubits
    ):
        self.config = SM18Config()

        self.circuit = QuantumCircuit(
            qubits,
            self.config
        )

    @property
    def state(self):
        return self.circuit.state

    def h(self, qubit):
        self.circuit.h(qubit)
        return self

    def x(self, qubit):
        self.circuit.x(qubit)
        return self

    def y(self, qubit):
        self.circuit.y(qubit)
        return self

    def z(self, qubit):
        self.circuit.z(qubit)
        return self

    def cnot(self, control, target):
        self.circuit.cnot(
            control,
            target
        )
        return self

    def cz(self, control, target):
        self.circuit.cz(
            control,
            target
        )
        return self

    def rx(self, qubit, theta):
        self.circuit.rx(
            qubit,
            theta
        )
        return self

    def ry(self, qubit, theta):
        self.circuit.ry(
            qubit,
            theta
        )
        return self

    def rz(self, qubit, theta):
        self.circuit.rz(
            qubit,
            theta
        )
        return self

    def measure(
        self,
        shots=1000,
        seed=None
    ):
        return QuantumMeasurement.sample(
            self.state,
            shots,
            seed
        )

    def analyze(self):
        return {
            "qubits":
                self.state.qubits,

            "dimension":
                self.state.dimension,

            "norm":
                SM18Analysis.norm(
                    self.state
                ),

            "max_probability":
                SM18Analysis.max_probability(
                    self.state
                ),

            "most_likely":
                QuantumMeasurement.most_likely(
                    self.state
                ),

            "entangled":
                EntanglementAnalyzer.is_entangled(
                    self.state
                ),

            "basis_probabilities":
                self.state.basis_probabilities(),

            "finite":
                SM18Analysis.finite(
                    self.state
                ),

            "operations":
                len(
                    self.circuit.operations
                )
        }


# ============================================================
# SELF TEST
# ============================================================

def sm18_self_test():

    start = time.perf_counter()

    engine = SM18ExtremeQuantumEngine(
        qubits=3
    )

    # Create GHZ state:
    # |000> + |111>
    engine.h(0)
    engine.cnot(0, 1)
    engine.cnot(1, 2)

    analysis = engine.analyze()

    samples = engine.measure(
        shots=2000,
        seed=18
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    return {
        "engine":
            "ANJAY SM18 QUANTUM ENGINE",

        "analysis":
            analysis,

        "measurement_2000_shots":
            samples,

        "elapsed_seconds":
            elapsed
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    result = sm18_self_test()

    print(
        json.dumps(
            result,
            indent=2,
            default=lambda x:
                x.tolist()
                if isinstance(
                    x,
                    np.ndarray
                )
                else str(x)
        )
    )
