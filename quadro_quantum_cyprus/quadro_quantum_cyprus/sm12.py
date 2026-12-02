"""
terminate
"""
# ============================================================
# ANJAY AI — SM12
# QUANTUM MECHANICS ENGINE
# ============================================================
# SM12 — Quantum Mechanics
#
# Features:
#   - Quantum constants
#   - State normalization
#   - Probability density
#   - Position / momentum operators
#   - Commutators
#   - Anticommutators
#   - Expectation values
#   - Uncertainty relations
#   - Hamiltonians
#   - Eigenvalues / eigenstates
#   - Schrödinger time evolution
#   - Particle in a box
#   - Harmonic oscillator
#   - Finite potential barrier
#   - Quantum tunneling
#   - Density matrices
#   - Purity
#   - Von Neumann entropy
#   - Tensor products
#   - Partial trace
#   - Qubit states
#   - Pauli operators
#   - Spin operators
#   - Bell states
#   - Entanglement entropy
#   - Lindblad evolution through QuTiP
#   - Quantum trajectories through QuTiP
#   - Time-dependent evolution
#   - Fourier transform
#   - Momentum-space wavefunction
#   - Numerical validation
#   - Unified ANJAY_SM12 interface
#
# ============================================================

from __future__ import annotations

import math
import traceback
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


# ============================================================
# OPTIONAL SCIPY
# ============================================================

try:
    from scipy.linalg import expm, eigh
    from scipy.integrate import solve_ivp
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import expm_multiply

    SCIPY_AVAILABLE = True

except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# OPTIONAL QUTIP
# ============================================================

try:
    import qutip as qt

    QUTIP_AVAILABLE = True

except Exception:
    qt = None
    QUTIP_AVAILABLE = False


# ============================================================
# CONSTANTS
# ============================================================

@dataclass(frozen=True)
class QuantumConstants:

    h: float = 6.62607015e-34

    hbar: float = 1.054571817e-34

    c: float = 299792458.0

    e: float = 1.602176634e-19

    electron_mass: float = 9.1093837139e-31

    proton_mass: float = 1.67262192369e-27

    neutron_mass: float = 1.67492749804e-27

    epsilon_0: float = 8.8541878128e-12

    mu_0: float = 1.25663706127e-6

    k_B: float = 1.380649e-23


QC = QuantumConstants()


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM12Config:

    grid_points: int = 1000

    default_mass: float = QC.electron_mass

    default_dimension: int = 2

    numerical_tolerance: float = 1e-10

    use_qutip: bool = True


# ============================================================
# VALIDATION
# ============================================================

class QuantumValidator:

    @staticmethod
    def as_complex_vector(state):

        state = np.asarray(
            state,
            dtype=complex
        ).reshape(-1)

        if state.size == 0:
            raise ValueError(
                "Quantum state cannot be empty."
            )

        return state

    @staticmethod
    def normalize(state):

        state = (
            QuantumValidator
            .as_complex_vector(state)
        )

        norm = np.linalg.norm(state)

        if norm <= 0:
            raise ValueError(
                "Cannot normalize a zero quantum state."
            )

        return state / norm

    @staticmethod
    def norm(state):

        state = (
            QuantumValidator
            .as_complex_vector(state)
        )

        return float(
            np.linalg.norm(state)
        )

    @staticmethod
    def is_normalized(
        state,
        tolerance=1e-10
    ):

        return abs(
            QuantumValidator.norm(state) - 1.0
        ) <= tolerance

    @staticmethod
    def validate_density_matrix(
        rho,
        tolerance=1e-10
    ):

        rho = np.asarray(
            rho,
            dtype=complex
        )

        if rho.ndim != 2:
            return False

        if rho.shape[0] != rho.shape[1]:
            return False

        if not np.allclose(
            rho,
            rho.conj().T,
            atol=tolerance
        ):
            return False

        if not np.isclose(
            np.trace(rho),
            1.0,
            atol=tolerance
        ):
            return False

        eigenvalues = np.linalg.eigvalsh(
            (rho + rho.conj().T) / 2
        )

        return bool(
            np.min(eigenvalues)
            >= -tolerance
        )


# ============================================================
# BASIC STATE ENGINE
# ============================================================

class QuantumStateEngine:

    @staticmethod
    def basis_state(
        dimension,
        index
    ):

        dimension = int(dimension)
        index = int(index)

        if dimension <= 0:
            raise ValueError(
                "Dimension must be positive."
            )

        if not (
            0 <= index < dimension
        ):
            raise ValueError(
                "Basis index outside dimension."
            )

        state = np.zeros(
            dimension,
            dtype=complex
        )

        state[index] = 1.0

        return state

    @staticmethod
    def random_state(
        dimension,
        seed=None
    ):

        rng = np.random.default_rng(
            seed
        )

        state = (
            rng.normal(size=dimension)
            +
            1j * rng.normal(size=dimension)
        )

        return QuantumValidator.normalize(
            state
        )

    @staticmethod
    def density_matrix(
        state
    ):

        state = QuantumValidator.normalize(
            state
        )

        return np.outer(
            state,
            state.conj()
        )

    @staticmethod
    def mixed_state(
        probabilities,
        states
    ):

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        if len(probabilities) != len(states):
            raise ValueError(
                "Probabilities and states "
                "must have equal length."
            )

        total = np.sum(
            probabilities
        )

        if total <= 0:
            raise ValueError(
                "Probability sum must be positive."
            )

        probabilities = (
            probabilities / total
        )

        rho = None

        for p, state in zip(
            probabilities,
            states
        ):

            state = (
                QuantumValidator
                .normalize(state)
            )

            contribution = (
                p
                * np.outer(
                    state,
                    state.conj()
                )
            )

            if rho is None:
                rho = contribution
            else:
                rho += contribution

        return rho


# ============================================================
# OPERATOR ENGINE
# ============================================================

class QuantumOperatorEngine:

    @staticmethod
    def identity(
        dimension
    ):

        return np.eye(
            int(dimension),
            dtype=complex
        )

    @staticmethod
    def zero(
        dimension
    ):

        return np.zeros(
            (
                int(dimension),
                int(dimension)
            ),
            dtype=complex
        )

    @staticmethod
    def dagger(
        operator
    ):

        operator = np.asarray(
            operator,
            dtype=complex
        )

        return operator.conj().T

    @staticmethod
    def commutator(
        A,
        B
    ):

        A = np.asarray(
            A,
            dtype=complex
        )

        B = np.asarray(
            B,
            dtype=complex
        )

        return A @ B - B @ A

    @staticmethod
    def anticommutator(
        A,
        B
    ):

        A = np.asarray(
            A,
            dtype=complex
        )

        B = np.asarray(
            B,
            dtype=complex
        )

        return A @ B + B @ A

    @staticmethod
    def is_hermitian(
        operator,
        tolerance=1e-10
    ):

        operator = np.asarray(
            operator,
            dtype=complex
        )

        return bool(
            np.allclose(
                operator,
                operator.conj().T,
                atol=tolerance
            )
        )

    @staticmethod
    def is_unitary(
        operator,
        tolerance=1e-10
    ):

        operator = np.asarray(
            operator,
            dtype=complex
        )

        identity = np.eye(
            operator.shape[0]
        )

        return bool(
            np.allclose(
                operator.conj().T @ operator,
                identity,
                atol=tolerance
            )
        )


# ============================================================
# PAULI / QUBIT ENGINE
# ============================================================

class QubitEngine:

    I = np.array(
        [
            [1, 0],
            [0, 1]
        ],
        dtype=complex
    )

    X = np.array(
        [
            [0, 1],
            [1, 0]
        ],
        dtype=complex
    )

    Y = np.array(
        [
            [0, -1j],
            [1j, 0]
        ],
        dtype=complex
    )

    Z = np.array(
        [
            [1, 0],
            [0, -1]
        ],
        dtype=complex
    )

    @staticmethod
    def zero():

        return np.array(
            [1, 0],
            dtype=complex
        )

    @staticmethod
    def one():

        return np.array(
            [0, 1],
            dtype=complex
        )

    @staticmethod
    def plus():

        return (
            np.array(
                [1, 1],
                dtype=complex
            )
            / np.sqrt(2)
        )

    @staticmethod
    def minus():

        return (
            np.array(
                [1, -1],
                dtype=complex
            )
            / np.sqrt(2)
        )

    @staticmethod
    def plus_i():

        return (
            np.array(
                [1, 1j],
                dtype=complex
            )
            / np.sqrt(2)
        )

    @staticmethod
    def minus_i():

        return (
            np.array(
                [1, -1j],
                dtype=complex
            )
            / np.sqrt(2)
        )

    @staticmethod
    def tensor(
        *objects
    ):

        if not objects:
            raise ValueError(
                "At least one object required."
            )

        result = np.asarray(
            objects[0],
            dtype=complex
        )

        for obj in objects[1:]:

            result = np.kron(
                result,
                np.asarray(
                    obj,
                    dtype=complex
                )
            )

        return result

    @staticmethod
    def bell_state(
        index=0
    ):

        states = [

            np.array(
                [1, 0, 0, 1],
                dtype=complex
            ) / np.sqrt(2),

            np.array(
                [1, 0, 0, -1],
                dtype=complex
            ) / np.sqrt(2),

            np.array(
                [0, 1, 1, 0],
                dtype=complex
            ) / np.sqrt(2),

            np.array(
                [0, 1, -1, 0],
                dtype=complex
            ) / np.sqrt(2)
        ]

        index = int(index)

        if index not in range(4):
            raise ValueError(
                "Bell-state index must be 0..3."
            )

        return states[index]


# ============================================================
# SPIN ENGINE
# ============================================================

class SpinEngine:

    @staticmethod
    def spin_matrices(
        j
    ):

        j = float(j)

        if j < 0:
            raise ValueError(
                "Spin must be >= 0."
            )

        dimension = int(
            round(2 * j + 1)
        )

        m_values = np.arange(
            j,
            -j - 1,
            -1
        )

        Jz = np.diag(
            m_values
        ).astype(complex)

        Jplus = np.zeros(
            (dimension, dimension),
            dtype=complex
        )

        for col, m in enumerate(
            m_values
        ):

            target = m + 1

            matches = np.where(
                np.isclose(
                    m_values,
                    target
                )
            )[0]

            if matches.size:

                row = matches[0]

                Jplus[
                    row,
                    col
                ] = math.sqrt(
                    j * (j + 1)
                    - m * (m + 1)
                )

        Jminus = Jplus.conj().T

        Jx = (
            Jplus + Jminus
        ) / 2.0

        Jy = (
            Jplus - Jminus
        ) / (2.0j)

        return Jx, Jy, Jz


# ============================================================
# EXPECTATION ENGINE
# ============================================================

class ExpectationEngine:

    @staticmethod
    def state_expectation(
        state,
        operator
    ):

        state = QuantumValidator.normalize(
            state
        )

        operator = np.asarray(
            operator,
            dtype=complex
        )

        return np.vdot(
            state,
            operator @ state
        )

    @staticmethod
    def density_expectation(
        rho,
        operator
    ):

        rho = np.asarray(
            rho,
            dtype=complex
        )

        operator = np.asarray(
            operator,
            dtype=complex
        )

        return np.trace(
            rho @ operator
        )

    @staticmethod
    def variance(
        state,
        operator
    ):

        mean = (
            ExpectationEngine
            .state_expectation(
                state,
                operator
            )
        )

        mean_square = (
            ExpectationEngine
            .state_expectation(
                state,
                operator @ operator
            )
        )

        value = (
            mean_square
            - mean * mean
        )

        return float(
            max(
                0.0,
                np.real(value)
            )
        )

    @staticmethod
    def uncertainty(
        state,
        operator
    ):

        return math.sqrt(
            ExpectationEngine.variance(
                state,
                operator
            )
        )


# ============================================================
# POSITION / MOMENTUM ENGINE
# ============================================================

class ContinuousOperatorEngine:

    @staticmethod
    def position_operator(
        x
    ):

        x = np.asarray(
            x,
            dtype=float
        )

        return np.diag(
            x
        ).astype(complex)

    @staticmethod
    def momentum_operator(
        x
    ):

        x = np.asarray(
            x,
            dtype=float
        )

        n = len(x)

        if n < 2:
            raise ValueError(
                "At least two grid points required."
            )

        dx = float(
            np.mean(
                np.diff(x)
            )
        )

        derivative = np.zeros(
            (n, n),
            dtype=complex
        )

        for i in range(1, n - 1):

            derivative[
                i,
                i + 1
            ] = 1.0 / (2.0 * dx)

            derivative[
                i,
                i - 1
            ] = -1.0 / (2.0 * dx)

        return (
            -1j
            * QC.hbar
            * derivative
        )

    @staticmethod
    def kinetic_operator(
        x,
        mass
    ):

        x = np.asarray(
            x,
            dtype=float
        )

        n = len(x)

        if n < 3:
            raise ValueError(
                "At least three grid points required."
            )

        dx = float(
            np.mean(
                np.diff(x)
            )
        )

        laplacian = (
            -2.0 * np.eye(n)
        )

        laplacian += (
            np.eye(n, k=1)
            + np.eye(n, k=-1)
        )

        laplacian /= dx ** 2

        return (
            -(QC.hbar ** 2)
            / (2.0 * mass)
            * laplacian
        )


# ============================================================
# HAMILTONIAN ENGINE
# ============================================================

class HamiltonianEngine:

    @staticmethod
    def construct(
        kinetic,
        potential
    ):

        kinetic = np.asarray(
            kinetic,
            dtype=complex
        )

        potential = np.asarray(
            potential,
            dtype=float
        )

        if potential.ndim == 1:

            potential = np.diag(
                potential
            )

        return (
            kinetic
            + potential
        )

    @staticmethod
    def eigenvalues(
        H
    ):

        H = np.asarray(
            H,
            dtype=complex
        )

        if SCIPY_AVAILABLE:

            values = eigh(
                H,
                eigvals_only=True
            )

        else:

            values = np.linalg.eigvalsh(
                H
            )

        return np.real_if_close(
            values
        )

    @staticmethod
    def eigensystem(
        H
    ):

        H = np.asarray(
            H,
            dtype=complex
        )

        if SCIPY_AVAILABLE:

            values, vectors = eigh(
                H
            )

        else:

            values, vectors = np.linalg.eigh(
                H
            )

        return (
            np.real_if_close(values),
            vectors
        )

    @staticmethod
    def time_evolution_operator(
        H,
        time
    ):

        if not SCIPY_AVAILABLE:

            raise RuntimeError(
                "SciPy is required."
            )

        H = np.asarray(
            H,
            dtype=complex
        )

        return expm(
            -1j
            * H
            * time
            / QC.hbar
        )


# ============================================================
# SCHRÖDINGER ENGINE
# ============================================================

class SchrodingerEngine:

    @staticmethod
    def evolve(
        H,
        initial_state,
        time
    ):

        H = np.asarray(
            H,
            dtype=complex
        )

        psi = QuantumValidator.normalize(
            initial_state
        )

        U = (
            HamiltonianEngine
            .time_evolution_operator(
                H,
                time
            )
        )

        return QuantumValidator.normalize(
            U @ psi
        )

    @staticmethod
    def evolve_many(
        H,
        initial_state,
        times
    ):

        times = np.asarray(
            times,
            dtype=float
        )

        return np.array(
            [
                SchrodingerEngine.evolve(
                    H,
                    initial_state,
                    t
                )
                for t in times
            ]
        )

    @staticmethod
    def probability_density(
        state
    ):

        state = np.asarray(
            state,
            dtype=complex
        )

        return np.abs(state) ** 2


# ============================================================
# PARTICLE IN A BOX
# ============================================================

class ParticleInBox:

    @staticmethod
    def energy(
        n,
        mass,
        length
    ):

        n = int(n)

        if n <= 0:
            raise ValueError(
                "n must be >= 1."
            )

        return (
            n ** 2
            * math.pi ** 2
            * QC.hbar ** 2
            / (
                2.0
                * mass
                * length ** 2
            )
        )

    @staticmethod
    def wavefunction(
        n,
        x,
        length
    ):

        n = int(n)

        x = np.asarray(
            x,
            dtype=float
        )

        psi = (
            np.sqrt(2.0 / length)
            * np.sin(
                n
                * math.pi
                * x
                / length
            )
        )

        psi[
            (x < 0)
            |
            (x > length)
        ] = 0.0

        return psi.astype(complex)

    @staticmethod
    def probability_density(
        n,
        x,
        length
    ):

        psi = ParticleInBox.wavefunction(
            n,
            x,
            length
        )

        return np.abs(psi) ** 2


# ============================================================
# HARMONIC OSCILLATOR
# ============================================================

class HarmonicOscillator:

    @staticmethod
    def energy(
        n,
        omega
    ):

        n = int(n)

        return (
            QC.hbar
            * omega
            * (
                n + 0.5
            )
        )

    @staticmethod
    def annihilation_operator(
        dimension
    ):

        dimension = int(
            dimension
        )

        a = np.zeros(
            (dimension, dimension),
            dtype=complex
        )

        for n in range(
            1,
            dimension
        ):

            a[n - 1, n] = math.sqrt(n)

        return a

    @staticmethod
    def creation_operator(
        dimension
    ):

        return (
            HarmonicOscillator
            .annihilation_operator(
                dimension
            )
            .conj()
            .T
        )

    @staticmethod
    def hamiltonian(
        dimension,
        omega
    ):

        a = (
            HarmonicOscillator
            .annihilation_operator(
                dimension
            )
        )

        adag = a.conj().T

        return (
            QC.hbar
            * omega
            * (
                adag @ a
                + 0.5
                * np.eye(
                    dimension
                )
            )
        )


# ============================================================
# UNCERTAINTY ENGINE
# ============================================================

class UncertaintyEngine:

    @staticmethod
    def uncertainty_product(
        state,
        A,
        B
    ):

        dA = ExpectationEngine.uncertainty(
            state,
            A
        )

        dB = ExpectationEngine.uncertainty(
            state,
            B
        )

        return dA * dB

    @staticmethod
    def robertson_lower_bound(
        state,
        A,
        B
    ):

        comm = (
            QuantumOperatorEngine
            .commutator(
                A,
                B
            )
        )

        expectation = (
            ExpectationEngine
            .state_expectation(
                state,
                comm
            )
        )

        return abs(
            expectation
        ) / 2.0


# ============================================================
# DENSITY MATRIX ENGINE
# ============================================================

class DensityMatrixEngine:

    @staticmethod
    def from_state(
        state
    ):

        return QuantumStateEngine.density_matrix(
            state
        )

    @staticmethod
    def purity(
        rho
    ):

        rho = np.asarray(
            rho,
            dtype=complex
        )

        return float(
            np.real(
                np.trace(
                    rho @ rho
                )
            )
        )

    @staticmethod
    def entropy(
        rho,
        tolerance=1e-14
    ):

        rho = np.asarray(
            rho,
            dtype=complex
        )

        eigenvalues = np.linalg.eigvalsh(
            (
                rho
                + rho.conj().T
            ) / 2.0
        )

        eigenvalues = np.real(
            eigenvalues
        )

        eigenvalues = eigenvalues[
            eigenvalues > tolerance
        ]

        if len(eigenvalues) == 0:
            return 0.0

        return float(
            -np.sum(
                eigenvalues
                * np.log2(
                    eigenvalues
                )
            )
        )

    @staticmethod
    def partial_trace(
        rho,
        dimensions,
        subsystem
    ):
        """
        Partial trace using tensor reshaping.

        dimensions:
            [dA, dB, ...]

        subsystem:
            index of subsystem to trace out.
        """

        rho = np.asarray(
            rho,
            dtype=complex
        )

        dims = list(
            map(int, dimensions)
        )

        total_dimension = int(
            np.prod(dims)
        )

        if rho.shape != (
            total_dimension,
            total_dimension
        ):
            raise ValueError(
                "Density matrix shape does not "
                "match supplied dimensions."
            )

        subsystem = int(
            subsystem
        )

        if not (
            0 <= subsystem < len(dims)
        ):
            raise ValueError(
                "Invalid subsystem."
            )

        tensor = rho.reshape(
            dims + dims
        )

        result = np.trace(
            tensor,
            axis1=subsystem,
            axis2=subsystem + len(dims)
        )

        remaining = (
            dims[:subsystem]
            + dims[subsystem + 1:]
        )

        size = int(
            np.prod(remaining)
        )

        return result.reshape(
            size,
            size
        )


# ============================================================
# ENTANGLEMENT ENGINE
# ============================================================

class EntanglementEngine:

    @staticmethod
    def von_neumann_entropy(
        rho
    ):

        return DensityMatrixEngine.entropy(
            rho
        )

    @staticmethod
    def bipartite_entropy(
        state,
        dimensions,
        subsystem=1
    ):

        rho = (
            QuantumStateEngine
            .density_matrix(
                state
            )
        )

        reduced = (
            DensityMatrixEngine
            .partial_trace(
                rho,
                dimensions,
                subsystem
            )
        )

        return DensityMatrixEngine.entropy(
            reduced
        )

    @staticmethod
    def is_entangled_pure_bipartite(
        state,
        dimensions,
        tolerance=1e-9
    ):

        entropy = (
            EntanglementEngine
            .bipartite_entropy(
                state,
                dimensions
            )
        )

        return entropy > tolerance


# ============================================================
# FOURIER / MOMENTUM ENGINE
# ============================================================

class WavefunctionTransformEngine:

    @staticmethod
    def momentum_wavefunction(
        x,
        psi
    ):

        x = np.asarray(
            x,
            dtype=float
        )

        psi = np.asarray(
            psi,
            dtype=complex
        )

        if len(x) != len(psi):
            raise ValueError(
                "x and psi must have equal length."
            )

        dx = float(
            np.mean(
                np.diff(x)
            )
        )

        n = len(x)

        p = (
            2.0
            * math.pi
            * QC.hbar
            * np.fft.fftfreq(
                n,
                d=dx
            )
        )

        phi = (
            np.fft.fft(
                psi
            )
            * dx
            / np.sqrt(
                2.0
                * math.pi
                * QC.hbar
            )
        )

        p_shifted = np.fft.fftshift(
            p
        )

        phi_shifted = np.fft.fftshift(
            phi
        )

        return (
            p_shifted,
            phi_shifted
        )

    @staticmethod
    def normalize_wavefunction(
        x,
        psi
    ):

        x = np.asarray(
            x,
            dtype=float
        )

        psi = np.asarray(
            psi,
            dtype=complex
        )

        probability = (
            np.abs(psi) ** 2
        )

        norm = math.sqrt(
            float(
                np.trapezoid(
                    probability,
                    x
                )
            )
        )

        if norm <= 0:
            raise ValueError(
                "Wavefunction has zero norm."
            )

        return psi / norm


# ============================================================
# TUNNELING ENGINE
# ============================================================

class TunnelingEngine:

    @staticmethod
    def rectangular_barrier_probability(
        energy,
        barrier_height,
        width,
        mass
    ):
        """
        Exact textbook transmission formula for E < V0
        through a one-dimensional rectangular barrier.

        Returns a dimensionless transmission probability.
        """

        E = float(energy)
        V0 = float(barrier_height)
        a = float(width)
        m = float(mass)

        if E < 0:
            raise ValueError(
                "Energy must be >= 0."
            )

        if V0 <= E:
            # Above-barrier expression.
            k = (
                math.sqrt(
                    2.0 * m * E
                )
                / QC.hbar
            )

            q = (
                math.sqrt(
                    2.0 * m * (E - V0)
                )
                / QC.hbar
            )

            denominator = (
                1.0
                +
                (
                    V0 ** 2
                    * math.sin(q * a) ** 2
                    / (
                        4.0 * E * (E - V0)
                    )
                )
            )

            return float(
                1.0 / denominator
            )

        kappa = (
            math.sqrt(
                2.0 * m * (V0 - E)
            )
            / QC.hbar
        )

        sinh_term = math.sinh(
            kappa * a
        )

        denominator = (
            1.0
            +
            (
                V0 ** 2
                * sinh_term ** 2
                / (
                    4.0
                    * E
                    * (V0 - E)
                )
            )
        )

        return float(
            1.0 / denominator
        )


# ============================================================
# QUTIP ENGINE
# ============================================================

class QuTiPEngine:

    @staticmethod
    def available():

        return QUTIP_AVAILABLE

    @staticmethod
    def to_qobj(
        matrix,
        dims=None
    ):

        if not QUTIP_AVAILABLE:

            raise RuntimeError(
                "QuTiP is not installed."
            )

        matrix = np.asarray(
            matrix,
            dtype=complex
        )

        return qt.Qobj(
            matrix,
            dims=dims
        )

    @staticmethod
    def to_numpy(
        qobj
    ):

        return qobj.full()

    @staticmethod
    def evolve_lindblad(
        H,
        initial_state,
        times,
        collapse_operators=None,
        expectation_operators=None
    ):

        if not QUTIP_AVAILABLE:

            raise RuntimeError(
                "QuTiP is required for Lindblad evolution."
            )

        H_q = QuTiPEngine.to_qobj(
            H
        )

        psi = QuantumValidator.normalize(
            initial_state
        )

        psi_q = qt.Qobj(
            psi.reshape(
                -1,
                1
            )
        )

        collapse_q = []

        if collapse_operators:

            collapse_q = [
                QuTiPEngine.to_qobj(
                    op
                )
                for op in collapse_operators
            ]

        expectation_q = []

        if expectation_operators:

            expectation_q = [
                QuTiPEngine.to_qobj(
                    op
                )
                for op in expectation_operators
            ]

        result = qt.mesolve(
            H_q,
            psi_q,
            times,
            c_ops=collapse_q,
            e_ops=expectation_q
        )

        states = [
            state.full()
            for state in result.states
        ]

        return {
            "times": np.asarray(
                times
            ),

            "states": states,

            "expectations": result.expect,

            "backend": "QuTiP"
        }

    @staticmethod
    def monte_carlo(
        H,
        initial_state,
        times,
        collapse_operators,
        trajectories=10
    ):

        if not QUTIP_AVAILABLE:

            raise RuntimeError(
                "QuTiP is required."
            )

        H_q = QuTiPEngine.to_qobj(
            H
        )

        psi = QuantumValidator.normalize(
            initial_state
        )

        psi_q = qt.Qobj(
            psi.reshape(
                -1,
                1
            )
        )

        collapse_q = [
            QuTiPEngine.to_qobj(
                op
            )
            for op in collapse_operators
        ]

        result = qt.mcsolve(
            H_q,
            psi_q,
            times,
            c_ops=collapse_q,
            ntraj=trajectories
        )

        return {
            "times": np.asarray(
                times
            ),

            "states": [
                [
                    state.full()
                    for state in trajectory
                ]
                for trajectory in result.states
            ],

            "backend": "QuTiP",

            "trajectories": trajectories
        }


# ============================================================
# NUMERICAL SCHRÖDINGER SOLVER
# ============================================================

class NumericalSchrodingerSolver:

    @staticmethod
    def solve(
        H,
        initial_state,
        times
    ):

        if not SCIPY_AVAILABLE:

            raise RuntimeError(
                "SciPy is required."
            )

        H = np.asarray(
            H,
            dtype=complex
        )

        psi0 = QuantumValidator.normalize(
            initial_state
        )

        times = np.asarray(
            times,
            dtype=float
        )

        states = []

        for t in times:

            if abs(t) < 1e-15:

                psi = psi0.copy()

            else:

                U = expm(
                    -1j
                    * H
                    * t
                    / QC.hbar
                )

                psi = (
                    U @ psi0
                )

                psi = (
                    QuantumValidator
                    .normalize(psi)
                )

            states.append(
                psi
            )

        return np.asarray(
            states
        )


# ============================================================
# QUANTUM MEASUREMENT ENGINE
# ============================================================

class MeasurementEngine:

    @staticmethod
    def probabilities(
        state,
        basis=None
    ):

        state = QuantumValidator.normalize(
            state
        )

        if basis is None:

            return np.abs(
                state
            ) ** 2

        basis = np.asarray(
            basis,
            dtype=complex
        )

        probabilities = []

        for vector in basis:

            vector = QuantumValidator.normalize(
                vector
            )

            amplitude = np.vdot(
                vector,
                state
            )

            probabilities.append(
                abs(amplitude) ** 2
            )

        return np.asarray(
            probabilities
        )

    @staticmethod
    def projective_probability(
        state,
        projector
    ):

        value = (
            ExpectationEngine
            .state_expectation(
                state,
                projector
            )
        )

        return float(
            np.real(value)
        )

    @staticmethod
    def sample_measurement(
        state,
        basis=None,
        shots=1,
        seed=None
    ):

        probabilities = (
            MeasurementEngine
            .probabilities(
                state,
                basis
            )
        )

        probabilities = np.real(
            probabilities
        )

        probabilities = np.clip(
            probabilities,
            0,
            None
        )

        probabilities /= np.sum(
            probabilities
        )

        rng = np.random.default_rng(
            seed
        )

        samples = rng.choice(
            len(probabilities),
            size=int(shots),
            p=probabilities
        )

        counts = {
            int(i): int(
                np.sum(samples == i)
            )
            for i in range(
                len(probabilities)
            )
        }

        return {
            "probabilities": probabilities,
            "samples": samples,
            "counts": counts
        }


# ============================================================
# QUANTUM CHANNEL UTILITIES
# ============================================================

class QuantumChannelEngine:

    @staticmethod
    def apply_kraus(
        rho,
        kraus_operators
    ):

        rho = np.asarray(
            rho,
            dtype=complex
        )

        result = np.zeros_like(
            rho
        )

        for K in kraus_operators:

            K = np.asarray(
                K,
                dtype=complex
            )

            result += (
                K
                @ rho
                @ K.conj().T
            )

        return result

    @staticmethod
    def depolarizing(
        rho,
        probability
    ):

        p = float(probability)

        if not (
            0 <= p <= 1
        ):
            raise ValueError(
                "Probability must be between 0 and 1."
            )

        d = rho.shape[0]

        identity = np.eye(
            d,
            dtype=complex
        )

        return (
            (1.0 - p)
            * rho
            +
            p
            * identity
            / d
        )


# ============================================================
# QUANTUM FIELD-READY NUMERICAL HELPERS
# ============================================================

class QuantumGrid:

    @staticmethod
    def create(
        minimum,
        maximum,
        points
    ):

        if maximum <= minimum:
            raise ValueError(
                "maximum must exceed minimum."
            )

        if points < 2:
            raise ValueError(
                "At least two points required."
            )

        return np.linspace(
            minimum,
            maximum,
            int(points)
        )

    @staticmethod
    def gaussian_wavepacket(
        x,
        center,
        width,
        momentum,
        mass=QC.electron_mass
    ):

        x = np.asarray(
            x,
            dtype=float
        )

        if width <= 0:
            raise ValueError(
                "Width must be positive."
            )

        normalization = (
            1.0
            / (
                (2.0 * math.pi * width ** 2)
                ** 0.25
            )
        )

        phase = (
            1j
            * momentum
            * x
            / QC.hbar
        )

        envelope = np.exp(
            -(
                (x - center) ** 2
            )
            / (
                4.0 * width ** 2
            )
        )

        psi = (
            normalization
            * envelope
            * np.exp(phase)
        )

        return (
            WavefunctionTransformEngine
            .normalize_wavefunction(
                x,
                psi
            )
        )


# ============================================================
# QUANTUM REPORT
# ============================================================

class QuantumReport:

    @staticmethod
    def state_report(
        state,
        operators=None
    ):

        state = QuantumValidator.normalize(
            state
        )

        rho = (
            QuantumStateEngine
            .density_matrix(
                state
            )
        )

        report = {

            "dimension":
                len(state),

            "norm":
                QuantumValidator.norm(
                    state
                ),

            "normalized":
                QuantumValidator.is_normalized(
                    state
                ),

            "purity":
                DensityMatrixEngine.purity(
                    rho
                ),

            "entropy":
                DensityMatrixEngine.entropy(
                    rho
                ),

            "probabilities":
                np.abs(state) ** 2
        }

        if operators:

            expectation_values = {}

            for name, operator in (
                operators.items()
            ):

                expectation_values[name] = (
                    ExpectationEngine
                    .state_expectation(
                        state,
                        operator
                    )
                )

            report[
                "expectation_values"
            ] = expectation_values

        return report


# ============================================================
# VALIDATION TESTS
# ============================================================

class SM12Validator:

    @staticmethod
    def test_normalization():

        state = np.array(
            [1, 1j, 2],
            dtype=complex
        )

        normalized = (
            QuantumValidator
            .normalize(state)
        )

        return QuantumValidator.is_normalized(
            normalized
        )

    @staticmethod
    def test_pauli():

        commutator = (
            QubitEngine.X
            @ QubitEngine.Y
            -
            QubitEngine.Y
            @ QubitEngine.X
        )

        expected = (
            2j
            * QubitEngine.Z
        )

        return bool(
            np.allclose(
                commutator,
                expected
            )
        )

    @staticmethod
    def test_particle_box():

        energy = (
            ParticleInBox.energy(
                1,
                QC.electron_mass,
                1e-9
            )
        )

        return bool(
            np.isfinite(energy)
            and energy > 0
        )

    @staticmethod
    def test_harmonic_oscillator():

        H = (
            HarmonicOscillator
            .hamiltonian(
                10,
                1e15
            )
        )

        values = (
            HamiltonianEngine
            .eigenvalues(H)
        )

        return bool(
            len(values) == 10
            and np.all(
                np.diff(values)
                >= -1e-20
            )
        )

    @staticmethod
    def test_bell_state():

        state = (
            QubitEngine
            .bell_state(0)
        )

        entropy = (
            EntanglementEngine
            .bipartite_entropy(
                state,
                [2, 2],
                subsystem=1
            )
        )

        return bool(
            np.isclose(
                entropy,
                1.0,
                atol=1e-8
            )
        )

    @staticmethod
    def test_uncertainty():

        state = (
            QubitEngine
            .plus()
        )

        value = (
            UncertaintyEngine
            .uncertainty_product(
                state,
                QubitEngine.X,
                QubitEngine.Z
            )
        )

        return bool(
            np.isfinite(value)
        )

    @staticmethod
    def test_density_matrix():

        state = (
            QubitEngine
            .plus()
        )

        rho = (
            DensityMatrixEngine
            .from_state(state)
        )

        return (
            DensityMatrixEngine
            .purity(rho)
            > 0.999999
        )

    @staticmethod
    def test_tunneling():

        T = (
            TunnelingEngine
            .rectangular_barrier_probability(
                energy=1.0e-19,
                barrier_height=2.0e-19,
                width=1e-10,
                mass=QC.electron_mass
            )
        )

        return bool(
            0 <= T <= 1
        )

    @staticmethod
    def test_schrodinger():

        H = np.array(
            [
                [0, 0],
                [0, QC.hbar * 1e15]
            ],
            dtype=complex
        )

        psi = (
            QubitEngine
            .plus()
        )

        evolved = (
            SchrodingerEngine
            .evolve(
                H,
                psi,
                1e-15
            )
        )

        return QuantumValidator.is_normalized(
            evolved
        )

    @classmethod
    def run_all(cls):

        tests = {

            "normalization":
                cls.test_normalization(),

            "pauli_algebra":
                cls.test_pauli(),

            "particle_in_box":
                cls.test_particle_box(),

            "harmonic_oscillator":
                cls.test_harmonic_oscillator(),

            "bell_state_entanglement":
                cls.test_bell_state(),

            "uncertainty_engine":
                cls.test_uncertainty(),

            "density_matrix":
                cls.test_density_matrix(),

            "tunneling":
                cls.test_tunneling(),

            "schrodinger_evolution":
                cls.test_schrodinger()
        }

        tests["all_passed"] = all(
            tests.values()
        )

        return tests


# ============================================================
# UNIFIED SM12 ENGINE
# ============================================================

class QuantumMechanicsEngine:

    def __init__(
        self,
        config=None
    ):

        self.config = (
            config
            or SM12Config()
        )

        self.constants = QC

        self.states = QuantumStateEngine

        self.operators = QuantumOperatorEngine

        self.qubits = QubitEngine

        self.spin = SpinEngine

        self.expectation = ExpectationEngine

        self.continuous = (
            ContinuousOperatorEngine
        )

        self.hamiltonian = (
            HamiltonianEngine
        )

        self.schrodinger = (
            SchrodingerEngine
        )

        self.box = ParticleInBox

        self.oscillator = HarmonicOscillator

        self.uncertainty = UncertaintyEngine

        self.density = DensityMatrixEngine

        self.entanglement = EntanglementEngine

        self.transform = (
            WavefunctionTransformEngine
        )

        self.tunneling = TunnelingEngine

        self.measurement = MeasurementEngine

        self.channels = QuantumChannelEngine

        self.grid = QuantumGrid

        self.qutip = QuTiPEngine

    # --------------------------------------------------------
    # GENERAL CALCULATION ROUTER
    # --------------------------------------------------------

    def calculate(
        self,
        operation,
        **kwargs
    ):

        operation = (
            str(operation)
            .strip()
            .lower()
        )

        # ----------------------------------------------------
        # STATE
        # ----------------------------------------------------

        if operation == "normalize":

            return self.states.normalize(
                kwargs["state"]
            )

        if operation == "density_matrix":

            return self.states.density_matrix(
                kwargs["state"]
            )

        if operation == "basis_state":

            return self.states.basis_state(
                kwargs["dimension"],
                kwargs["index"]
            )

        # ----------------------------------------------------
        # OPERATORS
        # ----------------------------------------------------

        if operation == "commutator":

            return self.operators.commutator(
                kwargs["A"],
                kwargs["B"]
            )

        if operation == "anticommutator":

            return self.operators.anticommutator(
                kwargs["A"],
                kwargs["B"]
            )

        if operation == "dagger":

            return self.operators.dagger(
                kwargs["operator"]
            )

        # ----------------------------------------------------
        # EXPECTATION
        # ----------------------------------------------------

        if operation == "expectation":

            return self.expectation.state_expectation(
                kwargs["state"],
                kwargs["operator"]
            )

        if operation == "variance":

            return self.expectation.variance(
                kwargs["state"],
                kwargs["operator"]
            )

        if operation == "uncertainty":

            return self.expectation.uncertainty(
                kwargs["state"],
                kwargs["operator"]
            )

        # ----------------------------------------------------
        # HAMILTONIAN
        # ----------------------------------------------------

        if operation == "eigenvalues":

            return self.hamiltonian.eigenvalues(
                kwargs["H"]
            )

        if operation == "eigensystem":

            return self.hamiltonian.eigensystem(
                kwargs["H"]
            )

        # ----------------------------------------------------
        # SCHRÖDINGER
        # ----------------------------------------------------

        if operation == "evolve":

            return self.schrodinger.evolve(
                kwargs["H"],
                kwargs["state"],
                kwargs["time"]
            )

        if operation == "evolve_many":

            return self.schrodinger.evolve_many(
                kwargs["H"],
                kwargs["state"],
                kwargs["times"]
            )

        if operation == "probability_density":

            return self.schrodinger.probability_density(
                kwargs["state"]
            )

        # ----------------------------------------------------
        # PARTICLE IN BOX
        # ----------------------------------------------------

        if operation == "box_energy":

            return self.box.energy(
                kwargs["n"],
                kwargs["mass"],
                kwargs["length"]
            )

        if operation == "box_wavefunction":

            return self.box.wavefunction(
                kwargs["n"],
                kwargs["x"],
                kwargs["length"]
            )

        # ----------------------------------------------------
        # HARMONIC OSCILLATOR
        # ----------------------------------------------------

        if operation == "oscillator_energy":

            return self.oscillator.energy(
                kwargs["n"],
                kwargs["omega"]
            )

        if operation == "oscillator_hamiltonian":

            return self.oscillator.hamiltonian(
                kwargs["dimension"],
                kwargs["omega"]
            )

        # ----------------------------------------------------
        # TUNNELING
        # ----------------------------------------------------

        if operation == "tunneling":

            return self.tunneling.rectangular_barrier_probability(
                kwargs["energy"],
                kwargs["barrier_height"],
                kwargs["width"],
                kwargs["mass"]
            )

        # ----------------------------------------------------
        # QUBITS
        # ----------------------------------------------------

        if operation == "bell_state":

            return self.qubits.bell_state(
                kwargs.get("index", 0)
            )

        if operation == "qubit_tensor":

            return self.qubits.tensor(
                *kwargs["objects"]
            )

        # ----------------------------------------------------
        # ENTANGLEMENT
        # ----------------------------------------------------

        if operation == "entanglement_entropy":

            return self.entanglement.bipartite_entropy(
                kwargs["state"],
                kwargs["dimensions"],
                kwargs.get(
                    "subsystem",
                    1
                )
            )

        # ----------------------------------------------------
        # DENSITY MATRIX
        # ----------------------------------------------------

        if operation == "purity":

            return self.density.purity(
                kwargs["rho"]
            )

        if operation == "entropy":

            return self.density.entropy(
                kwargs["rho"]
            )

        if operation == "partial_trace":

            return self.density.partial_trace(
                kwargs["rho"],
                kwargs["dimensions"],
                kwargs["subsystem"]
            )

        # ----------------------------------------------------
        # MEASUREMENT
        # ----------------------------------------------------

        if operation == "measurement_probabilities":

            return self.measurement.probabilities(
                kwargs["state"],
                kwargs.get("basis")
            )

        if operation == "measure":

            return self.measurement.sample_measurement(
                kwargs["state"],
                kwargs.get("basis"),
                kwargs.get("shots", 1),
                kwargs.get("seed")
            )

        # ----------------------------------------------------
        # FOURIER
        # ----------------------------------------------------

        if operation == "momentum_wavefunction":

            return self.transform.momentum_wavefunction(
                kwargs["x"],
                kwargs["psi"]
            )

        # ----------------------------------------------------
        # QUTIP
        # ----------------------------------------------------

        if operation == "lindblad":

            return self.qutip.evolve_lindblad(
                kwargs["H"],
                kwargs["state"],
                kwargs["times"],
                kwargs.get(
                    "collapse_operators"
                ),
                kwargs.get(
                    "expectation_operators"
                )
            )

        if operation == "monte_carlo":

            return self.qutip.monte_carlo(
                kwargs["H"],
                kwargs["state"],
                kwargs["times"],
                kwargs["collapse_operators"],
                kwargs.get(
                    "trajectories",
                    10
                )
            )

        # ----------------------------------------------------
        # REPORT
        # ----------------------------------------------------

        if operation == "report":

            return QuantumReport.state_report(
                kwargs["state"],
                kwargs.get(
                    "operators"
                )
            )

        raise ValueError(
            f"Unknown SM12 operation: {operation}"
        )


# ============================================================
# MODULE WRAPPER
# ============================================================

class QuantumMechanicsModule:

    NAME = "SM12"

    TITLE = "Quantum Mechanics Engine"

    VERSION = "1.0"

    DESCRIPTION = (
        "Numerical quantum mechanics engine "
        "for states, operators, Hamiltonians, "
        "time evolution, measurement, "
        "entanglement and open quantum systems."
    )

    def __init__(self):

        self.engine = QuantumMechanicsEngine()

    def run(
        self,
        operation,
        **kwargs
    ):

        return self.engine.calculate(
            operation,
            **kwargs
        )

    def self_test(self):

        return SM12Validator.run_all()


# ============================================================
# GLOBAL ANJAY INSTANCE
# ============================================================

ANJAY_SM12 = QuantumMechanicsModule()


# ============================================================
# SELF TEST DISPLAY
# ============================================================

def sm12_self_test():

    print()
    print("=" * 72)
    print(
        "ANJAY AI — SM12"
    )
    print(
        "QUANTUM MECHANICS ENGINE"
    )
    print("=" * 72)

    results = (
        ANJAY_SM12.self_test()
    )

    for name, result in results.items():

        if name == "all_passed":
            continue

        print(
            f"{name:<35} : "
            f"{'PASS' if result else 'FAIL'}"
        )

    print("-" * 72)

    print(
        "QuTiP backend:",
        "AVAILABLE"
        if QUTIP_AVAILABLE
        else "NOT INSTALLED"
    )

    print(
        "SciPy backend:",
        "AVAILABLE"
        if SCIPY_AVAILABLE
        else "NOT INSTALLED"
    )

    print("-" * 72)

    print(
        "SM12 STATUS:",
        "READY"
        if results["all_passed"]
        else "CHECK REQUIRED"
    )

    print("=" * 72)

    return results


# ============================================================
# DEMONSTRATION
# ============================================================

def sm12_demo():

    print()
    print("=" * 72)
    print("SM12 DEMONSTRATION")
    print("=" * 72)

    # --------------------------------------------------------
    # QUBIT
    # --------------------------------------------------------

    psi = (
        QubitEngine
        .plus()
    )

    print(
        "\nQubit |+> state:"
    )

    print(psi)

    print(
        "Probabilities:",
        np.abs(psi) ** 2
    )

    # --------------------------------------------------------
    # EXPECTATION
    # --------------------------------------------------------

    ex = (
        ExpectationEngine
        .state_expectation(
            psi,
            QubitEngine.X
        )
    )

    print(
        "\n<X> =",
        ex
    )

    # --------------------------------------------------------
    # BELL STATE
    # --------------------------------------------------------

    bell = (
        QubitEngine
        .bell_state(0)
    )

    entropy = (
        EntanglementEngine
        .bipartite_entropy(
            bell,
            [2, 2],
            1
        )
    )

    print(
        "\nBell-state entanglement entropy =",
        entropy,
        "bits"
    )

    # --------------------------------------------------------
    # PARTICLE BOX
    # --------------------------------------------------------

    E1 = (
        ParticleInBox
        .energy(
            1,
            QC.electron_mass,
            1e-9
        )
    )

    print(
        "\nParticle-in-box E1 =",
        E1,
        "J"
    )

    print(
        "Particle-in-box E1 =",
        E1 / QC.e,
        "eV"
    )

    # --------------------------------------------------------
    # HARMONIC OSCILLATOR
    # --------------------------------------------------------

    oscillator_energy = (
        HarmonicOscillator
        .energy(
            0,
            1e15
        )
    )

    print(
        "\nHarmonic oscillator E0 =",
        oscillator_energy,
        "J"
    )

    # --------------------------------------------------------
    # TUNNELING
    # --------------------------------------------------------

    transmission = (
        TunnelingEngine
        .rectangular_barrier_probability(
            energy=1e-19,
            barrier_height=2e-19,
            width=1e-10,
            mass=QC.electron_mass
        )
    )

    print(
        "\nBarrier transmission =",
        transmission
    )

    print("=" * 72)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    sm12_self_test()

    sm12_demo()
