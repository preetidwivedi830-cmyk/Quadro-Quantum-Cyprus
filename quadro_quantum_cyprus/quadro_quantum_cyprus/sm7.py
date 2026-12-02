"""
lololo
"""
# ============================================================
# ANJAY EXTREME SPACE ENGINE
# SM7 — ADVANCED EOS + ROTATING STARS + GRMHD FOUNDATION
# ============================================================

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
import math
import numpy as np


# ============================================================
# CONSTANTS
# ============================================================

G = 6.67430e-11
C = 299792458.0
MSUN = 1.98847e30
MU0 = 4.0 * math.pi * 1e-7


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM7Config:
    G: float = G
    c: float = C
    solar_mass: float = MSUN

    density_floor: float = 1e-12
    pressure_floor: float = 1e-12

    gamma_default: float = 2.0

    magnetic_floor: float = 1e-20

    enable_validation: bool = True


# ============================================================
# EOS BASE
# ============================================================

class EquationOfStateBase:
    """
    Base interface for relativistic equations of state.
    """

    def pressure(self, rho: float, eps: float = 0.0) -> float:
        raise NotImplementedError

    def internal_energy(self, rho: float, pressure: float) -> float:
        raise NotImplementedError

    def specific_enthalpy(self, rho: float, pressure: float) -> float:
        """
        h = 1 + eps + P/rho
        Geometrized c=1 convention.
        """
        eps = self.internal_energy(rho, pressure)
        return 1.0 + eps + pressure / max(rho, 1e-300)

    def sound_speed_squared(self, rho: float, eps: float = 0.0) -> float:
        raise NotImplementedError


# ============================================================
# POLYTROPIC EOS
# ============================================================

@dataclass
class PolytropicEOS(EquationOfStateBase):
    K: float
    gamma: float

    def __post_init__(self):
        if self.K <= 0:
            raise ValueError("K must be positive.")
        if self.gamma <= 1:
            raise ValueError("gamma must be > 1.")

    def pressure(self, rho: float, eps: float = 0.0) -> float:
        rho = max(float(rho), 0.0)
        return self.K * rho ** self.gamma

    def internal_energy(self, rho: float, pressure: float) -> float:
        if rho <= 0:
            return 0.0
        return pressure / ((self.gamma - 1.0) * rho)

    def sound_speed_squared(self, rho: float, eps: float = 0.0) -> float:
        rho = max(float(rho), 1e-300)

        P = self.pressure(rho, eps)
        h = self.specific_enthalpy(rho, P)

        cs2 = self.gamma * P / (rho * h)

        return float(np.clip(cs2, 0.0, 1.0))


# ============================================================
# PIECEWISE POLYTROPIC EOS
# ============================================================

@dataclass
class EOSPiece:
    rho_min: float
    rho_max: float
    K: float
    gamma: float


class PiecewisePolytropicEOS(EquationOfStateBase):
    """
    Piecewise-polytropic EOS.

    Each density interval uses:
        P = K rho^gamma
    """

    def __init__(self, pieces: Sequence[EOSPiece]):
        if not pieces:
            raise ValueError("At least one EOS piece is required.")

        self.pieces = sorted(
            list(pieces),
            key=lambda x: x.rho_min
        )

    def _find_piece(self, rho: float) -> EOSPiece:
        for piece in self.pieces:
            if piece.rho_min <= rho <= piece.rho_max:
                return piece

        if rho < self.pieces[0].rho_min:
            return self.pieces[0]

        return self.pieces[-1]

    def pressure(self, rho: float, eps: float = 0.0) -> float:
        piece = self._find_piece(rho)
        return piece.K * max(rho, 0.0) ** piece.gamma

    def internal_energy(self, rho: float, pressure: float) -> float:
        piece = self._find_piece(rho)

        if rho <= 0:
            return 0.0

        return pressure / ((piece.gamma - 1.0) * rho)

    def sound_speed_squared(self, rho: float, eps: float = 0.0) -> float:
        piece = self._find_piece(rho)

        P = self.pressure(rho)
        h = self.specific_enthalpy(rho, P)

        cs2 = piece.gamma * P / max(rho * h, 1e-300)

        return float(np.clip(cs2, 0.0, 1.0))


# ============================================================
# TABULATED EOS
# ============================================================

class TabulatedEOS(EquationOfStateBase):
    """
    Log-log interpolated EOS.

    Inputs:
        density table
        pressure table
    """

    def __init__(
        self,
        density: Sequence[float],
        pressure: Sequence[float]
    ):
        self.density = np.asarray(density, dtype=float)
        self.pressure_table = np.asarray(pressure, dtype=float)

        if len(self.density) != len(self.pressure_table):
            raise ValueError("Density and pressure tables must match.")

        if len(self.density) < 2:
            raise ValueError("At least two EOS points are required.")

        if np.any(self.density <= 0):
            raise ValueError("Density must be positive.")

        if np.any(self.pressure_table <= 0):
            raise ValueError("Pressure must be positive.")

        order = np.argsort(self.density)

        self.density = self.density[order]
        self.pressure_table = self.pressure_table[order]

        self.log_rho = np.log(self.density)
        self.log_pressure = np.log(self.pressure_table)

    def pressure(self, rho: float, eps: float = 0.0) -> float:
        rho = max(float(rho), self.density[0])

        rho = min(rho, self.density[-1])

        value = np.interp(
            math.log(rho),
            self.log_rho,
            self.log_pressure
        )

        return float(math.exp(value))

    def internal_energy(self, rho: float, pressure: float) -> float:
        if rho <= 0:
            return 0.0

        # Approximate cold EOS relation.
        return pressure / rho

    def sound_speed_squared(self, rho: float, eps: float = 0.0) -> float:
        rho = float(np.clip(
            rho,
            self.density[0],
            self.density[-1]
        ))

        i = np.searchsorted(self.density, rho)

        i = int(np.clip(i, 1, len(self.density) - 1))

        rho1 = self.density[i - 1]
        rho2 = self.density[i]

        P1 = self.pressure_table[i - 1]
        P2 = self.pressure_table[i]

        dPdrho = (P2 - P1) / (rho2 - rho1)

        cs2 = dPdrho / max(self.specific_enthalpy(
            rho,
            self.pressure(rho)
        ), 1e-300)

        return float(np.clip(cs2, 0.0, 1.0))


# ============================================================
# EOS ANALYZER
# ============================================================

class EOSAnalyzer:

    def __init__(self, eos: EquationOfStateBase):
        self.eos = eos

    def evaluate(
        self,
        rho: float,
        eps: float = 0.0
    ) -> dict:

        P = self.eos.pressure(rho, eps)
        h = self.eos.specific_enthalpy(rho, P)
        cs2 = self.eos.sound_speed_squared(rho, eps)

        return {
            "density": rho,
            "pressure": P,
            "specific_enthalpy": h,
            "sound_speed_squared": cs2,
            "sound_speed": math.sqrt(max(cs2, 0.0)),
            "causal": cs2 <= 1.0
        }


# ============================================================
# ROTATING STAR CONFIGURATION
# ============================================================

@dataclass
class RotatingStarConfig:
    mass: float
    radius: float

    angular_velocity: float

    moment_of_inertia_factor: float = 0.35

    differential_rotation_A: Optional[float] = None

    magnetic_field_strength: float = 0.0


# ============================================================
# ROTATING STAR ENGINE
# ============================================================

class RotatingStarEngine:

    def __init__(self, config: RotatingStarConfig):
        if config.mass <= 0:
            raise ValueError("Mass must be positive.")

        if config.radius <= 0:
            raise ValueError("Radius must be positive.")

        self.config = config

    @property
    def mass(self):
        return self.config.mass

    @property
    def radius(self):
        return self.config.radius

    @property
    def omega(self):
        return self.config.angular_velocity

    def moment_of_inertia(self) -> float:
        return (
            self.config.moment_of_inertia_factor
            * self.mass
            * self.radius ** 2
        )

    def angular_momentum(self) -> float:
        return self.moment_of_inertia() * self.omega

    def rotational_energy(self) -> float:
        I = self.moment_of_inertia()

        return 0.5 * I * self.omega ** 2

    def equatorial_velocity(self) -> float:
        return self.radius * self.omega

    def compactness(self) -> float:
        return (
            G * self.mass /
            (self.radius * C ** 2)
        )

    def break_up_angular_velocity(self) -> float:
        """
        Newtonian Kepler/mass-shedding estimate.
        """

        return math.sqrt(
            G * self.mass /
            self.radius ** 3
        )

    def break_up_frequency(self) -> float:
        return self.break_up_angular_velocity() / (2.0 * math.pi)

    def rotation_parameter(self) -> float:
        """
        Dimensionless Kerr-like estimate:
            a* = cJ/(GM^2)
        """

        J = self.angular_momentum()

        return (
            C * J /
            (G * self.mass ** 2)
        )

    def rotational_support_fraction(self) -> float:
        omega_k = self.break_up_angular_velocity()

        if omega_k <= 0:
            return 0.0

        return abs(self.omega) / omega_k

    def report(self) -> dict:

        return {
            "mass_kg": self.mass,
            "radius_m": self.radius,
            "angular_velocity_rad_s": self.omega,
            "frequency_hz": self.omega / (2.0 * math.pi),
            "equatorial_velocity_m_s": self.equatorial_velocity(),
            "moment_of_inertia_kg_m2": self.moment_of_inertia(),
            "angular_momentum_kg_m2_s": self.angular_momentum(),
            "rotational_energy_J": self.rotational_energy(),
            "compactness": self.compactness(),
            "breakup_frequency_hz": self.break_up_frequency(),
            "rotation_parameter": self.rotation_parameter(),
            "support_fraction": self.rotational_support_fraction()
        }


# ============================================================
# DIFFERENTIAL ROTATION
# ============================================================

class DifferentialRotation:

    @staticmethod
    def j_constant_law(
        omega_c: float,
        cylindrical_radius: float,
        A: float
    ) -> float:
        """
        Omega(varpi) = Omega_c / (1 + (varpi/A)^2)
        """

        if A <= 0:
            raise ValueError("A must be positive.")

        x = cylindrical_radius / A

        return omega_c / (1.0 + x * x)

    @staticmethod
    def keplerian_profile(
        central_mass: float,
        radius: float
    ) -> float:

        return math.sqrt(
            G * central_mass /
            max(radius ** 3, 1e-300)
        )

    @staticmethod
    def profile(
        radii: Sequence[float],
        omega_c: float,
        A: float
    ) -> np.ndarray:

        radii = np.asarray(radii, dtype=float)

        return omega_c / (
            1.0 + (radii / A) ** 2
        )


# ============================================================
# MAGNETIC FIELD ENGINE
# ============================================================

class MagneticFieldEngine:

    @staticmethod
    def dipole_field(
        position: Sequence[float],
        magnetic_moment: Sequence[float]
    ) -> np.ndarray:

        r = np.asarray(position, dtype=float)
        m = np.asarray(magnetic_moment, dtype=float)

        radius = np.linalg.norm(r)

        if radius <= 0:
            raise ValueError("Position cannot be zero.")

        rhat = r / radius

        coefficient = MU0 / (4.0 * math.pi * radius ** 3)

        return coefficient * (
            3.0 * rhat * np.dot(m, rhat) - m
        )

    @staticmethod
    def uniform_field(
        strength: float,
        direction: Sequence[float]
    ) -> np.ndarray:

        direction = np.asarray(direction, dtype=float)

        norm = np.linalg.norm(direction)

        if norm <= 0:
            raise ValueError("Direction cannot be zero.")

        return strength * direction / norm

    @staticmethod
    def magnetic_energy_density(
        B: Sequence[float]
    ) -> float:

        B = np.asarray(B, dtype=float)

        return float(
            np.dot(B, B) /
            (2.0 * MU0)
        )


# ============================================================
# RELATIVISTIC MAGNETIC QUANTITIES
# ============================================================

class RelativisticMagnetism:

    @staticmethod
    def magnetic_pressure(B_squared: float) -> float:
        """
        Geometrized/natural-unit style helper.
        """

        return 0.5 * B_squared

    @staticmethod
    def magnetization(
        B_squared: float,
        rho: float,
        h: float
    ) -> float:
        """
        sigma = b^2 / (rho h)
        """

        denominator = max(rho * h, 1e-300)

        return B_squared / denominator

    @staticmethod
    def alfven_speed_squared(
        B_squared: float,
        rho: float,
        h: float
    ) -> float:
        """
        Relativistic Alfvén speed:
            v_A^2 = b² / (rho h + b²)
        """

        denominator = rho * h + B_squared

        if denominator <= 0:
            return 0.0

        return float(
            np.clip(
                B_squared / denominator,
                0.0,
                1.0
            )
        )


# ============================================================
# GRMHD STATE
# ============================================================

@dataclass
class GRMHDState:
    rho: float
    pressure: float

    velocity: np.ndarray

    magnetic_field: np.ndarray

    specific_internal_energy: float = 0.0

    lorentz_factor: float = 1.0

    metric: Optional[np.ndarray] = None

    def __post_init__(self):

        self.velocity = np.asarray(
            self.velocity,
            dtype=float
        )

        self.magnetic_field = np.asarray(
            self.magnetic_field,
            dtype=float
        )

        if self.velocity.shape != (3,):
            raise ValueError("Velocity must have shape (3,).")

        if self.magnetic_field.shape != (3,):
            raise ValueError(
                "Magnetic field must have shape (3,)."
            )


# ============================================================
# SPECIAL RELATIVITY HELPERS
# ============================================================

class RelativisticKinematics:

    @staticmethod
    def lorentz_factor(velocity: Sequence[float]) -> float:

        v = np.asarray(velocity, dtype=float)

        beta2 = float(np.dot(v, v)) / C ** 2

        if beta2 >= 1.0:
            raise ValueError(
                "Velocity must be less than the speed of light."
            )

        return 1.0 / math.sqrt(
            1.0 - beta2
        )

    @staticmethod
    def velocity_to_beta(
        velocity: Sequence[float]
    ) -> np.ndarray:

        return np.asarray(
            velocity,
            dtype=float
        ) / C


# ============================================================
# IDEAL GRMHD STRESS-ENERGY HELPERS
# ============================================================

class IdealGRMHD:

    @staticmethod
    def four_velocity(
        velocity: Sequence[float]
    ) -> np.ndarray:

        velocity = np.asarray(
            velocity,
            dtype=float
        )

        gamma = RelativisticKinematics.lorentz_factor(
            velocity
        )

        u = np.empty(4, dtype=float)

        u[0] = gamma

        u[1:] = gamma * velocity / C

        return u

    @staticmethod
    def magnetic_four_vector(
        magnetic_field: Sequence[float],
        velocity: Sequence[float]
    ) -> np.ndarray:
        """
        Simplified flat-spacetime ideal-MHD helper.

        This is a foundation for the full 3+1 GRMHD
        implementation, not a complete curved-spacetime solver.
        """

        B = np.asarray(
            magnetic_field,
            dtype=float
        )

        v = np.asarray(
            velocity,
            dtype=float
        )

        gamma = RelativisticKinematics.lorentz_factor(v)

        B_dot_v = float(np.dot(B, v))

        b0 = gamma * B_dot_v / C

        b_space = (
            B / gamma
            + gamma * B_dot_v * v / C ** 2
        )

        return np.concatenate(
            ([b0], b_space)
        )

    @staticmethod
    def magnetic_invariant(
        b_four: Sequence[float]
    ) -> float:
        """
        Minkowski signature (-,+,+,+).
        """

        b = np.asarray(
            b_four,
            dtype=float
        )

        return float(
            -b[0] ** 2 +
            np.dot(b[1:], b[1:])
        )

    @staticmethod
    def stress_energy_tensor(
        rho: float,
        pressure: float,
        specific_internal_energy: float,
        velocity: Sequence[float],
        magnetic_field: Sequence[float]
    ) -> np.ndarray:
        """
        Ideal relativistic MHD stress-energy tensor.

        Uses a simplified flat-spacetime formulation.
        """

        u = IdealGRMHD.four_velocity(velocity)

        b = IdealGRMHD.magnetic_four_vector(
            magnetic_field,
            velocity
        )

        b2 = IdealGRMHD.magnetic_invariant(b)

        h = (
            1.0
            + specific_internal_energy
            + pressure / max(rho, 1e-300)
        )

        w = rho * h

        p_star = pressure + 0.5 * b2

        T = np.zeros((4, 4), dtype=float)

        eta = np.diag(
            [-1.0, 1.0, 1.0, 1.0]
        )

        for mu in range(4):
            for nu in range(4):

                T[mu, nu] = (
                    (w + b2)
                    * u[mu]
                    * u[nu]
                    + p_star * eta[mu, nu]
                    - b[mu] * b[nu]
                )

        return T


# ============================================================
# ROTATING MAGNETIZED STAR MODEL
# ============================================================

class MagnetizedRotatingStar:

    def __init__(
        self,
        star: RotatingStarEngine,
        magnetic_field: float = 0.0
    ):

        self.star = star
        self.magnetic_field = magnetic_field

    def magnetic_energy(self) -> float:
        """
        Uniform-field volume estimate.
        """

        B = self.magnetic_field
        R = self.star.radius

        volume = (
            4.0 / 3.0
            * math.pi
            * R ** 3
        )

        energy_density = (
            B ** 2 /
            (2.0 * MU0)
        )

        return energy_density * volume

    def magnetic_to_rotational_ratio(self) -> float:

        Erot = self.star.rotational_energy()

        if Erot <= 0:
            return math.inf

        return self.magnetic_energy() / Erot

    def report(self) -> dict:

        result = self.star.report()

        result.update({
            "magnetic_field_T": self.magnetic_field,
            "magnetic_energy_J": self.magnetic_energy(),
            "magnetic_to_rotational_ratio":
                self.magnetic_to_rotational_ratio()
        })

        return result


# ============================================================
# GRMHD CONSERVED VARIABLES
# ============================================================

class GRMHDConserved:

    @staticmethod
    def compute(
        state: GRMHDState,
        eos: EquationOfStateBase
    ) -> dict:

        rho = max(state.rho, 1e-300)
        P = max(state.pressure, 0.0)

        v = np.asarray(
            state.velocity,
            dtype=float
        )

        B = np.asarray(
            state.magnetic_field,
            dtype=float
        )

        gamma = RelativisticKinematics.lorentz_factor(v)

        h = eos.specific_enthalpy(rho, P)

        B2 = float(np.dot(B, B))

        v2 = float(np.dot(v, v))

        # Simplified flat-spacetime quantities.

        D = rho * gamma

        tau = (
            rho * h * gamma ** 2
            - P
            - rho * gamma
        )

        momentum = (
            rho * h
            * gamma ** 2
            * v / C ** 2
        )

        return {
            "D": float(D),
            "tau": float(tau),
            "momentum": momentum,
            "B": B.copy(),
            "B_squared": B2,
            "lorentz_factor": gamma,
            "specific_enthalpy": h,
            "velocity_squared": v2
        }


# ============================================================
# ROTATING STAR GRID
# ============================================================

class RotatingStarGrid:

    def __init__(
        self,
        radius: float,
        resolution: int = 128
    ):

        if resolution < 4:
            raise ValueError(
                "Resolution must be >= 4."
            )

        self.radius = float(radius)
        self.resolution = int(resolution)

        self.r = np.linspace(
            0.0,
            self.radius,
            self.resolution
        )

        self.omega = np.zeros(
            self.resolution
        )

        self.density = np.zeros(
            self.resolution
        )

        self.pressure = np.zeros(
            self.resolution
        )

        self.magnetic_field = np.zeros(
            self.resolution
        )

    def set_uniform_rotation(
        self,
        angular_velocity: float
    ):

        self.omega[:] = angular_velocity

    def set_differential_rotation(
        self,
        omega_c: float,
        A: float
    ):

        self.omega = DifferentialRotation.profile(
            self.r,
            omega_c,
            A
        )

    def set_density_profile(
        self,
        density_function: Callable[[float], float]
    ):

        self.density = np.array([
            density_function(float(r))
            for r in self.r
        ])

    def apply_eos(
        self,
        eos: EquationOfStateBase
    ):

        self.pressure = np.array([
            eos.pressure(float(rho))
            for rho in self.density
        ])

    def set_magnetic_profile(
        self,
        field_function: Callable[[float], float]
    ):

        self.magnetic_field = np.array([
            field_function(float(r))
            for r in self.r
        ])

    def rotational_velocity(self) -> np.ndarray:

        return self.r * self.omega

    def rotational_kinetic_density(
        self
    ) -> np.ndarray:

        v = self.rotational_velocity()

        return 0.5 * self.density * v ** 2

    def summary(self) -> dict:

        velocity = self.rotational_velocity()

        return {
            "radius": self.radius,
            "resolution": self.resolution,
            "maximum_density":
                float(np.max(self.density)),
            "maximum_pressure":
                float(np.max(self.pressure)),
            "maximum_angular_velocity":
                float(np.max(self.omega)),
            "maximum_rotational_velocity":
                float(np.max(velocity)),
            "maximum_magnetic_field":
                float(np.max(self.magnetic_field))
        }


# ============================================================
# SM7 VALIDATOR
# ============================================================

class SM7Validator:

    @staticmethod
    def validate_eos(
        eos: EquationOfStateBase,
        densities: Sequence[float]
    ) -> dict:

        densities = np.asarray(
            densities,
            dtype=float
        )

        pressures = np.array([
            eos.pressure(float(rho))
            for rho in densities
        ])

        sound_speeds = np.array([
            eos.sound_speed_squared(float(rho))
            for rho in densities
        ])

        return {
            "positive_pressure":
                bool(np.all(pressures >= 0.0)),
            "causal_sound_speed":
                bool(np.all(sound_speeds <= 1.0 + 1e-12)),
            "finite_pressure":
                bool(np.all(np.isfinite(pressures))),
            "finite_sound_speed":
                bool(np.all(np.isfinite(sound_speeds)))
        }

    @staticmethod
    def validate_rotating_star(
        star: RotatingStarEngine
    ) -> dict:

        v = star.equatorial_velocity()

        omega_k = star.break_up_angular_velocity()

        return {
            "positive_mass":
                star.mass > 0,

            "positive_radius":
                star.radius > 0,

            "subluminal_equatorial_velocity":
                abs(v) < C,

            "below_newtonian_breakup":
                abs(star.omega) <= omega_k
                if omega_k > 0 else False,

            "finite_results":
                all(
                    math.isfinite(x)
                    for x in [
                        star.moment_of_inertia(),
                        star.angular_momentum(),
                        star.rotational_energy()
                    ]
                )
        }

    @staticmethod
    def validate_grmhd_state(
        state: GRMHDState
    ) -> dict:

        v2 = float(
            np.dot(
                state.velocity,
                state.velocity
            )
        )

        return {
            "positive_density":
                state.rho > 0,

            "nonnegative_pressure":
                state.pressure >= 0,

            "subluminal_velocity":
                v2 < C ** 2,

            "finite_velocity":
                bool(
                    np.all(
                        np.isfinite(state.velocity)
                    )
                ),

            "finite_magnetic_field":
                bool(
                    np.all(
                        np.isfinite(
                            state.magnetic_field
                        )
                    )
                )
        }


# ============================================================
# SM7 UNIFIED ENGINE
# ============================================================

class AdvancedRelativisticAstrophysicsEngine:

    def __init__(
        self,
        config: Optional[SM7Config] = None
    ):

        self.config = config or SM7Config()

    def create_polytrope(
        self,
        K: float,
        gamma: float
    ) -> PolytropicEOS:

        return PolytropicEOS(
            K=K,
            gamma=gamma
        )

    def create_piecewise_eos(
        self,
        pieces: Sequence[EOSPiece]
    ) -> PiecewisePolytropicEOS:

        return PiecewisePolytropicEOS(
            pieces
        )

    def create_rotating_star(
        self,
        mass: float,
        radius: float,
        angular_velocity: float,
        moment_of_inertia_factor: float = 0.35
    ) -> RotatingStarEngine:

        config = RotatingStarConfig(
            mass=mass,
            radius=radius,
            angular_velocity=angular_velocity,
            moment_of_inertia_factor=
                moment_of_inertia_factor
        )

        return RotatingStarEngine(config)

    def analyze_eos(
        self,
        eos: EquationOfStateBase,
        density: float
    ) -> dict:

        return EOSAnalyzer(eos).evaluate(
            density
        )

    def create_grmhd_state(
        self,
        rho: float,
        pressure: float,
        velocity: Sequence[float],
        magnetic_field: Sequence[float],
        specific_internal_energy: float = 0.0
    ) -> GRMHDState:

        gamma = RelativisticKinematics.lorentz_factor(
            velocity
        )

        return GRMHDState(
            rho=rho,
            pressure=pressure,
            velocity=np.asarray(
                velocity,
                dtype=float
            ),
            magnetic_field=np.asarray(
                magnetic_field,
                dtype=float
            ),
            specific_internal_energy=
                specific_internal_energy,
            lorentz_factor=gamma
        )

    def grmhd_conserved(
        self,
        state: GRMHDState,
        eos: EquationOfStateBase
    ) -> dict:

        return GRMHDConserved.compute(
            state,
            eos
        )

    def stress_energy(
        self,
        state: GRMHDState
    ) -> np.ndarray:

        return IdealGRMHD.stress_energy_tensor(
            rho=state.rho,
            pressure=state.pressure,
            specific_internal_energy=
                state.specific_internal_energy,
            velocity=state.velocity,
            magnetic_field=state.magnetic_field
        )


# ============================================================
# GLOBAL ENGINE
# ============================================================

ANJAY_SM7 = AdvancedRelativisticAstrophysicsEngine()


# ============================================================
# SELF TEST
# ============================================================

def sm7_self_test():

    print("=" * 60)
    print("ANJAY SM7 SELF TEST")
    print("=" * 60)

    # --------------------------------------------------------
    # EOS
    # --------------------------------------------------------

    eos = ANJAY_SM7.create_polytrope(
        K=1.0,
        gamma=2.0
    )

    eos_result = ANJAY_SM7.analyze_eos(
        eos,
        density=1.0
    )

    print("\nEOS:")
    print(eos_result)

    eos_validation = SM7Validator.validate_eos(
        eos,
        [0.1, 0.5, 1.0, 2.0]
    )

    print("\nEOS validation:")
    print(eos_validation)

    # --------------------------------------------------------
    # ROTATING STAR
    # --------------------------------------------------------

    star = ANJAY_SM7.create_rotating_star(
        mass=1.4 * MSUN,
        radius=12000.0,
        angular_velocity=2.0 * math.pi * 700.0
    )

    print("\nROTATING STAR:")
    print(star.report())

    print("\nRotating-star validation:")
    print(
        SM7Validator.validate_rotating_star(
            star
        )
    )

    # --------------------------------------------------------
    # MAGNETIC FIELD
    # --------------------------------------------------------

    B = MagneticFieldEngine.uniform_field(
        strength=1e8,
        direction=[0.0, 0.0, 1.0]
    )

    print("\nMAGNETIC FIELD:")
    print(B)

    print(
        "Magnetic energy density:",
        MagneticFieldEngine.magnetic_energy_density(B)
    )

    # --------------------------------------------------------
    # GRMHD STATE
    # --------------------------------------------------------

    state = ANJAY_SM7.create_grmhd_state(
        rho=1.0,
        pressure=0.1,
        velocity=[0.01 * C, 0.0, 0.0],
        magnetic_field=[1e-2, 0.0, 0.0],
        specific_internal_energy=0.15
    )

    print("\nGRMHD STATE:")
    print(
        SM7Validator.validate_grmhd_state(
            state
        )
    )

    conserved = ANJAY_SM7.grmhd_conserved(
        state,
        eos
    )

    print("\nGRMHD CONSERVED VARIABLES:")
    for key, value in conserved.items():
        print(key, "=", value)

    # --------------------------------------------------------
    # STRESS ENERGY
    # --------------------------------------------------------

    T = ANJAY_SM7.stress_energy(
        state
    )

    print("\nSTRESS-ENERGY TENSOR:")
    print(T)

    # --------------------------------------------------------
    # GRID
    # --------------------------------------------------------

    grid = RotatingStarGrid(
        radius=12000.0,
        resolution=64
    )

    grid.set_differential_rotation(
        omega_c=2.0 * math.pi * 1000.0,
        A=6000.0
    )

    grid.set_density_profile(
        lambda r:
            max(
                0.0,
                1.0 - (r / 12000.0) ** 2
            )
    )

    grid.apply_eos(eos)

    grid.set_magnetic_profile(
        lambda r:
            1e8 * max(
                0.0,
                1.0 - (r / 12000.0) ** 2
            )
    )

    print("\nROTATING STAR GRID:")
    print(grid.summary())

    print("\n" + "=" * 60)
    print("SM7 SELF TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    sm7_self_test()
