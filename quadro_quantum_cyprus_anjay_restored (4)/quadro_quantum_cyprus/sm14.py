"""
terminate
"""
# ============================================================
# ANJAY AI — SM14
# ASTROPHYSICS / ORBITAL / N-BODY COMPUTATION ENGINE
# ============================================================
#
# Features:
#   • Two-body orbital mechanics
#   • N-body gravitational simulation
#   • Velocity-Verlet integration
#   • Energy monitoring
#   • Momentum monitoring
#   • Escape velocity
#   • Orbital velocity
#   • Kepler calculations
#   • Schwarzschild radius
#   • Stellar surface gravity
#   • Stellar density
#   • Numerical simulation export
#   • Automatic stability checks
#
# Dependencies:
#   numpy
#
# ============================================================

from __future__ import annotations

import math
import json
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


# ============================================================
# CONSTANTS
# ============================================================

G = 6.67430e-11
C = 299_792_458.0
SOLAR_MASS = 1.98847e30
SOLAR_RADIUS = 6.957e8
AU = 1.495978707e11
EARTH_MASS = 5.9722e24
EARTH_RADIUS = 6.371e6


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM14Config:
    gravitational_constant: float = G
    softening: float = 1e-3
    dtype: object = np.float64
    max_steps: int = 1_000_000
    energy_tolerance: float = 1e-5


# ============================================================
# BASIC ASTROPHYSICS
# ============================================================

class AstroPhysics:

    @staticmethod
    def escape_velocity(mass: float, radius: float) -> float:
        """
        Escape velocity:
            v = sqrt(2GM/r)
        """
        if mass < 0 or radius <= 0:
            raise ValueError("Mass must be >= 0 and radius must be > 0.")

        return math.sqrt(2.0 * G * mass / radius)

    @staticmethod
    def orbital_velocity(mass: float, radius: float) -> float:
        """
        Circular orbital velocity:
            v = sqrt(GM/r)
        """
        if mass <= 0 or radius <= 0:
            raise ValueError("Mass and radius must be > 0.")

        return math.sqrt(G * mass / radius)

    @staticmethod
    def orbital_period(mass: float, radius: float) -> float:
        """
        Keplerian orbital period:
            T = 2*pi*sqrt(r^3/(GM))
        """
        if mass <= 0 or radius <= 0:
            raise ValueError("Mass and radius must be > 0.")

        return 2.0 * math.pi * math.sqrt(
            radius ** 3 / (G * mass)
        )

    @staticmethod
    def schwarzschild_radius(mass: float) -> float:
        """
        Schwarzschild radius:
            Rs = 2GM/c^2

        This is a classical relativistic scale calculation.
        """
        if mass < 0:
            raise ValueError("Mass must be >= 0.")

        return 2.0 * G * mass / (C ** 2)

    @staticmethod
    def density(mass: float, radius: float) -> float:
        """
        Average spherical density.
        """
        if mass < 0 or radius <= 0:
            raise ValueError("Invalid mass/radius.")

        volume = (4.0 / 3.0) * math.pi * radius ** 3
        return mass / volume

    @staticmethod
    def surface_gravity(mass: float, radius: float) -> float:
        """
        Surface gravity:
            g = GM/r^2
        """
        if mass < 0 or radius <= 0:
            raise ValueError("Invalid mass/radius.")

        return G * mass / (radius ** 2)

    @staticmethod
    def roche_limit(
        primary_mass: float,
        primary_radius: float,
        satellite_density: float,
    ) -> float:
        """
        Approximate fluid Roche limit:

            d ≈ 2.44 R (rho_primary/rho_satellite)^(1/3)
        """
        rho_primary = AstroPhysics.density(
            primary_mass,
            primary_radius
        )

        if satellite_density <= 0:
            raise ValueError("Satellite density must be > 0.")

        return 2.44 * primary_radius * (
            rho_primary / satellite_density
        ) ** (1.0 / 3.0)


# ============================================================
# BODY
# ============================================================

@dataclass
class CelestialBody:

    name: str
    mass: float
    position: np.ndarray
    velocity: np.ndarray
    radius: float = 0.0

    def __post_init__(self):

        self.position = np.asarray(
            self.position,
            dtype=np.float64
        )

        self.velocity = np.asarray(
            self.velocity,
            dtype=np.float64
        )

        if self.position.shape != (3,):
            raise ValueError(
                f"{self.name}: position must have shape (3,)."
            )

        if self.velocity.shape != (3,):
            raise ValueError(
                f"{self.name}: velocity must have shape (3,)."
            )

        if self.mass <= 0:
            raise ValueError(
                f"{self.name}: mass must be > 0."
            )

        if self.radius < 0:
            raise ValueError(
                f"{self.name}: radius cannot be negative."
            )


# ============================================================
# N-BODY ENGINE
# ============================================================

class NBodyEngine:

    def __init__(
        self,
        bodies: Iterable[CelestialBody],
        config: Optional[SM14Config] = None,
    ):

        self.config = config or SM14Config()

        self.bodies = list(bodies)

        if not self.bodies:
            raise ValueError("At least one celestial body is required.")

        self.n = len(self.bodies)

        self.masses = np.array(
            [b.mass for b in self.bodies],
            dtype=self.config.dtype
        )

        self.positions = np.array(
            [b.position for b in self.bodies],
            dtype=self.config.dtype
        )

        self.velocities = np.array(
            [b.velocity for b in self.bodies],
            dtype=self.config.dtype
        )

        self.names = [
            b.name for b in self.bodies
        ]

        self.time = 0.0

        self.history = []

        self.initial_energy = self.total_energy()

    # --------------------------------------------------------
    # ACCELERATION
    # --------------------------------------------------------

    def accelerations(
        self,
        positions: Optional[np.ndarray] = None,
    ) -> np.ndarray:

        if positions is None:
            positions = self.positions

        positions = np.asarray(
            positions,
            dtype=self.config.dtype
        )

        acceleration = np.zeros_like(positions)

        for i in range(self.n):

            delta = positions - positions[i]

            distance_squared = np.sum(
                delta * delta,
                axis=1
            )

            mask = np.arange(self.n) != i

            safe_distance_squared = (
                distance_squared[mask]
                + self.config.softening ** 2
            )

            inv_distance_cubed = (
                1.0 /
                (
                    safe_distance_squared
                    * np.sqrt(safe_distance_squared)
                )
            )

            acceleration[i] = self.config.gravitational_constant * np.sum(
                self.masses[mask, None]
                * delta[mask]
                * inv_distance_cubed[:, None],
                axis=0
            )

        return acceleration

    # --------------------------------------------------------
    # VELOCITY-VERLET STEP
    # --------------------------------------------------------

    def step(self, dt: float) -> None:

        if dt <= 0:
            raise ValueError("dt must be > 0.")

        old_acceleration = self.accelerations()

        self.positions += (
            self.velocities * dt
            + 0.5 * old_acceleration * dt ** 2
        )

        new_acceleration = self.accelerations()

        self.velocities += (
            0.5
            * (old_acceleration + new_acceleration)
            * dt
        )

        self.time += dt

    # --------------------------------------------------------
    # ENERGY
    # --------------------------------------------------------

    def kinetic_energy(self) -> float:

        velocity_squared = np.sum(
            self.velocities ** 2,
            axis=1
        )

        return float(
            0.5 * np.sum(
                self.masses * velocity_squared
            )
        )

    def potential_energy(self) -> float:

        total = 0.0

        for i in range(self.n):

            for j in range(i + 1, self.n):

                delta = (
                    self.positions[j]
                    - self.positions[i]
                )

                distance = math.sqrt(
                    float(np.dot(delta, delta))
                    + self.config.softening ** 2
                )

                total -= (
                    self.config.gravitational_constant
                    * self.masses[i]
                    * self.masses[j]
                    / distance
                )

        return float(total)

    def total_energy(self) -> float:

        return (
            self.kinetic_energy()
            + self.potential_energy()
        )

    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    def total_momentum(self) -> np.ndarray:

        return np.sum(
            self.masses[:, None]
            * self.velocities,
            axis=0
        )

    # --------------------------------------------------------
    # CENTER OF MASS
    # --------------------------------------------------------

    def center_of_mass(self) -> np.ndarray:

        total_mass = np.sum(self.masses)

        return (
            np.sum(
                self.positions
                * self.masses[:, None],
                axis=0
            )
            / total_mass
        )

    # --------------------------------------------------------
    # CENTER OF MASS VELOCITY
    # --------------------------------------------------------

    def center_of_mass_velocity(self) -> np.ndarray:

        total_mass = np.sum(self.masses)

        return (
            np.sum(
                self.velocities
                * self.masses[:, None],
                axis=0
            )
            / total_mass
        )

    # --------------------------------------------------------
    # ENERGY ERROR
    # --------------------------------------------------------

    def relative_energy_error(self) -> float:

        current = self.total_energy()

        denominator = max(
            abs(self.initial_energy),
            1e-300
        )

        return abs(
            current - self.initial_energy
        ) / denominator

    # --------------------------------------------------------
    # RECORD STATE
    # --------------------------------------------------------

    def record_state(self):

        self.history.append({
            "time": self.time,
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "energy": self.total_energy(),
        })

    # --------------------------------------------------------
    # RUN SIMULATION
    # --------------------------------------------------------

    def simulate(
        self,
        duration: float,
        dt: float,
        record_every: int = 1,
    ):

        if duration <= 0:
            raise ValueError("Duration must be > 0.")

        if dt <= 0:
            raise ValueError("dt must be > 0.")

        steps = int(math.ceil(duration / dt))

        if steps > self.config.max_steps:
            raise ValueError(
                f"Simulation requires {steps:,} steps, "
                f"exceeding max_steps={self.config.max_steps:,}."
            )

        self.history = []

        self.record_state()

        for step_index in range(1, steps + 1):

            self.step(dt)

            if (
                step_index % record_every == 0
                or step_index == steps
            ):
                self.record_state()

        return self.history

    # --------------------------------------------------------
    # EXPORT
    # --------------------------------------------------------

    def export_json(self, path: str | Path):

        path = Path(path)

        output = {
            "bodies": self.names,
            "samples": []
        }

        for state in self.history:

            output["samples"].append({
                "time": state["time"],
                "energy": state["energy"],
                "positions": state["positions"].tolist(),
                "velocities": state["velocities"].tolist(),
            })

        path.write_text(
            json.dumps(output, indent=2),
            encoding="utf-8"
        )

        return path

    def export_csv(self, path: str | Path):

        path = Path(path)

        with path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "time",
                "body",
                "x",
                "y",
                "z",
                "vx",
                "vy",
                "vz",
                "energy",
            ])

            for state in self.history:

                for i, name in enumerate(self.names):

                    p = state["positions"][i]
                    v = state["velocities"][i]

                    writer.writerow([
                        state["time"],
                        name,
                        p[0],
                        p[1],
                        p[2],
                        v[0],
                        v[1],
                        v[2],
                        state["energy"],
                    ])

        return path


# ============================================================
# ORBITAL ANALYZER
# ============================================================

class OrbitalAnalyzer:

    @staticmethod
    def specific_orbital_energy(
        central_mass: float,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> float:

        r = np.linalg.norm(position)
        v2 = np.dot(velocity, velocity)

        if r <= 0:
            raise ValueError("Position cannot be zero.")

        return float(
            0.5 * v2
            - G * central_mass / r
        )

    @staticmethod
    def semi_major_axis(
        central_mass: float,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> float:

        energy = OrbitalAnalyzer.specific_orbital_energy(
            central_mass,
            position,
            velocity
        )

        if energy == 0:
            return math.inf

        return -G * central_mass / (2.0 * energy)

    @staticmethod
    def angular_momentum(
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> np.ndarray:

        return np.cross(
            position,
            velocity
        )

    @staticmethod
    def eccentricity_vector(
        central_mass: float,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> np.ndarray:

        r = np.linalg.norm(position)

        h = OrbitalAnalyzer.angular_momentum(
            position,
            velocity
        )

        if r <= 0:
            raise ValueError("Position cannot be zero.")

        return (
            np.cross(
                velocity,
                h
            ) / (G * central_mass)
            - position / r
        )

    @staticmethod
    def eccentricity(
        central_mass: float,
        position: np.ndarray,
        velocity: np.ndarray,
    ) -> float:

        return float(
            np.linalg.norm(
                OrbitalAnalyzer.eccentricity_vector(
                    central_mass,
                    position,
                    velocity
                )
            )
        )


# ============================================================
# STELLAR ENGINE
# ============================================================

class StellarEngine:

    @staticmethod
    def solar_mass_ratio(mass: float) -> float:
        return mass / SOLAR_MASS

    @staticmethod
    def solar_radius_ratio(radius: float) -> float:
        return radius / SOLAR_RADIUS

    @staticmethod
    def main_sequence_lifetime(
        solar_mass_ratio: float
    ) -> float:
        """
        Very rough educational scaling:

            lifetime ~ 10 billion years / M^2.5

        Returns years.
        """
        if solar_mass_ratio <= 0:
            raise ValueError(
                "Solar mass ratio must be > 0."
            )

        return 1.0e10 / (
            solar_mass_ratio ** 2.5
        )

    @staticmethod
    def escape_velocity_kms(
        mass: float,
        radius: float
    ) -> float:

        return (
            AstroPhysics.escape_velocity(
                mass,
                radius
            ) / 1000.0
        )

    @staticmethod
    def schwarzschild_radius_km(
        mass: float
    ) -> float:

        return (
            AstroPhysics.schwarzschild_radius(
                mass
            ) / 1000.0
        )


# ============================================================
# SIMULATION DIAGNOSTICS
# ============================================================

class SimulationDiagnostics:

    @staticmethod
    def energy_statistics(history):

        if not history:
            raise ValueError("History is empty.")

        energies = np.array([
            state["energy"]
            for state in history
        ])

        return {
            "initial": float(energies[0]),
            "final": float(energies[-1]),
            "minimum": float(np.min(energies)),
            "maximum": float(np.max(energies)),
            "absolute_change": float(
                energies[-1] - energies[0]
            ),
            "relative_change": float(
                abs(energies[-1] - energies[0])
                / max(abs(energies[0]), 1e-300)
            ),
        }

    @staticmethod
    def center_of_mass_drift(history):

        if not history:
            raise ValueError("History is empty.")

        first = history[0]["positions"]

        last = history[-1]["positions"]

        first_com = np.mean(first, axis=0)
        last_com = np.mean(last, axis=0)

        return float(
            np.linalg.norm(last_com - first_com)
        )


# ============================================================
# EXTREME NUMBER HELPER
# ============================================================

class AstroNumberEngine:

    @staticmethod
    def scientific(value: float, digits: int = 8) -> str:

        if value == 0:
            return "0"

        return f"{value:.{digits}e}"

    @staticmethod
    def logarithmic_value(value: float) -> float:

        if value <= 0:
            raise ValueError(
                "Value must be > 0."
            )

        return math.log10(value)

    @staticmethod
    def order_of_magnitude(value: float) -> int:

        if value == 0:
            return 0

        return int(
            math.floor(
                math.log10(abs(value))
            )
        )


# ============================================================
# HIGH-LEVEL SM14
# ============================================================

class SM14:

    def __init__(
        self,
        config: Optional[SM14Config] = None
    ):

        self.config = config or SM14Config()

        self.astro = AstroPhysics()
        self.stars = StellarEngine()
        self.numbers = AstroNumberEngine()

    # --------------------------------------------------------
    # QUICK OBJECT ANALYSIS
    # --------------------------------------------------------

    def analyze_object(
        self,
        mass: float,
        radius: float,
    ):

        return {
            "mass_kg": mass,
            "radius_m": radius,
            "density_kg_m3":
                AstroPhysics.density(
                    mass,
                    radius
                ),
            "surface_gravity_m_s2":
                AstroPhysics.surface_gravity(
                    mass,
                    radius
                ),
            "escape_velocity_m_s":
                AstroPhysics.escape_velocity(
                    mass,
                    radius
                ),
            "escape_velocity_km_s":
                AstroPhysics.escape_velocity(
                    mass,
                    radius
                ) / 1000.0,
            "schwarzschild_radius_m":
                AstroPhysics.schwarzschild_radius(
                    mass
                ),
        }

    # --------------------------------------------------------
    # CREATE N-BODY SYSTEM
    # --------------------------------------------------------

    def create_system(
        self,
        bodies: Iterable[CelestialBody]
    ) -> NBodyEngine:

        return NBodyEngine(
            bodies,
            self.config
        )


# ============================================================
# DEMONSTRATION
# ============================================================

def sm14_demo():

    print("=" * 70)
    print("ANJAY AI — SM14 ASTROPHYSICS ENGINE")
    print("=" * 70)

    # --------------------------------------------------------
    # EARTH ANALYSIS
    # --------------------------------------------------------

    earth = CelestialBody(
        name="Earth",
        mass=EARTH_MASS,
        position=np.array([AU, 0.0, 0.0]),
        velocity=np.array([0.0, 29_784.6918, 0.0]),
        radius=EARTH_RADIUS
    )

    sun = CelestialBody(
        name="Sun",
        mass=SOLAR_MASS,
        position=np.array([0.0, 0.0, 0.0]),
        velocity=np.array([0.0, 0.0, 0.0]),
        radius=SOLAR_RADIUS
    )

    engine = SM14()

    result = engine.analyze_object(
        EARTH_MASS,
        EARTH_RADIUS
    )

    print("\nEARTH ANALYSIS")

    for key, value in result.items():
        print(f"{key:30s}: {value}")

    # --------------------------------------------------------
    # ORBIT ANALYSIS
    # --------------------------------------------------------

    position = np.array([
        AU,
        0.0,
        0.0
    ])

    velocity = np.array([
        0.0,
        math.sqrt(G * SOLAR_MASS / AU),
        0.0
    ])

    period = AstroPhysics.orbital_period(
        SOLAR_MASS,
        AU
    )

    semi_major = OrbitalAnalyzer.semi_major_axis(
        SOLAR_MASS,
        position,
        velocity
    )

    eccentricity = OrbitalAnalyzer.eccentricity(
        SOLAR_MASS,
        position,
        velocity
    )

    print("\nORBIT ANALYSIS")

    print(
        "Circular velocity:",
        AstroPhysics.orbital_velocity(
            SOLAR_MASS,
            AU
        ),
        "m/s"
    )

    print(
        "Orbital period:",
        period / (365.25 * 24 * 3600),
        "years"
    )

    print(
        "Semi-major axis:",
        semi_major / AU,
        "AU"
    )

    print(
        "Eccentricity:",
        eccentricity
    )

    # --------------------------------------------------------
    # N-BODY SYSTEM
    # --------------------------------------------------------

    system = engine.create_system([
        sun,
        earth
    ])

    print("\nN-BODY SYSTEM")

    print("Bodies:", system.names)

    print(
        "Initial energy:",
        system.total_energy()
    )

    print(
        "Initial momentum:",
        system.total_momentum()
    )

    # Short demonstration simulation.
    #
    # 1 day timestep.
    # 365 days.
    #

    start = time.perf_counter()

    system.simulate(
        duration=365.25 * 24 * 3600,
        dt=24 * 3600,
        record_every=10
    )

    elapsed = time.perf_counter() - start

    print(
        "Simulation samples:",
        len(system.history)
    )

    print(
        "Simulation time:",
        f"{elapsed:.4f}",
        "seconds"
    )

    print(
        "Relative energy error:",
        system.relative_energy_error()
    )

    # --------------------------------------------------------
    # STELLAR CALCULATIONS
    # --------------------------------------------------------

    print("\nSTELLAR CALCULATIONS")

    print(
        "Solar Schwarzschild radius:",
        StellarEngine.schwarzschild_radius_km(
            SOLAR_MASS
        ),
        "km"
    )

    print(
        "1 solar-mass main-sequence lifetime:",
        StellarEngine.main_sequence_lifetime(1.0),
        "years"
    )

    print("=" * 70)
    print("SM14 DEMO COMPLETE")
    print("=" * 70)


# ============================================================
# SAFE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        sm14_demo()

    except KeyboardInterrupt:
        print("\nSM14 interrupted.")

    except Exception as error:
        print("\nSM14 ERROR:")
        print(type(error).__name__, ":", error)
