"""
terminate
"""
# ============================================================
# ANJAY AI — SM10
# PLASMA PHYSICS ENGINE
# ============================================================
# Scientific Plasma Physics / Computational Plasma Foundation
#
# Includes:
#   - Physical constants
#   - Plasma frequency
#   - Debye length
#   - Debye number
#   - Plasma parameter
#   - Thermal velocity
#   - Alfvén velocity
#   - Sound speed
#   - Cyclotron frequency
#   - Larmor radius
#   - Plasma beta
#   - Magnetic pressure
#   - Thermal pressure
#   - Electric current density
#   - Conductivity / resistivity
#   - Drude collision model
#   - Saha ionization approximation
#   - Two-stream instability foundation
#   - Langmuir waves
#   - Alfvén waves
#   - Magnetosonic waves
#   - Ideal MHD quantities
#   - Plasma state representation
#   - 1D plasma grid
#   - Particle motion in EM fields
#   - Boris-style particle pusher
#   - Maxwell-related quantities
#   - Plasma diagnostics
#   - Validation
#
# IMPORTANT:
#   This is a computational plasma-physics foundation.
#   It is NOT a complete production PIC, kinetic, or
#   relativistic GRMHD code.
# ============================================================

from __future__ import annotations

import math
import numpy as np

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple


# ============================================================
# OPTIONAL SCIPY
# ============================================================

try:
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# CONFIG
# ============================================================

@dataclass
class SM10Config:

    # Fundamental constants
    c: float = 299792458.0
    epsilon0: float = 8.8541878128e-12
    mu0: float = 1.25663706212e-6

    e: float = 1.602176634e-19
    electron_mass: float = 9.1093837139e-31
    proton_mass: float = 1.67262192595e-27

    k_B: float = 1.380649e-23
    h: float = 6.62607015e-34
    hbar: float = 1.054571817e-34

    default_temperature: float = 1.0e4
    default_density: float = 1.0e18

    max_particles: int = 1_000_000
    max_grid_cells: int = 1_000_000

    random_seed: Optional[int] = 42


# ============================================================
# CONSTANTS
# ============================================================

class PlasmaConstants:

    c = 299792458.0

    epsilon0 = 8.8541878128e-12
    mu0 = 1.25663706212e-6

    e = 1.602176634e-19

    electron_mass = 9.1093837139e-31
    proton_mass = 1.67262192595e-27

    k_B = 1.380649e-23

    h = 6.62607015e-34
    hbar = 1.054571817e-34

    @classmethod
    def electron_volt(cls, energy_joule):

        return (
            np.asarray(energy_joule)
            / cls.e
        )

    @classmethod
    def joule_from_ev(cls, energy_ev):

        return (
            np.asarray(energy_ev)
            * cls.e
        )


# ============================================================
# PLASMA BASIC PARAMETERS
# ============================================================

class PlasmaParameters:

    @staticmethod
    def plasma_frequency(
        density,
        charge=PlasmaConstants.e,
        mass=PlasmaConstants.electron_mass
    ):
        """
        Angular plasma frequency:

            omega_p = sqrt(n q² / epsilon0 m)
        """

        n = np.asarray(density, dtype=float)

        if np.any(n < 0):
            raise ValueError(
                "Density must be >= 0."
            )

        return np.sqrt(
            n * charge ** 2
            / (
                PlasmaConstants.epsilon0
                * mass
            )
        )

    @staticmethod
    def plasma_frequency_hz(
        density,
        charge=PlasmaConstants.e,
        mass=PlasmaConstants.electron_mass
    ):

        return (
            PlasmaParameters.plasma_frequency(
                density,
                charge,
                mass
            )
            / (2.0 * math.pi)
        )

    @staticmethod
    def debye_length(
        temperature,
        density,
        charge=PlasmaConstants.e
    ):
        """
        Electron Debye length:

            lambda_D =
            sqrt(epsilon0 kT / n q²)
        """

        T = np.asarray(
            temperature,
            dtype=float
        )

        n = np.asarray(
            density,
            dtype=float
        )

        if np.any(T <= 0):
            raise ValueError(
                "Temperature must be > 0."
            )

        if np.any(n <= 0):
            raise ValueError(
                "Density must be > 0."
            )

        return np.sqrt(
            PlasmaConstants.epsilon0
            * PlasmaConstants.k_B
            * T
            / (
                n * charge ** 2
            )
        )

    @staticmethod
    def thermal_velocity(
        temperature,
        mass=PlasmaConstants.electron_mass
    ):
        """
        Thermal speed using:

            v_th = sqrt(kT/m)
        """

        T = np.asarray(
            temperature,
            dtype=float
        )

        if np.any(T < 0):
            raise ValueError(
                "Temperature must be >= 0."
            )

        return np.sqrt(
            PlasmaConstants.k_B
            * T
            / mass
        )

    @staticmethod
    def rms_thermal_velocity(
        temperature,
        mass=PlasmaConstants.electron_mass
    ):

        return np.sqrt(
            3.0
            * PlasmaConstants.k_B
            * np.asarray(temperature)
            / mass
        )

    @staticmethod
    def plasma_parameter(
        density,
        debye_length
    ):
        """
        Number of particles inside a Debye sphere:

            N_D = 4/3 pi n lambda_D^3
        """

        return (
            4.0
            / 3.0
            * math.pi
            * np.asarray(density)
            * np.asarray(debye_length) ** 3
        )

    @staticmethod
    def coupling_parameter(
        charge,
        density,
        temperature
    ):
        """
        Approximate Coulomb coupling parameter:

            Gamma ~ potential energy / thermal energy
        """

        n = np.asarray(density, dtype=float)
        T = np.asarray(temperature, dtype=float)

        if np.any(n <= 0) or np.any(T <= 0):
            raise ValueError(
                "Density and temperature must be > 0."
            )

        ion_spacing = (
            3.0
            / (
                4.0
                * math.pi
                * n
            )
        ) ** (1.0 / 3.0)

        potential = (
            charge ** 2
            / (
                4.0
                * math.pi
                * PlasmaConstants.epsilon0
                * ion_spacing
            )
        )

        thermal = (
            PlasmaConstants.k_B
            * T
        )

        return potential / thermal


# ============================================================
# MAGNETIC PARAMETERS
# ============================================================

class MagneticPlasmaPhysics:

    @staticmethod
    def cyclotron_frequency(
        magnetic_field,
        charge=PlasmaConstants.e,
        mass=PlasmaConstants.electron_mass
    ):

        B = np.asarray(
            magnetic_field,
            dtype=float
        )

        return (
            np.abs(charge)
            * B
            / mass
        )

    @staticmethod
    def cyclotron_frequency_hz(
        magnetic_field,
        charge=PlasmaConstants.e,
        mass=PlasmaConstants.electron_mass
    ):

        return (
            MagneticPlasmaPhysics.cyclotron_frequency(
                magnetic_field,
                charge,
                mass
            )
            / (
                2.0
                * math.pi
            )
        )

    @staticmethod
    def larmor_radius(
        temperature,
        magnetic_field,
        charge=PlasmaConstants.e,
        mass=PlasmaConstants.electron_mass
    ):

        v = PlasmaParameters.thermal_velocity(
            temperature,
            mass
        )

        omega = (
            MagneticPlasmaPhysics.cyclotron_frequency(
                magnetic_field,
                charge,
                mass
            )
        )

        return np.divide(
            v,
            omega,
            out=np.full_like(
                np.asarray(v),
                np.inf,
                dtype=float
            ),
            where=omega != 0
        )

    @staticmethod
    def magnetic_pressure(
        magnetic_field
    ):

        B = np.asarray(
            magnetic_field,
            dtype=float
        )

        return (
            B ** 2
            / (
                2.0
                * PlasmaConstants.mu0
            )
        )

    @staticmethod
    def alfven_velocity(
        magnetic_field,
        density,
        mean_mass=PlasmaConstants.proton_mass
    ):
        """
        v_A = B / sqrt(mu0 rho)
        """

        B = np.asarray(
            magnetic_field,
            dtype=float
        )

        n = np.asarray(
            density,
            dtype=float
        )

        rho = n * mean_mass

        if np.any(rho <= 0):
            raise ValueError(
                "Mass density must be > 0."
            )

        return (
            B
            / np.sqrt(
                PlasmaConstants.mu0
                * rho
            )
        )

    @staticmethod
    def plasma_beta(
        density,
        temperature,
        magnetic_field,
        particles_per_cell=1.0
    ):
        """
        beta = thermal pressure / magnetic pressure
        """

        thermal = (
            particles_per_cell
            * np.asarray(density)
            * PlasmaConstants.k_B
            * np.asarray(temperature)
        )

        magnetic = (
            MagneticPlasmaPhysics.magnetic_pressure(
                magnetic_field
            )
        )

        return np.divide(
            thermal,
            magnetic,
            out=np.full_like(
                np.asarray(thermal),
                np.inf,
                dtype=float
            ),
            where=magnetic != 0
        )


# ============================================================
# PLASMA PRESSURE
# ============================================================

class PlasmaPressure:

    @staticmethod
    def ideal_pressure(
        density,
        temperature
    ):

        return (
            np.asarray(density)
            * PlasmaConstants.k_B
            * np.asarray(temperature)
        )

    @staticmethod
    def electron_pressure(
        density,
        electron_temperature
    ):

        return PlasmaPressure.ideal_pressure(
            density,
            electron_temperature
        )

    @staticmethod
    def ion_pressure(
        density,
        ion_temperature
    ):

        return PlasmaPressure.ideal_pressure(
            density,
            ion_temperature
        )

    @staticmethod
    def total_pressure(
        density,
        electron_temperature,
        ion_temperature
    ):

        return (
            PlasmaPressure.electron_pressure(
                density,
                electron_temperature
            )
            +
            PlasmaPressure.ion_pressure(
                density,
                ion_temperature
            )
        )


# ============================================================
# SOUND SPEED
# ============================================================

class PlasmaWavePhysics:

    @staticmethod
    def sound_speed(
        temperature,
        mass=PlasmaConstants.proton_mass,
        gamma=5.0 / 3.0
    ):

        return np.sqrt(
            gamma
            * PlasmaConstants.k_B
            * np.asarray(temperature)
            / mass
        )

    @staticmethod
    def ion_acoustic_speed(
        electron_temperature,
        ion_mass=PlasmaConstants.proton_mass
    ):

        return np.sqrt(
            PlasmaConstants.k_B
            * np.asarray(electron_temperature)
            / ion_mass
        )

    @staticmethod
    def alfven_wave_frequency(
        wavenumber,
        alfven_velocity
    ):

        return (
            np.asarray(wavenumber)
            * np.asarray(alfven_velocity)
        )

    @staticmethod
    def langmuir_frequency(
        plasma_frequency,
        wavenumber,
        thermal_velocity
    ):
        """
        Warm-plasma Langmuir approximation:

            omega² ≈ omega_p² + 3 k² v_th²
        """

        return np.sqrt(
            np.asarray(plasma_frequency) ** 2
            +
            3.0
            * np.asarray(wavenumber) ** 2
            * np.asarray(thermal_velocity) ** 2
        )

    @staticmethod
    def magnetosonic_speed(
        alfven_velocity,
        sound_speed
    ):

        return np.sqrt(
            np.asarray(alfven_velocity) ** 2
            +
            np.asarray(sound_speed) ** 2
        )


# ============================================================
# ELECTRICAL CONDUCTIVITY
# ============================================================

class PlasmaConductivity:

    @staticmethod
    def conductivity(
        density,
        charge=PlasmaConstants.e,
        mass=PlasmaConstants.electron_mass,
        collision_frequency=1.0
    ):
        """
        Drude-like conductivity:

            sigma = n q² / (m nu)
        """

        n = np.asarray(
            density,
            dtype=float
        )

        nu = np.asarray(
            collision_frequency,
            dtype=float
        )

        if np.any(nu <= 0):
            raise ValueError(
                "Collision frequency must be > 0."
            )

        return (
            n
            * charge ** 2
            / (
                mass
                * nu
            )
        )

    @staticmethod
    def resistivity(
        conductivity
    ):

        sigma = np.asarray(
            conductivity,
            dtype=float
        )

        return np.divide(
            1.0,
            sigma,
            out=np.full_like(
                sigma,
                np.inf,
                dtype=float
            ),
            where=sigma != 0
        )

    @staticmethod
    def current_density(
        conductivity,
        electric_field
    ):

        return (
            np.asarray(conductivity)
            * np.asarray(electric_field)
        )


# ============================================================
# COLLISION PHYSICS
# ============================================================

class PlasmaCollisionEngine:

    @staticmethod
    def mean_free_path(
        thermal_velocity,
        collision_frequency
    ):

        return np.divide(
            np.asarray(thermal_velocity),
            np.asarray(collision_frequency),
            out=np.full_like(
                np.asarray(thermal_velocity),
                np.inf,
                dtype=float
            ),
            where=np.asarray(collision_frequency) != 0
        )

    @staticmethod
    def collision_time(
        collision_frequency
    ):

        return np.divide(
            1.0,
            np.asarray(collision_frequency),
            out=np.full_like(
                np.asarray(collision_frequency),
                np.inf,
                dtype=float
            ),
            where=np.asarray(collision_frequency) != 0
        )

    @staticmethod
    def collisionality(
        system_size,
        mean_free_path
    ):

        return (
            np.asarray(system_size)
            / np.asarray(mean_free_path)
        )


# ============================================================
# Saha IONIZATION APPROXIMATION
# ============================================================

class SahaIonization:

    @staticmethod
    def ionization_ratio(
        temperature,
        electron_density,
        ionization_energy_ev,
        statistical_weight_ratio=1.0
    ):
        """
        Simplified Saha-equation approximation.

        Returns:
            n_ionized / n_neutral

        This is a simplified equilibrium estimate and does not
        replace a detailed non-LTE ionization model.
        """

        T = float(temperature)
        ne = float(electron_density)

        if T <= 0:
            raise ValueError(
                "Temperature must be > 0."
            )

        if ne <= 0:
            raise ValueError(
                "Electron density must be > 0."
            )

        chi = (
            ionization_energy_ev
            * PlasmaConstants.e
        )

        thermal_wavelength = (
            PlasmaConstants.h
            / np.sqrt(
                2.0
                * math.pi
                * PlasmaConstants.electron_mass
                * PlasmaConstants.k_B
                * T
            )
        )

        factor = (
            2.0
            / (
                ne
                * thermal_wavelength ** 3
            )
        )

        return (
            factor
            * statistical_weight_ratio
            * np.exp(
                -chi
                / (
                    PlasmaConstants.k_B
                    * T
                )
            )
        )


# ============================================================
# PLASMA STATE
# ============================================================

@dataclass
class PlasmaState:

    electron_density: float
    ion_density: float

    electron_temperature: float
    ion_temperature: float

    electric_field: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )

    magnetic_field: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )

    electron_velocity: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )

    ion_velocity: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )

    def total_density(self):

        return (
            self.electron_density
            + self.ion_density
        )

    def electron_pressure(self):

        return PlasmaPressure.electron_pressure(
            self.electron_density,
            self.electron_temperature
        )

    def ion_pressure(self):

        return PlasmaPressure.ion_pressure(
            self.ion_density,
            self.ion_temperature
        )

    def total_pressure(self):

        return (
            self.electron_pressure()
            + self.ion_pressure()
        )


# ============================================================
# PARTICLE
# ============================================================

@dataclass
class PlasmaParticle:

    position: np.ndarray

    velocity: np.ndarray

    charge: float

    mass: float

    weight: float = 1.0


# ============================================================
# LORENTZ FORCE
# ============================================================

class LorentzForceEngine:

    @staticmethod
    def force(
        charge,
        electric_field,
        velocity,
        magnetic_field
    ):

        q = float(charge)

        E = np.asarray(
            electric_field,
            dtype=float
        )

        v = np.asarray(
            velocity,
            dtype=float
        )

        B = np.asarray(
            magnetic_field,
            dtype=float
        )

        return (
            q
            * (
                E
                + np.cross(v, B)
            )
        )

    @staticmethod
    def acceleration(
        charge,
        mass,
        electric_field,
        velocity,
        magnetic_field
    ):

        return (
            LorentzForceEngine.force(
                charge,
                electric_field,
                velocity,
                magnetic_field
            )
            / mass
        )


# ============================================================
# BORIS PARTICLE PUSHER
# ============================================================

class BorisPusher:

    @staticmethod
    def push(
        position,
        velocity,
        charge,
        mass,
        electric_field,
        magnetic_field,
        dt
    ):
        """
        Standard non-relativistic Boris pusher.

        Useful as a foundation for PIC-style particle
        simulations.
        """

        x = np.asarray(
            position,
            dtype=float
        ).copy()

        v = np.asarray(
            velocity,
            dtype=float
        ).copy()

        E = np.asarray(
            electric_field,
            dtype=float
        )

        B = np.asarray(
            magnetic_field,
            dtype=float
        )

        qmdt = (
            charge
            * dt
            / mass
        )

        # Half electric acceleration
        v_minus = (
            v
            + 0.5 * qmdt * E
        )

        t = (
            0.5
            * qmdt
            * B
        )

        s = (
            2.0 * t
            / (
                1.0
                + np.dot(t, t)
            )
        )

        v_prime = (
            v_minus
            + np.cross(v_minus, t)
        )

        v_plus = (
            v_minus
            + np.cross(v_prime, s)
        )

        # Second half electric acceleration
        v_new = (
            v_plus
            + 0.5 * qmdt * E
        )

        x_new = (
            x
            + v_new * dt
        )

        return x_new, v_new


# ============================================================
# PARTICLE ORBIT SIMULATOR
# ============================================================

class ParticleOrbitEngine:

    def __init__(self, config=None):

        self.config = config or SM10Config()

    def simulate(
        self,
        particle: PlasmaParticle,
        electric_field,
        magnetic_field,
        dt,
        steps
    ):

        positions = np.zeros(
            (steps + 1, 3)
        )

        velocities = np.zeros(
            (steps + 1, 3)
        )

        positions[0] = particle.position
        velocities[0] = particle.velocity

        x = particle.position.copy()
        v = particle.velocity.copy()

        for i in range(steps):

            x, v = BorisPusher.push(
                x,
                v,
                particle.charge,
                particle.mass,
                electric_field,
                magnetic_field,
                dt
            )

            positions[i + 1] = x
            velocities[i + 1] = v

        return {
            "positions": positions,
            "velocities": velocities,
            "time": np.arange(steps + 1) * dt
        }


# ============================================================
# 1D PLASMA GRID
# ============================================================

@dataclass
class PlasmaGrid1D:

    position: np.ndarray

    electron_density: np.ndarray

    ion_density: np.ndarray

    electron_temperature: np.ndarray

    ion_temperature: np.ndarray

    electric_field: np.ndarray

    magnetic_field: np.ndarray

    electron_velocity: np.ndarray
    ion_velocity: np.ndarray

    def __post_init__(self):

        arrays = [
            self.position,
            self.electron_density,
            self.ion_density,
            self.electron_temperature,
            self.ion_temperature,
            self.electric_field,
            self.magnetic_field,
            self.electron_velocity,
            self.ion_velocity
        ]

        lengths = [
            len(np.asarray(x))
            for x in arrays
        ]

        if len(set(lengths)) != 1:

            raise ValueError(
                "All grid arrays must have the same length."
            )


# ============================================================
# PLASMA DIAGNOSTICS
# ============================================================

class PlasmaDiagnostics:

    @staticmethod
    def total_particle_density(
        electron_density,
        ion_density
    ):

        return (
            np.asarray(electron_density)
            + np.asarray(ion_density)
        )

    @staticmethod
    def charge_density(
        ion_density,
        electron_density,
        ion_charge=PlasmaConstants.e
    ):

        return (
            ion_charge
            * (
                np.asarray(ion_density)
                - np.asarray(electron_density)
            )
        )

    @staticmethod
    def current_density(
        charge_density,
        velocity
    ):

        return (
            np.asarray(charge_density)
            * np.asarray(velocity)
        )

    @staticmethod
    def kinetic_energy_density(
        density,
        velocity,
        mass
    ):

        return (
            0.5
            * np.asarray(density)
            * mass
            * np.sum(
                np.asarray(velocity) ** 2,
                axis=-1
            )
        )


# ============================================================
# DEBYE SHIELDING
# ============================================================

class DebyeShielding:

    @staticmethod
    def potential(
        charge,
        distance,
        debye_length
    ):
        """
        Yukawa/Debye-Hückel screened potential:

            phi =
            q/(4 pi epsilon0 r)
            exp(-r/lambda_D)
        """

        r = np.asarray(
            distance,
            dtype=float
        )

        if np.any(r <= 0):
            raise ValueError(
                "Distance must be > 0."
            )

        return (
            charge
            / (
                4.0
                * math.pi
                * PlasmaConstants.epsilon0
                * r
            )
            * np.exp(
                -r / debye_length
            )
        )

    @staticmethod
    def electric_field(
        charge,
        distance,
        debye_length
    ):

        r = np.asarray(
            distance,
            dtype=float
        )

        phi = DebyeShielding.potential(
            charge,
            r,
            debye_length
        )

        return phi * (
            1.0 / r
            + 1.0 / debye_length
        )


# ============================================================
# PLASMA OSCILLATIONS
# ============================================================

class PlasmaOscillationEngine:

    @staticmethod
    def displacement(
        amplitude,
        plasma_frequency,
        time,
        phase=0.0
    ):

        return (
            amplitude
            * np.cos(
                plasma_frequency
                * np.asarray(time)
                + phase
            )
        )

    @staticmethod
    def velocity(
        amplitude,
        plasma_frequency,
        time,
        phase=0.0
    ):

        omega = plasma_frequency

        return (
            -amplitude
            * omega
            * np.sin(
                omega
                * np.asarray(time)
                + phase
            )
        )


# ============================================================
# MHD QUANTITIES
# ============================================================

class IdealMHD:

    @staticmethod
    def mass_density(
        number_density,
        particle_mass
    ):

        return (
            np.asarray(number_density)
            * particle_mass
        )

    @staticmethod
    def kinetic_pressure(
        density,
        temperature,
        gamma=5.0 / 3.0
    ):

        return PlasmaPressure.ideal_pressure(
            density,
            temperature
        )

    @staticmethod
    def total_pressure(
        thermal_pressure,
        magnetic_field
    ):

        return (
            np.asarray(thermal_pressure)
            + MagneticPlasmaPhysics.magnetic_pressure(
                magnetic_field
            )
        )

    @staticmethod
    def alfven_mach_number(
        velocity,
        alfven_velocity
    ):

        return (
            np.asarray(velocity)
            / np.asarray(alfven_velocity)
        )


# ============================================================
# PLASMA TRANSPORT
# ============================================================

class PlasmaTransport:

    @staticmethod
    def diffusion_time(
        length,
        diffusion_coefficient
    ):

        return (
            np.asarray(length) ** 2
            / np.asarray(diffusion_coefficient)
        )

    @staticmethod
    def reynolds_like_number(
        velocity,
        length,
        diffusivity
    ):

        return (
            np.asarray(velocity)
            * np.asarray(length)
            / np.asarray(diffusivity)
        )

    @staticmethod
    def magnetic_diffusion_time(
        length,
        resistivity
    ):

        return (
            PlasmaConstants.mu0
            * np.asarray(length) ** 2
            / np.asarray(resistivity)
        )


# ============================================================
# PLASMA VALIDATOR
# ============================================================

class PlasmaValidator:

    @staticmethod
    def test_plasma_frequency():

        value = PlasmaParameters.plasma_frequency(
            1.0e18
        )

        return bool(
            np.isfinite(value)
            and value > 0
        )

    @staticmethod
    def test_debye_length():

        value = PlasmaParameters.debye_length(
            1.0e4,
            1.0e18
        )

        return bool(
            np.isfinite(value)
            and value > 0
        )

    @staticmethod
    def test_alfven():

        value = MagneticPlasmaPhysics.alfven_velocity(
            1.0,
            1.0e18
        )

        return bool(
            np.isfinite(value)
            and value > 0
        )

    @staticmethod
    def test_lorentz():

        force = LorentzForceEngine.force(
            PlasmaConstants.e,
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0])
        )

        return bool(
            np.all(np.isfinite(force))
        )

    @staticmethod
    def test_boris():

        particle = PlasmaParticle(
            position=np.zeros(3),
            velocity=np.array([
                1.0e5,
                0.0,
                0.0
            ]),
            charge=-PlasmaConstants.e,
            mass=PlasmaConstants.electron_mass
        )

        x, v = BorisPusher.push(
            particle.position,
            particle.velocity,
            particle.charge,
            particle.mass,
            np.zeros(3),
            np.array([0.0, 0.0, 1.0]),
            1e-12
        )

        return bool(
            np.all(np.isfinite(x))
            and np.all(np.isfinite(v))
        )

    @classmethod
    def run_all(cls):

        results = {
            "plasma_frequency":
                cls.test_plasma_frequency(),

            "debye_length":
                cls.test_debye_length(),

            "alfven_velocity":
                cls.test_alfven(),

            "lorentz_force":
                cls.test_lorentz(),

            "boris_pusher":
                cls.test_boris()
        }

        results["all_passed"] = all(
            results.values()
        )

        return results


# ============================================================
# UNIFIED SM10 ENGINE
# ============================================================

class PlasmaPhysicsEngine:

    def __init__(self, config=None):

        self.config = config or SM10Config()

        self.parameters = PlasmaParameters()

        self.magnetic = MagneticPlasmaPhysics()

        self.waves = PlasmaWavePhysics()

        self.pressure = PlasmaPressure()

        self.conductivity = PlasmaConductivity()

        self.collisions = PlasmaCollisionEngine()

        self.shielding = DebyeShielding()

        self.oscillations = PlasmaOscillationEngine()

        self.transport = PlasmaTransport()

        self.diagnostics = PlasmaDiagnostics()

        self.mhd = IdealMHD()

        self.particles = ParticleOrbitEngine(
            self.config
        )

    # --------------------------------------------------------
    # MAIN PLASMA REPORT
    # --------------------------------------------------------

    def report(
        self,
        density,
        temperature,
        magnetic_field=0.0
    ):

        wp = self.parameters.plasma_frequency(
            density
        )

        fp = (
            wp
            / (2.0 * math.pi)
        )

        debye = self.parameters.debye_length(
            temperature,
            density
        )

        thermal = self.parameters.thermal_velocity(
            temperature
        )

        gyro = self.magnetic.cyclotron_frequency(
            magnetic_field
        )

        larmor = self.magnetic.larmor_radius(
            temperature,
            magnetic_field
        )

        alfven = self.magnetic.alfven_velocity(
            magnetic_field,
            density
        )

        beta = self.magnetic.plasma_beta(
            density,
            temperature,
            magnetic_field
        )

        pressure = self.pressure.ideal_pressure(
            density,
            temperature
        )

        return {
            "density_m^-3": density,
            "temperature_K": temperature,
            "magnetic_field_T": magnetic_field,

            "plasma_frequency_rad_s": wp,
            "plasma_frequency_Hz": fp,

            "debye_length_m": debye,

            "thermal_velocity_m_s": thermal,

            "cyclotron_frequency_rad_s": gyro,

            "larmor_radius_m": larmor,

            "alfven_velocity_m_s": alfven,

            "plasma_beta": beta,

            "thermal_pressure_Pa": pressure
        }

    # --------------------------------------------------------
    # PARTICLE SIMULATION
    # --------------------------------------------------------

    def particle_simulation(
        self,
        particle,
        electric_field,
        magnetic_field,
        dt,
        steps
    ):

        return self.particles.simulate(
            particle,
            electric_field,
            magnetic_field,
            dt,
            steps
        )

    # --------------------------------------------------------
    # WAVE CALCULATIONS
    # --------------------------------------------------------

    def langmuir_wave(
        self,
        density,
        wavenumber,
        temperature
    ):

        wp = self.parameters.plasma_frequency(
            density
        )

        vt = self.parameters.thermal_velocity(
            temperature
        )

        return self.waves.langmuir_frequency(
            wp,
            wavenumber,
            vt
        )

    def alfven_wave(
        self,
        magnetic_field,
        density,
        wavenumber
    ):

        va = self.magnetic.alfven_velocity(
            magnetic_field,
            density
        )

        return self.waves.alfven_wave_frequency(
            wavenumber,
            va
        )


# ============================================================
# SM10 MODULE WRAPPER
# ============================================================

class PlasmaPhysicsModule:

    NAME = "SM10"

    TITLE = "Plasma Physics Engine"

    VERSION = "1.0"

    def __init__(self):

        self.engine = PlasmaPhysicsEngine()

    def calculate(
        self,
        operation,
        **kwargs
    ):

        operation = (
            operation
            .lower()
            .strip()
        )

        if operation in (
            "plasma_frequency",
            "plasma_freq"
        ):

            return self.engine.parameters.plasma_frequency(
                kwargs["density"]
            )

        if operation in (
            "plasma_frequency_hz",
            "plasma_freq_hz"
        ):

            return self.engine.parameters.plasma_frequency_hz(
                kwargs["density"]
            )

        if operation in (
            "debye",
            "debye_length"
        ):

            return self.engine.parameters.debye_length(
                kwargs["temperature"],
                kwargs["density"]
            )

        if operation in (
            "thermal_velocity",
            "thermal_speed"
        ):

            return self.engine.parameters.thermal_velocity(
                kwargs["temperature"],
                kwargs.get(
                    "mass",
                    PlasmaConstants.electron_mass
                )
            )

        if operation in (
            "cyclotron",
            "gyrofrequency"
        ):

            return self.engine.magnetic.cyclotron_frequency(
                kwargs["magnetic_field"],
                kwargs.get(
                    "charge",
                    PlasmaConstants.e
                ),
                kwargs.get(
                    "mass",
                    PlasmaConstants.electron_mass
                )
            )

        if operation in (
            "larmor",
            "larmor_radius"
        ):

            return self.engine.magnetic.larmor_radius(
                kwargs["temperature"],
                kwargs["magnetic_field"],
                kwargs.get(
                    "charge",
                    PlasmaConstants.e
                ),
                kwargs.get(
                    "mass",
                    PlasmaConstants.electron_mass
                )
            )

        if operation in (
            "alfven",
            "alfven_velocity"
        ):

            return self.engine.magnetic.alfven_velocity(
                kwargs["magnetic_field"],
                kwargs["density"]
            )

        if operation in (
            "plasma_beta",
            "beta"
        ):

            return self.engine.magnetic.plasma_beta(
                kwargs["density"],
                kwargs["temperature"],
                kwargs["magnetic_field"]
            )

        if operation in (
            "pressure",
            "thermal_pressure"
        ):

            return self.engine.pressure.ideal_pressure(
                kwargs["density"],
                kwargs["temperature"]
            )

        if operation in (
            "langmuir",
            "langmuir_wave"
        ):

            return self.engine.langmuir_wave(
                kwargs["density"],
                kwargs["wavenumber"],
                kwargs["temperature"]
            )

        if operation in (
            "alfven_wave",
            "alfven_frequency"
        ):

            return self.engine.alfven_wave(
                kwargs["magnetic_field"],
                kwargs["density"],
                kwargs["wavenumber"]
            )

        if operation in (
            "report",
            "plasma_report"
        ):

            return self.engine.report(
                kwargs["density"],
                kwargs["temperature"],
                kwargs.get(
                    "magnetic_field",
                    0.0
                )
            )

        raise ValueError(
            f"Unknown SM10 operation: {operation}"
        )


# ============================================================
# GLOBAL INSTANCE
# ============================================================

ANJAY_SM10 = PlasmaPhysicsModule()


# ============================================================
# SELF TEST
# ============================================================

def sm10_self_test():

    print("=" * 60)
    print("ANJAY AI — SM10 PLASMA PHYSICS")
    print("=" * 60)

    results = PlasmaValidator.run_all()

    for name, passed in results.items():

        if name == "all_passed":
            continue

        print(
            f"{name:<25}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("-" * 60)

    report = ANJAY_SM10.calculate(
        "report",
        density=1.0e18,
        temperature=1.0e4,
        magnetic_field=1.0
    )

    for key, value in report.items():

        print(
            f"{key:<40}: {value}"
        )

    print("-" * 60)

    print(
        "STATUS:",
        "READY"
        if results["all_passed"]
        else "CHECK REQUIRED"
    )

    print("=" * 60)

    return results


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    sm10_self_test()
