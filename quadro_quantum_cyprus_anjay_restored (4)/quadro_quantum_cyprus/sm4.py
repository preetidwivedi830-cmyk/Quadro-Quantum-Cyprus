"""
cheery cheery!!
"""
# ============================================================
# ANJAY EXTREME COMPUTE ENGINE — SM4
# RELATIVISTIC ASTROPHYSICS & SPACETIME ENGINE
# ============================================================

import math
import numpy as np
from dataclasses import dataclass

# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------

G = 6.67430e-11
C = 299792458.0
HBAR = 1.054571817e-34
K_B = 1.380649e-23
M_SUN = 1.98847e30
M_EARTH = 5.9722e24


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class RelativityConfig:
    G: float = G
    c: float = C
    enable_validation: bool = True
    numerical_tolerance: float = 1e-10


# ============================================================
# SCHWARZSCHILD ENGINE
# ============================================================

class SchwarzschildEngine:

    def __init__(self, config=None):
        self.config = config or RelativityConfig()

    def schwarzschild_radius(self, mass):
        """
        Schwarzschild radius:
            Rs = 2GM/c²
        """
        return 2 * G * mass / (C ** 2)

    def escape_velocity(self, mass, radius):
        return math.sqrt(2 * G * mass / radius)

    def compactness(self, mass, radius):
        return 2 * G * mass / (radius * C ** 2)

    def gravitational_time_factor(self, mass, radius):
        """
        Schwarzschild gravitational time dilation factor:

            dτ/dt = sqrt(1 - Rs/r)
        """
        rs = self.schwarzschild_radius(mass)

        if radius <= rs:
            raise ValueError(
                "Radius is at or inside the Schwarzschild radius."
            )

        return math.sqrt(1 - rs / radius)

    def time_dilation(self, mass, radius, coordinate_time):
        factor = self.gravitational_time_factor(mass, radius)
        return factor * coordinate_time

    def gravitational_redshift(self, mass, radius):
        factor = self.gravitational_time_factor(mass, radius)
        return (1 / factor) - 1

    def photon_sphere(self, mass):
        """
        Schwarzschild photon sphere:

            r = 3GM/c²
        """
        return 3 * G * mass / (C ** 2)

    def innermost_stable_circular_orbit(self, mass):
        """
        Schwarzschild ISCO:

            r = 6GM/c²
        """
        return 6 * G * mass / (C ** 2)


# ============================================================
# KERR BLACK HOLE ENGINE
# ============================================================

class KerrBlackHoleEngine:

    def __init__(self, mass, spin_parameter=0.0):
        self.mass = float(mass)
        self.a = float(spin_parameter)

        if abs(self.a) > 1:
            raise ValueError(
                "Dimensionless Kerr spin parameter must satisfy |a| <= 1."
            )

    @property
    def gravitational_radius(self):
        return G * self.mass / (C ** 2)

    def horizon_radius(self):
        """
        Boyer-Lindquist outer horizon:

            r+ = rg(1 + sqrt(1-a²))
        """
        return self.gravitational_radius * (
            1 + math.sqrt(1 - self.a ** 2)
        )

    def inner_horizon_radius(self):
        return self.gravitational_radius * (
            1 - math.sqrt(1 - self.a ** 2)
        )

    def ergosphere_radius(self, theta):
        """
        Outer ergosphere radius:

            r = rg(1 + sqrt(1-a² cos²(theta)))
        """
        return self.gravitational_radius * (
            1 + math.sqrt(
                1 - self.a ** 2 * math.cos(theta) ** 2
            )
        )

    def angular_momentum(self):
        """
        J = a G M² / c
        """
        return self.a * G * self.mass ** 2 / C

    def rotational_energy(self):
        """
        Approximate extractable rotational energy using
        the irreducible-mass relation.
        """
        m_irreducible = self.mass * math.sqrt(
            (1 + math.sqrt(1 - self.a ** 2)) / 2
        )

        return (self.mass - m_irreducible) * C ** 2


# ============================================================
# SPECIAL RELATIVITY ENGINE
# ============================================================

class SpecialRelativityEngine:

    def lorentz_factor(self, velocity):
        beta = velocity / C

        if abs(beta) >= 1:
            raise ValueError(
                "Velocity must satisfy |v| < c."
            )

        return 1 / math.sqrt(1 - beta ** 2)

    def time_dilation(self, proper_time, velocity):
        gamma = self.lorentz_factor(velocity)
        return gamma * proper_time

    def length_contraction(self, proper_length, velocity):
        gamma = self.lorentz_factor(velocity)
        return proper_length / gamma

    def relativistic_momentum(self, mass, velocity):
        gamma = self.lorentz_factor(velocity)
        return gamma * mass * velocity

    def relativistic_energy(self, mass, velocity):
        gamma = self.lorentz_factor(velocity)
        return gamma * mass * C ** 2

    def kinetic_energy(self, mass, velocity):
        return self.relativistic_energy(mass, velocity) - mass * C ** 2

    def velocity_addition(self, u, v):
        denominator = 1 + (u * v / C ** 2)

        if denominator == 0:
            raise ValueError("Invalid velocity combination.")

        result = (u + v) / denominator

        if abs(result) >= C:
            raise ValueError(
                "Result violates relativistic velocity limit."
            )

        return result


# ============================================================
# GEODESIC ENGINE
# ============================================================

class GeodesicEngine:

    def __init__(self, mass):
        self.mass = float(mass)
        self.mu = G * self.mass

    def orbital_velocity(self, radius):
        """
        Newtonian circular velocity.
        Useful as an initial numerical condition.
        """
        return math.sqrt(self.mu / radius)

    def orbital_period(self, radius):
        return 2 * math.pi * math.sqrt(
            radius ** 3 / self.mu
        )

    def effective_potential(self, radius, angular_momentum):
        """
        Simplified Schwarzschild-inspired effective potential.

        This is NOT a full GR geodesic solver.
        """
        if radius <= 0:
            raise ValueError("Radius must be positive.")

        rs = 2 * self.mu / C ** 2

        return (
            -self.mu / radius
            + angular_momentum ** 2 / (2 * radius ** 2)
            - self.mu * angular_momentum ** 2 /
            (C ** 2 * radius ** 3)
        )


# ============================================================
# METRIC ENGINE
# ============================================================

class SpacetimeMetricEngine:

    def schwarzschild_metric(self, mass, r, theta=None):
        """
        Schwarzschild metric components:

        ds² =
        -(1-rs/r)c²dt²
        + (1-rs/r)^-1 dr²
        + r²dθ²
        + r²sin²θ dφ²

        Returns diagonal metric tensor.
        """

        if r <= 0:
            raise ValueError("r must be positive.")

        rs = 2 * G * mass / C ** 2

        if r <= rs:
            raise ValueError(
                "This coordinate form is singular at/inside the horizon."
            )

        if theta is None:
            theta = math.pi / 2

        f = 1 - rs / r

        metric = np.zeros((4, 4), dtype=np.float64)

        metric[0, 0] = -f * C ** 2
        metric[1, 1] = 1 / f
        metric[2, 2] = r ** 2
        metric[3, 3] = r ** 2 * math.sin(theta) ** 2

        return metric

    def metric_determinant(self, metric):
        return np.linalg.det(metric)

    def inverse_metric(self, metric):
        return np.linalg.inv(metric)


# ============================================================
# COSMOLOGICAL REDSHIFT
# ============================================================

class CosmologicalRelativityEngine:

    def __init__(self, H0=70.0):
        self.H0 = H0

    def hubble_parameter(self, distance_mpc):
        """
        Simple Hubble-law approximation:

            v = H0 d
        """
        return self.H0 * distance_mpc

    def redshift_from_recession_velocity(self, velocity):
        beta = velocity / C

        if abs(beta) >= 1:
            raise ValueError(
                "Velocity must be below the speed of light."
            )

        return math.sqrt(
            (1 + beta) / (1 - beta)
        ) - 1

    def recession_velocity_from_redshift(self, z):
        return C * (
            ((1 + z) ** 2 - 1) /
            ((1 + z) ** 2 + 1)
        )


# ============================================================
# RELATIVISTIC ENERGY ENGINE
# ============================================================

class RelativisticEnergyEngine:

    def mass_energy(self, mass):
        return mass * C ** 2

    def mass_from_energy(self, energy):
        return energy / C ** 2

    def gravitational_binding_energy(
        self,
        mass,
        radius
    ):
        """
        Newtonian gravitational binding-energy scale.
        """
        return 3 * G * mass ** 2 / (5 * radius)

    def schwarzschild_mass(self, radius):
        return radius * C ** 2 / (2 * G)


# ============================================================
# NUMERICAL SPACETIME GRID
# ============================================================

class SpacetimeGrid:

    def __init__(
        self,
        nx=32,
        ny=32,
        nz=32,
        spacing=1.0
    ):
        if min(nx, ny, nz) <= 0:
            raise ValueError("Grid dimensions must be positive.")

        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.spacing = spacing

        self.grid = np.zeros(
            (nx, ny, nz),
            dtype=np.float64
        )

    def add_gaussian_mass(
        self,
        center,
        amplitude,
        sigma
    ):
        x0, y0, z0 = center

        x = np.arange(self.nx) * self.spacing
        y = np.arange(self.ny) * self.spacing
        z = np.arange(self.nz) * self.spacing

        X, Y, Z = np.meshgrid(
            x, y, z,
            indexing="ij"
        )

        distance2 = (
            (X - x0) ** 2 +
            (Y - y0) ** 2 +
            (Z - z0) ** 2
        )

        self.grid += amplitude * np.exp(
            -distance2 / (2 * sigma ** 2)
        )

        return self.grid

    def gradient(self):
        return np.gradient(
            self.grid,
            self.spacing
        )

    def statistics(self):
        return {
            "min": float(np.min(self.grid)),
            "max": float(np.max(self.grid)),
            "mean": float(np.mean(self.grid)),
            "std": float(np.std(self.grid)),
            "sum": float(np.sum(self.grid))
        }


# ============================================================
# RELATIVITY VALIDATOR
# ============================================================

class RelativityValidator:

    def check_speed_limit(self, velocity):
        return abs(velocity) < C

    def check_positive_mass(self, mass):
        return mass > 0

    def check_radius(self, radius):
        return radius > 0

    def validate_black_hole(self, mass, radius):
        rs = 2 * G * mass / C ** 2

        return {
            "mass_positive": mass > 0,
            "radius_positive": radius > 0,
            "inside_horizon": radius <= rs,
            "schwarzschild_radius": rs
        }


# ============================================================
# MAIN SM4 ENGINE
# ============================================================

class RelativisticAstrophysicsEngine:

    def __init__(self):
        self.config = RelativityConfig()

        self.schwarzschild = SchwarzschildEngine(
            self.config
        )

        self.special_relativity = SpecialRelativityEngine()

        self.metric = SpacetimeMetricEngine()

        self.energy = RelativisticEnergyEngine()

        self.cosmology = CosmologicalRelativityEngine()

        self.validator = RelativityValidator()

    def black_hole_report(self, mass):
        rs = self.schwarzschild.schwarzschild_radius(mass)

        return {
            "mass_kg": mass,
            "mass_solar": mass / M_SUN,
            "schwarzschild_radius_m": rs,
            "photon_sphere_m":
                self.schwarzschild.photon_sphere(mass),
            "isco_m":
                self.schwarzschild
                .innermost_stable_circular_orbit(mass)
        }

    def relativity_report(self, mass, radius):
        rs = self.schwarzschild.schwarzschild_radius(mass)

        report = {
            "mass_kg": mass,
            "radius_m": radius,
            "schwarzschild_radius_m": rs,
            "compactness":
                self.schwarzschild.compactness(
                    mass,
                    radius
                ),
            "escape_velocity":
                self.schwarzschild.escape_velocity(
                    mass,
                    radius
                )
        }

        if radius > rs:
            report["time_factor"] = (
                self.schwarzschild
                .gravitational_time_factor(
                    mass,
                    radius
                )
            )

            report["redshift"] = (
                self.schwarzschild
                .gravitational_redshift(
                    mass,
                    radius
                )
            )

        return report


# ============================================================
# GLOBAL ENGINE
# ============================================================

ANJAY_RELATIVITY = RelativisticAstrophysicsEngine()


# ============================================================
# SELF TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ANJAY SM4")
    print("RELATIVISTIC ASTROPHYSICS ENGINE")
    print("=" * 60)

    engine = ANJAY_RELATIVITY

    # Sun
    sun_report = engine.black_hole_report(M_SUN)

    print("\nSolar-mass Schwarzschild radius:")
    print(
        f"{sun_report['schwarzschild_radius_m']:.3f} m"
    )

    # Earth orbital example
    earth_radius = 1.496e11

    report = engine.relativity_report(
        M_SUN,
        earth_radius
    )

    print("\nEarth-Sun distance relativity:")
    print(
        f"Compactness: {report['compactness']:.6e}"
    )

    print(
        f"Time factor: {report['time_factor']:.12f}"
    )

    # Special relativity
    velocity = 0.9 * C

    gamma = (
        engine.special_relativity
        .lorentz_factor(velocity)
    )

    print("\nSpecial relativity:")
    print(f"v = 0.9c")
    print(f"Gamma = {gamma:.8f}")

    # Metric
    metric = engine.metric.schwarzschild_metric(
        M_SUN,
        1e10
    )

    print("\nSchwarzschild metric:")
    print(metric)

    print("\nSM4 SELF TEST COMPLETE")
