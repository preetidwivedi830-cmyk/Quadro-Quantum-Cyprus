"""
terminate
"""
# ============================================================
# ANJAY AI — SM11
# COSMOLOGY + LARGE-SCALE STRUCTURE ENGINE
# ============================================================
# Version: 1.0
#
# Includes:
#   - Cosmological constants
#   - Scale factor
#   - Hubble parameter H(z)
#   - Hubble law
#   - Critical density
#   - Matter / radiation / dark-energy densities
#   - Density parameters
#   - Cosmological redshift
#   - Comoving distance
#   - Proper distance
#   - Angular-diameter distance
#   - Luminosity distance
#   - Lookback time
#   - Cosmic age
#   - Conformal time
#   - Matter-radiation equality
#   - Matter-dark-energy equality
#   - Deceleration parameter
#   - Cosmological horizon approximations
#   - Linear structure-growth foundation
#   - Growth factor numerical solver
#   - Power-spectrum foundation
#   - Matter fluctuation statistics
#   - Friedmann equation
#   - Flat / curved universe support
#   - Cosmology reports
#   - Validation
#
# IMPORTANT:
#   This is a numerical cosmology foundation.
#   It is NOT a Boltzmann solver such as CLASS/CAMB,
#   nor a full N-body cosmological simulation.
# ============================================================

from __future__ import annotations

import math
import numpy as np

from dataclasses import dataclass
from typing import Optional, Dict, Any


# ============================================================
# OPTIONAL SCIPY
# ============================================================

try:
    from scipy.integrate import quad, solve_ivp
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM11Config:

    # Speed of light
    c: float = 299792458.0

    # Gravitational constant
    G: float = 6.67430e-11

    # Boltzmann constant
    k_B: float = 1.380649e-23

    # Planck constant
    h: float = 6.62607015e-34

    # Present Hubble parameter
    H0_km_s_Mpc: float = 67.4

    # Cosmological density parameters
    Omega_m: float = 0.315
    Omega_r: float = 9.0e-5
    Omega_lambda: float = 0.685
    Omega_k: float = 0.0

    # Present CMB temperature
    T_CMB: float = 2.7255

    # Solar mass
    M_sun: float = 1.98847e30

    # Megaparsec
    Mpc: float = 3.0856775814913673e22

    # Kiloparsec
    kpc: float = 3.0856775814913673e19

    # Maximum numerical integration points
    integration_points: int = 10000


# ============================================================
# COSMOLOGICAL CONSTANTS
# ============================================================

class CosmologyConstants:

    c = 299792458.0

    G = 6.67430e-11

    M_sun = 1.98847e30

    pc = 3.0856775814913673e16

    kpc = 3.0856775814913673e19

    Mpc = 3.0856775814913673e22

    Gyr = (
        1e9
        * 365.25
        * 24
        * 3600
    )

    year = (
        365.25
        * 24
        * 3600
    )


# ============================================================
# COSMOLOGY MODEL
# ============================================================

@dataclass
class CosmologyModel:

    H0_km_s_Mpc: float = 67.4

    Omega_m: float = 0.315

    Omega_r: float = 9.0e-5

    Omega_lambda: float = 0.685

    Omega_k: float = 0.0

    T_CMB: float = 2.7255

    def __post_init__(self):

        if self.H0_km_s_Mpc <= 0:
            raise ValueError(
                "H0 must be > 0."
            )

        if self.Omega_m < 0:
            raise ValueError(
                "Omega_m must be >= 0."
            )

        if self.Omega_r < 0:
            raise ValueError(
                "Omega_r must be >= 0."
            )

        if self.Omega_lambda < 0:
            raise ValueError(
                "Omega_lambda must be >= 0."
            )

    # --------------------------------------------------------
    # H0
    # --------------------------------------------------------

    @property
    def H0_SI(self):

        return (
            self.H0_km_s_Mpc
            * 1000.0
            / CosmologyConstants.Mpc
        )

    # --------------------------------------------------------
    # H(z)
    # --------------------------------------------------------

    def E(self, z):

        z = np.asarray(
            z,
            dtype=float
        )

        return np.sqrt(
            self.Omega_r * (1.0 + z) ** 4
            +
            self.Omega_m * (1.0 + z) ** 3
            +
            self.Omega_k * (1.0 + z) ** 2
            +
            self.Omega_lambda
        )

    def H(self, z):

        return (
            self.H0_SI
            * self.E(z)
        )

    def H_km_s_Mpc(self, z):

        return (
            self.H0_km_s_Mpc
            * self.E(z)
        )

    # --------------------------------------------------------
    # Scale factor
    # --------------------------------------------------------

    @staticmethod
    def scale_factor(z):

        z = np.asarray(
            z,
            dtype=float
        )

        if np.any(z <= -1):
            raise ValueError(
                "Redshift must be > -1."
            )

        return 1.0 / (1.0 + z)

    @staticmethod
    def redshift_from_scale_factor(a):

        a = np.asarray(
            a,
            dtype=float
        )

        if np.any(a <= 0):
            raise ValueError(
                "Scale factor must be > 0."
            )

        return 1.0 / a - 1.0

    # --------------------------------------------------------
    # Closure
    # --------------------------------------------------------

    @property
    def Omega_total(self):

        return (
            self.Omega_m
            + self.Omega_r
            + self.Omega_lambda
            + self.Omega_k
        )

    @property
    def is_flat(self):

        return abs(
            self.Omega_k
        ) < 1e-10


# ============================================================
# FRIEDMANN EQUATION
# ============================================================

class FriedmannEngine:

    def __init__(
        self,
        cosmology: CosmologyModel
    ):

        self.cosmology = cosmology

    def expansion_rate(
        self,
        z
    ):

        return self.cosmology.H(z)

    def expansion_rate_normalized(
        self,
        z
    ):

        return self.cosmology.E(z)

    def da_dt(
        self,
        a
    ):
        """
        da/dt = a H(a)
        """

        a = np.asarray(
            a,
            dtype=float
        )

        z = (
            1.0 / a
            - 1.0
        )

        return (
            a
            * self.cosmology.H(z)
        )

    def hubble_time_seconds(self):

        return 1.0 / self.cosmology.H0_SI

    def hubble_time_gyr(self):

        return (
            self.hubble_time_seconds()
            / CosmologyConstants.Gyr
        )


# ============================================================
# CRITICAL DENSITY
# ============================================================

class DensityEngine:

    def __init__(
        self,
        cosmology: CosmologyModel
    ):

        self.cosmology = cosmology

    @staticmethod
    def critical_density_from_H(
        H
    ):

        return (
            3.0
            * np.asarray(H) ** 2
            / (
                8.0
                * math.pi
                * CosmologyConstants.G
            )
        )

    def critical_density(
        self,
        z=0.0
    ):

        return self.critical_density_from_H(
            self.cosmology.H(z)
        )

    def matter_density(
        self,
        z
    ):

        rho_crit = self.critical_density(z)

        return (
            self.cosmology.Omega_m
            * rho_crit
            / (
                self.cosmology.E(z) ** 2
            )
            * (1.0 + z) ** 3
        )

    def radiation_density(
        self,
        z
    ):

        rho_crit0 = self.critical_density(0.0)

        return (
            self.cosmology.Omega_r
            * rho_crit0
            * (1.0 + z) ** 4
        )

    def dark_energy_density(
        self,
        z
    ):

        rho_crit0 = self.critical_density(0.0)

        return (
            self.cosmology.Omega_lambda
            * rho_crit0
        )

    def density_parameters(
        self,
        z
    ):

        E2 = (
            self.cosmology.E(z) ** 2
        )

        return {
            "Omega_m": (
                self.cosmology.Omega_m
                * (1.0 + z) ** 3
                / E2
            ),

            "Omega_r": (
                self.cosmology.Omega_r
                * (1.0 + z) ** 4
                / E2
            ),

            "Omega_lambda": (
                self.cosmology.Omega_lambda
                / E2
            ),

            "Omega_k": (
                self.cosmology.Omega_k
                * (1.0 + z) ** 2
                / E2
            )
        }


# ============================================================
# DISTANCE ENGINE
# ============================================================

class CosmologicalDistanceEngine:

    def __init__(
        self,
        cosmology: CosmologyModel
    ):

        self.cosmology = cosmology

    # --------------------------------------------------------
    # Numerical integration
    # --------------------------------------------------------

    def _integrate(
        self,
        function,
        z
    ):

        z = float(z)

        if z == 0:
            return 0.0

        if z < 0:
            raise ValueError(
                "This distance function expects z >= 0."
            )

        if SCIPY_AVAILABLE:

            result, _ = quad(
                function,
                0.0,
                z,
                limit=500
            )

            return result

        grid = np.linspace(
            0.0,
            z,
            5000
        )

        values = function(grid)

        return np.trapezoid(
            values,
            grid
        )

    # --------------------------------------------------------
    # Comoving radial distance
    # --------------------------------------------------------

    def comoving_radial_distance_mpc(
        self,
        z
    ):

        integral = self._integrate(
            lambda x:
                CosmologyConstants.c
                / self.cosmology.H(x),
            z
        )

        return (
            integral
            / CosmologyConstants.Mpc
        )

    # --------------------------------------------------------
    # Transverse comoving distance
    # --------------------------------------------------------

    def transverse_comoving_distance_mpc(
        self,
        z
    ):

        D_C = (
            self.comoving_radial_distance_mpc(z)
        )

        Ok = self.cosmology.Omega_k

        if abs(Ok) < 1e-12:
            return D_C

        DH = (
            CosmologyConstants.c
            / self.cosmology.H0_SI
            / CosmologyConstants.Mpc
        )

        sqrt_ok = math.sqrt(
            abs(Ok)
        )

        argument = (
            sqrt_ok
            * D_C
            / DH
        )

        if Ok > 0:

            return (
                DH
                / sqrt_ok
                * np.sinh(argument)
            )

        return (
            DH
            / sqrt_ok
            * np.sin(argument)
        )

    # --------------------------------------------------------
    # Angular diameter distance
    # --------------------------------------------------------

    def angular_diameter_distance_mpc(
        self,
        z
    ):

        return (
            self.transverse_comoving_distance_mpc(z)
            / (1.0 + z)
        )

    # --------------------------------------------------------
    # Luminosity distance
    # --------------------------------------------------------

    def luminosity_distance_mpc(
        self,
        z
    ):

        return (
            self.transverse_comoving_distance_mpc(z)
            * (1.0 + z)
        )

    # --------------------------------------------------------
    # Proper distance today
    # --------------------------------------------------------

    def proper_distance_today_mpc(
        self,
        z
    ):

        return self.transverse_comoving_distance_mpc(z)


# ============================================================
# TIME ENGINE
# ============================================================

class CosmologicalTimeEngine:

    def __init__(
        self,
        cosmology: CosmologyModel
    ):

        self.cosmology = cosmology

    def _integrate(
        self,
        function,
        z
    ):

        z = float(z)

        if z < 0:
            raise ValueError(
                "z must be >= 0."
            )

        if z == 0:
            return 0.0

        if SCIPY_AVAILABLE:

            value, _ = quad(
                function,
                0.0,
                z,
                limit=500
            )

            return value

        grid = np.linspace(
            0.0,
            z,
            5000
        )

        values = function(grid)

        return np.trapezoid(
            values,
            grid
        )

    # --------------------------------------------------------
    # Lookback time
    # --------------------------------------------------------

    def lookback_time_gyr(
        self,
        z
    ):

        integral = self._integrate(
            lambda x:
                1.0
                / (
                    (1.0 + x)
                    * self.cosmology.H(x)
                ),
            z
        )

        return (
            integral
            / CosmologyConstants.Gyr
        )

    # --------------------------------------------------------
    # Age of universe
    # --------------------------------------------------------

    def age_of_universe_gyr(
        self,
        z=0.0,
        z_max=100000.0
    ):

        if z < 0:
            raise ValueError(
                "z must be >= 0."
            )

        lower = z
        upper = z_max

        if SCIPY_AVAILABLE:

            integral, _ = quad(
                lambda x:
                    1.0
                    / (
                        (1.0 + x)
                        * self.cosmology.H(x)
                    ),
                lower,
                upper,
                limit=1000
            )

        else:

            grid = np.geomspace(
                max(1.0 + lower, 1e-12),
                1.0 + upper,
                10000
            )

            zgrid = grid - 1.0

            values = (
                1.0
                / (
                    (1.0 + zgrid)
                    * self.cosmology.H(zgrid)
                )
            )

            integral = np.trapezoid(
                values,
                zgrid
            )

        return (
            integral
            / CosmologyConstants.Gyr
        )

    # --------------------------------------------------------
    # Conformal time
    # --------------------------------------------------------

    def conformal_lookback_time_gyr(
        self,
        z
    ):

        integral = self._integrate(
            lambda x:
                1.0
                / self.cosmology.H(x),
            z
        )

        return (
            integral
            / CosmologyConstants.Gyr
        )


# ============================================================
# REDSHIFT ENGINE
# ============================================================

class RedshiftEngine:

    @staticmethod
    def scale_factor(
        z
    ):

        return CosmologyModel.scale_factor(z)

    @staticmethod
    def redshift_from_scale_factor(
        a
    ):

        return CosmologyModel.redshift_from_scale_factor(a)

    @staticmethod
    def observed_wavelength(
        emitted_wavelength,
        z
    ):

        return (
            emitted_wavelength
            * (1.0 + np.asarray(z))
        )

    @staticmethod
    def emitted_wavelength(
        observed_wavelength,
        z
    ):

        return (
            observed_wavelength
            / (1.0 + np.asarray(z))
        )

    @staticmethod
    def observed_frequency(
        emitted_frequency,
        z
    ):

        return (
            emitted_frequency
            / (1.0 + np.asarray(z))
        )

    @staticmethod
    def emitted_frequency(
        observed_frequency,
        z
    ):

        return (
            observed_frequency
            * (1.0 + np.asarray(z))
        )

    @staticmethod
    def velocity_from_low_z(
        z
    ):

        return (
            CosmologyConstants.c
            * np.asarray(z)
        )


# ============================================================
# HUBBLE LAW
# ============================================================

class HubbleLaw:

    def __init__(
        self,
        cosmology
    ):

        self.cosmology = cosmology

    def velocity(
        self,
        distance_mpc
    ):

        return (
            self.cosmology.H0_km_s_Mpc
            * np.asarray(distance_mpc)
        )

    def distance(
        self,
        velocity_km_s
    ):

        return (
            np.asarray(velocity_km_s)
            / self.cosmology.H0_km_s_Mpc
        )

    def low_redshift_distance(
        self,
        z
    ):

        return (
            CosmologyConstants.c
            / 1000.0
            * np.asarray(z)
            / self.cosmology.H0_km_s_Mpc
        )


# ============================================================
# DECELERATION / ACCELERATION
# ============================================================

class ExpansionDynamics:

    def __init__(
        self,
        cosmology
    ):

        self.cosmology = cosmology

    def deceleration_parameter(
        self,
        z
    ):
        """
        q(z) = -a a'' / a'^2

        For matter/radiation/lambda components:
            q = 1/2 Omega_m(z)
              + Omega_r(z)
              - Omega_lambda(z)
        """

        density = DensityEngine(
            self.cosmology
        ).density_parameters(z)

        return (
            0.5 * density["Omega_m"]
            + density["Omega_r"]
            - density["Omega_lambda"]
        )

    def acceleration_parameter(
        self,
        z
    ):

        return -self.deceleration_parameter(z)


# ============================================================
# COSMOLOGICAL EQUALITY
# ============================================================

class CosmologicalEpochs:

    def __init__(
        self,
        cosmology
    ):

        self.cosmology = cosmology

    def matter_radiation_equality_redshift(
        self
    ):

        if self.cosmology.Omega_r <= 0:
            return np.inf

        return (
            self.cosmology.Omega_m
            / self.cosmology.Omega_r
            - 1.0
        )

    def matter_lambda_equality_redshift(
        self
    ):

        if self.cosmology.Omega_lambda <= 0:
            return np.inf

        return (
            (
                self.cosmology.Omega_lambda
                / self.cosmology.Omega_m
            ) ** (1.0 / 3.0)
            - 1.0
        )

    def radiation_temperature(
        self,
        z
    ):

        return (
            self.cosmology.T_CMB
            * (1.0 + np.asarray(z))
        )


# ============================================================
# GROWTH FACTOR
# ============================================================

class LinearGrowthEngine:

    def __init__(
        self,
        cosmology
    ):

        self.cosmology = cosmology

    def omega_m_z(
        self,
        z
    ):

        E2 = (
            self.cosmology.E(z) ** 2
        )

        return (
            self.cosmology.Omega_m
            * (1.0 + z) ** 3
            / E2
        )

    def growth_rate_approx(
        self,
        z,
        gamma=0.55
    ):
        """
        Approximation:

            f ≈ Omega_m(z)^gamma
        """

        return (
            self.omega_m_z(z)
            ** gamma
        )

    def growth_factor_approx(
        self,
        z
    ):
        """
        Simple normalized approximation.

        D(a) ≈ a for matter domination,
        corrected with a growth-suppression factor.
        """

        a = (
            1.0
            / (1.0 + np.asarray(z))
        )

        omega_m = self.omega_m_z(z)

        suppression = (
            omega_m ** 0.55
        )

        return (
            a
            * suppression
        )

    def solve_growth_ode(
        self,
        a_min=1e-3,
        a_max=1.0,
        points=1000
    ):
        """
        Numerical linear-growth foundation.

        Equation is written in terms of scale factor.
        """

        if not SCIPY_AVAILABLE:

            raise RuntimeError(
                "SciPy is required for numerical "
                "growth ODE integration."
            )

        def E_a(a):

            return self.cosmology.E(
                1.0 / a - 1.0
            )

        def omega_m_a(a):

            E2 = E_a(a) ** 2

            return (
                self.cosmology.Omega_m
                / (
                    a ** 3
                    * E2
                )
            )

        def dE_da(a):

            eps = max(
                1e-6 * a,
                1e-10
            )

            return (
                E_a(a + eps)
                - E_a(a - eps)
            ) / (2.0 * eps)

        def equations(a, y):

            D = y[0]
            dD = y[1]

            E = E_a(a)

            dE = dE_da(a)

            friction = (
                3.0 / a
                + dE / E
            )

            source = (
                1.5
                * omega_m_a(a)
                / a ** 2
            )

            return [
                dD,
                source * D
                - friction * dD
            ]

        a_values = np.linspace(
            a_min,
            a_max,
            points
        )

        # Growing-mode approximation at early times:
        # D ~ a
        y0 = [
            a_min,
            1.0
        ]

        solution = solve_ivp(
            equations,
            (
                a_min,
                a_max
            ),
            y0,
            t_eval=a_values,
            rtol=1e-7,
            atol=1e-10
        )

        D = solution.y[0]

        # Normalize D(a=1)=1
        D = (
            D
            / D[-1]
        )

        return {
            "scale_factor": solution.t,
            "growth_factor": D
        }


# ============================================================
# POWER SPECTRUM FOUNDATION
# ============================================================

class MatterPowerSpectrum:

    @staticmethod
    def primordial_power(
        k,
        amplitude=2.1e-9,
        spectral_index=0.965,
        pivot=0.05
    ):

        k = np.asarray(
            k,
            dtype=float
        )

        if np.any(k <= 0):
            raise ValueError(
                "k must be > 0."
            )

        return (
            amplitude
            * (
                k / pivot
            ) ** (
                spectral_index - 1.0
            )
        )

    @staticmethod
    def simple_transfer_function(
        k,
        Omega_m=0.315
    ):
        """
        Simplified transfer-function foundation.

        This is not a full Boltzmann transfer function.
        """

        k = np.asarray(
            k,
            dtype=float
        )

        q = (
            k
            / max(Omega_m, 1e-12)
        )

        return (
            1.0
            / (
                1.0
                + q ** 2
            )
        )

    @classmethod
    def toy_matter_power(
        cls,
        k,
        Omega_m=0.315,
        amplitude=2.1e-9,
        spectral_index=0.965
    ):

        primordial = cls.primordial_power(
            k,
            amplitude,
            spectral_index
        )

        transfer = cls.simple_transfer_function(
            k,
            Omega_m
        )

        return (
            primordial
            * transfer ** 2
        )


# ============================================================
# DENSITY FLUCTUATIONS
# ============================================================

class DensityFluctuationEngine:

    @staticmethod
    def overdensity(
        density,
        mean_density
    ):

        return (
            (
                np.asarray(density)
                - mean_density
            )
            / mean_density
        )

    @staticmethod
    def rms_fluctuation(
        density_field
    ):

        delta = np.asarray(
            density_field,
            dtype=float
        )

        return float(
            np.sqrt(
                np.mean(
                    (
                        delta
                        - np.mean(delta)
                    ) ** 2
                )
            )
        )

    @staticmethod
    def two_point_correlation(
        field
    ):

        x = np.asarray(
            field,
            dtype=float
        )

        delta = (
            x
            - np.mean(x)
        )

        correlation = np.correlate(
            delta,
            delta,
            mode="full"
        )

        correlation = correlation[
            len(delta) - 1:
        ]

        normalization = (
            correlation[0]
            if correlation[0] != 0
            else 1.0
        )

        return (
            correlation
            / normalization
        )


# ============================================================
# BAO SCALE FOUNDATION
# ============================================================

class BAOEngine:

    @staticmethod
    def sound_horizon_approximation(
        Omega_m,
        Omega_b=0.049,
        H0=67.4
    ):
        """
        Simplified sound-horizon estimate.

        Not a full recombination-era Boltzmann calculation.
        """

        if Omega_m <= 0:
            raise ValueError(
                "Omega_m must be > 0."
            )

        if Omega_b < 0:
            raise ValueError(
                "Omega_b must be >= 0."
            )

        # Common approximate scale in Mpc.
        # Intended as a rough numerical foundation.
        h = H0 / 100.0

        return (
            150.0
            * (
                0.14
                / (
                    Omega_m * h ** 2
                )
            ) ** 0.25
            * (
                0.022
                / (
                    Omega_b * h ** 2
                )
            ) ** 0.08
        )

    @staticmethod
    def bao_distance_scale(
        sound_horizon_mpc,
        angular_diameter_distance_mpc,
        z
    ):

        return (
            sound_horizon_mpc
            / (
                angular_diameter_distance_mpc
                * (1.0 + z)
            )
        )


# ============================================================
# HORIZON ENGINE
# ============================================================

class CosmologicalHorizonEngine:

    def __init__(
        self,
        cosmology
    ):

        self.cosmology = cosmology

    def particle_horizon_mpc(
        self,
        z_max=1.0e7
    ):

        if SCIPY_AVAILABLE:

            value, _ = quad(
                lambda z:
                    CosmologyConstants.c
                    / self.cosmology.H(z),
                -0.999999999,
                z_max,
                limit=1000
            )

        else:

            z_grid = np.geomspace(
                1e-8,
                1.0 + z_max,
                20000
            ) - 1.0

            z_grid = np.concatenate([
                [-0.999999],
                z_grid
            ])

            values = (
                CosmologyConstants.c
                / self.cosmology.H(z_grid)
            )

            value = np.trapezoid(
                values,
                z_grid
            )

        return (
            value
            / CosmologyConstants.Mpc
        )

    def observable_radius_approximation(
        self,
        z_max=1.0e7
    ):

        return self.particle_horizon_mpc(
            z_max
        )


# ============================================================
# COSMOLOGY REPORT
# ============================================================

class CosmologyReport:

    def __init__(
        self,
        cosmology
    ):

        self.cosmology = cosmology

        self.density = DensityEngine(
            cosmology
        )

        self.time = CosmologicalTimeEngine(
            cosmology
        )

        self.distance = CosmologicalDistanceEngine(
            cosmology
        )

        self.growth = LinearGrowthEngine(
            cosmology
        )

        self.expansion = ExpansionDynamics(
            cosmology
        )

    def generate(
        self,
        z=0.0
    ):

        scale_factor = (
            CosmologyModel.scale_factor(z)
        )

        H = self.cosmology.H_km_s_Mpc(z)

        critical = self.density.critical_density(z)

        densities = self.density.density_parameters(z)

        return {
            "redshift": z,

            "scale_factor": scale_factor,

            "H_km_s_Mpc": H,

            "H_SI": self.cosmology.H(z),

            "critical_density_kg_m3": critical,

            "Omega_m": densities["Omega_m"],

            "Omega_r": densities["Omega_r"],

            "Omega_lambda":
                densities["Omega_lambda"],

            "Omega_k":
                densities["Omega_k"],

            "deceleration_parameter":
                self.expansion.deceleration_parameter(z),

            "lookback_time_Gyr":
                self.time.lookback_time_gyr(z),

            "age_Gyr":
                self.time.age_of_universe_gyr(z),

            "comoving_distance_Mpc":
                self.distance.comoving_radial_distance_mpc(z),

            "angular_diameter_distance_Mpc":
                self.distance.angular_diameter_distance_mpc(z),

            "luminosity_distance_Mpc":
                self.distance.luminosity_distance_mpc(z),

            "CMB_temperature_K":
                self.cosmology.T_CMB
                * (1.0 + z)
        }


# ============================================================
# VALIDATOR
# ============================================================

class CosmologyValidator:

    @staticmethod
    def test_scale_factor():

        a = CosmologyModel.scale_factor(1.0)

        return bool(
            np.isclose(a, 0.5)
        )

    @staticmethod
    def test_redshift():

        z = CosmologyModel.redshift_from_scale_factor(
            0.5
        )

        return bool(
            np.isclose(z, 1.0)
        )

    @staticmethod
    def test_hubble():

        model = CosmologyModel()

        H = model.H(0.0)

        return bool(
            np.isfinite(H)
            and H > 0
        )

    @staticmethod
    def test_critical_density():

        model = CosmologyModel()

        engine = DensityEngine(
            model
        )

        rho = engine.critical_density(
            0.0
        )

        return bool(
            np.isfinite(rho)
            and rho > 0
        )

    @staticmethod
    def test_distance():

        model = CosmologyModel()

        engine = CosmologicalDistanceEngine(
            model
        )

        d = engine.comoving_radial_distance_mpc(
            1.0
        )

        return bool(
            np.isfinite(d)
            and d > 0
        )

    @staticmethod
    def test_time():

        model = CosmologyModel()

        engine = CosmologicalTimeEngine(
            model
        )

        age = engine.age_of_universe_gyr()

        return bool(
            np.isfinite(age)
            and age > 0
        )

    @staticmethod
    def test_growth():

        model = CosmologyModel()

        engine = LinearGrowthEngine(
            model
        )

        value = engine.growth_factor_approx(
            0.0
        )

        return bool(
            np.isfinite(value)
            and value > 0
        )

    @classmethod
    def run_all(cls):

        results = {

            "scale_factor":
                cls.test_scale_factor(),

            "redshift":
                cls.test_redshift(),

            "hubble_parameter":
                cls.test_hubble(),

            "critical_density":
                cls.test_critical_density(),

            "distance":
                cls.test_distance(),

            "cosmic_time":
                cls.test_time(),

            "growth_factor":
                cls.test_growth()
        }

        results["all_passed"] = all(
            results.values()
        )

        return results


# ============================================================
# UNIFIED SM11 ENGINE
# ============================================================

class CosmologyEngine:

    def __init__(
        self,
        config=None
    ):

        self.config = (
            config
            or SM11Config()
        )

        self.cosmology = CosmologyModel(
            H0_km_s_Mpc=
                self.config.H0_km_s_Mpc,

            Omega_m=
                self.config.Omega_m,

            Omega_r=
                self.config.Omega_r,

            Omega_lambda=
                self.config.Omega_lambda,

            Omega_k=
                self.config.Omega_k,

            T_CMB=
                self.config.T_CMB
        )

        self.friedmann = FriedmannEngine(
            self.cosmology
        )

        self.density = DensityEngine(
            self.cosmology
        )

        self.distance = CosmologicalDistanceEngine(
            self.cosmology
        )

        self.time = CosmologicalTimeEngine(
            self.cosmology
        )

        self.redshift = RedshiftEngine()

        self.hubble = HubbleLaw(
            self.cosmology
        )

        self.expansion = ExpansionDynamics(
            self.cosmology
        )

        self.epochs = CosmologicalEpochs(
            self.cosmology
        )

        self.growth = LinearGrowthEngine(
            self.cosmology
        )

        self.power = MatterPowerSpectrum()

        self.fluctuations = DensityFluctuationEngine()

        self.bao = BAOEngine()

        self.horizon = CosmologicalHorizonEngine(
            self.cosmology
        )

    # --------------------------------------------------------
    # QUICK REPORT
    # --------------------------------------------------------

    def report(
        self,
        z=0.0
    ):

        return CosmologyReport(
            self.cosmology
        ).generate(z)

    # --------------------------------------------------------
    # HUBBLE
    # --------------------------------------------------------

    def H(
        self,
        z
    ):

        return self.cosmology.H_km_s_Mpc(z)

    # --------------------------------------------------------
    # DISTANCES
    # --------------------------------------------------------

    def comoving_distance(
        self,
        z
    ):

        return (
            self.distance
            .comoving_radial_distance_mpc(z)
        )

    def angular_distance(
        self,
        z
    ):

        return (
            self.distance
            .angular_diameter_distance_mpc(z)
        )

    def luminosity_distance(
        self,
        z
    ):

        return (
            self.distance
            .luminosity_distance_mpc(z)
        )

    # --------------------------------------------------------
    # TIME
    # --------------------------------------------------------

    def lookback_time(
        self,
        z
    ):

        return (
            self.time
            .lookback_time_gyr(z)
        )

    def cosmic_age(
        self,
        z=0.0
    ):

        return (
            self.time
            .age_of_universe_gyr(z)
        )

    # --------------------------------------------------------
    # GROWTH
    # --------------------------------------------------------

    def growth_factor(
        self,
        z
    ):

        return (
            self.growth
            .growth_factor_approx(z)
        )

    # --------------------------------------------------------
    # POWER SPECTRUM
    # --------------------------------------------------------

    def power_spectrum(
        self,
        k
    ):

        return (
            self.power
            .toy_matter_power(
                k,
                self.cosmology.Omega_m
            )
        )


# ============================================================
# SM11 MODULE WRAPPER
# ============================================================

class CosmologyModule:

    NAME = "SM11"

    TITLE = "Cosmology + Large-Scale Structure Engine"

    VERSION = "1.0"

    def __init__(self):

        self.engine = CosmologyEngine()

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

        # ----------------------------------------------------
        # SCALE FACTOR
        # ----------------------------------------------------

        if operation in (
            "scale_factor",
            "scale"
        ):

            return (
                self.engine.redshift
                .scale_factor(
                    kwargs["redshift"]
                )
            )

        if operation in (
            "redshift",
            "z_from_a"
        ):

            return (
                self.engine.redshift
                .redshift_from_scale_factor(
                    kwargs["scale_factor"]
                )
            )

        # ----------------------------------------------------
        # HUBBLE
        # ----------------------------------------------------

        if operation in (
            "hubble",
            "h",
            "hubble_parameter"
        ):

            return self.engine.H(
                kwargs["redshift"]
            )

        # ----------------------------------------------------
        # DISTANCES
        # ----------------------------------------------------

        if operation in (
            "comoving_distance",
            "comoving"
        ):

            return self.engine.comoving_distance(
                kwargs["redshift"]
            )

        if operation in (
            "angular_distance",
            "angular_diameter_distance"
        ):

            return self.engine.angular_distance(
                kwargs["redshift"]
            )

        if operation in (
            "luminosity_distance",
            "luminosity"
        ):

            return self.engine.luminosity_distance(
                kwargs["redshift"]
            )

        # ----------------------------------------------------
        # TIME
        # ----------------------------------------------------

        if operation in (
            "lookback",
            "lookback_time"
        ):

            return self.engine.lookback_time(
                kwargs["redshift"]
            )

        if operation in (
            "age",
            "cosmic_age",
            "universe_age"
        ):

            return self.engine.cosmic_age(
                kwargs.get(
                    "redshift",
                    0.0
                )
            )

        # ----------------------------------------------------
        # DENSITY
        # ----------------------------------------------------

        if operation in (
            "critical_density",
            "rho_critical"
        ):

            return (
                self.engine.density
                .critical_density(
                    kwargs.get(
                        "redshift",
                        0.0
                    )
                )
            )

        if operation in (
            "density_parameters",
            "omega"
        ):

            return (
                self.engine.density
                .density_parameters(
                    kwargs["redshift"]
                )
            )

        # ----------------------------------------------------
        # REDSHIFT
        # ----------------------------------------------------

        if operation in (
            "observed_wavelength",
            "redshift_wavelength"
        ):

            return (
                self.engine.redshift
                .observed_wavelength(
                    kwargs["wavelength"],
                    kwargs["redshift"]
                )
            )

        if operation in (
            "observed_frequency",
            "redshift_frequency"
        ):

            return (
                self.engine.redshift
                .observed_frequency(
                    kwargs["frequency"],
                    kwargs["redshift"]
                )
            )

        # ----------------------------------------------------
        # EXPANSION
        # ----------------------------------------------------

        if operation in (
            "deceleration",
            "deceleration_parameter"
        ):

            return (
                self.engine.expansion
                .deceleration_parameter(
                    kwargs["redshift"]
                )
            )

        # ----------------------------------------------------
        # GROWTH
        # ----------------------------------------------------

        if operation in (
            "growth",
            "growth_factor"
        ):

            return self.engine.growth_factor(
                kwargs["redshift"]
            )

        if operation in (
            "growth_rate",
            "growth_index"
        ):

            return (
                self.engine.growth
                .growth_rate_approx(
                    kwargs["redshift"]
                )
            )

        # ----------------------------------------------------
        # POWER SPECTRUM
        # ----------------------------------------------------

        if operation in (
            "power_spectrum",
            "matter_power"
        ):

            return self.engine.power_spectrum(
                kwargs["k"]
            )

        # ----------------------------------------------------
        # EPOCHS
        # ----------------------------------------------------

        if operation in (
            "matter_radiation_equality",
            "equality_mr"
        ):

            return (
                self.engine.epochs
                .matter_radiation_equality_redshift()
            )

        if operation in (
            "matter_lambda_equality",
            "equality_ml"
        ):

            return (
                self.engine.epochs
                .matter_lambda_equality_redshift()
            )

        # ----------------------------------------------------
        # REPORT
        # ----------------------------------------------------

        if operation in (
            "report",
            "cosmology_report"
        ):

            return self.engine.report(
                kwargs.get(
                    "redshift",
                    0.0
                )
            )

        raise ValueError(
            f"Unknown SM11 operation: {operation}"
        )


# ============================================================
# GLOBAL INSTANCE
# ============================================================

ANJAY_SM11 = CosmologyModule()


# ============================================================
# SELF TEST
# ============================================================

def sm11_self_test():

    print("=" * 65)
    print(
        "ANJAY AI — SM11 "
        "COSMOLOGY + LARGE-SCALE STRUCTURE"
    )
    print("=" * 65)

    results = CosmologyValidator.run_all()

    for name, passed in results.items():

        if name == "all_passed":
            continue

        print(
            f"{name:<30}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("-" * 65)

    report = ANJAY_SM11.calculate(
        "report",
        redshift=1.0
    )

    for key, value in report.items():

        print(
            f"{key:<40}: {value}"
        )

    print("-" * 65)

    equality = (
        ANJAY_SM11.calculate(
            "matter_radiation_equality"
        )
    )

    print(
        "Matter-radiation equality z:",
        equality
    )

    print("-" * 65)

    print(
        "STATUS:",
        "READY"
        if results["all_passed"]
        else "CHECK REQUIRED"
    )

    print("=" * 65)

    return results


# ============================================================
# DIRECT EXECUTION
# ============================================================

if __name__ == "__main__":

    sm11_self_test()
