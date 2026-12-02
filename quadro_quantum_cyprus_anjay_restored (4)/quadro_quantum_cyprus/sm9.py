"""
POPOP
"""
# ============================================================
# ANJAY AI — SM9
# RADIATION TRANSPORT ENGINE
# ============================================================
# Purpose:
#   Numerical radiation transport and radiative-transfer tools.
#
# Includes:
#   - Physical constants
#   - Blackbody radiation
#   - Planck spectrum
#   - Wien's law
#   - Stefan-Boltzmann law
#   - Radiative flux
#   - Optical depth
#   - Absorption / scattering / extinction
#   - Beer-Lambert transport
#   - Radiative equilibrium
#   - Source functions
#   - Formal radiative-transfer solution
#   - 1D ray transport
#   - Diffusion approximation
#   - Grey atmosphere
#   - Eddington approximation
#   - Monte Carlo photon transport
#   - Spectral grids
#   - Radiation field statistics
#   - Validation
#
# IMPORTANT:
#   This is a numerical/scientific foundation.
#   It is NOT a replacement for production radiation-hydrodynamics
#   or detailed line-by-line radiative-transfer codes.
# ============================================================

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any

# ------------------------------------------------------------
# OPTIONAL SCIPY
# ------------------------------------------------------------

try:
    from scipy.integrate import solve_ivp, quad
    from scipy.interpolate import interp1d
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM9Config:
    c: float = 299792458.0
    h: float = 6.62607015e-34
    hbar: float = 1.054571817e-34
    k_B: float = 1.380649e-23
    sigma_SB: float = 5.670374419e-8

    default_temperature: float = 5778.0

    wavelength_min: float = 1e-9
    wavelength_max: float = 1e-2

    monte_carlo_photons: int = 10000

    random_seed: Optional[int] = 42

    max_grid_cells: int = 1_000_000


# ============================================================
# PHYSICAL CONSTANTS
# ============================================================

class RadiationConstants:

    c = 299792458.0
    h = 6.62607015e-34
    hbar = 1.054571817e-34
    k_B = 1.380649e-23

    sigma_SB = 5.670374419e-8

    # Radiation constant
    a_rad = 4.0 * sigma_SB / c

    # Useful conversion
    eV = 1.602176634e-19

    @classmethod
    def radiation_constant(cls):
        return cls.a_rad

    @classmethod
    def photon_energy(cls, frequency):
        return cls.h * np.asarray(frequency)

    @classmethod
    def photon_energy_wavelength(cls, wavelength):
        return cls.h * cls.c / np.asarray(wavelength)


# ============================================================
# BLACKBODY RADIATION
# ============================================================

class BlackbodyRadiation:

    def __init__(self, config: SM9Config = None):
        self.config = config or SM9Config()

    def planck_frequency(self, frequency, temperature):
        """
        Spectral radiance B_nu(T).

        Units:
            W m^-2 sr^-1 Hz^-1
        """

        nu = np.asarray(frequency, dtype=float)
        T = float(temperature)

        if T <= 0:
            raise ValueError("Temperature must be > 0.")

        x = self.config.h * nu / (self.config.k_B * T)

        result = np.zeros_like(nu)

        valid = x < 700

        numerator = 2.0 * self.config.h * nu[valid] ** 3
        denominator = self.config.c ** 2 * np.expm1(x[valid])

        result[valid] = numerator / denominator

        return result

    def planck_wavelength(self, wavelength, temperature):
        """
        Spectral radiance B_lambda(T).

        wavelength in meters.
        """

        lam = np.asarray(wavelength, dtype=float)
        T = float(temperature)

        if T <= 0:
            raise ValueError("Temperature must be > 0.")

        if np.any(lam <= 0):
            raise ValueError("Wavelength must be > 0.")

        x = (
            self.config.h * self.config.c
            / (lam * self.config.k_B * T)
        )

        result = np.zeros_like(lam)

        valid = x < 700

        numerator = (
            2.0
            * self.config.h
            * self.config.c ** 2
        )

        denominator = (
            lam[valid] ** 5
            * np.expm1(x[valid])
        )

        result[valid] = numerator / denominator

        return result

    def wien_peak_wavelength(self, temperature):
        """
        Wien's displacement law.
        """

        b = 2.897771955e-3

        return b / temperature

    def stefan_boltzmann_flux(self, temperature):
        return self.config.sigma_SB * temperature ** 4

    def radiative_power(self, area, temperature):
        return (
            self.config.sigma_SB
            * area
            * temperature ** 4
        )

    def photon_number_spectrum(self, frequency, temperature):
        """
        Approximate photon-number spectral radiance.
        """

        B = self.planck_frequency(
            frequency,
            temperature
        )

        energy = self.config.h * np.asarray(frequency)

        return np.divide(
            B,
            energy,
            out=np.zeros_like(B),
            where=energy != 0
        )


# ============================================================
# SPECTRAL GRID
# ============================================================

@dataclass
class SpectralGrid:

    values: np.ndarray
    unit: str = "wavelength"

    def __post_init__(self):

        self.values = np.asarray(
            self.values,
            dtype=float
        )

        if self.values.ndim != 1:
            raise ValueError(
                "Spectral grid must be 1-dimensional."
            )

        if len(self.values) < 2:
            raise ValueError(
                "Spectral grid requires at least 2 points."
            )

        if np.any(self.values <= 0):
            raise ValueError(
                "Spectral values must be positive."
            )

    @classmethod
    def wavelength(
        cls,
        minimum,
        maximum,
        points=1000,
        logarithmic=True
    ):

        if logarithmic:
            values = np.geomspace(
                minimum,
                maximum,
                points
            )
        else:
            values = np.linspace(
                minimum,
                maximum,
                points
            )

        return cls(
            values,
            "wavelength"
        )

    @classmethod
    def frequency(
        cls,
        minimum,
        maximum,
        points=1000,
        logarithmic=True
    ):

        if logarithmic:
            values = np.geomspace(
                minimum,
                maximum,
                points
            )
        else:
            values = np.linspace(
                minimum,
                maximum,
                points
            )

        return cls(
            values,
            "frequency"
        )


# ============================================================
# OPACITY / MATERIAL PROPERTIES
# ============================================================

@dataclass
class RadiationMaterial:

    absorption: float = 0.0
    scattering: float = 0.0

    emission: float = 0.0

    density: float = 1.0

    temperature: float = 300.0

    def extinction(self):

        return (
            self.absorption
            + self.scattering
        )

    def single_scattering_albedo(self):

        chi = self.extinction()

        if chi == 0:
            return 0.0

        return self.scattering / chi


# ============================================================
# OPTICAL DEPTH
# ============================================================

class OpticalDepthEngine:

    @staticmethod
    def optical_depth(
        extinction_coefficient,
        distance
    ):

        chi = np.asarray(
            extinction_coefficient,
            dtype=float
        )

        s = np.asarray(
            distance,
            dtype=float
        )

        if chi.ndim == 0:
            return chi * s

        if len(chi) != len(s):
            raise ValueError(
                "Coefficient and distance arrays must match."
            )

        return np.trapezoid(
            chi,
            s
        )

    @staticmethod
    def cumulative_optical_depth(
        extinction,
        distance
    ):

        extinction = np.asarray(
            extinction,
            dtype=float
        )

        distance = np.asarray(
            distance,
            dtype=float
        )

        tau = np.zeros_like(distance)

        tau[1:] = np.cumsum(
            0.5
            * (
                extinction[1:]
                + extinction[:-1]
            )
            * np.diff(distance)
        )

        return tau

    @staticmethod
    def transmission(tau):

        return np.exp(-np.asarray(tau))

    @staticmethod
    def attenuation(intensity, tau):

        return (
            np.asarray(intensity)
            * np.exp(-np.asarray(tau))
        )


# ============================================================
# BEER-LAMBERT TRANSPORT
# ============================================================

class BeerLambertEngine:

    @staticmethod
    def transmit(
        initial_intensity,
        absorption_coefficient,
        distance
    ):

        tau = (
            np.asarray(absorption_coefficient)
            * distance
        )

        return (
            initial_intensity
            * np.exp(-tau)
        )

    @staticmethod
    def optical_depth(
        absorption_coefficient,
        distance
    ):

        return (
            np.asarray(absorption_coefficient)
            * distance
        )


# ============================================================
# SOURCE FUNCTION
# ============================================================

class SourceFunctionEngine:

    @staticmethod
    def source_function(
        emission,
        extinction
    ):

        emission = np.asarray(
            emission,
            dtype=float
        )

        extinction = np.asarray(
            extinction,
            dtype=float
        )

        return np.divide(
            emission,
            extinction,
            out=np.zeros_like(emission),
            where=extinction != 0
        )

    @staticmethod
    def thermal_source(
        temperature
    ):

        return temperature


# ============================================================
# FORMAL RADIATIVE TRANSFER
# ============================================================

class RadiativeTransferEngine:

    @staticmethod
    def constant_source_solution(
        I0,
        source_function,
        optical_depth
    ):
        """
        Solution:

        I(tau) =
            I0 exp(-tau)
            + S(1-exp(-tau))
        """

        tau = np.asarray(
            optical_depth,
            dtype=float
        )

        return (
            I0 * np.exp(-tau)
            + source_function
            * (1.0 - np.exp(-tau))
        )

    @staticmethod
    def slab_solution(
        I0,
        source,
        extinction,
        distance
    ):

        tau = (
            np.asarray(extinction)
            * distance
        )

        return RadiativeTransferEngine.constant_source_solution(
            I0,
            source,
            tau
        )

    @staticmethod
    def formal_solution(
        optical_depth,
        source_function,
        incoming_intensity=0.0
    ):
        """
        Numerical formal solution:

            dI/dtau = I - S

        using a discrete optical-depth grid.
        """

        tau = np.asarray(
            optical_depth,
            dtype=float
        )

        S = np.asarray(
            source_function,
            dtype=float
        )

        if len(tau) != len(S):
            raise ValueError(
                "tau and source arrays must have same length."
            )

        I = np.zeros_like(S)

        I[0] = incoming_intensity

        for i in range(1, len(tau)):

            dtau = tau[i] - tau[i - 1]

            attenuation = np.exp(-dtau)

            S_avg = 0.5 * (
                S[i] + S[i - 1]
            )

            I[i] = (
                I[i - 1] * attenuation
                + S_avg * (1.0 - attenuation)
            )

        return I


# ============================================================
# RADIATIVE EQUILIBRIUM
# ============================================================

class RadiativeEquilibrium:

    @staticmethod
    def equilibrium_temperature(
        absorbed_flux,
        emissivity=1.0
    ):

        if emissivity <= 0:
            raise ValueError(
                "Emissivity must be > 0."
            )

        sigma = RadiationConstants.sigma_SB

        return (
            absorbed_flux
            / (sigma * emissivity)
        ) ** 0.25

    @staticmethod
    def emitted_flux(
        temperature,
        emissivity=1.0
    ):

        return (
            emissivity
            * RadiationConstants.sigma_SB
            * temperature ** 4
        )

    @staticmethod
    def net_flux(
        temperature,
        incoming_flux,
        emissivity=1.0
    ):

        return (
            incoming_flux
            - RadiativeEquilibrium.emitted_flux(
                temperature,
                emissivity
            )
        )


# ============================================================
# GREY ATMOSPHERE
# ============================================================

class GreyAtmosphere:

    @staticmethod
    def temperature(
        optical_depth,
        effective_temperature
    ):
        """
        Eddington grey atmosphere approximation:

        T^4 =
            (3/4) Teff^4 (tau + 2/3)
        """

        tau = np.asarray(
            optical_depth,
            dtype=float
        )

        Teff = float(effective_temperature)

        return Teff * (
            0.75 * (tau + 2.0 / 3.0)
        ) ** 0.25

    @staticmethod
    def temperature_profile(
        optical_depth,
        effective_temperature
    ):

        return GreyAtmosphere.temperature(
            optical_depth,
            effective_temperature
        )


# ============================================================
# EDDINGTON APPROXIMATION
# ============================================================

class EddingtonApproximation:

    @staticmethod
    def mean_intensity(
        source_function
    ):

        return np.asarray(
            source_function,
            dtype=float
        )

    @staticmethod
    def flux(
        intensity_moments
    ):

        return np.asarray(
            intensity_moments,
            dtype=float
        )


# ============================================================
# DIFFUSION APPROXIMATION
# ============================================================

class RadiationDiffusionEngine:

    @staticmethod
    def diffusion_coefficient(
        extinction,
        scattering_factor=1.0 / 3.0
    ):

        chi = np.asarray(
            extinction,
            dtype=float
        )

        if np.any(chi <= 0):
            raise ValueError(
                "Extinction must be > 0."
            )

        return scattering_factor / chi

    @staticmethod
    def flux(
        radiation_energy_density,
        position,
        extinction
    ):
        """
        Simplified diffusion flux:

            F = -c / (3 chi) grad(E)
        """

        E = np.asarray(
            radiation_energy_density,
            dtype=float
        )

        x = np.asarray(
            position,
            dtype=float
        )

        chi = np.asarray(
            extinction,
            dtype=float
        )

        gradient = np.gradient(E, x)

        return (
            -RadiationConstants.c
            / (3.0 * chi)
            * gradient
        )


# ============================================================
# RADIATION FIELD
# ============================================================

@dataclass
class RadiationField:

    energy_density: np.ndarray

    flux: Optional[np.ndarray] = None

    mean_intensity: Optional[np.ndarray] = None

    radiation_pressure: Optional[np.ndarray] = None

    frequency: Optional[np.ndarray] = None


class RadiationFieldEngine:

    @staticmethod
    def energy_density_from_temperature(
        temperature
    ):

        T = np.asarray(
            temperature,
            dtype=float
        )

        return (
            RadiationConstants.a_rad
            * T ** 4
        )

    @staticmethod
    def pressure_from_energy_density(
        energy_density
    ):

        return (
            np.asarray(energy_density)
            / 3.0
        )

    @staticmethod
    def temperature_from_energy_density(
        energy_density
    ):

        return (
            np.asarray(energy_density)
            / RadiationConstants.a_rad
        ) ** 0.25

    @staticmethod
    def construct(
        temperature
    ):

        E = RadiationFieldEngine.energy_density_from_temperature(
            temperature
        )

        P = RadiationFieldEngine.pressure_from_energy_density(
            E
        )

        return RadiationField(
            energy_density=E,
            radiation_pressure=P
        )


# ============================================================
# PHOTON
# ============================================================

@dataclass
class PhotonPacket:

    position: np.ndarray

    direction: np.ndarray

    energy: float

    wavelength: float

    alive: bool = True

    distance_travelled: float = 0.0

    scatter_count: int = 0

    absorption_count: int = 0


# ============================================================
# MONTE CARLO PHOTON TRANSPORT
# ============================================================

class MonteCarloRadiationTransport:

    def __init__(
        self,
        absorption,
        scattering,
        seed=None
    ):

        self.absorption = float(absorption)
        self.scattering = float(scattering)

        self.extinction = (
            self.absorption
            + self.scattering
        )

        self.rng = np.random.default_rng(seed)

    def sample_free_path(self):

        if self.extinction <= 0:
            return np.inf

        return (
            -math.log(
                max(
                    self.rng.random(),
                    1e-15
                )
            )
            / self.extinction
        )

    def random_direction(self):

        mu = (
            2.0 * self.rng.random()
            - 1.0
        )

        phi = (
            2.0
            * math.pi
            * self.rng.random()
        )

        sin_theta = math.sqrt(
            max(0.0, 1.0 - mu ** 2)
        )

        return np.array([
            sin_theta * math.cos(phi),
            sin_theta * math.sin(phi),
            mu
        ])

    def scatter_direction(
        self,
        old_direction
    ):

        # Isotropic scattering approximation.
        return self.random_direction()

    def interaction(self):

        if self.extinction <= 0:
            return "none"

        probability_absorption = (
            self.absorption
            / self.extinction
        )

        if self.rng.random() < probability_absorption:
            return "absorption"

        return "scattering"

    def transport_packet(
        self,
        packet: PhotonPacket,
        max_interactions=100
    ):

        interactions = 0

        while (
            packet.alive
            and interactions < max_interactions
        ):

            path = self.sample_free_path()

            if not np.isfinite(path):
                break

            packet.position = (
                packet.position
                + packet.direction * path
            )

            packet.distance_travelled += path

            event = self.interaction()

            if event == "absorption":

                packet.absorption_count += 1
                packet.alive = False

            elif event == "scattering":

                packet.scatter_count += 1

                packet.direction = (
                    self.scatter_direction(
                        packet.direction
                    )
                )

            interactions += 1

        return packet

    def simulate(
        self,
        photon_count=10000,
        wavelength=500e-9
    ):

        packets = []

        for _ in range(photon_count):

            packet = PhotonPacket(
                position=np.zeros(3),
                direction=self.random_direction(),
                energy=(
                    RadiationConstants.h
                    * RadiationConstants.c
                    / wavelength
                ),
                wavelength=wavelength
            )

            packet = self.transport_packet(
                packet
            )

            packets.append(packet)

        absorbed = sum(
            p.absorption_count
            for p in packets
        )

        scattered = sum(
            p.scatter_count
            for p in packets
        )

        return {
            "packets": packets,
            "absorbed_events": absorbed,
            "scattered_events": scattered,
            "total_distance": sum(
                p.distance_travelled
                for p in packets
            )
        }


# ============================================================
# 1D RADIATION GRID
# ============================================================

@dataclass
class RadiationGrid1D:

    position: np.ndarray

    temperature: np.ndarray

    density: np.ndarray

    absorption: np.ndarray

    scattering: np.ndarray

    intensity: Optional[np.ndarray] = None

    radiation_energy: Optional[np.ndarray] = None

    def __post_init__(self):

        arrays = [
            self.position,
            self.temperature,
            self.density,
            self.absorption,
            self.scattering
        ]

        lengths = [
            len(np.asarray(x))
            for x in arrays
        ]

        if len(set(lengths)) != 1:
            raise ValueError(
                "All grid arrays must have equal length."
            )


class RadiationGridEngine:

    @staticmethod
    def extinction(grid):

        return (
            np.asarray(grid.absorption)
            + np.asarray(grid.scattering)
        )

    @staticmethod
    def optical_depth(grid):

        chi = RadiationGridEngine.extinction(
            grid
        )

        return OpticalDepthEngine.cumulative_optical_depth(
            chi,
            grid.position
        )

    @staticmethod
    def thermal_source(grid):

        return (
            RadiationConstants.a_rad
            * grid.temperature ** 4
        )

    @staticmethod
    def initialize_radiation(grid):

        grid.radiation_energy = (
            RadiationGridEngine.thermal_source(
                grid
            )
        )

        return grid


# ============================================================
# SPECTRAL RADIATION ENGINE
# ============================================================

class SpectralRadiationEngine:

    def __init__(self, config=None):

        self.config = config or SM9Config()

        self.blackbody = BlackbodyRadiation(
            self.config
        )

    def spectrum(
        self,
        wavelengths,
        temperature
    ):

        return self.blackbody.planck_wavelength(
            wavelengths,
            temperature
        )

    def total_flux(
        self,
        temperature
    ):

        return self.blackbody.stefan_boltzmann_flux(
            temperature
        )

    def peak_wavelength(
        self,
        temperature
    ):

        return self.blackbody.wien_peak_wavelength(
            temperature
        )

    def spectral_power(
        self,
        wavelengths,
        temperature,
        area=1.0
    ):

        B = self.spectrum(
            wavelengths,
            temperature
        )

        # Integrate spectral radiance over wavelength.
        return (
            area
            * math.pi
            * np.trapezoid(
                B,
                wavelengths
            )
        )


# ============================================================
# RADIATION PRESSURE
# ============================================================

class RadiationPressureEngine:

    @staticmethod
    def pressure_from_energy_density(
        energy_density
    ):

        return (
            np.asarray(energy_density)
            / 3.0
        )

    @staticmethod
    def pressure_from_flux(
        flux
    ):

        return (
            np.asarray(flux)
            / RadiationConstants.c
        )

    @staticmethod
    def force_from_flux(
        flux,
        area,
        reflectivity=0.0
    ):

        F = np.asarray(flux)

        momentum_factor = (
            1.0 + reflectivity
        )

        return (
            F
            * area
            / RadiationConstants.c
            * momentum_factor
        )


# ============================================================
# EMISSION ENGINE
# ============================================================

class EmissionEngine:

    @staticmethod
    def thermal_emission(
        temperature,
        emissivity=1.0
    ):

        return (
            emissivity
            * RadiationConstants.sigma_SB
            * np.asarray(temperature) ** 4
        )

    @staticmethod
    def blackbody_emission(
        wavelength,
        temperature
    ):

        bb = BlackbodyRadiation()

        return bb.planck_wavelength(
            wavelength,
            temperature
        )

    @staticmethod
    def photon_rate(
        power,
        wavelength
    ):

        energy = (
            RadiationConstants.h
            * RadiationConstants.c
            / wavelength
        )

        return (
            np.asarray(power)
            / energy
        )


# ============================================================
# SCATTERING ENGINE
# ============================================================

class ScatteringEngine:

    @staticmethod
    def scattering_probability(
        scattering,
        extinction
    ):

        scattering = np.asarray(
            scattering,
            dtype=float
        )

        extinction = np.asarray(
            extinction,
            dtype=float
        )

        return np.divide(
            scattering,
            extinction,
            out=np.zeros_like(scattering),
            where=extinction != 0
        )

    @staticmethod
    def isotropic_direction(
        count=1,
        seed=None
    ):

        rng = np.random.default_rng(seed)

        mu = (
            2.0 * rng.random(count)
            - 1.0
        )

        phi = (
            2.0
            * math.pi
            * rng.random(count)
        )

        sin_theta = np.sqrt(
            np.maximum(
                0.0,
                1.0 - mu ** 2
            )
        )

        return np.column_stack([
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            mu
        ])


# ============================================================
# RADIATION STATISTICS
# ============================================================

class RadiationStatistics:

    @staticmethod
    def luminosity(
        flux,
        radius
    ):

        return (
            4.0
            * math.pi
            * radius ** 2
            * flux
        )

    @staticmethod
    def flux_at_radius(
        luminosity,
        radius
    ):

        return (
            luminosity
            / (
                4.0
                * math.pi
                * radius ** 2
            )
        )

    @staticmethod
    def radiation_energy(
        temperature,
        volume
    ):

        return (
            RadiationConstants.a_rad
            * temperature ** 4
            * volume
        )


# ============================================================
# RADIATION VALIDATOR
# ============================================================

class RadiationValidator:

    @staticmethod
    def validate_planck_temperature(
        temperature
    ):

        return bool(
            np.isfinite(temperature)
            and temperature > 0
        )

    @staticmethod
    def validate_optical_depth(
        tau
    ):

        tau = np.asarray(tau)

        return bool(
            np.all(np.isfinite(tau))
            and np.all(tau >= 0)
        )

    @staticmethod
    def validate_blackbody(
        temperature
    ):

        bb = BlackbodyRadiation()

        wavelength = np.array([
            100e-9,
            500e-9,
            1e-6,
            10e-6
        ])

        spectrum = bb.planck_wavelength(
            wavelength,
            temperature
        )

        return bool(
            np.all(np.isfinite(spectrum))
            and np.all(spectrum >= 0)
        )

    @staticmethod
    def validate_transfer():

        tau = np.linspace(
            0.0,
            10.0,
            100
        )

        I = RadiativeTransferEngine.constant_source_solution(
            I0=1.0,
            source_function=2.0,
            optical_depth=tau
        )

        return bool(
            np.all(np.isfinite(I))
            and I[-1] > I[0]
        )

    @classmethod
    def run_all(cls):

        results = {
            "planck": cls.validate_blackbody(
                5778.0
            ),
            "optical_depth": cls.validate_optical_depth(
                np.array([0, 0.1, 1, 10])
            ),
            "transfer": cls.validate_transfer()
        }

        results["all_passed"] = all(
            results.values()
        )

        return results


# ============================================================
# UNIFIED SM9 ENGINE
# ============================================================

class RadiationTransportEngine:

    def __init__(self, config=None):

        self.config = config or SM9Config()

        self.blackbody = BlackbodyRadiation(
            self.config
        )

        self.optical_depth = OpticalDepthEngine()

        self.transfer = RadiativeTransferEngine()

        self.spectral = SpectralRadiationEngine(
            self.config
        )

        self.field = RadiationFieldEngine()

        self.diffusion = RadiationDiffusionEngine()

        self.pressure = RadiationPressureEngine()

        self.emission = EmissionEngine()

        self.scattering = ScatteringEngine()

        self.equilibrium = RadiativeEquilibrium()

        self.grey_atmosphere = GreyAtmosphere()

    # --------------------------------------------------------
    # BLACKBODY
    # --------------------------------------------------------

    def blackbody_spectrum(
        self,
        wavelength,
        temperature
    ):

        return self.blackbody.planck_wavelength(
            wavelength,
            temperature
        )

    def peak_wavelength(
        self,
        temperature
    ):

        return self.blackbody.wien_peak_wavelength(
            temperature
        )

    def blackbody_flux(
        self,
        temperature
    ):

        return self.blackbody.stefan_boltzmann_flux(
            temperature
        )

    # --------------------------------------------------------
    # TRANSPORT
    # --------------------------------------------------------

    def calculate_optical_depth(
        self,
        extinction,
        distance
    ):

        return OpticalDepthEngine.cumulative_optical_depth(
            extinction,
            distance
        )

    def transmit(
        self,
        intensity,
        optical_depth
    ):

        return OpticalDepthEngine.attenuation(
            intensity,
            optical_depth
        )

    def transfer_solution(
        self,
        optical_depth,
        source,
        incoming=0.0
    ):

        return RadiativeTransferEngine.formal_solution(
            optical_depth,
            source,
            incoming
        )

    # --------------------------------------------------------
    # RADIATION FIELD
    # --------------------------------------------------------

    def radiation_energy_density(
        self,
        temperature
    ):

        return RadiationFieldEngine.energy_density_from_temperature(
            temperature
        )

    def radiation_pressure(
        self,
        energy_density
    ):

        return RadiationFieldEngine.pressure_from_energy_density(
            energy_density
        )

    # --------------------------------------------------------
    # MONTE CARLO
    # --------------------------------------------------------

    def monte_carlo(
        self,
        absorption,
        scattering,
        photons=None,
        wavelength=500e-9
    ):

        if photons is None:
            photons = self.config.monte_carlo_photons

        engine = MonteCarloRadiationTransport(
            absorption,
            scattering,
            self.config.random_seed
        )

        return engine.simulate(
            photon_count=photons,
            wavelength=wavelength
        )

    # --------------------------------------------------------
    # ATMOSPHERE
    # --------------------------------------------------------

    def grey_temperature(
        self,
        optical_depth,
        effective_temperature
    ):

        return GreyAtmosphere.temperature(
            optical_depth,
            effective_temperature
        )

    # --------------------------------------------------------
    # EQUILIBRIUM
    # --------------------------------------------------------

    def equilibrium_temperature(
        self,
        absorbed_flux,
        emissivity=1.0
    ):

        return RadiativeEquilibrium.equilibrium_temperature(
            absorbed_flux,
            emissivity
        )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    def report(
        self,
        temperature,
        area=1.0
    ):

        flux = self.blackbody_flux(
            temperature
        )

        wavelength = self.peak_wavelength(
            temperature
        )

        power = (
            flux
            * area
        )

        energy_density = (
            self.radiation_energy_density(
                temperature
            )
        )

        pressure = (
            self.radiation_pressure(
                energy_density
            )
        )

        return {
            "temperature_K": temperature,
            "blackbody_flux_W_m2": flux,
            "peak_wavelength_m": wavelength,
            "peak_wavelength_nm": wavelength * 1e9,
            "power_W": power,
            "radiation_energy_density_J_m3": energy_density,
            "radiation_pressure_Pa": pressure
        }


# ============================================================
# SM9 MODULE WRAPPER
# ============================================================

class RadiationTransportModule:

    NAME = "SM9"
    TITLE = "Radiation Transport Engine"
    VERSION = "1.0"

    def __init__(self):

        self.engine = RadiationTransportEngine()

    def calculate(
        self,
        operation,
        **kwargs
    ):

        operation = operation.lower().strip()

        if operation in (
            "blackbody",
            "planck",
            "planck_spectrum"
        ):

            return self.engine.blackbody_spectrum(
                kwargs["wavelength"],
                kwargs["temperature"]
            )

        if operation in (
            "wien",
            "peak_wavelength"
        ):

            return self.engine.peak_wavelength(
                kwargs["temperature"]
            )

        if operation in (
            "stefan",
            "blackbody_flux"
        ):

            return self.engine.blackbody_flux(
                kwargs["temperature"]
            )

        if operation in (
            "optical_depth",
            "tau"
        ):

            return self.engine.calculate_optical_depth(
                kwargs["extinction"],
                kwargs["distance"]
            )

        if operation in (
            "transmission",
            "attenuation"
        ):

            return self.engine.transmit(
                kwargs["intensity"],
                kwargs["optical_depth"]
            )

        if operation in (
            "transfer",
            "radiative_transfer"
        ):

            return self.engine.transfer_solution(
                kwargs["optical_depth"],
                kwargs["source"],
                kwargs.get("incoming", 0.0)
            )

        if operation in (
            "radiation_energy",
            "energy_density"
        ):

            return self.engine.radiation_energy_density(
                kwargs["temperature"]
            )

        if operation in (
            "radiation_pressure",
            "pressure"
        ):

            return self.engine.radiation_pressure(
                kwargs["energy_density"]
            )

        if operation in (
            "equilibrium",
            "equilibrium_temperature"
        ):

            return self.engine.equilibrium_temperature(
                kwargs["absorbed_flux"],
                kwargs.get("emissivity", 1.0)
            )

        if operation in (
            "grey_atmosphere",
            "grey_temperature"
        ):

            return self.engine.grey_temperature(
                kwargs["optical_depth"],
                kwargs["effective_temperature"]
            )

        if operation in (
            "monte_carlo",
            "mc"
        ):

            return self.engine.monte_carlo(
                kwargs["absorption"],
                kwargs["scattering"],
                kwargs.get("photons"),
                kwargs.get("wavelength", 500e-9)
            )

        if operation == "report":

            return self.engine.report(
                kwargs["temperature"],
                kwargs.get("area", 1.0)
            )

        raise ValueError(
            f"Unknown SM9 operation: {operation}"
        )


# ============================================================
# GLOBAL INSTANCE
# ============================================================

ANJAY_SM9 = RadiationTransportModule()


# ============================================================
# SELF TEST
# ============================================================

def sm9_self_test():

    print("=" * 60)
    print("ANJAY AI — SM9 RADIATION TRANSPORT")
    print("=" * 60)

    results = RadiationValidator.run_all()

    for name, passed in results.items():

        if name == "all_passed":
            continue

        print(
            f"{name:<25}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("-" * 60)

    report = ANJAY_SM9.calculate(
        "report",
        temperature=5778.0,
        area=1.0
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
    sm9_self_test()
