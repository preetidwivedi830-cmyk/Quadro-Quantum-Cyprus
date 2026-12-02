"""
bobobo
"""
# ============================================================
# ANJAY EXTREME SPACE ENGINE
# SM8 — STELLAR EVOLUTION ENGINE
# ============================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Callable
import math
import numpy as np


# ============================================================
# CONSTANTS
# ============================================================

G = 6.67430e-11
C = 299792458.0
SIGMA_SB = 5.670374419e-8
K_B = 1.380649e-23
M_SUN = 1.98847e30
R_SUN = 6.957e8
L_SUN = 3.828e26

M_H = 1.6735575e-27
M_U = 1.66053906660e-27


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class StellarEvolutionConfig:

    G: float = G
    c: float = C

    solar_mass: float = M_SUN
    solar_radius: float = R_SUN
    solar_luminosity: float = L_SUN

    timestep_years: float = 1e5

    minimum_temperature: float = 1.0
    minimum_density: float = 1e-20

    max_steps: int = 100000

    enable_validation: bool = True


# ============================================================
# STELLAR COMPOSITION
# ============================================================

@dataclass
class StellarComposition:

    hydrogen: float = 0.70
    helium: float = 0.28
    metals: float = 0.02

    def __post_init__(self):

        total = (
            self.hydrogen
            + self.helium
            + self.metals
        )

        if not math.isclose(
            total,
            1.0,
            rel_tol=1e-8,
            abs_tol=1e-8
        ):
            raise ValueError(
                "Mass fractions must sum to 1."
            )

        if min(
            self.hydrogen,
            self.helium,
            self.metals
        ) < 0:
            raise ValueError(
                "Composition fractions cannot be negative."
            )

    def mean_molecular_weight(
        self
    ) -> float:

        X = self.hydrogen
        Y = self.helium
        Z = self.metals

        # Fully ionized approximate mixture.
        denominator = (
            2.0 * X
            + 0.75 * Y
            + 0.5 * Z
        )

        return 1.0 / denominator


# ============================================================
# STAR STATE
# ============================================================

@dataclass
class StarState:

    mass: float
    radius: float
    luminosity: float
    effective_temperature: float

    central_temperature: float
    central_density: float

    age_years: float = 0.0

    hydrogen_core_fraction: float = 0.70
    helium_core_fraction: float = 0.28

    metallicity: float = 0.02

    phase: str = "pre-main-sequence"

    core_mass: float = 0.0

    total_energy_generated: float = 0.0

    def copy(self) -> "StarState":

        return StarState(
            mass=self.mass,
            radius=self.radius,
            luminosity=self.luminosity,
            effective_temperature=self.effective_temperature,
            central_temperature=self.central_temperature,
            central_density=self.central_density,
            age_years=self.age_years,
            hydrogen_core_fraction=self.hydrogen_core_fraction,
            helium_core_fraction=self.helium_core_fraction,
            metallicity=self.metallicity,
            phase=self.phase,
            core_mass=self.core_mass,
            total_energy_generated=
                self.total_energy_generated
        )


# ============================================================
# BASIC STELLAR PHYSICS
# ============================================================

class StellarPhysics:

    @staticmethod
    def luminosity_from_radius_temperature(
        radius: float,
        temperature: float
    ) -> float:

        return (
            4.0
            * math.pi
            * radius ** 2
            * SIGMA_SB
            * temperature ** 4
        )

    @staticmethod
    def effective_temperature(
        luminosity: float,
        radius: float
    ) -> float:

        denominator = (
            4.0
            * math.pi
            * SIGMA_SB
            * radius ** 2
        )

        return (
            luminosity /
            denominator
        ) ** 0.25

    @staticmethod
    def surface_gravity(
        mass: float,
        radius: float
    ) -> float:

        return G * mass / radius ** 2

    @staticmethod
    def escape_velocity(
        mass: float,
        radius: float
    ) -> float:

        return math.sqrt(
            2.0 * G * mass / radius
        )

    @staticmethod
    def mean_density(
        mass: float,
        radius: float
    ) -> float:

        volume = (
            4.0
            / 3.0
            * math.pi
            * radius ** 3
        )

        return mass / volume

    @staticmethod
    def gravitational_binding_energy(
        mass: float,
        radius: float,
        structure_factor: float = 3.0 / 5.0
    ) -> float:

        return (
            structure_factor
            * G
            * mass ** 2
            / radius
        )


# ============================================================
# STELLAR SCALING RELATIONS
# ============================================================

class StellarScaling:

    @staticmethod
    def mass_luminosity(
        mass_solar: float
    ) -> float:

        mass_solar = max(
            mass_solar,
            1e-12
        )

        # Approximate main-sequence relation.
        if mass_solar < 0.43:
            exponent = 2.3
        elif mass_solar < 2.0:
            exponent = 4.0
        elif mass_solar < 20.0:
            exponent = 3.5
        else:
            exponent = 3.0

        return mass_solar ** exponent

    @staticmethod
    def mass_radius(
        mass_solar: float
    ) -> float:

        mass_solar = max(
            mass_solar,
            1e-12
        )

        return mass_solar ** 0.8

    @staticmethod
    def main_sequence_lifetime_years(
        mass_solar: float
    ) -> float:

        mass_solar = max(
            mass_solar,
            1e-12
        )

        luminosity_ratio = (
            StellarScaling.mass_luminosity(
                mass_solar
            )
        )

        # Approximate fuel fraction.
        fuel_fraction = 0.10

        return (
            1.0e10
            * fuel_fraction
            * mass_solar
            / max(luminosity_ratio, 1e-30)
        )


# ============================================================
# EQUATION OF STATE
# ============================================================

class StellarEOS:

    @staticmethod
    def ideal_gas_pressure(
        rho: float,
        temperature: float,
        mean_molecular_weight: float
    ) -> float:

        return (
            rho
            * K_B
            * temperature
            / (
                mean_molecular_weight
                * M_U
            )
        )

    @staticmethod
    def radiation_pressure(
        temperature: float
    ) -> float:

        a = (
            4.0
            * SIGMA_SB
            / C
        )

        return (
            a
            * temperature ** 4
            / 3.0
        )

    @staticmethod
    def total_pressure(
        rho: float,
        temperature: float,
        mean_molecular_weight: float
    ) -> float:

        return (
            StellarEOS.ideal_gas_pressure(
                rho,
                temperature,
                mean_molecular_weight
            )
            +
            StellarEOS.radiation_pressure(
                temperature
            )
        )


# ============================================================
# ENERGY GENERATION
# ============================================================

class NuclearEnergy:

    @staticmethod
    def pp_chain(
        rho: float,
        temperature: float,
        X: float
    ) -> float:

        """
        Simplified proton-proton-chain scaling.

        Returns approximate energy generation rate
        per unit mass.

        Not a nuclear reaction network.
        """

        T6 = temperature / 1.0e6

        rate = (
            1.07e-7
            * rho
            * X ** 2
            * T6 ** 4
        )

        return max(
            float(rate),
            0.0
        )

    @staticmethod
    def cno_cycle(
        rho: float,
        temperature: float,
        X: float,
        CNO: float
    ) -> float:

        T6 = temperature / 1.0e6

        rate = (
            8.24e-26
            * rho
            * X
            * CNO
            * T6 ** 20
        )

        return max(
            float(rate),
            0.0
        )

    @staticmethod
    def triple_alpha(
        rho: float,
        temperature: float,
        Y: float
    ) -> float:

        T8 = temperature / 1.0e8

        rate = (
            5.1e8
            * rho ** 2
            * Y ** 3
            * T8 ** (-3.0)
            * math.exp(
                -4.4027 / max(T8, 1e-12)
            )
        )

        return max(
            float(rate),
            0.0
        )

    @staticmethod
    def pp_vs_cno(
        temperature: float
    ) -> str:

        if temperature < 1.7e7:
            return "pp-chain-dominated"

        return "CNO-cycle-important"


# ============================================================
# RADIATIVE TRANSPORT
# ============================================================

class RadiativeTransport:

    @staticmethod
    def radiative_gradient(
        luminosity: float,
        mass_coordinate: float,
        pressure: float,
        temperature: float,
        opacity: float
    ) -> float:

        denominator = (
            16.0
            * math.pi
            * SIGMA_SB
            * C
            * G
            * max(
                mass_coordinate,
                1e-30
            )
            * temperature ** 4
        )

        numerator = (
            3.0
            * opacity
            * luminosity
            * pressure
        )

        return (
            numerator /
            max(denominator, 1e-300)
        )


# ============================================================
# CONVECTION
# ============================================================

class ConvectionModel:

    @staticmethod
    def schwartzschild_unstable(
        radiative_gradient: float,
        adiabatic_gradient: float = 0.4
    ) -> bool:

        return (
            radiative_gradient
            > adiabatic_gradient
        )

    @staticmethod
    def classify_transport(
        radiative_gradient: float,
        adiabatic_gradient: float = 0.4
    ) -> str:

        if ConvectionModel.schwartzschild_unstable(
            radiative_gradient,
            adiabatic_gradient
        ):
            return "convective"

        return "radiative"


# ============================================================
# STELLAR STRUCTURE GRID
# ============================================================

class StellarStructureGrid:

    def __init__(
        self,
        mass: float,
        radius: float,
        resolution: int = 256
    ):

        if mass <= 0:
            raise ValueError(
                "Mass must be positive."
            )

        if radius <= 0:
            raise ValueError(
                "Radius must be positive."
            )

        if resolution < 8:
            raise ValueError(
                "Resolution must be >= 8."
            )

        self.mass = mass
        self.radius = radius
        self.resolution = resolution

        self.r = np.linspace(
            0.0,
            radius,
            resolution
        )

        self.mass_coordinate = np.zeros(
            resolution
        )

        self.density = np.zeros(
            resolution
        )

        self.pressure = np.zeros(
            resolution
        )

        self.temperature = np.zeros(
            resolution
        )

        self.luminosity = np.zeros(
            resolution
        )

        self.energy_generation = np.zeros(
            resolution
        )

        self.opacity = np.zeros(
            resolution
        )

    def initialize_polytropic_profile(
        self,
        central_density: float,
        central_temperature: float,
        density_exponent: float = 2.0,
        temperature_exponent: float = 1.0
    ):

        x = self.r / self.radius

        self.density = (
            central_density
            * np.maximum(
                0.0,
                1.0 - x ** 2
            ) ** density_exponent
        )

        self.temperature = (
            central_temperature
            * np.maximum(
                0.0,
                1.0 - x ** 2
            ) ** temperature_exponent
        )

        self.density[-1] = max(
            self.density[-1],
            1e-30
        )

        self.temperature[-1] = max(
            self.temperature[-1],
            1.0
        )

    def approximate_mass_profile(self):

        dr = self.radius / (
            self.resolution - 1
        )

        shell_volume = (
            4.0
            * math.pi
            * np.maximum(
                self.r,
                dr / 2.0
            ) ** 2
            * dr
        )

        shell_mass = (
            self.density
            * shell_volume
        )

        self.mass_coordinate = np.cumsum(
            shell_mass
        )

        total = self.mass_coordinate[-1]

        if total > 0:
            self.mass_coordinate *= (
                self.mass / total
            )

    def apply_eos(
        self,
        composition: StellarComposition
    ):

        mu = composition.mean_molecular_weight()

        self.pressure = np.array([
            StellarEOS.total_pressure(
                float(rho),
                float(T),
                mu
            )
            for rho, T
            in zip(
                self.density,
                self.temperature
            )
        ])

    def apply_energy_generation(
        self,
        composition: StellarComposition
    ):

        self.energy_generation = np.array([
            NuclearEnergy.pp_chain(
                float(rho),
                float(T),
                composition.hydrogen
            )
            +
            NuclearEnergy.cno_cycle(
                float(rho),
                float(T),
                composition.hydrogen,
                composition.metals
            )
            for rho, T
            in zip(
                self.density,
                self.temperature
            )
        ])

    def total_generated_luminosity(self) -> float:

        dr = self.radius / (
            self.resolution - 1
        )

        shell_volume = (
            4.0
            * math.pi
            * np.maximum(
                self.r,
                dr / 2.0
            ) ** 2
            * dr
        )

        luminosity = np.sum(
            self.energy_generation
            * self.density
            * shell_volume
        )

        return float(luminosity)

    def summary(self) -> dict:

        return {
            "resolution": self.resolution,
            "mass_kg": self.mass,
            "radius_m": self.radius,
            "central_density":
                float(self.density[0]),
            "central_temperature":
                float(self.temperature[0]),
            "maximum_pressure":
                float(np.max(self.pressure)),
            "generated_luminosity_W":
                self.total_generated_luminosity()
        }


# ============================================================
# STELLAR EVOLUTION MODEL
# ============================================================

class StellarEvolutionEngine:

    def __init__(
        self,
        state: StarState,
        composition: Optional[
            StellarComposition
        ] = None,
        config: Optional[
            StellarEvolutionConfig
        ] = None
    ):

        self.state = state

        self.composition = (
            composition
            or StellarComposition()
        )

        self.config = (
            config
            or StellarEvolutionConfig()
        )

        self.history = []

    # --------------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------------

    @classmethod
    def from_mass(
        cls,
        mass_solar: float,
        composition: Optional[
            StellarComposition
        ] = None
    ) -> "StellarEvolutionEngine":

        if mass_solar <= 0:
            raise ValueError(
                "Stellar mass must be positive."
            )

        mass = mass_solar * M_SUN

        radius = (
            StellarScaling.mass_radius(
                mass_solar
            )
            * R_SUN
        )

        luminosity = (
            StellarScaling.mass_luminosity(
                mass_solar
            )
            * L_SUN
        )

        temperature = (
            StellarPhysics
            .effective_temperature(
                luminosity,
                radius
            )
        )

        # Approximate central values.
        central_temperature = (
            G
            * mass
            * M_U
            /
            (
                3.0
                * K_B
                * radius
            )
            * 1.0e1
        )

        central_temperature = max(
            central_temperature,
            1.0e6
        )

        central_density = (
            50.0
            * StellarPhysics.mean_density(
                mass,
                radius
            )
        )

        state = StarState(
            mass=mass,
            radius=radius,
            luminosity=luminosity,
            effective_temperature=temperature,
            central_temperature=
                central_temperature,
            central_density=
                central_density,
            hydrogen_core_fraction=
                (
                    composition.hydrogen
                    if composition
                    else 0.70
                ),
            helium_core_fraction=
                (
                    composition.helium
                    if composition
                    else 0.28
                ),
            metallicity=
                (
                    composition.metals
                    if composition
                    else 0.02
                ),
            phase="main-sequence"
        )

        return cls(
            state,
            composition
        )

    # --------------------------------------------------------
    # PHASE CLASSIFICATION
    # --------------------------------------------------------

    def classify_phase(self) -> str:

        M = self.state.mass / M_SUN
        T = self.state.central_temperature
        age = self.state.age_years

        lifetime = (
            StellarScaling
            .main_sequence_lifetime_years(M)
        )

        Xc = self.state.hydrogen_core_fraction

        if T < 1.0e7 and age < 1.0e7:
            return "pre-main-sequence"

        if Xc > 0.10 and age < lifetime:
            return "main-sequence"

        if T < 1.0e8:
            return "red-giant"

        if T < 3.0e8:
            return "helium-burning"

        if M < 8.0:
            return "late-stage-low-mass-star"

        if T < 7.0e8:
            return "carbon-burning"

        if T < 1.5e9:
            return "advanced-burning"

        return "late-massive-star"

    # --------------------------------------------------------
    # CORE EVOLUTION
    # --------------------------------------------------------

    def evolve_core(
        self,
        dt_years: float
    ):

        M = self.state.mass / M_SUN

        lifetime = (
            StellarScaling
            .main_sequence_lifetime_years(M)
        )

        if self.state.phase == "main-sequence":

            depletion_rate = (
                self.composition.hydrogen
                / max(lifetime, 1.0)
            )

            self.state.hydrogen_core_fraction -= (
                depletion_rate
                * dt_years
            )

            self.state.hydrogen_core_fraction = max(
                self.state.hydrogen_core_fraction,
                0.0
            )

            self.state.helium_core_fraction = min(
                1.0,
                self.state.helium_core_fraction
                +
                depletion_rate * dt_years
            )

            self.state.core_mass = (
                self.state.mass
                * (
                    0.10
                    +
                    0.25
                    * (
                        1.0
                        -
                        self.state.hydrogen_core_fraction
                        /
                        max(
                            self.composition.hydrogen,
                            1e-30
                        )
                    )
                )
            )

    # --------------------------------------------------------
    # GLOBAL EVOLUTION
    # --------------------------------------------------------

    def evolve_step(
        self,
        dt_years: Optional[float] = None
    ) -> StarState:

        if dt_years is None:
            dt_years = (
                self.config.timestep_years
            )

        dt_years = float(dt_years)

        self.history.append(
            self.state.copy()
        )

        self.evolve_core(
            dt_years
        )

        self.state.age_years += dt_years

        M = self.state.mass / M_SUN

        phase = self.classify_phase()

        self.state.phase = phase

        # Approximate phase-dependent structural changes.
        if phase == "red-giant":

            self.state.radius *= (
                1.0
                +
                1e-6 * dt_years
            )

            self.state.luminosity *= (
                1.0
                +
                5e-7 * dt_years
            )

        elif phase == "helium-burning":

            self.state.radius *= (
                1.0
                +
                1e-7 * dt_years
            )

            self.state.luminosity *= (
                1.0
                +
                1e-7 * dt_years
            )

        elif phase == "late-massive-star":

            self.state.central_temperature *= (
                1.0
                +
                1e-6 * dt_years
            )

        else:

            self.state.luminosity = (
                StellarScaling
                .mass_luminosity(M)
                * L_SUN
            )

        self.state.effective_temperature = (
            StellarPhysics
            .effective_temperature(
                self.state.luminosity,
                self.state.radius
            )
        )

        self.state.total_energy_generated += (
            self.state.luminosity
            * dt_years
            * 365.25
            * 24.0
            * 3600.0
        )

        return self.state.copy()

    def evolve(
        self,
        duration_years: float,
        timestep_years: Optional[float] = None
    ) -> list[StarState]:

        if duration_years <= 0:
            raise ValueError(
                "Duration must be positive."
            )

        if timestep_years is None:
            timestep_years = (
                self.config.timestep_years
            )

        steps = int(
            math.ceil(
                duration_years
                / timestep_years
            )
        )

        if steps > self.config.max_steps:

            raise ValueError(
                "Evolution requires too many steps. "
                "Increase timestep or max_steps."
            )

        results = []

        for _ in range(steps):

            results.append(
                self.evolve_step(
                    timestep_years
                )
            )

        return results

    # --------------------------------------------------------
    # REMNANT ESTIMATION
    # --------------------------------------------------------

    def estimate_remnant(
        self
    ) -> str:

        M = self.state.mass / M_SUN

        if M < 0.8:
            return "long-lived-low-mass-star"

        if M < 8.0:
            return "white-dwarf-progenitor"

        if M < 25.0:
            return "neutron-star-or-supernova-remnant"

        return "black-hole-progenitor"

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    def report(self) -> dict:

        M = self.state.mass / M_SUN

        return {
            "mass_solar": M,
            "mass_kg": self.state.mass,
            "radius_m": self.state.radius,
            "radius_solar": (
                self.state.radius / R_SUN
            ),
            "luminosity_W":
                self.state.luminosity,
            "luminosity_solar":
                (
                    self.state.luminosity
                    / L_SUN
                ),
            "effective_temperature_K":
                self.state.effective_temperature,
            "central_temperature_K":
                self.state.central_temperature,
            "central_density_kg_m3":
                self.state.central_density,
            "age_years":
                self.state.age_years,
            "phase":
                self.state.phase,
            "hydrogen_core_fraction":
                self.state.hydrogen_core_fraction,
            "helium_core_fraction":
                self.state.helium_core_fraction,
            "core_mass_kg":
                self.state.core_mass,
            "estimated_remnant":
                self.estimate_remnant()
        }


# ============================================================
# STELLAR POPULATION ENGINE
# ============================================================

class StellarPopulationEngine:

    def __init__(
        self,
        stars: Optional[
            Sequence[StellarEvolutionEngine]
        ] = None
    ):

        self.stars = list(stars or [])

    def add_star(
        self,
        star: StellarEvolutionEngine
    ):

        self.stars.append(star)

    def evolve_all(
        self,
        duration_years: float,
        timestep_years: float
    ) -> list[list[StarState]]:

        return [
            star.evolve(
                duration_years,
                timestep_years
            )
            for star in self.stars
        ]

    def total_mass(self) -> float:

        return sum(
            star.state.mass
            for star in self.stars
        )

    def total_luminosity(self) -> float:

        return sum(
            star.state.luminosity
            for star in self.stars
        )

    def phase_counts(self) -> dict:

        counts = {}

        for star in self.stars:

            phase = star.state.phase

            counts[phase] = (
                counts.get(phase, 0)
                + 1
            )

        return counts


# ============================================================
# VALIDATOR
# ============================================================

class SM8Validator:

    @staticmethod
    def validate_composition(
        composition: StellarComposition
    ) -> dict:

        total = (
            composition.hydrogen
            + composition.helium
            + composition.metals
        )

        return {
            "fractions_sum_to_one":
                math.isclose(
                    total,
                    1.0,
                    rel_tol=1e-8,
                    abs_tol=1e-8
                ),
            "nonnegative":
                min(
                    composition.hydrogen,
                    composition.helium,
                    composition.metals
                ) >= 0
        }

    @staticmethod
    def validate_star(
        star: StarState
    ) -> dict:

        return {
            "positive_mass":
                star.mass > 0,

            "positive_radius":
                star.radius > 0,

            "positive_luminosity":
                star.luminosity >= 0,

            "positive_temperature":
                star.effective_temperature > 0,

            "finite_values":
                all([
                    math.isfinite(star.mass),
                    math.isfinite(star.radius),
                    math.isfinite(star.luminosity),
                    math.isfinite(
                        star.effective_temperature
                    ),
                    math.isfinite(
                        star.central_temperature
                    ),
                    math.isfinite(
                        star.central_density
                    )
                ])
        }


# ============================================================
# UNIFIED SM8 ENGINE
# ============================================================

class StellarEvolutionModule:

    def __init__(
        self,
        config: Optional[
            StellarEvolutionConfig
        ] = None
    ):

        self.config = (
            config
            or StellarEvolutionConfig()
        )

    def create_star(
        self,
        mass_solar: float,
        composition: Optional[
            StellarComposition
        ] = None
    ) -> StellarEvolutionEngine:

        return StellarEvolutionEngine.from_mass(
            mass_solar,
            composition
        )

    def create_structure_grid(
        self,
        mass_solar: float,
        radius_solar: float,
        resolution: int = 256
    ) -> StellarStructureGrid:

        return StellarStructureGrid(
            mass=mass_solar * M_SUN,
            radius=radius_solar * R_SUN,
            resolution=resolution
        )

    def analyze_star(
        self,
        star: StellarEvolutionEngine
    ) -> dict:

        return star.report()

    def evolve_star(
        self,
        star: StellarEvolutionEngine,
        duration_years: float,
        timestep_years: float
    ) -> list[StarState]:

        return star.evolve(
            duration_years,
            timestep_years
        )


# ============================================================
# GLOBAL SM8 INSTANCE
# ============================================================

ANJAY_SM8 = StellarEvolutionModule()


# ============================================================
# SELF TEST
# ============================================================

def sm8_self_test():

    print("=" * 65)
    print("ANJAY SM8 — STELLAR EVOLUTION SELF TEST")
    print("=" * 65)

    # --------------------------------------------------------
    # COMPOSITION
    # --------------------------------------------------------

    composition = StellarComposition(
        hydrogen=0.70,
        helium=0.28,
        metals=0.02
    )

    print("\nCOMPOSITION:")
    print(
        SM8Validator.validate_composition(
            composition
        )
    )

    print(
        "Mean molecular weight:",
        composition.mean_molecular_weight()
    )

    # --------------------------------------------------------
    # CREATE STAR
    # --------------------------------------------------------

    star = ANJAY_SM8.create_star(
        mass_solar=1.0,
        composition=composition
    )

    print("\nINITIAL STAR:")
    print(star.report())

    print("\nSTAR VALIDATION:")
    print(
        SM8Validator.validate_star(
            star.state
        )
    )

    # --------------------------------------------------------
    # STELLAR SCALING
    # --------------------------------------------------------

    print("\nSCALING RELATIONS:")

    for mass in [0.5, 1.0, 5.0, 10.0]:

        luminosity = (
            StellarScaling
            .mass_luminosity(mass)
        )

        lifetime = (
            StellarScaling
            .main_sequence_lifetime_years(
                mass
            )
        )

        print(
            f"{mass:.1f} Msun -> "
            f"L={luminosity:.3e} Lsun, "
            f"lifetime={lifetime:.3e} years"
        )

    # --------------------------------------------------------
    # STRUCTURE GRID
    # --------------------------------------------------------

    grid = ANJAY_SM8.create_structure_grid(
        mass_solar=1.0,
        radius_solar=1.0,
        resolution=128
    )

    grid.initialize_polytropic_profile(
        central_density=1.5e5,
        central_temperature=1.5e7
    )

    grid.approximate_mass_profile()
    grid.apply_eos(composition)
    grid.apply_energy_generation(composition)

    print("\nSTRUCTURE GRID:")
    print(grid.summary())

    # --------------------------------------------------------
    # EVOLUTION
    # --------------------------------------------------------

    print("\nEVOLUTION:")

    history = star.evolve(
        duration_years=1.0e7,
        timestep_years=1.0e6
    )

    for state in history:

        print(
            f"age={state.age_years:.3e} yr | "
            f"phase={state.phase} | "
            f"Xc={state.hydrogen_core_fraction:.4f} | "
            f"Tc={state.central_temperature:.3e} K"
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\nFINAL REPORT:")
    print(star.report())

    # --------------------------------------------------------
    # POPULATION
    # --------------------------------------------------------

    population = StellarPopulationEngine([
        ANJAY_SM8.create_star(0.5),
        ANJAY_SM8.create_star(1.0),
        ANJAY_SM8.create_star(5.0),
        ANJAY_SM8.create_star(10.0)
    ])

    print("\nSTELLAR POPULATION:")
    print(
        "Total mass:",
        population.total_mass()
        / M_SUN,
        "Msun"
    )

    print(
        "Total luminosity:",
        population.total_luminosity()
        / L_SUN,
        "Lsun"
    )

    print(
        "Phase counts:",
        population.phase_counts()
    )

    print("\n" + "=" * 65)
    print("SM8 SELF TEST COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    sm8_self_test()
