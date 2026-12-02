"""
boooooooooooooooooooo
"""
# ============================================================
# ANJAY EXTREME COMPUTE ENGINE — SM6
# RELATIVISTIC HYDRODYNAMICS + NEUTRON STAR ENGINE
# ============================================================

import math
import numpy as np
from dataclasses import dataclass

G = 6.67430e-11
C = 299792458.0
M_SUN = 1.98847e30


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class RelHydroConfig:
    gamma: float = 5.0 / 3.0
    density_floor: float = 1e-12
    pressure_floor: float = 1e-12
    courant_factor: float = 0.4
    tolerance: float = 1e-10


# ============================================================
# EQUATION OF STATE
# ============================================================

class EquationOfState:

    def __init__(self, gamma=5.0 / 3.0):
        self.gamma = gamma

    def pressure(self, density, internal_energy):
        return (
            (self.gamma - 1.0)
            * density
            * internal_energy
        )

    def internal_energy(self, density, pressure):
        if density <= 0:
            raise ValueError("Density must be positive.")

        return pressure / (
            (self.gamma - 1.0) * density
        )

    def sound_speed(self, density, pressure):
        if density <= 0 or pressure < 0:
            raise ValueError(
                "Invalid density or pressure."
            )

        return math.sqrt(
            self.gamma * pressure / density
        )


# ============================================================
# RELATIVISTIC EQUATION OF STATE
# ============================================================

class RelativisticEOS:

    def __init__(self, gamma=5.0 / 3.0):
        self.gamma = gamma

    def specific_enthalpy(
        self,
        density,
        pressure,
        internal_energy
    ):
        if density <= 0:
            raise ValueError(
                "Density must be positive."
            )

        return (
            C ** 2
            + internal_energy
            + pressure / density
        )

    def relativistic_sound_speed(
        self,
        density,
        pressure,
        internal_energy
    ):
        h = self.specific_enthalpy(
            density,
            pressure,
            internal_energy
        )

        cs2 = (
            self.gamma
            * pressure
            / (density * h)
            * C ** 2
        )

        return math.sqrt(
            max(0.0, min(cs2, C ** 2))
        )


# ============================================================
# NEWTONIAN HYDRODYNAMICS GRID
# ============================================================

class HydroGrid1D:

    def __init__(
        self,
        cells=256,
        length=1.0
    ):

        if cells < 2:
            raise ValueError(
                "At least two cells are required."
            )

        self.cells = cells
        self.length = length
        self.dx = length / cells

        self.density = np.ones(cells)
        self.velocity = np.zeros(cells)
        self.pressure = np.ones(cells)

    def total_mass(self):
        return np.sum(
            self.density
        ) * self.dx

    def total_momentum(self):
        return np.sum(
            self.density
            * self.velocity
        ) * self.dx

    def total_energy(self, gamma=5.0 / 3.0):

        internal = (
            self.pressure
            / (gamma - 1.0)
        )

        kinetic = (
            0.5
            * self.density
            * self.velocity ** 2
        )

        return np.sum(
            internal + kinetic
        ) * self.dx


# ============================================================
# SHOCK-TUBE INITIALIZATION
# ============================================================

class ShockTube:

    def __init__(self, grid):
        self.grid = grid

    def sod(self):

        midpoint = self.grid.cells // 2

        self.grid.density[:midpoint] = 1.0
        self.grid.pressure[:midpoint] = 1.0
        self.grid.velocity[:midpoint] = 0.0

        self.grid.density[midpoint:] = 0.125
        self.grid.pressure[midpoint:] = 0.1
        self.grid.velocity[midpoint:] = 0.0

    def blast_wave(
        self,
        density=1.0,
        low_pressure=0.01,
        high_pressure=100.0
    ):

        midpoint = self.grid.cells // 2

        self.grid.density[:] = density
        self.grid.velocity[:] = 0.0
        self.grid.pressure[:] = low_pressure

        self.grid.pressure[
            midpoint - 2:
            midpoint + 2
        ] = high_pressure


# ============================================================
# FINITE-VOLUME HYDRO SOLVER
# ============================================================

class HydroSolver1D:

    def __init__(
        self,
        grid,
        eos=None
    ):

        self.grid = grid

        self.eos = eos or EquationOfState()

    def conservative_variables(self):

        rho = self.grid.density
        v = self.grid.velocity
        p = self.grid.pressure
        gamma = self.eos.gamma

        energy = (
            p / (gamma - 1.0)
            + 0.5 * rho * v ** 2
        )

        U = np.zeros(
            (3, self.grid.cells)
        )

        U[0] = rho
        U[1] = rho * v
        U[2] = energy

        return U

    def flux(self, U):

        rho = np.maximum(
            U[0],
            1e-12
        )

        momentum = U[1]

        velocity = (
            momentum / rho
        )

        energy = U[2]

        gamma = self.eos.gamma

        pressure = (
            gamma - 1.0
        ) * (
            energy
            - 0.5
            * rho
            * velocity ** 2
        )

        pressure = np.maximum(
            pressure,
            1e-12
        )

        F = np.zeros_like(U)

        F[0] = momentum

        F[1] = (
            momentum * velocity
            + pressure
        )

        F[2] = (
            (energy + pressure)
            * velocity
        )

        return F

    def max_wave_speed(self):

        rho = np.maximum(
            self.grid.density,
            1e-12
        )

        pressure = np.maximum(
            self.grid.pressure,
            1e-12
        )

        sound = np.sqrt(
            self.eos.gamma
            * pressure
            / rho
        )

        return float(
            np.max(
                np.abs(
                    self.grid.velocity
                ) + sound
            )
        )

    def timestep(self, courant=0.4):

        speed = self.max_wave_speed()

        if speed <= 0:
            return 1e-6

        return (
            courant
            * self.grid.dx
            / speed
        )

    def step(self, dt):

        U = self.conservative_variables()

        F = self.flux(U)

        # Local Lax-Friedrichs / Rusanov flux
        alpha = self.max_wave_speed()

        flux_interface = 0.5 * (
            F[:, :-1]
            + F[:, 1:]
        ) - 0.5 * alpha * (
            U[:, 1:]
            - U[:, :-1]
        )

        U_new = U.copy()

        U_new[:, 1:-1] -= (
            dt / self.grid.dx
        ) * (
            flux_interface[:, 1:]
            - flux_interface[:, :-1]
        )

        rho = np.maximum(
            U_new[0],
            1e-12
        )

        velocity = (
            U_new[1] / rho
        )

        kinetic = (
            0.5
            * rho
            * velocity ** 2
        )

        pressure = (
            self.eos.gamma - 1.0
        ) * (
            U_new[2] - kinetic
        )

        self.grid.density = rho
        self.grid.velocity = velocity

        self.grid.pressure = np.maximum(
            pressure,
            1e-12
        )

        return self.grid


# ============================================================
# NEWTONIAN STELLAR STRUCTURE
# ============================================================

class StellarStructureEngine:

    def __init__(self):

        self.G = G

    def hydrostatic_pressure_gradient(
        self,
        mass,
        radius,
        density
    ):

        if radius <= 0:
            raise ValueError(
                "Radius must be positive."
            )

        return (
            -self.G
            * mass
            * density
            / radius ** 2
        )

    def gravitational_acceleration(
        self,
        mass,
        radius
    ):

        return (
            self.G
            * mass
            / radius ** 2
        )

    def escape_velocity(
        self,
        mass,
        radius
    ):

        return math.sqrt(
            2
            * self.G
            * mass
            / radius
        )


# ============================================================
# TOV EQUATION ENGINE
# ============================================================

class TOVEngine:

    """
    Tolman-Oppenheimer-Volkoff equation.

    This provides the relativistic hydrostatic-equilibrium
    equations for a spherical compact star.

    Geometrized intermediate quantities are used internally.
    """

    def __init__(self, eos):

        self.eos = eos

    def derivatives(
        self,
        radius,
        mass,
        pressure,
        energy_density
    ):

        if radius <= 0:
            raise ValueError(
                "Radius must be positive."
            )

        compact = (
            2
            * G
            * mass
            / (radius * C ** 2)
        )

        denominator = (
            1.0 - compact
        )

        if denominator <= 0:
            raise ValueError(
                "Radius reached relativistic compactness limit."
            )

        dmass_dr = (
            4.0
            * math.pi
            * radius ** 2
            * energy_density
            / C ** 2
        )

        numerator = (
            G
            * (
                energy_density
                + pressure
            )
            * (
                mass
                + 4.0
                * math.pi
                * radius ** 3
                * pressure
                / C ** 2
            )
        )

        dpressure_dr = (
            -numerator
            / (
                radius ** 2
                * C ** 2
                * denominator
            )
        )

        return dmass_dr, dpressure_dr

    def integrate_star(
        self,
        central_density,
        central_pressure,
        dr=100.0,
        max_steps=100000
    ):

        radius = dr

        mass = (
            4.0
            / 3.0
            * math.pi
            * radius ** 3
            * central_density
        )

        pressure = central_pressure

        radii = []
        masses = []
        pressures = []
        densities = []

        for _ in range(max_steps):

            if pressure <= 0:
                break

            energy_density = (
                central_density
                * C ** 2
            )

            dm, dp = self.derivatives(
                radius,
                mass,
                pressure,
                energy_density
            )

            mass += dm * dr
            pressure += dp * dr

            if pressure < 0:
                pressure = 0.0

            radii.append(radius)
            masses.append(mass)
            pressures.append(pressure)
            densities.append(
                central_density
            )

            radius += dr

            if (
                2 * G * mass
                / (radius * C ** 2)
                >= 0.95
            ):
                break

        return {
            "radius_m": np.asarray(radii),
            "mass_kg": np.asarray(masses),
            "pressure_pa": np.asarray(pressures),
            "density_kg_m3": np.asarray(densities)
        }


# ============================================================
# NEUTRON STAR ENGINE
# ============================================================

class NeutronStarEngine:

    def __init__(self):

        self.eos = RelativisticEOS()
        self.tov = TOVEngine(
            self.eos
        )

    def compactness(
        self,
        mass,
        radius
    ):

        return (
            2 * G * mass
            / (radius * C ** 2)
        )

    def schwarzschild_radius(
        self,
        mass
    ):

        return (
            2 * G * mass
            / C ** 2
        )

    def gravitational_redshift(
        self,
        mass,
        radius
    ):

        compactness = self.compactness(
            mass,
            radius
        )

        if compactness >= 1:
            raise ValueError(
                "Object is at or inside its Schwarzschild radius."
            )

        return (
            1
            / math.sqrt(
                1 - compactness
            )
            - 1
        )

    def surface_gravity(
        self,
        mass,
        radius
    ):

        compactness = self.compactness(
            mass,
            radius
        )

        if compactness >= 1:
            raise ValueError(
                "Invalid stellar radius."
            )

        return (
            G
            * mass
            / radius ** 2
            / math.sqrt(
                1 - compactness
            )
        )

    def report(
        self,
        mass,
        radius
    ):

        return {
            "mass_kg": mass,
            "mass_solar": mass / M_SUN,
            "radius_m": radius,
            "radius_km": radius / 1000.0,
            "compactness":
                self.compactness(
                    mass,
                    radius
                ),
            "schwarzschild_radius_m":
                self.schwarzschild_radius(
                    mass
                ),
            "surface_gravity":
                self.surface_gravity(
                    mass,
                    radius
                ),
            "surface_redshift":
                self.gravitational_redshift(
                    mass,
                    radius
                )
        }


# ============================================================
# RELATIVISTIC FLUID VALIDATOR
# ============================================================

class RelHydroValidator:

    def validate_state(
        self,
        density,
        pressure,
        velocity
    ):

        density = np.asarray(density)
        pressure = np.asarray(pressure)
        velocity = np.asarray(velocity)

        return {
            "density_finite":
                bool(np.all(np.isfinite(density))),
            "pressure_finite":
                bool(np.all(np.isfinite(pressure))),
            "velocity_finite":
                bool(np.all(np.isfinite(velocity))),
            "density_positive":
                bool(np.all(density > 0)),
            "pressure_nonnegative":
                bool(np.all(pressure >= 0)),
            "velocity_sub_luminal":
                bool(np.all(
                    np.abs(velocity) < C
                ))
        }


# ============================================================
# MAIN SM6 ENGINE
# ============================================================

class RelativisticHydrodynamicsEngine:

    def __init__(self):

        self.config = RelHydroConfig()

        self.eos = EquationOfState(
            self.config.gamma
        )

        self.relativistic_eos = RelativisticEOS(
            self.config.gamma
        )

        self.stellar_structure = (
            StellarStructureEngine()
        )

        self.tov = TOVEngine(
            self.relativistic_eos
        )

        self.neutron_star = (
            NeutronStarEngine()
        )

        self.validator = (
            RelHydroValidator()
        )

    def create_shock_tube(
        self,
        cells=512
    ):

        grid = HydroGrid1D(
            cells=cells
        )

        ShockTube(grid).sod()

        return grid

    def simulate_shock(
        self,
        cells=512,
        steps=100
    ):

        grid = self.create_shock_tube(
            cells
        )

        solver = HydroSolver1D(
            grid,
            self.eos
        )

        history = []

        for _ in range(steps):

            dt = solver.timestep(
                self.config.courant_factor
            )

            solver.step(dt)

            history.append({
                "density":
                    grid.density.copy(),
                "velocity":
                    grid.velocity.copy(),
                "pressure":
                    grid.pressure.copy()
            })

        return history


# ============================================================
# GLOBAL SM6 ENGINE
# ============================================================

ANJAY_RELHYDRO = (
    RelativisticHydrodynamicsEngine()
)


# ============================================================
# SELF TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("ANJAY SM6")
    print("RELATIVISTIC HYDRODYNAMICS + NEUTRON STAR ENGINE")
    print("=" * 65)

    engine = ANJAY_RELHYDRO

    # ----------------------------------------
    # EOS TEST
    # ----------------------------------------

    density = 1e18
    pressure = 1e34
    internal_energy = 1e16

    sound_speed = (
        engine.relativistic_eos
        .relativistic_sound_speed(
            density,
            pressure,
            internal_energy
        )
    )

    print("\nRelativistic sound speed:")
    print(sound_speed)

    print(
        "Fraction of c:",
        sound_speed / C
    )

    # ----------------------------------------
    # NEUTRON STAR TEST
    # ----------------------------------------

    mass = 1.4 * M_SUN
    radius = 12_000.0

    report = (
        engine.neutron_star.report(
            mass,
            radius
        )
    )

    print("\nNeutron-star report:")

    for key, value in report.items():
        print(
            f"{key}: {value}"
        )

    # ----------------------------------------
    # SHOCK TUBE TEST
    # ----------------------------------------

    history = (
        engine.simulate_shock(
            cells=128,
            steps=20
        )
    )

    print("\nHydrodynamic simulation:")
    print(
        "Snapshots:",
        len(history)
    )

    print(
        "Final maximum density:",
        np.max(
            history[-1]["density"]
        )
    )

    # ----------------------------------------
    # VALIDATION
    # ----------------------------------------

    validation = (
        engine.validator.validate_state(
            history[-1]["density"],
            history[-1]["pressure"],
            history[-1]["velocity"]
        )
    )

    print("\nValidation:")
    print(validation)

    print("\nSM6 SELF TEST COMPLETE")
