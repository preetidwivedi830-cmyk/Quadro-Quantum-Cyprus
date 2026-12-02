"""
aloo
"""
"""
ANJAY EXTREME COMPUTE ENGINE
MODULE 3 — ASTROPHYSICS + N-BODY SIMULATION ENGINE

Scientific numerical simulation module.

Dependencies:
    numpy
    matplotlib

Optional:
    scipy

This module performs numerical calculations.
It does NOT generate physically plausible-looking results without
actually calculating the underlying system.
"""


from dataclasses import dataclass, field
from typing import Optional
import math
import csv
import json

import numpy as np

try:
    from scipy.integrate import solve_ivp
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ============================================================
# CONSTANTS
# ============================================================

G = 6.67430e-11
C = 299_792_458.0
AU = 1.495978707e11
SOLAR_MASS = 1.98847e30
SOLAR_RADIUS = 6.957e8
EARTH_MASS = 5.9722e24
EARTH_RADIUS = 6.371e6


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class AstrophysicsConfig:

    G: float = G

    softening: float = 0.0

    timestep: float = 60.0

    max_timestep: float = 3600.0

    min_timestep: float = 1e-6

    collision_detection: bool = True

    merge_collisions: bool = True

    relativistic_correction: bool = False

    record_history: bool = True

    history_interval: int = 1

    dtype: object = np.float64

    deterministic: bool = True


# ============================================================
# CELESTIAL BODY
# ============================================================

@dataclass
class CelestialBody:

    name: str

    mass: float

    position: np.ndarray

    velocity: np.ndarray

    radius: float = 0.0

    fixed: bool = False

    metadata: dict = field(default_factory=dict)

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
                f"{self.name}: position must contain 3 values"
            )

        if self.velocity.shape != (3,):
            raise ValueError(
                f"{self.name}: velocity must contain 3 values"
            )

        if self.mass <= 0:
            raise ValueError(
                f"{self.name}: mass must be positive"
            )

        if self.radius < 0:
            raise ValueError(
                f"{self.name}: radius cannot be negative"
            )


# ============================================================
# N-BODY SYSTEM
# ============================================================

class NBodySystem:

    def __init__(
        self,
        bodies: Optional[list[CelestialBody]] = None,
        config: Optional[AstrophysicsConfig] = None
    ):

        self.config = config or AstrophysicsConfig()

        self.bodies: list[CelestialBody] = []

        self.time = 0.0

        self.step_count = 0

        self.history = []

        if bodies:
            for body in bodies:
                self.add_body(body)

    # --------------------------------------------------------
    # BODY MANAGEMENT
    # --------------------------------------------------------

    def add_body(self, body: CelestialBody):

        self.bodies.append(body)

    def remove_body(self, index: int):

        del self.bodies[index]

    def clear(self):

        self.bodies.clear()

        self.time = 0.0

        self.step_count = 0

        self.history.clear()

    @property
    def count(self):

        return len(self.bodies)

    # --------------------------------------------------------
    # ARRAY CONVERSION
    # --------------------------------------------------------

    def arrays(self):

        if not self.bodies:

            return (
                np.empty((0, 3)),
                np.empty((0, 3)),
                np.empty((0,))
            )

        positions = np.asarray(
            [b.position for b in self.bodies],
            dtype=self.config.dtype
        )

        velocities = np.asarray(
            [b.velocity for b in self.bodies],
            dtype=self.config.dtype
        )

        masses = np.asarray(
            [b.mass for b in self.bodies],
            dtype=self.config.dtype
        )

        return positions, velocities, masses

    # --------------------------------------------------------
    # GRAVITY
    # --------------------------------------------------------

    def calculate_accelerations(self):

        positions, _, masses = self.arrays()

        n = len(masses)

        acceleration = np.zeros(
            (n, 3),
            dtype=self.config.dtype
        )

        if n <= 1:
            return acceleration

        for i in range(n):

            if self.bodies[i].fixed:
                continue

            displacement = positions - positions[i]

            distance_squared = np.sum(
                displacement * displacement,
                axis=1
            )

            if self.config.softening > 0:

                distance_squared += (
                    self.config.softening ** 2
                )

            distance_squared[i] = np.inf

            distance = np.sqrt(distance_squared)

            factor = (
                self.config.G
                * masses
                / (distance_squared * distance)
            )

            factor[i] = 0.0

            acceleration[i] = np.sum(
                displacement * factor[:, None],
                axis=0
            )

        return acceleration

    # --------------------------------------------------------
    # RELATIVISTIC CORRECTION
    # --------------------------------------------------------

    def schwarzschild_radius(self, mass):

        return (
            2.0
            * self.config.G
            * mass
            / (C ** 2)
        )

    def add_gravitational_time_correction(
        self,
        acceleration,
        positions,
        velocities,
        masses
    ):

        """
        Optional simplified post-Newtonian correction.

        This is NOT a full general-relativity solver.
        """

        if not self.config.relativistic_correction:
            return acceleration

        corrected = acceleration.copy()

        for i in range(len(masses)):

            r = np.linalg.norm(positions[i])

            if r <= 0:
                continue

            v = np.linalg.norm(velocities[i])

            correction = (
                1.0
                + 3.0 * (v ** 2) / (C ** 2)
            )

            corrected[i] *= correction

        return corrected

    # --------------------------------------------------------
    # VELOCITY VERLET INTEGRATOR
    # --------------------------------------------------------

    def step(self, dt: Optional[float] = None):

        if self.count == 0:
            return

        if dt is None:
            dt = self.config.timestep

        positions, velocities, masses = self.arrays()

        acceleration = self.calculate_accelerations()

        acceleration = self.add_gravitational_time_correction(
            acceleration,
            positions,
            velocities,
            masses
        )

        # First half velocity update
        velocities_half = (
            velocities
            + 0.5 * acceleration * dt
        )

        # Position update
        new_positions = (
            positions
            + velocities_half * dt
        )

        # Temporarily update positions
        for i, body in enumerate(self.bodies):

            if not body.fixed:
                body.position = new_positions[i]

        new_acceleration = (
            self.calculate_accelerations()
        )

        # Second half velocity update
        new_velocities = (
            velocities_half
            + 0.5 * new_acceleration * dt
        )

        for i, body in enumerate(self.bodies):

            if not body.fixed:
                body.velocity = new_velocities[i]

        self.time += dt

        self.step_count += 1

        if self.config.record_history:

            if (
                self.step_count
                % self.config.history_interval
                == 0
            ):
                self.record_snapshot()

        if self.config.collision_detection:

            self.detect_collisions()

    # --------------------------------------------------------
    # COLLISION DETECTION
    # --------------------------------------------------------

    def detect_collisions(self):

        if len(self.bodies) < 2:
            return

        collisions = []

        for i in range(len(self.bodies)):

            for j in range(i + 1, len(self.bodies)):

                a = self.bodies[i]
                b = self.bodies[j]

                distance = np.linalg.norm(
                    a.position - b.position
                )

                collision_distance = (
                    a.radius + b.radius
                )

                if (
                    collision_distance > 0
                    and distance <= collision_distance
                ):
                    collisions.append((i, j))

        if not collisions:
            return

        if self.config.merge_collisions:

            self.merge_collisions(collisions)

    # --------------------------------------------------------
    # COLLISION MERGER
    # --------------------------------------------------------

    def merge_collisions(self, collisions):

        removed = set()

        for i, j in collisions:

            if i in removed or j in removed:
                continue

            if i >= len(self.bodies):
                continue

            if j >= len(self.bodies):
                continue

            a = self.bodies[i]
            b = self.bodies[j]

            total_mass = a.mass + b.mass

            position = (
                a.mass * a.position
                + b.mass * b.position
            ) / total_mass

            momentum = (
                a.mass * a.velocity
                + b.mass * b.velocity
            )

            velocity = momentum / total_mass

            volume_a = (
                4.0 / 3.0
                * math.pi
                * a.radius ** 3
            )

            volume_b = (
                4.0 / 3.0
                * math.pi
                * b.radius ** 3
            )

            combined_volume = volume_a + volume_b

            if combined_volume > 0:

                radius = (
                    3.0
                    * combined_volume
                    / (4.0 * math.pi)
                ) ** (1.0 / 3.0)

            else:
                radius = 0.0

            merged = CelestialBody(
                name=f"{a.name}+{b.name}",
                mass=total_mass,
                position=position,
                velocity=velocity,
                radius=radius,
                fixed=a.fixed and b.fixed,
                metadata={
                    "merged_from": [
                        a.name,
                        b.name
                    ]
                }
            )

            self.bodies[i] = merged

            removed.add(j)

        for index in sorted(
            removed,
            reverse=True
        ):
            del self.bodies[index]

    # --------------------------------------------------------
    # ENERGY
    # --------------------------------------------------------

    def kinetic_energy(self):

        total = 0.0

        for body in self.bodies:

            speed_squared = np.dot(
                body.velocity,
                body.velocity
            )

            total += (
                0.5
                * body.mass
                * speed_squared
            )

        return total

    def potential_energy(self):

        total = 0.0

        for i in range(len(self.bodies)):

            for j in range(i + 1, len(self.bodies)):

                a = self.bodies[i]
                b = self.bodies[j]

                distance = np.linalg.norm(
                    a.position - b.position
                )

                if distance == 0:
                    continue

                total -= (
                    self.config.G
                    * a.mass
                    * b.mass
                    / distance
                )

        return total

    def total_energy(self):

        return (
            self.kinetic_energy()
            + self.potential_energy()
        )

    # --------------------------------------------------------
    # MOMENTUM
    # --------------------------------------------------------

    def total_momentum(self):

        momentum = np.zeros(3)

        for body in self.bodies:

            momentum += (
                body.mass
                * body.velocity
            )

        return momentum

    # --------------------------------------------------------
    # CENTER OF MASS
    # --------------------------------------------------------

    def center_of_mass(self):

        if not self.bodies:
            return np.zeros(3)

        total_mass = sum(
            body.mass
            for body in self.bodies
        )

        center = np.zeros(3)

        for body in self.bodies:

            center += (
                body.mass
                * body.position
            )

        return center / total_mass

    # --------------------------------------------------------
    # SIMULATION
    # --------------------------------------------------------

    def simulate(
        self,
        duration,
        dt: Optional[float] = None
    ):

        if dt is None:
            dt = self.config.timestep

        if dt <= 0:
            raise ValueError(
                "Timestep must be positive."
            )

        steps = int(
            math.ceil(duration / dt)
        )

        for _ in range(steps):

            remaining = (
                duration
                - self.time
            )

            if remaining <= 0:
                break

            current_dt = min(
                dt,
                remaining
            )

            self.step(current_dt)

        return self.history

    # --------------------------------------------------------
    # SNAPSHOT
    # --------------------------------------------------------

    def record_snapshot(self):

        snapshot = {

            "time": self.time,

            "positions": np.asarray(
                [
                    b.position.copy()
                    for b in self.bodies
                ]
            ),

            "velocities": np.asarray(
                [
                    b.velocity.copy()
                    for b in self.bodies
                ]
            ),

            "masses": np.asarray(
                [
                    b.mass
                    for b in self.bodies
                ]
            ),

            "names": [
                b.name
                for b in self.bodies
            ],

            "energy": self.total_energy(),

            "momentum": self.total_momentum()
        }

        self.history.append(snapshot)

    # --------------------------------------------------------
    # SAVE NUMERICAL DATA
    # --------------------------------------------------------

    def save_npz(self, filename):

        if not self.history:
            raise ValueError(
                "No simulation history exists."
            )

        np.savez_compressed(
            filename,
            time=np.asarray([
                h["time"]
                for h in self.history
            ]),
            positions=np.asarray([
                h["positions"]
                for h in self.history
            ]),
            velocities=np.asarray([
                h["velocities"]
                for h in self.history
            ]),
            masses=np.asarray([
                h["masses"]
                for h in self.history
            ]),
            energy=np.asarray([
                h["energy"]
                for h in self.history
            ])
        )

    # --------------------------------------------------------
    # 2D PLOT
    # --------------------------------------------------------

    def plot_trajectories_2d(
        self,
        show=True,
        save_path=None
    ):

        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError(
                "Matplotlib is required."
            )

        if not self.history:
            raise ValueError(
                "No simulation history exists."
            )

        positions = np.asarray([
            h["positions"]
            for h in self.history
        ])

        plt.figure()

        body_count = positions.shape[1]

        for i in range(body_count):

            x = positions[:, i, 0]
            y = positions[:, i, 1]

            plt.plot(x, y)

            if len(x):
                plt.scatter(
                    x[-1],
                    y[-1]
                )

        plt.xlabel("X position")

        plt.ylabel("Y position")

        plt.title(
            "Anjay AI — N-Body Numerical Simulation"
        )

        plt.axis("equal")

        plt.grid(True)

        if save_path:
            plt.savefig(
                save_path,
                dpi=200,
                bbox_inches="tight"
            )

        if show:
            plt.show()

        else:
            plt.close()

    # --------------------------------------------------------
    # 3D PLOT
    # --------------------------------------------------------

    def plot_trajectories_3d(
        self,
        show=True,
        save_path=None
    ):

        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError(
                "Matplotlib is required."
            )

        if not self.history:
            raise ValueError(
                "No simulation history exists."
            )

        positions = np.asarray([
            h["positions"]
            for h in self.history
        ])

        figure = plt.figure()

        axis = figure.add_subplot(
            111,
            projection="3d"
        )

        body_count = positions.shape[1]

        for i in range(body_count):

            x = positions[:, i, 0]
            y = positions[:, i, 1]
            z = positions[:, i, 2]

            axis.plot(
                x,
                y,
                z
            )

            if len(x):

                axis.scatter(
                    x[-1],
                    y[-1],
                    z[-1]
                )

        axis.set_xlabel("X")

        axis.set_ylabel("Y")

        axis.set_zlabel("Z")

        axis.set_title(
            "Anjay AI — 3D N-Body Simulation"
        )

        if save_path:
            plt.savefig(
                save_path,
                dpi=200,
                bbox_inches="tight"
            )

        if show:
            plt.show()

        else:
            plt.close()

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    def report(self):

        return {

            "bodies": self.count,

            "simulation_time": self.time,

            "steps": self.step_count,

            "total_energy": self.total_energy(),

            "kinetic_energy": self.kinetic_energy(),

            "potential_energy": self.potential_energy(),

            "total_momentum": self.total_momentum().tolist(),

            "center_of_mass":
                self.center_of_mass().tolist()

        }


# ============================================================
# ORBITAL MECHANICS
# ============================================================

class OrbitalMechanics:

    @staticmethod
    def circular_velocity(
        central_mass,
        radius
    ):

        if radius <= 0:
            raise ValueError(
                "Orbital radius must be positive."
            )

        return math.sqrt(
            G * central_mass / radius
        )

    @staticmethod
    def escape_velocity(
        central_mass,
        radius
    ):

        return math.sqrt(
            2.0
            * G
            * central_mass
            / radius
        )

    @staticmethod
    def orbital_period(
        central_mass,
        radius
    ):

        return (
            2.0
            * math.pi
            * math.sqrt(
                radius ** 3
                / (G * central_mass)
            )
        )

    @staticmethod
    def schwarzschild_radius(mass):

        return (
            2.0
            * G
            * mass
            / C ** 2
        )

    @staticmethod
    def specific_orbital_energy(
        position,
        velocity,
        central_mass
    ):

        r = np.linalg.norm(position)

        v2 = np.dot(
            velocity,
            velocity
        )

        return (
            0.5 * v2
            - G * central_mass / r
        )


# ============================================================
# BARNES-HUT OCTREE
# ============================================================

@dataclass
class BarnesHutNode:

    center: np.ndarray

    half_size: float

    indices: list = field(default_factory=list)

    children: list = field(
        default_factory=lambda: [None] * 8
    )

    total_mass: float = 0.0

    center_of_mass: np.ndarray = field(
        default_factory=lambda: np.zeros(3)
    )

    is_leaf: bool = True


class BarnesHutEngine:

    """
    Barnes-Hut gravitational approximation.

    This reduces the interaction count for sufficiently
    large particle systems.

    theta controls accuracy/performance.

    Smaller theta:
        more accurate
        more computation

    Larger theta:
        faster
        less accurate
    """

    def __init__(
        self,
        theta=0.5,
        max_depth=32
    ):

        self.theta = theta

        self.max_depth = max_depth

    def calculate_accelerations(
        self,
        positions,
        masses,
        G_value=G
    ):

        positions = np.asarray(
            positions,
            dtype=np.float64
        )

        masses = np.asarray(
            masses,
            dtype=np.float64
        )

        n = len(masses)

        acceleration = np.zeros_like(
            positions
        )

        if n == 0:
            return acceleration

        minimum = positions.min(axis=0)
        maximum = positions.max(axis=0)

        center = (
            minimum + maximum
        ) / 2.0

        size = np.max(
            maximum - minimum
        )

        if size <= 0:
            size = 1.0

        size *= 1.01

        root = BarnesHutNode(
            center=center,
            half_size=size / 2.0
        )

        indices = list(range(n))

        self._insert_all(
            root,
            positions,
            masses,
            indices
        )

        for i in range(n):

            acceleration[i] = self._force(
                root,
                i,
                positions,
                masses,
                G_value
            )

        return acceleration

    def _octant(
        self,
        center,
        point
    ):

        index = 0

        if point[0] >= center[0]:
            index |= 1

        if point[1] >= center[1]:
            index |= 2

        if point[2] >= center[2]:
            index |= 4

        return index

    def _child_center(
        self,
        node,
        octant
    ):

        offset = node.half_size / 2.0

        return node.center + np.array([
            offset if octant & 1 else -offset,
            offset if octant & 2 else -offset,
            offset if octant & 4 else -offset
        ])

    def _insert_all(
        self,
        node,
        positions,
        masses,
        indices
    ):

        node.total_mass = np.sum(
            masses[indices]
        )

        node.center_of_mass = (
            np.sum(
                positions[indices]
                * masses[indices, None],
                axis=0
            )
            / node.total_mass
        )

        if len(indices) <= 1:

            node.indices = indices

            return

        node.is_leaf = False

        groups = [[] for _ in range(8)]

        for index in indices:

            octant = self._octant(
                node.center,
                positions[index]
            )

            groups[octant].append(index)

        for octant, group in enumerate(groups):

            if not group:
                continue

            child = BarnesHutNode(
                center=self._child_center(
                    node,
                    octant
                ),
                half_size=node.half_size / 2.0
            )

            node.children[octant] = child

            self._insert_all(
                child,
                positions,
                masses,
                group
            )

    def _force(
        self,
        node,
        target_index,
        positions,
        masses,
        G_value
    ):

        if node.total_mass == 0:
            return np.zeros(3)

        target = positions[target_index]

        displacement = (
            node.center_of_mass
            - target
        )

        distance = np.linalg.norm(
            displacement
        )

        if distance == 0:

            if node.is_leaf:

                return np.zeros(3)

            result = np.zeros(3)

            for child in node.children:

                if child is not None:

                    result += self._force(
                        child,
                        target_index,
                        positions,
                        masses,
                        G_value
                    )

            return result

        size = (
            node.half_size * 2.0
        )

        if node.is_leaf:

            result = np.zeros(3)

            for index in node.indices:

                if index == target_index:
                    continue

                d = (
                    positions[index]
                    - target
                )

                r2 = np.dot(d, d)

                if r2 == 0:
                    continue

                r = math.sqrt(r2)

                result += (
                    G_value
                    * masses[index]
                    * d
                    / (r2 * r)
                )

            return result

        if size / distance < self.theta:

            return (
                G_value
                * node.total_mass
                * displacement
                / distance ** 3
            )

        result = np.zeros(3)

        for child in node.children:

            if child is not None:

                result += self._force(
                    child,
                    target_index,
                    positions,
                    masses,
                    G_value
                )

        return result


# ============================================================
# ASTROPHYSICS FACTORY
# ============================================================

class AstrophysicsFactory:

    @staticmethod
    def sun():

        return CelestialBody(
            name="Sun",
            mass=SOLAR_MASS,
            position=np.zeros(3),
            velocity=np.zeros(3),
            radius=SOLAR_RADIUS
        )

    @staticmethod
    def earth():

        return CelestialBody(
            name="Earth",
            mass=EARTH_MASS,
            position=np.array([
                AU,
                0.0,
                0.0
            ]),
            velocity=np.array([
                0.0,
                OrbitalMechanics.circular_velocity(
                    SOLAR_MASS,
                    AU
                ),
                0.0
            ]),
            radius=EARTH_RADIUS
        )

    @staticmethod
    def earth_sun_system():

        sun = AstrophysicsFactory.sun()

        earth = AstrophysicsFactory.earth()

        return NBodySystem(
            bodies=[
                sun,
                earth
            ]
        )


# ============================================================
# EXTREME ASTROPHYSICS ENGINE
# ============================================================

class ExtremeAstrophysicsEngine:

    def __init__(self):

        self.bh_engine = BarnesHutEngine()

    def create_system(
        self,
        bodies
    ):

        return NBodySystem(
            bodies=bodies
        )

    def simulate(
        self,
        system,
        duration,
        dt=None
    ):

        return system.simulate(
            duration=duration,
            dt=dt
        )

    def calculate_gravity(
        self,
        positions,
        masses
    ):

        positions = np.asarray(
            positions,
            dtype=np.float64
        )

        masses = np.asarray(
            masses,
            dtype=np.float64
        )

        n = len(masses)

        acceleration = np.zeros_like(
            positions
        )

        for i in range(n):

            displacement = (
                positions
                - positions[i]
            )

            distance_squared = np.sum(
                displacement ** 2,
                axis=1
            )

            distance_squared[i] = np.inf

            distance = np.sqrt(
                distance_squared
            )

            factors = (
                G
                * masses
                / (
                    distance_squared
                    * distance
                )
            )

            factors[i] = 0.0

            acceleration[i] = np.sum(
                displacement
                * factors[:, None],
                axis=0
            )

        return acceleration

    def schwarzschild_radius(self, mass):

        return OrbitalMechanics.schwarzschild_radius(
            mass
        )

    def circular_orbit_velocity(
        self,
        central_mass,
        radius
    ):

        return OrbitalMechanics.circular_velocity(
            central_mass,
            radius
        )

    def escape_velocity(
        self,
        central_mass,
        radius
    ):

        return OrbitalMechanics.escape_velocity(
            central_mass,
            radius
        )

    def orbital_period(
        self,
        central_mass,
        radius
    ):

        return OrbitalMechanics.orbital_period(
            central_mass,
            radius
        )


# ============================================================
# GLOBAL ENGINE
# ============================================================

ANJAY_ASTROPHYSICS = (
    ExtremeAstrophysicsEngine()
)


# ============================================================
# SELF TEST
# ============================================================

def run_sm3_self_test():

    print("=" * 60)

    print(
        "ANJAY EXTREME COMPUTE ENGINE"
    )

    print(
        "MODULE 3 — ASTROPHYSICS"
    )

    print("=" * 60)

    print(
        "Sun mass:",
        SOLAR_MASS
    )

    print(
        "Earth mass:",
        EARTH_MASS
    )

    print(
        "Earth orbital velocity:",
        OrbitalMechanics.circular_velocity(
            SOLAR_MASS,
            AU
        ),
        "m/s"
    )

    print(
        "Earth orbital period:",
        OrbitalMechanics.orbital_period(
            SOLAR_MASS,
            AU
        ),
        "seconds"
    )

    system = (
        AstrophysicsFactory
        .earth_sun_system()
    )

    initial_energy = (
        system.total_energy()
    )

    print(
        "Initial energy:",
        initial_energy
    )

    # Short numerical test.
    # One simulated day.
    system.simulate(
        duration=86400.0,
        dt=60.0
    )

    final_energy = (
        system.total_energy()
    )

    print(
        "Final energy:",
        final_energy
    )

    print(
        "Energy difference:",
        final_energy
        - initial_energy
    )

    print(
        "Simulation steps:",
        system.step_count
    )

    print(
        "Bodies:",
        system.count
    )

    print(
        "SM3 SELF TEST COMPLETE"
    )

    print("=" * 60)


if __name__ == "__main__":

    run_sm3_self_test()
