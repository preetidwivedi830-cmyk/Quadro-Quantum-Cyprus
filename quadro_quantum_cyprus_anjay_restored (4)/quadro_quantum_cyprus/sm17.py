"""
terminate
"""
# ============================================================
# ANJAY AI — SM17
# EXTREME ASTROPHYSICAL N-BODY + GRAVITY ENGINE
# ============================================================

from __future__ import annotations

import math
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


G = 6.67430e-11


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM17Config:
    G: float = G
    softening: float = 1e-3
    dtype: type = np.float64
    integrator: str = "velocity_verlet"


# ============================================================
# BODY SYSTEM
# ============================================================

class BodySystem:

    def __init__(self, config=None):
        self.config = config or SM17Config()

        self.mass = np.empty(0, dtype=self.config.dtype)
        self.position = np.empty((0, 3), dtype=self.config.dtype)
        self.velocity = np.empty((0, 3), dtype=self.config.dtype)
        self.name = []

    def add_body(
        self,
        name,
        mass,
        position,
        velocity
    ):
        position = np.asarray(
            position,
            dtype=self.config.dtype
        )

        velocity = np.asarray(
            velocity,
            dtype=self.config.dtype
        )

        if position.shape != (3,):
            raise ValueError("Position must contain 3 values.")

        if velocity.shape != (3,):
            raise ValueError("Velocity must contain 3 values.")

        if mass <= 0:
            raise ValueError("Mass must be positive.")

        self.mass = np.append(
            self.mass,
            mass
        )

        self.position = np.vstack([
            self.position,
            position
        ])

        self.velocity = np.vstack([
            self.velocity,
            velocity
        ])

        self.name.append(str(name))

    @property
    def count(self):
        return len(self.mass)


# ============================================================
# GRAVITY SOLVER
# ============================================================

class GravitySolver:

    def __init__(self, config=None):
        self.config = config or SM17Config()

    def acceleration(
        self,
        position,
        mass
    ):
        n = len(mass)

        acceleration = np.zeros_like(
            position,
            dtype=self.config.dtype
        )

        for i in range(n):

            delta = position - position[i]

            distance_squared = np.sum(
                delta * delta,
                axis=1
            )

            distance_squared[i] = np.inf

            softened = (
                distance_squared
                + self.config.softening**2
            )

            inv_distance_cubed = (
                1.0 /
                (
                    softened *
                    np.sqrt(softened)
                )
            )

            acceleration[i] = (
                self.config.G *
                np.sum(
                    delta *
                    (
                        mass *
                        inv_distance_cubed
                    )[:, None],
                    axis=0
                )
            )

        return acceleration

    def potential_energy(
        self,
        position,
        mass
    ):
        energy = 0.0
        n = len(mass)

        for i in range(n):
            for j in range(i + 1, n):

                r = np.linalg.norm(
                    position[j] - position[i]
                )

                r = math.sqrt(
                    r * r +
                    self.config.softening**2
                )

                energy -= (
                    self.config.G *
                    mass[i] *
                    mass[j] /
                    r
                )

        return energy

    def kinetic_energy(
        self,
        velocity,
        mass
    ):
        return float(
            0.5 *
            np.sum(
                mass *
                np.sum(
                    velocity**2,
                    axis=1
                )
            )
        )

    def total_energy(
        self,
        position,
        velocity,
        mass
    ):
        return (
            self.kinetic_energy(
                velocity,
                mass
            )
            +
            self.potential_energy(
                position,
                mass
            )
        )


# ============================================================
# VELOCITY VERLET
# ============================================================

class VelocityVerlet:

    def __init__(
        self,
        gravity: GravitySolver
    ):
        self.gravity = gravity

    def step(
        self,
        position,
        velocity,
        mass,
        dt
    ):
        acceleration = self.gravity.acceleration(
            position,
            mass
        )

        new_position = (
            position
            + velocity * dt
            + 0.5 * acceleration * dt**2
        )

        new_acceleration = (
            self.gravity.acceleration(
                new_position,
                mass
            )
        )

        new_velocity = (
            velocity
            + 0.5 *
            (
                acceleration
                + new_acceleration
            ) *
            dt
        )

        return (
            new_position,
            new_velocity,
            new_acceleration
        )


# ============================================================
# COLLISION DETECTOR
# ============================================================

class CollisionDetector:

    @staticmethod
    def detect(
        position,
        radii
    ):
        collisions = []

        n = len(position)

        for i in range(n):
            for j in range(i + 1, n):

                distance = np.linalg.norm(
                    position[j] -
                    position[i]
                )

                if distance <= (
                    radii[i] +
                    radii[j]
                ):
                    collisions.append(
                        (i, j, float(distance))
                    )

        return collisions


# ============================================================
# ORBITAL MECHANICS
# ============================================================

class OrbitalMechanics:

    @staticmethod
    def center_of_mass(
        position,
        mass
    ):
        total_mass = np.sum(mass)

        return (
            np.sum(
                position *
                mass[:, None],
                axis=0
            )
            / total_mass
        )

    @staticmethod
    def center_of_mass_velocity(
        velocity,
        mass
    ):
        total_mass = np.sum(mass)

        return (
            np.sum(
                velocity *
                mass[:, None],
                axis=0
            )
            / total_mass
        )

    @staticmethod
    def angular_momentum(
        position,
        velocity,
        mass
    ):
        return np.sum(
            np.cross(
                position,
                velocity
            ) *
            mass[:, None],
            axis=0
        )

    @staticmethod
    def eccentricity(
        position,
        velocity,
        central_mass,
        G_value=G
    ):
        r = np.linalg.norm(position)
        v = np.linalg.norm(velocity)

        angular_momentum = np.cross(
            position,
            velocity
        )

        specific_energy = (
            0.5 * v**2
            - G_value *
            central_mass /
            r
        )

        e_vector = (
            np.cross(
                velocity,
                angular_momentum
            )
            / (
                G_value *
                central_mass
            )
            - position / r
        )

        return float(
            np.linalg.norm(e_vector)
        )

    @staticmethod
    def escape_velocity(
        distance,
        mass,
        G_value=G
    ):
        return math.sqrt(
            2.0 *
            G_value *
            mass /
            distance
        )


# ============================================================
# RELATIVISTIC CORRECTIONS
# ============================================================

class Relativity:

    @staticmethod
    def schwarzschild_radius(
        mass
    ):
        c = 299792458.0

        return (
            2.0 *
            G *
            mass /
            c**2
        )

    @staticmethod
    def gravitational_time_factor(
        mass,
        radius
    ):
        c = 299792458.0

        value = (
            1.0 -
            (
                2.0 *
                G *
                mass /
                (
                    radius *
                    c**2
                )
            )
        )

        if value <= 0:
            return 0.0

        return math.sqrt(value)

    @staticmethod
    def escape_velocity_relativity(
        mass,
        radius
    ):
        c = 299792458.0

        rs = (
            2.0 *
            G *
            mass /
            c**2
        )

        if radius <= rs:
            return c

        return c * math.sqrt(
            rs / radius
        )


# ============================================================
# SIMULATION ENGINE
# ============================================================

class NBodySimulation:

    def __init__(
        self,
        system: BodySystem,
        config=None
    ):
        self.system = system
        self.config = config or SM17Config()

        self.gravity = GravitySolver(
            self.config
        )

        self.integrator = VelocityVerlet(
            self.gravity
        )

    def run(
        self,
        steps,
        dt,
        save_every=1,
        checkpoint=None
    ):
        position = self.system.position.copy()
        velocity = self.system.velocity.copy()
        mass = self.system.mass.copy()

        history_position = []
        history_velocity = []
        history_energy = []

        start = time.perf_counter()

        for step in range(steps + 1):

            if step % save_every == 0:

                history_position.append(
                    position.copy()
                )

                history_velocity.append(
                    velocity.copy()
                )

                history_energy.append(
                    self.gravity.total_energy(
                        position,
                        velocity,
                        mass
                    )
                )

            if checkpoint and step % checkpoint == 0:
                self.save_checkpoint(
                    "sm17_checkpoint.npz",
                    position,
                    velocity,
                    step
                )

            if step == steps:
                break

            (
                position,
                velocity,
                _
            ) = self.integrator.step(
                position,
                velocity,
                mass,
                dt
            )

        elapsed = (
            time.perf_counter()
            - start
        )

        return {
            "position": position,
            "velocity": velocity,
            "position_history":
                np.asarray(history_position),
            "velocity_history":
                np.asarray(history_velocity),
            "energy_history":
                np.asarray(history_energy),
            "elapsed_seconds":
                elapsed,
            "steps":
                steps
        }

    @staticmethod
    def save_checkpoint(
        path,
        position,
        velocity,
        step
    ):
        np.savez_compressed(
            path,
            position=position,
            velocity=velocity,
            step=step
        )

    @staticmethod
    def load_checkpoint(path):
        data = np.load(path)

        return {
            "position":
                data["position"],
            "velocity":
                data["velocity"],
            "step":
                int(data["step"])
        }


# ============================================================
# SCIENTIFIC ANALYSIS
# ============================================================

class SM17Analysis:

    @staticmethod
    def energy_error(
        energy_initial,
        energy_final
    ):
        denominator = max(
            abs(energy_initial),
            1e-300
        )

        return abs(
            energy_final -
            energy_initial
        ) / denominator

    @staticmethod
    def momentum(
        velocity,
        mass
    ):
        return np.sum(
            velocity *
            mass[:, None],
            axis=0
        )

    @staticmethod
    def momentum_error(
        initial_velocity,
        final_velocity,
        mass
    ):
        p0 = SM17Analysis.momentum(
            initial_velocity,
            mass
        )

        p1 = SM17Analysis.momentum(
            final_velocity,
            mass
        )

        return float(
            np.linalg.norm(p1 - p0)
        )

    @staticmethod
    def finite_check(*arrays):
        return all(
            np.all(np.isfinite(x))
            for x in arrays
        )


# ============================================================
# EXTREME ENGINE
# ============================================================

class SM17ExtremeAstroEngine:

    def __init__(self):
        self.config = SM17Config()
        self.system = BodySystem(
            self.config
        )

        self.simulation = NBodySimulation(
            self.system,
            self.config
        )

    def add_body(
        self,
        name,
        mass,
        position,
        velocity
    ):
        self.system.add_body(
            name,
            mass,
            position,
            velocity
        )

    def simulate(
        self,
        steps,
        dt,
        save_every=1
    ):
        return self.simulation.run(
            steps,
            dt,
            save_every
        )

    def analyze(self, result):

        position = result["position"]
        velocity = result["velocity"]

        energy_history = result[
            "energy_history"
        ]

        return {
            "body_count":
                self.system.count,

            "center_of_mass":
                OrbitalMechanics.center_of_mass(
                    position,
                    self.system.mass
                ),

            "center_of_mass_velocity":
                OrbitalMechanics.center_of_mass_velocity(
                    velocity,
                    self.system.mass
                ),

            "angular_momentum":
                OrbitalMechanics.angular_momentum(
                    position,
                    velocity,
                    self.system.mass
                ),

            "energy_initial":
                float(energy_history[0]),

            "energy_final":
                float(energy_history[-1]),

            "relative_energy_error":
                SM17Analysis.energy_error(
                    energy_history[0],
                    energy_history[-1]
                ),

            "finite":
                SM17Analysis.finite_check(
                    position,
                    velocity
                )
        }


# ============================================================
# SELF TEST
# ============================================================

def sm17_self_test():

    engine = SM17ExtremeAstroEngine()

    solar_mass = 1.98847e30
    earth_mass = 5.9722e24

    astronomical_unit = (
        1.495978707e11
    )

    earth_velocity = (
        29780.0
    )

    engine.add_body(
        "Sun",
        solar_mass,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0]
    )

    engine.add_body(
        "Earth",
        earth_mass,
        [astronomical_unit, 0.0, 0.0],
        [0.0, earth_velocity, 0.0]
    )

    result = engine.simulate(
        steps=1000,
        dt=864.0,
        save_every=100
    )

    analysis = engine.analyze(
        result
    )

    return {
        "engine":
            "ANJAY SM17 EXTREME ASTROPHYSICAL ENGINE",
        "analysis":
            {
                key:
                (
                    value.tolist()
                    if isinstance(
                        value,
                        np.ndarray
                    )
                    else value
                )
                for key, value
                in analysis.items()
            }
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    result = sm17_self_test()

    print(
        json.dumps(
            result,
            indent=2
        )
    )
