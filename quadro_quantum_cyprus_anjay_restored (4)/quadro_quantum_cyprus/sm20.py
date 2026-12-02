"""
terminate
"""
# ============================================================
# ANJAY AI — SM20
# EXTREME SCIENTIFIC SIMULATION ORCHESTRATOR
# ============================================================

from __future__ import annotations

import json
import time
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Any

import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass
class SM20Config:
    dimensions: int = 3
    dt: float = 0.01
    steps: int = 1000
    checkpoint_interval: int = 100
    output_directory: str = "anjay_sm20_output"
    finite_check: bool = True
    energy_check: bool = True
    energy_tolerance: float = 1e-5
    position_limit: float = 1e30
    velocity_limit: float = 1e30


# ============================================================
# SIMULATION STATE
# ============================================================

@dataclass
class SimulationState:

    step: int
    time_value: float
    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray

    accelerations: np.ndarray | None = None

    metadata: dict = field(
        default_factory=dict
    )

    def copy(self):

        return SimulationState(
            step=self.step,
            time_value=self.time_value,
            positions=self.positions.copy(),
            velocities=self.velocities.copy(),
            masses=self.masses.copy(),
            accelerations=(
                None
                if self.accelerations is None
                else self.accelerations.copy()
            ),
            metadata=dict(self.metadata)
        )


# ============================================================
# N-BODY PHYSICS
# ============================================================

class NBodyPhysics:

    def __init__(
        self,
        gravitational_constant=1.0,
        softening=1e-9
    ):
        self.G = float(
            gravitational_constant
        )

        self.softening = float(
            softening
        )

    def accelerations(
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

        n = len(positions)

        acceleration = np.zeros_like(
            positions
        )

        for i in range(n):

            delta = (
                positions -
                positions[i]
            )

            distance_squared = np.sum(
                delta * delta,
                axis=1
            )

            distance_squared[i] = np.inf

            distance_squared += (
                self.softening ** 2
            )

            inverse_distance_cubed = (
                distance_squared ** -1.5
            )

            acceleration[i] = (
                self.G *
                np.sum(
                    delta *
                    (
                        masses *
                        inverse_distance_cubed
                    )[:, None],
                    axis=0
                )
            )

        return acceleration

    def potential_energy(
        self,
        positions,
        masses
    ):

        energy = 0.0
        n = len(positions)

        for i in range(n):

            for j in range(i + 1, n):

                delta = (
                    positions[j] -
                    positions[i]
                )

                distance = math_sqrt(
                    np.dot(
                        delta,
                        delta
                    ) +
                    self.softening ** 2
                )

                energy -= (
                    self.G *
                    masses[i] *
                    masses[j] /
                    distance
                )

        return float(energy)

    def kinetic_energy(
        self,
        velocities,
        masses
    ):

        velocity_squared = np.sum(
            velocities ** 2,
            axis=1
        )

        return float(
            0.5 *
            np.sum(
                masses *
                velocity_squared
            )
        )

    def total_energy(
        self,
        positions,
        velocities,
        masses
    ):

        return (
            self.kinetic_energy(
                velocities,
                masses
            )
            +
            self.potential_energy(
                positions,
                masses
            )
        )


def math_sqrt(value):
    return float(
        np.sqrt(value)
    )


# ============================================================
# INTEGRATORS
# ============================================================

class VelocityVerlet:

    def __init__(
        self,
        physics: NBodyPhysics,
        dt: float
    ):

        self.physics = physics
        self.dt = float(dt)

    def step(
        self,
        state: SimulationState
    ):

        if state.accelerations is None:

            state.accelerations = (
                self.physics.accelerations(
                    state.positions,
                    state.masses
                )
            )

        state.positions += (
            state.velocities *
            self.dt
            +
            0.5 *
            state.accelerations *
            self.dt ** 2
        )

        new_acceleration = (
            self.physics.accelerations(
                state.positions,
                state.masses
            )
        )

        state.velocities += (
            0.5 *
            (
                state.accelerations +
                new_acceleration
            ) *
            self.dt
        )

        state.accelerations = (
            new_acceleration
        )

        state.step += 1
        state.time_value += self.dt

        return state


class RK4Integrator:

    def __init__(
        self,
        physics: NBodyPhysics,
        dt: float
    ):

        self.physics = physics
        self.dt = float(dt)

    def derivative(
        self,
        positions,
        velocities,
        masses
    ):

        acceleration = (
            self.physics.accelerations(
                positions,
                masses
            )
        )

        return velocities, acceleration

    def step(
        self,
        state
    ):

        p0 = state.positions.copy()
        v0 = state.velocities.copy()

        dt = self.dt
        m = state.masses

        k1p, k1v = self.derivative(
            p0,
            v0,
            m
        )

        k2p, k2v = self.derivative(
            p0 + 0.5 * dt * k1p,
            v0 + 0.5 * dt * k1v,
            m
        )

        k3p, k3v = self.derivative(
            p0 + 0.5 * dt * k2p,
            v0 + 0.5 * dt * k2v,
            m
        )

        k4p, k4v = self.derivative(
            p0 + dt * k3p,
            v0 + dt * k3v,
            m
        )

        state.positions = (
            p0 +
            dt / 6.0 *
            (
                k1p +
                2 * k2p +
                2 * k3p +
                k4p
            )
        )

        state.velocities = (
            v0 +
            dt / 6.0 *
            (
                k1v +
                2 * k2v +
                2 * k3v +
                k4v
            )
        )

        state.accelerations = (
            self.physics.accelerations(
                state.positions,
                state.masses
            )
        )

        state.step += 1
        state.time_value += dt

        return state


# ============================================================
# NUMERICAL VALIDATOR
# ============================================================

class SimulationValidator:

    def __init__(
        self,
        config
    ):
        self.config = config

    def validate_finite(
        self,
        state
    ):

        arrays = [
            state.positions,
            state.velocities,
            state.masses
        ]

        if state.accelerations is not None:
            arrays.append(
                state.accelerations
            )

        return all(
            np.all(
                np.isfinite(array)
            )
            for array in arrays
        )

    def validate_bounds(
        self,
        state
    ):

        position_ok = np.all(
            np.abs(
                state.positions
            )
            <=
            self.config.position_limit
        )

        velocity_ok = np.all(
            np.abs(
                state.velocities
            )
            <=
            self.config.velocity_limit
        )

        return bool(
            position_ok and
            velocity_ok
        )

    def validate(
        self,
        state
    ):

        if self.config.finite_check:

            if not self.validate_finite(
                state
            ):
                raise FloatingPointError(
                    "Simulation produced NaN or infinity."
                )

        if not self.validate_bounds(
            state
        ):
            raise OverflowError(
                "Simulation exceeded configured numerical bounds."
            )

        return True


# ============================================================
# CHECKPOINT SYSTEM
# ============================================================

class CheckpointManager:

    def __init__(
        self,
        directory
    ):

        self.directory = Path(
            directory
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def save(
        self,
        state,
        energy=None
    ):

        filename = (
            self.directory /
            f"checkpoint_{state.step:08d}.npz"
        )

        np.savez_compressed(
            filename,
            step=state.step,
            time_value=state.time_value,
            positions=state.positions,
            velocities=state.velocities,
            masses=state.masses,
            accelerations=(
                state.accelerations
                if state.accelerations is not None
                else np.empty((0, 3))
            ),
            energy=(
                np.nan
                if energy is None
                else energy
            )
        )

        return filename

    def latest(self):

        files = sorted(
            self.directory.glob(
                "checkpoint_*.npz"
            )
        )

        return (
            files[-1]
            if files
            else None
        )

    def load(
        self,
        path
    ):

        data = np.load(
            path
        )

        accelerations = (
            data["accelerations"]
        )

        if accelerations.size == 0:
            accelerations = None

        return SimulationState(
            step=int(
                data["step"]
            ),
            time_value=float(
                data["time_value"]
            ),
            positions=data["positions"],
            velocities=data["velocities"],
            masses=data["masses"],
            accelerations=accelerations
        )


# ============================================================
# TRAJECTORY STORAGE
# ============================================================

class TrajectoryBuffer:

    def __init__(
        self,
        max_frames=None
    ):

        self.max_frames = max_frames
        self.positions = []
        self.velocities = []
        self.times = []

    def append(
        self,
        state
    ):

        if (
            self.max_frames is not None
            and
            len(self.positions)
            >=
            self.max_frames
        ):

            self.positions.pop(0)
            self.velocities.pop(0)
            self.times.pop(0)

        self.positions.append(
            state.positions.copy()
        )

        self.velocities.append(
            state.velocities.copy()
        )

        self.times.append(
            state.time_value
        )

    def arrays(self):

        return {
            "position_history":
                np.asarray(
                    self.positions
                ),

            "velocity_history":
                np.asarray(
                    self.velocities
                ),

            "time":
                np.asarray(
                    self.times
                )
        }


# ============================================================
# SIMULATION METRICS
# ============================================================

class SimulationMetrics:

    def __init__(
        self
    ):

        self.steps = 0
        self.elapsed = 0.0
        self.energy_initial = None
        self.energy_final = None
        self.energy_error = None

    def update_energy(
        self,
        energy
    ):

        if self.energy_initial is None:
            self.energy_initial = energy

        self.energy_final = energy

        denominator = max(
            abs(
                self.energy_initial
            ),
            1e-30
        )

        self.energy_error = (
            abs(
                energy -
                self.energy_initial
            )
            /
            denominator
        )

    def report(self):

        return {
            "steps":
                self.steps,

            "elapsed_seconds":
                self.elapsed,

            "steps_per_second":
                (
                    self.steps /
                    max(
                        self.elapsed,
                        1e-12
                    )
                ),

            "initial_energy":
                self.energy_initial,

            "final_energy":
                self.energy_final,

            "relative_energy_error":
                self.energy_error
        }


# ============================================================
# EXTREME SIMULATION ENGINE
# ============================================================

class SM20SimulationEngine:

    def __init__(
        self,
        positions,
        velocities,
        masses,
        config=None,
        integrator="verlet"
    ):

        self.config = (
            config or
            SM20Config()
        )

        positions = np.asarray(
            positions,
            dtype=np.float64
        )

        velocities = np.asarray(
            velocities,
            dtype=np.float64
        )

        masses = np.asarray(
            masses,
            dtype=np.float64
        )

        if positions.ndim != 2:
            raise ValueError(
                "Positions must be shape (N, dimensions)."
            )

        if velocities.shape != positions.shape:
            raise ValueError(
                "Velocities must match positions."
            )

        if len(masses) != len(positions):
            raise ValueError(
                "Mass count must match body count."
            )

        if np.any(masses <= 0):
            raise ValueError(
                "Masses must be positive."
            )

        self.state = SimulationState(
            step=0,
            time_value=0.0,
            positions=positions.copy(),
            velocities=velocities.copy(),
            masses=masses.copy()
        )

        self.physics = NBodyPhysics()

        if integrator == "verlet":

            self.integrator = (
                VelocityVerlet(
                    self.physics,
                    self.config.dt
                )
            )

        elif integrator == "rk4":

            self.integrator = (
                RK4Integrator(
                    self.physics,
                    self.config.dt
                )
            )

        else:
            raise ValueError(
                "Unknown integrator."
            )

        self.validator = (
            SimulationValidator(
                self.config
            )
        )

        self.checkpoints = (
            CheckpointManager(
                self.config.output_directory
            )
        )

        self.trajectory = (
            TrajectoryBuffer()
        )

        self.metrics = (
            SimulationMetrics()
        )

        self.callbacks = []

    def add_callback(
        self,
        callback: Callable
    ):

        self.callbacks.append(
            callback
        )

    def energy(self):

        return self.physics.total_energy(
            self.state.positions,
            self.state.velocities,
            self.state.masses
        )

    def step(self):

        self.integrator.step(
            self.state
        )

        self.validator.validate(
            self.state
        )

        current_energy = (
            self.energy()
        )

        self.metrics.update_energy(
            current_energy
        )

        self.trajectory.append(
            self.state
        )

        for callback in self.callbacks:

            callback(
                self.state
            )

        return self.state

    def run(
        self,
        steps=None
    ):

        total_steps = (
            self.config.steps
            if steps is None
            else int(steps)
        )

        start = time.perf_counter()

        for _ in range(
            total_steps
        ):

            self.step()

            if (
                self.state.step %
                self.config.checkpoint_interval
                == 0
            ):

                self.checkpoints.save(
                    self.state,
                    self.energy()
                )

        self.metrics.steps = (
            self.state.step
        )

        self.metrics.elapsed = (
            time.perf_counter()
            - start
        )

        return self.results()

    def results(self):

        trajectory = (
            self.trajectory.arrays()
        )

        return {
            "position":
                self.state.positions.copy(),

            "velocity":
                self.state.velocities.copy(),

            "mass":
                self.state.masses.copy(),

            "position_history":
                trajectory[
                    "position_history"
                ],

            "velocity_history":
                trajectory[
                    "velocity_history"
                ],

            "time":
                trajectory["time"],

            "metrics":
                self.metrics.report()
        }

    def save_results(
        self,
        path
    ):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        results = self.results()

        np.savez_compressed(
            path,
            **{
                key: value
                for key, value in results.items()
                if isinstance(
                    value,
                    np.ndarray
                )
            }
        )

        metadata = {
            "engine":
                "ANJAY SM20",

            "steps":
                self.state.step,

            "time":
                self.state.time_value,

            "metrics":
                self.metrics.report()
        }

        metadata_path = (
            path.with_suffix(
                ".json"
            )
        )

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2
            )
        )

        return path


# ============================================================
# DATA INTEGRITY
# ============================================================

class SimulationIntegrity:

    @staticmethod
    def hash_array(
        array
    ):

        data = np.asarray(
            array
        ).tobytes()

        return hashlib.sha256(
            data
        ).hexdigest()

    @staticmethod
    def state_hash(
        state
    ):

        digest = hashlib.sha256()

        digest.update(
            state.positions.tobytes()
        )

        digest.update(
            state.velocities.tobytes()
        )

        digest.update(
            state.masses.tobytes()
        )

        return digest.hexdigest()

    @staticmethod
    def report(
        state
    ):

        return {
            "position_hash":
                SimulationIntegrity.hash_array(
                    state.positions
                ),

            "velocity_hash":
                SimulationIntegrity.hash_array(
                    state.velocities
                ),

            "state_hash":
                SimulationIntegrity.state_hash(
                    state
                )
        }


# ============================================================
# SELF TEST
# ============================================================

def sm20_self_test():

    positions = np.array([
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.5, 0.0]
    ])

    velocities = np.array([
        [0.0, -0.35, 0.0],
        [0.0, 0.35, 0.0],
        [-0.25, 0.0, 0.0]
    ])

    masses = np.array([
        1.0,
        1.0,
        0.5
    ])

    config = SM20Config(
        dt=0.002,
        steps=100,
        checkpoint_interval=50,
        output_directory="anjay_sm20_test"
    )

    engine = SM20SimulationEngine(
        positions,
        velocities,
        masses,
        config=config,
        integrator="verlet"
    )

    result = engine.run()

    return {
        "engine":
            "ANJAY AI SM20",

        "status":
            "PASS",

        "final_step":
            engine.state.step,

        "final_time":
            engine.state.time_value,

        "final_energy":
            engine.energy(),

        "metrics":
            engine.metrics.report(),

        "integrity":
            SimulationIntegrity.report(
                engine.state
            ),

        "trajectory_shape":
            result[
                "position_history"
            ].shape
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        json.dumps(
            sm20_self_test(),
            indent=2
        )
    )
