"""
terminate
"""
# ============================================================
# ANJAY AI — SM16 PDE / FIELD SIMULATION ENGINE
# ============================================================
#
# Real capabilities:
#   - 1D/2D diffusion
#   - 1D wave equation
#   - 2D Poisson equation
#   - 2D heat equation
#   - Scalar field evolution
#   - Boundary conditions
#   - CFL/stability analysis
#   - Gradient/divergence/Laplacian
#   - Parameter sweeps
#   - Parallel parameter sweeps
#   - Conservation/error diagnostics
#   - Checkpoint/resume
#   - Scientific data export
#
# Dependencies:
#   numpy
#   scipy
#
# ============================================================

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as splinalg


# ============================================================
# CONFIG
# ============================================================

@dataclass
class SM16Config:
    dtype: str = "float64"
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    checkpoint_interval: int = 100
    default_boundary: float = 0.0


# ============================================================
# GRID
# ============================================================

@dataclass
class Grid1D:
    nx: int
    length: float

    @property
    def dx(self):
        return self.length / (self.nx - 1)

    @property
    def x(self):
        return np.linspace(
            0.0,
            self.length,
            self.nx
        )


@dataclass
class Grid2D:
    nx: int
    ny: int
    width: float
    height: float

    @property
    def dx(self):
        return self.width / (self.nx - 1)

    @property
    def dy(self):
        return self.height / (self.ny - 1)

    @property
    def x(self):
        return np.linspace(
            0.0,
            self.width,
            self.nx
        )

    @property
    def y(self):
        return np.linspace(
            0.0,
            self.height,
            self.ny
        )


# ============================================================
# FIELD OPERATORS
# ============================================================

class FieldOperators:

    @staticmethod
    def gradient_1d(field, dx):
        return np.gradient(
            field,
            dx,
            edge_order=2
        )

    @staticmethod
    def gradient_2d(field, dx, dy):
        gy, gx = np.gradient(
            field,
            dy,
            dx,
            edge_order=2
        )

        return gx, gy

    @staticmethod
    def laplacian_1d(field, dx):
        return (
            np.roll(field, -1)
            - 2.0 * field
            + np.roll(field, 1)
        ) / dx**2

    @staticmethod
    def laplacian_2d(field, dx, dy):
        d2x = (
            np.roll(field, -1, axis=1)
            - 2.0 * field
            + np.roll(field, 1, axis=1)
        ) / dx**2

        d2y = (
            np.roll(field, -1, axis=0)
            - 2.0 * field
            + np.roll(field, 1, axis=0)
        ) / dy**2

        return d2x + d2y

    @staticmethod
    def divergence_2d(vx, vy, dx, dy):
        dvx_dx = np.gradient(
            vx,
            dx,
            axis=1,
            edge_order=2
        )

        dvy_dy = np.gradient(
            vy,
            dy,
            axis=0,
            edge_order=2
        )

        return dvx_dx + dvy_dy

    @staticmethod
    def curl_2d(vx, vy, dx, dy):
        dvy_dx = np.gradient(
            vy,
            dx,
            axis=1,
            edge_order=2
        )

        dvx_dy = np.gradient(
            vx,
            dy,
            axis=0,
            edge_order=2
        )

        return dvy_dx - dvx_dy


# ============================================================
# BOUNDARY CONDITIONS
# ============================================================

class BoundaryConditions:

    @staticmethod
    def dirichlet_1d(field, left, right):
        field[0] = left
        field[-1] = right
        return field

    @staticmethod
    def dirichlet_2d(
        field,
        top,
        bottom,
        left,
        right
    ):
        field[0, :] = bottom
        field[-1, :] = top
        field[:, 0] = left
        field[:, -1] = right

        return field

    @staticmethod
    def periodic_1d(field):
        field[0] = field[-2]
        field[-1] = field[1]
        return field

    @staticmethod
    def periodic_2d(field):
        field[0, :] = field[-2, :]
        field[-1, :] = field[1, :]

        field[:, 0] = field[:, -2]
        field[:, -1] = field[:, 1]

        return field

    @staticmethod
    def neumann_zero_1d(field):
        field[0] = field[1]
        field[-1] = field[-2]
        return field

    @staticmethod
    def neumann_zero_2d(field):
        field[0, :] = field[1, :]
        field[-1, :] = field[-2, :]

        field[:, 0] = field[:, 1]
        field[:, -1] = field[:, -2]

        return field


# ============================================================
# STABILITY ANALYZER
# ============================================================

class StabilityAnalyzer:

    @staticmethod
    def diffusion_dt_limit(alpha, dx):
        if alpha <= 0:
            raise ValueError(
                "Diffusion coefficient must be positive."
            )

        return dx**2 / (2.0 * alpha)

    @staticmethod
    def diffusion_2d_dt_limit(alpha, dx, dy):
        if alpha <= 0:
            raise ValueError(
                "Diffusion coefficient must be positive."
            )

        return 1.0 / (
            2.0 * alpha *
            (1.0 / dx**2 + 1.0 / dy**2)
        )

    @staticmethod
    def wave_cfl(c, dx, dt):
        if c <= 0 or dx <= 0:
            raise ValueError(
                "Wave speed and grid spacing must be positive."
            )

        return c * dt / dx

    @staticmethod
    def wave_stable_1d(c, dx, dt):
        return StabilityAnalyzer.wave_cfl(
            c,
            dx,
            dt
        ) <= 1.0

    @staticmethod
    def wave_cfl_2d(c, dx, dy, dt):
        return c * dt * math.sqrt(
            1.0 / dx**2 +
            1.0 / dy**2
        )

    @staticmethod
    def wave_stable_2d(c, dx, dy, dt):
        return StabilityAnalyzer.wave_cfl_2d(
            c,
            dx,
            dy,
            dt
        ) <= 1.0


# ============================================================
# 1D DIFFUSION
# ============================================================

class Diffusion1D:

    def __init__(self, grid: Grid1D):
        self.grid = grid

    def simulate(
        self,
        initial,
        alpha,
        dt,
        steps,
        boundary="dirichlet",
        left=0.0,
        right=0.0,
        save_every=1
    ):
        field = np.asarray(
            initial,
            dtype=float
        ).copy()

        if field.shape != (self.grid.nx,):
            raise ValueError(
                "Initial field shape does not match grid."
            )

        limit = StabilityAnalyzer.diffusion_dt_limit(
            alpha,
            self.grid.dx
        )

        if dt > limit:
            raise ValueError(
                f"Unstable timestep. "
                f"dt <= {limit:.6e}"
            )

        history = []

        r = alpha * dt / self.grid.dx**2

        for step in range(steps + 1):

            if step % save_every == 0:
                history.append(field.copy())

            if step == steps:
                break

            next_field = field.copy()

            next_field[1:-1] = (
                field[1:-1]
                + r * (
                    field[2:]
                    - 2.0 * field[1:-1]
                    + field[:-2]
                )
            )

            if boundary == "dirichlet":
                BoundaryConditions.dirichlet_1d(
                    next_field,
                    left,
                    right
                )

            elif boundary == "neumann":
                BoundaryConditions.neumann_zero_1d(
                    next_field
                )

            elif boundary == "periodic":
                BoundaryConditions.periodic_1d(
                    next_field
                )

            else:
                raise ValueError(
                    f"Unknown boundary: {boundary}"
                )

            field = next_field

        return {
            "field": field,
            "history": np.asarray(history),
            "dt": dt,
            "steps": steps,
            "stability_limit": limit
        }


# ============================================================
# 2D HEAT / DIFFUSION
# ============================================================

class Heat2D:

    def __init__(self, grid: Grid2D):
        self.grid = grid

    def simulate(
        self,
        initial,
        alpha,
        dt,
        steps,
        boundary="dirichlet",
        boundary_value=0.0,
        save_every=1
    ):
        field = np.asarray(
            initial,
            dtype=float
        ).copy()

        expected = (
            self.grid.ny,
            self.grid.nx
        )

        if field.shape != expected:
            raise ValueError(
                f"Expected field shape {expected}, "
                f"got {field.shape}"
            )

        limit = StabilityAnalyzer.diffusion_2d_dt_limit(
            alpha,
            self.grid.dx,
            self.grid.dy
        )

        if dt > limit:
            raise ValueError(
                f"Unstable timestep. "
                f"dt <= {limit:.6e}"
            )

        history = []

        rx = alpha * dt / self.grid.dx**2
        ry = alpha * dt / self.grid.dy**2

        for step in range(steps + 1):

            if step % save_every == 0:
                history.append(field.copy())

            if step == steps:
                break

            next_field = field.copy()

            next_field[1:-1, 1:-1] = (
                field[1:-1, 1:-1]
                + rx * (
                    field[1:-1, 2:]
                    - 2.0 * field[1:-1, 1:-1]
                    + field[1:-1, :-2]
                )
                + ry * (
                    field[2:, 1:-1]
                    - 2.0 * field[1:-1, 1:-1]
                    + field[:-2, 1:-1]
                )
            )

            if boundary == "dirichlet":
                BoundaryConditions.dirichlet_2d(
                    next_field,
                    boundary_value,
                    boundary_value,
                    boundary_value,
                    boundary_value
                )

            elif boundary == "neumann":
                BoundaryConditions.neumann_zero_2d(
                    next_field
                )

            elif boundary == "periodic":
                BoundaryConditions.periodic_2d(
                    next_field
                )

            else:
                raise ValueError(
                    f"Unknown boundary: {boundary}"
                )

            field = next_field

        return {
            "field": field,
            "history": np.asarray(history),
            "dt": dt,
            "steps": steps,
            "stability_limit": limit
        }


# ============================================================
# 1D WAVE EQUATION
# ============================================================

class Wave1D:

    def __init__(self, grid: Grid1D):
        self.grid = grid

    def simulate(
        self,
        initial_displacement,
        initial_velocity,
        wave_speed,
        dt,
        steps,
        boundary="fixed",
        save_every=1
    ):
        u_previous = np.asarray(
            initial_displacement,
            dtype=float
        ).copy()

        velocity = np.asarray(
            initial_velocity,
            dtype=float
        )

        if u_previous.shape != (self.grid.nx,):
            raise ValueError(
                "Initial displacement shape mismatch."
            )

        if velocity.shape != (self.grid.nx,):
            raise ValueError(
                "Initial velocity shape mismatch."
            )

        if not StabilityAnalyzer.wave_stable_1d(
            wave_speed,
            self.grid.dx,
            dt
        ):
            raise ValueError(
                "Wave timestep violates CFL stability."
            )

        c2 = (
            wave_speed**2 *
            dt**2 /
            self.grid.dx**2
        )

        u_current = (
            u_previous +
            dt * velocity
        )

        if boundary == "fixed":
            u_current[0] = 0.0
            u_current[-1] = 0.0

        history = [
            u_previous.copy()
        ]

        for step in range(1, steps + 1):

            u_next = np.empty_like(
                u_current
            )

            u_next[1:-1] = (
                2.0 * u_current[1:-1]
                - u_previous[1:-1]
                + c2 * (
                    u_current[2:]
                    - 2.0 * u_current[1:-1]
                    + u_current[:-2]
                )
            )

            if boundary == "fixed":
                u_next[0] = 0.0
                u_next[-1] = 0.0

            elif boundary == "free":
                u_next[0] = u_next[1]
                u_next[-1] = u_next[-2]

            elif boundary == "periodic":
                BoundaryConditions.periodic_1d(
                    u_next
                )

            else:
                raise ValueError(
                    f"Unknown boundary: {boundary}"
                )

            u_previous, u_current = (
                u_current,
                u_next
            )

            if step % save_every == 0:
                history.append(
                    u_current.copy()
                )

        return {
            "field": u_current,
            "history": np.asarray(history),
            "cfl": StabilityAnalyzer.wave_cfl(
                wave_speed,
                self.grid.dx,
                dt
            )
        }


# ============================================================
# POISSON SOLVER
# ============================================================

class Poisson2D:

    def __init__(self, grid: Grid2D):
        self.grid = grid

    def solve(
        self,
        source,
        boundary_value=0.0
    ):
        source = np.asarray(
            source,
            dtype=float
        )

        ny = self.grid.ny
        nx = self.grid.nx

        if source.shape != (ny, nx):
            raise ValueError(
                "Source shape does not match grid."
            )

        interior_nx = nx - 2
        interior_ny = ny - 2

        n = (
            interior_nx *
            interior_ny
        )

        dx2 = self.grid.dx**2
        dy2 = self.grid.dy**2

        main = (
            -2.0 / dx2
            -2.0 / dy2
        )

        tx = 1.0 / dx2
        ty = 1.0 / dy2

        matrix = sparse.lil_matrix(
            (n, n)
        )

        def index(i, j):
            return i * interior_nx + j

        for i in range(interior_ny):
            for j in range(interior_nx):

                p = index(i, j)

                matrix[p, p] = main

                if i > 0:
                    matrix[p, index(i - 1, j)] = ty

                if i < interior_ny - 1:
                    matrix[p, index(i + 1, j)] = ty

                if j > 0:
                    matrix[p, index(i, j - 1)] = tx

                if j < interior_nx - 1:
                    matrix[p, index(i, j + 1)] = tx

        rhs = source[1:-1, 1:-1].ravel().copy()

        boundary_contribution = (
            boundary_value *
            (2.0 / dx2 + 2.0 / dy2)
        )

        rhs -= boundary_contribution

        solution = splinalg.spsolve(
            matrix.tocsr(),
            rhs
        )

        field = np.full(
            (ny, nx),
            boundary_value,
            dtype=float
        )

        field[1:-1, 1:-1] = solution.reshape(
            interior_ny,
            interior_nx
        )

        residual = (
            FieldOperators.laplacian_2d(
                field,
                self.grid.dx,
                self.grid.dy
            ) -
            source
        )

        residual[0, :] = 0.0
        residual[-1, :] = 0.0
        residual[:, 0] = 0.0
        residual[:, -1] = 0.0

        return {
            "field": field,
            "residual_max": float(
                np.max(np.abs(residual))
            ),
            "residual_rms": float(
                np.sqrt(np.mean(residual**2))
            )
        }


# ============================================================
# FIELD DIAGNOSTICS
# ============================================================

class FieldDiagnostics:

    @staticmethod
    def statistics(field):
        field = np.asarray(field)

        return {
            "shape": list(field.shape),
            "min": float(np.min(field)),
            "max": float(np.max(field)),
            "mean": float(np.mean(field)),
            "std": float(np.std(field)),
            "l2_norm": float(np.linalg.norm(field)),
            "finite": bool(
                np.all(np.isfinite(field))
            ),
            "nan_count": int(
                np.isnan(field).sum()
            ),
            "inf_count": int(
                np.isinf(field).sum()
            )
        }

    @staticmethod
    def integral_1d(field, dx):
        return float(
            np.trapezoid(field, dx=dx)
        )

    @staticmethod
    def integral_2d(field, dx, dy):
        return float(
            np.trapezoid(
                np.trapezoid(
                    field,
                    dx=dx,
                    axis=1
                ),
                dx=dy
            )
        )

    @staticmethod
    def relative_change(initial, final):
        return abs(final - initial) / max(
            abs(initial),
            1e-300
        )


# ============================================================
# PARAMETER SWEEP ENGINE
# ============================================================

class ParameterSweep:

    def __init__(self, workers=1):
        self.workers = max(1, workers)

    def run(self, values, function):
        values = list(values)

        if self.workers == 1:
            return [
                function(value)
                for value in values
            ]

        with ThreadPoolExecutor(
            max_workers=self.workers
        ) as executor:
            return list(
                executor.map(
                    function,
                    values
                )
            )


# ============================================================
# CHECKPOINT ENGINE
# ============================================================

class SM16Checkpoint:

    @staticmethod
    def save(path, field, step, metadata=None):
        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            path,
            field=np.asarray(field),
            step=np.asarray(step),
            metadata=np.asarray(
                json.dumps(
                    metadata or {}
                )
            )
        )

    @staticmethod
    def load(path):
        data = np.load(
            path,
            allow_pickle=False
        )

        return {
            "field": data["field"],
            "step": int(data["step"]),
            "metadata": json.loads(
                str(data["metadata"])
            )
        }


# ============================================================
# DATA EXPORT
# ============================================================

class SM16Data:

    @staticmethod
    def save_npy(field, path):
        np.save(
            path,
            np.asarray(field)
        )

    @staticmethod
    def save_csv(field, path):
        np.savetxt(
            path,
            np.asarray(field),
            delimiter=","
        )

    @staticmethod
    def save_json(data, path):
        def convert(value):
            if isinstance(value, np.ndarray):
                return value.tolist()

            if isinstance(value, np.generic):
                return value.item()

            if isinstance(value, dict):
                return {
                    k: convert(v)
                    for k, v in value.items()
                }

            if isinstance(value, list):
                return [
                    convert(v)
                    for v in value
                ]

            return value

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                convert(data),
                f,
                indent=2
            )


# ============================================================
# SM16 MAIN ENGINE
# ============================================================

class SM16ExtremeFieldEngine:

    def __init__(self, config=None):
        self.config = (
            config or SM16Config()
        )

        self.operators = FieldOperators()
        self.stability = StabilityAnalyzer()
        self.diagnostics = FieldDiagnostics()

    # --------------------------------------------------------
    # 1D DIFFUSION
    # --------------------------------------------------------

    def diffusion_1d(
        self,
        nx,
        length,
        initial,
        alpha,
        dt,
        steps,
        boundary="dirichlet",
        save_every=1
    ):
        grid = Grid1D(
            nx,
            length
        )

        engine = Diffusion1D(
            grid
        )

        return engine.simulate(
            initial,
            alpha,
            dt,
            steps,
            boundary=boundary,
            save_every=save_every
        )

    # --------------------------------------------------------
    # 2D HEAT
    # --------------------------------------------------------

    def heat_2d(
        self,
        nx,
        ny,
        width,
        height,
        initial,
        alpha,
        dt,
        steps,
        boundary="dirichlet",
        save_every=1
    ):
        grid = Grid2D(
            nx,
            ny,
            width,
            height
        )

        engine = Heat2D(
            grid
        )

        return engine.simulate(
            initial,
            alpha,
            dt,
            steps,
            boundary=boundary,
            save_every=save_every
        )

    # --------------------------------------------------------
    # WAVE
    # --------------------------------------------------------

    def wave_1d(
        self,
        nx,
        length,
        displacement,
        velocity,
        wave_speed,
        dt,
        steps,
        boundary="fixed",
        save_every=1
    ):
        grid = Grid1D(
            nx,
            length
        )

        engine = Wave1D(
            grid
        )

        return engine.simulate(
            displacement,
            velocity,
            wave_speed,
            dt,
            steps,
            boundary=boundary,
            save_every=save_every
        )

    # --------------------------------------------------------
    # POISSON
    # --------------------------------------------------------

    def poisson_2d(
        self,
        nx,
        ny,
        width,
        height,
        source,
        boundary_value=0.0
    ):
        grid = Grid2D(
            nx,
            ny,
            width,
            height
        )

        engine = Poisson2D(
            grid
        )

        return engine.solve(
            source,
            boundary_value
        )

    # --------------------------------------------------------
    # OPERATOR ANALYSIS
    # --------------------------------------------------------

    def analyze_field(
        self,
        field,
        dx,
        dy=None
    ):
        field = np.asarray(field)

        result = self.diagnostics.statistics(
            field
        )

        if field.ndim == 1:
            gradient = self.operators.gradient_1d(
                field,
                dx
            )

            laplacian = self.operators.laplacian_1d(
                field,
                dx
            )

            result["gradient"] = gradient
            result["laplacian"] = laplacian

        elif field.ndim == 2:
            if dy is None:
                raise ValueError(
                    "dy is required for a 2D field."
                )

            gx, gy = self.operators.gradient_2d(
                field,
                dx,
                dy
            )

            laplacian = self.operators.laplacian_2d(
                field,
                dx,
                dy
            )

            result["gradient_x"] = gx
            result["gradient_y"] = gy
            result["laplacian"] = laplacian

        else:
            raise ValueError(
                "Only 1D and 2D fields are supported."
            )

        return result

    # --------------------------------------------------------
    # PARAMETER SWEEP
    # --------------------------------------------------------

    def sweep(
        self,
        values,
        function
    ):
        engine = ParameterSweep(
            self.config.workers
        )

        return engine.run(
            values,
            function
        )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    def status(self):
        return {
            "engine":
                "ANJAY AI SM16 PDE / FIELD ENGINE",
            "version":
                "1.0",
            "cpu_workers":
                self.config.workers,
            "capabilities": [
                "1D diffusion",
                "2D heat equation",
                "1D wave equation",
                "2D Poisson solver",
                "gradient",
                "divergence",
                "curl",
                "Laplacian",
                "stability analysis",
                "parameter sweeps",
                "checkpointing",
                "scientific export"
            ]
        }


# ============================================================
# SELF TEST
# ============================================================

def sm16_self_test():

    engine = SM16ExtremeFieldEngine(
        SM16Config(
            workers=2
        )
    )

    # --------------------------------------------------------
    # DIFFUSION TEST
    # --------------------------------------------------------

    nx = 101

    x = np.linspace(
        0,
        1,
        nx
    )

    initial = np.exp(
        -200 * (x - 0.5)**2
    )

    diffusion = engine.diffusion_1d(
        nx=nx,
        length=1.0,
        initial=initial,
        alpha=0.01,
        dt=0.0001,
        steps=1000,
        save_every=100
    )

    # --------------------------------------------------------
    # WAVE TEST
    # --------------------------------------------------------

    displacement = np.sin(
        np.pi * x
    )

    velocity = np.zeros_like(
        displacement
    )

    wave = engine.wave_1d(
        nx=nx,
        length=1.0,
        displacement=displacement,
        velocity=velocity,
        wave_speed=1.0,
        dt=0.005,
        steps=100,
        save_every=10
    )

    # --------------------------------------------------------
    # POISSON TEST
    # --------------------------------------------------------

    nx2 = 51
    ny2 = 51

    source = np.zeros(
        (ny2, nx2)
    )

    source[
        ny2 // 2,
        nx2 // 2
    ] = 1.0

    poisson = engine.poisson_2d(
        nx=nx2,
        ny=ny2,
        width=1.0,
        height=1.0,
        source=source
    )

    # --------------------------------------------------------
    # FIELD ANALYSIS
    # --------------------------------------------------------

    analysis = engine.analyze_field(
        diffusion["field"],
        dx=1.0 / (nx - 1)
    )

    return {
        "status": engine.status(),
        "diffusion": {
            "final_stats":
                engine.diagnostics.statistics(
                    diffusion["field"]
                ),
            "stability_limit":
                diffusion["stability_limit"]
        },
        "wave": {
            "cfl":
                wave["cfl"],
            "stable":
                wave["cfl"] <= 1.0
        },
        "poisson": {
            "residual_max":
                poisson["residual_max"],
            "residual_rms":
                poisson["residual_rms"]
        },
        "analysis": {
            "finite":
                analysis["finite"],
            "min":
                analysis["min"],
            "max":
                analysis["max"]
        }
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 64)
    print("ANJAY AI — SM16 PDE / FIELD SIMULATION ENGINE")
    print("=" * 64)

    start = time.perf_counter()

    result = sm16_self_test()

    elapsed = (
        time.perf_counter() -
        start
    )

    print(
        json.dumps(
            result,
            indent=2,
            default=lambda x:
                x.tolist()
                if isinstance(x, np.ndarray)
                else str(x)
        )
    )

    print(
        f"\nSelf-test completed in "
        f"{elapsed:.4f} seconds."
    )


if __name__ == "__main__":
    main()
