"""SM19 — standalone, source-independent scientific renderer.

Core calculations and numerical visualizations run locally from equations,
models, and user-supplied arrays. External observations are OPTIONAL inputs.
JPL Horizons is an optional ephemeris provider, not a required NASA dependency.
AI chat/image endpoints are optional integrations and are never required for
built-in physics, data plotting, or rendering a supplied observational image.

Install on Windows: py -3 -m pip install numpy matplotlib sympy pillow
Run on Windows: py -3 SM19_Universal_Scientific_Renderer_v3.py
In Colab lifecycle video: !pip -q install numpy matplotlib sympy pillow imageio imageio-ffmpeg yt-dlp
Optional GPU: py -3 -m pip install torch
Optional MP4 export: py -3 -m pip install imageio imageio-ffmpeg
Optional NASA source-video modes: py -3 -m pip install yt-dlp
Optional FITS/HDF5/NetCDF/NASA CDF data: py -3 -m pip install astropy h5py netCDF4 cdflib scipy
Local supernova mode also needs Downloads/SM19_Supernova_Renderer.py.

DEBUG PASS - what was fixed in this version (details in the report that came with it):
  1. JPL Horizons vector parser returned the NEXT record's velocity as every row's position.
  2. Bare equations (x^2+y^2+z^2=4) with ai=True / in the console were sent to the AI bridge and
     failed when no AI was configured; they now stay local, as the code comment always intended.
  3. /image (generate_image=True) needed the *chat* model configured; it now needs only the image endpoint.
  4. Dict requests such as {"mode": "black hole"} (space/hyphen) were rejected; modes are normalised up front.
  5. Default output paths were hard-coded to Google Colab's /content; they now use /content only on Colab
     and ./sm19_output on Windows/Linux/macOS.
  6. sm19_gravity_field_gpu(require_gpu=False) had no CPU path and crashed without CuPy; it now falls back to
     NumPy. sm19_nbody_acceleration_gpu gained require_gpu; the spectral GPU renderer gives a clear error.
  7. CPU universe-body shader: planet/moon longitude used atan2(ny,nx) (pinched pattern); now atan2(nz,nx) as in
     the CUDA kernel. Stars were tinted pale cyan; they now use the Planck-derived colour.
  8. ffmpeg "Multiple -pix_fmt options specified" warning removed (pixel format was passed twice).
  9. The module docstring was not a real docstring (it followed the __future__ import).

V2 - image and video quality upgrades:
  * Nebula images: fine-scale ridged filament structure (detail=), optional 2x supersampling (supersample=2),
    unsharp/local contrast (sharpen=), star bloom (bloom=) and dithering (dither=) to remove 8-bit banding.
    Defaults are the improved look; detail=0, sharpen=0, bloom=0, dither=False reproduces the previous output.
  * New mode nebula_video (render_nebula_video): camera orbit + push-in through the same 3-D volume, MP4 output.
    Natural language works too ("render a nebula video"); console command /nebulavideo [size] [frames].
  * Black-hole frames: anti-aliased shadow edge and photon ring (no more stair-stepping) and bicubic/Lanczos upsampling.

V3 - JWST-style "Pillars of Creation" look (model="eagle", modes eagle_nebula / pillars_of_creation, console /pillars):
  * New 3-D geometry: diagonal, tapering, craggy fingers lit from the upper right (directional ionisation rims).
  * palette="jwst": false-colour grade built from the model's own dust-glow, emission and extinction maps - gold/amber
    dust, cyan-blue ionised rims, and a procedural mottled blue haze behind the gas (no image data is read).
  * star_style="jwst": dense faint star field, six-plus-two diffraction spikes on bright stars, stars behind dust dimmed.
  * Both default to "auto": the JWST look is on for model="eagle" and off for every older model (their output is unchanged).

Local modes added: render_scientific_data supports user arrays/tables/images; a CSV with 2 columns is plotted as x-y,
while wider CSV matrices are images unless data_kind="spectrum" is supplied. PCM WAV files plot against sample time.
render_scientific_data_video animates measured array axes and WAV/CDF/NetCDF/CSV traces with a moving cursor and a fixed
cross-frame color scale. 3-D arrays support max/mean/sum/slice; higher-rank data requires explicit slice_indices
before projection. Display operations, selected frames, units, and input metadata are written to JSON reports.
Generic "supernova video" requests use the local procedural renderer; NASA footage is only selected by explicit nasa_* modes.
"""
from __future__ import annotations

import base64
import importlib
import json
import math
import os
import re
import struct
import sys
import time
import threading
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    plt = None
    Normalize = None
    MATPLOTLIB_AVAILABLE = False

try:
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        parse_expr, standard_transformations,
        implicit_multiplication_application, convert_xor,
    )
    SYMPY_AVAILABLE = True
except ImportError:
    sp = None
    SYMPY_AVAILABLE = False

try:
    import torch
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
except ImportError:
    torch = None
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False

# SI constants
C_LIGHT = 299_792_458.0
G_NEWTON = 6.67430e-11
H_PLANCK = 6.62607015e-34
K_BOLTZMANN = 1.380649e-23
SIGMA_SB = 5.670374419e-8
WIEN_B = 2.897771955e-3
M_SUN = 1.98847e30
R_SUN = 6.957e8
L_SUN = 3.828e26
AU = 1.495978707e11
PARSEC = 3.085677581491367e16
EV = 1.602176634e-19


@dataclass
class SM19Config:
    width: int = 1280
    height: int = 720
    fps: int = 30
    background: tuple = (5, 7, 12)
    point_size: int = 3
    camera_distance: float = 8.0
    camera_scale: float = 500.0
    near_plane: float = 0.05
    max_particles: int = 2_000_000
    chunk_size: int = 65_536
    use_cuda: bool = True
    random_seed: int = 19
    output_dir: str = "sm19_output"


def _sm19_in_colab():
    """True only inside a Google Colab runtime."""
    return (("google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
             or "COLAB_GPU" in os.environ) and os.path.isdir("/content"))


def _sm19_default_path(*parts):
    """Default output location: /content/... on Google Colab, otherwise <output_dir>/... on any other machine."""
    base = "/content" if _sm19_in_colab() else SM19Config().output_dir
    return str(Path(base).joinpath(*parts))


class SM19Backend:
    @staticmethod
    def device(prefer_cuda=True):
        return "cuda" if prefer_cuda and CUDA_AVAILABLE else "cpu"

    @staticmethod
    def status():
        d = {"numpy": np.__version__, "torch_available": TORCH_AVAILABLE,
             "cuda_available": CUDA_AVAILABLE,
             "device": "cuda" if CUDA_AVAILABLE else "cpu"}
        if CUDA_AVAILABLE:
            d["gpu_name"] = torch.cuda.get_device_name(0)
            d["gpu_memory_allocated_bytes"] = int(torch.cuda.memory_allocated(0))
            d["gpu_memory_reserved_bytes"] = int(torch.cuda.memory_reserved(0))
        return d

    @staticmethod
    def array_to_device(array, prefer_cuda=True):
        if not TORCH_AVAILABLE:
            return np.asarray(array)
        return torch.as_tensor(np.asarray(array), dtype=torch.float32,
                               device=SM19Backend.device(prefer_cuda))

    @staticmethod
    def clear_cuda_cache():
        if CUDA_AVAILABLE:
            torch.cuda.empty_cache()


class RenderMath:
    @staticmethod
    def normalize(v, eps=1e-12):
        v = np.asarray(v, dtype=float)
        return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)

    @staticmethod
    def rotation_x(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)

    @staticmethod
    def rotation_y(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)

    @staticmethod
    def rotation_z(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)

    @staticmethod
    def rotation(x, y, z):
        return RenderMath.rotation_z(z) @ RenderMath.rotation_y(y) @ RenderMath.rotation_x(x)

    @staticmethod
    def safe_divide(a, b, default=0.0):
        a, b = np.asarray(a), np.asarray(b)
        out = np.full(np.broadcast_shapes(a.shape, b.shape), default, dtype=float)
        return np.divide(a, b, out=out, where=np.abs(b) > 1e-30)


class Camera3D:
    def __init__(self, distance=8., scale=500., near_plane=.05, target=(0, 0, 0)):
        self.distance, self.scale, self.near_plane = float(distance), float(scale), float(near_plane)
        self.target = np.asarray(target, float)
        self.rotation = np.eye(3)

    def orbit(self, dx, dy):
        self.rotation = RenderMath.rotation_y(dx) @ RenderMath.rotation_x(dy) @ self.rotation

    def transform(self, points):
        return (np.asarray(points, float) - self.target) @ self.rotation.T

    def project(self, points, width=1280, height=720):
        view = self.transform(points)
        z = view[..., 2] + self.distance
        valid = z > self.near_plane
        safe_z = np.where(valid, z, 1.)
        x = width / 2 + self.scale * view[..., 0] / safe_z
        y = height / 2 - self.scale * view[..., 1] / safe_z
        return np.stack((x, y, z), axis=-1), valid


@dataclass
class ScientificDataset:
    positions: Optional[np.ndarray] = None
    values: Optional[np.ndarray] = None
    velocities: Optional[np.ndarray] = None
    names: Optional[list] = None

    def __post_init__(self):
        if self.positions is not None:
            self.positions = np.asarray(self.positions, float)
            if self.positions.ndim != 2 or self.positions.shape[1] != 3:
                raise ValueError("positions must have shape (N, 3)")
        if self.values is not None:
            self.values = np.asarray(self.values)
            if self.positions is not None and len(self.values) != len(self.positions):
                raise ValueError("values and positions length mismatch")
        if self.velocities is not None:
            self.velocities = np.asarray(self.velocities, float)
            if self.positions is not None and self.velocities.shape != self.positions.shape:
                raise ValueError("velocities must have the same shape as positions")
        if self.names is not None and self.positions is not None and len(self.names) != len(self.positions):
            raise ValueError("names and positions length mismatch")

    def center(self):
        return np.zeros(3) if self.positions is None or not len(self.positions) else self.positions.mean(axis=0)

    def bounds(self):
        if self.positions is None or not len(self.positions):
            return None
        return self.positions.min(axis=0), self.positions.max(axis=0)


class ScientificColorMap:
    @staticmethod
    def normalize(values, vmin=None, vmax=None):
        a = np.asarray(values, float)
        finite = np.isfinite(a)
        if not finite.any(): return np.zeros_like(a)
        lo = float(np.min(a[finite])) if vmin is None else float(vmin)
        hi = float(np.max(a[finite])) if vmax is None else float(vmax)
        return np.zeros_like(a) if hi <= lo else np.clip((a - lo) / (hi - lo), 0, 1)

    @staticmethod
    def temperature(values, vmin=None, vmax=None):
        x = ScientificColorMap.normalize(values, vmin, vmax)
        return np.stack((np.clip(1.7*x, 0, 1), np.clip(1.7*x-.55, 0, 1), np.clip(2.2*x-1.45, 0, 1)), axis=-1)

    @staticmethod
    def map_values(values, cmap="inferno", vmin=None, vmax=None):
        if not MATPLOTLIB_AVAILABLE:
            return ScientificColorMap.temperature(values, vmin, vmax)
        a = np.asarray(values, float)
        finite = a[np.isfinite(a)]
        lo = float(finite.min()) if vmin is None and finite.size else (0 if vmin is None else vmin)
        hi = float(finite.max()) if vmax is None and finite.size else (1 if vmax is None else vmax)
        if hi <= lo: hi = lo + 1
        return plt.get_cmap(cmap)(Normalize(lo, hi)(a))[..., :3]


class BlackbodyPhysics:
    @staticmethod
    def planck_spectrum(wavelength_m, temperature_K):
        w, t = np.asarray(wavelength_m, float), np.asarray(temperature_K, float)
        if np.any(w <= 0) or np.any(t <= 0): raise ValueError("Wavelength and temperature must be positive.")
        e = np.clip(H_PLANCK*C_LIGHT/(w*K_BOLTZMANN*t), 1e-12, 700)
        return 2*H_PLANCK*C_LIGHT**2 / (w**5 * np.expm1(e))

    @staticmethod
    def wien_peak_wavelength(temperature_K):
        t = np.asarray(temperature_K, float)
        if np.any(t <= 0): raise ValueError("Temperature must be positive.")
        return WIEN_B/t

    @staticmethod
    def bolometric_flux(temperature_K):
        t = np.asarray(temperature_K, float)
        if np.any(t < 0): raise ValueError("Temperature cannot be negative.")
        return SIGMA_SB*t**4

    @staticmethod
    def luminosity(radius_m, temperature_K):
        r = np.asarray(radius_m, float)
        if np.any(r < 0): raise ValueError("Radius cannot be negative.")
        return 4*np.pi*r**2*BlackbodyPhysics.bolometric_flux(temperature_K)

    @staticmethod
    def temperature_from_luminosity(luminosity_W, radius_m):
        """Effective blackbody temperature inferred from bolometric luminosity and radius."""
        luminosity, radius = np.asarray(luminosity_W, float), np.asarray(radius_m, float)
        if np.any(luminosity <= 0) or np.any(radius <= 0):
            raise ValueError("Luminosity and radius must be positive.")
        return (luminosity / (4*np.pi*radius**2*SIGMA_SB))**0.25

    @staticmethod
    def flux_at_distance(luminosity_W, distance_m):
        L, r = np.asarray(luminosity_W, float), np.asarray(distance_m, float)
        if np.any(L < 0) or np.any(r <= 0): raise ValueError("Luminosity must be nonnegative and distance positive.")
        return L/(4*np.pi*r**2)

    @staticmethod
    def photon_energy(wavelength_m):
        w = np.asarray(wavelength_m, float)
        if np.any(w <= 0): raise ValueError("Wavelength must be positive.")
        return H_PLANCK*C_LIGHT/w

    @staticmethod
    def spectrum_table(temperature_K=5778., wavelength_min_nm=100., wavelength_max_nm=3000., samples=1200):
        wn = np.linspace(wavelength_min_nm, wavelength_max_nm, int(samples))
        wm = wn*1e-9
        return {"wavelength_nm": wn, "wavelength_m": wm,
                "spectral_radiance": BlackbodyPhysics.planck_spectrum(wm, temperature_K),
                "temperature_K": float(temperature_K),
                "peak_wavelength_m": float(BlackbodyPhysics.wien_peak_wavelength(temperature_K))}


class ThermalImager:
    @staticmethod
    def gaussian_temperature_map(width=512, height=512, base_temperature_K=280., hotspot_temperature_K=1200., hotspot_x=.5, hotspot_y=.5, hotspot_sigma=.12, noise_std_K=0., seed=19):
        if width < 2 or height < 2: raise ValueError("Image dimensions must be at least 2.")
        if min(base_temperature_K, hotspot_temperature_K) < 0 or hotspot_sigma <= 0: raise ValueError("Invalid temperature or hotspot sigma.")
        x, y = np.linspace(0, 1, width), np.linspace(0, 1, height)
        xx, yy = np.meshgrid(x, y)
        hot = np.exp(-((xx-hotspot_x)**2+(yy-hotspot_y)**2)/(2*hotspot_sigma**2))
        t = base_temperature_K+(hotspot_temperature_K-base_temperature_K)*hot
        if noise_std_K > 0: t += np.random.default_rng(seed).normal(0, noise_std_K, t.shape)
        return np.maximum(t, 0)

    @staticmethod
    def stellar_disk(size=512, center_temperature_K=5778., edge_temperature_fraction=.75, radius_fraction=.43):
        if size < 16 or center_temperature_K <= 0 or not 0 < radius_fraction <= 1: raise ValueError("Invalid stellar disk parameters.")
        coords = np.linspace(-1, 1, size); xx, yy = np.meshgrid(coords, coords)
        r = np.sqrt(xx**2+yy**2)/radius_fraction; inside = r <= 1
        mu = np.sqrt(np.maximum(0, 1-r**2))
        limb = edge_temperature_fraction+(1-edge_temperature_fraction)*mu
        t = np.zeros((size, size)); t[inside] = center_temperature_K*limb[inside]
        return t, inside

    @staticmethod
    def image_rgb(temperature_K, cmap="inferno"):
        return ScientificColorMap.map_values(temperature_K, cmap)

    @staticmethod
    def brightness_temperature(intensity, wavelength_m, iterations=80):
        I = np.asarray(intensity, float)
        if wavelength_m <= 0 or np.any(I < 0): raise ValueError("Wavelength must be positive and intensity nonnegative.")
        lo, hi = np.full_like(I, 1e-6), np.full_like(I, 1e9)
        for _ in range(iterations):
            mid = (lo+hi)/2
            pred = BlackbodyPhysics.planck_spectrum(wavelength_m, mid)
            low_side = pred < I
            lo, hi = np.where(low_side, mid, lo), np.where(low_side, hi, mid)
        return (lo+hi)/2


class GravityPhysics:
    @staticmethod
    def field_at_points(points, source_positions, masses_kg, softening_m=1., chunk_size=65536):
        p = np.asarray(points, float).reshape(-1, 3); src = np.asarray(source_positions, float).reshape(-1, 3); masses = np.asarray(masses_kg, float).reshape(-1)
        if len(src) != len(masses): raise ValueError("One mass is required per source.")
        if np.any(masses < 0) or softening_m < 0: raise ValueError("Masses and softening must be nonnegative.")
        out = np.zeros_like(p); eps2 = softening_m**2
        for start in range(0, len(p), max(1, chunk_size)):
            q = p[start:start+chunk_size]; acc = np.zeros_like(q)
            for s, m in zip(src, masses):
                d = q-s; r2 = np.maximum(np.sum(d*d, axis=1)+eps2, 1e-60)
                acc += -G_NEWTON*m*d/(r2[:, None]**1.5)
            out[start:start+len(q)] = acc
        return out

    @staticmethod
    def potential_at_points(points, source_positions, masses_kg, softening_m=1., chunk_size=65536):
        p = np.asarray(points, float).reshape(-1, 3); src = np.asarray(source_positions, float).reshape(-1, 3); masses = np.asarray(masses_kg, float).reshape(-1)
        if len(src) != len(masses): raise ValueError("One mass is required per source.")
        out = np.zeros(len(p)); eps2 = softening_m**2
        for start in range(0, len(p), max(1, chunk_size)):
            q = p[start:start+chunk_size]; v = np.zeros(len(q))
            for s, m in zip(src, masses): v -= G_NEWTON*m/np.maximum(np.sqrt(np.sum((q-s)**2, axis=1)+eps2), 1e-60)
            out[start:start+len(q)] = v
        return out

    @staticmethod
    def planar_field(source_positions, masses_kg, x_bounds=(-5., 5.), y_bounds=(-5., 5.), resolution=150, softening=.05, chunk_size=65536):
        x = np.linspace(*x_bounds, resolution); y = np.linspace(*y_bounds, resolution); xx, yy = np.meshgrid(x, y)
        p = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
        f = GravityPhysics.field_at_points(p, source_positions, masses_kg, softening, chunk_size)
        gx, gy = f[:, 0].reshape(xx.shape), f[:, 1].reshape(yy.shape)
        return {"x": xx, "y": yy, "gx": gx, "gy": gy, "magnitude": np.hypot(gx, gy), "field": f.reshape(resolution, resolution, 3), "units": "m/s^2", "softening_m": softening}


class RadiationPhysics:
    @staticmethod
    def straight_rays(origins, directions, distances, steps=500):
        o, d = np.asarray(origins, float), np.asarray(directions, float)
        if o.ndim == 1: o = o[None, :]
        if d.ndim == 1: d = d[None, :]
        if o.shape[-1] != 3 or d.shape[-1] != 3: raise ValueError("Origins/directions need 3 components.")
        count = max(len(o), len(d)); o = np.broadcast_to(o, (count, 3)); d = np.broadcast_to(d, (count, 3)); d = RenderMath.normalize(d)
        dist = float(np.max(distances)) if np.ndim(distances) else float(distances)
        t = np.linspace(0, 1, int(steps))
        return {"paths": o[:, None, :]+d[:, None, :]*(t[None, :, None]*dist), "distance_m": dist, "model": "straight-line geometric optics; not GR ray tracing"}

    @staticmethod
    def attenuate_intensity(intensity, absorption_coefficient_m_inv, distance_m):
        I, a = np.asarray(intensity, float), np.asarray(absorption_coefficient_m_inv, float)
        if np.any(I < 0) or np.any(a < 0) or distance_m < 0: raise ValueError("Intensity, absorption and distance must be nonnegative.")
        return I*np.exp(-np.clip(a*distance_m, 0, 700))

    @staticmethod
    def radiation_pressure(energy_flux_W_m2, absorption=True):
        f = np.asarray(energy_flux_W_m2, float)
        if np.any(f < 0): raise ValueError("Flux cannot be negative.")
        return (1 if absorption else 2)*f/C_LIGHT

    @staticmethod
    def photon_momentum(wavelength_m):
        w = np.asarray(wavelength_m, float)
        if np.any(w <= 0): raise ValueError("Wavelength must be positive.")
        return H_PLANCK/w

    @staticmethod
    def inverse_square_field(luminosity_W, positions, source_position=(0, 0, 0), minimum_distance_m=1.):
        p = np.asarray(positions, float); delta = p-np.asarray(source_position, float); r = np.maximum(np.linalg.norm(delta, axis=-1), minimum_distance_m)
        return luminosity_W/(4*np.pi*r**2), delta/r[..., None]


class ParticleRenderer:
    def __init__(self, config=None): self.config = config or SM19Config()
    def prepare(self, dataset, camera):
        if dataset.positions is None: return []
        projected, valid = camera.project(dataset.positions, self.config.width, self.config.height)
        out = []
        for i in np.flatnonzero(valid):
            value = None if dataset.values is None else float(np.asarray(dataset.values[i]).reshape(-1)[0])
            out.append({"x": float(projected[i, 0]), "y": float(projected[i, 1]), "depth": float(projected[i, 2]), "value": value, "name": dataset.names[i] if dataset.names else None})
        return out


class TrajectoryRenderer:
    @staticmethod
    def project_trajectory(trajectory, camera, width=1280, height=720):
        return camera.project(np.asarray(trajectory, float), width, height)


class FieldRenderer:
    @staticmethod
    def vector_field(positions, vectors, grid_size=30, scale=1.):
        p, v = np.asarray(positions, float), np.asarray(vectors, float)
        if len(p) != len(v) or not len(p): raise ValueError("Equal nonempty positions/vectors required.")
        xmin, ymin = p[:, :2].min(axis=0); xmax, ymax = p[:, :2].max(axis=0)
        x = np.linspace(xmin-max((xmax-xmin)*.15, 1e-6), xmax+max((xmax-xmin)*.15, 1e-6), grid_size)
        y = np.linspace(ymin-max((ymax-ymin)*.15, 1e-6), ymax+max((ymax-ymin)*.15, 1e-6), grid_size)
        xx, yy = np.meshgrid(x, y); vx, vy = np.zeros_like(xx), np.zeros_like(yy)
        for pos, vec in zip(p, v):
            dx, dy = xx-pos[0], yy-pos[1]; d2 = dx*dx+dy*dy+1e-8
            vx += scale*vec[0]/d2; vy += scale*vec[1]/d2
        return xx, yy, vx, vy


class FrameBuffer:
    def __init__(self, width=1280, height=720, background=(5, 7, 12)):
        self.width, self.height, self.background = width, height, background
        self.array = np.zeros((height, width, 3), np.uint8); self.clear()
    def clear(self): self.array[...] = self.background
    def set_array(self, array):
        a = np.asarray(array)
        if a.ndim != 3 or a.shape[-1] not in (3, 4): raise ValueError("Expected H x W x 3/4 image.")
        if np.issubdtype(a.dtype, np.floating):
            a = np.nan_to_num(a, nan=0, posinf=1, neginf=0)
            if a.max(initial=0) <= 1: a = a*255
        self.array = np.clip(a[..., :3], 0, 255).astype(np.uint8); self.height, self.width = self.array.shape[:2]
    def get_array(self): return self.array.copy()


class SM19RenderEngine:
    def __init__(self, config=None):
        self.config = config or SM19Config()
        self.camera = Camera3D(self.config.camera_distance, self.config.camera_scale, self.config.near_plane)
        self.particles = ParticleRenderer(self.config); self.trajectories = TrajectoryRenderer()
        self.framebuffer = FrameBuffer(self.config.width, self.config.height, self.config.background)
        self.dataset = ScientificDataset(); self.trajectory = None; self.running = False
    def load_dataset(self, dataset):
        if not isinstance(dataset, ScientificDataset): raise TypeError("Expected ScientificDataset")
        self.dataset = dataset; return self
    def load_trajectory(self, trajectory):
        a = np.asarray(trajectory, float)
        if a.ndim != 2 or a.shape[1] != 3: raise ValueError("Trajectory must have shape (N,3)")
        self.trajectory = a; return self
    def render_particles(self): return self.particles.prepare(self.dataset, self.camera)
    def render_trajectory(self):
        return None if self.trajectory is None else self.trajectories.project_trajectory(self.trajectory, self.camera, self.config.width, self.config.height)
    def render_array(self, array): self.framebuffer.set_array(array); return self.framebuffer.get_array()
    def save_array_image(self, array, path):
        a = np.asarray(array)
        if np.issubdtype(a.dtype, np.floating):
            a = np.nan_to_num(a, nan=0, posinf=1, neginf=0)
            if a.max(initial=0) <= 1: a = a*255
        a = np.clip(a, 0, 255).astype(np.uint8); path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if MATPLOTLIB_AVAILABLE: plt.imsave(path, a); return path
        try:
            from PIL import Image
            Image.fromarray(a).save(path); return path
        except ImportError as e: raise RuntimeError("Install matplotlib or Pillow to save images") from e
    def show_array(self, array, title="SM19 scientific visualization", cmap=None, colorbar=False, xlabel=None, ylabel=None):
        if not MATPLOTLIB_AVAILABLE: raise RuntimeError("Install matplotlib")
        a = np.asarray(array); fig, ax = plt.subplots(figsize=(10, 6))
        if a.ndim == 3: ax.imshow(np.clip(a, 0, 1))
        else:
            im = ax.imshow(a, origin="lower", cmap=cmap or "inferno")
            if colorbar: fig.colorbar(im, ax=ax)
        ax.set_title(title)
        if xlabel: ax.set_xlabel(xlabel)
        if ylabel: ax.set_ylabel(ylabel)
        fig.tight_layout(); plt.show(); return fig, ax


class SM19AstroAdapter:
    @staticmethod
    def from_nbody_result(result, body_names=None):
        if "position" not in result: raise KeyError("N-body result requires 'position'")
        return ScientificDataset(positions=result["position"], values=result.get("mass"), velocities=result.get("velocity"), names=body_names)
    @staticmethod
    def trajectory_from_nbody(result, body_index=0):
        if "position_history" not in result: raise KeyError("Result requires 'position_history'")
        h = np.asarray(result["position_history"], float)
        if h.ndim == 3:
            if not 0 <= body_index < h.shape[1]: raise IndexError("body_index out of range")
            return h[:, body_index, :]
        if h.ndim == 2 and h.shape[1] == 3: return h
        raise ValueError("Unsupported position_history dimensions")


class SM19Diagnostics:
    @staticmethod
    def dataset_report(dataset):
        n = 0 if dataset.positions is None else len(dataset.positions)
        r = {"particle_count": n, "has_values": dataset.values is not None, "has_velocities": dataset.velocities is not None, "has_names": dataset.names is not None}
        if n:
            lo, hi = dataset.bounds(); r.update(center=dataset.center().tolist(), bounds_min=lo.tolist(), bounds_max=hi.tolist())
        return r
    @staticmethod
    def benchmark(function, *args, **kwargs):
        t = time.perf_counter(); value = function(*args, **kwargs)
        return {"elapsed_seconds": time.perf_counter()-t, "result": value}
    @staticmethod
    def physics_check():
        t = float(BlackbodyPhysics.temperature_from_luminosity(L_SUN, R_SUN))
        L = float(BlackbodyPhysics.luminosity(R_SUN, t))
        return {"solar_temperature_K": t, "surface_flux_W_m2": float(BlackbodyPhysics.bolometric_flux(t)), "solar_radius_luminosity_W": L, "reference_solar_luminosity_W": L_SUN, "relative_luminosity_difference": (L-L_SUN)/L_SUN, "wien_peak_nm": float(BlackbodyPhysics.wien_peak_wavelength(t)*1e9)}


# --------------------- Optional AI integrations ---------------------
class AnjayAIClient:
    """Uses an actual OpenAI-compatible chat endpoint when configured."""
    def __init__(self, base_url=None, api_key=None, model=None, timeout=90):
        self.base_url = (base_url or os.getenv("ANJAY_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.getenv("ANJAY_API_KEY", "")
        self.model = model or os.getenv("ANJAY_MODEL", "")
        self.timeout = timeout

    @property
    def configured(self): return bool(self.base_url and self.api_key and self.model)

    def chat(self, messages, temperature=0.2):
        if not self.configured:
            raise RuntimeError("AI chat is not configured. Set ANJAY_BASE_URL, ANJAY_API_KEY and ANJAY_MODEL to your provider's OpenAI-compatible values.")
        url = self.base_url + "/chat/completions"
        payload = json.dumps({"model": self.model, "messages": messages, "temperature": temperature}).encode()
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response: data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:2000]
            raise RuntimeError(f"AI provider HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e: raise RuntimeError(f"AI provider connection failed: {e}") from e
        try: return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e: raise RuntimeError("Provider response did not contain choices[0].message.content") from e

    def interpret(self, prompt, available_modules=None, context=None):
        system = """You are the scientific request interpreter for SM19, a scientific astrophysics computation and rendering module. Interpret the user's natural-language request. Return ONLY valid JSON with keys: action, mode, parameters, image_prompt, assumptions, clarification_needed, clarification_question, physics_notes. action must be one of compute, visualize, generate_image, clarify. mode should be an executable SM19 mode when applicable: blackbody_spectrum, thermal_map, stellar_disk, stellar_temperature, stellar_luminosity, radiative_flux, gravity_field, radiation_rays, equation_surface, rotating_star_animation, solar_system, nebula_model, nebula_video, schwarzschild_black_hole_image, schwarzschild_black_hole_video, black_hole_accretion_video, black_hole_particle_video, nasa_black_hole_video, autonomous_image, nasa_search, nasa_apod, jpl_horizons_vectors, or describe. Route nebula/Eagle Nebula/Pillars of Creation image requests to the local nebula_model. The nebula_model must generate pixels from its own synthetic 3-D density, temperature, ionization, emissivity, dust extinction, and line-of-sight radiative-transfer equations. Never fetch, insert, trace, or reuse NASA/ESA images or videos for locally generated images or animations. State that unknown geometry, abundances, density normalization, and boundary conditions are model assumptions. Route requests to create a realistic black-hole image/video locally to schwarzschild_black_hole_image or schwarzschild_black_hole_video; use local ray integration and synthetic emission, not external media. Use archival-media retrieval only when the user directly asks for an original published item. Do not choose describe for a request that calls for a calculation or render. State assumptions and model limits; do not claim GRMHD when the thin-disk model is used. parameters must contain explicit numeric values with SI units where applicable. Do not invent scientific data. Use known constants and label assumptions. If the user asks for an artistic concept image, image_prompt can be used with an image model; do not claim that it is a physics simulation. Ask one clarification only if ambiguity materially changes the result. Do not include markdown fences."""
        user = {"request": prompt, "available_physics_modules": available_modules or [], "context": context or {}, "supported_modes": ["render_scientific_data", "render_scientific_data_video", "blackbody_spectrum", "thermal_map", "stellar_disk", "stellar_temperature", "stellar_luminosity", "radiative_flux", "gravity_field", "radiation_rays", "equation_surface", "rotating_star_animation", "solar_system", "nebula_model", "nebula_video", "nasa_supernova_time_lapse", "nasa_kepler_supernova_lifecycle", "horsehead_nebula", "schwarzschild_black_hole_image", "schwarzschild_black_hole_video", "black_hole_accretion_video", "nasa_black_hole_video", "autonomous_image", "nasa_search", "nasa_apod", "jpl_horizons_vectors"]}
        system += ("\nThe available module catalog includes the user's local SM1-SM18 and SM20 engines. "
                   "Use mode sm_engine_call only when the user explicitly names an SM engine or the requested "
                   "calculation clearly matches a catalogued method. Set engine_number, export_name, method_name, "
                   "and valid arguments from the catalog. Do not call unrelated engines just to decorate a render.")
        user["supported_modes"].extend(["scientific_wave_spectrum", "sm_engine_catalog", "sm_engine_call"])
        raw = self.chat([{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, default=str)}])
        try:
            text = raw.strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
            result = json.loads(text)
        except json.JSONDecodeError as e: raise RuntimeError("AI returned non-JSON scene plan: " + raw[:1000]) from e
        if not isinstance(result, dict): raise RuntimeError("AI scene plan must be a JSON object")
        result.setdefault("parameters", {}); result.setdefault("assumptions", []); result.setdefault("physics_notes", [])
        return result


class SM19ModuleRegistry:
    """Discovers installed SM modules without hardcoding their physics formulas."""
    DEFAULT_MODULES = ("science_engine", "science_engine_gpu", "SM2", "SM3GPU", "SM4", "SM5", "SM6", "SM9", "SM14", "SM20", "physics_engine", "physics_models")
    def __init__(self, module_names=None):
        env = [x.strip() for x in os.getenv("ANJAY_SM_MODULES", "").split(",") if x.strip()]
        self.module_names = list(dict.fromkeys(list(module_names or []) + env + list(self.DEFAULT_MODULES)))
        self.modules = {}; self.errors = {}
        for name in self.module_names:
            try: self.modules[name] = importlib.import_module(name)
            except Exception as e: self.errors[name] = f"{type(e).__name__}: {e}"

    def report(self):
        return {"loaded": list(self.modules), "unavailable": self.errors}

    def public_capabilities(self):
        result = []
        for name, mod in self.modules.items():
            classes, functions = [], []
            for attr_name in dir(mod):
                if attr_name.startswith("_"): continue
                try: obj = getattr(mod, attr_name)
                except Exception: continue
                if isinstance(obj, type): classes.append(attr_name)
                elif callable(obj): functions.append(attr_name)
            result.append({"module": name, "classes": classes[:100], "functions": functions[:150]})
        # Add the separately stored SM1-SM18/SM20 engines to the interpreter
        # context without importing or executing every optional module.
        try:
            catalog = _sm19_engine_fabric().catalog()
            result.append({"module": "Anjay SM engine fabric",
                           "engines": catalog.get("engines", [])})
        except Exception as exc:
            result.append({"module": "Anjay SM engine fabric",
                           "catalog_error": f"{type(exc).__name__}: {exc}"})
        return result

    def call(self, module_name, function_name, *args, **kwargs):
        if module_name not in self.modules: raise KeyError(f"Module not loaded: {module_name}")
        fn = getattr(self.modules[module_name], function_name, None)
        if not callable(fn): raise KeyError(f"Callable not found: {module_name}.{function_name}")
        return fn(*args, **kwargs)


# ---------------- Independent SM1-SM18 + SM20 engine fabric ----------------
# The source modules remain separate files. They are imported lazily and only
# when a caller explicitly selects an SM engine mode; AI prompts never invoke
# arbitrary module methods. Set ANJAY_SM_ENGINE_DIR to override discovery.
SM19_ENGINE_FILES = {
    1: "sm1.py", 2: "sm2.py", 3: "sm3gpu.py", 4: "sm4.py",
    5: "sm5.py", 6: "sm6.py", 7: "sm7.py", 8: "sm8.py",
    9: "sm9.py", 10: "sm10.py", 11: "sm11.py", 12: "sm12.py",
    13: "sm13.py", 14: "sm14.py", 15: "sm15.py", 16: "sm16.py",
    17: "sm17.py", 18: "sm18.py", 20: "sm20.py",
}
SM19_ENGINE_PRIMARY_CLASSES = {
    1: "AnjayExtremeEngine", 2: "AutoComputeEngine",
    3: "ExtremeAstrophysicsEngine", 4: "RelativisticAstrophysicsEngine",
    5: "NumericalGeneralRelativityEngine", 6: "RelativisticHydrodynamicsEngine",
    7: "AdvancedRelativisticAstrophysicsEngine", 8: "StellarEvolutionModule",
    9: "SpectralRadiationEngine", 10: "PlasmaPhysicsEngine", 11: "CosmologyModule",
    12: "QuantumMechanicsEngine", 13: "SM13", 14: "SM14",
    15: "SM15ExtremeCompute", 16: "SM16ExtremeFieldEngine",
    17: "SM17ExtremeAstroEngine", 18: "SM18ExtremeQuantumEngine",
    20: "SM20SimulationEngine",
}

class SM19EngineFabric:
    """Lazy, explicit access to the independent SM engine modules."""
    def __init__(self, engine_dir=None):
        import importlib.util
        self._util = importlib.util
        explicit = engine_dir or os.getenv("ANJAY_SM_ENGINE_DIR")
        if explicit:
            self.search_dirs = [Path(explicit).expanduser()]
        else:
            script_dir = Path(__file__).resolve().parent
            downloads = Path.home() / "Downloads"
            self.search_dirs = [
                script_dir, script_dir / "SM19_modules", downloads,
                downloads / "Anjay_SM19_Integrated_Rebuild_PRE_RELEASE" / "SM19_Rebuild",
            ]
        unique = []
        seen = set()
        for folder in self.search_dirs:
            key = str(folder.resolve())
            if key not in seen:
                unique.append(folder)
                seen.add(key)
        self.search_dirs = unique
        self.paths = {n: self._find_file(name) for n, name in SM19_ENGINE_FILES.items()}
        self.modules = {}
        self.errors = {}

    def _find_file(self, filename):
        for folder in self.search_dirs:
            candidate = folder / filename
            if candidate.is_file():
                return candidate.resolve()
        return None

    def catalog(self):
        """Inspect every installed SM source for its primary public API without importing it."""
        import ast
        engines = []
        for number, filename in SM19_ENGINE_FILES.items():
            path = self.paths.get(number)
            row = {"engine": int(number), "filename": filename,
                   "primary_class": SM19_ENGINE_PRIMARY_CLASSES.get(number),
                   "path": str(path) if path else None, "available": bool(path)}
            if path is None:
                row["status"] = "missing"
                engines.append(row)
                continue
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(source, filename=str(path))
                primary = next((node for node in tree.body
                                if isinstance(node, ast.ClassDef)
                                and node.name == SM19_ENGINE_PRIMARY_CLASSES.get(number)), None)
                row["status"] = "ready" if primary is not None else "primary_class_missing"
                row["module_doc"] = ast.get_docstring(tree)
                row["primary_doc"] = ast.get_docstring(primary) if primary else None
                row["methods"] = []
                if primary:
                    for node in primary.body:
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                            row["methods"].append({
                                "name": node.name,
                                "signature": "(" + ast.unparse(node.args) + ")",
                                "doc": ast.get_docstring(node),
                            })
            except Exception as exc:
                row["status"] = "catalog_error"
                row["error"] = f"{type(exc).__name__}: {exc}"
            engines.append(row)
        return {"status": "success" if all(e.get("status") == "ready" for e in engines) else "partial",
                "expected_count": len(SM19_ENGINE_FILES),
                "ready_count": sum(e.get("status") == "ready" for e in engines),
                "engines": engines,
                "note": "Static API catalog only; engines are imported lazily when explicitly called."}

    def load(self, number):
        number = int(number)
        if number not in SM19_ENGINE_FILES:
            raise ValueError("SM engine number must be 1-18 or 20")
        if number in self.modules:
            return self.modules[number]
        path = self.paths.get(number)
        if path is None:
            self.errors[number] = f"missing module: {SM19_ENGINE_FILES[number]}"
            raise FileNotFoundError(self.errors[number])
        module_name = f"anjay_sm19_engine_{number}"
        try:
            spec = self._util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot create import loader for {path}")
            module = self._util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            self.modules[number] = module
            self.errors.pop(number, None)
            return module
        except Exception as exc:
            sys.modules.pop(module_name, None)
            self.errors[number] = f"{type(exc).__name__}: {exc}"
            raise RuntimeError(f"SM{number} import failed: {self.errors[number]}") from exc

    def status(self, load_all=False):
        if load_all:
            for number in SM19_ENGINE_FILES:
                try:
                    self.load(number)
                except Exception:
                    pass
        return {
            "status": "success" if not self.errors and all(self.paths.values()) else "partial",
            "expected_count": len(SM19_ENGINE_FILES),
            "available_files": {n: str(p) if p else None for n, p in self.paths.items()},
            "loaded": sorted(self.modules), "loaded_count": len(self.modules),
            "pending": [n for n, p in self.paths.items() if p and n not in self.modules],
            "missing": [n for n, p in self.paths.items() if p is None],
            "errors": dict(self.errors),
            "lazy_loading": True,
        }

    def describe(self, number):
        module = self.load(number)
        local_classes, local_functions, singleton_exports = [], [], []
        for name, value in vars(module).items():
            if name.startswith("_"):
                continue
            if name.startswith("ANJAY_"):
                singleton_exports.append(name)
            elif isinstance(value, type) and getattr(value, "__module__", None) == module.__name__:
                local_classes.append(name)
            elif callable(value) and getattr(value, "__module__", None) == module.__name__:
                local_functions.append(name)
        return {"status": "success", "engine": int(number),
                "source": str(self.paths[int(number)]), "classes": local_classes,
                "functions": local_functions, "singletons": singleton_exports,
                "primary_class": SM19_ENGINE_PRIMARY_CLASSES.get(int(number))}

    def _export(self, number, export_name=None):
        module = self.load(number)
        name = export_name or SM19_ENGINE_PRIMARY_CLASSES.get(int(number))
        if not name:
            candidates = sorted(k for k in vars(module) if k.startswith("ANJAY_") and not k.startswith("__"))
            if len(candidates) == 1:
                name = candidates[0]
            else:
                raise ValueError(f"SM{number} needs an explicit export_name; available exports: {candidates}")
        if name.startswith("_") or not hasattr(module, name):
            raise AttributeError(f"SM{number} has no public export {name!r}")
        value = getattr(module, name)
        if not (name.startswith("ANJAY_") or getattr(value, "__module__", None) == module.__name__):
            raise ValueError(f"SM{number}.{name} is imported from another package and is not an engine export")
        return value

    def call(self, number, export_name, method_name, *, constructor_args=(), constructor_kwargs=None,
             method_args=(), method_kwargs=None):
        if not method_name or str(method_name).startswith("_"):
            raise ValueError("method_name must name a public method")
        value = self._export(number, export_name)
        if isinstance(value, type):
            value = value(*(constructor_args or ()), **(constructor_kwargs or {}))
            method = getattr(value, method_name, None)
            if not callable(method):
                raise AttributeError(f"{export_name or type(value).__name__}.{method_name} is not callable")
            result = method(*(method_args or ()), **(method_kwargs or {}))
        elif callable(value) and getattr(value, "__module__", None) == self.load(number).__name__:
            if method_name not in ("__call__", export_name, "run"):
                raise AttributeError(f"{export_name} is a function export; use method_name={export_name!r} to invoke it")
            result = value(*(method_args or ()), **(method_kwargs or {}))
        else:
            method = getattr(value, method_name, None)
            if not callable(method):
                raise AttributeError(f"{export_name or type(value).__name__}.{method_name} is not callable")
            result = method(*(method_args or ()), **(method_kwargs or {}))
        return {"status": "success", "engine": int(number),
                "export": export_name or getattr(value, "__class__", type(value)).__name__,
                "method": method_name, "source": str(self.paths[int(number)]), "result": result}

    def self_test(self, number):
        module = self.load(number)
        candidates = [name for name, value in vars(module).items()
                      if callable(value) and not name.startswith("_")
                      and getattr(value, "__module__", None) == module.__name__
                      and (name.lower().endswith("self_test") or name.lower().endswith("selftest"))]
        if not candidates:
            return {"status": "unavailable", "engine": int(number),
                    "reason": "module has no zero-argument public self-test", "candidates": []}
        name = sorted(candidates)[0]
        try:
            result = getattr(module, name)()
            return {"status": "success", "engine": int(number), "test": name, "result": result}
        except Exception as exc:
            return {"status": "error", "engine": int(number), "test": name,
                    "error_type": type(exc).__name__, "error": str(exc)}

_SM19_EXTERNAL_ENGINE_FABRIC = None

def _sm19_engine_fabric(engine_dir=None):
    global _SM19_EXTERNAL_ENGINE_FABRIC
    if engine_dir:
        return SM19EngineFabric(engine_dir)
    if _SM19_EXTERNAL_ENGINE_FABRIC is None:
        _SM19_EXTERNAL_ENGINE_FABRIC = SM19EngineFabric()
    return _SM19_EXTERNAL_ENGINE_FABRIC

def sm19_engine_status(load_all=False, engine_dir=None):
    return _sm19_engine_fabric(engine_dir).status(load_all=bool(load_all))

def sm19_engine_catalog(engine_dir=None):
    return _sm19_engine_fabric(engine_dir).catalog()

def sm19_engine_describe(engine_number, engine_dir=None):
    return _sm19_engine_fabric(engine_dir).describe(engine_number)

def sm19_engine_call(engine_number, export_name, method_name, *, constructor_args=(),
                     constructor_kwargs=None, method_args=(), method_kwargs=None, engine_dir=None):
    return _sm19_engine_fabric(engine_dir).call(
        engine_number, export_name, method_name, constructor_args=constructor_args,
        constructor_kwargs=constructor_kwargs, method_args=method_args,
        method_kwargs=method_kwargs)

def sm19_engine_self_test(engine_number, engine_dir=None):
    return _sm19_engine_fabric(engine_dir).self_test(engine_number)


class SM19ImageBackend:
    """Optional OpenAI-compatible image-generation API; no fake image fallback."""
    def __init__(self, endpoint=None, api_key=None, model=None, timeout=180):
        self.endpoint = endpoint or os.getenv("ANJAY_IMAGE_ENDPOINT", "")
        self.api_key = api_key or os.getenv("ANJAY_API_KEY", "")
        self.model = model or os.getenv("ANJAY_IMAGE_MODEL", "")
        self.timeout = timeout

    @property
    def configured(self): return bool(self.endpoint and self.api_key and self.model)

    def generate(self, prompt, size="1024x1024", output_dir="sm19_output"):
        if not self.configured:
            raise RuntimeError("Image generation is not configured. Set ANJAY_IMAGE_ENDPOINT, ANJAY_API_KEY and ANJAY_IMAGE_MODEL for a compatible image API. SM19 will not fabricate an AI image.")
        payload = json.dumps({"model": self.model, "prompt": prompt, "size": size, "n": 1}).encode()
        req = urllib.request.Request(self.endpoint, data=payload, headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response: data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Image provider HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:2000]}") from e
        except urllib.error.URLError as e: raise RuntimeError(f"Image provider connection failed: {e}") from e
        items = data.get("data") or []
        if not items: raise RuntimeError("Image API response contained no data item")
        item = items[0]; out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        if item.get("b64_json"):
            dest = out / f"sm19_ai_{int(time.time())}.png"
            dest.write_bytes(base64.b64decode(item["b64_json"]))
            return {"status": "success", "path": str(dest.resolve()), "backend": self.model, "prompt": prompt}
        if item.get("url"):
            return {"status": "success", "url": item["url"], "backend": self.model, "prompt": prompt, "note": "Image hosted by provider; not downloaded."}
        raise RuntimeError("Image response contained neither b64_json nor url")


# ----------------------- Gaia BH1 render test -----------------------
def render_gaia_bh1_video(config=None, frames=96, n_particles=1200, output_path=None, preview=True):
    """Render a labelled SM19 test video for Gaia BH1.

    Uses the measured black-hole mass to derive SI scales and a dimensionless
    Newtonian test-particle integration at radii >= 12 gravitational radii.
    The particle cloud is an explicitly hypothetical test scene, NOT observed
    material around Gaia BH1. The shadow/ring are a scale-correct Schwarzschild
    illustration; this function does not perform GR photon ray tracing.
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Install matplotlib: pip install matplotlib")
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Video output needs imageio and imageio-ffmpeg: pip install imageio imageio-ffmpeg") from exc

    cfg = config or SM19Config(width=1280, height=720, fps=24, output_dir="sm19_output")
    width, height, fps = int(cfg.width), int(cfg.height), int(cfg.fps)
    frames, n_particles = int(frames), int(n_particles)
    if width < 320 or height < 180 or fps < 1 or frames < 2 or n_particles < 100:
        raise ValueError("Use width>=320, height>=180, fps>=1, frames>=2, n_particles>=100")

    mass_solar = 9.27  # Gaia BH1 published observational estimate; approximate
    mass_kg = mass_solar * M_SUN
    rg_m = G_NEWTON * mass_kg / C_LIGHT**2
    rs_m = 2.0 * rg_m
    photon_sphere_m = 3.0 * rg_m
    critical_b_m = 3.0 * math.sqrt(3.0) * rg_m
    time_unit_s = G_NEWTON * mass_kg / C_LIGHT**3

    out = Path(output_path or cfg.output_dir) 
    if out.suffix.lower() != ".mp4":
        out.mkdir(parents=True, exist_ok=True)
        out = out / "gaia_bh1_sm19_test_720p.mp4"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.random_seed)
    # Coordinates are in r_g units. Stay outside 12 r_g where Newtonian
    # test-particle motion is a more defensible approximation than near-horizon.
    radii = rng.uniform(14.0, 58.0, n_particles)
    angles = rng.uniform(0, 2*np.pi, n_particles)
    pos = np.zeros((n_particles, 3), dtype=np.float64)
    pos[:, 0] = radii * np.cos(angles)
    pos[:, 1] = radii * np.sin(angles)
    pos[:, 2] = rng.normal(0, 0.09, n_particles) * radii
    rr = np.linalg.norm(pos, axis=1)
    speed = np.sqrt(1.0 / rr)
    vel = np.zeros_like(pos)
    vel[:, 0] = -speed * np.sin(angles)
    vel[:, 1] = speed * np.cos(angles)
    vel += rng.normal(0, 0.012, vel.shape)

    # Background stars fixed in camera space.
    star_x = rng.integers(0, width, 700)
    star_y = rng.integers(0, height, 700)
    star_b = rng.integers(55, 170, 700)
    # Map 100 r_g to about 0.44 image heights. This is a framing choice,
    # not an angular-size claim for Gaia BH1 as seen from Earth.
    scale = height * 0.0044
    center_x, center_y = width // 2, height // 2
    horizon_px = max(2, int((rs_m / rg_m) * scale / 2.0))
    shadow_px = max(2, int((critical_b_m / rg_m) * scale))
    dt = 0.10
    substeps = 3

    def accel(q):
        r2 = np.sum(q*q, axis=1).clip(1e-6)
        return -q / (r2**1.5)[:, None]

    def draw_frame(frame):
        nonlocal pos, vel
        for _ in range(substeps):
            a0 = accel(pos)
            vel += 0.5 * dt * a0
            pos += dt * vel
            vel += 0.5 * dt * accel(pos)
            # Remove numerical outliers and respawn at the outer edge as
            # incoming test particles; this is a visualization boundary condition.
            rnow = np.linalg.norm(pos, axis=1)
            bad = (rnow < 8.0) | (rnow > 90.0) | (~np.isfinite(rnow))
            if np.any(bad):
                k = int(bad.sum())
                ang = rng.uniform(0, 2*np.pi, k)
                rad = rng.uniform(42, 58, k)
                pos[bad] = 0
                pos[bad, 0] = rad*np.cos(ang)
                pos[bad, 1] = rad*np.sin(ang)
                vel[bad] = 0
                vv = np.sqrt(1/rad)
                vel[bad, 0] = -vv*np.sin(ang)
                vel[bad, 1] = vv*np.cos(ang)

        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:] = (3, 5, 13)
        image[star_y, star_x] = np.stack((star_b//2, star_b//2, star_b), axis=1)

        # A sparse, cool-toned hypothetical test-particle population. Gaia BH1
        # is dormant; this is deliberately not represented as observed dust.
        # Inclined projection gives depth cues without asserting an actual disk.
        px = center_x + (pos[:, 0] - 0.24*pos[:, 2]) * scale
        py = center_y - (0.52*pos[:, 1] + 0.14*pos[:, 2]) * scale
        ix, iy = px.astype(int), py.astype(int)
        good = (ix >= 1) & (ix < width-1) & (iy >= 1) & (iy < height-1)
        dist = np.linalg.norm(pos, axis=1)
        for j in np.where(good)[0]:
            # Relative brightness is a display mapping, not a predicted flux.
            near = max(0.0, min(1.0, (60.0-dist[j])/52.0))
            col = (int(45+75*near), int(75+100*near), int(105+135*near))
            image[iy[j], ix[j]] = np.maximum(image[iy[j], ix[j]], col)
            if dist[j] < 24:
                image[iy[j], ix[j]-1:ix[j]+2] = np.maximum(image[iy[j], ix[j]-1:ix[j]+2], np.array(col)//3)

        # The critical impact parameter is the Schwarzschild shadow scale.
        # Glow is only a display aid, not a simulated emitting photon ring.
        yy, xx = np.ogrid[:height, :width]
        d = np.sqrt((xx-center_x)**2 + (yy-center_y)**2)
        halo = np.exp(-((d-(shadow_px+2))/3.0)**2)
        image[..., 0] = np.maximum(image[..., 0], (halo*65).astype(np.uint8))
        image[..., 1] = np.maximum(image[..., 1], (halo*95).astype(np.uint8))
        image[..., 2] = np.maximum(image[..., 2], (halo*145).astype(np.uint8))
        image[d <= horizon_px] = (0, 0, 0)
        # Small title/legend using Matplotlib only when drawing output frame.
        return image

    writer = imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8,
                                macro_block_size=16, pixelformat="yuv420p")
    try:
        for i in range(frames):
            writer.append_data(draw_frame(i))
    finally:
        writer.close()

    result = {
        "status": "success", "mode": "gaia_bh1_video", "path": str(out.resolve()),
        "resolution": [width, height], "fps": fps, "frames": frames,
        "duration_seconds": frames/fps, "black_hole_mass_solar": mass_solar,
        "gravitational_radius_m": rg_m, "schwarzschild_radius_km": rs_m/1000,
        "photon_sphere_radius_km": photon_sphere_m/1000,
        "critical_impact_parameter_km": critical_b_m/1000,
        "gravitational_time_unit_seconds": time_unit_s,
        "particles": n_particles,
        "physics": "Newtonian test-particle orbits at >=12 gravitational radii; Schwarzschild shadow scale only",
        "limitations": ["Gaia BH1 is dormant; nearby particles are hypothetical test particles, not observed matter.",
                        "No relativistic photon-geodesic integration, gas hydrodynamics, or radiative transfer.",
                        "Camera framing and particle brightness are visualization choices, not Earth-view observables."],
    }
    if preview:
        try:
            from IPython.display import Video, display
            display(Video(str(out), embed=True, width=min(width, 900)))
        except Exception:
            pass
    return result


# ----------------------- supermassive black-hole video -----------------------
def render_supermassive_black_hole_video(
        output_path=None, mass_solar=1.0e8, width=1920, height=1080,
        fps=24, frames=240, n_particles=4200, simulation_days=6.0,
        seed=19, config=None):
    """Render a local, physically guided SMBH accretion-disk animation.

    Particle phases follow circular orbits in the Paczynski-Wiita potential;
    a small prescribed inward drift represents unresolved accretion. The disk
    emission, thickness, and camera projection are visual models. This is not
    GRMHD, radiative transfer, or a prediction of an observed black hole.
    """
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError as exc:
        raise RuntimeError(
            "SMBH MP4 rendering requires Pillow, imageio and imageio-ffmpeg: "
            "pip install pillow imageio imageio-ffmpeg"
        ) from exc

    mass_solar = float(mass_solar)
    width, height = int(width), int(height)
    fps, frames, n_particles = int(fps), int(frames), int(n_particles)
    simulation_days = float(simulation_days)
    if mass_solar <= 0 or simulation_days <= 0:
        raise ValueError("mass_solar and simulation_days must be positive")
    if width < 320 or height < 180 or fps < 1 or frames < 2 or n_particles < 100:
        raise ValueError("Require width>=320, height>=180, fps>=1, frames>=2, n_particles>=100")
    if frames > 2400 or n_particles > 50000:
        raise ValueError("For practical local rendering, frames must be <=2400 and particles <=50000")

    cfg = config or SM19Config()
    out = Path(output_path or (Path(cfg.output_dir) / "supermassive_black_hole_1080p.mp4"))
    if out.suffix.lower() != ".mp4":
        raise ValueError("Video output_path must end in .mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    mass_kg = mass_solar * M_SUN
    rg_m = G_NEWTON * mass_kg / C_LIGHT**2
    rs_m = 2.0 * rg_m
    tg_s = G_NEWTON * mass_kg / C_LIGHT**3
    rin_rg, rout_rg = 6.2, 60.0
    omega_tg_inner = 1.0 / (math.sqrt(rin_rg) * (rin_rg - 2.0))
    omega_tg_outer = 1.0 / (math.sqrt(rout_rg) * (rout_rg - 2.0))
    period_inner_s = 2.0 * math.pi * tg_s / omega_tg_inner
    period_outer_s = 2.0 * math.pi * tg_s / omega_tg_outer

    rng = np.random.default_rng(int(seed))
    # Draw an approximately disk-like tracer population; these are synthetic
    # gas/dust tracers rather than measured particles or a fluid grid.
    radii0 = rng.uniform(rin_rg, rout_rg, n_particles)
    phase0 = rng.uniform(0.0, 2.0 * math.pi, n_particles)
    is_dust = rng.random(n_particles) < 0.28
    phase_jitter = rng.normal(0.0, 0.035, n_particles)
    omega_tg = 1.0 / (np.sqrt(radii0) * (radii0 - 2.0))
    drift_rate = 0.018 * (10.0 / radii0) ** 1.35  # rg per simulated day
    duration_s = simulation_days * 86400.0

    cx, cy = width * 0.5, height * 0.49
    xscale, yscale = width * 0.43 / rout_rg, height * 0.285 / rout_rg
    yy, xx = np.ogrid[:height, :width]
    xn = (xx - cx) / (width * 0.43)
    yn = (yy - cy) / (height * 0.285)
    screen_r = np.sqrt(xn * xn + yn * yn)

    # Deterministic star field and an illustrative turbulent thermal disk.
    base = np.zeros((height, width, 3), dtype=np.uint8)
    base[:] = (2, 3, 9)
    star_x = rng.integers(0, width, 520)
    star_y = rng.integers(0, height, 520)
    star_b = rng.integers(45, 155, 520)
    base[star_y, star_x, 0] = star_b // 3
    base[star_y, star_x, 1] = star_b // 2
    base[star_y, star_x, 2] = star_b

    disk_mask = (screen_r >= rin_rg / rout_rg) & (screen_r <= 1.0)
    radial = np.maximum(screen_r, rin_rg / rout_rg)
    temp_inner_K = 1.5e5 * (1.0e8 / mass_solar) ** 0.25
    temp_map = temp_inner_K * ((rin_rg / rout_rg) / radial) ** 0.75
    heat = np.clip((temp_map - 18000.0) / max(temp_inner_K - 18000.0, 1.0), 0.0, 1.0)
    turbulence = 0.60 + 0.24 * np.sin(82.0 * screen_r + 2.4 * np.sin(19.0 * xn)) \
                 + 0.16 * np.sin(137.0 * screen_r - 17.0 * yn)
    brightness = np.clip((0.34 + 0.66 * heat) * turbulence, 0.0, 1.0)
    disk = np.zeros_like(base)
    disk[..., 0] = np.clip(112 + 143 * brightness, 0, 255).astype(np.uint8)
    disk[..., 1] = np.clip(23 + 180 * brightness * heat, 0, 255).astype(np.uint8)
    disk[..., 2] = np.clip(8 + 185 * brightness * heat ** 2, 0, 255).astype(np.uint8)
    disk[~disk_mask] = 0
    disk_image = Image.fromarray(disk, "RGB")
    glow = disk_image.filter(ImageFilter.GaussianBlur(radius=max(4, int(height * 0.012))))
    base_image = Image.blend(Image.fromarray(base, "RGB"), glow, 0.42)
    base_image = Image.blend(base_image, disk_image, 0.88)
    base = np.asarray(base_image, dtype=np.uint8).copy()

    shadow_px = max(8, int(height * 0.083))
    ring_px = shadow_px * 1.11
    pixel_r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    shadow = pixel_r <= shadow_px
    ring = np.abs(pixel_r - ring_px) <= max(1.4, height * 0.002)
    # Synthetic gas/dust colors use a temperature-like radial mapping.
    radial_temp = temp_inner_K * (rin_rg / radii0) ** 0.75
    hot = np.clip((radial_temp - 18000.0) / max(temp_inner_K - 18000.0, 1.0), 0.0, 1.0)
    gas_colors = np.stack((170 + 85 * hot, 72 + 178 * hot, 35 + 188 * hot), axis=1)
    dust_colors = np.stack((115 + 115 * hot, 112 + 112 * hot, 155 + 95 * hot), axis=1)
    particle_colors = np.where(is_dust[:, None], dust_colors, gas_colors).clip(0, 255).astype(np.uint8)

    writer = imageio.get_writer(
        str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1,
        pixelformat="yuv420p",
    )
    try:
        for frame_index in range(frames):
            fraction = frame_index / max(frames - 1, 1)
            t_seconds = fraction * duration_s
            t_days = fraction * simulation_days
            radii = np.maximum(rin_rg, radii0 - drift_rate * t_days)
            # Omega from the Paczynski-Wiita pseudo-Newtonian potential:
            # Omega*t_g = 1/(sqrt(r/r_g)*(r/r_g - 2)).
            phase = phase0 + omega_tg * (t_seconds / tg_s) + phase_jitter * np.sin(phase0 + frame_index * 0.13)
            px = np.rint(cx + radii * np.cos(phase) * xscale).astype(np.int32)
            py = np.rint(cy + radii * np.sin(phase) * yscale).astype(np.int32)
            valid = (px >= 2) & (px < width - 2) & (py >= 2) & (py < height - 2)
            valid &= ((px - cx) ** 2 + (py - cy) ** 2) > shadow_px ** 2
            ix, iy = px[valid], py[valid]
            colors = particle_colors[valid]
            # Mild line-of-sight beaming is a display mapping, not a flux
            # prediction; it makes the rotation and depth easier to see.
            beaming = np.clip(0.82 + 0.30 * np.cos(phase[valid]), 0.45, 1.15)
            colors = np.clip(colors.astype(np.float32) * beaming[:, None], 0, 255).astype(np.uint8)
            image = base.copy()
            for channel in range(3):
                np.maximum.at(image[..., channel], (iy, ix), colors[:, channel])
            # A 3-pixel soft point for visibility at 1080p.
            for dx, dy, weight in ((-1, 0, 0.48), (1, 0, 0.48), (0, -1, 0.42), (0, 1, 0.42)):
                x2, y2 = ix + dx, iy + dy
                for channel in range(3):
                    glow_values = (colors[:, channel].astype(np.float32) * weight).astype(np.uint8)
                    np.maximum.at(image[..., channel], (y2, x2), glow_values)
            image[ring] = np.maximum(image[ring], np.array([255, 205, 146], dtype=np.uint8))
            image[shadow] = (0, 0, 0)
            frame_image = Image.fromarray(image, "RGB")
            draw = ImageDraw.Draw(frame_image)
            draw.text((int(width * 0.035), int(height * 0.045)),
                      "SM19  |  SUPERMASSIVE BLACK HOLE", fill=(224, 232, 245))
            draw.text((int(width * 0.035), int(height * 0.080)),
                      f"M = {mass_solar:.2e} solar masses  |  t = {t_days:05.2f} d  |  {n_particles:,} gas/dust tracers",
                      fill=(214, 221, 235))
            draw.text((int(width * 0.035), int(height * 0.112)),
                      "Pseudo-Newtonian orbital model; synthetic emission; illustrative, not GRMHD or an observation",
                      fill=(255, 183, 133))
            writer.append_data(np.asarray(frame_image, dtype=np.uint8))
    finally:
        writer.close()

    return {
        "status": "success", "mode": "black_hole_particle_video",
        "legacy_mode_alias": "black_hole_accretion_video",
        "path": str(out.resolve()), "resolution": [width, height],
        "fps": fps, "frames": frames, "duration_seconds": frames / fps,
        "simulation_days": simulation_days, "mass_solar": mass_solar,
        "mass_kg": mass_kg, "gravitational_radius_m": rg_m,
        "schwarzschild_radius_m": rs_m, "gravitational_time_unit_s": tg_s,
        "orbital_period_at_6_2_rg_s": period_inner_s,
        "orbital_period_at_60_rg_s": period_outer_s,
        "particles": {"total": n_particles, "gas_tracers": int((~is_dust).sum()),
                      "dust_tracers": int(is_dust.sum())},
        "physics": "Numerically animated circular orbits in a Paczynski-Wiita pseudo-Newtonian potential with prescribed slow radial drift.",
        "limitations": [
            "Tracer orbits are test-particle kinematics; gas pressure, magnetic fields, self-gravity, and fluid turbulence are not solved.",
            "Disk brightness, color, thickness, photon ring, and mild beaming are illustrative, not GR ray tracing or radiative transfer.",
            "The scene is locally generated and is not an astronomical observation."
        ],
    }


NASA_SVS_BLACK_HOLE_VIDEO_URL = (
    "https://svs.gsfc.nasa.gov/vis/a010000/a014600/a014619/"
    "2-Orbiting_a_black_hole-HD.mp4"
)


def calculate_m87_black_hole_profile(mass_solar=6.5e9, distance_mpc=16.8,
                                      mass_uncertainty_solar=0.7e9,
                                      radiative_efficiency=0.1):
    """Calculate M87*-scale quantities from adopted observed parameters.

    The mass/distance are empirical inputs; the returned radii, timescales,
    angular shadow scale, and Eddington limits are computed from SI formulas.
    """
    mass_solar = float(mass_solar)
    distance_mpc = float(distance_mpc)
    mass_uncertainty_solar = float(mass_uncertainty_solar)
    eta = float(radiative_efficiency)
    if mass_solar <= 0 or distance_mpc <= 0 or eta <= 0 or eta > 1:
        raise ValueError("Mass, distance, and efficiency must be positive; efficiency must be <= 1")
    mass_kg = mass_solar * M_SUN
    rg_m = G_NEWTON * mass_kg / C_LIGHT**2
    rs_m = 2.0 * rg_m
    tg_s = G_NEWTON * mass_kg / C_LIGHT**3
    distance_m = distance_mpc * 1.0e6 * 3.085677581491367e16
    shadow_diameter_m = 6.0 * math.sqrt(3.0) * rg_m
    shadow_angle_uas = (shadow_diameter_m / distance_m) * (180.0 / math.pi) * 3600.0 * 1.0e6
    l_edd_W = 1.26e31 * mass_solar
    mdot_edd_kg_s = l_edd_W / (eta * C_LIGHT**2)

    def orbital_period_s(radius_rg):
        radius_rg = float(radius_rg)
        if radius_rg < 6.0:
            raise ValueError("Schwarzschild circular-orbit period is only used at r >= 6 r_g")
        return 2.0 * math.pi * tg_s * radius_rg**1.5

    return {
        "object": ("M87* (EHT reference values)"
                   if math.isclose(mass_solar, 6.5e9, rel_tol=0.03)
                   and math.isclose(distance_mpc, 16.8, rel_tol=0.03)
                   else "User-parameterized black hole"),
        "input_parameters": {
            "mass_solar": mass_solar,
            "mass_uncertainty_solar": mass_uncertainty_solar,
            "distance_Mpc": distance_mpc,
            "radiative_efficiency_assumed": eta,
        },
        "calculated": {
            "mass_kg": mass_kg,
            "gravitational_radius_m": rg_m,
            "schwarzschild_radius_m": rs_m,
            "schwarzschild_radius_AU": rs_m / 149597870700.0,
            "gravitational_time_unit_s": tg_s,
            "schwarzschild_shadow_diameter_m": shadow_diameter_m,
            "angular_shadow_diameter_uas": shadow_angle_uas,
            "schwarzschild_circular_orbit_period_at_6_rg_days": orbital_period_s(6.0) / 86400.0,
            "schwarzschild_circular_orbit_period_at_10_rg_days": orbital_period_s(10.0) / 86400.0,
            "eddington_luminosity_W": l_edd_W,
            "eddington_accretion_rate_kg_s_at_assumed_efficiency": mdot_edd_kg_s,
        },
        "units": {
            "mass_kg": "kg", "gravitational_radius_m": "m",
            "schwarzschild_radius_m": "m", "schwarzschild_radius_AU": "AU",
            "gravitational_time_unit_s": "s", "schwarzschild_shadow_diameter_m": "m",
            "angular_shadow_diameter_uas": "microarcseconds",
            "schwarzschild_circular_orbit_period_at_6_rg_days": "days",
            "schwarzschild_circular_orbit_period_at_10_rg_days": "days",
            "eddington_luminosity_W": "W",
            "eddington_accretion_rate_kg_s_at_assumed_efficiency": "kg/s",
        },
        "formulas": {
            "r_g": "G M / c^2",
            "r_s": "2 G M / c^2",
            "t_g": "G M / c^3",
            "Schwarzschild_shadow_diameter": "6 sqrt(3) G M / c^2",
            "circular_orbit_period": "2 pi (G M / c^3) (r / r_g)^(3/2), r >= 6 r_g",
            "Eddington_luminosity": "1.26e31 W * (M / M_sun)",
            "Eddington_accretion_rate": "L_Edd / (eta c^2)",
        },
        "provenance": {
            "mass_reference": ("EHT Collaboration 2019, M87* mass 6.5 +/- 0.7 billion solar masses"
                               if math.isclose(mass_solar, 6.5e9, rel_tol=0.03)
                               else "User-supplied mass parameter"),
            "distance_reference": ("EHT Collaboration 2019, adopted distance 16.8 Mpc"
                                   if math.isclose(distance_mpc, 16.8, rel_tol=0.03)
                                   else "User-supplied distance parameter"),
            "eht_reference_url": "https://arxiv.org/abs/1906.11243",
            "nasa_reference": "NASA reports M87* mass of about 6.5 billion solar masses",
            "nasa_reference_url": "https://www.nasa.gov/missions/spitzer/the-giant-galaxy-around-the-giant-black-hole/",
        },
        "assumptions": [
            "The orbit and shadow calculations use a nonrotating Schwarzschild metric.",
            "The Eddington accretion rate assumes the supplied radiative efficiency; it is not an observed M87* rate.",
            "Mass and distance are calculation inputs, not values inferred from the downloaded movie.",
            "Distance defaults to the EHT M87* reference distance of 16.8 Mpc; override it for another object.",
        ],
    }


def _sm19_optional_engine_instance(number):
    """Load one relevant SM engine on demand; unrelated modules stay unloaded."""
    fabric = _sm19_engine_fabric()
    module = fabric.load(int(number))
    class_name = SM19_ENGINE_PRIMARY_CLASSES[int(number)]
    cls = getattr(module, class_name)
    return cls(), str(fabric.paths[int(number)])


def _sm19_black_hole_engine_report(mass_solar, state):
    """Cross-check the rendered BH with relevant local SM engines and report their outputs."""
    report = {}
    mass_kg = float(mass_solar) * M_SUN
    expected_rs = 2.0 * G_NEWTON * mass_kg / C_LIGHT**2
    if state.get("SM3_schwarzschild_radius_m") is not None:
        report["SM3"] = {
            "status": "used_by_ray_tracer",
            "source": state.get("SM3_source"),
            "schwarzschild_radius_m": float(state["SM3_schwarzschild_radius_m"]),
            "relative_difference_from_SM19": float(
                (state["SM3_schwarzschild_radius_m"] - expected_rs) / expected_rs),
        }
    try:
        engine4, source4 = _sm19_optional_engine_instance(4)
        values4 = engine4.black_hole_report(mass_kg)
        report["SM4"] = {"status": "cross_check", "source": source4, "results": values4}
    except Exception as exc:
        report["SM4"] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
    try:
        engine9, source9 = _sm19_optional_engine_instance(9)
        t_peak = float(np.max(state["temperature_K"]))
        wavelengths = np.array([650e-9, 550e-9, 450e-9], dtype=np.float64)
        sample = np.asarray(engine9.spectrum(wavelengths, max(t_peak, 1.0)), dtype=np.float64)
        report["SM9"] = {
            "status": "used_for_disk_pixel_spectrum",
            "source": source9,
            "peak_disk_temperature_K": t_peak,
            "peak_wavelength_m": float(engine9.peak_wavelength(max(t_peak, 1.0))),
            "local_surface_flux_at_peak_temperature_W_m2": float(engine9.total_flux(max(t_peak, 1.0))),
            "sample_wavelengths_m": wavelengths.tolist(),
            "sample_spectral_radiance_W_m2_sr_m": sample.tolist(),
            "sample_color_order": ["red_650nm", "green_550nm", "blue_450nm"],
        }
    except Exception as exc:
        report["SM9"] = {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
    report["model_scope"] = (
        "SM3 supplies the Schwarzschild length scale used by the ray map; "
        "SM4 independently reports Schwarzschild radius, photon sphere, and ISCO; "
        "SM9 supplies Planck spectral radiance used to color mapped disk pixels. "
        "Other SM modules are catalogued and called for matching domains, not forced into this nonrotating thin-disk scene."
    )
    return report


def _sm19_nebula_plasma_report(electron_density_cm3, temperature_K):
    """Calculate input-consistent plasma diagnostics with SM10; omit unknown-B terms."""
    try:
        engine, source = _sm19_optional_engine_instance(10)
        density_m3 = float(electron_density_cm3) * 1.0e6
        raw = engine.report(density_m3, float(temperature_K), 0.0)
        independent = ("plasma_frequency_rad_s", "plasma_frequency_Hz", "debye_length_m",
                       "thermal_velocity_m_s", "thermal_pressure_Pa")
        return {
            "status": "calculated_from_nebula_model_inputs",
            "source": source,
            "input_conversion": "n_e[m^-3] = n_e[cm^-3] * 10^6",
            "inputs": {"electron_density_cm3": float(electron_density_cm3),
                       "electron_density_m3": density_m3,
                       "temperature_K": float(temperature_K)},
            "results": {key: float(raw[key]) for key in independent},
            "omitted": {"magnetic_field_dependent": (
                "No magnetic-field strength was supplied; cyclotron frequency, Larmor radius, "
                "Alfven speed, and plasma beta are not treated as scene measurements.")},
        }
    except Exception as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}


def _sm19_rgb_from_radiation_engine(temperature_map, radiation_engine, samples=48):
    """Map blackbody temperatures to normalized display RGB using SM9 spectra."""
    t = np.asarray(temperature_map, dtype=np.float64)
    visible_nm = np.linspace(380.0, 780.0, int(samples))
    wavelength_m = visible_nm * 1e-9
    responses = np.stack([
        np.exp(-0.5*((visible_nm-610.0)/48.0)**2),
        np.exp(-0.5*((visible_nm-545.0)/38.0)**2),
        np.exp(-0.5*((visible_nm-450.0)/30.0)**2),
    ], axis=0)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    valid_t = np.maximum(t, 1.0)
    tmin, tmax = float(np.min(valid_t)), float(np.max(valid_t))
    if tmax <= tmin * (1.0 + 1e-10):
        tgrid = np.array([tmin, tmin * (1.0 + 1e-8)])
    else:
        tgrid = np.linspace(tmin, tmax, 128)
    channel_lut = np.empty((len(tgrid), 3), dtype=np.float64)
    for i, temp in enumerate(tgrid):
        spectral = np.asarray(radiation_engine.spectrum(wavelength_m, float(temp)), dtype=np.float64)
        if spectral.shape != wavelength_m.shape or not np.all(np.isfinite(spectral)):
            raise ValueError("SM9 returned an invalid Planck spectrum for stellar colour mapping")
        channel_lut[i] = integrate(spectral[None, :] * responses, wavelength_m, axis=-1)
    rgb = np.stack([np.interp(valid_t, tgrid, channel_lut[:, i]) for i in range(3)], axis=-1)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    rgb /= np.maximum(np.max(rgb, axis=-1, keepdims=True), 1e-300)
    return np.power(np.clip(rgb, 0.0, 1.0), 1.0/2.2).astype(np.float32)


def _trace_schwarzschild_disk(mass_solar=6.5e9, width=640, height=360,
                              inclination_deg=87.0, field_height_rg=36.0,
                              outer_radius_rg=25.0, steps=300,
                              eddington_ratio=0.03, radiative_efficiency=0.1):
    """Backward-trace screen rays through a Schwarzschild thin-disk model.

    The null-geodesic equation is integrated in dimensionless units r_g=GM/c²:
        d²u/dφ² + u = 3u²,  u=1/r,  u(0)=0,  u'(0)=1/b.
    Each ray is sampled where it crosses the inclined disk plane. Disk surface
    flux uses the steady, Newtonian thin-disk solution; redshift and Doppler
    factors are applied to the local blackbody emission.
    """
    mass_solar = float(mass_solar)
    width, height, steps = int(width), int(height), int(steps)
    inclination_deg = float(inclination_deg)
    field_height_rg, outer_radius_rg = float(field_height_rg), float(outer_radius_rg)
    eddington_ratio, radiative_efficiency = float(eddington_ratio), float(radiative_efficiency)
    if mass_solar <= 0 or width < 32 or height < 18 or steps < 40:
        raise ValueError("mass_solar must be positive, ray map at least 32x18, and steps >= 40")
    if not 5.0 <= inclination_deg <= 89.0:
        raise ValueError("inclination_deg must be between 5 and 89 degrees")
    if field_height_rg <= 0 or outer_radius_rg <= 6.0:
        raise ValueError("field_height_rg must be positive and outer_radius_rg must exceed 6 r_g")
    if eddington_ratio <= 0 or radiative_efficiency <= 0 or radiative_efficiency > 1:
        raise ValueError("eddington_ratio must be positive and radiative_efficiency must be in (0, 1]")

    mass_kg = mass_solar * M_SUN
    rg_m = G_NEWTON * mass_kg / C_LIGHT**2
    sm3_rs = None
    sm3_source = None
    try:
        engine3, sm3_source = _sm19_optional_engine_instance(3)
        candidate_rs = float(engine3.schwarzschild_radius(mass_kg))
        if np.isfinite(candidate_rs) and candidate_rs > 0:
            sm3_rs = candidate_rs
            rg_m = candidate_rs / 2.0
    except Exception:
        # Keep SM19's local constants path available on machines without SM3.
        pass
    tg_s = G_NEWTON * mass_kg / C_LIGHT**3
    scale = field_height_rg / height
    yy, xx = np.indices((height, width), dtype=np.float64)
    screen_x = (xx - (width - 1) / 2.0) * scale
    screen_y = ((height - 1) / 2.0 - yy) * scale
    impact = np.hypot(screen_x, screen_y)
    valid_ray = impact > 1.0
    safe_impact = np.where(valid_ray, impact, 10.0)
    p_y = np.divide(screen_y, safe_impact, out=np.zeros_like(screen_y), where=valid_ray)

    # Disk normal n=(0,sin(i),cos(i)); solve n·x=0 along each geodesic ray.
    inc = math.radians(inclination_deg)
    a = math.sin(inc) * p_y
    b = math.cos(inc)
    theta_cross = np.mod(np.arctan2(-b, a), math.pi)
    theta_cross = np.clip(theta_cross, 1.0e-5, math.pi - 1.0e-5)

    # Integrate null rays from the observer towards the emitting disk.
    u = np.zeros((height, width), dtype=np.float64)
    du = np.where(valid_ray, 1.0 / safe_impact, 0.0)
    u_at_disk = np.full((height, width), np.nan, dtype=np.float64)
    crossed = np.zeros((height, width), dtype=bool)
    captured = ~valid_ray
    dtheta = math.pi / steps

    def acceleration(value):
        safe = np.clip(value, 0.0, 0.5)
        return 3.0 * safe * safe - safe

    for step in range(steps):
        theta0 = step * dtheta
        theta1 = theta0 + dtheta
        active = valid_ray & ~crossed & ~captured
        old_u = u
        old_du = du
        k1u = old_du
        k1v = acceleration(old_u)
        k2u = old_du + 0.5 * dtheta * k1v
        k2v = acceleration(old_u + 0.5 * dtheta * k1u)
        k3u = old_du + 0.5 * dtheta * k2v
        k3v = acceleration(old_u + 0.5 * dtheta * k2u)
        k4u = old_du + dtheta * k3v
        k4v = acceleration(old_u + dtheta * k3u)
        next_u = old_u + (dtheta / 6.0) * (k1u + 2*k2u + 2*k3u + k4u)
        next_du = old_du + (dtheta / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)

        in_this_step = active & (theta_cross <= theta1)
        fraction = np.clip((theta_cross - theta0) / dtheta, 0.0, 1.0)
        crossing_u = old_u + (next_u - old_u) * fraction
        u_at_disk[in_this_step] = crossing_u[in_this_step]
        crossed[in_this_step] = True

        still_active = active & ~in_this_step
        u = np.where(still_active, next_u, old_u)
        du = np.where(still_active, next_du, old_du)
        captured |= still_active & (next_u >= 0.5)

    r_cross = np.divide(1.0, u_at_disk, out=np.full_like(u_at_disk, np.inf),
                        where=np.isfinite(u_at_disk) & (u_at_disk > 0.0))
    theta = theta_cross
    sin_theta, cos_theta = np.sin(theta), np.cos(theta)
    p_x = np.divide(screen_x, safe_impact, out=np.zeros_like(screen_x), where=valid_ray)
    # Avoid inf*0 warnings for rays that never reach the disk plane.
    finite_r_cross = np.where(np.isfinite(r_cross), r_cross, 0.0)
    pos_x = finite_r_cross * sin_theta * p_x
    pos_y = finite_r_cross * sin_theta * p_y
    pos_z = finite_r_cross * cos_theta
    # Orthonormal basis vectors in the disk plane.
    disk_x = pos_x
    disk_y = pos_y * math.cos(inc) - pos_z * math.sin(inc)
    disk_radius_rg = np.hypot(disk_x, disk_y)
    disk_phi = np.arctan2(disk_y, disk_x)
    rin_rg = 6.0
    disk_mask = (crossed & ~captured & np.isfinite(disk_radius_rg)
                 & (disk_radius_rg >= rin_rg) & (disk_radius_rg <= outer_radius_rg))
    # Schwarzschild critical curve: b_crit = 3*sqrt(3) GM/c^2. Pixels inside
    # the apparent shadow must occlude the synthetic background and disk.
    critical_impact_rg = 3.0 * math.sqrt(3.0)
    shadow_mask = impact <= critical_impact_rg

    # Steady thin-disk surface flux and effective temperature.
    luminosity_edd_W = 1.26e31 * mass_solar
    mdot_kg_s = eddington_ratio * luminosity_edd_W / (radiative_efficiency * C_LIGHT**2)
    radius_m = np.maximum(disk_radius_rg * rg_m, rin_rg * rg_m)
    inner_factor = np.maximum(0.0, 1.0 - np.sqrt(rin_rg / np.maximum(disk_radius_rg, rin_rg)))
    flux_W_m2 = (3.0 * G_NEWTON * mass_kg * mdot_kg_s
                 / (8.0 * math.pi * radius_m**3)) * inner_factor
    temperature_K = np.where(disk_mask, np.maximum(flux_W_m2 / SIGMA_SB, 0.0)**0.25, 0.0)

    # Local circular speed, gravitational redshift, and special-relativistic beaming.
    safe_r = np.maximum(disk_radius_rg, rin_rg)
    beta = np.sqrt(1.0 / (safe_r - 2.0))
    beta = np.minimum(beta, 0.7)
    gamma = 1.0 / np.sqrt(1.0 - beta**2)
    line_of_sight_mu = -math.sin(inc) * np.cos(disk_phi)
    doppler = 1.0 / (gamma * (1.0 - beta * line_of_sight_mu))
    grav_redshift = np.sqrt(np.maximum(1.0 - 2.0 / safe_r, 0.0))
    g_factor = np.where(disk_mask, grav_redshift * doppler, 0.0)
    return {
        "impact_rg": impact, "radius_rg": disk_radius_rg, "azimuth_rad": disk_phi,
        "disk_mask": disk_mask, "shadow_mask": shadow_mask,
        "temperature_K": temperature_K, "g_factor": g_factor,
        "mass_kg": mass_kg, "gravitational_radius_m": rg_m,
        "schwarzschild_radius_m": 2.0 * rg_m, "gravitational_time_s": tg_s,
        "SM3_schwarzschild_radius_m": sm3_rs, "SM3_source": sm3_source,
        "eddington_luminosity_W": luminosity_edd_W,
        "accretion_rate_kg_s": mdot_kg_s, "inclination_deg": inclination_deg,
        "eddington_ratio": eddington_ratio, "radiative_efficiency": radiative_efficiency,
        "field_height_rg": field_height_rg, "outer_radius_rg": outer_radius_rg,
    }


def _blackbody_disk_rgb(temperature_K, g_factor, disk_mask, radiation_engine=None):
    """Map redshifted Planck radiance to RGB, using SM9 when available."""
    observed_temp = np.maximum(temperature_K * g_factor, 0.0)
    wavelengths_m = np.array([650e-9, 550e-9, 450e-9], dtype=np.float64)
    spectral = None
    if radiation_engine is not None:
        # SM9 accepts array wavelengths and a scalar temperature. Build a
        # compact log-temperature lookup once per render, then interpolate for
        # each ray-mapped disk pixel instead of calling Python per pixel.
        tmax = max(float(np.max(observed_temp)), 3000.0)
        tgrid = np.geomspace(300.0, max(tmax * 1.02, 301.0), 320)
        try:
            lut = np.asarray([radiation_engine.spectrum(wavelengths_m, float(t))
                              for t in tgrid], dtype=np.float64)
            if lut.shape == (len(tgrid), len(wavelengths_m)) and np.all(np.isfinite(lut)):
                log_grid = np.log(tgrid)
                log_lut = np.log(np.maximum(lut, np.finfo(np.float64).tiny))
                log_temp = np.log(np.clip(np.maximum(observed_temp, tgrid[0]), tgrid[0], tgrid[-1]))
                spectral = np.stack([
                    np.exp(np.interp(log_temp, log_grid, log_lut[:, channel]))
                    for channel in range(len(wavelengths_m))
                ], axis=-1)
                spectral[observed_temp <= 0.0] = 0.0
        except Exception:
            spectral = None
    if spectral is None:
        # Self-contained Planck fallback; the report identifies when SM9 was
        # unavailable so this path is never mistaken for an external engine call.
        c2 = H_PLANCK * C_LIGHT / K_BOLTZMANN
        spectrum = []
        for wavelength in wavelengths_m:
            exponent = np.divide(c2, wavelength * np.maximum(observed_temp, 1.0),
                                 out=np.full_like(observed_temp, 80.0), where=observed_temp > 0)
            exponent = np.clip(exponent, 1.0e-8, 80.0)
            radiance = 1.0 / (wavelength**5 * np.expm1(exponent))
            spectrum.append(radiance)
        spectral = np.stack(spectrum, axis=-1)
    total = np.sum(spectral, axis=-1)
    maximum = max(float(np.max(total[disk_mask])) if np.any(disk_mask) else 0.0, 1.0e-300)
    brightness = np.clip(total / maximum, 0.0, 1.0) ** 0.30
    chromatic = spectral / np.maximum(np.max(spectral, axis=-1, keepdims=True), 1.0e-300)
    color = 255.0 * np.clip(chromatic, 0.0, 1.0) ** (1.0 / 2.2)
    # Bolometric redshift factor follows I_obs = g^4 I_emit for a blackbody.
    emitted = np.clip(g_factor, 0.0, 2.0) ** 4
    rgb = color * brightness[..., None] * np.minimum(emitted[..., None], 1.0)
    rgb[~disk_mask] = 0.0
    # `palette` is already in 8-bit display units; multiplying by 255 here
    # clips almost every lit pixel to white and destroys all disk structure.
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _blur_rgb_fast(image, radius=3):
    """Small separable Gaussian-like glow, using only NumPy."""
    radius = max(1, int(radius))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (x / max(radius * 0.55, 1.0))**2)
    weights /= weights.sum()
    value = image.astype(np.float32)
    pad = np.pad(value, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    horiz = np.zeros_like(value)
    for i, weight in enumerate(weights):
        horiz += pad[:, i:i+value.shape[1], :] * weight
    pad = np.pad(horiz, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(value)
    for i, weight in enumerate(weights):
        out += pad[i:i+value.shape[0], :, :] * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def _resize_rgb_bilinear_numpy(image, width, height):
    """Resize an RGB frame with a bounded-memory vectorized bilinear filter (pure-NumPy fallback)."""
    src = np.asarray(image, dtype=np.float32)
    sh, sw = src.shape[:2]
    if (sw, sh) == (int(width), int(height)):
        return np.asarray(image, dtype=np.uint8)
    xs = np.linspace(0, sw - 1, int(width), dtype=np.float32)
    ys = np.linspace(0, sh - 1, int(height), dtype=np.float32)
    x0 = xs.astype(np.int32); x1 = np.minimum(x0 + 1, sw - 1); wx = (xs - x0)[None, :, None]
    y0 = ys.astype(np.int32); y1 = np.minimum(y0 + 1, sh - 1); wy = (ys - y0)[:, None, None]
    top = src[y0[:, None], x0[None, :], :] * (1.0 - wx) + src[y0[:, None], x1[None, :], :] * wx
    bottom = src[y1[:, None], x0[None, :], :] * (1.0 - wx) + src[y1[:, None], x1[None, :], :] * wx
    return np.clip(top * (1.0 - wy) + bottom * wy, 0, 255).astype(np.uint8)


def _resize_rgb_bilinear(image, width, height):
    """Resize an RGB frame. Name kept for compatibility: with Pillow it now uses Lanczos (down) / bicubic (up), which
    keeps the black-hole shadow edge and photon ring crisper than bilinear; without Pillow it falls back to bilinear."""
    src_arr = np.asarray(image)
    sh, sw = src_arr.shape[:2]
    width, height = int(width), int(height)
    if (sw, sh) == (width, height):
        return np.asarray(image, dtype=np.uint8)
    try:
        from PIL import Image as _PILImage
        resample = _PILImage.Resampling.LANCZOS if (width < sw or height < sh) else _PILImage.Resampling.BICUBIC
        return np.asarray(_PILImage.fromarray(np.clip(src_arr, 0, 255).astype(np.uint8)).resize((width, height), resample))
    except Exception:
        return _resize_rgb_bilinear_numpy(image, width, height)


def _write_rgb_png(path, rgb):
    """Write an RGB PNG without requiring Pillow."""
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("PNG image must have shape (height, width, 3)")
    height, width, _ = image.shape

    def chunk(kind, payload):
        checksum = zlib.crc32(kind + payload) & 0xffffffff
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)

    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with Path(path).open("wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        handle.write(chunk(b"IHDR", header))
        handle.write(chunk(b"IDAT", zlib.compress(raw, level=6)))
        handle.write(chunk(b"IEND", b""))


def _make_polar_accretion_texture(state, seed=19, radial_bins=192, azimuth_bins=512):
    """Create visible, clumpy gas structure in disk polar coordinates.

    The field is a visualization input, not an MHD solution. It is sampled
    through the Schwarzschild ray map and advected at the local circular-orbit
    angular frequency, so these clouds remain on the accretion disk instead of
    appearing as a rotating texture behind the black hole.
    """
    rng = np.random.default_rng(int(seed))
    rmin, rmax = 6.0, float(state["outer_radius_rg"])
    radii = np.linspace(rmin, rmax, int(radial_bins), dtype=np.float32)
    phi = np.linspace(0.0, 2.0 * math.pi, int(azimuth_bins), endpoint=False,
                      dtype=np.float32)
    log_r = np.log(radii / rmin)[:, None]
    phase = phi[None, :]

    # Correlated multi-scale density variations make irregular gas clouds and
    # filaments; azimuth wraps because this is a polar disk, not a screen map.
    coarse = rng.normal(0.0, 1.0, (len(radii), len(phi))).astype(np.float32)
    fine = rng.normal(0.0, 1.0, coarse.shape).astype(np.float32)
    for _ in range(7):
        coarse = (4.0 * coarse + np.roll(coarse, 1, axis=0)
                  + np.roll(coarse, -1, axis=0) + np.roll(coarse, 2, axis=1)
                  + np.roll(coarse, -2, axis=1)) / 8.0
    for _ in range(2):
        fine = (4.0 * fine + np.roll(fine, 1, axis=0)
                + np.roll(fine, -1, axis=0) + np.roll(fine, 1, axis=1)
                + np.roll(fine, -1, axis=1)) / 8.0
    coarse /= max(float(np.std(coarse)), 1.0e-6)
    fine /= max(float(np.std(fine)), 1.0e-6)
    spiral_phase = phase + 1.85 * log_r
    arms = np.zeros((len(radii), len(phi)), dtype=np.float32)
    for arm_offset in (0.0, math.pi):
        wrapped_arm = np.arctan2(np.sin(spiral_phase + arm_offset),
                                 np.cos(spiral_phase + arm_offset))
        arms += np.exp(-0.5 * (wrapped_arm / 0.27) ** 2).astype(np.float32)
    # Patchy arms plus a broad turbulent field form disk-bound cloud complexes.
    texture = 0.48 * coarse + 0.20 * fine + 0.58 * arms * np.clip(
        0.35 + 0.42 * coarse, 0.0, 1.0)

    # Compact gas knots are advected with their local Schwarzschild circular rate.
    for _ in range(26):
        r0 = float(rng.uniform(6.4, max(6.5, rmax - 0.5)))
        phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
        sigma_r = float(rng.uniform(1.2, 3.4))
        sigma_phi = float(rng.uniform(0.16, 0.40))
        dphi = np.arctan2(np.sin(phase - phi0), np.cos(phase - phi0))
        clump = np.exp(-0.5 * ((radii[:, None] - r0) / sigma_r) ** 2
                       - 0.5 * (dphi / sigma_phi) ** 2)
        texture += float(rng.uniform(0.60, 1.65)) * clump.astype(np.float32)

    low, high = np.percentile(texture, [4.0, 99.0])
    texture = np.clip((texture - low) / max(float(high - low), 1.0e-6), 0.0, 1.0)
    texture = texture ** 1.10
    return texture.astype(np.float32)


def _advected_polar_disk_texture(state, polar_texture, elapsed_s):
    """Sample normalized disk gas density after local Schwarzschild advection."""
    radius = np.maximum(state["radius_rg"], 6.0)
    omega_t = (float(elapsed_s) / state["gravitational_time_s"]) / radius**1.5
    source_phi = np.mod(state["azimuth_rad"] - omega_t, 2.0 * math.pi)
    nr, nphi = polar_texture.shape
    rmax = float(state["outer_radius_rg"])
    ri = np.clip((radius - 6.0) / max(rmax - 6.0, 1.0e-6) * (nr - 1), 0, nr - 1)
    ai = source_phi * (nphi / (2.0 * math.pi))
    r0 = np.floor(ri).astype(np.int32)
    r1 = np.minimum(r0 + 1, nr - 1)
    wr = (ri - r0).astype(np.float32)
    a0f = np.floor(ai)
    a0 = a0f.astype(np.int32) % nphi
    a1 = (a0 + 1) % nphi
    wa = (ai - a0f).astype(np.float32)
    top = polar_texture[r0, a0] * (1.0 - wa) + polar_texture[r0, a1] * wa
    bottom = polar_texture[r1, a0] * (1.0 - wa) + polar_texture[r1, a1] * wa
    sampled = top * (1.0 - wr) + bottom * wr
    return np.where(state["disk_mask"], sampled, 0.0).astype(np.float32)


def _schwarzschild_disk_texture(state, elapsed_s=0.0, polar_texture=None):
    """Advect visible disk structure using its mapped radius and Kepler rate."""
    if polar_texture is not None:
        density = _advected_polar_disk_texture(state, polar_texture, elapsed_s)
        return np.where(state["disk_mask"], 0.08 + 2.55 * density, 0.0)
    radius = np.maximum(state["radius_rg"], 6.0)
    phase = state["azimuth_rad"] - (float(elapsed_s) / state["gravitational_time_s"]) / radius**1.5
    log_radius = np.log(radius / 6.0)
    pattern = (1.0 + 0.17 * np.sin(5.0 * phase + 2.1 * log_radius)
               + 0.09 * np.sin(9.0 * phase - 1.4 * log_radius + 0.7)
               + 0.05 * np.cos(13.0 * phase + 0.8 * log_radius))
    return np.where(state["disk_mask"], np.clip(pattern, 0.65, 1.30), 0.0)


def _compose_schwarzschild_frame(state, disk_rgb, background, width, height,
                                 elapsed_s=0.0, glow_radius=3, polar_texture=None):
    if polar_texture is not None:
        gas_density = _advected_polar_disk_texture(state, polar_texture, elapsed_s)
        texture = np.where(state["disk_mask"], 0.22 + 1.55 * gas_density, 0.0)
    else:
        gas_density = None
        texture = _schwarzschild_disk_texture(state, elapsed_s, polar_texture=None)
    base = disk_rgb.astype(np.float32)
    if polar_texture is not None:
        # Tone down the hottest thermal pixels before adding clump contrast;
        # otherwise the disk saturates and obscures its moving structures.
        base *= 0.56
    disk_float = np.clip(base * texture[..., None], 0, 255)
    if gas_density is not None:
        # Gas density is sampled in disk (r, phi) coordinates and clipped to
        # disk_mask by _advected_polar_disk_texture. Dense knots absorb the
        # underlying disk light; narrow density gradients provide warm rims.
        # Both effects are strictly confined to ray-mapped disk pixels.
        disk_mask = state["disk_mask"]
        # Only the densest coherent complexes become optically thick dark
        # clouds; broad soft variations remain as disk emissivity structure.
        dense = np.clip((gas_density - 0.58) / 0.27, 0.0, 1.0) ** 0.72
        outer_disk = np.clip((state["radius_rg"] - 6.5) / 5.5, 0.0, 1.0)
        absorption = (0.96 * dense * outer_disk * disk_mask).astype(np.float32)
        disk_float *= (1.0 - absorption[..., None])

        gx = np.abs(np.roll(dense, 1, axis=1) - np.roll(dense, -1, axis=1))
        gy = np.abs(np.roll(dense, 1, axis=0) - np.roll(dense, -1, axis=0))
        edge = np.clip((gx + gy) * 2.5, 0.0, 1.0) * outer_disk * disk_mask
        rim_rgb = np.array([56.0, 32.0, 18.0], dtype=np.float32)
        disk_float += edge[..., None] * rim_rgb
        disk_float = np.where(disk_mask[..., None], disk_float, 0.0)
    disk = np.clip(disk_float, 0, 255).astype(np.uint8)
    glow = _blur_rgb_fast(disk, radius=glow_radius)
    glow_weight = 0.50 if polar_texture is not None else 0.78
    scene = np.clip(background.astype(np.float32) + disk.astype(np.float32) * 0.96
                    + glow.astype(np.float32) * glow_weight, 0, 255).astype(np.uint8)
    # Resolve the Schwarzschild critical curve as a narrow, subdued photon-ring
    # guide. Its radius is calculated from the null-geodesic critical impact
    # parameter; emission brightness is not claimed to be a full GR transfer solve.
    critical = 3.0 * math.sqrt(3.0)
    ring = np.abs(state["impact_rg"] - critical) <= 0.20
    rows = np.arange(ring.shape[0])[:, None]
    ring_strength = np.where(rows < ring.shape[0] / 2.0, 1.0, 0.16).astype(np.float32)
    ring_rgb = np.array([255, 230, 194], dtype=np.float32)[None, None, :] * ring_strength[..., None]
    # Anti-aliased ring band: a hard boolean band stair-steps once the frame is upsampled.
    ring_source = (ring_rgb * _sm19_gaussian_blur_f32(ring.astype(np.float32), 0.8)[..., None]).astype(np.uint8)
    ring_glow = _blur_rgb_fast(ring_source, radius=max(1, glow_radius // 2))
    scene = np.maximum(scene, ring_glow)
    # Anti-aliased shadow edge: a ~1-pixel ramp instead of a hard cut (which stair-stepped after upsampling).
    shadow_soft = _sm19_gaussian_blur_f32(state["shadow_mask"].astype(np.float32), 0.8)
    scene = (scene.astype(np.float32) * (1.0 - shadow_soft[..., None])).astype(np.uint8)
    return _resize_rgb_bilinear(scene, width, height)


def render_schwarzschild_black_hole_image(
        output_path=None, mass_solar=6.5e9, distance_mpc=16.8,
        width=1920, height=1080, raytrace_width=640, steps=300,
        inclination_deg=87.0, eddington_ratio=0.03, outer_radius_rg=25.0,
        radiative_efficiency=0.1, seed=19, show=False, config=None):
    """Render a local, equation-driven Schwarzschild black hole image.

    Unlike a downloaded NASA clip, every pixel is generated locally from a
    Schwarzschild null-geodesic ray map and a thin-disk emission calculation.
    It is a scientific visualization model, not observational data or GRMHD.
    """
    width, height, raytrace_width = int(width), int(height), int(raytrace_width)
    if width < 320 or height < 180 or raytrace_width < 160:
        raise ValueError("Require output >=320x180 and raytrace_width >=160")
    if width / height > 3.0 or height / width > 3.0:
        raise ValueError("Image aspect ratio must be between 1:3 and 3:1")
    rt_height = max(90, round(raytrace_width * height / width))
    cfg = config or SM19Config()
    out = Path(output_path or (Path(cfg.output_dir) / "sm19_schwarzschild_black_hole.png"))
    if out.suffix.lower() != ".png":
        raise ValueError("Physics black-hole image output_path must end in .png")
    out.parent.mkdir(parents=True, exist_ok=True)

    state = _trace_schwarzschild_disk(
        mass_solar=mass_solar, width=raytrace_width, height=rt_height,
        inclination_deg=inclination_deg, outer_radius_rg=outer_radius_rg, steps=steps,
        eddington_ratio=eddington_ratio, radiative_efficiency=radiative_efficiency)
    if not np.any(state["disk_mask"]):
        raise RuntimeError("Ray tracing produced no visible accretion-disk pixels; increase raytrace_width or field_height_rg")
    try:
        radiation_engine, radiation_engine_source = _sm19_optional_engine_instance(9)
    except Exception:
        radiation_engine, radiation_engine_source = None, None
    disk = _blackbody_disk_rgb(state["temperature_K"], state["g_factor"],
                               state["disk_mask"], radiation_engine=radiation_engine)
    sm_engine_results = _sm19_black_hole_engine_report(mass_solar, state)
    if radiation_engine is None and "SM9" in sm_engine_results:
        sm_engine_results["SM9"]["status"] = "unavailable_fallback_used"
    elif "SM9" in sm_engine_results:
        sm_engine_results["SM9"]["source"] = radiation_engine_source
    polar_texture = _make_polar_accretion_texture(state, seed=seed)
    rng = np.random.default_rng(int(seed))
    background = np.zeros((rt_height, raytrace_width, 3), dtype=np.uint8)
    background[:] = (1, 2, 6)
    n_stars = max(450, raytrace_width * rt_height // 250)
    star_x = rng.integers(0, raytrace_width, n_stars)
    star_y = rng.integers(0, rt_height, n_stars)
    star_b = rng.integers(24, 130, n_stars)
    star_rgb = np.stack((star_b * 0.82, star_b * 0.90, star_b), axis=1).astype(np.uint8)
    background[star_y, star_x] = star_rgb
    scene = _compose_schwarzschild_frame(
        state, disk, background, width, height, elapsed_s=0.0,
        glow_radius=max(2, raytrace_width // 180), polar_texture=polar_texture)
    _write_rgb_png(out, scene)

    profile = calculate_m87_black_hole_profile(mass_solar, distance_mpc,
                                                radiative_efficiency=radiative_efficiency)
    report_path = out.with_suffix(".json")
    result = {
        "status": "success", "mode": "schwarzschild_black_hole_image",
        "path": str(out.resolve()), "report_path": str(report_path.resolve()),
        "resolution": [width, height], "raytrace_resolution": [raytrace_width, rt_height],
        "source_type": "Locally calculated scientific visualization; static starfield and a Schwarzschild thin-disk model",
        "background_model": "Near-black background with static seeded stars only; no camera-space nebula or gas clouds",
        "calculated_object_profile": profile,
        "physics_calculations": profile["calculated"],
        "sm_engine_results": sm_engine_results,
        "disk_calculation": {
            "model": "steady, optically thick, Newtonian thin disk with Planck emission",
            "equations": {
                "eddington_accretion_rate": "Mdot = (lambda_Edd * L_Edd) / (eta * c^2)",
                "thin_disk_flux": "F(R) = 3 G M Mdot / (8 pi R^3) * (1 - sqrt(R_in/R))",
                "effective_temperature": "T_eff(R) = (F(R) / sigma_SB)^(1/4)",
                "observed_bolometric_intensity": "I_obs = g^4 I_emit",
            },
            "mass_solar": float(mass_solar), "eddington_ratio_assumed": float(eddington_ratio),
            "radiative_efficiency_assumed": float(radiative_efficiency),
            "accretion_rate_kg_s": state["accretion_rate_kg_s"],
            "peak_disk_temperature_K": float(np.max(state["temperature_K"])),
            "color_mapping": "SM9 Planck spectral radiance sampled at 650, 550, and 450 nm with gravitational/Doppler redshift; local Planck fallback if SM9 cannot load",
            "inclination_deg": float(inclination_deg),
            "inner_edge_rg": 6.0, "outer_edge_rg": state["outer_radius_rg"],
        },
        "ray_tracing": {
            "spacetime": "Schwarzschild metric (nonrotating black hole)",
            "geodesic_equation": "d²u/dφ² + u = 3u²; u=1/r, r in GM/c²",
            "integrator": "vectorized fourth-order Runge-Kutta backward ray integration",
            "critical_impact_parameter_rg": 3.0 * math.sqrt(3.0),
            "orbital_speed": "beta = sqrt(1/(r_rg - 2)) in the local static frame",
            "redshift": "g = sqrt(1 - 2/r_rg) / (gamma * (1 - beta * mu))",
            "intensity_transfer": "I_obs = g^4 I_emit (bolometric invariant transfer)",
        },
        "provenance": {
            "reference_mass_distance": "EHT Collaboration 2019 M87* parameters when default values are used",
            "equation_source_policy": "Schwarzschild geodesic and thin-disk equations are implemented locally from standard published physics; they are not scraped from NASA at runtime.",
            "observational_parameter_source": "EHT Collaboration 2019 M87* mass/distance; NASA pages provide supporting context, not pixel data.",
            "nasa_context": "NASA GSFC black-hole visualization and NASA accretion-disk simulation literature inform the visualization scope; NASA media is not used as the image source.",
            "nasa_reference_url": "https://svs.gsfc.nasa.gov/14619/",
            "nasa_accretion_physics_url": "https://www.nas.nasa.gov/SC23/research/project44.html",
            "eht_reference_url": "https://arxiv.org/abs/1906.11243",
        },
        "limitations": [
            "The disk uses a steady thin-disk flux approximation, not a 3D radiation-MHD fluid solve.",
            "The black hole is nonrotating; Kerr spin, magnetic fields, plasma turbulence, and full polarized radiative transfer are not solved.",
            "Stars are seeded synthetic points; no background nebula or camera-space gas clouds are rendered.",
            "Dust is not rendered in the hot inner disk; this model treats the emitting material as ionized gas/plasma.",
        ],
    }
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if show and MATPLOTLIB_AVAILABLE:
        plt.figure(figsize=(12, 6.75))
        plt.imshow(scene)
        plt.axis("off")
        plt.title("SM19 Schwarzschild black-hole ray-traced thin-disk model")
        plt.show()
    return result


def render_schwarzschild_black_hole_video(
        output_path=None, mass_solar=6.5e9, distance_mpc=16.8,
        width=1920, height=1080, fps=24, frames=240,
        simulation_days=68.4, raytrace_width=640, steps=300,
        inclination_deg=87.0, eddington_ratio=0.03, outer_radius_rg=25.0,
        radiative_efficiency=0.1, seed=19, config=None):
    """Render a local black-hole scene with ring-bound moving gas structure.

    Photon paths are ray-traced in a Schwarzschild metric. Bright gas knots and
    spiral emissivity structure advect at the Schwarzschild circular-orbit rate.
    The background contains stars only; no clouds are painted into camera space
    or projected in front of the disk. This is not a GRMHD fluid solve or an
    observational recording.
    """
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Schwarzschild MP4 export requires imageio and imageio-ffmpeg: "
            "pip install imageio imageio-ffmpeg"
        ) from exc

    width, height, fps = int(width), int(height), int(fps)
    frames, raytrace_width, steps = int(frames), int(raytrace_width), int(steps)
    simulation_days = float(simulation_days)
    if width < 320 or height < 180 or fps < 1 or frames < 2 or simulation_days <= 0:
        raise ValueError("Require output >=320x180, fps>=1, frames>=2, simulation_days>0")
    if frames > 1200:
        raise ValueError("frames must be <=1200 for practical local rendering")
    if width / height > 3.0 or height / width > 3.0:
        raise ValueError("Video aspect ratio must be between 1:3 and 3:1")
    raytrace_width = max(160, min(raytrace_width, width))
    rt_height = max(90, round(raytrace_width * height / width))

    cfg = config or SM19Config()
    out = Path(output_path or (Path(cfg.output_dir) / "sm19_schwarzschild_black_hole_1080p.mp4"))
    if out.suffix.lower() != ".mp4":
        raise ValueError("Physics black-hole video output_path must end in .mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    state = _trace_schwarzschild_disk(
        mass_solar=mass_solar, width=raytrace_width, height=rt_height,
        inclination_deg=inclination_deg, outer_radius_rg=outer_radius_rg, steps=steps,
        eddington_ratio=eddington_ratio, radiative_efficiency=radiative_efficiency)
    if not np.any(state["disk_mask"]):
        raise RuntimeError("Ray tracing produced no visible accretion-disk pixels; increase raytrace_width or field_height_rg")
    try:
        radiation_engine, radiation_engine_source = _sm19_optional_engine_instance(9)
    except Exception:
        radiation_engine, radiation_engine_source = None, None
    disk_rgb = _blackbody_disk_rgb(state["temperature_K"], state["g_factor"],
                                   state["disk_mask"], radiation_engine=radiation_engine)
    sm_engine_results = _sm19_black_hole_engine_report(mass_solar, state)
    if radiation_engine is None and "SM9" in sm_engine_results:
        sm_engine_results["SM9"]["status"] = "unavailable_fallback_used"
    elif "SM9" in sm_engine_results:
        sm_engine_results["SM9"]["source"] = radiation_engine_source
    rng = np.random.default_rng(int(seed))
    background = np.zeros((rt_height, raytrace_width, 3), dtype=np.uint8)
    background[:] = (1, 2, 6)
    n_stars = max(450, raytrace_width * rt_height // 250)
    star_x = rng.integers(0, raytrace_width, n_stars)
    star_y = rng.integers(0, rt_height, n_stars)
    star_b = rng.integers(24, 130, n_stars)
    background[star_y, star_x] = np.stack(
        (star_b * 0.82, star_b * 0.90, star_b), axis=1).astype(np.uint8)
    polar_texture = _make_polar_accretion_texture(state, seed=seed)

    writer = imageio.get_writer(
        str(out), fps=fps, codec="libx264", quality=8, macro_block_size=1,
        pixelformat="yuv420p",
    )
    duration_s = simulation_days * 86400.0
    try:
        for frame_index in range(frames):
            elapsed_s = duration_s * frame_index / max(frames - 1, 1)
            frame = _compose_schwarzschild_frame(
                state, disk_rgb, background, width, height, elapsed_s=elapsed_s,
                glow_radius=max(2, raytrace_width // 180), polar_texture=polar_texture)
            writer.append_data(frame)
    finally:
        writer.close()
    if not out.is_file() or out.stat().st_size < 1024:
        raise RuntimeError("The MP4 encoder did not produce a valid output file")

    profile = calculate_m87_black_hole_profile(mass_solar, distance_mpc,
                                                radiative_efficiency=radiative_efficiency)
    report_path = out.with_suffix(".json")
    result = {
        "status": "success", "mode": "schwarzschild_black_hole_video",
        "path": str(out.resolve()), "report_path": str(report_path.resolve()),
        "resolution": [width, height], "raytrace_resolution": [raytrace_width, rt_height],
        "fps": fps, "frames": frames, "duration_seconds": frames / fps,
        "simulation_days": simulation_days,
        "background_model": "Near-black background with static seeded stars only; no camera-space nebula or foreground cloud layer",
        "calculated_object_profile": profile,
        "physics_calculations": profile["calculated"],
        "sm_engine_results": sm_engine_results,
        "disk_calculation": {
            "model": "steady thin-disk flux, Planck emission, gravitational redshift, relativistic Doppler beaming, and advected clumpy gas emissivity",
            "equations": {
                "eddington_accretion_rate": "Mdot = (lambda_Edd * L_Edd) / (eta * c^2)",
                "thin_disk_flux": "F(R) = 3 G M Mdot / (8 pi R^3) * (1 - sqrt(R_in/R))",
                "effective_temperature": "T_eff(R) = (F(R) / sigma_SB)^(1/4)",
                "observed_bolometric_intensity": "I_obs = g^4 I_emit",
                "orbital_advection": "Omega * t_g = (r/r_g)^(-3/2)",
            },
            "eddington_ratio_assumed": float(eddington_ratio),
            "radiative_efficiency_assumed": float(radiative_efficiency),
            "accretion_rate_kg_s": state["accretion_rate_kg_s"],
            "peak_disk_temperature_K": float(np.max(state["temperature_K"])),
            "inclination_deg": float(inclination_deg),
            "gas_structure_motion": "Polar disk-density texture with spiral arms and clumps; sampled only at ray-mapped disk pixels and advected at Omega = (c^3/GM) * (r/r_g)^(-3/2)",
            "gas_structure_location": "Clumps, absorption lanes, and their narrow rims are rendered only inside the mapped accretion-disk mask; no separate foreground or camera-space cloud layers",
        },
        "ray_tracing": {
            "spacetime": "Schwarzschild metric; null geodesics integrated with vectorized RK4",
            "geodesic_equation": "d²u/dφ² + u = 3u²; u=1/r, r in GM/c²",
            "orbital_advection": "Omega * t_g = (r/r_g)^(-3/2) for circular orbits",
        },
        "provenance": {
            "image_generation": "Computed locally by SM19; NASA video is not used as the frame source",
            "equation_source_policy": "Schwarzschild geodesic and thin-disk equations are implemented locally from standard published physics; they are not scraped from NASA at runtime.",
            "observational_parameter_source": "EHT Collaboration 2019 M87* mass/distance; NASA pages provide supporting context, not pixel data.",
            "parameter_reference": "EHT Collaboration 2019 M87* reference mass/distance by default",
            "nasa_reference_url": "https://svs.gsfc.nasa.gov/14619/",
            "nasa_accretion_physics_url": "https://www.nas.nasa.gov/SC23/research/project44.html",
            "eht_reference_url": "https://arxiv.org/abs/1906.11243",
        },
        "limitations": [
            "The moving disk clumps are prescribed emissivity features advected with circular-orbit kinematics, not particles from a solved MHD turbulence field.",
            "This is not a full 3D radiation-MHD or GRMHD simulation and does not claim observed particle tracks.",
            "The model uses a nonrotating Schwarzschild black hole and a Newtonian thin-disk flux approximation.",
            "Moving gas structures are prescribed density/emissivity features on the thin disk, not particles from a solved fluid; their orbital advection is calculated from circular-orbit kinematics.",
            "The hot inner disk is ionized gas/plasma; dust survival and dust radiative transfer are not modeled.",
        ],
    }
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def render_schwarzschild_black_hole_video_preset(
        output_path=None, preset="cinematic", mass_solar=6.5e9,
        distance_mpc=16.8, width=None, height=None, fps=None, frames=None,
        simulation_days=None, raytrace_width=None, steps=None,
        inclination_deg=87.0, eddington_ratio=0.03, outer_radius_rg=25.0,
        radiative_efficiency=0.1, seed=19, config=None):
    """Additive preset interface for SM19's existing Schwarzschild video renderer.

    This function deliberately does not replace, monkey-patch, or alter the
    original render_schwarzschild_black_hole_video() implementation. A preset
    supplies defaults only; any explicit render parameter overrides its preset.

    Presets:
      preview   - quick, lower-resolution preview
      balanced  - medium workload
      cinematic - original renderer's normal 1080p/24 fps style defaults
      ultra     - higher-resolution output and ray map; slower and more memory hungry

    The existing Schwarzschild ray tracer is NumPy-based. CUDA availability is
    reported for transparency, but this preset wrapper does not claim to move
    those ray-tracing calculations to the GPU.
    """
    profiles = {
        "preview": {
            "width": 960, "height": 540, "fps": 12, "frames": 48,
            "simulation_days": 68.4, "raytrace_width": 320, "steps": 180,
        },
        "balanced": {
            "width": 1280, "height": 720, "fps": 24, "frames": 120,
            "simulation_days": 68.4, "raytrace_width": 480, "steps": 240,
        },
        "cinematic": {
            "width": 1920, "height": 1080, "fps": 24, "frames": 240,
            "simulation_days": 68.4, "raytrace_width": 640, "steps": 300,
        },
        "ultra": {
            "width": 2560, "height": 1440, "fps": 24, "frames": 240,
            "simulation_days": 68.4, "raytrace_width": 960, "steps": 420,
        },
    }
    preset_key = str(preset).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"fast": "preview", "standard": "balanced", "high": "cinematic",
               "high_quality": "cinematic", "maximum": "ultra"}
    preset_key = aliases.get(preset_key, preset_key)
    if preset_key not in profiles:
        raise ValueError(
            "Unknown black-hole video preset. Choose preview, balanced, cinematic, or ultra."
        )

    selected = dict(profiles[preset_key])
    overrides = {
        "width": width, "height": height, "fps": fps, "frames": frames,
        "simulation_days": simulation_days, "raytrace_width": raytrace_width,
        "steps": steps,
    }
    for key, value in overrides.items():
        if value is not None:
            selected[key] = value

    result = render_schwarzschild_black_hole_video(
        output_path=output_path,
        mass_solar=mass_solar,
        distance_mpc=distance_mpc,
        width=selected["width"],
        height=selected["height"],
        fps=selected["fps"],
        frames=selected["frames"],
        simulation_days=selected["simulation_days"],
        raytrace_width=selected["raytrace_width"],
        steps=selected["steps"],
        inclination_deg=inclination_deg,
        eddington_ratio=eddington_ratio,
        outer_radius_rg=outer_radius_rg,
        radiative_efficiency=radiative_efficiency,
        seed=seed,
        config=config,
    )

    result["quality_preset"] = preset_key
    result["quality_preset_parameters"] = {
        key: int(value) if key in ("width", "height", "fps", "frames", "raytrace_width", "steps") else float(value)
        for key, value in selected.items()
    }
    result["backend_note"] = {
        "ray_tracing_backend": "NumPy CPU implementation from the existing SM19 renderer",
        "cuda_available": bool(CUDA_AVAILABLE),
        "cuda_used_for_schwarzschild_ray_tracing": False,
        "note": "CUDA status is informational; this additive preset does not change the original renderer's compute backend.",
    }
    report_path = result.get("report_path")
    if report_path:
        Path(report_path).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result

def fetch_nasa_black_hole_visualization(output_path=None, mass_solar=6.5e9,
                                         distance_mpc=16.8, timeout=120,
                                         config=None):
    """Fetch NASA Goddard's published 1920x1080 black-hole disk visualization.

    This is an official pre-rendered NASA scientific visualization, not a new
    SM19 simulation. It depicts a nonrotating black hole and a turbulent,
    orbiting accretion disk, using a simplified optical model.
    """
    cfg = config or SM19Config()
    out = Path(output_path or (Path(cfg.output_dir) / "sm19_nasa_black_hole_1080p.mp4"))
    if out.suffix.lower() != ".mp4":
        raise ValueError("NASA visualization output_path must end in .mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".part")
    request = urllib.request.Request(
        NASA_SVS_BLACK_HOLE_VIDEO_URL,
        headers={"User-Agent": "SM19-Scientific-Render-Engine/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=float(timeout)) as response:
            content_type = response.headers.get("Content-Type", "")
            with temp.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
        if temp.stat().st_size < 1_000_000:
            raise RuntimeError("NASA returned an unexpectedly small video file")
        with temp.open("rb") as handle:
            header = handle.read(12)
        if len(header) < 8 or header[4:8] != b"ftyp":
            raise RuntimeError(f"NASA response was not an MP4 file (Content-Type: {content_type or 'unknown'})")
        os.replace(temp, out)
    except Exception:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    profile = calculate_m87_black_hole_profile(mass_solar, distance_mpc)
    report_path = out.with_suffix(".json")
    result = {
        "status": "success",
        "mode": "nasa_black_hole_video",
        "path": str(out.resolve()),
        "resolution": [1920, 1080],
        "source": "NASA Goddard Space Flight Center Scientific Visualization Studio, item 14619",
        "source_url": NASA_SVS_BLACK_HOLE_VIDEO_URL,
        "source_page": "https://svs.gsfc.nasa.gov/14619/",
        "credits": "NASA/GSFC/Jeremy Schnittman and collaborators",
        "source_type": "NASA-produced scientific visualization, not an astronomical observation",
        "calculated_object_profile": profile,
        "visualization_scope": "NASA visualization of a nonrotating black hole with a turbulent, orbiting accretion disk. The disk's ripples and waves represent modeled instabilities; the optical lensing treatment is simplified.",
        "calculation_applied_to_movie": False,
        "limitations": [
            "The downloaded movie is NASA's pre-rendered visualization; its frames are not recalculated by SM19 from the selected mass.",
            "NASA describes this visualization's optical model as simplified rather than full general-relativistic ray tracing.",
            "The disk motion is a visualization of instabilities, not measured particle tracks, dust trajectories, or an M87*-specific GRMHD output.",
            "SM19 separately calculates the selected black-hole's Schwarzschild scales, orbital periods, shadow angle, and Eddington limits in the JSON report.",
        ],
        "report_path": str(report_path.resolve()),
    }
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def render_nasa_kepler_supernova_lifecycle(output_path=None, source_path=None,
                                               timeout=180, show=False, config=None,
                                               fps=30):
    """Create a sourced 1080p lifecycle clip using NASA's Kepler-based animation.

    The NASA animation is an artist visualization informed by Kepler photometry,
    not raw telescope footage. SM19 adds time-aligned explanations and a
    Stefan-Boltzmann estimate for the stated progenitor scale.
    """
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
        from PIL import Image as PILImage, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError(
            "NASA supernova lifecycle video needs Pillow, imageio, imageio-ffmpeg, "
            "and yt-dlp. Install with: pip install pillow imageio imageio-ffmpeg yt-dlp"
        ) from exc

    cfg = config or SM19Config()
    out = Path(output_path) if output_path else (
        Path(cfg.output_dir) / "sm19_hypergiant_to_supernova_nasa_kepler_1080p.mp4"
    )
    if out.suffix.lower() != ".mp4":
        raise ValueError("output_path must end with .mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    source_url = "https://www.youtube.com/watch?v=kLlILnQjGfc"
    source_page = "https://science.nasa.gov/universe/exoplanets/planet-hunter-breaks-ground-with-supernovas/"
    source = Path(source_path) if source_path else (
        Path(cfg.output_dir) / "nasa_kepler_shock_breakout_1080p.mp4"
    )
    if source_path and not source.is_file():
        raise FileNotFoundError(f"NASA Kepler source video not found: {source}")
    source_download_required = not source.is_file() and not bool(source_path)
    if not source.is_file():
        try:
            import yt_dlp
        except ImportError as exc:
            raise RuntimeError(
                "First run: pip install yt-dlp imageio imageio-ffmpeg pillow"
            ) from exc
        source.parent.mkdir(parents=True, exist_ok=True)
        options = {
            "format": "bestvideo[height<=1080][ext=mp4]/best[height<=1080][ext=mp4]",
            "outtmpl": str(source), "quiet": True, "no_warnings": True,
            "noplaylist": True, "retries": 4, "fragment_retries": 4,
            "socket_timeout": float(timeout), "continuedl": True,
            "overwrites": False,
        }
        with yt_dlp.YoutubeDL(options) as downloader:
            downloader.download([source_url])
        if not source.is_file() or source.stat().st_size < 100_000:
            raise RuntimeError("NASA source download did not produce a valid video file.")

    reader = imageio.get_reader(str(source), format="ffmpeg")
    try:
        meta = reader.get_meta_data()
        source_fps = float(meta.get("fps") or 30.0)
        duration_s = float(meta.get("duration") or 29.0)
        source_w, source_h = map(int, meta.get("size", (1920, 1080)))
        if source_w < 640 or source_h < 360 or duration_s <= 0:
            raise ValueError(f"Unexpected source video metadata: {meta}")

        width, height = 1920, 1080
        out_fps = max(12, min(60, int(fps)))
        font_dir = Path("C:/Windows/Fonts")
        regular_candidates = (font_dir / "segoeui.ttf", font_dir / "arial.ttf",
                             Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"))
        bold_candidates = (font_dir / "segoeuib.ttf", font_dir / "arialbd.ttf",
                           Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
        def load_font(candidates, size):
            for candidate in candidates:
                if candidate.is_file():
                    try:
                        return ImageFont.truetype(str(candidate), size=size)
                    except OSError:
                        pass
            return ImageFont.load_default()

        font_label = load_font(bold_candidates, 20)
        font_title = load_font(bold_candidates, 34)
        font_body = load_font(regular_candidates, 23)
        font_eq = load_font(regular_candidates, 21)
        font_small = load_font(regular_candidates, 16)
        stages = [
            (0.17, "RED SUPERGIANT PROGENITOR", "KSN 2011d (~1.2 billion ly): R ~500 R_sun; L ~20,000 L_sun.",
             "L = 4 pi R^2 sigma T_eff^4   ->   T_eff ~ 3.1 x 10^3 K*", "#ffb36b"),
            (0.35, "FUSION SUPPORT FAILS", "The late-stage core can no longer balance gravity; the star begins to collapse.",
             "Hydrostatic balance: dP/dr = -G m(r) rho / r^2", "#ffd08a"),
            (0.58, "CORE COLLAPSE AND OUTGOING SHOCK", "Collapse launches a shock that moves outward through the star's layers.",
             "Uniform-density estimate: t_ff ~ sqrt(3 pi / (32 G rho))", "#ff8e63"),
            (0.78, "SHOCK BREAKOUT", "The shock reaches the surface; Kepler caught the brief breakout signal.",
             "NASA reports a breakout timescale of roughly 20 minutes.", "#fff0c2"),
            (1.01, "TYPE II CORE-COLLAPSE SUPERNOVA", "The envelope is expelled; fast ejecta expand into surrounding gas.",
             "E_kin = 1/2 M_ej v_ej^2", "#ff6b45"),
        ]
        preview_frame = None
        frames_written = 0
        sample_every = max(1, int(round(source_fps / out_fps)))
        writer = imageio.get_writer(
            str(out), format="ffmpeg", mode="I", fps=out_fps,
            codec="libx264", quality=8, pixelformat="yuv420p",
            macro_block_size=1, ffmpeg_log_level="error",
        )
        try:
            for frame_index, raw_frame in enumerate(reader):
                if frame_index % sample_every:
                    continue
                image = PILImage.fromarray(np.asarray(raw_frame, dtype=np.uint8)).convert("RGB")
                if image.size != (width, height):
                    image = image.resize((width, height), PILImage.Resampling.LANCZOS)
                image = image.convert("RGBA")
                draw = ImageDraw.Draw(image, "RGBA")
                t = min(duration_s, frame_index / source_fps)
                fraction = t / duration_s
                threshold, heading, body, equation, accent = next(
                    stage for stage in stages if fraction < stage[0]
                )
                # Compact translucent graphics preserve the NASA animation as the main image.
                draw.rounded_rectangle((48, 36, 1040, 158), radius=16,
                                       fill=(4, 8, 15, 190), outline=(255, 255, 255, 65), width=1)
                draw.text((72, 51), "SM19  /  NASA KEPLER-BASED VISUALIZATION",
                          font=font_label, fill=(145, 190, 255, 255))
                draw.text((72, 88), "MASSIVE STAR TO SUPERNOVA",
                          font=font_title, fill=(248, 248, 252, 255))
                draw.rounded_rectangle((48, 842, 1220, 1035), radius=16,
                                       fill=(3, 6, 12, 210), outline=(255, 255, 255, 70), width=1)
                draw.rectangle((48, 842, 57, 1035), fill=tuple(bytes.fromhex(accent[1:])) + (255,))
                draw.text((80, 858), heading, font=font_label,
                          fill=tuple(bytes.fromhex(accent[1:])) + (255,))
                draw.text((80, 896), body, font=font_body, fill=(244, 245, 248, 255))
                draw.text((80, 937), equation, font=font_eq, fill=(205, 218, 239, 255))
                draw.text((80, 979),
                          "*Blackbody estimate from the stated L and R; not a direct KSN 2011d temperature measurement.",
                          font=font_small, fill=(170, 180, 194, 255))
                # Timeline and honest provenance are visible throughout the clip.
                yline = 1041
                draw.rounded_rectangle((48, yline, width - 48, yline + 8), radius=4,
                                       fill=(255, 255, 255, 70))
                progress_x = 48 + int((width - 96) * fraction)
                draw.rounded_rectangle((48, yline, max(52, progress_x), yline + 8), radius=4,
                                       fill=tuple(bytes.fromhex(accent[1:])) + (255,))
                draw.rectangle((0, 1052, width, height), fill=(2, 6, 12, 190))
                draw.text((48, 1055),
                          "NASA Ames / STScI / G. Bacon  |  Kepler photometry informed this artist animation  |  Not raw telescope footage",
                          font=font_small, fill=(198, 205, 216, 255))
                rgba = np.asarray(image.convert("RGB"), dtype=np.uint8)
                writer.append_data(rgba)
                frames_written += 1
                if preview_frame is None and fraction >= 0.72:
                    preview_frame = image.convert("RGB").copy()
        finally:
            writer.close()
    finally:
        reader.close()

    if frames_written < 10 or not out.is_file() or out.stat().st_size < 100_000:
        raise RuntimeError("The video encoder produced an incomplete or empty result.")

    radius_solar = 500.0
    luminosity_solar = 20_000.0
    radius_m = radius_solar * R_SUN
    luminosity_w = luminosity_solar * L_SUN
    effective_temperature_k = float((luminosity_w / (4.0 * math.pi * SIGMA_SB * radius_m ** 2)) ** 0.25)
    preview_path = out.with_name(out.stem + "_preview.png")
    if preview_frame is not None:
        preview_frame.save(preview_path)
    report_path = out.with_suffix(".json")
    result = {
        "status": "success", "mode": "nasa_kepler_supernova_lifecycle",
        "path": str(out.resolve()), "output_path": str(out.resolve()),
        "report_path": str(report_path.resolve()), "preview_path": str(preview_path.resolve()),
        "resolution_px": [1920, 1080], "fps": out_fps, "frames": frames_written,
        "duration_s": round(frames_written / out_fps, 3),
        "source_resolution_px": [source_w, source_h],
        "source_type": "NASA-produced artist animation informed by Kepler photometry",
        "source_page": source_page, "source_video": source_url,
        "credit": "NASA Ames Research Center; STScI/G. Bacon",
        "progenitor": {"event": "KSN 2011d", "classification": "red supergiant",
                       "approx_radius_solar": radius_solar,
                       "approx_luminosity_solar": luminosity_solar,
                       "approx_distance_light_years": 1.2e9},
        "calculations": {
            "equation": "L = 4*pi*R^2*sigma*T_eff^4",
            "effective_temperature_K_estimate": effective_temperature_k,
            "inputs": {"radius_m": radius_m, "luminosity_W": luminosity_w},
            "assumption": "Blackbody effective-temperature estimate using NASA article's approximate 500 solar radii and 20,000 solar luminosities; this is not a measured temperature for KSN 2011d.",
            "ejecta_kinetic_energy_equation": "E_kin = 0.5*M_ej*v_ej^2; shown symbolically because this clip does not supply ejecta mass and speed."
        },
        "limitations": [
            "The animation is an artist visualization informed by NASA Kepler photometry, not telescope footage of the star's full lifetime.",
            "The millions-of-years stellar evolution is compressed into seconds; only the shock-breakout observations constrain the event's actual time behavior.",
            "The NASA source calls the progenitor a red supergiant; the video does not identify it as a hypergiant.",
            "Equation overlays are explanatory models and are not a frame-by-frame hydrodynamic calculation."
        ],
        "network_used_for_source": source_download_required,
        "report_path": str(report_path.resolve())
    }
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# ----------------------- request dispatch -----------------------
def _normalize_request_mode(value):
    return str(value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _local_route_natural_language(prompt):
    """Map common unambiguous science requests to local SM19 modes without AI."""
    text = str(prompt or "").strip()
    low = re.sub(r"\s+", " ", text.casefold())
    if not low or len(low.split()) < 2:
        return None
    verb = r"\b(?:calculate|compute|find|estimate|analy[sz]e|render|visuali[sz]e|simulate|animate|create|generate|draw|show|plot|make|want|need|get|retrieve|fetch|download)\b"
    if (re.search(r"\bsm\s*(?:[1-9]|1[0-8]|20)\b|\bsm\s+engines?\b|\bsm\s+engine\s+catalog\b|\bsm\s+modules?\b", low)
            and re.search(r"\b(?:list|show|describe|inspect|check)\b", low)):
        return {"mode": "sm_engine_catalog"}

    # Route explicit user-data intents locally; motion is taken from the supplied
    # frame/time axis and is never inferred from a prompt.
    refers_to_data = bool(re.search(
        r"\b(?:dataset|data|file|measurement|observation|waveform|signal|array|cube|spectrum|fits|cdf|netcdf|hdf5|csv|wav|npy|npz)\b",
        low))
    if refers_to_data and re.search(verb, low):
        wave_spectrum = bool(re.search(
            r"\b(?:fft|fourier|power spectral density|psd|frequency spectrum|spectral analysis)\b", low)
            or (re.search(r"\b(?:waveform|signal|wave)\b", low)
                and re.search(r"\b(?:analy[sz]e|analysis|calculate|compute)\b", low)))
        if wave_spectrum:
            return {"mode": "scientific_wave_spectrum"}
        video_intent = bool(re.search(r"\b(?:video|movie|animate|animation|time[\s-]?series|time[\s-]?lapse)\b", low))
        return {"mode": "render_scientific_data_video" if video_intent else "render_scientific_data"}

    if re.search(r"\b(?:apod|astronomy picture of the day)\b", low) and re.search(verb, low):
        date_match = re.search(r"\b(20\d{2}-\d{2}-\d{2}|\d{6})\b", low)
        return {"mode": "nasa_apod", **({"date": date_match.group(1)} if date_match else {})}

    if (re.search(r"\bnasa\b", low)
            and re.search(r"\b(?:search|find|look up)\b", low)
            and not re.search(r"\b(?:apod|astronomy picture of the day)\b", low)):
        query_match = re.search(r"\b(?:for|about|of)\s+(.+)$", text, flags=re.I)
        query = query_match.group(1).strip(" .?!\"'") if query_match else ""
        if not query:
            query = re.sub(r"(?i).*?\bnasa\b", "", text).strip(" .?!\"'")
            query = re.sub(r"(?i)\b(?:media|image|images|photo|photos|video|videos|search|find|look up)\b", "", query).strip(" .?!\"'")
        if query:
            media_type = "video" if re.search(r"\b(?:video|videos|movie|clip)\b", low) else "image"
            return {"mode": "nasa_search", "query": query, "media_type": media_type}

    if (re.search(r"\b(?:jpl\s+)?horizons\b", low)
            and re.search(r"\b(?:position|positions|orbit|ephemeris|ephemerides|trajectory|vector|vectors)\b", low)
            and re.search(verb, low)):
        bodies = {"sun": "10", "mercury": "199", "venus": "299", "earth": "399",
                 "moon": "301", "mars": "499", "jupiter": "599", "saturn": "699",
                 "uranus": "799", "neptune": "899", "pluto": "999"}
        body = next((name for name in sorted(bodies, key=len, reverse=True)
                     if re.search(rf"\b{re.escape(name)}\b", low)), "earth")
        from datetime import date, timedelta
        start = date.today()
        return {"mode": "jpl_horizons_vectors", "command": bodies[body],
                "target_name": body.title(), "center": "500@0", "start_time": start.isoformat(),
                "stop_time": (start + timedelta(days=7)).isoformat(),
                "step_size": "1 d"}

    # The Sun's effective temperature is inferred from canonical luminosity and
    # radius through Stefan-Boltzmann; those assumptions are included in output.
    if re.search(r"\b(?:sun|solar)\b", low) and re.search(r"\btemperature\b", low) and re.search(r"\b(?:calculate|compute|find|estimate|what|give|tell)\b", low):
        return {"mode": "stellar_temperature", "luminosity_W": L_SUN,
                "radius_m": R_SUN, "reference_body": "Sun"}

    if re.search(r"\b(?:rotating|rotation|spin(?:ning)?)\s+(?:star|sun|stellar)\b|\bstar\s+(?:rotat|spin)", low) and re.search(verb, low):
        params = {"mode": "rotating_star_animation"}
        temp = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\s*k\b", low)
        if temp: params["temperature_K"] = float(temp.group(1))
        period = re.search(r"(?:period|rotation)\s*(?:of|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(hours?|days?|d|h)\b", low)
        if period:
            value, unit = float(period.group(1)), period.group(2)
            params["rotation_period_days"] = value/24.0 if unit.startswith("h") else value
        return params

    if re.search(r"\bsolar\s+system\b", low) and re.search(verb, low):
        return {"mode": "solar_system"}

    if (re.search(r"\b(?:sn\s*1987a|1987a|supernova remnant|remnant ring)\b", low)
            and re.search(r"\b(?:time[\s-]?lapse|video|animation|animate|movie)\b", low)
            and re.search(verb, low)):
        return {"mode": "nasa_supernova_time_lapse"}

    if (re.search(r"\b(?:super\s*nova|supernova)\b", low)
            and re.search(r"\b(?:time[\s-]?lapse|video|animation|animate|movie|render)\b", low)
            and re.search(verb, low)):
        return {"mode": "local_supernova_video"}

    if re.search(r"\bblack[ -]?hole\b", low) and re.search(r"\b(?:video|animation|animate|movie)\b", low) and re.search(verb, low):
        # NASA is a source for theory/parameters; the user's request to render
        # defaults to SM19's local ray-traced model. Fetch NASA media only when
        # the user explicitly says to download/retrieve its published video.
        explicit_nasa_media = (re.search(r"\bnasa\b", low)
                               and re.search(r"\b(?:download|retrieve|fetch|published|official)\b", low))
        supermassive = bool(re.search(r"\bsuper[ -]?massive\b|\bm87\*?\b", low))
        mass_solar = 6.5e9 if supermassive else 10.0
        mass = re.search(r"\bmass\s*(?:of|=|:)?\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)\s*(?:solar masses|solar mass|m_sun|msun)\b", low)
        if mass: mass_solar = float(mass.group(1))
        mode = "nasa_black_hole_video" if explicit_nasa_media else "schwarzschild_black_hole_video"
        params = {"mode": mode, "mass_solar": mass_solar, "width": 1920, "height": 1080,
                  "fps": 24, "frames": 240, "simulation_days": 6.0}
        if supermassive and mass_solar == 6.5e9:
            params["distance_mpc"] = 16.8
        distance = re.search(r"\bdistance\s*(?:of|=|:)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:mpc|megaparsecs?)\b", low)
        if distance: params["distance_mpc"] = float(distance.group(1))
        return params

    if re.search(r"\bblack[ -]?hole\b", low) and re.search(r"\b(?:render|visuali[sz]e|image|picture|draw|create|generate|show)\b", low):
        mass_solar = 6.5e9 if re.search(r"\bsuper[ -]?massive\b|\bm87\*?\b", low) else 10.0
        mass = re.search(r"\bmass\s*(?:of|=|:)?\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)\s*(?:solar masses|solar mass|m_sun|msun)\b", low)
        if mass: mass_solar = float(mass.group(1))
        return {"mode": "schwarzschild_black_hole_image", "mass_solar": mass_solar,
                "distance_mpc": 16.8, "width": 1920, "height": 1080}

    eagle_words = r"\b(?:pillars?\s+of\s+creation|eagle\s+nebula|m\s*16|jwst|james\s+webb|webb)\b"
    if (re.search(r"\b(?:nebula|pillars?\s+of\s+creation|eagle)\b", low) and re.search(r"\b(?:video|animation|animate|movie|fly[\s-]?through|flyover|orbit)\b", low)
            and re.search(verb, low)):
        params = {"mode": "nebula_video", "prompt": text}
        if re.search(r"\b(?:horse\s*head|horsehead|barnard\s*33)\b", low):
            params["model"] = "horsehead"
        elif re.search(eagle_words, low) or re.search(r"\beagle\b", low):
            params["model"] = "eagle"
        return params

    if re.search(eagle_words, low) and re.search(verb, low):
        return {"mode": "eagle_nebula", "prompt": text}

    if (re.search(r"\b(?:horse\s*head|horsehead|barnard\s*33|b\s*33)\b", low)
            and (re.search(verb, low)
                 or re.search(r"\b(?:photo|photograph|image|picture|observation)\b", low))):
        # Image-generation requests use SM19's local equation model, not a downloaded picture.
        return {"mode": "nebula_model", "model": "horsehead", "prompt": text}

    if re.search(r"\bnebula\b", low) and re.search(verb, low):
        return {"mode": "nebula_model", "prompt": text}

    if re.search(r"\b(?:luminosity|brightness)\b", low) and re.search(r"\b(?:sun|solar)\b", low) and re.search(r"\b(?:calculate|compute|find|estimate|what|give|tell)\b", low):
        return {"mode": "stellar_luminosity", "radius_m": R_SUN,
                "temperature_K": float(BlackbodyPhysics.temperature_from_luminosity(L_SUN, R_SUN)),
                "reference_body": "Sun"}

    if re.search(r"\b(?:star|sun|stellar)\b", low) and re.search(r"\b(?:render|visuali[sz]e|create|generate|draw|show|image|picture)\b", low):
        return {"mode": "autonomous_image", "prompt": text}

    return None


def _unsupported_request(prompt, plan=None, registry=None):
    result = {"status": "unsupported_request", "error": "No SM19 calculation or renderer matched this request.",
              "request": str(prompt),
              "supported_modes": ["render_scientific_data", "render_scientific_data_video", "stellar_temperature", "blackbody_spectrum", "stellar_luminosity",
                                  "radiative_flux", "gravity_field", "rotating_star_animation",
                                  "solar_system", "nebula_model", "nebula_video", "nasa_supernova_time_lapse", "nasa_kepler_supernova_lifecycle", "schwarzschild_black_hole_image",
                                  "schwarzschild_black_hole_video", "black_hole_accretion_video",
                                  "autonomous_image", "nasa_black_hole_video", "nasa_search",
                                  "nasa_apod", "jpl_horizons_vectors", "jpl_horizons_observer"]}
    if plan is not None: result["ai_plan"] = plan
    if registry is not None: result["module_registry"] = registry.report()
    return result


def _plot_spectrum(result):
    if not MATPLOTLIB_AVAILABLE: return None
    fig, ax = plt.subplots(figsize=(10, 5)); ax.plot(result["wavelength_nm"], result["spectral_radiance"])
    peak = result["peak_wavelength_m"]*1e9; ax.axvline(peak, ls="--", label=f"Wien peak: {peak:.1f} nm")
    ax.set(xlabel="Wavelength (nm)", ylabel="Spectral radiance (W m^-3 sr^-1)", title=f"Planck spectrum at {result['temperature_K']:g} K")
    ax.set_yscale("log"); ax.grid(True, alpha=.25); ax.legend(); fig.tight_layout(); result["figure"] = fig; plt.show(); return fig


def _sample_implicit_equation(equation, bounds=(-2, 2, -2, 2, -2, 2), resolution=80, config=None):
    if not SYMPY_AVAILABLE: raise RuntimeError("Install SymPy: py -3.13 -m pip install sympy")
    if resolution < 8 or resolution > 300: raise ValueError("resolution must be between 8 and 300 for bounded memory use")
    cfg = config or SM19Config(); x0,x1,y0,y1,z0,z1 = map(float,bounds)
    if x1<=x0 or y1<=y0 or z1<=z0: raise ValueError("Each upper bound must exceed lower bound")
    x,y,z = sp.symbols("x y z"); trans = standard_transformations+(implicit_multiplication_application, convert_xor)
    if "=" in equation:
        left,right=equation.split("=",1)
        expr=parse_expr(left,local_dict={"x":x,"y":y,"z":z},transformations=trans)-parse_expr(right,local_dict={"x":x,"y":y,"z":z},transformations=trans)
    else: expr=parse_expr(equation,local_dict={"x":x,"y":y,"z":z},transformations=trans)
    fn=sp.lambdify((x,y,z),expr,modules="numpy"); ax=np.linspace(x0,x1,resolution); ay=np.linspace(y0,y1,resolution); az=np.linspace(z0,z1,resolution); pts=[]
    xx,yy=np.meshgrid(ax,ay,indexing="ij")
    for zv in az:
        zz=np.full_like(xx,zv)
        try: val=np.broadcast_to(np.asarray(fn(xx,yy,zz),float),xx.shape)
        except Exception as e: raise ValueError("Could not evaluate equation; use x, y, z and numeric expressions") from e
        finite=np.isfinite(val)
        if not finite.any(): continue
        tol=max(1e-8,float(np.nanpercentile(np.abs(val[finite]),90))/resolution*.8)
        mask=finite & (np.abs(val)<=tol)
        if mask.any(): pts.append(np.column_stack((xx[mask],yy[mask],zz[mask])))
    p=np.concatenate(pts) if pts else np.empty((0,3))
    if len(p)>cfg.max_particles: p=p[np.linspace(0,len(p)-1,cfg.max_particles).astype(int)]
    engine=SM19RenderEngine(cfg).load_dataset(ScientificDataset(positions=p))
    return {"status":"success","mode":"implicit_equation_surface","equation":equation,"surface_points":len(p),"positions":p,"engine":engine,"model":"numerically sampled implicit surface; sampling tolerance limits accuracy"}


def _discover_physics_libraries():
    """Discover scientific packages actually installed; never claim missing packages ran."""
    names = ("astropy", "scipy", "sympy", "einsteinpy", "qutip", "pennylane", "qiskit", "numba", "torch")
    found = {}
    for name in names:
        try:
            mod = importlib.import_module(name)
            found[name] = str(getattr(mod, "__version__", "available"))
        except Exception:
            continue
    return found


def _blackbody_rgb_from_planck(temperature_map, samples=48):
    """Derive visible RGB from Planck spectral radiance, not a hand-painted palette.

    This is a coarse spectral-to-RGB approximation; it is not a full instrument response
    or atmosphere/radiative-transfer calculation.
    """
    t = np.asarray(temperature_map, dtype=np.float64)
    visible_nm = np.linspace(380.0, 780.0, int(samples))
    wavelength_m = visible_nm * 1e-9
    radiance = BlackbodyPhysics.planck_spectrum(wavelength_m[None, None, :], np.maximum(t[..., None], 1.0))
    # Broad spectral response curves approximate the CIE colour-matching response.
    # Integrate calculated Planck radiance through these broad channels.
    responses = np.stack([
        np.exp(-0.5*((visible_nm-610.0)/48.0)**2),
        np.exp(-0.5*((visible_nm-545.0)/38.0)**2),
        np.exp(-0.5*((visible_nm-450.0)/30.0)**2),
    ], axis=0)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    rgb = integrate(radiance[..., None, :] * responses[None, None, :, :], wavelength_m, axis=-1)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    peak = np.max(rgb, axis=-1, keepdims=True)
    rgb = rgb / np.maximum(peak, 1e-300)
    # Compress dynamic range for display; radiance values are retained separately in report.
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 1.0/2.2)
    return rgb.astype(np.float32)


def autonomous_physics_image(prompt="generate a scientifically grounded star", output_path=None,
                             size=768, temperature_K=None, mass_solar=1.0,
                             radius_solar=1.0, seed=19, show=True):
    """Autonomously render a physics-derived image and save its calculation report.

    Scene choice is inferred from a minimal prompt. Stellar surface colours are derived
    from Planck spectral radiance. Gravity/luminosity/Wien peak are calculated using SM19
    physics routines. A black-hole request is clearly marked as a simplified visualization;
    this function does not pretend to implement full GR ray tracing or quantum gravity.
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Autonomous image output requires matplotlib: pip install matplotlib")
    prompt_text = str(prompt or "star").strip()
    low = prompt_text.casefold()
    size = max(128, min(int(size), 1024))
    if temperature_K is None:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*k\b", low)
        temperature_K = float(m.group(1)) if m else (1.5e6 if "neutron star" in low else 5778.0)
    temperature_K = float(temperature_K)
    mass_solar = float(mass_solar); radius_solar = float(radius_solar)
    if temperature_K <= 0 or mass_solar <= 0 or radius_solar <= 0:
        raise ValueError("temperature_K, mass_solar, and radius_solar must be positive")

    kind = "black_hole_concept" if "black hole" in low or "blackhole" in low else (
        "neutron_star" if "neutron star" in low else "stellar_surface")
    if kind == "black_hole_concept":
        # A dark compact-object core plus a physically calculated thermal emitter field.
        # No accretion disk is asserted to exist unless the user explicitly requests a hypothetical one.
        yy, xx = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
        rr = np.sqrt(xx*xx + yy*yy)
        rg = G_NEWTON * mass_solar * M_SUN / C_LIGHT**2
        rs = 2.0 * rg
        # Screen coordinates are dimensionless illustration coordinates, not a ray-traced image.
        temperature = np.zeros((size, size), dtype=np.float64)
        disk_requested = any(w in low for w in ("disk", "accretion", "dust", "glow", "ring"))
        if disk_requested:
            disk = (rr > 0.22) & (rr < 0.72) & (np.abs(yy) < 0.17 + 0.07*np.abs(xx))
            temperature[disk] = temperature_K * np.maximum(0.12, 1.0 - 0.82*np.abs(rr[disk]-0.22)/0.5)
        rgb = _blackbody_rgb_from_planck(np.maximum(temperature, 1.0))
        rgb[temperature <= 0] = np.array([0.002, 0.003, 0.008], dtype=np.float32)
        core = rr <= 0.22
        rgb[core] = 0.0
        model_note = "Simplified black-hole concept render; not GR ray tracing. Any disk/ring is hypothetical unless supported by supplied observations."
        calculations = {"mass_kg": mass_solar*M_SUN, "gravitational_radius_m": rg, "Schwarzschild_radius_m": rs,
                        "disk_assumed": bool(disk_requested), "image_coordinates": "dimensionless display coordinates; not calibrated physical distances"}
    else:
        tmap, mask = ThermalImager.stellar_disk(size=size, center_temperature_K=temperature_K,
                                                edge_temperature_fraction=0.72 if kind == "neutron_star" else 0.78,
                                                radius_fraction=0.43)
        rgb = _blackbody_rgb_from_planck(tmap)
        rgb[~mask] = np.array([0.002, 0.003, 0.008], dtype=np.float32)
        luminosity = float(BlackbodyPhysics.luminosity(radius_solar*R_SUN, temperature_K))
        peak_m = float(BlackbodyPhysics.wien_peak_wavelength(temperature_K))
        calculations = {"temperature_K": temperature_K, "mass_kg": mass_solar*M_SUN,
                        "radius_m": radius_solar*R_SUN, "blackbody_luminosity_W": luminosity,
                        "wien_peak_wavelength_m": peak_m,
                        "surface_flux_W_m2": float(BlackbodyPhysics.bolometric_flux(temperature_K))}
        model_note = "Blackbody stellar-surface approximation with limb temperature profile; not a detailed atmosphere or magnetosphere simulation."

    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / f"sm19_physics_{int(time.time())}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(str(out), np.clip(rgb, 0, 1))
    if show:
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(np.clip(rgb, 0, 1), origin="lower")
        ax.set_title(f"SM19 autonomous physics render — {kind.replace('_', ' ')}")
        ax.set_axis_off(); fig.tight_layout(); plt.show()
    else:
        fig = None
    try:
        import scipy.constants as scipy_constants
        constants_backend = "scipy.constants available (not all SM19 equations are provided by SciPy)"
    except Exception:
        constants_backend = "SM19 SI constants; install SciPy/Astropy for additional constants"
    report = {"status": "success", "mode": "autonomous_physics_image", "path": str(out.resolve()),
              "prompt": prompt_text, "scene_type": kind, "image_size": [size, size],
              "physics_calculations": calculations, "model_limitations": model_note,
              "physics_libraries_discovered": _discover_physics_libraries(),
              "constants_backend": constants_backend,
              "equations_used": ["Planck spectral radiance (SM19 BlackbodyPhysics)",
                                 "Wien displacement law (SM19 BlackbodyPhysics; stellar scenes)",
                                 "Stefan-Boltzmann flux and spherical luminosity (SM19 BlackbodyPhysics; stellar scenes)",
                                 "Schwarzschild/gravitational radius relation (SM19 SI constants; black-hole scene)"],
              "rgb_method": "integrated calculated visible-band Planck spectrum through broad RGB response curves",
              "figure": fig}
    report_path = out.with_suffix(".json")
    report_path.write_text(json.dumps({k:v for k,v in report.items() if k != "figure"}, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    return report


def render_rotating_star_animation(output_path=None, size=512, frames=48, fps=12,
                                  temperature_K=5778.0, mass_solar=1.0,
                                  radius_solar=1.0, rotation_period_days=25.05,
                                  seed=19, show=False):
    """Render a local GIF/MP4 of a rotating, textured stellar sphere.

    The surface pattern is attached to spherical coordinates and rotates with the
    star. Pixel colors use a coarse Planck spectrum; this remains an illustrative
    blackbody surface, not a magnetohydrodynamic stellar-evolution simulation.
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Rotating-star output requires matplotlib. Install with: pip install matplotlib")
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Rotating-star GIF output requires Pillow. Install with: pip install pillow") from exc
    size, frames, fps = int(size), int(frames), int(fps)
    size = max(128, min(size, 768))
    if frames < 2 or frames > 180 or fps < 1 or fps > 60:
        raise ValueError("frames must be 2..180 and fps must be 1..60")
    temperature_K, mass_solar = float(temperature_K), float(mass_solar)
    radius_solar, rotation_period_days = float(radius_solar), float(rotation_period_days)
    if min(temperature_K, mass_solar, radius_solar, rotation_period_days) <= 0:
        raise ValueError("Temperature, mass, radius, and rotation period must be positive")

    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / "sm19_rotating_star.gif"
    if out.suffix.lower() not in (".gif", ".mp4"):
        out = out.with_suffix(".gif")
    out.parent.mkdir(parents=True, exist_ok=True)

    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    rho2 = xx*xx + yy*yy
    visible = rho2 <= 1.0
    z = np.sqrt(np.maximum(0.0, 1.0-rho2))
    mu = z  # cosine of the angle between surface normal and line of sight
    lat = np.arcsin(np.clip(yy, -1.0, 1.0))

    # A co-rotating cool spot creates visible surface structure. It is a declared
    # illustration parameter, not a measured feature of a specific star.
    rng = np.random.default_rng(int(seed))
    spot_lat = float(rng.uniform(-0.45, 0.45))
    spot_lon = float(rng.uniform(-np.pi, np.pi))
    spot_sigma = 0.18
    limb_factor = np.clip((0.72 + 0.28*mu) * np.sqrt(np.maximum(mu, 0.0)), 0.0, 1.0)
    background = np.zeros((size, size, 3), dtype=np.float32)
    background[:] = (0.003, 0.004, 0.012)
    min_temperature = temperature_K*(1.0-0.48)
    star_temperature_lut = np.linspace(min_temperature, temperature_K, 512)[None, :]
    sm_engine_results = {}
    try:
        radiation_engine, radiation_source = _sm19_optional_engine_instance(9)
        color_lut = _sm19_rgb_from_radiation_engine(star_temperature_lut, radiation_engine)[0]
        sm_engine_results["SM9"] = {
            "status": "used_for_stellar_surface_rgb",
            "source": radiation_source,
            "spectral_model": "SM9 Planck spectral radiance integrated over broad visible RGB response curves",
            "visible_wavelength_range_nm": [380.0, 780.0],
            "temperature_range_K": [float(min_temperature), float(temperature_K)],
        }
    except Exception as exc:
        color_lut = _blackbody_rgb_from_planck(star_temperature_lut)[0]
        sm_engine_results["SM9"] = {
            "status": "unavailable_fallback_used",
            "error": f"{type(exc).__name__}: {exc}",
            "fallback": "SM19 local Planck spectrum",
        }
    try:
        stellar_engine, stellar_source = _sm19_optional_engine_instance(8)
        stellar_model = stellar_engine.analyze_star(stellar_engine.create_star(mass_solar))
        sm_engine_results["SM8"] = {
            "status": "independent_stellar_model_cross_check",
            "source": stellar_source,
            "results": stellar_model,
            "comparison_to_render_inputs": {
                "render_radius_m": radius_solar * R_SUN,
                "SM8_radius_m": float(stellar_model["radius_m"]),
                "render_temperature_K": temperature_K,
                "SM8_effective_temperature_K": float(stellar_model["effective_temperature_K"]),
                "note": "SM8 model outputs are reported as an independent simplified stellar-evolution estimate; explicit render temperature/radius remain the values used for frames.",
            },
        }
    except Exception as exc:
        sm_engine_results["SM8"] = {
            "status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}

    # The texture lives in longitude/latitude and is looked up after each phase
    # shift, so it conforms to the sphere instead of being painted over a 2-D disk.
    lon = np.arctan2(xx, np.maximum(z, 1e-9))
    frames_rgb = []
    for i in range(frames):
        phase = 2*np.pi*i/frames
        delta_lon = (lon + phase - spot_lon + np.pi) % (2*np.pi) - np.pi
        angular_distance2 = (lat-spot_lat)**2 + (np.cos(spot_lat)*delta_lon)**2
        spot = np.exp(-0.5*angular_distance2/(spot_sigma**2))
        local_temperature = temperature_K * (1.0 - 0.48*spot)
        color_index = np.clip(((local_temperature-min_temperature)/(temperature_K-min_temperature)*511).astype(np.int32), 0, 511)
        rgb = color_lut[color_index]
        rgb *= limb_factor[..., None]
        rgb[~visible] = background[~visible]
        frames_rgb.append(Image.fromarray(np.clip(rgb*255.0, 0, 255).astype(np.uint8), mode="RGB"))

    if out.suffix.lower() == ".gif":
        frames_rgb[0].save(out, save_all=True, append_images=frames_rgb[1:],
                            duration=max(1, int(round(1000/fps))), loop=0,
                            optimize=False, disposal=2)
    else:
        try:
            import imageio.v2 as imageio
            import imageio_ffmpeg  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("MP4 output requires imageio and imageio-ffmpeg; use a .gif path or install both") from exc
        with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=8,
                                macro_block_size=16, pixelformat="yuv420p") as writer:
            for frame in frames_rgb:
                writer.append_data(np.asarray(frame))

    mass_kg, radius_m = mass_solar*M_SUN, radius_solar*R_SUN
    period_s = rotation_period_days*86400.0
    omega = 2*np.pi/period_s
    equatorial_speed = omega*radius_m
    surface_gravity = G_NEWTON*mass_kg/radius_m**2
    centrifugal_acceleration = omega**2*radius_m
    break_up_period_s = 2*np.pi*np.sqrt(radius_m**3/(G_NEWTON*mass_kg))
    report = {
        "status": "success", "mode": "rotating_star_animation",
        "path": str(out.resolve()), "format": out.suffix.lower().lstrip("."),
        "image_size_px": [size, size], "frames": frames, "fps": fps,
        "duration_seconds": frames/fps,
        "physical_parameters": {"temperature_K": temperature_K, "mass_kg": mass_kg,
                                "radius_m": radius_m, "rotation_period_days": rotation_period_days},
        "sm_engine_results": sm_engine_results,
        "calculations": {"angular_velocity_rad_s": omega,
                         "equatorial_rotation_speed_m_s": equatorial_speed,
                         "surface_gravity_m_s2": surface_gravity,
                         "centrifugal_acceleration_m_s2": centrifugal_acceleration,
                         "breakup_period_seconds": break_up_period_s,
                         "blackbody_luminosity_W": float(BlackbodyPhysics.luminosity(radius_m, temperature_K)),
                         "wien_peak_wavelength_m": float(BlackbodyPhysics.wien_peak_wavelength(temperature_K))},
        "model": "spherical blackbody surface with a co-rotating illustrative cool spot and projected limb darkening",
        "limitations": ["No stellar interior, magnetic-field, convection, or atmosphere simulation.",
                        "The spot is synthetic and is not an observation.",
                        "RGB is a coarse display mapping of Planck spectral radiance."],
    }
    report_path = out.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    if show:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(np.asarray(frames_rgb[0]), origin="lower")
        ax.set_title("SM19 rotating-star model (synthetic surface feature)")
        ax.set_axis_off(); fig.tight_layout(); plt.show()
        report["figure"] = fig
    return report


def render_solar_system(output_path=None, epoch_days=0.0, show=False):
    """Render a local approximate coplanar solar system and calculate Kepler periods.

    Mean Sun distances and diameters are rounded from NASA NSSDCA's Planetary
    Fact Sheet. Circular coplanar orbits are used for a clear local illustration;
    request JPL Horizons modes for epoch-specific observed ephemerides.
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Solar-system rendering requires matplotlib. Install with: pip install matplotlib")
    planets = [
        ("Mercury", 57.9e9, 4_879.0, "#b9a58c"),
        ("Venus", 108.2e9, 12_104.0, "#e5c27a"),
        ("Earth", 149.6e9, 12_756.0, "#4da6ff"),
        ("Mars", 228.0e9, 6_792.0, "#e36a4b"),
        ("Jupiter", 778.5e9, 142_984.0, "#d7aa7a"),
        ("Saturn", 1_432.0e9, 120_536.0, "#dfca8f"),
        ("Uranus", 2_867.0e9, 51_118.0, "#8bd7dc"),
        ("Neptune", 4_515.0e9, 49_528.0, "#5577dc"),
    ]
    epoch_days = float(epoch_days)
    theta = np.linspace(0, 2*np.pi, 720)
    reports = []
    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / "sm19_solar_system.png"
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        out = out.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#05070c")
    ax.set_facecolor("#05070c")
    ax.plot(0, 0, marker="o", markersize=16, color="#ffd75e", label="Sun")
    for index, (name, a_m, diameter_km, color) in enumerate(planets):
        omega = math.sqrt(G_NEWTON*M_SUN/a_m**3)
        period_s = 2*np.pi/omega
        phase0 = index*0.71
        phase = phase0+omega*epoch_days*86400.0
        x_au, y_au = (a_m/AU)*np.cos(theta), (a_m/AU)*np.sin(theta)
        ax.plot(x_au, y_au, color="#687080", linewidth=0.65, alpha=0.48)
        px, py = (a_m/AU)*math.cos(phase), (a_m/AU)*math.sin(phase)
        # Planet display diameters are enlarged for legibility; orbital distances
        # retain their relative scale in AU.
        marker_size = 5.0 + 1.8*np.sqrt(diameter_km/4_879.0)
        ax.scatter([px], [py], s=marker_size**2, color=color, edgecolors="white", linewidths=0.45, zorder=3)
        inner_offsets = {"Mercury": (-18, 23), "Venus": (20, -27), "Earth": (45, 24), "Mars": (-45, 25)}
        ax.annotate(name, (px, py), xytext=inner_offsets.get(name, (5, 5)),
                    textcoords="offset points", color="white", fontsize=8)
        reports.append({"name": name, "mean_distance_m": a_m, "mean_distance_AU": a_m/AU,
                        "diameter_km": diameter_km, "kepler_period_seconds": period_s,
                        "kepler_period_days": period_s/86400.0,
                        "position_AU": [px, py, 0.0], "orbital_speed_m_s": omega*a_m})
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-32, 32); ax.set_ylim(-32, 32)
    ax.set_xlabel("X (AU)", color="white"); ax.set_ylabel("Y (AU)", color="white")
    ax.tick_params(colors="#cbd2df")
    ax.set_title("SM19 approximate Solar System — coplanar circular orbits", color="white")
    ax.grid(alpha=0.12, color="white")
    ax.text(0.02, 0.02, "Orbit distances scaled; planet sizes enlarged. Keplerian illustration, not live ephemerides.",
            transform=ax.transAxes, color="#cbd2df", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    if show: plt.show()
    else: plt.close(fig)
    report = {"status": "success", "mode": "solar_system", "path": str(out.resolve()),
              "epoch_days_from_model_epoch": epoch_days, "units": {"position": "AU", "period": "s/day", "speed": "m/s"},
              "bodies": reports, "data_source": "NASA NSSDCA Planetary Fact Sheet; rounded mean Sun distances and diameters",
              "data_source_url": "https://nssdc.gsfc.nasa.gov/planetary/factsheet/",
              "model": "Newtonian two-body circular coplanar orbits around a fixed Sun",
              "limitations": ["Planet sizes are enlarged in the image and not to scale.",
                              "Circular orbits omit eccentricity, inclination, perturbations, and epoch calibration.",
                              "Use JPL Horizons modes for date-specific ephemerides."]}
    report_path = out.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    if show: report["figure"] = fig
    return report



class JPLHorizonsClient:
    """Conservative JPL Horizons API client with in-process cache and serial requests.

    Horizons is used for ephemerides/orbital state, not as a universal image or
    physics-formula API. Requests are cached and serialized to respect fair use.
    """
    ENDPOINT = "https://ssd.jpl.nasa.gov/api/horizons.api"
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def query(cls, params, timeout=35):
        from urllib.parse import urlencode
        clean = {str(k): str(v) for k, v in params.items() if v is not None}
        clean.setdefault("format", "json")
        key = tuple(sorted(clean.items()))
        with cls._lock:
            if key in cls._cache:
                cached = dict(cls._cache[key])
                cached["cache_hit"] = True
                return cached
            url = cls.ENDPOINT + "?" + urlencode(clean)
            req = urllib.request.Request(url, headers={
                "User-Agent": "Anjay-SM19-ScientificRenderer/1.0 (JPL Horizons API client)",
                "Accept": "application/json"
            })
            try:
                with urllib.request.urlopen(req, timeout=float(timeout)) as response:
                    payload = json.loads(response.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:1500]
                raise RuntimeError(f"JPL Horizons HTTP {exc.code}: {body}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"JPL Horizons request failed: {exc}") from exc
            if not isinstance(payload, dict):
                raise RuntimeError("JPL Horizons returned an unexpected response format")
            if payload.get("error"):
                raise ValueError(f"JPL Horizons API error: {payload['error']}")
            payload["cache_hit"] = False
            cls._cache[key] = dict(payload)
            return payload

    @classmethod
    def vectors(cls, command="399", center="500@0", start_time=None,
                stop_time=None, step_size="1 d", timeout=35):
        if start_time is None or stop_time is None:
            from datetime import date, timedelta
            start_date = date.today() if start_time is None else date.fromisoformat(str(start_time)[:10])
            if start_time is None:
                start_time = start_date.isoformat()
            if stop_time is None:
                stop_time = (start_date + timedelta(days=7)).isoformat()
        return cls.query({
            "format": "json", "COMMAND": command, "EPHEM_TYPE": "VECTORS",
            "CENTER": center, "START_TIME": start_time, "STOP_TIME": stop_time,
            "STEP_SIZE": step_size, "REF_PLANE": "ECLIPTIC",
            "OUT_UNITS": "AU-D", "VEC_TABLE": "2", "VEC_CORR": "NONE"
        }, timeout=timeout)

    @classmethod
    def observer(cls, command="399", center="500@399", start_time="2026-01-01",
                 stop_time="2026-01-02", step_size="1 h", timeout=35):
        return cls.query({
            "format": "json", "COMMAND": command, "EPHEM_TYPE": "OBSERVER",
            "CENTER": center, "START_TIME": start_time, "STOP_TIME": stop_time,
            "STEP_SIZE": step_size, "QUANTITIES": "1,9,20,23,24,29",
            "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES"
        }, timeout=timeout)



class NASADataClient:
    """Optional NASA public-data connections. Local SM19 renderers do not depend on these.

    NASA Image and Video Library searches retrieve existing public media; APOD Basic
    retrieves NASA's Astronomy Picture of the Day metadata. JPL Horizons remains separate
    for ephemerides. The APOD Basic WordPress API is used instead of the retiring legacy
    api.nasa.gov/planetary/apod endpoint.
    """
    IMAGE_SEARCH_ENDPOINT = "https://images-api.nasa.gov/search"
    APOD_ENDPOINT = "https://science.nasa.gov/wp-json/wp/v2/apod-basic"

    @staticmethod
    def _get_json(url, timeout=30):
        req = urllib.request.Request(url, headers={
            "User-Agent": "Anjay-SM19-ScientificRenderer/1.1",
            "Accept": "application/json"
        })
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as response:
                return json.loads(response.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:1500]
            raise RuntimeError(f"NASA API HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"NASA API request failed: {exc}") from exc

    @classmethod
    def search_media(cls, query, media_type="image", page=1, timeout=30):
        from urllib.parse import urlencode
        url = cls.IMAGE_SEARCH_ENDPOINT + "?" + urlencode({
            "q": str(query), "media_type": str(media_type), "page": int(page)
        })
        data = cls._get_json(url, timeout)
        items = []
        for item in data.get("collection", {}).get("items", []):
            meta = item.get("data", [{}])[0]
            links = item.get("links", [])
            hrefs = [x.get("href") for x in links if x.get("href")]
            items.append({"title": meta.get("title"), "description": meta.get("description"),
                          "date_created": meta.get("date_created"), "nasa_id": meta.get("nasa_id"),
                          "media_type": meta.get("media_type"), "asset_urls": hrefs,
                          "metadata": meta})
        return {"status": "success", "source": cls.IMAGE_SEARCH_ENDPOINT,
                "query": str(query), "items": items,
                "total_hits": data.get("collection", {}).get("metadata", {}).get("total_hits")}

    @classmethod
    def apod(cls, date=None, timeout=30):
        from urllib.parse import urlencode
        if date:
            from datetime import datetime
            date_text = str(date).strip()
            try:
                if len(date_text) == 6 and date_text.isdigit():
                    date_code = date_text
                    parsed_date = datetime.strptime(date_code, "%y%m%d").date()
                else:
                    parsed_date = datetime.strptime(date_text, "%Y-%m-%d").date()
                    date_code = parsed_date.strftime("%y%m%d")
            except ValueError as exc:
                raise ValueError("APOD date must be YYYY-MM-DD or NASA's legacy YYMMDD date code") from exc
            endpoint = f"{cls.APOD_ENDPOINT}/{date_code}"
            record = cls._get_json(endpoint, timeout)
            if not isinstance(record, dict):
                raise RuntimeError("NASA APOD Basic returned an unexpected single-date response")
            requested_date = parsed_date.isoformat()
        else:
            endpoint = cls.APOD_ENDPOINT + "?" + urlencode({"page": 1, "per_page": 1})
            records = cls._get_json(endpoint, timeout)
            if not isinstance(records, list) or not records:
                raise RuntimeError("NASA APOD Basic returned no latest APOD record")
            record = records[0]
            requested_date = None
        return {"status": "success", "source": cls.APOD_ENDPOINT,
                "requested_date": requested_date, "data": record,
                "note": "NASA APOD Basic metadata/media; retrieved from NASA and not generated by SM19."}

_HORIZONS_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"


def _parse_horizons_vectors(raw_text):
    """Extract position/velocity triples from Horizons' $$SOE/$$EOE section.

    A VEC_TABLE=2 record is: an epoch line ("2461041.5 = A.D. ..."), then "X = .. Y = .. Z = ..", then
    "VX= .. VY= .. VZ= ..". Records are split at the epoch lines so one record can never read values from
    the next, and X/Y/Z are anchored so that "VX=" is not mistaken for "X=" (the old parser did both, which
    returned the next record's velocity as every row's position).
    """
    if not isinstance(raw_text, str):
        return []
    match = re.search(r"\$\$SOE(.*?)\$\$EOE", raw_text, flags=re.S)
    if not match:
        return []
    num = _HORIZONS_NUM
    pos_re = re.compile(rf"(?<![A-Za-z])X\s*=\s*({num}).*?(?<![A-Za-z])Y\s*=\s*({num}).*?(?<![A-Za-z])Z\s*=\s*({num})")
    vel_re = re.compile(rf"(?<![A-Za-z])VX\s*=\s*({num}).*?(?<![A-Za-z])VY\s*=\s*({num}).*?(?<![A-Za-z])VZ\s*=\s*({num})")

    def triple(m):
        return [float(m.group(j).replace("D", "E").replace("d", "e")) for j in (1, 2, 3)]

    records, current = [], None
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "=" in line and ("A.D." in line or "JD" in line):
            current = {"epoch": line, "lines": []}
            records.append(current)
        elif current is not None:
            current["lines"].append(line)
    rows = []
    for record in records:
        pos = vel = None
        for line in record["lines"]:
            if pos is None:
                m = pos_re.search(line)
                if m:
                    pos = triple(m)
            if vel is None:
                m = vel_re.search(line)
                if m:
                    vel = triple(m)
        if pos is not None:
            rows.append({"epoch": record["epoch"], "position_AU": pos, "velocity_AU_per_day": vel})
    return rows


def render_horizons_vectors(result, output_path=None, show=True):
    """Plot real JPL Horizons vector samples; visual axes are in AU."""
    raw = result.get("result", "")
    rows = _parse_horizons_vectors(raw)
    image_out = Path(output_path) if output_path else Path(SM19Config().output_dir) / "sm19_jpl_horizons_vectors.png"
    report_out = image_out.with_suffix(".json")
    display_target = (result.get("target_name") or result.get("requested_target")
                      or result.get("targetname") or "target")
    report = {"status": "success", "mode": "jpl_horizons_vectors",
              "signature": result.get("signature"), "target": display_target,
              "source": JPLHorizonsClient.ENDPOINT, "cache_hit": result.get("cache_hit", False),
              "units": {"position": "AU", "velocity": "AU/day"},
              "sample_count": len(rows), "samples": rows,
              "image_path": None,
              "data_provenance": "JPL Horizons API response",
              "limitations": "This plots ephemeris samples; it is not a surface image or a full physical simulation."}
    if rows and MATPLOTLIB_AVAILABLE:
        image_out.parent.mkdir(parents=True, exist_ok=True)
        pos = np.asarray([r["position_AU"] for r in rows], dtype=float)
        fig = plt.figure(figsize=(9,7)); ax = fig.add_subplot(111, projection="3d")
        ax.plot(pos[:,0], pos[:,1], pos[:,2], marker=".", linewidth=1)
        ax.scatter(pos[0,0],pos[0,1],pos[0,2],label="first sample")
        ax.scatter(pos[-1,0],pos[-1,1],pos[-1,2],label="last sample")
        ax.set_xlabel("X (AU)"); ax.set_ylabel("Y (AU)"); ax.set_zlabel("Z (AU)")
        ax.set_title(f"JPL Horizons trajectory: {display_target}")
        ax.legend(); fig.tight_layout()
        fig.savefig(image_out, dpi=160, bbox_inches="tight")
        report["image_path"] = str(image_out.resolve())
        report["path"] = report["image_path"]
        if show: plt.show()
        report["figure"] = fig
    elif rows:
        report["status"] = "success_data_only"
        report["render_note"] = "JPL vector data were retrieved, but matplotlib is unavailable, so no image was saved."
    elif not rows:
        report["status"] = "data_returned_no_parseable_vectors"
        report["raw_result_preview"] = raw[:5000]
    report["report_path"] = str(report_out.resolve())
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps({k: v for k, v in report.items() if k != "figure"},
                                     indent=2, default=str), encoding="utf-8")
    return report


# Tunable constants of the JWST-style grade (see _sm19_jwst_compose).
HAZE_BASE, HAZE_BIG, HAZE_MID = 0.36, 0.20, 0.09
HAZE_COLOUR = (0.14, 0.26, 0.64)
HAZE_EXTINCTION = 1.5
BODY_COLOUR = (0.16, 0.085, 0.05)
DUST_GAIN, DUST_GAMMA, RIM_GAIN, RIM_MIX = 0.85, 1.30, 2.0, 0.80

_EAGLE_MORPHOLOGIES = ("eagle", "eagle_nebula", "pillars_of_creation", "jwst_pillars", "webb_pillars")


def _sm19_fbm_field(size, seed, beta):
    """Unit-variance random field with power spectrum ~ k^-beta (FFT-filtered Gaussian noise). Purely procedural."""
    rng_f = np.random.default_rng(int(seed))
    spectrum = np.fft.rfft2(rng_f.standard_normal((size, size)).astype(np.float32))
    ky = np.fft.fftfreq(size).astype(np.float32)[:, None]
    kx = np.fft.rfftfreq(size).astype(np.float32)[None, :]
    k = np.sqrt(kx*kx + ky*ky)
    k[0, 0] = 1.0
    spectrum = spectrum * (k ** (-0.5*beta))
    spectrum[0, 0] = 0.0
    field = np.fft.irfft2(spectrum, s=(size, size)).astype(np.float32)
    return (field - field.mean()) / max(float(field.std()), 1e-6)


def _sm19_jwst_compose(raw_rgb, gold_map, tau_map, size, seed, cyan_map=None):
    """False-colour grade in the style of JWST NIRCam pillar images, built from SM19's own maps (no image data).

    Layers: (1) mottled royal-blue background haze, dimmed where dust is in front of it; (2) dust glow, mapped through a
    rust -> amber -> pale-gold ramp; (3) cyan-white ionised rims from the blue-weighted emission. Colours are a display
    choice (infrared bands are mapped to visible colours in real NIRCam images too), not calibrated photometry.
    Returns (rgb float image in 0..1, per-pixel dust transmission used to dim stars behind the pillars).
    """
    def norm(a, p):
        return np.clip(a / max(float(np.quantile(a, p)), 1e-9), 0.0, None)
    gold = norm(gold_map, 0.996)
    blue = norm(0.35*raw_rgb[..., 1] + 0.65*raw_rgb[..., 2], 0.997)
    if cyan_map is not None:
        # cyan lives in the ionised shell just OUTSIDE the lit dust surface, so it frames the gold edge instead of stacking on it
        blue = np.maximum(norm(cyan_map, 0.995), 0.30*blue)
    trans = np.exp(-HAZE_EXTINCTION*np.clip(tau_map, 0.0, 8.0)).astype(np.float32)
    yy, xx = np.mgrid[1.0:-1.0:complex(size), -1.0:1.0:complex(size)]
    side = np.clip(0.5 + 0.28*(xx + yy), 0.0, 1.0)
    big = _sm19_fbm_field(size, seed + 11, 3.1)
    mid = _sm19_fbm_field(size, seed + 12, 2.2)
    haze = np.clip(HAZE_BASE + 0.13*side + HAZE_BIG*big + HAZE_MID*mid, 0.04, 1.0).astype(np.float32)
    haze_rgb = haze[..., None] * np.asarray(HAZE_COLOUR, dtype=np.float32)
    g = (1.0 - np.exp(-DUST_GAIN*gold)) ** DUST_GAMMA
    stops = [0.0, 0.30, 0.65, 1.0]
    ramp = np.asarray([[0.06, 0.03, 0.02], [0.44, 0.21, 0.07], [0.84, 0.55, 0.16], [1.0, 0.80, 0.42]], dtype=np.float32)
    dust = np.stack([np.interp(g, stops, ramp[:, c]) for c in range(3)], axis=-1).astype(np.float32)
    b = 1.0 - np.exp(-RIM_GAIN*blue)
    rim = b[..., None] * np.asarray([0.55, 0.85, 1.0], dtype=np.float32) * (1.0 - 0.75*g[..., None])
    opacity = (1.0 - trans)[..., None]
    texture = np.clip(0.75 + 0.25*_sm19_fbm_field(size, seed + 13, 2.0), 0.3, 1.3)[..., None]
    body = opacity * texture * np.asarray(BODY_COLOUR, dtype=np.float32)       # dark rust-brown dust body
    rgb = haze_rgb*trans[..., None] + body + dust + RIM_MIX*rim
    rgb = rgb / (1.0 + 0.55*np.clip(rgb - 0.72, 0.0, None))
    return np.clip(rgb, 0.0, 1.0).astype(np.float32), trans


def _sm19_draw_jwst_spikes(rgb, xs, ys, amps, colours, size):
    """JWST-style diffraction pattern on the brightest stars: six long spikes (vertical plus two pairs at +-30 degrees
    from horizontal) and two short faint horizontal ones, drawn with anti-aliased (bilinear) line splatting."""
    n = len(amps)
    order = np.argsort(amps)[-max(8, n//140):]
    base_len = max(12.0, size/36.0)
    angles = [(90.0, 1.0), (270.0, 1.0), (30.0, 0.9), (210.0, 0.9), (150.0, 0.9), (330.0, 0.9), (0.0, 0.28), (180.0, 0.28)]
    for i in order:
        amp = float(amps[i])
        if amp < 0.40:
            continue
        sx, sy = float(xs[i]), float(ys[i])
        colour = np.asarray(colours[i], dtype=np.float32)
        length = base_len*(0.45 + 0.9*min(amp/1.8, 1.0))
        s = np.arange(0.0, length, 0.5, dtype=np.float32)
        for ang, rel in angles:
            th = math.radians(ang)
            px = sx + s*math.cos(th)
            py = sy - s*math.sin(th)
            prof = (amp*0.24*rel*np.exp(-s/(0.34*length))).astype(np.float32)
            x0 = np.floor(px).astype(np.int64); y0 = np.floor(py).astype(np.int64)
            fx = (px - x0).astype(np.float32); fy = (py - y0).astype(np.float32)
            for ddx, ddy, w in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)), (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
                xi = x0 + ddx; yi = y0 + ddy
                ok = (xi >= 0) & (xi < size) & (yi >= 0) & (yi < size)
                np.add.at(rgb, (yi[ok], xi[ok]), (prof*w)[ok][:, None]*colour[None, :])


def _sm19_gaussian_blur_f32(image, sigma):
    """Separable Gaussian blur for float images (H,W) or (H,W,C); edge-replicated, no clipping or quantisation."""
    a = np.asarray(image, dtype=np.float32)
    sigma = float(sigma)
    if sigma <= 0.05:
        return a
    if sigma >= 6.0:
        # Large radii: blur a block-averaged copy, then smooth the upsampled result (keeps cost bounded).
        f = max(2, int(sigma // 2.5))
        h, w = a.shape[:2]
        ph, pw = (-h) % f, (-w) % f
        ap = np.pad(a, [(0, ph), (0, pw)] + [(0, 0)] * (a.ndim - 2), mode="edge")
        small = ap.reshape((ap.shape[0] // f, f, ap.shape[1] // f, f) + ap.shape[2:]).mean(axis=(1, 3))
        small = _sm19_gaussian_blur_f32(small, sigma / f)
        big = np.repeat(np.repeat(small, f, axis=0), f, axis=1)[:h, :w]
        return _sm19_gaussian_blur_f32(big, f * 0.55)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()

    def one_axis(arr, axis):
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(arr, pad, mode="edge")
        out = np.zeros_like(arr)
        n = arr.shape[axis]
        for k, wt in enumerate(weights):
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(k, k + n)
            out += np.float32(wt) * padded[tuple(sl)]
        return out

    return one_axis(one_axis(a, 0), 1)


def render_nebula_model(size=900, seed=19, output_path=None, show=True,
                        temperature_K=9000.0, density_contrast=1.0,
                        model="pillars", n_depth=48,
                        electron_density_cm3=1200.0, dust_opacity=0.65,
                        depth_size_pc=5.0, use_gpu=True,
                        detail=1.0, supersample=1, sharpen=0.55, bloom=0.35, dither=True,
                        yaw_deg=0.0, zoom=1.0, palette="auto", star_style="auto", _return_array=False, _frame=0):
    """Render a fully procedural, equation-driven nebula without external imagery.

    This is a synthetic forward model, not a reconstruction of a particular real
    nebula. Every output pixel is computed by integrating a modeled 3-D volume
    along the line of sight. The model includes turbulent density structure,
    an ionizing-source field, temperature-dependent line-emission proxies,
    wavelength-dependent dust extinction, Planck-law continuum colour, and a
    synthesized stellar field. Physical scalings/composition are assumptions;
    the result is not calibrated photometry, full MHD, or detailed atomic kinetics.

    The renderer never downloads or reads an image/video. Optional acceleration
    uses CuPy CUDA first, then PyTorch CUDA, otherwise NumPy CPU.
    """
    import warnings
    from PIL import Image

    size = int(max(256, min(int(size), 1536)))
    n_depth = int(max(16, min(int(n_depth), 96)))
    seed = int(seed)
    temperature_K = float(np.clip(float(temperature_K), 2500.0, 25000.0))
    density_contrast = float(np.clip(float(density_contrast), 0.0, 2.5))
    electron_density_cm3 = float(np.clip(float(electron_density_cm3), 10.0, 1.0e6))
    dust_opacity = float(np.clip(float(dust_opacity), 0.0, 4.0))
    depth_size_pc = float(np.clip(float(depth_size_pc), 0.1, 100.0))
    # Quality controls. detail=0, supersample=1, sharpen=0, bloom=0, dither=False, yaw=0, zoom=1 reproduces the
    # original (v1) output. yaw_deg/zoom move an orthographic camera through the same 3-D volume (used by the video).
    detail = float(np.clip(float(detail), 0.0, 2.0))
    supersample = int(max(1, min(int(supersample), 2)))
    sharpen = float(np.clip(float(sharpen), 0.0, 2.0))
    bloom = float(np.clip(float(bloom), 0.0, 1.5))
    zoom = float(np.clip(float(zoom), 0.5, 4.0))
    yaw = math.radians(float(np.clip(float(yaw_deg), -80.0, 80.0)))
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    # Look controls. "auto" turns the JWST-style grade and star field on for model="eagle" only, so every older model
    # renders exactly as before.
    _is_eagle = str(model or "").strip().lower().replace("-", "_") in _EAGLE_MORPHOLOGIES
    palette = str(palette or "auto").strip().lower()
    star_style = str(star_style or "auto").strip().lower()
    if palette == "auto":
        palette = "jwst" if _is_eagle else "default"
    if star_style == "auto":
        star_style = "jwst" if _is_eagle else "default"
    jwst_palette = palette in ("jwst", "webb", "nircam")
    if _is_eagle:
        dust_opacity = float(dust_opacity) * 2.4        # opaque dusty columns (the haze must not shine through them)
        detail = min(2.0, float(detail) * 1.25)          # the real pillars are far more knobby/crumbly than the soft default
        bloom = float(bloom) * 0.4
    jwst_stars = star_style in ("jwst", "webb", "nircam")
    S = size * supersample          # integration grid; area-averaged back to `size` after the radiative-transfer integral
    morphology = str(model or "pillars").strip().lower().replace("-", "_")
    if morphology not in ("pillars", "horsehead", "horse_head", "cloud") + _EAGLE_MORPHOLOGIES:
        morphology = "pillars"
    # ("eagle"/"eagle_nebula" used to be silently mapped to "pillars"; they now select the diagonal-fingers model.)

    # Select an actual accelerator if present; otherwise remain fully functional on CPU.
    xp = np
    backend = "numpy_cpu"
    cp = None
    torch_mod = None
    if use_gpu:
        try:
            import cupy as cp_candidate
            if int(cp_candidate.cuda.runtime.getDeviceCount()) > 0:
                cp = cp_candidate
                xp = cp
                backend = f"cupy_cuda:{cp.cuda.runtime.getDeviceProperties(0)['name'].decode(errors='replace')}"
        except Exception:
            cp = None
        if backend == "numpy_cpu":
            try:
                import torch as torch_candidate
                if torch_candidate.cuda.is_available():
                    torch_mod = torch_candidate
                    xp = torch_mod
                    backend = f"torch_cuda:{torch_mod.cuda.get_device_name(0)}"
            except Exception:
                torch_mod = None

    use_torch = backend.startswith("torch_cuda:")
    use_cupy = backend.startswith("cupy_cuda:")

    def arr(value):
        if use_torch:
            return torch_mod.as_tensor(value, dtype=torch_mod.float32, device="cuda")
        return xp.asarray(value, dtype=xp.float32)

    def zeros(shape):
        if use_torch:
            return torch_mod.zeros(shape, dtype=torch_mod.float32, device="cuda")
        return xp.zeros(shape, dtype=xp.float32)

    def linspace(a, b, n):
        if use_torch:
            return torch_mod.linspace(a, b, n, dtype=torch_mod.float32, device="cuda")
        return xp.linspace(a, b, n, dtype=xp.float32)

    def clip(value, lo, hi):
        if use_torch:
            return torch_mod.clamp(value, min=lo, max=hi)
        return xp.clip(value, lo, hi)

    def maximum(value, floor_value):
        if use_torch:
            return torch_mod.clamp_min(value, floor_value)
        return xp.maximum(value, floor_value)

    def stack(values, axis=-1):
        if use_torch:
            return torch_mod.stack(values, dim=axis)
        return xp.stack(values, axis=axis)

    def to_numpy(value):
        if use_torch:
            return value.detach().cpu().numpy()
        if use_cupy:
            return cp.asnumpy(value)
        return np.asarray(value)

    def smoothstep(edge0, edge1, value):
        t = clip((value - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    rng = np.random.default_rng(seed)
    phase = rng.uniform(-math.pi, math.pi, size=12).astype(float)
    # Fourier superposition across logarithmic spatial scales approximates a
    # Kolmogorov-like turbulent density field without loading any texture/image.
    wave_parameters = []
    for frequency, count in ((1.7, 2), (3.2, 3), (6.3, 4), (12.5, 4), (23.0, 4), (36.0, 3)):
        for _ in range(count):
            angle = float(rng.uniform(0.0, 2.0*math.pi))
            kx = frequency*math.cos(angle)
            ky = frequency*math.sin(angle)
            kz = frequency*float(rng.uniform(-0.62, 0.62))
            amplitude = frequency**(-0.72)
            wave_parameters.append((kx, ky, kz, amplitude, float(rng.uniform(-math.pi, math.pi))))
    wave_norm = math.sqrt(max(sum(0.5*w[3]*w[3] for w in wave_parameters), 1e-8))
    # Fine-scale waves. The original spectrum stopped at ~19-px wavelengths, which is why the gas looked soft. These use a
    # separate random stream, so every earlier draw (and the star field) is identical to v1 for the same seed.
    fine_waves = []
    fine_norm = 1.0
    fine_aniso = 0.65 if morphology == "cloud" else (0.45 if morphology in _EAGLE_MORPHOLOGIES else 0.30)   # <1 stretches the fine structure into vertical streaks (pillar/dark-cloud look)
    if detail > 0.0:
        fine_rng = np.random.default_rng(seed + 101)
        f_top = max(48.0, S / 5.5)                    # shortest wavelength ~5.5 grid cells
        f_k = 44.0
        per_octave = 6 if morphology in _EAGLE_MORPHOLOGIES else 3           # more random directions = no visible lattice
        while f_k <= f_top * 1.001 and len(fine_waves) < (30 if morphology in _EAGLE_MORPHOLOGIES else 18):
            for _ in range(per_octave):
                angle = float(fine_rng.uniform(0.0, 2.0*math.pi))
                fine_waves.append((f_k*math.cos(angle), f_k*fine_aniso*math.sin(angle), f_k*float(fine_rng.uniform(-0.8, 0.8)),
                                   f_k**(-0.9), float(fine_rng.uniform(-math.pi, math.pi))))
            f_k *= 1.55
        fine_norm = math.sqrt(max(sum(0.5*w[3]*w[3] for w in fine_waves), 1e-8))
    x_cpu = np.linspace(-1.0, 1.0, S, dtype=np.float32) / zoom
    y_cpu = np.linspace(1.0, -1.0, S, dtype=np.float32) / zoom  # image row 0 is the top
    x_img = arr(x_cpu)[None, :]
    x = x_img
    z_samples = np.linspace(0.95, -0.95, n_depth, dtype=np.float32)  # near side to far side
    ds = float(1.90 / n_depth)
    ds_pc = float(depth_size_pc / n_depth)
    raw_rgb = np.zeros((S, S, 3), dtype=np.float32)
    em_map = np.zeros((S, S), dtype=np.float32)
    temperature_map = np.zeros((S, S), dtype=np.float32)
    tau_map = np.zeros((S, S), dtype=np.float32)
    density_column_map = np.zeros((S, S), dtype=np.float32)
    gold_map = np.zeros((S, S), dtype=np.float32)
    cyan_map = np.zeros((S, S), dtype=np.float32)

    # Each pixel receives a line-of-sight integral of locally calculated emissivity.
    # Row tiling caps intermediate memory for 6-GB GPUs and 8-GB-RAM desktops.
    row_chunk = 48 if S >= 768 else 64
    pillar_parameters = [
        # base x, top y, base radius, depth centre, tilt, phase offset
        (-0.57, 0.26, 0.185, -0.12,  0.11, 0.2),
        (-0.08, 0.67, 0.155,  0.15, -0.08, 1.7),
        ( 0.47, 0.30, 0.172, -0.04, -0.13, 3.2),
    ]

    diffuse_scale = 0.05 if _is_eagle else 0.18       # eagle: keep the sky clear of dusty fog
    eagle_light = (0.62, 0.78)          # unit-ish vector toward the ionising stars (upper right)
    eagle_fingers = [
        # ax, ay, bx, by, base radius, tip radius, depth centre, depth half-thickness
        (-0.10, -1.10, -0.02,  0.12, 0.300, 0.130,  0.04, 0.42),   # main column
        (-0.04,  0.02,  0.52,  0.76, 0.095, 0.056,  0.00, 0.28),   # tall finger with the bright tip
        ( 0.06, -0.16,  0.64,  0.46, 0.082, 0.042, -0.10, 0.26),   # long right finger
        ( 0.26, -0.36,  0.60,  0.12, 0.058, 0.032,  0.10, 0.23),   # short right finger
        (-0.04,  0.20,  0.20,  0.40, 0.050, 0.038,  0.15, 0.22),   # stub
        (-0.95, -1.05, -0.45,  0.20, 0.420, 0.062, -0.05, 0.46),   # left mass with its peak
        (-1.05, -0.60, -0.50, -0.80, 0.500, 0.500, -0.02, 0.50),   # broad base mass, partly off-frame
    ]

    for y0 in range(0, S, row_chunk):
        y1 = min(S, y0 + row_chunk)
        Y = arr(y_cpu[y0:y1])[:, None]
        tile_shape = (y1 - y0, S)
        intensity_r = zeros(tile_shape)
        intensity_g = zeros(tile_shape)
        intensity_b = zeros(tile_shape)
        tau_r = zeros(tile_shape)
        tau_g = zeros(tile_shape)
        tau_b = zeros(tile_shape)
        em_tile = zeros(tile_shape)
        temp_weight_tile = zeros(tile_shape)
        temp_weight_total = zeros(tile_shape)
        density_col_tile = zeros(tile_shape)
        gold_tile = zeros(tile_shape)
        cyan_tile = zeros(tile_shape)

        for iz, z_float in enumerate(z_samples):
            Zs = float(z_float)
            # Camera yaw: rotate the sample position about the vertical axis. yaw = 0 gives exactly the original geometry.
            x = x_img*cos_yaw + Zs*sin_yaw
            Z = Zs*cos_yaw - x_img*sin_yaw
            # Multi-scale plane-wave turbulence. It makes irregular clumps and
            # filaments in 3-D rather than reusing a 2-D image or fixed silhouette.
            turb = zeros(tile_shape)
            for kx, ky, kz, amplitude, wphase in wave_parameters:
                turb = turb + amplitude*xp.sin(2.0*math.pi*(kx*x + ky*Y + kz*Z) + wphase)
            turb = turb / wave_norm
            # Coordinate warping roughens ionization fronts while keeping structure continuous.
            warp = 0.023*turb + 0.018*xp.sin(9.0*Y + 5.0*Z + phase[5])
            Xw = x + warp
            Yw = Y + 0.020*turb + 0.012*xp.sin(7.0*x + 4.0*Z + phase[7])

            columns = zeros(tile_shape)
            ionization_fronts = zeros(tile_shape)
            rim_lit = None
            halo_lit = None

            if morphology == "pillars":
                for base_x, top_y, base_radius, z_center, tilt, pphase in pillar_parameters:
                    u = clip((Yw + 0.96) / (top_y + 0.96), 0.0, 1.0)
                    vertical = smoothstep(-1.08, -0.87, Yw) * (1.0 - smoothstep(top_y - 0.065, top_y + 0.035, Yw))
                    r_col = base_radius*(1.17 - 0.43*u)*(1.0 + 0.085*turb) + 0.020*xp.exp(-((u - 0.94)/0.065)**2)
                    xc = base_x + tilt*(u - 0.35) + 0.046*xp.sin(5.6*u + 2.0*Z + pphase + phase[8]) + 0.060*Z + 0.025*turb
                    zc = z_center + 0.105*xp.sin(3.9*u + pphase + phase[9])
                    radial = xp.sqrt(((Xw - xc) / maximum(r_col, 0.035))**2 + ((Z - zc) / 0.39)**2)
                    col = xp.exp(-1.08*(radial*radial)**2) * vertical
                    front = xp.exp(-((radial - (1.0 + 0.08*turb)) / 0.19)**2) * vertical
                    columns = columns + col
                    ionization_fronts = ionization_fronts + front
            elif morphology in _EAGLE_MORPHOLOGIES:
                # Tapering capsules (segment + radius) with ragged edges and a gentle bend. Two passes: first the bodies, then
                # the rims, so a rim is hidden wherever another finger surrounds it (no false lit interiors).
                Xb = Xw + 0.045*xp.sin(4.2*Yw + 1.3*Z + 0.7)
                parts = []
                col_total = zeros(tile_shape)
                for ax, ay, bx, by, r_base, r_tip, z_center, z_thick in eagle_fingers:
                    abx, aby = bx - ax, by - ay
                    seg_t = clip(((Xb - ax)*abx + (Yw - ay)*aby) / (abx*abx + aby*aby), 0.0, 1.0)
                    dx = Xb - (ax + seg_t*abx)
                    dy = Yw - (ay + seg_t*aby)
                    dist = xp.sqrt(dx*dx + dy*dy)
                    r_loc = (r_base + (r_tip - r_base)*seg_t) * (1.0 + 0.32*turb)
                    radial = xp.sqrt((dist / maximum(r_loc, 0.03))**2 + ((Z - z_center) / z_thick)**2)
                    facing = clip((dx*eagle_light[0] + dy*eagle_light[1]) / maximum(dist, 1e-4), 0.0, 1.0)
                    col_i = xp.exp(-1.08*(radial*radial)**2)
                    col_total = col_total + col_i
                    parts.append((col_i, radial, facing, z_thick))
                columns = col_total
                rim_lit = zeros(tile_shape)
                halo = zeros(tile_shape)
                for col_i, radial, facing, z_thk in parts:
                    # Shell widths must exceed the depth-slice spacing (ds) or the integral aliases into rings/cages.
                    rim_w = max(0.20, 1.2*ds/z_thk)
                    halo_w = max(0.24, 1.6*ds/z_thk)
                    shadow = xp.exp(-1.7*clip(col_total - col_i, 0.0, 4.0))
                    rim_lit = rim_lit + xp.exp(-((radial - 1.0) / rim_w)**2) * (0.22 + 0.78*facing) * shadow
                    halo = halo + xp.exp(-((radial - 1.25) / halo_w)**2) * facing * shadow          # ionised shell outside the surface
                tip_d2 = (Xw - 0.52)**2 + (Yw - 0.76)**2 + 0.6*Z*Z
                knob = xp.exp(-tip_d2 / (2.0*0.075**2))
                ionization_fronts = rim_lit + 0.8*halo + 0.9*knob                       # + bright knob on the tall finger
                halo_lit = 0.30*halo + 0.9*knob
            elif morphology in ("horsehead", "horse_head"):
                # Equation-defined dark cloud profile: bent neck, head, and muzzle.
                neck_x = -0.27 + 0.10*xp.sin(3.2*Yw + Z) + 0.07*Yw + 0.04*Z
                neck = xp.exp(-((Xw-neck_x)/0.18)**4) * smoothstep(-1.08, -0.38, Yw) * (1.0-smoothstep(0.22, 0.37, Yw))
                head = xp.exp(-(((Xw+0.16)/0.25)**4 + ((Yw-0.25)/0.205)**4))
                muzzle = xp.exp(-(((Xw+0.37)/0.22)**4 + ((Yw-0.14)/0.085)**4))
                silhouette = clip(0.95*neck + 0.95*head + 0.70*muzzle, 0.0, 2.4)
                columns = silhouette * xp.exp(-((Z+0.04)/0.62)**2)
                front_left = xp.exp(-((Xw-(neck_x-0.19))/0.045)**2) * neck
                ionization_fronts = front_left + 0.5*xp.exp(-((Xw+0.42)/0.055)**2)*muzzle
            else:
                # General turbulent cloud mode without a fixed named-object silhouette.
                radius3 = xp.sqrt((Xw/0.90)**2 + ((Yw-0.05)/0.78)**2 + ((Z+0.03)/0.78)**2)
                columns = xp.exp(-1.8*radius3**2) * (1.0 + 0.45*xp.sin(6*Xw + 5*Yw + 3*Z + phase[10]))
                ionization_fronts = xp.exp(-((radius3-0.70)/0.065)**2)

            if rim_lit is None:
                rim_lit = ionization_fronts
            if morphology in _EAGLE_MORPHOLOGIES:
                cluster_x, cluster_y, cluster_z = 0.95, 0.92, -0.30      # ionising stars just off the upper-right corner
            else:
                cluster_x, cluster_y, cluster_z = 0.08, 0.55, -0.20
            r_cluster2 = (Xw-cluster_x)**2 + (Yw-cluster_y)**2 + (Z-cluster_z)**2
            uv = xp.exp(-r_cluster2 / (2.0*0.43**2))
            cavity = 1.0 - 0.88*xp.exp(-r_cluster2 / (2.0*0.24**2))
            diffuse_env = xp.exp(-1.15*((Xw/1.13)**2 + ((Yw-0.02)/1.05)**2 + (Z/1.05)**2))
            bubble_radius = xp.sqrt(maximum(r_cluster2, 0.0))
            bubble_front = xp.exp(-((bubble_radius-0.51)/0.085)**2)
            contrast_field = xp.exp(clip(density_contrast*(0.92*turb + 0.18*xp.sin(11*Xw+6*Yw+8*Z+phase[11])), -2.6, 2.1))

            # rho is dimensionless relative to electron_density_cm3. Filamentary
            # diffuse gas and the ionization-bubble rim extend into the surroundings.
            rho = (diffuse_scale*diffuse_env*cavity*(0.50 + 0.50*clip(1.0 + 0.35*turb, 0.1, 1.9))
                   + 2.05*columns + 0.31*ionization_fronts + 0.11*bubble_front)
            rho = clip(rho * contrast_field, 0.0, 6.0)
            if fine_waves:
                # Sample through only part of the turbulent warp so the fine structure forms streaks, not curls.
                Xf = x + 0.35*(Xw - x)
                Yf = Y + 0.35*(Yw - Y)
                fine = zeros(tile_shape)
                for kx, ky, kz, amplitude, wphase in fine_waves:
                    fine = fine + amplitude*xp.sin(2.0*math.pi*(kx*Xf + ky*Yf + kz*Z) + wphase)
                fine = fine / fine_norm
                # Ridged modulation: thin bright wisps where the field crosses zero, voids where it is large. It only acts
                # where gas already exists (rho is multiplied), strongest on dense columns and ionization fronts.
                gas_weight = clip(0.35 + 0.65*(columns + 1.6*ionization_fronts), 0.0, 1.0)
                modulation = maximum(1.0 + 0.38*detail*gas_weight*(0.8 - xp.abs(fine)), 0.25)
                rho = clip(rho * modulation, 0.0, 6.0)
            ion = clip(0.035 + 0.83*uv + 0.78*ionization_fronts + 0.28*bubble_front, 0.025, 1.0)
            temp = clip(2500.0 + (temperature_K-2500.0)*ion + 1350.0*turb, 1800.0, 22000.0)
            # Electron density is explicitly modelled from the supplied scale,
            # dimensionless clumping field and ionized fraction.
            ne_scaled = (electron_density_cm3 / 1000.0) * rho * ion
            ne2 = ne_scaled * ne_scaled
            tnorm = maximum(temp / 10000.0, 0.18)

            # Relative emissivity proxies: recombination H-alpha, [O III], [S II].
            # Atomic abundances/level populations are not solved; coefficients are
            # display-model assumptions rather than calibrated emissivities.
            emiss_ha = ne2 * xp.exp(clip(-0.86*xp.log(tnorm), -4.0, 4.0))
            emiss_o3 = ne2 * ion * xp.exp(clip(-32900.0/maximum(temp, 1800.0) + 3.29, -12.0, 3.0))
            emiss_s2 = ne2 * (0.20 + 0.80*(1.0-ion)) * xp.exp(clip(-21400.0/maximum(temp, 1800.0) + 2.14, -12.0, 3.0))

            # Relative Planck-continuum ratios B_lambda(T)/B_lambda(9000 K).
            # The lambda^-5 term cancels in each fixed-band ratio.
            c2 = 1.438776877e-2
            def planck_ratio(wavelength_m):
                a = c2 / (wavelength_m * maximum(temp, 1800.0))
                aref = c2 / (wavelength_m * 9000.0)
                reference_factor = math.exp(min(aref, 80.0))-1.0
                return reference_factor / maximum(xp.exp(clip(a, 1e-5, 80.0))-1.0, 1e-20)
            cont_r = 0.08*rho*planck_ratio(656.3e-9)
            cont_g = 0.08*rho*planck_ratio(550.0e-9)
            cont_b = 0.08*rho*planck_ratio(450.0e-9)

            j_r = 0.90*emiss_ha + 0.58*emiss_s2 + cont_r
            j_g = 0.31*emiss_ha + 1.02*emiss_o3 + cont_g
            j_b = 0.18*emiss_ha + 1.35*emiss_o3 + cont_b

            dust = rho * (0.23 + 0.77*(1.0-ion))
            kappa_r = dust_opacity * dust * (550.0/656.3)**1.0
            kappa_g = dust_opacity * dust
            kappa_b = dust_opacity * dust * (550.0/450.0)**1.0
            # Approximate formal solution along the line of sight. Slices run
            # near-to-far, so each deeper layer is attenuated by foreground tau.
            intensity_r = intensity_r + j_r * xp.exp(-clip(tau_r, 0.0, 30.0)) * ds
            intensity_g = intensity_g + j_g * xp.exp(-clip(tau_g, 0.0, 30.0)) * ds
            intensity_b = intensity_b + j_b * xp.exp(-clip(tau_b, 0.0, 30.0)) * ds
            if jwst_palette:
                # Dust glow: gas density times the radiation it receives (broad falloff from the stars, plus the lit rims).
                irradiation = 0.35 + 0.65*xp.exp(-r_cluster2 / (2.0*0.95**2))
                gold_tile = gold_tile + clip(rho, 0.0, 3.0)*(0.04 + 1.15*clip(rim_lit, 0.0, 1.25))*irradiation * xp.exp(-clip(tau_g, 0.0, 30.0)) * ds
                if halo_lit is not None:
                    cyan_tile = cyan_tile + halo_lit*irradiation * xp.exp(-clip(tau_g, 0.0, 30.0)) * ds
            tau_r = tau_r + kappa_r*ds
            tau_g = tau_g + kappa_g*ds
            tau_b = tau_b + kappa_b*ds

            # Per-ray physics diagnostic maps: emission measure, emissivity-weighted
            # temperature and electron column, using the supplied physical depth scale.
            ne_cm3 = electron_density_cm3*rho*ion
            em_tile = em_tile + ne_cm3*ne_cm3*ds_pc
            density_col_tile = density_col_tile + ne_cm3*ds_pc
            emiss_sum = emiss_ha + emiss_o3 + emiss_s2
            temp_weight_tile = temp_weight_tile + temp*emiss_sum*ds
            temp_weight_total = temp_weight_total + emiss_sum*ds

        tile = to_numpy(stack([intensity_r, intensity_g, intensity_b], axis=-1)).astype(np.float32, copy=False)
        raw_rgb[y0:y1] = tile
        em_map[y0:y1] = to_numpy(em_tile).astype(np.float32, copy=False)
        density_column_map[y0:y1] = to_numpy(density_col_tile).astype(np.float32, copy=False)
        gold_map[y0:y1] = to_numpy(gold_tile).astype(np.float32, copy=False)
        cyan_map[y0:y1] = to_numpy(cyan_tile).astype(np.float32, copy=False)
        temp_num = to_numpy(temp_weight_tile).astype(np.float32, copy=False)
        temp_den = to_numpy(temp_weight_total).astype(np.float32, copy=False)
        temperature_map[y0:y1] = np.divide(temp_num, np.maximum(temp_den, 1e-10), out=np.full_like(temp_num, temperature_K), where=temp_den > 1e-10)
        tau_map[y0:y1] = to_numpy((tau_r+tau_g+tau_b)/3.0).astype(np.float32, copy=False)
        if backend != "numpy_cpu" and y0 == 0 and not _return_array:
            print(f"SM19 equation renderer backend: {backend}; rendering {S}x{S}, {n_depth} LOS cells/pixel")

    if supersample > 1:
        # Area-average the radiance over each output pixel's footprint (anti-aliasing) before any display transform.
        def _down(a):
            return a.reshape((size, supersample, size, supersample) + a.shape[2:]).mean(axis=(1, 3))
        raw_rgb = _down(raw_rgb); em_map = _down(em_map); temperature_map = _down(temperature_map)
        tau_map = _down(tau_map); density_column_map = _down(density_column_map); gold_map = _down(gold_map); cyan_map = _down(cyan_map)

    # Soft tone mapping is a display transform after the radiative-transfer integral.
    finite = np.nan_to_num(raw_rgb, nan=0.0, posinf=0.0, neginf=0.0)
    channel_scales = np.quantile(finite.reshape(-1, 3), 0.997, axis=0)
    channel_scales = np.maximum(channel_scales, 1e-8)
    linear = finite / channel_scales[None, None, :]
    linear *= np.asarray([0.92, 0.90, 1.08], dtype=np.float32)[None, None, :]
    rgb = 1.0 - np.exp(-1.18*np.maximum(linear, 0.0))
    rgb = np.power(np.clip(rgb, 0.0, 1.0), 0.76)
    trans_map = None
    if jwst_palette:
        rgb, trans_map = _sm19_jwst_compose(raw_rgb, gold_map, tau_map, size, seed, cyan_map if morphology in _EAGLE_MORPHOLOGIES else None)
    if sharpen > 0.0:
        # Two-scale unsharp mask on the gas only (stars are added afterwards, so they get no halos): fine crispness plus
        # broader local contrast that separates filaments from the diffuse glow.
        rgb = np.clip(rgb + sharpen*(rgb - _sm19_gaussian_blur_f32(rgb, 1.3))
                      + 0.30*sharpen*(rgb - _sm19_gaussian_blur_f32(rgb, 7.0)), 0.0, 1.0)

    # Deterministic stars: blackbody spectral colours, finite PSF, halo and sparse spikes.
    # Positions/populations are generated, not taken from a star catalogue or image.
    stars_n = max(160, int(size*0.72)) if not jwst_stars else max(900, int(size*size/115.0))
    xs = rng.integers(0, size, stars_n)
    ys = rng.integers(0, size, stars_n)
    star_t = np.exp(rng.uniform(np.log(3000.0), np.log(26000.0), stars_n))
    if jwst_stars:
        star_amp = np.clip(0.17 + 1.62*rng.random(stars_n)**4.2, 0.05, 1.8)       # many faint stars, a few bright ones
    else:
        star_amp = np.clip(rng.power(5.0, stars_n)*1.65, 0.025, 1.8)
    star_amp_eff = star_amp.copy()
    wavelengths = np.asarray([650e-9, 550e-9, 450e-9], dtype=np.float64)
    c2 = 1.438776877e-2
    refT = 9000.0
    star_colours = []
    for tstar in star_t:
        a = c2/(wavelengths*tstar)
        b = c2/(wavelengths*refT)
        spectrum = (np.exp(b)-1.0)/np.maximum(np.exp(np.clip(a, 1e-6, 80.0))-1.0, 1e-30)
        spectrum = np.maximum(spectrum, 1e-10)
        spectrum /= max(float(spectrum.max()), 1e-10)
        star_colours.append(spectrum.astype(np.float32))

    for i, (sx, sy) in enumerate(zip(xs, ys)):
        amp = float(star_amp[i])
        if jwst_stars and trans_map is not None and rng.random() < 0.6:
            amp *= float(0.25 + 0.75*trans_map[int(sy), int(sx)])        # this star lies behind the dust
        star_amp_eff[i] = amp
        colour = star_colours[i]
        halo_sigma = float(rng.uniform(1.4, 4.2))
        core_sigma = float(rng.uniform(0.45, 0.95))
        radius = int(min(14, max(3, math.ceil(halo_sigma*3.2))))
        x0 = max(0, int(sx)-radius); x1 = min(size, int(sx)+radius+1)
        y0 = max(0, int(sy)-radius); y1 = min(size, int(sy)+radius+1)
        py, px = np.mgrid[y0:y1, x0:x1]
        rr = (px-float(sx))**2 + (py-float(sy))**2
        halo = np.exp(-rr/(2*halo_sigma*halo_sigma))*amp*0.15
        core = np.exp(-rr/(2*core_sigma*core_sigma))*amp*0.95
        rgb[y0:y1, x0:x1, :] += (halo+core)[..., None]*colour[None, None, :]

    # Sparse bright-star diffraction, limited to the brightest synthetic stars.
    if jwst_stars:
        _sm19_draw_jwst_spikes(rgb, xs, ys, star_amp_eff, star_colours, size)
        bright_idx = np.array([], dtype=np.int64)
    else:
        bright_idx = np.argsort(star_amp)[-max(8, stars_n//70):]
    spike_length = max(9, size//65)
    for i in bright_idx:
        sx, sy = int(xs[i]), int(ys[i])
        amp = float(star_amp[i])
        colour = star_colours[i]
        y0, y1 = max(0, sy-spike_length), min(size, sy+spike_length+1)
        x0, x1 = max(0, sx-spike_length), min(size, sx+spike_length+1)
        if y1 > y0:
            yy = np.arange(y0, y1, dtype=np.float32) - sy
            strength = amp*0.17*np.exp(-np.abs(yy)/max(spike_length*0.48, 1.0))
            rgb[y0:y1, sx, :] += strength[:, None]*colour[None, :]
        if x1 > x0:
            xx = np.arange(x0, x1, dtype=np.float32) - sx
            strength = amp*0.17*np.exp(-np.abs(xx)/max(spike_length*0.48, 1.0))
            rgb[sy, x0:x1, :] += strength[:, None]*colour[None, :]

    if bloom > 0.0:
        bright = np.clip(rgb - 0.62, 0.0, None)
        rgb = rgb + bloom*(0.55*_sm19_gaussian_blur_f32(bright, max(1.2, size/260.0))
                           + 0.45*_sm19_gaussian_blur_f32(bright, max(3.0, size/55.0)))

    # Very faint diffuse ionized glow and vignette improve visual depth.
    Y_np, X_np = np.mgrid[1.0:-1.0:complex(size), -1.0:1.0:complex(size)]
    glow = np.exp(-(((X_np-0.08)/0.62)**2 + ((Y_np-0.48)/0.48)**2))
    rgb += glow[..., None].astype(np.float32) * np.asarray([0.014, 0.022, 0.050], dtype=np.float32)
    vignette = np.clip(1.08 - 0.16*(X_np*X_np + Y_np*Y_np), 0.76, 1.08)
    rgb = np.clip(rgb * vignette[..., None], 0.0, 1.0)
    if dither:
        # Triangular dither (+-1 LSB) before 8-bit quantisation removes contour banding in the dark gas gradients.
        dither_rng = np.random.default_rng(seed + 7919 + 31*int(_frame))
        noise = dither_rng.random(rgb.shape, dtype=np.float32) + dither_rng.random(rgb.shape, dtype=np.float32) - 1.0
        rgb8 = np.clip(np.floor(rgb*255.0 + 0.5 + 0.9*noise), 0, 255).astype(np.uint8)
    else:
        rgb8 = (rgb*255.0 + 0.5).astype(np.uint8)
    if _return_array:
        return rgb8

    out = Path(output_path).expanduser() if output_path else Path(SM19Config().output_dir) / f"sm19_equation_nebula_{morphology}_{int(time.time())}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb8, mode="RGB").save(out)

    # Diagnostic map summaries are actual values from the model grid, not observations.
    report = {
        "status": "success",
        "mode": "nebula_model",
        "path": str(out.resolve()),
        "image_size": [size, size],
        "seed": seed,
        "morphology": morphology,
        "backend": backend,
        "depth_samples_per_pixel": n_depth,
        "quality": {"detail": detail, "supersample": supersample, "sharpen": sharpen, "bloom": bloom, "dither": bool(dither),
                    "palette": palette, "star_style": star_style,
                    "integration_grid": [S, S], "fine_scale_waves": len(fine_waves), "yaw_deg": float(yaw_deg), "zoom": zoom},
        "line_of_sight_integration": "I_out = integral(j_lambda(s) * exp(-tau_foreground(s)) ds)",
        "equations_and_terms": {
            "emission_measure_proxy": "j_Halpha proportional to n_e^2 * ionization^2 * T^-0.86",
            "oxygen_line_proxy": "j_OIII proportional to n_e^2 * ionization * exp(-32900 K / T)",
            "sulfur_line_proxy": "j_SII proportional to n_e^2 * partially_neutral_fraction * exp(-21400 K / T)",
            "dust_extinction": "dI/ds = j_lambda - kappa_lambda * I; kappa scales approximately as lambda^-1",
            "thermal_continuum": "Planck B_lambda(T) ratios for R/G/B representative wavelengths",
            "gas_geometry": "parametric 3-D cloud/pillar density with deterministic multiscale turbulence",
            "stars": "generated positions and blackbody-colour ratios; not a real star catalogue",
        },
        "model_inputs": {
            "characteristic_temperature_K": temperature_K,
            "electron_density_scale_cm3": electron_density_cm3,
            "assumed_line_of_sight_depth_pc": depth_size_pc,
            "density_contrast": density_contrast,
            "dust_opacity_dimensionless_tuning": dust_opacity,
            "seed": seed,
        },
        "rendered_pixel_semantics": "Each output pixel is a line-of-sight integral through the synthetic 3-D model; RGB is a display mapping of continuum and line-emission proxies.",
        "external_images_or_videos_used": False,
        "assumptions": [
            "3-D geometry, density normalization, ionization source location, dust opacity, and star field are synthetic model inputs, not measured for a real nebula.",
            "Line emission terms are simplified emissivity proxies; detailed atomic level populations and elemental abundances are not solved.",
            "No full magnetohydrodynamics, self-gravity evolution, chemistry network, polarization, or calibrated absolute radiative transfer is implemented.",
            "The result is a realistic-looking equation-based synthetic rendering, not a claim to reconstruct the actual Eagle Nebula from first principles without data.",
            "Tone mapping and per-channel normalization are visualization operations, not calibrated photometry.",
        ],
    }
    report["sm_engine_results"] = {
        "SM10": _sm19_nebula_plasma_report(electron_density_cm3, temperature_K),
    }
    # Save per-pixel diagnostic maps. They are model outputs, not observational maps.
    def save_scalar_map(values, path, palette):
        finite_values = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = np.quantile(finite_values, [0.02, 0.997])
        norm = np.clip((finite_values-lo)/max(float(hi-lo), 1e-12), 0.0, 1.0)
        stops = np.asarray(palette, dtype=np.float32)/255.0
        pos = norm*(len(stops)-1)
        index = np.minimum(np.floor(pos).astype(np.int32), len(stops)-2)
        frac = (pos-index)[..., None]
        mapped = stops[index]*(1.0-frac)+stops[index+1]*frac
        Image.fromarray((np.clip(mapped,0,1)*255).astype(np.uint8), mode="RGB").save(path)
        return {"path": str(Path(path).resolve()), "display_range": [float(lo),float(hi)],
                "model_minmax": [float(finite_values.min()),float(finite_values.max())]}

    base_path = out.with_suffix("")
    density_map_path = base_path.with_name(base_path.name+"_emission_measure.png")
    temp_map_path = base_path.with_name(base_path.name+"_temperature_model.png")
    tau_map_path = base_path.with_name(base_path.name+"_optical_depth.png")
    map_reports = {
        "emission_measure_cm6_pc_model": save_scalar_map(em_map, density_map_path,
            [(2,4,18),(29,28,95),(42,105,176),(57,210,209),(246,236,151),(255,255,245)]),
        "emissivity_weighted_temperature_K_model": save_scalar_map(temperature_map, temp_map_path,
            [(3,5,25),(34,30,120),(138,45,145),(230,79,65),(255,201,88),(255,255,232)]),
        "mean_optical_depth_model": save_scalar_map(tau_map, tau_map_path,
            [(0,0,0),(36,20,73),(125,36,94),(222,85,45),(255,220,125),(255,255,245)]),
    }
    report["per_pixel_diagnostic_maps"] = map_reports
    report["pixel_physics_summary"] = {
        "emission_measure_cm6_pc_model_minmax": [float(np.min(em_map)),float(np.max(em_map))],
        "emissivity_weighted_temperature_K_model_minmax": [float(np.min(temperature_map)),float(np.max(temperature_map))],
        "mean_optical_depth_model_minmax": [float(np.min(tau_map)),float(np.max(tau_map))],
        "electron_column_cm3_pc_model_minmax": [float(np.min(density_column_map)),float(np.max(density_column_map))],
        "note": "These maps are calculated from the stated synthetic density, ionization, depth and opacity assumptions; they are not measurements of the actual Eagle Nebula."
    }
    report_path = out.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())

    fig = None
    if show and MATPLOTLIB_AVAILABLE:
        fig, ax = plt.subplots(figsize=(10, 8), facecolor="#03050c")
        ax.imshow(rgb8, origin="upper")
        title_model = "Pillars / Eagle-style cloud" if morphology == "pillars" else morphology.title()
        ax.set_title(f"SM19 Equation Nebula — {title_model} | {backend}", color="white")
        ax.set_axis_off()
        fig.tight_layout()
        plt.show()
    report["figure"] = fig
    return report

def _nebula_quality_kwargs(options):
    """Pick the v2 quality/camera options out of a request's keyword arguments."""
    keys = ("detail", "supersample", "sharpen", "bloom", "yaw_deg", "zoom", "dither", "palette", "star_style")
    return {k: options[k] for k in keys if k in options and options[k] is not None}


def render_nebula_video(output_path=None, size=512, frames=96, fps=24,
                        yaw_range_deg=(-18.0, 18.0), zoom_range=(1.0, 1.22), loop=False,
                        model="pillars", seed=19, n_depth=40, temperature_K=9000.0,
                        density_contrast=1.0, electron_density_cm3=1200.0, dust_opacity=0.65,
                        depth_size_pc=5.0, detail=1.0, supersample=1, sharpen=0.55, bloom=0.35,
                        use_gpu=True, quality=8, report_path=None, palette="auto", star_style="auto"):
    """Render an MP4 camera move (orbit + push-in) through SM19's synthetic 3-D nebula.

    Every frame is a fresh line-of-sight radiative-transfer integral through the same volume, seen from a slowly
    rotating orthographic camera, so the pillars show real parallax rather than a pan over a flat picture. The star
    field is deterministic and fixed (distant background). Easing gives a smooth start and stop; loop=True makes a
    seamless loop. Frames are square (size x size). Cost per frame equals one render_nebula_model call, so use a
    small size/n_depth for previews (e.g. size=384, n_depth=24).
    """
    import imageio.v2 as imageio
    size = int(max(256, min(int(size), 1536)))
    size -= size % 2                                   # yuv420p needs even dimensions
    frames = int(max(2, min(int(frames), 1800)))
    fps = float(np.clip(float(fps), 1.0, 60.0))
    yaw_a, yaw_b = (float(v) for v in yaw_range_deg)
    zoom_a, zoom_b = (float(v) for v in zoom_range)
    morphology = str(model or "pillars").strip().lower().replace("-", "_")
    out = Path(output_path).expanduser() if output_path else Path(SM19Config().output_dir) / f"sm19_nebula_video_{morphology}_{int(time.time())}.mp4"
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    def camera(i):
        if loop:                                        # seamless: frame `frames` would equal frame 0
            phase = i / frames
            yaw = 0.5*(yaw_a + yaw_b) + 0.5*(yaw_b - yaw_a)*math.sin(2.0*math.pi*phase)
            zoom = zoom_a + (zoom_b - zoom_a)*(0.5 - 0.5*math.cos(2.0*math.pi*phase))
        else:
            e = 0.5 - 0.5*math.cos(math.pi*i/(frames - 1))   # ease in/out
            yaw = yaw_a + (yaw_b - yaw_a)*e
            zoom = zoom_a + (zoom_b - zoom_a)*e
        return yaw, zoom

    frame_seconds = []
    started = time.time()
    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=quality, macro_block_size=1,
                            pixelformat="yuv420p") as writer:
        for i in range(frames):
            yaw, zoom = camera(i)
            t0 = time.time()
            frame = render_nebula_model(
                size=size, seed=seed, show=False, temperature_K=temperature_K, density_contrast=density_contrast,
                model=morphology, n_depth=n_depth, electron_density_cm3=electron_density_cm3, dust_opacity=dust_opacity,
                depth_size_pc=depth_size_pc, use_gpu=use_gpu, detail=detail, supersample=supersample, sharpen=sharpen,
                bloom=bloom, dither=True, yaw_deg=yaw, zoom=zoom, palette=palette, star_style=star_style,
                _return_array=True, _frame=i)
            writer.append_data(frame)
            frame_seconds.append(time.time() - t0)
            if (i + 1) % max(1, frames // 10) == 0 or i + 1 == frames:
                print(f"SM19 nebula video: frame {i + 1}/{frames}")
    report = {
        "status": "success", "mode": "nebula_video", "path": str(out.resolve()),
        "resolution": [size, size], "fps": fps, "frames": frames, "duration_s": frames / fps, "loop": bool(loop),
        "camera": {"yaw_deg": [yaw_a, yaw_b], "zoom": [zoom_a, zoom_b], "projection": "orthographic",
                   "easing": "cosine in/out" if not loop else "sinusoidal loop"},
        "model": morphology, "seed": int(seed), "depth_samples_per_pixel": int(n_depth),
        "quality": {"detail": detail, "supersample": supersample, "sharpen": sharpen, "bloom": bloom},
        "render_seconds_total": time.time() - started, "render_seconds_per_frame_mean": float(np.mean(frame_seconds)),
        "external_images_or_videos_used": False,
        "limitations": ["Synthetic model: parametric pillar/cloud geometry, assumed densities and dust; not a reconstruction of a real nebula.",
                        "Orthographic yaw/zoom camera; large yaw angles expose the simple 3-D shape of the model.",
                        "Stars are a fixed generated background and show no parallax.",
                        "Display tone mapping, sharpening and bloom are visualisation steps, not calibrated photometry."]}
    rp = Path(report_path) if report_path else out.with_suffix(".json")
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(rp.resolve())
    return report


def render_nasa_supernova_time_lapse(output_path=None, source_path=None,
                                        timeout=90, show=False, config=None):
    """Annotate NASA/ESA Hubble's real SN 1987A time-lapse with theory and data.

    The moving image frames come from the Hubble observation sequence (1994–2016).
    SM19 adds explanatory text only; it does not synthesize replacement frames or
    claim that the displayed equations were fit to each observed pixel.
    """
    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401
        from PIL import Image as PILImage, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError(
            "SN 1987A video needs Pillow, imageio, and imageio-ffmpeg. "
            "Install with: pip install pillow imageio imageio-ffmpeg"
        ) from exc

    cfg = config or SM19Config()
    out = Path(output_path) if output_path else (
        Path(cfg.output_dir) / "sm19_sn1987a_hubble_annotated_timelapse.mp4"
    )
    if out.suffix.lower() != ".mp4":
        raise ValueError("output_path must end with .mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    source_url = (
        "https://upload.wikimedia.org/wikipedia/commons/1/1d/"
        "Hubble_Chronicles_Brightening_of_Ring_around_Supernova_1987A_"
        "%281994-2016%29.webm"
    )
    source_page = (
        "https://science.nasa.gov/asset/hubble/"
        "hubble-chronicles-brightening-of-ring-around-an-exploded-star-annotated/"
    )
    source = Path(source_path) if source_path else (
        Path(cfg.output_dir) / "sm19_sn1987a_hubble_source.webm"
    )
    if source_path and not source.is_file():
        raise FileNotFoundError(f"NASA source video not found: {source}")
    if not source.is_file():
        source.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(source_url, headers={
            "User-Agent": "Anjay-SM19/2.0 (NASA Hubble supernova educational render)",
            "Accept": "video/webm,application/octet-stream",
        })
        with urllib.request.urlopen(req, timeout=float(timeout)) as response:
            raw = response.read(50 * 1024 * 1024 + 1)
        if len(raw) > 50 * 1024 * 1024:
            raise ValueError("NASA source video exceeds the 50 MiB safety limit.")
        if len(raw) < 10_000 or not raw.startswith(b"\x1aE\xdf\xa3"):
            raise ValueError("The downloaded source is not a valid WebM video.")
        source.write_bytes(raw)

    reader = imageio.get_reader(str(source), format="ffmpeg")
    meta = reader.get_meta_data()
    fps = float(meta.get("fps") or 29.97)
    duration_s = float(meta.get("duration") or 15.0)
    width, height = map(int, meta.get("size", (1280, 720)))
    if (width, height) != (1280, 720):
        raise ValueError(f"Expected NASA's 1280x720 source video; received {width}x{height}.")

    font_dir = Path("C:/Windows/Fonts")
    font_regular_candidates = (
        font_dir / "segoeui.ttf",
        font_dir / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    font_bold_candidates = (
        font_dir / "segoeuib.ttf",
        font_dir / "arialbd.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    )
    def load_font(candidates, size):
        for candidate in candidates:
            if candidate.is_file():
                try:
                    return ImageFont.truetype(str(candidate), size=size)
                except OSError:
                    pass
        return ImageFont.load_default()

    title_font = load_font(font_bold_candidates, 27)
    subtitle_font = load_font(font_regular_candidates, 15)
    heading_font = load_font(font_bold_candidates, 20)
    body_font = load_font(font_regular_candidates, 17)
    footer_font = load_font(font_regular_candidates, 12)

    panels = [
        (
            "EXPANSION MODEL",
            "r(t) ≈ v_ej t",
            "NASA early outer-ejecta speeds: 2,000–30,000 km/s.",
            "E_k = 1/2 M_ej v_ej^2. Energy scale; no ejecta mass assumed.",
        ),
        (
            "SHOCK–RING INTERACTION",
            "v_s = dr_s/dt",
            "The blast shock compresses and heats pre-existing gas, lighting bright knots.",
            "NASA: ring diameter ~1 light-year; likely shed ~20,000 years before explosion.",
        ),
        (
            "OBSERVED EVOLUTION",
            "Hubble: 1994–2016",
            "SN 1987A exploded in 1987; this is the later remnant, not the initial flash.",
            "Distance ~163,000 light-years, in the Large Magellanic Cloud.",
        ),
    ]

    def wrapped_lines(draw, text, font, max_width):
        lines = []
        current = ""
        for word in text.split():
            candidate = (current + " " + word).strip()
            if current and draw.textlength(candidate, font=font) > max_width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    def draw_wrapped(draw, text, xy, font, fill, max_width, line_height):
        x, y = xy
        for line in wrapped_lines(draw, text, font, max_width):
            draw.text((x, y), line, font=font, fill=fill)
            y += line_height
        return y

    writer = None
    frames_written = 0
    try:
        writer = imageio.get_writer(
            str(out), fps=fps, codec="libx264", quality=8, macro_block_size=16,
            pixelformat="yuv420p",
        )
        for frame_index, frame in enumerate(reader):
            elapsed = frame_index / max(fps, 1e-9)
            phase = min(2, int(3 * elapsed / max(duration_s, 1e-9)))
            base = PILImage.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB").convert("RGBA")
            layer = PILImage.new("RGBA", base.size, (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            draw.rounded_rectangle((18, 14, width - 18, 98), radius=14,
                                   fill=(3, 7, 16, 218), outline=(125, 177, 225, 175), width=1)
            draw.text((34, 25), "SN 1987A  |  NASA / ESA HUBBLE OBSERVATIONS",
                      font=title_font, fill=(245, 248, 255, 255))
            draw.text((35, 64), "Observed remnant evolution, 1994–2016  •  the explosion occurred in 1987",
                      font=subtitle_font, fill=(190, 211, 237, 255))

            # The source footage centers the nebula and date in a black field.
            # Keep the ring and date unobstructed by placing the science panel
            # entirely in the right-side black margin.
            left, top, right, bottom = width - 306, 112, width - 18, height - 30
            draw.rounded_rectangle((left, top, right, bottom), radius=13,
                                   fill=(3, 7, 16, 232), outline=(125, 177, 225, 190), width=1)
            heading, equation, data_line, theory_line = panels[phase]
            text_x, max_text = left + 15, right - left - 30
            draw.text((text_x, top + 15), "NASA DATA + MODEL", font=subtitle_font,
                      fill=(255, 202, 112, 255))
            y = draw_wrapped(draw, heading, (text_x, top + 48), heading_font,
                             (245, 248, 255, 255), max_text, 25)
            y = draw_wrapped(draw, equation, (text_x, y + 11), heading_font,
                             (142, 204, 255, 255), max_text, 27)
            y = draw_wrapped(draw, data_line, (text_x, y + 17), body_font,
                             (225, 235, 248, 255), max_text, 22)
            y = draw_wrapped(draw, theory_line, (text_x, y + 13), body_font,
                             (225, 235, 248, 255), max_text, 22)
            draw.line((text_x, bottom - 58, right - 15, bottom - 58),
                      fill=(125, 177, 225, 110), width=1)
            draw_wrapped(draw, "Sources: NASA Science, Hubble SN 1987A; A Ring's Light Show. Credits: NASA, ESA, Kirshner, Challis.",
                         (text_x, bottom - 47), footer_font,
                         (170, 190, 216, 255), max_text, 16)

            composed = PILImage.alpha_composite(base, layer).convert("RGB")
            writer.append_data(np.asarray(composed, dtype=np.uint8))
            frames_written += 1
    finally:
        reader.close()
        if writer is not None:
            writer.close()

    if frames_written == 0 or not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("SN 1987A time-lapse render produced no video frames.")

    report = {
        "status": "success",
        "mode": "nasa_supernova_time_lapse",
        "path": str(out.resolve()),
        "report_path": str(out.with_suffix(".json").resolve()),
        "source_path": str(source.resolve()),
        "source_page": source_page,
        "data_sources": [
            source_page,
            "https://science.nasa.gov/asset/hubble/supernova-1987a/",
            "https://science.nasa.gov/asset/hubble/a-rings-light-show/",
        ],
        "source_video_mirror": source_url,
        "object": "Supernova 1987A",
        "observation_range": "1994–2016",
        "telescope": "NASA/ESA Hubble Space Telescope",
        "video_size_px": [width, height],
        "fps": fps,
        "duration_s": frames_written / fps,
        "frames_written": frames_written,
        "observed_facts": {
            "distance_light_year": 163000,
            "circumstellar_ring_diameter_light_year": 1.0,
            "early_outer_ejecta_velocity_km_s": [2000, 30000],
            "ring_origin_estimate_years_before_explosion": 20000,
        },
        "equations_shown": [
            "r(t) approximately v_ej * t (free-expansion kinematic approximation)",
            "E_k = 1/2 * M_ej * v_ej^2 (kinetic-energy scale; M_ej is not assumed)",
            "v_s = dr_s/dt (shock-front speed definition)",
        ],
        "theory_summary": (
            "The supernova blast expands into circumstellar material shed before the explosion; "
            "the shock compresses and heats the ring gas, producing bright knots."
        ),
        "data_provenance": (
            "NASA/ESA Hubble time-lapse observations from 1994–2016; SM19 adds explanatory "
            "equation/data text overlays. Frames are not a new synthetic simulation."
        ),
        "credits": "NASA, ESA, Robert Kirshner, Peter Challis",
        "limitations": [
            "The video shows the remnant years after the 1987 explosion, not the initial flash.",
            "Equation overlays are explanatory physics, not a fit to every image pixel.",
            "The energy equation is not numerically evaluated because ejecta mass is not supplied.",
            "Output uses the source clip's native 1280x720 image dimensions; it is not 1080p.",
        ],
        "synthetic_frames_generated": False,
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


HORSEHEAD_NASA_IMAGE_URL = (
    "https://assets.science.nasa.gov/dynamicimage/assets/science/missions/hubble/"
    "nebulae/emission/STScI-01EVT1JBQVFXQ7DWD6Q54K7B2M.png"
    "?fit=clip&h=960&w=2000"
)
HORSEHEAD_NASA_PAGE = "https://science.nasa.gov/asset/hubble/horsehead-nebula-infrared/"


def render_horsehead_nebula(width=None, height=None, seed=None,
                            output_path=None, show=False, timeout=60,
                            **kwargs):
    """Generate an equation-based Horsehead-shaped synthetic cloud locally.

    This legacy entrypoint is retained for compatibility. It no longer downloads,
    embeds, or reads NASA/ESA images or videos. The silhouette is a parametric
    density assumption used by the synthetic volume renderer, not a scientific
    reconstruction of Barnard 33.
    """
    target_size = int(kwargs.pop("size", max(int(width or 900), int(height or 900))))
    return render_nebula_model(
        size=min(1536, max(256, target_size)),
        seed=SM19Config().random_seed if seed is None else seed,
        output_path=output_path, show=show,
        temperature_K=kwargs.pop("temperature_K", 9000.0),
        density_contrast=kwargs.pop("density_contrast", 1.0),
        model="horsehead",
        n_depth=kwargs.pop("n_depth", 48),
        electron_density_cm3=kwargs.pop("electron_density_cm3", 1200.0),
        dust_opacity=kwargs.pop("dust_opacity", 0.65),
        depth_size_pc=kwargs.pop("depth_size_pc", 5.0),
        use_gpu=kwargs.pop("use_gpu", True),
    )

def render_observation_image(image_path=None, image_url=None, output_path=None,
                             show=True, title=None, preserve_pixels=True, timeout=30):
    """Display/save an actual supplied observation image; never synthesize data.

    Supply either image_path (local FITS-converted PNG/JPEG/TIFF/etc.) or
    image_url. FITS support is optional via astropy. The original pixel values
    are retained when preserve_pixels=True; the saved PNG is a faithful display
    copy, not a new astronomical observation.
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Observation rendering requires matplotlib.")
    if bool(image_path) == bool(image_url):
        raise ValueError("Provide exactly one of image_path or image_url.")

    source_label = None
    temp_path = None
    try:
        if image_url:
            from urllib.parse import urlparse
            parsed = urlparse(str(image_url))
            if parsed.scheme not in ("https", "http"):
                raise ValueError("image_url must use HTTP or HTTPS.")
            req = urllib.request.Request(str(image_url), headers={
                "User-Agent": "Anjay-SM19/2.0 observational-image-loader",
                "Accept": "image/*,application/fits,application/octet-stream"})
            with urllib.request.urlopen(req, timeout=float(timeout)) as response:
                raw = response.read(100 * 1024 * 1024 + 1)
            if len(raw) > 100 * 1024 * 1024:
                raise ValueError("Observation image exceeds the 100 MiB safety limit.")
            suffix = Path(parsed.path).suffix or ".dat"
            temp_path = Path(SM19Config().output_dir) / ("observation_input" + suffix)
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_bytes(raw)
            src = temp_path
            source_label = str(image_url)
        else:
            src = Path(image_path).expanduser().resolve()
            if not src.is_file():
                raise FileNotFoundError(f"Observation image not found: {src}")
            source_label = str(src)

        if src.suffix.lower() in (".fits", ".fit", ".fts", ".fits.gz"):
            try:
                from astropy.io import fits
            except ImportError as exc:
                raise RuntimeError("FITS input requires optional dependency: py -3.13 -m pip install astropy") from exc
            with fits.open(src, memmap=True) as hdul:
                data = np.asarray(hdul[0].data, dtype=np.float64)
            data = np.squeeze(data)
            if data.ndim != 2:
                raise ValueError(f"Expected a 2-D FITS image plane; got shape {data.shape}")
            finite = np.isfinite(data)
            if not finite.any():
                raise ValueError("FITS image contains no finite pixels.")
            lo, hi = np.nanpercentile(data[finite], [1, 99.5])
            shown = np.clip((data - lo) / max(float(hi-lo), 1e-12), 0, 1)
            shown[~finite] = 0
            pixel_shape = list(data.shape)
            pixel_min = float(np.nanmin(data))
            pixel_max = float(np.nanmax(data))
            render_kind = "FITS scientific image with percentile display stretch"
        else:
            from PIL import Image as PILImage
            with PILImage.open(src) as im:
                im.load()
                arr = np.asarray(im).copy()
            pixel_shape = list(arr.shape)
            pixel_min = float(np.min(arr))
            pixel_max = float(np.max(arr))
            shown = arr
            render_kind = "observational image pixels preserved"

        out = Path(output_path) if output_path else Path(SM19Config().output_dir) / "sm19_observation_render.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        # Preserve original image colors/pixels for raster input; FITS uses a display stretch.
        if src.suffix.lower() in (".fits", ".fit", ".fts", ".fits.gz"):
            plt.imsave(str(out), shown, cmap="gray", vmin=0, vmax=1)
        else:
            from PIL import Image as PILImage
            PILImage.fromarray(shown).save(out)

        if show:
            fig, ax = plt.subplots(figsize=(9, 8))
            if src.suffix.lower() in (".fits", ".fit", ".fts", ".fits.gz"):
                ax.imshow(shown, cmap="gray", origin="lower", vmin=0, vmax=1)
            else:
                ax.imshow(shown, origin="upper")
            ax.set_title(title or "SM19 — supplied astronomical observation")
            ax.set_axis_off(); fig.tight_layout(); plt.show()
        else:
            fig = None
        report = {"status": "success", "mode": "observation_image",
                  "source": source_label, "output_path": str(out.resolve()),
                  "input_pixel_shape": pixel_shape, "input_pixel_min": pixel_min,
                  "input_pixel_max": pixel_max, "render_method": render_kind,
                  "synthetic_data_generated": False,
                  "note": "This is the supplied observation displayed by SM19; it is not a simulation or a new telescope observation.",
                  "figure": fig}
        report_path = out.with_suffix(".json")
        report_path.write_text(json.dumps({k:v for k,v in report.items() if k != "figure"}, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path.resolve())
        return report
    finally:
        if temp_path is not None:
            try: temp_path.unlink(missing_ok=True)
            except OSError: pass


_IMPLICIT_EQUATION_HINT = r"(?:\b[xyz]\b\s*(?:\^|[=+*/-])|[=^]\s*[xyz0-9(])"


def _looks_like_implicit_equation(text):
    """True only for a bare formula in x, y, z such as 'x^2+y^2+z^2=4' or 'z = sin(x)*cos(y)'.

    Lets formulas run locally even when ai=True instead of being sent to the AI bridge (which fails when no
    provider is configured). A sentence that merely contains an equation is NOT matched, so those still go to the AI.
    """
    s = str(text or "").strip()
    if not SYMPY_AVAILABLE or not s or not re.search(_IMPLICIT_EQUATION_HINT, s, flags=re.I):
        return False
    # Never hand attribute access, quotes, brackets or dunder names to the expression parser.
    if "_" in s or re.search(r"[A-Za-z]\s*\.|\.\s*[A-Za-z]", s) or not re.fullmatch(r"[A-Za-z0-9\s.+\-*/^()=,]+", s):
        return False
    try:
        symbols = {name: sp.Symbol(name) for name in "xyz"}
        transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
        free = set()
        for side in s.split("=", 1):
            free |= parse_expr(side, local_dict=dict(symbols), transformations=transformations).free_symbols
        return free <= set(symbols.values())
    except Exception:
        return False




def _sm19_load_netcdf_source(path, data_key=None, include_frame_coordinates=False):
    """Read one numeric NetCDF variable while retaining its units and attributes."""
    def choose_key(names):
        names = list(names)
        key = data_key or (names[0] if len(names) == 1 else None)
        if key is None or key not in names:
            raise ValueError(f"Choose data_key from NetCDF variables: {names}")
        return key

    def clean_values(values):
        if np.ma.isMaskedArray(values):
            dtype = np.complex128 if np.iscomplexobj(values) else np.float64
            values = values.astype(dtype).filled(np.nan)
        return np.asarray(values)

    def scalar_attr(value):
        if isinstance(value, np.ndarray) and value.size == 1:
            value = value.item()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        if isinstance(value, np.generic):
            return value.item()
        return value

    try:
        from netCDF4 import Dataset
    except ImportError:
        Dataset = None
    if Dataset is not None:
        with Dataset(str(path), "r") as ds:
            variables = {}
            def collect(group, prefix=""):
                for name, var in group.variables.items():
                    variables[prefix + name] = var
                for name, child in group.groups.items():
                    collect(child, prefix + name + "/")
            collect(ds)
            key = choose_key(variables)
            var = variables[key]
            values = clean_values(var[...])
            attrs = {name: scalar_attr(var.getncattr(name)) for name in var.ncattrs()}
            metadata = {"data_key": key, "netcdf_dimensions": list(var.dimensions), **attrs}
            if include_frame_coordinates and var.dimensions:
                dim = var.dimensions[0]
                coord = next((candidate for candidate in variables.values()
                              if candidate.name.rsplit("/", 1)[-1] == dim
                              and tuple(candidate.dimensions) == (dim,)
                              and len(candidate) == values.shape[0]), None)
                if coord is not None:
                    metadata["_sm19_frame_coordinates"] = np.asarray(coord[...])
                    metadata["_sm19_frame_coordinate_name"] = coord.name
                    metadata["_sm19_frame_coordinate_units"] = scalar_attr(getattr(coord, "units", ""))
                    metadata["frame_coordinate_source"] = "NetCDF coordinate variable"
            return values, metadata

    # HDF5-based NetCDF4 can be read through h5py. Apply packing metadata so
    # displayed values follow the physical scale documented by the variable.
    h5_failure = None
    try:
        import h5py
        with h5py.File(path, "r") as h5:
            datasets = []
            h5.visititems(lambda name, obj: datasets.append(name) if isinstance(obj, h5py.Dataset)
                          and np.dtype(obj.dtype).kind in "biufc" else None)
            key = choose_key(datasets)
            ds = h5[key]
            values = np.asarray(ds[()])
            attrs = {str(k): scalar_attr(v) for k, v in ds.attrs.items()}
            fill = attrs.get("_FillValue", attrs.get("missing_value"))
            if isinstance(fill, (int, float, np.number)) and values.dtype.kind in "iuf":
                values = values.astype(np.float64, copy=False)
                values[values == fill] = np.nan
            scale = float(attrs.get("scale_factor", 1.0))
            offset = float(attrs.get("add_offset", 0.0))
            if scale != 1.0 or offset != 0.0:
                values = values.astype(np.float64, copy=False) * scale + offset
            metadata = {"data_key": key, **attrs}
            if include_frame_coordinates and ds.ndim:
                dim_name = ds.dims[0].label
                scales = list(ds.dims[0].values())
                coord = scales[0] if scales else (h5.get(dim_name) if dim_name else None)
                if isinstance(coord, h5py.Dataset) and coord.ndim == 1 and len(coord) == values.shape[0]:
                    metadata["_sm19_frame_coordinates"] = np.asarray(coord[()])
                    metadata["_sm19_frame_coordinate_name"] = coord.name.rsplit("/", 1)[-1]
                    metadata["_sm19_frame_coordinate_units"] = scalar_attr(coord.attrs.get("units", ""))
                    metadata["frame_coordinate_source"] = "NetCDF dimension scale"
            return values, metadata
    except ImportError:
        pass
    except OSError as exc:
        h5_failure = exc

    try:
        from scipy.io import netcdf_file
        with netcdf_file(str(path), "r", mmap=False, maskandscale=True) as ds:
            names = list(ds.variables)
            key = choose_key(names)
            var = ds.variables[key]
            values = clean_values(var.data.copy())
            attrs = {str(k): scalar_attr(v) for k, v in getattr(var, "_attributes", {}).items()}
            metadata = {"data_key": key, "netcdf_dimensions": list(var.dimensions), **attrs}
            if include_frame_coordinates and var.dimensions:
                dim = var.dimensions[0]
                coord = ds.variables.get(dim)
                if coord is not None and tuple(coord.dimensions) == (dim,) and coord.shape[0] == values.shape[0]:
                    metadata["_sm19_frame_coordinates"] = clean_values(coord.data.copy())
                    metadata["_sm19_frame_coordinate_name"] = dim
                    metadata["_sm19_frame_coordinate_units"] = scalar_attr(getattr(coord, "units", ""))
                    metadata["frame_coordinate_source"] = "NetCDF coordinate variable"
            return values, metadata
    except ImportError as exc:
        raise RuntimeError("NetCDF needs netCDF4 or h5py; classic NetCDF-3 also works with scipy") from exc
    except Exception as exc:
        detail = f"; HDF5 reader: {h5_failure}" if h5_failure else ""
        raise ValueError(f"Unable to read NetCDF variable: {exc}{detail}. For NetCDF4/HDF5, install netCDF4 or h5py.") from exc


def _sm19_load_cdf_source(path, data_key=None, include_frame_coordinates=False):
    """Read a NASA/ISTP CDF variable through the optional cdflib package."""
    try:
        import cdflib
    except ImportError as exc:
        raise RuntimeError("NASA CDF input requires cdflib: pip install cdflib") from exc
    cdf = cdflib.CDF(str(path))
    try:
        info = cdf.cdf_info()
        zvars = list(getattr(info, "zVariables", []) or [])
        rvars = list(getattr(info, "rVariables", []) or [])
        names = zvars + rvars
        key = data_key or (names[0] if len(names) == 1 else None)
        if key is None or key not in names:
            raise ValueError(f"Choose data_key from NASA CDF variables: {names}")
        values = cdf.varget(key)
        if np.ma.isMaskedArray(values):
            values = values.filled(np.nan)
        attrs = cdf.varattsget(key) or {}
        metadata = {str(k): (v.item() if isinstance(v, np.generic) else v)
                    for k, v in attrs.items() if isinstance(v, (str, int, float, bool, bytes, np.generic))}
        for key_name, val in list(metadata.items()):
            if isinstance(val, bytes):
                metadata[key_name] = val.decode("utf-8", errors="replace")
        metadata["data_key"] = key
        if include_frame_coordinates and np.asarray(values).ndim:
            dependency = metadata.get("DEPEND_0")
            if isinstance(dependency, str) and dependency in names:
                coordinates = np.asarray(cdf.varget(dependency))
                if coordinates.ndim == 1 and len(coordinates) == np.asarray(values).shape[0]:
                    coord_attrs = cdf.varattsget(dependency) or {}
                    metadata["_sm19_frame_coordinates"] = coordinates
                    metadata["_sm19_frame_coordinate_name"] = dependency
                    metadata["_sm19_frame_coordinate_units"] = str(coord_attrs.get("UNITS", coord_attrs.get("units", "")))
                    try:
                        coord_info = cdf.varinq(dependency)
                        metadata["_sm19_frame_coordinate_type"] = str(getattr(coord_info, "Data_Type_Description", ""))
                    except Exception:
                        pass
                    metadata["frame_coordinate_source"] = "CDF DEPEND_0 variable"
        return np.asarray(values), metadata
    finally:
        close = getattr(cdf, "close", None)
        if callable(close):
            close()


def render_scientific_data(input_path, output_path=None, report_path=None, data_key=None,
                           projection="max", axis=0, slice_index=None, frame_index=0,
                           units="", title=None, cmap="magma", stretch="linear",
                           x_label=None, y_label=None, x_column=0, y_column=1,
                           data_kind="auto", slice_indices=None, frame_axis=0,
                           channel=0, show=False):
    """Render user numeric/image data and report exactly which display transform was used."""
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("User-data rendering requires matplotlib: pip install matplotlib")
    source = Path(input_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Scientific data file not found: {source}")
    suffix = source.suffix.lower()
    is_fits_source = suffix in (".fits", ".fit", ".fts") or source.name.lower().endswith((".fits.gz", ".fit.gz", ".fts.gz"))
    metadata = {}
    plot_wcs = None
    wcs_safe_numpy_projection_axis = None
    wcs_axes_allowed = False
    if suffix == ".npy":
        array = np.load(source, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            names = list(archive.files)
            if not names:
                raise ValueError("NPZ archive contains no arrays")
            key = data_key or (names[0] if len(names) == 1 else None)
            if key is None or key not in archive:
                raise ValueError(f"Choose data_key from NPZ arrays: {names}")
            array = np.asarray(archive[key])
            metadata["data_key"] = key
    elif suffix in (".csv", ".tsv", ".txt", ".dat"):
        delimiter = "\t" if suffix == ".tsv" else ("," if suffix == ".csv" else None)
        try:
            array = np.loadtxt(source, delimiter=delimiter, comments="#", ndmin=1)
        except ValueError:
            array = np.genfromtxt(source, delimiter=delimiter, comments="#", skip_header=1)
        array = np.asarray(array)
    elif suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            key = data_key or next((k for k in ("data", "values", "array", "image", "cube") if k in payload), None)
            if key is None:
                raise ValueError("JSON needs a numeric 'data'/'values'/'array' field or data_key")
            array = np.asarray(payload[key])
            metadata = {k: v for k, v in payload.items() if k != key and isinstance(v, (str, int, float, bool, list, dict))}
            metadata["data_key"] = key
        else:
            array = np.asarray(payload)
    elif is_fits_source:
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise RuntimeError("FITS rendering requires astropy: pip install astropy") from exc
        with fits.open(source, memmap=True) as hdus:
            candidates = [h for h in hdus if getattr(h, "data", None) is not None]
            if not candidates:
                raise ValueError("FITS file contains no image/table data")
            indexed = [(idx, h) for idx, h in enumerate(hdus) if getattr(h, "data", None) is not None]
            if data_key is None:
                hdu = candidates[0]
            else:
                match = next(((idx, h) for idx, h in indexed
                              if h.name == str(data_key) or str(idx) == str(data_key)), None)
                if match is None:
                    raise ValueError(f"FITS data_key {data_key!r} did not match an HDU name/index")
                hdu = match[1]
            if getattr(hdu.data, "dtype", None) is not None and hdu.data.dtype.names:
                cols = [np.asarray(hdu.data[name]) for name in hdu.data.dtype.names]
                array = np.column_stack(cols)
                metadata["fits_columns"] = list(hdu.data.dtype.names)
            else:
                array = np.asarray(hdu.data)
            metadata.update({str(k): v for k, v in hdu.header.items() if isinstance(v, (str, int, float, bool))})
            metadata["fits_hdu"] = hdu.name
            try:
                from astropy.wcs import WCS
                candidate_wcs = WCS(hdu.header)
                if candidate_wcs.has_celestial:
                    plot_wcs = candidate_wcs.celestial
                    metadata["display_coordinate_system"] = "FITS celestial WCS"
                    metadata["wcs_axes"] = list(plot_wcs.wcs.ctype)
                    if hdu.data.ndim >= 3:
                        physical_types = candidate_wcs.world_axis_physical_types or []
                        corr = np.asarray(candidate_wcs.axis_correlation_matrix, dtype=bool)
                        celestial_world = [i for i, item in enumerate(physical_types)
                                           if item and str(item).startswith("pos.")]
                        if celestial_world:
                            celestial_pixels = set(np.flatnonzero(np.any(corr[celestial_world], axis=0)).tolist())
                            noncelestial_pixels = [i for i in range(hdu.data.ndim) if i not in celestial_pixels]
                            if len(celestial_pixels) == 2 and len(noncelestial_pixels) == 1:
                                wcs_safe_numpy_projection_axis = hdu.data.ndim - 1 - noncelestial_pixels[0]
                                metadata["wcs_safe_numpy_projection_axis"] = wcs_safe_numpy_projection_axis
            except Exception as wcs_error:
                metadata["wcs_display_note"] = f"WCS metadata retained; coordinate axes unavailable: {wcs_error}"
    elif suffix == ".wav":
        import wave
        with wave.open(str(source), "rb") as wav:
            channels = int(wav.getnchannels())
            sample_width = int(wav.getsampwidth())
            sample_rate = int(wav.getframerate())
            nframes = int(wav.getnframes())
            if wav.getcomptype() != "NONE":
                raise ValueError(f"Compressed WAV encoding {wav.getcomptype()!r} is unsupported")
            raw = wav.readframes(nframes)
        if sample_width == 1:
            samples = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
        elif sample_width == 2:
            samples = np.frombuffer(raw, dtype="<i2")
        elif sample_width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            samples = (packed ^ 0x800000) - 0x800000
        elif sample_width == 4:
            samples = np.frombuffer(raw, dtype="<i4")
        else:
            raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")
        array = samples.reshape(-1, channels)
        metadata.update({"sample_rate_hz": sample_rate, "channels": channels,
                         "sample_width_bytes": sample_width,
                         "duration_seconds": nframes / sample_rate,
                         "wave_units": "PCM sample counts",
                         "units": "PCM sample counts", "x_label": "Time (s)",
                         "y_label": "Amplitude (PCM sample counts)"})
    elif suffix in (".nc", ".nc4", ".netcdf"):
        array, metadata = _sm19_load_netcdf_source(source, data_key=data_key)
    elif suffix == ".cdf":
        array, metadata = _sm19_load_cdf_source(source, data_key=data_key)
    elif suffix in (".h5", ".hdf5"):
        array, metadata = _sm19_load_netcdf_source(source, data_key=data_key)
    elif suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
        try:
            from PIL import Image
            with Image.open(source) as im:
                array = np.asarray(im.convert("RGB"))
        except ImportError as exc:
            raise RuntimeError("Image input requires Pillow: pip install pillow") from exc
    else:
        raise ValueError("Supported inputs: NPY, NPZ, CSV, TSV, TXT, DAT, JSON, FITS, NetCDF, NASA CDF, HDF5, WAV/PCM, PNG, JPG, TIFF, BMP")

    array = np.asarray(array)
    input_shape = list(array.shape)
    input_dtype = str(array.dtype)
    data_kind = str(data_kind).lower()
    if data_kind not in ("auto", "table", "spectrum", "image"):
        raise ValueError("data_kind must be auto, table, spectrum, or image")
    tabular_source = suffix in (".csv", ".tsv", ".txt", ".dat") and array.ndim == 2 and array.shape[1] >= 2
    is_audio_waveform = suffix == ".wav"
    is_tabular = is_audio_waveform or (array.ndim == 2 and (data_kind in ("table", "spectrum") or
                                     (data_kind == "auto" and tabular_source and array.shape[1] == 2)))
    if data_kind == "table" and array.ndim != 2:
        raise ValueError("data_kind='table' requires a 2-D numeric input")
    if array.size == 0 or array.dtype.kind not in "biufc":
        raise ValueError(f"Input must contain numeric data; got dtype={array.dtype}")
    if np.iscomplexobj(array):
        array = np.abs(array)
        metadata["complex_display"] = "absolute value"
    array = array.astype(np.float64, copy=False)
    finite = np.isfinite(array)
    if not finite.any():
        raise ValueError("Input contains no finite numeric values")
    data_min, data_max = float(np.nanmin(array)), float(np.nanmax(array))
    data_mean, data_std = float(np.nanmean(array)), float(np.nanstd(array))
    operation = f"tabular x-y plot: columns {int(x_column)} and {int(y_column)}" if is_tabular else "native data display"

    # Color channel inference is explicit for array files to avoid mistaking a
    # small 3-D scientific cube (whose last axis happens to be length 3) for RGB.
    image_suffixes = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
    is_color = (array.ndim in (3, 4) and array.shape[-1] in (3, 4)
                and (suffix in image_suffixes or data_kind == "image"))
    operation_parts = []
    if is_audio_waveform:
        channel = int(channel)
        if not 0 <= channel < array.shape[1]:
            raise ValueError(f"channel must be in [0, {array.shape[1]-1}]")
        sample_rate = float(metadata["sample_rate_hz"])
        time_axis_s = np.arange(array.shape[0], dtype=np.float64) / sample_rate
        display_data = np.column_stack((time_axis_s, array[:, channel]))
        operation_parts.append(f"WAV channel {channel} plotted against time from sample rate {sample_rate:g} Hz")
    elif is_tabular:
        display_data = array
        operation_parts.append(f"tabular x-y plot: columns {int(x_column)} and {int(y_column)}")
    elif is_color and array.ndim == 3:
        display_data = array
        operation_parts.append("native RGB(A) image")
    elif is_color and array.ndim == 4:
        fa = int(frame_axis) % array.ndim
        fi = int(frame_index)
        if not 0 <= fi < array.shape[fa]:
            raise ValueError(f"frame_index must be in [0, {array.shape[fa]-1}] for frame_axis={fa}")
        display_data = np.take(array, fi, axis=fa)
        operation_parts.append(f"RGB(A) frame {fi} selected on axis {fa}")
    elif array.ndim <= 2:
        display_data = array
        operation_parts.append("native data display")
        wcs_axes_allowed = bool(plot_wcs is not None and array.ndim == 2 and not is_tabular)
    else:
        display_data = array
        axes = list(range(array.ndim))
        selected = slice_indices or {}
        if not isinstance(selected, dict):
            raise ValueError("slice_indices must be a mapping of original axis numbers to indices")
        normalized = {}
        for key, value in selected.items():
            original_axis = int(key)
            if original_axis < 0:
                original_axis += array.ndim
            if not 0 <= original_axis < array.ndim:
                raise ValueError(f"slice_indices axis {key} is outside input rank {array.ndim}")
            normalized[original_axis] = int(value)
        # Remove axes from high to low so original axis numbers remain stable.
        for original_axis in sorted(normalized, reverse=True):
            current_axis = axes.index(original_axis)
            index = normalized[original_axis]
            if not 0 <= index < display_data.shape[current_axis]:
                raise ValueError(f"slice index {index} is outside axis {original_axis} length {display_data.shape[current_axis]}")
            display_data = np.take(display_data, index, axis=current_axis)
            axes.pop(current_axis)
            operation_parts.append(f"slice original axis {original_axis} at {index}")
        if display_data.ndim > 4:
            raise ValueError(
                f"Input rank {array.ndim} still has {display_data.ndim} dimensions after slice_indices; "
                "select enough axes to leave at most a 4-D frame/volume. No axes were silently discarded."
            )
        # A 4-D scalar array is interpreted as a sequence of 3-D volumes. The
        # frame axis is configurable; remaining volume projection is explicit below.
        if display_data.ndim == 4:
            fa = int(frame_axis) % display_data.ndim
            fi = int(frame_index)
            if not 0 <= fi < display_data.shape[fa]:
                raise ValueError(f"frame_index must be in [0, {display_data.shape[fa]-1}] for frame_axis={fa}")
            display_data = np.take(display_data, fi, axis=fa)
            original_frame_axis = axes.pop(fa)
            operation_parts.append(f"frame {fi} selected on original axis {original_frame_axis}")
        if display_data.ndim == 3 and data_kind == "image" and display_data.shape[-1] in (3, 4):
            operation_parts.append("RGB(A) image after axis selection")
        elif display_data.ndim == 3:
            ax = int(axis) % display_data.ndim
            proj = str(projection).lower()
            original_projected_axis = axes[ax]
            wcs_axes_allowed = bool(plot_wcs is not None and
                                    wcs_safe_numpy_projection_axis == original_projected_axis)
            if proj == "slice":
                index = int(slice_index if slice_index is not None else display_data.shape[ax] // 2)
                if not 0 <= index < display_data.shape[ax]:
                    raise ValueError(f"slice_index must be in [0, {display_data.shape[ax]-1}] on axis {ax}")
                display_data = np.take(display_data, index, axis=ax)
                operation_parts.append(f"slice current axis {ax} at {index}")
            elif proj in ("max", "mean", "sum"):
                reduce_fn = {"max": np.nanmax, "mean": np.nanmean, "sum": np.nansum}[proj]
                display_data = reduce_fn(display_data, axis=ax)
                operation_parts.append(f"{proj} projection on current axis {ax}; sum is a physical integral only when the data units and sampling support it")
            else:
                raise ValueError("projection must be max, mean, sum, or slice")
        elif display_data.ndim not in (1, 2):
            raise ValueError(f"Unable to reduce input shape {input_shape} to a renderable scalar, line, plane, or RGB image")
        if not operation_parts:
            operation_parts.append("selected data view")
    operation = "; ".join(operation_parts)

    display_data = np.asarray(display_data)
    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / f"{source.stem}_sm19.png"
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        raise ValueError("output_path must end in .png, .jpg, .jpeg, .tif, or .tiff")
    out.parent.mkdir(parents=True, exist_ok=True)
    if wcs_axes_allowed and plot_wcs is not None and display_data.ndim == 2 and not is_tabular:
        fig = plt.figure(figsize=(12, 7), constrained_layout=True)
        axp = fig.add_subplot(111, projection=plot_wcs)
        has_wcs_axes = True
    else:
        fig, axp = plt.subplots(figsize=(12, 7), constrained_layout=True)
        has_wcs_axes = False
    scale = str(stretch).lower()
    if display_data.ndim == 0:
        axp.set_axis_off()
        axp.text(0.5, 0.53, f"{float(display_data):.8g}", ha="center", va="center", fontsize=30)
        axp.text(0.5, 0.42, units or "scalar input", ha="center", va="center", fontsize=15)
    if is_tabular and display_data.ndim == 2 and display_data.shape[1] >= 2:
        xc, yc = int(x_column), int(y_column)
        if not (0 <= xc < display_data.shape[1] and 0 <= yc < display_data.shape[1]):
            raise ValueError(f"x_column/y_column must be in [0, {display_data.shape[1]-1}]")
        x, y = display_data[:, xc], display_data[:, yc]
        axp.plot(x, y, lw=1.4)
        axp.set_xlabel(x_label or (metadata.get("x_label") if isinstance(metadata.get("x_label"), str) else f"Column {xc}"))
        axp.set_ylabel(y_label or (units or (metadata.get("y_label") if isinstance(metadata.get("y_label"), str) else f"Column {yc}")))
        if scale != "linear":
            if scale not in ("log", "log10") or np.any(np.asarray(y)[np.isfinite(y)] <= 0):
                raise ValueError("Tabular stretch supports linear or log; log requires positive y values")
            axp.set_yscale("log")
    elif display_data.ndim == 1:
        axp.plot(np.arange(display_data.shape[0]), display_data, lw=1.4)
        axp.set_xlabel(x_label or "Sample index")
        axp.set_ylabel(y_label or (units or "Value"))
        if scale != "linear":
            if scale not in ("log", "log10") or np.any(display_data[np.isfinite(display_data)] <= 0):
                raise ValueError("1-D stretch supports linear or log; log requires positive values")
            axp.set_yscale("log")
    elif display_data.ndim == 2:
        if scale not in ("linear", "log", "log10"):
            raise ValueError("stretch must be linear or log")
        shown = np.ma.masked_invalid(display_data)
        if scale in ("log", "log10"):
            if np.any(shown.compressed() <= 0):
                raise ValueError("Log stretch requires strictly positive rendered values")
            from matplotlib.colors import LogNorm
            image = axp.imshow(shown, origin="lower", aspect="auto", cmap=cmap, norm=LogNorm())
        else:
            image = axp.imshow(shown, origin="lower", aspect="auto", cmap=cmap)
        axp.set_xlabel(x_label or ("Right Ascension" if has_wcs_axes else "Pixel / column index"))
        axp.set_ylabel(y_label or ("Declination" if has_wcs_axes else "Pixel / row index"))
        fig.colorbar(image, ax=axp, label=units or "Input value")
    elif display_data.ndim == 3 and display_data.shape[-1] in (3, 4):
        image_data = np.nan_to_num(display_data, nan=0.0)
        if image_data.max(initial=0) > 1.0:
            image_data = np.clip(image_data, 0, 255).astype(np.uint8)
        axp.imshow(image_data)
        axp.set_axis_off()
    else:
        raise ValueError(f"After selecting a frame/projection, display data must be 1-D, 2-D, or RGB(A); got shape {display_data.shape}")
    axp.set_title(title or f"{source.name} | {operation}")
    if display_data.ndim != 3:
        axp.grid(False)
    fig.savefig(out, dpi=160)
    if show:
        plt.show()
    plt.close(fig)
    report = {
        "status": "success", "mode": "render_scientific_data",
        "source_path": str(source.resolve()), "output_path": str(out.resolve()),
        "input_shape": input_shape, "input_dtype": input_dtype,
        "display_shape": list(display_data.shape), "display_operation": operation,
        "stretch": scale, "units": units or metadata.get("units") or metadata.get("UNITS") or metadata.get("BUNIT"),
        "finite_values": int(finite.sum()), "nonfinite_values": int(finite.size-finite.sum()),
        "data_min": data_min, "data_max": data_max, "data_mean": data_mean, "data_std": data_std,
        "metadata": metadata,
        "coordinate_system": "FITS celestial WCS" if has_wcs_axes else ("input metadata retained; pixel coordinates displayed" if is_fits_source else "array/pixel coordinates"),
        "scientific_note": "Rendering preserves input numeric values; projection, complex magnitude, and display stretch are reported transformations. FITS WCS coordinates are used when available. Visualization is not a new physical simulation."
    }
    rp = Path(report_path) if report_path else out.with_suffix(".json")
    rp.parent.mkdir(parents=True, exist_ok=True)
    report["report_path"] = str(rp.resolve())
    rp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report

def analyze_scientific_wave_data(input_path, output_path=None, report_path=None,
                                 spectrum_path=None, data_key=None, sample_rate_hz=None,
                                 sample_interval_s=None, time_column=0, value_column=1,
                                 channel=0, time_unit="s", time_scale_to_s=None,
                                 data_units="", window="hann", remove_mean=True,
                                 max_samples=2_000_000, show=False):
    """Compute a one-sided FFT amplitude spectrum and PSD from supplied samples."""
    source = Path(input_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Waveform data file not found: {source}")
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Wave spectrum rendering requires matplotlib: pip install matplotlib")
    suffix = source.suffix.lower()
    source_name = source.name.lower()
    metadata = {}
    measured_rate = None
    time_values = None
    if suffix == ".wav":
        import wave
        with wave.open(str(source), "rb") as wav:
            channels, width = int(wav.getnchannels()), int(wav.getsampwidth())
            measured_rate, count = float(wav.getframerate()), int(wav.getnframes())
            if wav.getcomptype() != "NONE":
                raise ValueError(f"Compressed WAV encoding {wav.getcomptype()!r} is unsupported; convert to PCM WAV")
            if count > int(max_samples):
                raise ValueError(f"WAV has {count:,} samples, above max_samples={int(max_samples):,}")
            raw = wav.readframes(count)
        if width == 1:
            samples = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0
        elif width == 2:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        elif width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            samples = ((packed ^ 0x800000) - 0x800000).astype(np.float64)
        elif width == 4:
            samples = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        else:
            raise ValueError(f"Unsupported PCM sample width: {width} bytes")
        samples = samples.reshape(-1, channels)
        channel = int(channel)
        if not 0 <= channel < channels:
            raise ValueError(f"channel must be in [0, {channels-1}]")
        y = samples[:, channel]
        data_units = data_units or "PCM counts"
        metadata.update({"source_encoding": "PCM WAV", "sample_rate_source": "WAV header",
                         "channels": channels, "selected_channel": channel,
                         "sample_width_bytes": width})
    elif suffix in (".npy", ".npz"):
        if suffix == ".npy":
            data = np.load(source, allow_pickle=False, mmap_mode="r")
        else:
            with np.load(source, allow_pickle=False) as archive:
                keys = list(archive.files)
                key = data_key or (keys[0] if len(keys) == 1 else None)
                if key is None or key not in archive:
                    raise ValueError(f"Choose data_key from NPZ arrays: {keys}")
                data = np.asarray(archive[key]); metadata["data_key"] = key
        if data.ndim == 1:
            y = np.asarray(data, dtype=np.float64)
        elif data.ndim == 2:
            tc, vc = int(time_column), int(value_column)
            if not (0 <= tc < data.shape[1] and 0 <= vc < data.shape[1]) or tc == vc:
                raise ValueError("time_column and value_column must be distinct valid columns")
            time_values, y = np.asarray(data[:, tc], dtype=np.float64), np.asarray(data[:, vc], dtype=np.float64)
        else:
            raise ValueError("Wave analysis accepts a 1-D signal or 2-D [time, value] table")
    elif suffix in (".csv", ".tsv", ".txt", ".dat"):
        delimiter = "\t" if suffix == ".tsv" else ("," if suffix == ".csv" else None)
        try:
            data = np.loadtxt(source, delimiter=delimiter, comments="#", ndmin=1)
        except ValueError:
            data = np.genfromtxt(source, delimiter=delimiter, comments="#", skip_header=1, ndmin=1)
        data = np.asarray(data)
        if data.ndim == 1:
            y = np.asarray(data, dtype=np.float64)
        elif data.ndim == 2:
            tc, vc = int(time_column), int(value_column)
            if not (0 <= tc < data.shape[1] and 0 <= vc < data.shape[1]) or tc == vc:
                raise ValueError("time_column and value_column must be distinct valid columns")
            time_values, y = np.asarray(data[:, tc], dtype=np.float64), np.asarray(data[:, vc], dtype=np.float64)
        else:
            raise ValueError("Wave analysis accepts a 1-D signal or 2-D [time, value] table")
    elif suffix in (".nc", ".nc4", ".netcdf", ".h5", ".hdf5"):
        data, source_meta = _sm19_load_netcdf_source(
            source, data_key=data_key, include_frame_coordinates=True)
        metadata.update(source_meta)
        time_values = source_meta.get("_sm19_frame_coordinates")
        coordinate_unit = str(source_meta.get("_sm19_frame_coordinate_units", "") or "").strip()
        if coordinate_unit:
            metadata["coordinate_time_unit"] = coordinate_unit
        attr_units = source_meta.get("units", source_meta.get("UNITS", ""))
        if not data_units and attr_units:
            data_units = str(attr_units)
        data = np.asarray(data)
        if data.ndim == 1:
            y = np.asarray(data, dtype=np.float64)
        elif data.ndim == 2 and time_values is not None and len(time_values) == data.shape[0]:
            channel = int(channel)
            if not 0 <= channel < data.shape[1]:
                raise ValueError(f"channel must be in [0, {data.shape[1]-1}]")
            y = np.asarray(data[:, channel], dtype=np.float64)
            metadata["selected_channel"] = channel
        else:
            raise ValueError("NetCDF/HDF5 wave variable must be 1-D, or 2-D [time, channel] with a coordinate variable")
        metadata["source_format"] = "NetCDF" if suffix in (".nc", ".nc4", ".netcdf") else "HDF5"
    elif suffix == ".cdf":
        data, source_meta = _sm19_load_cdf_source(
            source, data_key=data_key, include_frame_coordinates=True)
        metadata.update(source_meta)
        time_values = source_meta.get("_sm19_frame_coordinates")
        coordinate_unit = str(source_meta.get("_sm19_frame_coordinate_units", "") or "").strip()
        coordinate_type = str(source_meta.get("_sm19_frame_coordinate_type", "") or "")
        if time_values is not None and any(tag in coordinate_type.upper() for tag in ("EPOCH", "TT2000")):
            import cdflib
            stamps = np.asarray(cdflib.cdfepoch.to_datetime(np.asarray(time_values)))
            if stamps.ndim != 1 or np.isnat(stamps).any():
                raise ValueError("CDF epoch coordinate contains invalid timestamps")
            time_values = (stamps - stamps[0]) / np.timedelta64(1, "s")
            coordinate_unit = "s"
            metadata["cdf_time_conversion"] = f"{coordinate_type} converted to elapsed seconds from first sample"
        if coordinate_unit:
            metadata["coordinate_time_unit"] = coordinate_unit
        attr_units = source_meta.get("UNITS", source_meta.get("units", ""))
        if not data_units and attr_units:
            data_units = str(attr_units)
        data = np.asarray(data)
        if data.ndim == 1:
            y = np.asarray(data, dtype=np.float64)
        elif data.ndim == 2 and time_values is not None and len(time_values) == data.shape[0]:
            channel = int(channel)
            if not 0 <= channel < data.shape[1]:
                raise ValueError(f"channel must be in [0, {data.shape[1]-1}]")
            y = np.asarray(data[:, channel], dtype=np.float64)
            metadata["selected_channel"] = channel
        else:
            raise ValueError("NASA CDF wave variable must be 1-D, or 2-D [time, channel] with DEPEND_0")
        metadata["source_format"] = "NASA/ISTP CDF"
        metadata["cdf_coordinate_type"] = coordinate_type
    elif suffix in (".fits", ".fit", ".fts") or source_name.endswith((".fits.gz", ".fit.gz", ".fts.gz")):
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise RuntimeError("FITS waveform input requires Astropy: pip install astropy") from exc
        with fits.open(source, memmap=False) as hdul:
            hdu = None
            if data_key is not None:
                try:
                    hdu = hdul[data_key]
                except (KeyError, IndexError, TypeError) as exc:
                    table_hdu = next((item for item in hdul
                                      if getattr(getattr(item, "data", None), "dtype", None) is not None
                                      and getattr(item.data.dtype, "names", None)
                                      and data_key in item.data.dtype.names), None)
                    if table_hdu is None:
                        raise ValueError(f"FITS data_key {data_key!r} is neither an HDU name/index nor a table column") from exc
                    hdu = table_hdu
            else:
                hdu = next((item for item in hdul if getattr(item, "data", None) is not None), None)
            if hdu is None or hdu.data is None:
                raise ValueError("FITS file has no data in the selected HDU")
            header = hdu.header
            if getattr(hdu.data, "dtype", None) is not None and hdu.data.dtype.names:
                names = list(hdu.data.dtype.names)
                time_names = ("TIME", "TIME_S", "TIMESEC", "SECONDS", "T")
                tname = next((n for n in names if n.upper() in time_names), None)
                signal_names = [n for n in names if n != tname
                                and np.asarray(hdu.data[n]).dtype.kind in "iuf"]
                if isinstance(data_key, str) and data_key in names:
                    signal_name = data_key
                elif len(signal_names) == 1:
                    signal_name = signal_names[0]
                else:
                    raise ValueError(f"Choose a FITS table signal column with data_key; numeric columns: {signal_names}")
                y = np.asarray(hdu.data[signal_name], dtype=np.float64).squeeze()
                if tname is not None:
                    time_values = np.asarray(hdu.data[tname], dtype=np.float64).squeeze()
                    time_unit = str(getattr(hdu.columns[tname], "unit", None) or header.get("TUNIT1", "s"))
                    metadata["time_coordinate_name"] = tname
                data_units = data_units or str(getattr(hdu.columns[signal_name], "unit", None) or header.get("BUNIT", ""))
                metadata["data_key"] = signal_name
            else:
                data = np.asarray(hdu.data)
                if data.ndim != 1:
                    raise ValueError("FITS image waveform must be 1-D; use a FITS table with TIME and signal columns for tabular data")
                y = np.asarray(data, dtype=np.float64)
                data_units = data_units or str(header.get("BUNIT", ""))
                if all(k in header for k in ("CDELT1", "CRVAL1")):
                    ctype = str(header.get("CTYPE1", "")).upper()
                    if any(tag in ctype for tag in ("FREQ", "WAVE", "ENER", "VELO")):
                        raise ValueError(f"FITS axis {ctype!r} is not a time axis; convert frequency-domain data explicitly before time-series FFT")
                    n = len(y)
                    pixel = np.arange(n, dtype=np.float64) + 1.0
                    time_values = float(header["CRVAL1"]) + (pixel - float(header.get("CRPIX1", 1.0))) * float(header["CDELT1"])
                    time_unit = str(header.get("CUNIT1", time_unit) or time_unit)
                    metadata["fits_axis_coordinate"] = {"ctype": header.get("CTYPE1", ""), "unit": time_unit,
                                                          "crval": float(header["CRVAL1"]), "crpix": float(header.get("CRPIX1", 1.0)),
                                                          "cdelt": float(header["CDELT1"])}
            metadata.update({"source_format": "FITS", "fits_hdu": str(getattr(hdu, "name", "PRIMARY")),
                             "fits_header_bunit": str(header.get("BUNIT", ""))})
    else:
        raise ValueError("Wave analysis supports PCM WAV, NPY/NPZ, CSV/TSV/TXT/DAT, FITS, NetCDF, NASA CDF, and HDF5")

    metadata = {key: value for key, value in metadata.items() if not key.startswith("_sm19_")}
    if np.iscomplexobj(y):
        raise ValueError("Wave spectrum currently requires real-valued samples; complex wave data needs a two-sided FFT mode")
    if y.ndim != 1 or len(y) < 8:
        raise ValueError("Wave analysis needs at least 8 scalar samples")
    if len(y) > int(max_samples):
        raise ValueError(f"Signal has {len(y):,} samples, above max_samples={int(max_samples):,}")
    if not np.all(np.isfinite(y)):
        raise ValueError("Signal contains NaN or infinite values; clean missing samples before FFT")
    if time_values is not None:
        if len(time_values) != len(y) or not np.all(np.isfinite(time_values)):
            raise ValueError("Time column needs one finite coordinate per signal sample")
        dt = np.diff(time_values)
        if np.any(dt <= 0):
            raise ValueError("Time coordinates must be strictly increasing")
        dt0 = float(np.median(dt))
        jitter = float(np.max(np.abs(dt - dt0)) / dt0)
        if jitter > 1e-3:
            raise ValueError(f"Time samples are not uniform (relative interval deviation {jitter:.3g}); resample explicitly before FFT")
        effective_time_unit = metadata.get("coordinate_time_unit") or time_unit or "s"
        unit = str(effective_time_unit).strip().casefold()
        units_to_s = {"s": 1., "sec": 1., "second": 1., "seconds": 1.,
                      "ms": 1e-3, "millisecond": 1e-3, "milliseconds": 1e-3,
                      "msec": 1e-3, "us": 1e-6, "µs": 1e-6, "usec": 1e-6,
                      "microsecond": 1e-6, "microseconds": 1e-6,
                      "ns": 1e-9, "nsec": 1e-9, "min": 60., "minute": 60., "minutes": 60.,
                      "h": 3600., "hour": 3600., "hours": 3600., "d": 86400.,
                      "day": 86400., "days": 86400.}
        scale = float(time_scale_to_s) if time_scale_to_s is not None else units_to_s.get(unit)
        if scale is None or not np.isfinite(scale) or scale <= 0:
            raise ValueError("Provide time_scale_to_s for an unrecognized time unit")
        measured_rate = 1.0 / (dt0 * scale)
        metadata.setdefault("sample_rate_source", "measured time coordinate")
        metadata.update({"time_column_used": int(time_column), "time_column_unit": str(effective_time_unit),
                         "max_relative_sampling_jitter": jitter})
    else:
        explicit_rate = (1.0 / float(sample_interval_s) if sample_interval_s is not None
                         else (float(sample_rate_hz) if sample_rate_hz is not None else None))
        if sample_interval_s is not None and (not np.isfinite(float(sample_interval_s)) or float(sample_interval_s) <= 0):
            raise ValueError("sample_interval_s must be positive and finite")
        if measured_rate is None:
            if explicit_rate is None or not np.isfinite(explicit_rate) or explicit_rate <= 0:
                raise ValueError("A 1-D signal needs sample_rate_hz or sample_interval_s; SM19 will not guess its time scale")
            measured_rate = explicit_rate
            metadata["sample_rate_source"] = "user-supplied"
        elif explicit_rate is not None and not np.isclose(explicit_rate, measured_rate, rtol=1e-6):
            raise ValueError(f"Provided sample rate {explicit_rate:g} Hz conflicts with WAV header {measured_rate:g} Hz")

    window = str(window).lower()
    if window in ("hann", "hanning"):
        win, window_name = np.hanning(len(y)), "symmetric Hann"
    elif window == "hamming":
        win, window_name = np.hamming(len(y)), "symmetric Hamming"
    elif window in ("none", "rectangular"):
        win, window_name = np.ones(len(y)), "rectangular (none)"
    else:
        raise ValueError("window must be hann, hamming, or none")
    signal = y - float(np.mean(y)) if remove_mean else y.copy()
    transform = np.fft.rfft(signal * win)
    freq = np.fft.rfftfreq(len(y), d=1.0 / measured_rate)
    amp = np.abs(transform) / float(np.sum(win))
    psd = np.abs(transform) ** 2 / (measured_rate * float(np.sum(win ** 2)))
    if len(y) % 2 == 0:
        amp[1:-1] *= 2.; psd[1:-1] *= 2.
    else:
        amp[1:] *= 2.; psd[1:] *= 2.
    non_dc = freq > 0
    peak = int(np.flatnonzero(non_dc)[np.argmax(amp[non_dc])])
    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / f"{source.stem}_spectrum.png"
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")
    report_file = Path(report_path) if report_path else out.with_suffix(".json")
    csv_file = Path(spectrum_path) if spectrum_path else out.with_name(out.stem + "_bins.csv")
    out.parent.mkdir(parents=True, exist_ok=True); report_file.parent.mkdir(parents=True, exist_ok=True)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    unit_tag = data_units or "value"
    np.savetxt(csv_file, np.column_stack((freq, amp, psd)), delimiter=",",
               header=f"frequency_Hz,amplitude_{unit_tag},PSD_{unit_tag}^2_per_Hz", comments="")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 6.75), dpi=100, facecolor="#080b12")
    canvas = FigureCanvasAgg(fig); ax = fig.add_subplot(111); ax.set_facecolor("#080b12")
    ax.tick_params(colors="white"); ax.plot(freq[1:], amp[1:], color="#ffbd69", linewidth=1.)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", alpha=.2, color="#8aa0b8")
    ax.set_xlabel("Frequency (Hz)", color="white")
    ax.set_ylabel(f"One-sided amplitude ({data_units or 'signal units'})", color="white")
    ax.set_title(f"{source.name} | peak {freq[peak]:.6g} Hz", color="white")
    fig.tight_layout(); canvas.print_png(str(out))
    if show:
        try:
            from PIL import Image
            Image.open(out).show()
        except Exception:
            pass
    report = {
        "status": "success", "mode": "scientific_wave_spectrum",
        "input_path": str(source.resolve()), "output_path": str(out.resolve()),
        "spectrum_csv_path": str(csv_file.resolve()), "report_path": str(report_file.resolve()),
        "sample_count": int(len(y)), "sample_rate_hz": float(measured_rate),
        "duration_seconds": float(len(y) / measured_rate), "nyquist_hz": float(measured_rate / 2.),
        "frequency_resolution_hz": float(measured_rate / len(y)),
        "signal_units": data_units or "unspecified signal units",
        "psd_units": f"({data_units or 'unspecified signal units'})^2/Hz",
        "window": window_name, "mean_removed": bool(remove_mean),
        "peak_frequency_hz": float(freq[peak]), "peak_amplitude": float(amp[peak]),
        "peak_psd": float(psd[peak]), "rms_after_mean_removal": float(np.sqrt(np.mean(signal ** 2))),
        "metadata": metadata,
        "equations": {
            "frequency_bins": "f_k = k * f_s / N",
            "one_sided_amplitude": "A_k = |rFFT(x*w)_k| / sum(w), doubled except DC and Nyquist",
            "one_sided_PSD": "P_k = |rFFT(x*w)_k|^2 / (f_s * sum(w^2)), doubled except DC and Nyquist"
        },
        "assumptions": ["Uniform sampling; time-column cadence is checked when present.",
                        "Signal calibration is not inferred; units come from the user or PCM counts.",
                        "FFT describes this finite record and does not identify its physical source."]
    }
    report_file.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def render_scientific_data_video(input_path, output_path=None, report_path=None,
                                data_key=None, frame_axis=0, frame_index_start=0,
                                frame_index_stop=None, frame_step=1, max_frames=180,
                                fps=12, width=1280, height=720, axis=0,
                                projection="max", slice_index=None,
                                slice_indices=None, data_kind="auto", channel=0,
                                x_column=0, y_column=1, units="", x_label=None,
                                y_label=None, title=None, cmap="magma",
                                stretch="linear", frame_interval=1.0,
                                time_unit="frame"):
    """Animate measured/user-provided time sequences without inventing data.

    Numeric arrays animate along frame_axis. CSV/TSV two-column series and PCM
    WAV files instead show their measured trace with a moving time cursor.
    Spatial projections use one fixed color scale for the complete clip.
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Scientific data video requires matplotlib: pip install matplotlib")
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("MP4 data video requires imageio and imageio-ffmpeg: pip install imageio imageio-ffmpeg") from exc
    if not 1 <= int(fps) <= 60 or int(width) < 320 or int(height) < 240:
        raise ValueError("fps must be 1..60 and video dimensions at least 320x240")
    if int(max_frames) < 2 or int(frame_step) < 1:
        raise ValueError("max_frames must be >=2 and frame_step must be >=1")
    if not np.isfinite(float(frame_interval)) or float(frame_interval) <= 0:
        raise ValueError("frame_interval must be a positive finite value")
    source = Path(input_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Scientific data file not found: {source}")
    suffix = source.suffix.lower()
    lower_name = source.name.lower()
    metadata = {}
    frame_coordinate_values = None
    frame_coordinate_name = None
    frame_coordinate_units = ""
    plot_wcs = None
    frame_wcs = None
    wcs_celestial_numpy_axes = None
    is_wav = suffix == ".wav"
    is_two_column_series = False
    series_x = series_y = None

    # Read numerical content without routing through AI or substituting a model.
    if suffix == ".npy":
        data = np.load(source, allow_pickle=False, mmap_mode="r")
    elif suffix == ".npz":
        with np.load(source, allow_pickle=False) as archive:
            keys = list(archive.files)
            key = data_key or (keys[0] if len(keys) == 1 else None)
            if key is None or key not in archive:
                raise ValueError(f"Choose data_key from NPZ arrays: {keys}")
            data = np.asarray(archive[key])
            metadata["data_key"] = key
    elif suffix in (".csv", ".tsv", ".txt", ".dat"):
        delimiter = "\t" if suffix == ".tsv" else ("," if suffix == ".csv" else None)
        try:
            data = np.loadtxt(source, delimiter=delimiter, comments="#", ndmin=1)
        except ValueError:
            data = np.genfromtxt(source, delimiter=delimiter, comments="#", skip_header=1)
    elif suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            key = data_key or next((k for k in ("data", "values", "array", "image", "cube") if k in payload), None)
            if key is None:
                raise ValueError("JSON needs a numeric data/values/array field or data_key")
            data = np.asarray(payload[key])
            metadata = {str(k): v for k, v in payload.items() if k != key and isinstance(v, (str, int, float, bool, list))}
            metadata["data_key"] = key
        else:
            data = np.asarray(payload)
    elif suffix in (".nc", ".nc4", ".netcdf"):
        data, metadata = _sm19_load_netcdf_source(source, data_key=data_key, include_frame_coordinates=True)
    elif suffix == ".cdf":
        data, metadata = _sm19_load_cdf_source(source, data_key=data_key, include_frame_coordinates=True)
    elif lower_name.endswith((".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz")):
        try:
            from astropy.io import fits
        except ImportError as exc:
            raise RuntimeError("FITS video requires astropy: pip install astropy") from exc
        with fits.open(source, memmap=True) as hdus:
            candidates = [(i, h) for i, h in enumerate(hdus) if getattr(h, "data", None) is not None]
            if not candidates:
                raise ValueError("FITS file contains no image/table data")
            match = next(((i, h) for i, h in candidates
                          if data_key is None or h.name == str(data_key) or str(i) == str(data_key)), None)
            if match is None:
                raise ValueError(f"FITS data_key {data_key!r} did not match an HDU name/index")
            hdu_index, hdu = match
            if getattr(hdu.data, "dtype", None) is not None and hdu.data.dtype.names:
                data = np.column_stack([np.asarray(hdu.data[n]) for n in hdu.data.dtype.names])
                metadata["fits_columns"] = list(hdu.data.dtype.names)
            else:
                data = np.asarray(hdu.data)
            metadata.update({str(k): v for k, v in hdu.header.items() if isinstance(v, (str, int, float, bool))})
            metadata["fits_hdu"] = hdu.name
            metadata["fits_hdu_index"] = hdu_index
            try:
                from astropy.wcs import WCS
                candidate_wcs = WCS(hdu.header)
                frame_wcs = candidate_wcs
                if candidate_wcs.has_celestial:
                    plot_wcs = candidate_wcs.celestial
                    metadata["wcs_axes"] = list(plot_wcs.wcs.ctype)
                    physical_types = candidate_wcs.world_axis_physical_types or []
                    correlation = np.asarray(candidate_wcs.axis_correlation_matrix, dtype=bool)
                    celestial_world = [i for i, item in enumerate(physical_types)
                                       if item and str(item).startswith("pos.")]
                    pixel_axes = set(np.flatnonzero(np.any(correlation[celestial_world], axis=0)).tolist()) if celestial_world else set()
                    if len(pixel_axes) == 2 and len(pixel_axes) <= hdu.data.ndim:
                        wcs_celestial_numpy_axes = {hdu.data.ndim - 1 - i for i in pixel_axes}
            except Exception as wcs_error:
                metadata["wcs_display_note"] = f"FITS metadata retained; celestial axes unavailable: {wcs_error}"
    elif suffix in (".h5", ".hdf5"):
        data, metadata = _sm19_load_netcdf_source(
            source, data_key=data_key, include_frame_coordinates=True)
    elif is_wav:
        import wave
        with wave.open(str(source), "rb") as wav:
            channels = int(wav.getnchannels())
            sample_width = int(wav.getsampwidth())
            sample_rate = int(wav.getframerate())
            count = int(wav.getnframes())
            if wav.getcomptype() != "NONE":
                raise ValueError(f"Compressed WAV encoding {wav.getcomptype()!r} is unsupported")
            raw = wav.readframes(count)
        if sample_width == 1:
            samples = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
        elif sample_width == 2:
            samples = np.frombuffer(raw, dtype="<i2")
        elif sample_width == 3:
            b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
            packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            samples = (packed ^ 0x800000) - 0x800000
        elif sample_width == 4:
            samples = np.frombuffer(raw, dtype="<i4")
        else:
            raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")
        data = samples.reshape(-1, channels)
        channel = int(channel)
        if not 0 <= channel < channels:
            raise ValueError(f"channel must be in [0, {channels-1}]")
        series_y = np.asarray(data[:, channel], dtype=np.float64)
        series_x = np.arange(len(series_y), dtype=np.float64) / sample_rate
        metadata.update({"sample_rate_hz": sample_rate, "channels": channels,
                         "selected_channel": channel, "sample_width_bytes": sample_width,
                         "duration_seconds": count / sample_rate, "units": "PCM sample counts"})
        is_two_column_series = True
    elif color_frame:
        image_artist = axp.imshow(
            np.clip(first_plane, 0, 255).astype(np.uint8) if np.nanmax(first_plane) > 1
            else np.clip(first_plane, 0, 1), origin="lower", aspect="auto")
        axp.set_xlabel(axis_labels[0], color="white"); axp.set_ylabel(axis_labels[1], color="white")
    else:
        raise ValueError("Video inputs support NPY, NPZ, CSV, TSV, TXT, DAT, JSON, FITS, NetCDF, NASA CDF, HDF5, and PCM WAV data")

    data = np.asarray(data)
    original_shape = list(data.shape)
    original_dtype = str(data.dtype)
    if data.size == 0 or data.dtype.kind not in "biufc":
        raise ValueError(f"Input must contain numeric data; got dtype={data.dtype}")
    data_kind = str(data_kind).lower()
    if data_kind not in ("auto", "image", "timeseries"):
        raise ValueError("data_kind must be auto, image, or timeseries")
    if np.iscomplexobj(data):
        data = np.abs(data)
        metadata["complex_display"] = "absolute value"
    if not is_two_column_series:
        if data_kind == "timeseries" or data.ndim == 1 or (
                data_kind == "auto" and suffix in (".csv", ".tsv", ".txt", ".dat")
                and data.ndim == 2 and data.shape[1] == 2):
            if data.ndim == 1:
                series_y = np.asarray(data, dtype=np.float64)
                series_x = np.arange(len(series_y), dtype=np.float64) * float(frame_interval)
            elif data.ndim == 2:
                xc, yc = int(x_column), int(y_column)
                if not (0 <= xc < data.shape[1] and 0 <= yc < data.shape[1]):
                    raise ValueError(f"x_column/y_column must be in [0, {data.shape[1]-1}]")
                series_x = np.asarray(data[:, xc], dtype=np.float64)
                series_y = np.asarray(data[:, yc], dtype=np.float64)
            else:
                raise ValueError("timeseries data must be 1-D values or a 2-D table")
            is_two_column_series = True
    if is_two_column_series:
        if series_x is None or series_y is None or len(series_x) < 2:
            raise ValueError("Time-series video needs at least two finite samples")
        finite = np.isfinite(series_x) & np.isfinite(series_y)
        if finite.sum() < 2:
            raise ValueError("Time-series data has fewer than two finite x/y pairs")
        series_x, series_y = series_x[finite], series_y[finite]
        selected = np.unique(np.linspace(0, len(series_x)-1, min(int(max_frames), len(series_x))).astype(int))
        display_min, display_max = float(np.min(series_y)), float(np.max(series_y))
        display_operation = "measured time-series trace with a moving cursor"
        axis_labels = (x_label or ("Time (s)" if is_wav else "X value"),
                       y_label or units or ("PCM sample counts" if is_wav else "Measured value"))
        wcs_header = None
    else:
        # Optional fixed slices remove non-frame dimensions before animation.
        axes = list(range(data.ndim))
        chosen_slices = slice_indices or {}
        if not isinstance(chosen_slices, dict):
            raise ValueError("slice_indices must map axis numbers to indices")
        normalized_slices = {}
        for key, value in chosen_slices.items():
            original_axis = int(key)
            if original_axis < 0:
                original_axis += data.ndim
            if not 0 <= original_axis < data.ndim:
                raise ValueError(f"slice axis {key} is outside input rank {data.ndim}")
            normalized_slices[original_axis] = int(value)
        for original_axis in sorted(normalized_slices, reverse=True):
            current = axes.index(original_axis)
            idx = normalized_slices[original_axis]
            if not 0 <= idx < data.shape[current]:
                raise ValueError(f"slice index {idx} is outside original axis {original_axis}")
            data = np.take(data, idx, axis=current)
            axes.pop(current)
        if data.ndim < 2:
            raise ValueError("For array video, provide a frame axis and at least one value axis; use data_kind='timeseries' for a 1-D trace")
        fa = int(frame_axis) % data.ndim
        sequence_original_axis = axes.pop(fa)
        sequence = np.moveaxis(data, fa, 0)
        n_total = sequence.shape[0]
        candidate_coordinates = metadata.get("_sm19_frame_coordinates")
        if sequence_original_axis == 0 and candidate_coordinates is not None:
            candidate_coordinates = np.asarray(candidate_coordinates)
            if candidate_coordinates.ndim == 1 and len(candidate_coordinates) == n_total:
                frame_coordinate_values = candidate_coordinates
                frame_coordinate_name = metadata.get("_sm19_frame_coordinate_name")
                frame_coordinate_units = str(metadata.get("_sm19_frame_coordinate_units") or "")
                coordinate_type = str(metadata.get("_sm19_frame_coordinate_type", "") or "")
                if "EPOCH" in coordinate_type.upper() or "TT2000" in coordinate_type.upper():
                    import cdflib
                    stamps = np.asarray(cdflib.cdfepoch.to_datetime(candidate_coordinates))
                    if stamps.ndim != 1 or np.isnat(stamps).any():
                        raise ValueError("CDF frame coordinate contains invalid timestamps")
                    frame_coordinate_values = stamps
                    frame_coordinate_units = "UTC"
                    metadata["frame_coordinate_conversion"] = f"{coordinate_type} converted to UTC timestamps"
        # FITS cubes commonly encode time or wavelength on a WCS axis instead
        # of storing a separate coordinate array. Derive it only when the WCS
        # unambiguously maps this NumPy frame axis to one world axis.
        if frame_coordinate_values is None and frame_wcs is not None:
            original_ndim = len(original_shape)
            pixel_axis = original_ndim - 1 - sequence_original_axis
            if 0 <= pixel_axis < int(getattr(frame_wcs, "pixel_n_dim", 0)):
                try:
                    correlation = np.asarray(frame_wcs.axis_correlation_matrix, dtype=bool)
                    correlated_world_axes = np.flatnonzero(correlation[:, pixel_axis])
                    if len(correlated_world_axes) == 1:
                        world_axis = int(correlated_world_axes[0])
                        pix = np.empty((n_total, frame_wcs.pixel_n_dim), dtype=np.float64)
                        pix[:] = 0.0
                        for paxis in range(frame_wcs.pixel_n_dim):
                            numpy_axis = original_ndim - 1 - paxis
                            pix[:, paxis] = ((np.arange(n_total, dtype=np.float64) if paxis == pixel_axis
                                              else (original_shape[numpy_axis] - 1) / 2.0)
                                             if 0 <= numpy_axis < original_ndim else 0.0)
                        world = np.asarray(frame_wcs.all_pix2world(pix, 0), dtype=np.float64)
                        values = world[:, world_axis]
                        if np.all(np.isfinite(values)):
                            frame_coordinate_values = values
                            physical_types = frame_wcs.world_axis_physical_types or []
                            ctype = list(frame_wcs.wcs.ctype)
                            frame_coordinate_name = (physical_types[world_axis] if world_axis < len(physical_types)
                                                     and physical_types[world_axis] else
                                                     ctype[world_axis] if world_axis < len(ctype) else "FITS WCS")
                            world_units = list(frame_wcs.world_axis_units or [])
                            frame_coordinate_units = world_units[world_axis] if world_axis < len(world_units) else ""
                            metadata["frame_coordinate_source"] = "FITS WCS"
                except Exception as coordinate_error:
                    metadata["wcs_frame_coordinate_note"] = f"FITS frame coordinate unavailable: {coordinate_error}"
        start = int(frame_index_start)
        stop = n_total if frame_index_stop is None else int(frame_index_stop)
        if not 0 <= start < n_total or not start < stop <= n_total:
            raise ValueError(f"frame range must satisfy 0 <= start < stop <= {n_total}")
        candidates = np.arange(start, stop, int(frame_step), dtype=int)
        if candidates.size < 2:
            raise ValueError("Selected frame range contains fewer than two frames")
        selected = candidates[np.unique(np.linspace(0, len(candidates)-1, min(int(max_frames), len(candidates))).astype(int))]
        proj = str(projection).lower()
        if proj not in ("max", "mean", "sum", "slice"):
            raise ValueError("projection must be max, mean, sum, or slice")
        def make_plane(frame):
            frame = np.asarray(frame)
            remaining_axes = list(axes)
            color_frame = bool(data_kind == "image" and frame.ndim == 3 and frame.shape[-1] in (3, 4))
            if frame.ndim == 3 and not color_frame:
                project_axis = int(axis) % frame.ndim
                if proj == "slice":
                    sidx = int(slice_index if slice_index is not None else frame.shape[project_axis] // 2)
                    if not 0 <= sidx < frame.shape[project_axis]:
                        raise ValueError(f"slice_index must be in [0,{frame.shape[project_axis]-1}]")
                    frame = np.take(frame, sidx, axis=project_axis)
                elif proj == "max":
                    frame = np.nanmax(frame, axis=project_axis)
                elif proj == "mean":
                    frame = np.nanmean(frame, axis=project_axis)
                else:
                    frame = np.nansum(frame, axis=project_axis)
                remaining_axes.pop(project_axis)
            elif frame.ndim > 3 and not color_frame:
                raise ValueError("Each selected frame must be a line, plane, volume, or RGB(A); add slice_indices for extra dimensions")
            if frame.ndim not in (1, 2, 3):
                raise ValueError(f"Selected frame has unsupported shape {frame.shape}")
            return np.asarray(frame), remaining_axes, color_frame
        first_plane, remaining_axes, color_frame = make_plane(sequence[int(selected[0])])
        display_min, display_max, positive_min = float("inf"), float("-inf"), float("inf")
        for frame_i in selected:
            plane, _, is_color = make_plane(sequence[int(frame_i)])
            if is_color:
                finite_vals = np.asarray(plane)[np.isfinite(plane)]
                if finite_vals.size:
                    display_min = min(display_min, float(np.min(finite_vals)))
                    display_max = max(display_max, float(np.max(finite_vals)))
                continue
            finite_vals = np.asarray(plane)[np.isfinite(plane)]
            if finite_vals.size:
                display_min = min(display_min, float(np.min(finite_vals)))
                display_max = max(display_max, float(np.max(finite_vals)))
                positives = finite_vals[finite_vals > 0]
                if positives.size:
                    positive_min = min(positive_min, float(np.min(positives)))
        if not np.isfinite(display_min) or not np.isfinite(display_max):
            raise ValueError("Selected frames contain no finite numeric values")
        display_operation = (f"sequence on original axis {sequence_original_axis}; "
                             f"{proj} projection on volume axis {int(axis)}" if len(remaining_axes) < len(axes)
                             else f"sequence on original axis {sequence_original_axis}")
        wcs_axes_allowed = bool(plot_wcs is not None and first_plane.ndim == 2
                                and wcs_celestial_numpy_axes is not None
                                and set(remaining_axes) == set(wcs_celestial_numpy_axes))
        if wcs_axes_allowed:
            metadata["display_coordinate_system"] = "FITS celestial WCS"
        axis_labels = (x_label or ("Right Ascension" if wcs_axes_allowed else "Pixel / column index"),
                       y_label or ("Declination" if wcs_axes_allowed else "Pixel / row index"))

    # Build a single stable figure and update its artist for every frame.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    dpi = 100
    fig = Figure(figsize=(int(width)/dpi, int(height)/dpi), dpi=dpi, facecolor="#080b12")
    canvas = FigureCanvasAgg(fig)
    axp = fig.add_subplot(111, projection=plot_wcs if (not is_two_column_series and wcs_axes_allowed) else None)
    axp.set_facecolor("#080b12")
    axp.tick_params(colors="#e5e9f0")
    if is_two_column_series:
        axp.plot(series_x, series_y, color="#72c8ff", linewidth=0.9)
        cursor = axp.axvline(series_x[int(selected[0])], color="#ffb25c", linewidth=1.2)
        axp.set_xlim(float(np.min(series_x)), float(np.max(series_x)))
        ylo, yhi = display_min, display_max
        margin = max((yhi-ylo)*0.05, abs(yhi)*0.01, 1.0)
        axp.set_ylim(ylo-margin, yhi+margin)
        axp.set_xlabel(axis_labels[0], color="white"); axp.set_ylabel(axis_labels[1], color="white")
    elif first_plane.ndim == 1:
        values = np.asarray(first_plane, dtype=np.float64)
        sample_x = np.arange(len(values))
        trace, = axp.plot(sample_x, values, color="#72c8ff", linewidth=1.0)
        axp.set_xlim(0, max(1, len(values)-1))
        margin = max((display_max-display_min)*0.05, abs(display_max)*0.01, 1.0)
        axp.set_ylim(display_min-margin, display_max+margin)
        axp.set_xlabel(x_label or "Sample index", color="white"); axp.set_ylabel(y_label or units or "Measured value", color="white")
    elif color_frame:
        image_artist = axp.imshow(
            np.clip(first_plane, 0, 255).astype(np.uint8) if np.nanmax(first_plane) > 1
            else np.clip(first_plane, 0, 1), origin="lower", aspect="auto")
        axp.set_xlabel(axis_labels[0], color="white"); axp.set_ylabel(axis_labels[1], color="white")
    else:
        from matplotlib.colors import LogNorm as _LogNorm
        shown = np.ma.masked_invalid(first_plane)
        if stretch in ("log", "log10"):
            if display_max <= 0 or not np.isfinite(positive_min):
                raise ValueError("Log stretch requires positive frame values")
            norm = _LogNorm(vmin=max(positive_min, display_max*1e-12), vmax=display_max)
            cmap_obj = cmap
            shown = np.ma.masked_less_equal(shown, 0)
        elif stretch == "linear":
            norm = Normalize(vmin=display_min, vmax=display_max if display_max > display_min else display_min+1.0)
            cmap_obj = cmap
        else:
            raise ValueError("stretch must be linear or log")
        image_artist = axp.imshow(shown, origin="lower", aspect="auto", cmap=cmap_obj, norm=norm)
        colorbar = fig.colorbar(image_artist, ax=axp, label=units or metadata.get("units") or metadata.get("UNITS") or metadata.get("BUNIT") or "Input value")
        colorbar.ax.yaxis.set_tick_params(color="#e5e9f0")
        plt.setp(colorbar.ax.get_yticklabels(), color="#e5e9f0")
        colorbar.set_label(units or metadata.get("units") or metadata.get("UNITS") or metadata.get("BUNIT") or "Input value", color="white")
        axp.set_xlabel(axis_labels[0], color="white"); axp.set_ylabel(axis_labels[1], color="white")
    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / f"{source.stem}_sm19_video.mp4"
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    if report_path is None:
        report_path = str(out.with_suffix(".json"))
    report_path = Path(report_path)
    writer = imageio.get_writer(str(out), format="ffmpeg", mode="I", fps=int(fps),
                                codec="libx264", quality=8, pixelformat="yuv420p",
                                macro_block_size=2, ffmpeg_log_level="error")
    try:
        for n, frame_i in enumerate(selected):
            if is_two_column_series:
                cursor.set_xdata([series_x[int(frame_i)], series_x[int(frame_i)]])
                time_label = (f"t={series_x[int(frame_i)]:.6g} s" if is_wav else
                              f"x={series_x[int(frame_i)]:.6g} {time_unit if time_unit != 'frame' else ''}".rstrip())
            elif first_plane.ndim == 1:
                profile = np.asarray(sequence[int(frame_i)], dtype=np.float64)
                trace.set_ydata(profile)
                if frame_coordinate_values is not None:
                    coordinate_value = frame_coordinate_values[int(frame_i)]
                    coordinate_text = (f"{float(coordinate_value):.8g}" if np.issubdtype(np.asarray(coordinate_value).dtype, np.number)
                                       else str(coordinate_value))
                    coordinate_label = frame_coordinate_name or "coordinate"
                    coordinate_suffix = f" {frame_coordinate_units}" if frame_coordinate_units else ""
                    time_label = f"{coordinate_label}={coordinate_text}{coordinate_suffix} | frame {int(frame_i)}"
                else:
                    time_label = f"sequence frame {int(frame_i)}"
            else:
                plane, _, is_color = make_plane(sequence[int(frame_i)])
                if is_color:
                    image_artist.set_data(np.clip(plane, 0, 255).astype(np.uint8) if np.nanmax(plane) > 1 else np.clip(plane, 0, 1))
                else:
                    image_artist.set_data(np.ma.masked_invalid(plane))
                if frame_coordinate_values is not None:
                    coordinate_value = frame_coordinate_values[int(frame_i)]
                    coordinate_text = (f"{float(coordinate_value):.8g}" if np.issubdtype(np.asarray(coordinate_value).dtype, np.number)
                                       else str(coordinate_value))
                    coordinate_label = frame_coordinate_name or "coordinate"
                    coordinate_suffix = f" {frame_coordinate_units}" if frame_coordinate_units else ""
                    time_label = f"{coordinate_label}={coordinate_text}{coordinate_suffix} | frame {int(frame_i)}"
                else:
                    time_label = f"frame {int(frame_i)} (interval {float(frame_interval):.6g} {time_unit})"
            axp.set_title((title or source.name) + "  |  " + time_label, color="white")
            canvas.draw()
            rgba = np.asarray(canvas.buffer_rgba())
            writer.append_data(np.ascontiguousarray(rgba[:, :, :3]))
    finally:
        writer.close()
        fig.clear()
    if not out.is_file() or out.stat().st_size < 1000:
        raise RuntimeError("MP4 encoder did not produce a valid output")
    report = {
        "status": "success", "mode": "render_scientific_data_video",
        "input_path": str(source.resolve()), "output_path": str(out.resolve()),
        "output_bytes": out.stat().st_size, "resolution_px": [int(width), int(height)],
        "fps": int(fps), "frame_count": int(len(selected)),
        "duration_seconds": float(len(selected)/int(fps)),
        "input_shape": original_shape, "input_dtype": original_dtype,
        "selected_frame_indices": [int(v) for v in selected],
        "display_operation": display_operation,
        "display_min": display_min, "display_max": display_max,
        "stretch": stretch, "units": units or metadata.get("units") or metadata.get("UNITS") or metadata.get("BUNIT"),
        "coordinate_system": metadata.get("display_coordinate_system", "input axis / pixel coordinates"),
        "metadata": {key: value for key, value in metadata.items() if not str(key).startswith("_sm19_")},
        "frame_semantics": ("WAV uses exact sample times." if is_wav else
                            f"Uses {metadata.get('frame_coordinate_source', 'stored coordinate')} {frame_coordinate_name!r} with units {frame_coordinate_units!r}."
                            if frame_coordinate_values is not None else
                            "Array frames follow the selected axis; frame_interval is a display interval supplied by the user and is not inferred physical time."),
        "frame_interval": float(frame_interval), "time_unit": "s" if is_wav else str(time_unit),
        "frame_coordinate": ({"name": frame_coordinate_name, "units": frame_coordinate_units,
                              "source": metadata.get("frame_coordinate_source", "stored coordinate"),
                              "first": str(frame_coordinate_values[0]), "last": str(frame_coordinate_values[-1])}
                             if frame_coordinate_values is not None else None),
        "scientific_note": "Frames come from the supplied measurements. Any axis sweep, projection, absolute value for complex data, or display stretch is named above; this renderer does not infer unprovided physical evolution.",
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    return report


def render_local_supernova_video(output_path=None, report_path=None, preview_path=None,
                                 renderer_path=None, width=1920, height=1080, fps=12,
                                 duration_seconds=5, particles=14000, seed=42):
    """Run SM19's local procedural supernova renderer without source footage."""
    import importlib.util
    candidates = []
    if renderer_path:
        candidates.append(Path(renderer_path).expanduser())
    candidates.extend([
        Path(__file__).resolve().parent / "SM19_Supernova_Renderer.py",
        Path.home() / "Downloads" / "SM19_Supernova_Renderer.py",
    ])
    source = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
    if source is None:
        raise FileNotFoundError(
            "Local supernova renderer not found. Keep SM19_Supernova_Renderer.py beside "
            "the main SM19 file or in your Downloads folder, or pass renderer_path."
        )
    spec = importlib.util.spec_from_file_location("sm19_local_supernova_renderer", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local supernova renderer: {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    out = Path(output_path) if output_path else Path(SM19Config().output_dir) / "sm19_supernova_local_1080p.mp4"
    result = module.render_supernova_video(
        output_path=str(out), report_path=report_path, preview_path=preview_path,
        width=int(width), height=int(height), fps=int(fps),
        duration_seconds=int(duration_seconds), particles=int(particles), seed=int(seed),
    )
    if not isinstance(result, dict) or result.get("status") != "success":
        return result
    scenario = result.get("scenario_parameters", {})
    progenitor_mass = float(scenario.get("representative_progenitor_mass_solar_masses", 17.0))
    try:
        stellar_engine, stellar_source = _sm19_optional_engine_instance(8)
        progenitor = stellar_engine.analyze_star(stellar_engine.create_star(progenitor_mass))
        result["sm_engine_results"] = {
            "SM8": {
                "status": "initial_mass_model_only",
                "source": stellar_source,
                "input_mass_solar": progenitor_mass,
                "results": progenitor,
                "rendered_progenitor_stage": "red supergiant",
                "SM8_reported_phase": str(progenitor.get("phase", "unknown")),
                "phase_agrees_with_rendered_pre_explosion_stage": (
                    str(progenitor.get("phase", "")).lower() in ("red-giant", "red-supergiant")),
                "scope": "SM8 supplies an independent simplified model from the initial mass. Its current output is not a red-supergiant structure and does not drive the explosion frames; the video uses its stated representative scenario assumptions.",
            }
        }
    except Exception as exc:
        result["sm_engine_results"] = {
            "SM8": {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}}
    final_report_path = Path(result.get("report_path") or report_path or out.with_suffix(".json"))
    final_report_path.parent.mkdir(parents=True, exist_ok=True)
    result["report_path"] = str(final_report_path.resolve())
    final_report_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result

def _execute_request_impl(request, bounds=None, resolution=128, config=None, **kwargs):
    """Run a scientific calculation by mode or a natural-language prompt via AI.

    Examples:
      execute_request('blackbody_spectrum', temperature_K=5778)
      execute_request({'mode':'gravity_field','resolution':100})
      execute_request('Please render a rotating star at 6000 K', ai=True)
      execute_request('Create an artistic concept image of a neutron star', ai=True, generate_image=True)
    """
    config = config or SM19Config()
    # Normalise a dict request's mode once ("black hole" / "Black-Hole" -> "black_hole"); the early branches below
    # compared the raw text, so only the string form of such requests worked.
    if isinstance(request, dict) and isinstance(request.get("mode"), str):
        request = {**request, "mode": _normalize_request_mode(request["mode"])}
    natural_prompt = None
    if isinstance(request, str):
        natural_prompt = request.strip()
    elif isinstance(request, dict) and not request.get("mode"):
        candidate = request.get("request") or request.get("prompt")
        if isinstance(candidate, str): natural_prompt = candidate.strip()
    if natural_prompt:
        local_intent = _local_route_natural_language(natural_prompt)
        if local_intent:
            options = dict(kwargs)
            if isinstance(request, dict):
                options.update({k: v for k, v in request.items()
                                if k not in ("request", "prompt", "parameters", "mode")})
                if isinstance(request.get("parameters"), dict):
                    options.update(request["parameters"])
            routed = {**local_intent, **options}
            result = _execute_request_impl(routed, bounds=bounds, resolution=resolution,
                                           config=config)
            if isinstance(result, dict):
                result.setdefault("request", natural_prompt)
                result["routing"] = {"kind": "local_natural_language", "mode": local_intent["mode"],
                                      "ai_required": False}
            return result
    # Real observational image input: explicit source only; never invent an observation.
    if isinstance(request, dict) and str(request.get("mode", "")).lower() in ("observation_image", "render_observation", "real_image", "observed_image"):
        p = dict(request); p.update(kwargs)
        return render_observation_image(image_path=p.get("image_path", p.get("path")),
            image_url=p.get("image_url", p.get("url")), output_path=p.get("output_path"),
            show=p.get("show", True), title=p.get("title"), timeout=p.get("timeout", 30))
    if isinstance(request, str) and request.strip().lower().replace("-", "_").replace(" ", "_") in ("observation_image", "render_observation", "real_image", "observed_image"):
        return render_observation_image(image_path=kwargs.get("image_path", kwargs.get("path")),
            image_url=kwargs.get("image_url", kwargs.get("url")), output_path=kwargs.get("output_path"),
            show=kwargs.get("show", True), title=kwargs.get("title"), timeout=kwargs.get("timeout", 30))
    # Direct, deterministic SM19 render mode; no AI endpoint is required.
    if isinstance(request, str) and request.strip().lower().replace("-", "_").replace(" ", "_") in ("autonomous_image", "physics_image", "generate_physics_image"):
        return autonomous_physics_image(kwargs.get("prompt", "star"), kwargs.get("output_path"), kwargs.get("size", 768), kwargs.get("temperature_K"), kwargs.get("mass_solar", 1.0), kwargs.get("radius_solar", 1.0), kwargs.get("seed", config.random_seed), kwargs.get("show", True))
    if isinstance(request, dict) and str(request.get("mode", "")).lower() in ("autonomous_image", "physics_image", "generate_physics_image"):
        return autonomous_physics_image(request.get("prompt", request.get("description", "star")), request.get("output_path", kwargs.get("output_path")), request.get("size", kwargs.get("size", 768)), request.get("temperature_K", kwargs.get("temperature_K")), request.get("mass_solar", kwargs.get("mass_solar", 1.0)), request.get("radius_solar", kwargs.get("radius_solar", 1.0)), request.get("seed", config.random_seed), request.get("show", kwargs.get("show", True)))
    # Local equation-driven Schwarzschild render: no upload and no NASA/network
    # dependency. NASA is recorded as scientific context, never as the frame source.
    if isinstance(request, str) and request.strip().lower().replace("-", "_").replace(" ", "_") in ("black_hole", "black_hole_image", "black_hole_simulation", "blackhole_image"):
        size = int(kwargs.get("size", 1920))
        width = int(kwargs.get("width", size))
        height = int(kwargs.get("height", max(180, round(width * 9 / 16))))
        return render_schwarzschild_black_hole_image(
            output_path=kwargs.get("output_path"), mass_solar=kwargs.get("mass_solar", 1.0e8),
            distance_mpc=kwargs.get("distance_mpc", 16.8), width=width, height=height,
            raytrace_width=kwargs.get("raytrace_width", min(640, max(160, size))),
            steps=kwargs.get("steps", 300), inclination_deg=kwargs.get("inclination_deg", 87.0),
            eddington_ratio=kwargs.get("eddington_ratio", 0.03),
            radiative_efficiency=kwargs.get("radiative_efficiency", 0.1),
            outer_radius_rg=kwargs.get("outer_radius_rg", 25.0),
            seed=kwargs.get("seed", config.random_seed), show=kwargs.get("show", False), config=config)
    if isinstance(request, dict) and str(request.get("mode", "")).lower().replace("-", "_") in ("black_hole", "black_hole_image", "black_hole_simulation", "blackhole_image"):
        params = {**request, **kwargs}
        size = int(params.get("size", 1920))
        width = int(params.get("width", size))
        height = int(params.get("height", max(180, round(width * 9 / 16))))
        return render_schwarzschild_black_hole_image(
            output_path=params.get("output_path"), mass_solar=params.get("mass_solar", 1.0e8),
            distance_mpc=params.get("distance_mpc", 16.8), width=width, height=height,
            raytrace_width=params.get("raytrace_width", min(640, max(160, size))),
            steps=params.get("steps", 300), inclination_deg=params.get("inclination_deg", 87.0),
            eddington_ratio=params.get("eddington_ratio", 0.03),
            radiative_efficiency=params.get("radiative_efficiency", 0.1),
            outer_radius_rg=params.get("outer_radius_rg", 25.0),
            seed=params.get("seed", config.random_seed), show=params.get("show", False), config=config)
    if isinstance(request, dict) and str(request.get("mode", "")).lower() in ("nasa_search", "nasa_media_search"):
        return NASADataClient.search_media(request.get("query", "black hole"), request.get("media_type", "image"), request.get("page", 1), request.get("timeout", 30))
    if isinstance(request, dict) and str(request.get("mode", "")).lower() in ("nasa_apod", "apod"):
        return NASADataClient.apod(request.get("date"), request.get("timeout", 30))
    if isinstance(request, str) and request.strip().lower().replace("-", "_").replace(" ", "_") in ("nasa_apod", "apod"):
        return NASADataClient.apod(kwargs.get("date"), kwargs.get("timeout", 30))
    if isinstance(request, str) and request.strip().lower().replace("-", "_").replace(" ", "_") in ("gaia_bh1", "gaia_bh1_video", "black_hole_gaia_bh1", "blackhole"):
        return render_gaia_bh1_video(
            config=config, frames=kwargs.get("frames", 96),
            n_particles=kwargs.get("n_particles", 1200),
            output_path=kwargs.get("output_path"), preview=kwargs.get("preview", True)
        )
    if isinstance(request, dict) and str(request.get("mode", "")).lower() in ("gaia_bh1", "gaia_bh1_video", "black_hole_gaia_bh1", "blackhole"):
        return render_gaia_bh1_video(
            config=config, frames=request.get("frames", kwargs.get("frames", 96)),
            n_particles=request.get("n_particles", kwargs.get("n_particles", 1200)),
            output_path=request.get("output_path", kwargs.get("output_path")),
            preview=request.get("preview", kwargs.get("preview", True))
        )
    context = kwargs.pop("context", None) or {}
    ai_flag = bool(kwargs.pop("ai", False))
    generate_image = bool(kwargs.pop("generate_image", False))
    image_size = kwargs.pop("image_size", "1024x1024")
    if isinstance(request, dict):
        params = dict(request); mode = params.pop("mode", params.pop("request", "")); params.update(kwargs); kwargs = params
    else:
        raw_request = str(request).strip()
        mode = raw_request.lower().replace("-", "_").replace(" ", "_")
        # Explicit built-in mode names and equation-like inputs stay local. The AI bridge
        # is opt-in; SM19 must not require a provider for formulas or existing render modes.
        explicit_local_modes = {"sm_engine_status", "sm_engine_describe", "sm_engine_call", "sm_engine_self_test", "render_scientific_data", "render_scientific_data_video", "render_data_video", "animate_scientific_data", "render_data", "data_render", "visualize_data", "blackbody", "blackbody_spectrum", "planck_spectrum", "thermal", "thermal_map", "thermal_image", "stellar_disk", "star_image", "stellar_thermal_map", "stellar_temperature", "stellar_luminosity", "luminosity", "gravity_field", "radiation_rays", "equation_surface", "rotating_star", "rotating_star_animation", "star_animation", "stellar_rotation", "solar_system", "solar_system_model", "planetary_system", "eagle_nebula", "pillars_of_creation", "jwst_pillars", "webb_pillars", "jwst_nebula", "nebula_video", "nebula_animation", "nebula_fly_through", "nebula_flythrough", "nebula_orbit", "nebula_orbit_video", "nebula", "nebula_model", "render_nebula", "gas_cloud", "horsehead_nebula", "horse_head_nebula", "barnard_33", "jpl_horizons", "jpl_horizons_vectors", "horizons_vectors", "orbital_ephemeris", "jpl_horizons_observer", "horizons_observer", "gaia_bh1", "gaia_bh1_video", "black_hole_gaia_bh1", "blackhole", "black_hole", "black_hole_image", "black_hole_simulation", "blackhole_image", "schwarzschild_black_hole_image", "black_hole_physics_image", "schwarzschild_black_hole_video", "black_hole_physics_video", "black_hole_accretion_video", "schwarzschild_black_hole_video_preset", "black_hole_video_preset", "black_hole_particle_video", "tracer_black_hole_video", "supermassive_black_hole_video", "blackhole_video", "nasa_black_hole_video", "black_hole_nasa_video", "nasa_svs_black_hole", "nasa_supernova_time_lapse", "supernova_time_lapse", "local_supernova_video", "supernova_video", "sn1987a_time_lapse", "nasa_kepler_supernova_lifecycle", "supernova_lifecycle_video", "massive_star_supernova_video", "nasa_search", "nasa_media_search", "nasa_apod", "apod", "autonomous_image", "physics_image", "generate_physics_image", "observation_image", "render_observation", "real_image", "observed_image"}
        explicit_local_modes.add("sm_engine_catalog")
        explicit_local_modes.update({
          "sm19_plugin_status",
          "sm19_plugins",
          "sm19_plugin_call",
        })
        if ai_flag and mode not in explicit_local_modes and not _looks_like_implicit_equation(raw_request):
            ai = AnjayAIClient()
            if generate_image and not ai.configured:
                # A direct image request needs only the image endpoint (ANJAY_IMAGE_ENDPOINT / API_KEY / IMAGE_MODEL),
                # as the console help says; do not demand the chat model just to build a plan first.
                result = SM19ImageBackend().generate(raw_request, image_size, config.output_dir)
                result.update({"assumptions": [], "ai_plan_skipped": "chat AI not configured; prompt sent straight to the image endpoint",
                               "physics_notes": ["Produced by an external image model; this is not an SM19 physics simulation."]})
                return result
            registry = SM19ModuleRegistry()
            plan = ai.interpret(raw_request, registry.public_capabilities(), context)
            action = str(plan.get("action", "compute")).lower()
            if action == "clarify" or plan.get("clarification_needed"):
                return {"status":"clarification_required", "question":plan.get("clarification_question") or "Which physical assumptions should SM19 use?", "plan":plan}
            if action == "generate_image" or generate_image:
                prompt = plan.get("image_prompt") or raw_request
                result = SM19ImageBackend().generate(prompt, image_size, config.output_dir)
                result.update({"plan":plan,"assumptions":plan.get("assumptions",[]),"physics_notes":plan.get("physics_notes",[])})
                return result
            if action in ("compute", "visualize"):
                mode = _normalize_request_mode(plan.get("mode", "describe"))
                kwargs = {**plan.get("parameters", {}), **kwargs}
                if mode == "describe":
                    return _unsupported_request(raw_request, plan=plan, registry=registry)
                result = execute_request(mode, bounds=bounds, resolution=resolution, config=config, **kwargs)
                if isinstance(result, dict) and result.get("status") in ("error", "unsupported_request"):
                    result["ai_plan"] = plan
                    return result
                result["ai_plan"] = plan
                result["assumptions"] = plan.get("assumptions",[])
                result["physics_notes"] = plan.get("physics_notes",[])
                return result
            return {"status":"error","error":f"Unsupported AI action: {action}","plan":plan}

    mode = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    if mode in ("scientific_wave_spectrum", "wave_spectrum", "fft", "fourier_spectrum"):
        source_path = kwargs.get("input_path", kwargs.get("data_path", kwargs.get("file_path")))
        if not source_path:
            raise ValueError("input_path is required for wave-spectrum analysis")
        return analyze_scientific_wave_data(
            input_path=source_path, output_path=kwargs.get("output_path"),
            report_path=kwargs.get("report_path"), spectrum_path=kwargs.get("spectrum_path"),
            data_key=kwargs.get("data_key"), sample_rate_hz=kwargs.get("sample_rate_hz"),
            sample_interval_s=kwargs.get("sample_interval_s"),
            time_column=kwargs.get("time_column", 0), value_column=kwargs.get("value_column", 1),
            channel=kwargs.get("channel", 0), time_unit=kwargs.get("time_unit", "s"),
            time_scale_to_s=kwargs.get("time_scale_to_s"), data_units=kwargs.get("data_units", ""),
            window=kwargs.get("window", "hann"), remove_mean=kwargs.get("remove_mean", True),
            max_samples=kwargs.get("max_samples", 2_000_000), show=kwargs.get("show", False))
    if mode in ("render_scientific_data_video", "render_data_video", "animate_scientific_data"):
        source_path = kwargs.get("input_path", kwargs.get("data_path", kwargs.get("file_path")))
        if not source_path:
            raise ValueError("input_path is required for scientific-data video rendering")
        return render_scientific_data_video(
            input_path=source_path, output_path=kwargs.get("output_path"),
            report_path=kwargs.get("report_path"), data_key=kwargs.get("data_key"),
            frame_axis=kwargs.get("frame_axis", 0),
            frame_index_start=kwargs.get("frame_index_start", 0),
            frame_index_stop=kwargs.get("frame_index_stop"),
            frame_step=kwargs.get("frame_step", 1), max_frames=kwargs.get("max_frames", 180),
            fps=kwargs.get("fps", 12), width=kwargs.get("width", 1280),
            height=kwargs.get("height", 720), axis=kwargs.get("axis", 0),
            projection=kwargs.get("projection", "max"),
            slice_index=kwargs.get("slice_index"), slice_indices=kwargs.get("slice_indices"),
            data_kind=kwargs.get("data_kind", "auto"), channel=kwargs.get("channel", 0),
            x_column=kwargs.get("x_column", 0), y_column=kwargs.get("y_column", 1),
            units=kwargs.get("units", ""), x_label=kwargs.get("x_label"),
            y_label=kwargs.get("y_label"), title=kwargs.get("title"),
            cmap=kwargs.get("cmap", "magma"), stretch=kwargs.get("stretch", "linear"),
            frame_interval=kwargs.get("frame_interval", 1.0),
            time_unit=kwargs.get("time_unit", "frame"))
    if mode in ("render_scientific_data", "render_data", "data_render", "visualize_data"):
        source_path = kwargs.get("input_path", kwargs.get("data_path", kwargs.get("file_path")))
        if not source_path:
            raise ValueError("input_path is required for user-data rendering")
        return render_scientific_data(
            input_path=source_path, output_path=kwargs.get("output_path"),
            report_path=kwargs.get("report_path"), data_key=kwargs.get("data_key"),
            projection=kwargs.get("projection", "max"), axis=kwargs.get("axis", 0),
            slice_index=kwargs.get("slice_index"), frame_index=kwargs.get("frame_index", 0),
            units=kwargs.get("units", ""), title=kwargs.get("title"),
            cmap=kwargs.get("cmap", "magma"), stretch=kwargs.get("stretch", "linear"),
            x_label=kwargs.get("x_label"), y_label=kwargs.get("y_label"),
            x_column=kwargs.get("x_column", 0), y_column=kwargs.get("y_column", 1),
            data_kind=kwargs.get("data_kind", "auto"),
            slice_indices=kwargs.get("slice_indices"), frame_axis=kwargs.get("frame_axis", 0),
            channel=kwargs.get("channel", 0), show=kwargs.get("show", False))

    if mode in ("sm19_plugin_status", "sm19_plugins"):
        return sm19_plugin_status(
            refresh=bool(kwargs.get("refresh", False))
        )

    if mode == "sm19_plugin_call":
        plugin_name = kwargs.get("plugin")
        operation_name = kwargs.get("operation")

        if not plugin_name or not operation_name:
            raise ValueError(
                "sm19_plugin_call requires plugin and operation"
            )

        return sm19_plugin_call(
            plugin_name,
            operation_name,
            parameters=kwargs.get("parameters"),
        )

    if mode == "sm_engine_catalog":
        return sm19_engine_catalog(kwargs.get("engine_dir"))
    if mode == "sm_engine_status":
        return sm19_engine_status(kwargs.get("load_all", False), kwargs.get("engine_dir"))
    if mode == "sm_engine_describe":
        if kwargs.get("engine_number") is None: raise ValueError("engine_number is required (1-18 or 20)")
        return sm19_engine_describe(kwargs["engine_number"], kwargs.get("engine_dir"))
    if mode == "sm_engine_self_test":
        if kwargs.get("engine_number") is None: raise ValueError("engine_number is required (1-18 or 20)")
        return sm19_engine_self_test(kwargs["engine_number"], kwargs.get("engine_dir"))
    if mode == "sm_engine_call":
        required = ("engine_number", "export_name", "method_name")
        missing = [key for key in required if kwargs.get(key) is None]
        if missing: raise ValueError("Required SM engine call fields missing: " + ", ".join(missing))
        return sm19_engine_call(
            kwargs["engine_number"], kwargs["export_name"], kwargs["method_name"],
            constructor_args=kwargs.get("constructor_args", ()),
            constructor_kwargs=kwargs.get("constructor_kwargs"),
            method_args=kwargs.get("method_args", ()),
            method_kwargs=kwargs.get("method_kwargs"), engine_dir=kwargs.get("engine_dir"))
    if mode in ("schwarzschild_black_hole_image", "black_hole_physics_image"):
        size = int(kwargs.get("size", 1920))
        width = int(kwargs.get("width", size))
        height = int(kwargs.get("height", max(180, round(width * 9 / 16))))
        return render_schwarzschild_black_hole_image(
            output_path=kwargs.get("output_path"), mass_solar=kwargs.get("mass_solar", 6.5e9),
            distance_mpc=kwargs.get("distance_mpc", 16.8), width=width, height=height,
            raytrace_width=max(160, int(kwargs.get("raytrace_width", kwargs.get("size", 640)))),
            steps=kwargs.get("steps", 300), inclination_deg=kwargs.get("inclination_deg", 87.0),
            eddington_ratio=kwargs.get("eddington_ratio", 0.03),
            outer_radius_rg=kwargs.get("outer_radius_rg", 25.0),
            radiative_efficiency=kwargs.get("radiative_efficiency", 0.1),
            seed=kwargs.get("seed", config.random_seed), show=kwargs.get("show", False), config=config)
    if mode in ("schwarzschild_black_hole_video_preset", "black_hole_video_preset"):
        return render_schwarzschild_black_hole_video_preset(
            output_path=kwargs.get("output_path"),
            preset=kwargs.get("preset", "cinematic"),
            mass_solar=kwargs.get("mass_solar", 6.5e9),
            distance_mpc=kwargs.get("distance_mpc", 16.8),
            width=kwargs.get("width"), height=kwargs.get("height"),
            fps=kwargs.get("fps"), frames=kwargs.get("frames"),
            simulation_days=kwargs.get("simulation_days"),
            raytrace_width=kwargs.get("raytrace_width"), steps=kwargs.get("steps"),
            inclination_deg=kwargs.get("inclination_deg", 87.0),
            eddington_ratio=kwargs.get("eddington_ratio", 0.03),
            outer_radius_rg=kwargs.get("outer_radius_rg", 25.0),
            radiative_efficiency=kwargs.get("radiative_efficiency", 0.1),
            seed=kwargs.get("seed", config.random_seed), config=config)
    if mode in ("schwarzschild_black_hole_video", "black_hole_physics_video",
                "black_hole_accretion_video", "supermassive_black_hole_video", "blackhole_video"):
        return render_schwarzschild_black_hole_video(
            output_path=kwargs.get("output_path"), mass_solar=kwargs.get("mass_solar", 6.5e9),
            distance_mpc=kwargs.get("distance_mpc", 16.8), width=kwargs.get("width", 1920),
            height=kwargs.get("height", 1080), fps=kwargs.get("fps", 24),
            frames=kwargs.get("frames", 240), simulation_days=kwargs.get("simulation_days", 68.4),
            raytrace_width=kwargs.get("raytrace_width", 640), steps=kwargs.get("steps", 300),
            inclination_deg=kwargs.get("inclination_deg", 87.0),
            eddington_ratio=kwargs.get("eddington_ratio", 0.03),
            outer_radius_rg=kwargs.get("outer_radius_rg", 25.0),
            radiative_efficiency=kwargs.get("radiative_efficiency", 0.1),
            seed=kwargs.get("seed", config.random_seed), config=config)
    if mode in ("local_supernova_video", "supernova_video", "supernova_time_lapse"):
        return render_local_supernova_video(
            output_path=kwargs.get("output_path"), report_path=kwargs.get("report_path"),
            preview_path=kwargs.get("preview_path"), renderer_path=kwargs.get("renderer_path"),
            width=kwargs.get("width", 1920), height=kwargs.get("height", 1080),
            fps=kwargs.get("fps", 12), duration_seconds=kwargs.get("duration_seconds", 5),
            particles=kwargs.get("particles", 14000), seed=kwargs.get("seed", 42))
    if mode in ("nasa_supernova_time_lapse", "sn1987a_time_lapse"):
        return render_nasa_supernova_time_lapse(
            output_path=kwargs.get("output_path"),
            source_path=kwargs.get("source_path"),
            timeout=kwargs.get("timeout", 90), show=kwargs.get("show", False),
            config=config)
    if mode in ("nasa_kepler_supernova_lifecycle", "supernova_lifecycle_video", "massive_star_supernova_video"):
        return render_nasa_kepler_supernova_lifecycle(
            output_path=kwargs.get("output_path"), source_path=kwargs.get("source_path"),
            timeout=kwargs.get("timeout", 180), show=kwargs.get("show", False),
            fps=kwargs.get("fps", 30), config=config)
    if mode in ("nasa_black_hole_video", "black_hole_nasa_video", "nasa_svs_black_hole"):
        return fetch_nasa_black_hole_visualization(
            output_path=kwargs.get("output_path"),
            mass_solar=kwargs.get("mass_solar", 6.5e9),
            distance_mpc=kwargs.get("distance_mpc", 16.8),
            timeout=kwargs.get("timeout", 120), config=config)
    if mode in ("black_hole_particle_video", "tracer_black_hole_video", "paczynski_wiita_particle_video"):
        return render_supermassive_black_hole_video(
            output_path=kwargs.get("output_path"),
            mass_solar=kwargs.get("mass_solar", 1.0e8),
            width=kwargs.get("width", 1920), height=kwargs.get("height", 1080),
            fps=kwargs.get("fps", 24), frames=kwargs.get("frames", 240),
            n_particles=kwargs.get("n_particles", 4200),
            simulation_days=kwargs.get("simulation_days", 6.0),
            seed=kwargs.get("seed", config.random_seed), config=config)
    if mode in ("rotating_star", "rotating_star_animation", "star_animation", "stellar_rotation"):
        return render_rotating_star_animation(
            output_path=kwargs.get("output_path"), size=kwargs.get("size", 512),
            frames=kwargs.get("frames", 48), fps=kwargs.get("fps", 12),
            temperature_K=kwargs.get("temperature_K", 5778.0),
            mass_solar=kwargs.get("mass_solar", 1.0),
            radius_solar=kwargs.get("radius_solar", 1.0),
            rotation_period_days=kwargs.get("rotation_period_days", 25.05),
            seed=kwargs.get("seed", config.random_seed), show=kwargs.get("show", False))
    if mode in ("solar_system", "solar_system_model", "planetary_system"):
        return render_solar_system(output_path=kwargs.get("output_path"),
                                   epoch_days=kwargs.get("epoch_days", 0.0),
                                   show=kwargs.get("show", False))
    if mode in ("stellar_temperature", "effective_stellar_temperature"):
        luminosity = float(kwargs.get("luminosity_W", L_SUN))
        radius = float(kwargs.get("radius_m", R_SUN))
        temperature = float(BlackbodyPhysics.temperature_from_luminosity(luminosity, radius))
        return {"status": "success", "mode": "stellar_temperature", "temperature_K": temperature,
                "luminosity_W": luminosity, "radius_m": radius,
                "wien_peak_wavelength_m": float(BlackbodyPhysics.wien_peak_wavelength(temperature)),
                "surface_flux_W_m2": float(BlackbodyPhysics.bolometric_flux(temperature)),
                "units": {"temperature": "K", "luminosity": "W", "radius": "m", "surface_flux": "W/m^2"},
                "method": "Stefan-Boltzmann inversion: T = (L / (4 pi R^2 sigma))^(1/4)",
                "assumptions": ["The star is treated as a spherical blackbody with effective temperature.",
                                "For the Sun default, canonical solar luminosity and radius constants are used."],
                "reference_body": kwargs.get("reference_body")}
    if mode in ("eagle_nebula", "pillars_of_creation", "jwst_pillars", "webb_pillars", "jwst_nebula"):
        return render_nebula_model(
            size=kwargs.get("size", 900), seed=kwargs.get("seed", config.random_seed),
            output_path=kwargs.get("output_path"), show=kwargs.get("show", True),
            temperature_K=kwargs.get("temperature_K", 9000.0), density_contrast=kwargs.get("density_contrast", 1.0),
            model="eagle", n_depth=kwargs.get("n_depth", 48),
            electron_density_cm3=kwargs.get("electron_density_cm3", 1200.0), dust_opacity=kwargs.get("dust_opacity", 0.65),
            depth_size_pc=kwargs.get("depth_size_pc", 5.0), use_gpu=kwargs.get("use_gpu", True), **_nebula_quality_kwargs(kwargs))
    if mode in ("nebula_video", "nebula_animation", "nebula_fly_through", "nebula_flythrough", "nebula_orbit", "nebula_orbit_video"):
        video_opts = dict(_nebula_quality_kwargs(kwargs))
        for key in ("yaw_deg", "zoom", "dither"):
            video_opts.pop(key, None)                    # the video drives the camera itself
        return render_nebula_video(
            output_path=kwargs.get("output_path"), size=kwargs.get("size", 512), frames=kwargs.get("frames", 96),
            fps=kwargs.get("fps", 24), yaw_range_deg=kwargs.get("yaw_range_deg", (-18.0, 18.0)),
            zoom_range=kwargs.get("zoom_range", (1.0, 1.22)), loop=kwargs.get("loop", False),
            model=kwargs.get("model", "pillars"), seed=kwargs.get("seed", config.random_seed),
            n_depth=kwargs.get("n_depth", 40), temperature_K=kwargs.get("temperature_K", 9000.0),
            density_contrast=kwargs.get("density_contrast", 1.0),
            electron_density_cm3=kwargs.get("electron_density_cm3", 1200.0),
            dust_opacity=kwargs.get("dust_opacity", 0.65), depth_size_pc=kwargs.get("depth_size_pc", 5.0),
            use_gpu=kwargs.get("use_gpu", True), quality=kwargs.get("quality", 8), **video_opts)
    if mode in ("nebula", "nebula_model", "render_nebula", "gas_cloud"):
        return render_nebula_model(
            size=kwargs.get("size", 900), seed=kwargs.get("seed", config.random_seed),
            output_path=kwargs.get("output_path"), show=kwargs.get("show", True),
            temperature_K=kwargs.get("temperature_K", 9000.0),
            density_contrast=kwargs.get("density_contrast", 1.0),
            model=kwargs.get("model", "pillars"),
            n_depth=kwargs.get("n_depth", 48),
            electron_density_cm3=kwargs.get("electron_density_cm3", 1200.0),
            dust_opacity=kwargs.get("dust_opacity", 0.65),
            depth_size_pc=kwargs.get("depth_size_pc", 5.0),
            use_gpu=kwargs.get("use_gpu", True), **_nebula_quality_kwargs(kwargs))
    if mode in ("horsehead_nebula", "horse_head_nebula", "barnard_33"):
        # Kept for API compatibility, but this path now creates a local model.
        # It no longer downloads or reuses an external astronomy image.
        return render_nebula_model(
            size=min(1536, max(256, int(kwargs.get("size", max(kwargs.get("width", 900), kwargs.get("height", 900)))))),
            seed=kwargs.get("seed", config.random_seed),
            output_path=kwargs.get("output_path"), show=kwargs.get("show", False),
            temperature_K=kwargs.get("temperature_K", 9000.0),
            density_contrast=kwargs.get("density_contrast", 1.0),
            model="horsehead", n_depth=kwargs.get("n_depth", 48),
            electron_density_cm3=kwargs.get("electron_density_cm3", 1200.0),
            dust_opacity=kwargs.get("dust_opacity", 0.65),
            depth_size_pc=kwargs.get("depth_size_pc", 5.0),
            use_gpu=kwargs.get("use_gpu", True), **_nebula_quality_kwargs(kwargs))
    if mode in ("jpl_horizons", "jpl_horizons_vectors", "horizons_vectors", "orbital_ephemeris"):
        payload = JPLHorizonsClient.vectors(
            command=kwargs.get("command", "399"), center=kwargs.get("center", "500@0"),
            start_time=kwargs.get("start_time"),
            stop_time=kwargs.get("stop_time"),
            step_size=kwargs.get("step_size", "1 d"), timeout=kwargs.get("timeout", 35))
        if kwargs.get("target_name"):
            payload["target_name"] = str(kwargs["target_name"])
        return render_horizons_vectors(payload, output_path=kwargs.get("output_path"),
                                       show=kwargs.get("show", True))
    if mode in ("jpl_horizons_observer", "horizons_observer"):
        payload = JPLHorizonsClient.observer(
            command=kwargs.get("command", "399"), center=kwargs.get("center", "500@399"),
            start_time=kwargs.get("start_time", "2026-01-01"),
            stop_time=kwargs.get("stop_time", "2026-01-02"),
            step_size=kwargs.get("step_size", "1 h"), timeout=kwargs.get("timeout", 35))
        return {"status":"success", "mode":mode, "source":JPLHorizonsClient.ENDPOINT,
                "signature":payload.get("signature"), "target":payload.get("targetname"),
                "result":payload.get("result", ""), "cache_hit":payload.get("cache_hit", False),
                "data_provenance":"JPL Horizons API response"}
    if mode in ("blackbody", "blackbody_spectrum", "planck_spectrum"):
        t=float(kwargs.get("temperature_K",5778.)); r=BlackbodyPhysics.spectrum_table(t,float(kwargs.get("wavelength_min_nm",100)),float(kwargs.get("wavelength_max_nm",3000)),int(kwargs.get("samples",1200)))
        r.update(status="success",mode=mode,bolometric_flux_W_m2=float(BlackbodyPhysics.bolometric_flux(t)))
        if MATPLOTLIB_AVAILABLE and kwargs.get("show", True): _plot_spectrum(r)
        return r
    if mode in ("thermal","thermal_map","thermal_image"):
        t=ThermalImager.gaussian_temperature_map(int(kwargs.get("width",512)),int(kwargs.get("height",512)),float(kwargs.get("base_temperature_K",280)),float(kwargs.get("hotspot_temperature_K",1200)),float(kwargs.get("hotspot_x",.5)),float(kwargs.get("hotspot_y",.5)),float(kwargs.get("hotspot_sigma",.12)),float(kwargs.get("noise_std_K",0)),int(kwargs.get("seed",config.random_seed)))
        r={"status":"success","mode":mode,"temperature_K":t,"minimum_temperature_K":float(t.min()),"maximum_temperature_K":float(t.max()),"image_rgb":ThermalImager.image_rgb(t),"units":"K","model":"synthetic thermal field, not observational data"}
        if MATPLOTLIB_AVAILABLE and kwargs.get("show", True):
            fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(t,cmap="inferno",origin="lower"); fig.colorbar(im,ax=ax,label="Temperature (K)"); ax.set_title("SM19 synthetic thermal map"); fig.tight_layout(); plt.show(); r["figure"]=fig
        return r
    if mode in ("stellar_disk","star_image","stellar_thermal_map"):
        t,mask=ThermalImager.stellar_disk(int(kwargs.get("size",512)),float(kwargs.get("temperature_K",5778)),float(kwargs.get("edge_temperature_fraction",.75)),float(kwargs.get("radius_fraction",.43)))
        r={"status":"success","mode":mode,"temperature_K":t,"mask":mask,"image_rgb":ThermalImager.image_rgb(t),"model":"illustrative limb-darkened stellar disk; not a full stellar-atmosphere simulation"}
        if MATPLOTLIB_AVAILABLE and kwargs.get("show", True):
            fig,ax=plt.subplots(figsize=(7,7)); im=ax.imshow(np.ma.masked_where(~mask,t),origin="lower",cmap="inferno"); fig.colorbar(im,ax=ax,label="Temperature (K)"); ax.set_title("Stellar temperature map (illustrative)"); ax.set_axis_off(); plt.show(); r["figure"]=fig
        return r
    if mode in ("stellar_luminosity","luminosity"):
        radius=float(kwargs.get("radius_m",R_SUN)); t=float(kwargs.get("temperature_K",5778)); L=float(BlackbodyPhysics.luminosity(radius,t))
        return {"status":"success","mode":mode,"radius_m":radius,"temperature_K":t,"luminosity_W":L,"luminosity_in_solar_units":L/L_SUN,"surface_flux_W_m2":float(BlackbodyPhysics.bolometric_flux(t)),"model":"blackbody sphere using Stefan-Boltzmann law"}
    if mode in ("radiative_flux","radiation_flux","flux_at_distance"):
        L=float(kwargs.get("luminosity_W",L_SUN)); d=float(kwargs.get("distance_m",AU)); f=float(BlackbodyPhysics.flux_at_distance(L,d))
        return {"status":"success","mode":mode,"luminosity_W":L,"distance_m":d,"flux_W_m2":f,"radiation_pressure_absorbed_Pa":float(RadiationPhysics.radiation_pressure(f,True)),"radiation_pressure_reflected_Pa":float(RadiationPhysics.radiation_pressure(f,False)),"model":"isotropic point-source inverse-square flux"}
    if mode in ("gravity","gravity_field","gravitational_field"):
        res=max(8,min(int(kwargs.get("resolution",resolution)),1000)); src=np.asarray(kwargs.get("source_positions",[[0,0,0]]),float).reshape(-1,3); masses=np.asarray(kwargs.get("masses_kg",[M_SUN]),float).reshape(-1)
        if len(src)!=len(masses): raise ValueError("source_positions and masses_kg mismatch")
        field=GravityPhysics.planar_field(src,masses,kwargs.get("x_bounds",(-2*AU,2*AU)),kwargs.get("y_bounds",(-2*AU,2*AU)),res,float(kwargs.get("softening_m",AU*1e-5)),config.chunk_size)
        r={"status":"success","mode":mode,**field,"source_positions_m":src,"masses_kg":masses,"model":"Newtonian gravity with Plummer-style softening"}
        if MATPLOTLIB_AVAILABLE and kwargs.get("show",True):
            fig,ax=plt.subplots(figsize=(9,7)); im=ax.imshow(np.log10(np.maximum(field["magnitude"],1e-300)),extent=(field["x"].min(),field["x"].max(),field["y"].min(),field["y"].max()),origin="lower",cmap="magma",aspect="equal"); fig.colorbar(im,ax=ax,label="log10(|g|) (m/s^2)"); stride=max(1,res//25); ax.quiver(field["x"][::stride,::stride],field["y"][::stride,::stride],field["gx"][::stride,::stride],field["gy"][::stride,::stride],color="white",alpha=.8)
            for s in src: ax.scatter(s[0],s[1],color="cyan",s=30)
            ax.set_title("Newtonian gravitational field"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); fig.tight_layout(); plt.show(); r["figure"]=fig
        return r
    if mode in ("rays","radiation_rays","ray_propagation"):
        rr=RadiationPhysics.straight_rays(kwargs.get("origins",[[0,0,0]]),kwargs.get("directions",[[1,0,0],[1,.1,0],[1,-.1,0]]),float(kwargs.get("distance_m",10)),int(kwargs.get("steps",500)))
        r={"status":"success","mode":mode,**rr}
        if MATPLOTLIB_AVAILABLE and kwargs.get("show",True):
            fig=plt.figure(figsize=(9,7)); ax=fig.add_subplot(111,projection="3d")
            for p in rr["paths"]: ax.plot(p[:,0],p[:,1],p[:,2])
            ax.set_title("Straight-line radiation ray paths"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)"); plt.tight_layout(); plt.show(); r["figure"]=fig
        return r
    if mode in ("equation_surface","implicit_equation_surface"):
        eq=kwargs.get("equation")
        if not eq: raise ValueError("Pass equation='x^2+y^2+z^2=4'")
        return _sample_implicit_equation(eq,bounds or (-2,2,-2,2,-2,2),int(resolution),config)
    if isinstance(request,str) and re.search(r"(?:\b[xyz]\b\s*(?:\^|[=+*/-])|[=^]\s*[xyz0-9(])", request, flags=re.I):
        return _sample_implicit_equation(request,bounds or (-2,2,-2,2,-2,2),int(resolution),config)
    raise ValueError(f"Unknown SM19 request: {request!r}. Supported modes include stellar_temperature, blackbody_spectrum, thermal_map, stellar_disk, stellar_luminosity, radiative_flux, gravity_field, radiation_rays, equation_surface, nebula_model, eagle_nebula, nebula_video, schwarzschild_black_hole_image, schwarzschild_black_hole_video, black_hole_accretion_video, black_hole_particle_video, nasa_black_hole_video, nasa_search, nasa_apod, jpl_horizons_vectors, and jpl_horizons_observer. Use execute_request(prompt, ai=True) for AI interpretation.")


def execute_request(request, bounds=None, resolution=128, config=None, **kwargs):
    """Public request API. Returns structured errors instead of false successes."""
    try:
        return _execute_request_impl(request, bounds=bounds, resolution=resolution,
                                     config=config, **kwargs)
    except Exception as exc:
        if isinstance(request, dict):
            request_label = request.get("request", request.get("prompt", request.get("mode", str(request))))
            mode = request.get("mode")
        else:
            request_label, mode = str(request), _normalize_request_mode(request)
        return {"status": "error", "error_type": type(exc).__name__, "error": str(exc),
                "request": str(request_label), "mode": mode}


def show_result(result):
    if not isinstance(result,dict): raise TypeError("result must be a dictionary")
    if "temperature_K" in result and isinstance(result["temperature_K"],np.ndarray) and result["temperature_K"].ndim==2:
        return SM19RenderEngine().show_array(result["temperature_K"],"Temperature (K)","inferno",True)
    if "magnitude" in result and isinstance(result["magnitude"],np.ndarray) and MATPLOTLIB_AVAILABLE:
        fig,ax=plt.subplots(figsize=(9,6)); im=ax.imshow(np.log10(np.maximum(result["magnitude"],1e-300)),origin="lower",cmap="magma"); fig.colorbar(im,ax=ax); ax.set_title("Field magnitude"); plt.show(); return fig,ax
    if "positions" in result and "engine" in result and MATPLOTLIB_AVAILABLE:
        p=result["positions"]
        if not len(p): print("No surface points sampled."); return None
        fig=plt.figure(figsize=(8,7)); ax=fig.add_subplot(111,projection="3d"); ax.scatter(p[:,0],p[:,1],p[:,2],s=1); ax.set_title(result.get("equation","Implicit surface")); plt.show(); return fig,ax
    printable={k:v for k,v in result.items() if not isinstance(v,np.ndarray) and k not in ("figure","engine")}
    print(json.dumps(printable,indent=2,default=str)); return None


def sm19_self_test():
    spectrum=BlackbodyPhysics.planck_spectrum(np.array([400e-9,500e-9,700e-9]),5778)
    peak=float(BlackbodyPhysics.wien_peak_wavelength(5778))
    g=GravityPhysics.field_at_points([[2,0,0]],[[0,0,0]],[1e20],0)
    atten=RadiationPhysics.attenuate_intensity(100,.1,10)
    thermal=ThermalImager.gaussian_temperature_map(32,32)
    tests={"planck_positive":bool(np.all(np.isfinite(spectrum)) and np.all(spectrum>0)),"wien_peak_reasonable":bool(400e-9<peak<600e-9),"gravity_attractive":bool(g[0,0]<0),"attenuation_valid":bool(0<atten<100),"thermal_map_shape":list(thermal.shape)==[32,32]}
    return {"backend":SM19Backend.status(),"physics_check":SM19Diagnostics.physics_check(),"tests":tests,"all_passed":all(tests.values()),"ai_chat_configured":AnjayAIClient().configured,"image_backend_configured":SM19ImageBackend().configured,"physics_modules":SM19ModuleRegistry().report(),"jpl_horizons_client_available":True}


def sm19_pipeline_test(output_dir="sm19_pipeline_test_output"):
    """Exercise local NL routing, a numerical result, saved renders, and honest errors."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tests = {}
    paths = {}

    temperature = execute_request("Calculate the temperature of the Sun", show=False)
    tests["natural_language_temperature_calculation"] = (
        temperature.get("status") == "success" and 5700.0 < temperature.get("temperature_K", 0.0) < 5800.0
        and temperature.get("units", {}).get("temperature") == "K")

    black_hole = execute_request("Render a supermassive black hole", output_path=str(out/"black_hole.png"),
                                 size=128, show=False)
    paths["black_hole"] = black_hole.get("path")
    tests["natural_language_black_hole_render"] = (
        black_hole.get("status") == "success" and Path(black_hole.get("path", "")).is_file()
        and black_hole.get("physics_calculations", {}).get("schwarzschild_radius_m", 0) > 0)

    rotating = execute_request("Simulate a rotating star", output_path=str(out/"rotating_star.gif"),
                              size=128, frames=4, fps=2, show=False)
    paths["rotating_star"] = rotating.get("path")
    animation_changes = False
    if rotating.get("status") == "success" and Path(rotating.get("path", "")).is_file():
        try:
            from PIL import Image, ImageChops
            with Image.open(rotating["path"]) as gif:
                if getattr(gif, "n_frames", 1) > 1:
                    gif.seek(0); first = gif.convert("RGB").copy()
                    gif.seek(1); second = gif.convert("RGB").copy()
                    animation_changes = ImageChops.difference(first, second).getbbox() is not None
        except Exception:
            animation_changes = False
    if rotating.get("status") == "error" and "requires matplotlib" in rotating.get("error", ""):
        tests["natural_language_rotating_star_animation"] = "skipped_missing_matplotlib"
    else:
        tests["natural_language_rotating_star_animation"] = (
            rotating.get("status") == "success" and Path(rotating.get("path", "")).is_file()
            and rotating.get("calculations", {}).get("equatorial_rotation_speed_m_s", 0) > 0
            and animation_changes
            and rotating.get("sm_engine_results", {}).get("SM8", {}).get("status") == "independent_stellar_model_cross_check"
            and rotating.get("sm_engine_results", {}).get("SM9", {}).get("status") == "used_for_stellar_surface_rgb")

    solar = execute_request("Render the solar system", output_path=str(out/"solar_system.png"), show=False)
    paths["solar_system"] = solar.get("path")
    if solar.get("status") == "error" and "requires matplotlib" in solar.get("error", ""):
        tests["natural_language_solar_system_render"] = "skipped_missing_matplotlib"
    else:
        tests["natural_language_solar_system_render"] = (
            solar.get("status") == "success" and Path(solar.get("path", "")).is_file()
            and len(solar.get("bodies", [])) == 8)

    nebula_path = out / "nebula_with_sm10.png"
    try:
        nebula = render_nebula_model(
            size=256, n_depth=16, output_path=str(nebula_path), show=False,
            use_gpu=False, detail=0.25, sharpen=0.0, bloom=0.0, dither=False)
        paths["nebula"] = nebula.get("path")
        paths["nebula_report"] = nebula.get("report_path")
        tests["nebula_SM10_plasma_diagnostics"] = (
            nebula.get("status") == "success" and nebula_path.is_file()
            and Path(nebula.get("report_path", "")).is_file()
            and nebula.get("sm_engine_results", {}).get("SM10", {}).get("status")
                == "calculated_from_nebula_model_inputs")
    except Exception as exc:
        tests["nebula_SM10_plasma_diagnostics"] = f"error: {type(exc).__name__}: {exc}"

    try:
        supernova_path = out / "supernova_with_sm8.mp4"
        supernova = render_local_supernova_video(
            output_path=str(supernova_path), width=640, height=360,
            fps=12, duration_seconds=5, particles=1000, seed=19)
        paths["supernova"] = supernova.get("output_video")
        paths["supernova_report"] = supernova.get("report_path")
        tests["supernova_SM8_initial_mass_report"] = (
            supernova.get("status") == "success" and supernova_path.is_file()
            and Path(supernova.get("report_path", "")).is_file()
            and supernova.get("sm_engine_results", {}).get("SM8", {}).get("status")
                == "initial_mass_model_only"
            and supernova.get("sm_engine_results", {}).get("SM8", {}).get("phase_agrees_with_rendered_pre_explosion_stage") is False)
    except Exception as exc:
        tests["supernova_SM8_initial_mass_report"] = f"error: {type(exc).__name__}: {exc}"

    engines = sm19_engine_status(load_all=True)
    tests["all_SM1_to_SM18_and_SM20_modules_load"] = (
        engines.get("loaded_count") == 19 and not engines.get("missing")
        and not engines.get("errors"))

    # Small end-to-end test of user measurements -> natural-language routing -> MP4.
    if not MATPLOTLIB_AVAILABLE:
        tests["natural_language_scientific_data_render"] = "skipped_missing_matplotlib"
    else:
        try:
            plane_path = out / "test_user_data_plane.npy"
            plane_png = out / "test_user_data_plane.png"
            plane_report = out / "test_user_data_plane.json"
            np.save(plane_path, np.arange(24 * 32, dtype=np.float32).reshape(24, 32))
            plane_result = execute_request(
                "Render my data", input_path=str(plane_path),
                output_path=str(plane_png), show=False)
            paths["scientific_data_render"] = plane_result.get("output_path")
            paths["scientific_data_report"] = plane_result.get("report_path")
            report_contents = (json.loads(plane_report.read_text(encoding="utf-8"))
                               if plane_report.is_file() else {})
            tests["natural_language_scientific_data_render"] = (
                plane_result.get("status") == "success"
                and plane_png.is_file() and plane_report.is_file()
                and report_contents.get("input_shape") == [24, 32]
                and report_contents.get("report_path") == str(plane_report.resolve())
                and plane_result.get("routing", {}).get("ai_required") is False)
        except Exception as exc:
            tests["natural_language_scientific_data_render"] = (
                f"error: {type(exc).__name__}: {exc}")

    if not MATPLOTLIB_AVAILABLE:
        tests["natural_language_scientific_data_video"] = "skipped_missing_matplotlib"
    else:
        try:
            import imageio.v2 as _imageio_test
            sequence_path = out / "test_user_data_sequence.npy"
            video_path = out / "test_user_data_sequence.mp4"
            yy, xx = np.mgrid[-1:1:24j, -1:1:32j]
            sequence = np.stack([np.exp(-((xx-(i/5-0.5))**2 + yy**2)/0.12)
                                 for i in range(6)]).astype(np.float32)
            np.save(sequence_path, sequence)
            data_video = execute_request(
                "Animate my data as a video", input_path=str(sequence_path),
                output_path=str(video_path), width=640, height=360,
                fps=4, max_frames=6, frame_interval=0.5, time_unit="s")
            paths["scientific_data_video"] = data_video.get("output_path")
            changed_frames = False
            if data_video.get("status") == "success" and video_path.is_file():
                reader = _imageio_test.get_reader(str(video_path))
                try:
                    first = reader.get_data(0)
                    last = reader.get_data(data_video["frame_count"]-1)
                    changed_frames = not np.array_equal(first, last)
                finally:
                    reader.close()
            tests["natural_language_scientific_data_video"] = (
                data_video.get("status") == "success" and video_path.is_file()
                and data_video.get("frame_count") == 6 and changed_frames
                and data_video.get("routing", {}).get("ai_required") is False)
        except ImportError:
            tests["natural_language_scientific_data_video"] = "skipped_missing_video_dependency"
        except Exception as exc:
            tests["natural_language_scientific_data_video"] = f"error: {type(exc).__name__}: {exc}"

    # Verify user waveform -> local natural-language route -> measured FFT peak and files.
    if not MATPLOTLIB_AVAILABLE:
        tests["natural_language_wave_spectrum"] = "skipped_missing_matplotlib"
    else:
        try:
            import wave as _wave_test
            rate, count, known_frequency = 256, 1024, 32.0
            sample_times = np.arange(count, dtype=np.float64) / rate
            pcm = np.rint(10000 * np.sin(2 * np.pi * known_frequency * sample_times)).astype("<i2")
            wave_path = out / "test_known_frequency.wav"
            spectrum_path = out / "test_known_frequency_spectrum.png"
            with _wave_test.open(str(wave_path), "wb") as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(rate)
                wav.writeframes(pcm.tobytes())
            wave_result = execute_request(
                "Analyze the frequency spectrum of this WAV signal",
                input_path=str(wave_path), output_path=str(spectrum_path), data_units="PCM counts")
            paths["scientific_wave_spectrum"] = wave_result.get("output_path")
            tests["natural_language_wave_spectrum"] = (
                wave_result.get("status") == "success"
                and abs(wave_result.get("peak_frequency_hz", -1) - known_frequency) < rate/count
                and Path(wave_result.get("output_path", "")).is_file()
                and Path(wave_result.get("spectrum_csv_path", "")).is_file()
                and wave_result.get("routing", {}).get("ai_required") is False)
        except Exception as exc:
            tests["natural_language_wave_spectrum"] = f"error: {type(exc).__name__}: {exc}"

    # HDF5 image/video regression: dimension-scale time and packing metadata
    # must survive the shared reader and appear in a reviewable preview/report.
    try:
        import h5py as _h5_test
        import imageio.v2 as _hdf_imageio_test
        from PIL import Image as _HDFImage
        hdf_path = out / "test_dimension_scaled_cube.h5"
        hdf_video_path = out / "test_dimension_scaled_cube.mp4"
        hdf_preview_path = out / "test_dimension_scaled_cube_preview.png"
        frames, height, width = 6, 24, 32
        yy, xx = np.mgrid[:height, :width]
        coordinates = np.arange(frames, dtype=np.float64) * 1.5
        raw = np.stack([np.clip(100*np.exp(-((xx-(5+4*i))**2+(yy-12)**2)/24), 0, 100)
                        for i in range(frames)]).astype(np.uint8)
        with _h5_test.File(hdf_path, "w") as h5:
            time_scale = h5.create_dataset("elapsed_time", data=coordinates)
            time_scale.make_scale("elapsed_time")
            time_scale.attrs["units"] = "s"
            signal = h5.create_dataset("intensity", data=raw, compression="gzip")
            signal.dims[0].attach_scale(time_scale)
            signal.attrs["units"] = "relative intensity"
            signal.attrs["scale_factor"] = 0.02
            signal.attrs["add_offset"] = 1.0
        hdf_video = execute_request(
            "Animate my data as a video", input_path=str(hdf_path), data_key="intensity",
            output_path=str(hdf_video_path), width=640, height=360, fps=3,
            max_frames=frames, frame_axis=0)
        hdf_report_path = Path(hdf_video.get("report_path", ""))
        hdf_report = json.loads(hdf_report_path.read_text(encoding="utf-8")) if hdf_report_path.is_file() else {}
        changed_frames = False
        if hdf_video.get("status") == "success" and hdf_video_path.is_file():
            reader = _hdf_imageio_test.get_reader(str(hdf_video_path))
            try:
                first = reader.get_data(0)
                middle = reader.get_data(frames // 2)
                last = reader.get_data(frames - 1)
                changed_frames = not np.array_equal(first, last)
                _HDFImage.fromarray(middle).save(hdf_preview_path)
            finally:
                reader.close()
        paths["hdf5_scientific_data_video"] = str(hdf_video_path)
        paths["hdf5_scientific_data_video_preview"] = str(hdf_preview_path)
        tests["hdf5_dimension_scale_and_packing_video"] = (
            hdf_video.get("status") == "success" and hdf_video_path.is_file()
            and hdf_video.get("frame_count") == frames and changed_frames
            and hdf_report.get("frame_coordinate", {}).get("units") == "s"
            and hdf_report.get("frame_coordinate", {}).get("last") == str(coordinates[-1])
            and np.isclose(hdf_report.get("display_max", np.nan), 3.0, atol=0.05)
            and hdf_preview_path.is_file())
    except ImportError:
        tests["hdf5_dimension_scale_and_packing_video"] = "skipped_missing_hdf5_or_video_dependency"
    except Exception as exc:
        tests["hdf5_dimension_scale_and_packing_video"] = f"error: {type(exc).__name__}: {exc}"

    unsupported = execute_request("Build an unsupported hypothetical model")
    tests["unsupported_request_returns_error"] = unsupported.get("status") in ("error", "unsupported_request")

    original_apod_get = NASADataClient.__dict__["_get_json"]
    apod_urls = []
    def fake_apod_get(url, timeout=30):
        apod_urls.append(str(url))
        if "?page=1" in str(url):
            return [{"date": "2026-11-21", "title": "latest test record"}]
        return {"date": "2026-11-20", "title": "dated test record"}
    try:
        NASADataClient._get_json = staticmethod(fake_apod_get)
        apod_latest = execute_request({"mode": "nasa_apod"})
        apod_dated = execute_request({"mode": "nasa_apod", "date": "2026-11-20"})
        apod_natural = execute_request("Show NASA APOD for 2026-11-20")
        tests["nasa_apod_basic_latest_and_iso_date_routing"] = (
            apod_latest.get("data", {}).get("date") == "2026-11-21"
            and apod_dated.get("data", {}).get("date") == "2026-11-20"
            and apod_natural.get("data", {}).get("date") == "2026-11-20"
            and apod_natural.get("routing", {}).get("ai_required") is False
            and apod_urls[0].startswith(NASADataClient.APOD_ENDPOINT)
            and apod_urls[1].endswith("/261120")
            and all("api.nasa.gov/planetary/apod" not in url for url in apod_urls))
    except Exception as exc:
        tests["nasa_apod_basic_latest_and_iso_date_routing"] = (
            f"error: {type(exc).__name__}: {exc}")
    finally:
        NASADataClient._get_json = original_apod_get
    nasa_intent = _local_route_natural_language("Search NASA images for Orion Nebula") or {}
    jpl_intent = _local_route_natural_language("Get Mars ephemeris from JPL Horizons") or {}
    tests["nasa_media_and_jpl_natural_language_routing"] = (
        nasa_intent.get("mode") == "nasa_search"
        and nasa_intent.get("query", "").casefold() == "orion nebula"
        and nasa_intent.get("media_type") == "image"
        and jpl_intent.get("mode") == "jpl_horizons_vectors"
        and jpl_intent.get("command") == "499"
        and jpl_intent.get("center") == "500@0")

    invalid = execute_request({"mode": "stellar_temperature", "luminosity_W": L_SUN, "radius_m": 0})
    tests["invalid_physical_input_returns_error"] = invalid.get("status") == "error" and bool(invalid.get("error"))

    original_interpreter = AnjayAIClient.interpret
    try:
        AnjayAIClient.interpret = lambda self, *args, **kwargs: {
            "action": "compute", "mode": "describe", "parameters": {},
            "assumptions": [], "physics_notes": []}
        described = execute_request("Tell me about these stars", ai=True)
        tests["ai_describe_does_not_claim_success"] = described.get("status") == "unsupported_request"
    finally:
        AnjayAIClient.interpret = original_interpreter

    required = ("natural_language_temperature_calculation", "natural_language_black_hole_render",
                "unsupported_request_returns_error", "invalid_physical_input_returns_error",
                "ai_describe_does_not_claim_success",
                "nasa_apod_basic_latest_and_iso_date_routing",
                "nasa_media_and_jpl_natural_language_routing")
    for pipeline_name in ("natural_language_scientific_data_render",
                          "natural_language_scientific_data_video", "natural_language_wave_spectrum",
                          "hdf5_dimension_scale_and_packing_video",
                          "nebula_SM10_plasma_diagnostics", "supernova_SM8_initial_mass_report",
                          "all_SM1_to_SM18_and_SM20_modules_load"):
        if isinstance(tests.get(pipeline_name), bool):
            required += (pipeline_name,)
    skipped = [name for name, value in tests.items()
               if isinstance(value, str) and value.startswith("skipped_")]
    return {"tests": tests, "all_passed": all(value is True for value in tests.values()),
            "required_pipeline_passed": all(tests[name] is True for name in required),
            "skipped_tests": skipped, "output_paths": paths,
            "network_calls_made": False,
            "integrations_preserved": {"NASADataClient": hasattr(globals().get("NASADataClient"), "search_media"),
                                       "JPLHorizonsClient": hasattr(globals().get("JPLHorizonsClient"), "vectors")}}


def interactive_test():
    print("\nSM19 independent test console")
    print("Commands: /test, /modules, /blackbody, /star, /gravity, /thermal, /nebula [size], /pillars [size], /nebulavideo [size] [frames], /horizons, /ai <prompt>, /image <prompt>, /quit")
    print("/nebula and /pillars calculate synthetic 3-D gas and every output pixel locally; no NASA media is used.")
    print("AI commands require ANJAY_BASE_URL/API_KEY/MODEL; image requires ANJAY_IMAGE_ENDPOINT/API_KEY/IMAGE_MODEL.\n")
    while True:
        try: line=input("sm19> ").strip()
        except (EOFError,KeyboardInterrupt): print(); break
        if not line: continue
        if line in ("/quit","/exit"): break
        try:
            if line=="/test": print(json.dumps(sm19_self_test(),indent=2,default=str)); continue
            if line=="/modules": print(json.dumps(SM19ModuleRegistry().report(),indent=2)); continue
            if line.startswith("/nebulavideo"):
                parts=line.split()
                size=int(parts[1]) if len(parts)>1 else 512
                frames=int(parts[2]) if len(parts)>2 else 96
                output=Path(SM19Config().output_dir)/"sm19_nebula_flythrough.mp4"
                result=execute_request("nebula_video",size=size,frames=frames,output_path=str(output))
                print(json.dumps({k:v for k,v in result.items() if k!="figure"},indent=2,default=str)); continue
            if line.startswith("/nebula") or line.startswith("/pillars"):
                parts=line.split()
                size=int(parts[1]) if len(parts)>1 else 900
                output=Path(SM19Config().output_dir)/"sm19_equation_nebula.png"
                result=execute_request("nebula_model",size=size,model=("eagle" if line.startswith("/pillars") else "pillars"),n_depth=48,
                    output_path=str(output),show=False,use_gpu=True)
                if result.get("status")=="success":
                    print("Equation-rendered nebula:",result.get("path"))
                    print("Backend:",result.get("backend"),"| LOS samples/pixel:",result.get("depth_samples_per_pixel"))
                    print("Per-pixel maps:",json.dumps(result.get("per_pixel_diagnostic_maps",{}),indent=2))
                    try:
                        if os.name=="nt": os.startfile(str(result.get("path")))
                    except Exception: pass
                else:
                    print(json.dumps(result,indent=2,default=str))
                continue
            if line=="/blackbody": result=execute_request("blackbody_spectrum",show=True)
            elif line=="/star": result=execute_request("stellar_disk",show=True)
            elif line=="/gravity": result=execute_request("gravity_field",resolution=100,show=True)
            elif line=="/thermal": result=execute_request("thermal_map",show=True)
            elif line=="/horizons": result=execute_request("jpl_horizons_vectors",show=True)
            elif line.startswith("/ai "): result=execute_request(line[4:],ai=True)
            elif line.startswith("/image "): result=execute_request(line[7:],ai=True,generate_image=True)
            else: result=execute_request(line,ai=True)
            if isinstance(result,dict):
                show_result(result)
                if result.get("status")=="clarification_required": print("Answer the clarification, then submit the request again.")
        except Exception as e: print(f"ERROR: {type(e).__name__}: {e}")


# =============================================================================
# SM19 ADDITIVE EXTENSION: GPU UNIVERSE-BODY RAY RENDERER
# This block is additive. It does not replace or monkey-patch existing SM19 APIs.
# =============================================================================

_SM19_UNIVERSE_BODY_ALIASES = {
    "blackhole": "black_hole", "black hole": "black_hole", "bh": "black_hole", "smbh": "black_hole",
    "star": "star", "sun": "star", "sol": "star", "red dwarf": "star",
    "red giant": "star", "blue giant": "star", "white star": "star",
    "planet": "planet", "earth": "planet", "mercury": "planet", "venus": "planet",
    "mars": "planet", "jupiter": "planet", "saturn": "planet", "uranus": "planet",
    "neptune": "planet", "pluto": "planet", "exoplanet": "planet",
    "moon": "moon", "luna": "moon", "io": "moon", "europa": "moon",
    "ganymede": "moon", "titan": "moon", "phobos": "moon", "deimos": "moon",
    "asteroid": "asteroid", "ceres": "asteroid", "vesta": "asteroid", "comet": "comet",
    "halley": "comet", "halleys comet": "comet",
    "neutronstar": "neutron_star", "neutron star": "neutron_star",
    "whitedwarf": "white_dwarf", "white dwarf": "white_dwarf",
    "galaxy": "galaxy", "milky way": "galaxy", "andromeda": "galaxy",
    "nebula": "nebula", "supernova remnant": "nebula", "planetary nebula": "nebula",
    "orion nebula": "nebula", "crab nebula": "nebula",
    "star cluster": "star_cluster", "star_cluster": "star_cluster",
    "binary": "binary_star", "binary star": "binary_star",
    "sphere": "custom", "custom": "custom",
}
_SM19_UNIVERSE_BODY_MODES = {
    "black_hole": 0, "star": 1, "planet": 2, "moon": 3, "asteroid": 4,
    "neutron_star": 5, "white_dwarf": 6, "comet": 7, "galaxy": 8,
    "nebula": 9, "star_cluster": 10, "binary_star": 11, "custom": 12,
}


def sm19_gpu_status():
    """Report the actual CuPy/CUDA device status without assuming a GPU exists."""
    info = {"cupy_available": False, "cuda_available": False, "device": None,
            "memory_total_bytes": None, "error": None}
    try:
        import cupy as cp
        info["cupy_available"] = True
        count = int(cp.cuda.runtime.getDeviceCount())
        if count > 0:
            props = cp.cuda.runtime.getDeviceProperties(0)
            name = props.get("name", "NVIDIA CUDA GPU")
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            info.update({"cuda_available": True, "device": str(name),
                         "memory_total_bytes": int(total_b),
                         "memory_free_bytes": int(free_b)})
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


_SM19_UNIVERSE_CUDA_SOURCE = r'''
extern "C" {
__device__ __forceinline__ float sm19_clamp(float x, float a, float b) { return fminf(b, fmaxf(a, x)); }
__device__ __forceinline__ float sm19_dot3(float ax,float ay,float az,float bx,float by,float bz) { return ax*bx+ay*by+az*bz; }
__device__ __forceinline__ unsigned int sm19_hash_u(unsigned int x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
__device__ __forceinline__ float sm19_hash01(int x, int y) {
    unsigned int h = sm19_hash_u((unsigned int)x * 0x9e3779b9u ^ (unsigned int)y * 0x85ebca6bu ^ 0xc2b2ae35u);
    return (float)(h & 0x00ffffffu) / 16777216.0f;
}
__device__ void sm19_sky(float dx,float dy,float dz,float *rr,float *gg,float *bb) {
    float lon = atan2f(dx, dz), lat = asinf(sm19_clamp(dy,-1.0f,1.0f));
    float gx = lon * 900.0f + 0.5f, gy = lat * 520.0f + 0.5f;
    int ix=(int)floorf(gx), iy=(int)floorf(gy);
    float fx=gx-floorf(gx), fy=gy-floorf(gy);
    float h=sm19_hash01(ix,iy), sx=sm19_hash01(ix+17,iy-31), sy=sm19_hash01(ix-41,iy+7);
    float dxs=fx-sx, dys=fy-sy;
    float star=0.0f;
    if (h > 0.982f && dxs*dxs+dys*dys < 0.025f) star=0.35f+0.65f*sm19_hash01(ix+8,iy+23);
    float band=expf(-fabsf(lat+0.10f)*4.0f);
    *rr=0.0020f+0.0070f*band+star;
    *gg=0.0030f+0.0060f*band+star*(0.88f+0.12f*sx);
    *bb=0.0100f+0.0180f*band+star*(0.86f+0.14f*sy);
}
__device__ void sm19_rhs(const float *s, float *d) {
    float x=s[0], y=s[1], z=s[2], vx=s[3], vy=s[4], vz=s[5];
    float r=sqrtf(x*x+y*y+z*z);
    r=fmaxf(r,0.5005f);
    float a=0.5f/r;
    float dln=-3.0f*a/(r*(1.0f+a))-a/(r*fmaxf(1.0f-a,1.0e-5f));
    float gx=dln*x/r, gy=dln*y/r, gz=dln*z/r;
    float along=gx*vx+gy*vy+gz*vz;
    d[0]=vx; d[1]=vy; d[2]=vz;
    d[3]=gx-along*vx; d[4]=gy-along*vy; d[5]=gz-along*vz;
}
__device__ void sm19_rk4(float *s, float h) {
    float k1[6],k2[6],k3[6],k4[6],q[6];
    sm19_rhs(s,k1);
    for(int j=0;j<6;j++) q[j]=s[j]+0.5f*h*k1[j]; sm19_rhs(q,k2);
    for(int j=0;j<6;j++) q[j]=s[j]+0.5f*h*k2[j]; sm19_rhs(q,k3);
    for(int j=0;j<6;j++) q[j]=s[j]+h*k3[j]; sm19_rhs(q,k4);
    for(int j=0;j<6;j++) s[j]+=h*(k1[j]+2.0f*k2[j]+2.0f*k3[j]+k4[j])/6.0f;
    float vn=sqrtf(s[3]*s[3]+s[4]*s[4]+s[5]*s[5]);
    if(vn>1.0e-12f){s[3]/=vn;s[4]/=vn;s[5]/=vn;}
}
__device__ void sm19_temp_rgb(float kelvin,float *r,float *g,float *b) {
    float t=sm19_clamp(kelvin,1000.0f,40000.0f)/100.0f;
    float rr,gg,bb;
    if(t<=66.0f){rr=1.0f;gg=sm19_clamp(0.39008158f*logf(fmaxf(t,1.0f))-0.63184144f,0.0f,1.0f);
      bb=(t<=19.0f)?0.0f:sm19_clamp(0.54320679f*logf(fmaxf(t-10.0f,1.0f))-1.19625409f,0.0f,1.0f);}
    else {rr=sm19_clamp(1.29293619f*powf(t-60.0f,-0.13320476f),0.0f,1.0f);
      gg=sm19_clamp(1.12989086f*powf(t-60.0f,-0.07551485f),0.0f,1.0f);bb=1.0f;}
    *r=rr;*g=gg;*b=bb;
}
__device__ void sm19_texture(const unsigned char *tex,int tw,int th,float nx,float ny,float nz,float rot,float *r,float *g,float *b) {
    float u=atan2f(ny,nx)*0.15915494309f+0.5f+rot*0.15915494309f; u-=floorf(u);
    float v=acosf(sm19_clamp(nz,-1.0f,1.0f))*0.31830988618f;
    int ix=((int)(u*(float)tw))%tw, iy=min(th-1,max(0,(int)(v*(float)th)));
    int p=(iy*tw+ix)*3; *r=(float)tex[p]/255.0f;*g=(float)tex[p+1]/255.0f;*b=(float)tex[p+2]/255.0f;
}
__device__ void sm19_write(unsigned char *out,int idx,float r,float g,float b,float exposure) {
    r=1.0f-expf(-fmaxf(r,0.0f)*exposure);g=1.0f-expf(-fmaxf(g,0.0f)*exposure);b=1.0f-expf(-fmaxf(b,0.0f)*exposure);
    r=powf(sm19_clamp(r,0.0f,1.0f),0.45454545f);g=powf(sm19_clamp(g,0.0f,1.0f),0.45454545f);b=powf(sm19_clamp(b,0.0f,1.0f),0.45454545f);
    out[3*idx]=(unsigned char)(255.0f*r);out[3*idx+1]=(unsigned char)(255.0f*g);out[3*idx+2]=(unsigned char)(255.0f*b);
}
__global__ void sm19_universe_render(unsigned char *out, const unsigned char *tex, int tw, int th,
 int width,int height,int mode,int surface_style,int use_texture,int rings,int max_steps,
 float tan_half_fov,float camera_distance,float ray_step,float rin,float rout,float exposure,
 float inclination,float radius,float temperature,float cr,float cg,float cb,float rotation,float ring_tilt,
 float hotspot_amp,float phase) {
    int idx=(int)(blockDim.x*blockIdx.x+threadIdx.x); int n=width*height; if(idx>=n)return;
    int ix=idx%width, iy=idx/width;
    float aspect=(float)width/(float)height;
    float sx=(2.0f*((float)ix+0.5f)/(float)width-1.0f)*aspect*tan_half_fov;
    float sy=(1.0f-2.0f*((float)iy+0.5f)/(float)height)*tan_half_fov;
    float inv=rsqrtf(sx*sx+sy*sy+1.0f), dx=sx*inv,dy=sy*inv,dz=-inv;
    float skyR,skyG,skyB; sm19_sky(dx,dy,dz,&skyR,&skyG,&skyB);
    float R=0.0f,G=0.0f,B=0.0f;
    if(mode==0) {
        float state[6]={0.0f,0.0f,camera_distance,dx,dy,dz};
        float nx=sinf(inclination), ny=0.0f, nz=cosf(inclination);
        float prev_plane=nx*state[0]+ny*state[1]+nz*state[2];
        float sumR=0.0f,sumG=0.0f,sumB=0.0f;
        int captured=0,escaped=0;
        for(int it=0;it<max_steps;it++) {
            float x0=state[0],y0=state[1],z0=state[2],vx0=state[3],vy0=state[4],vz0=state[5];
            float rho=sqrtf(x0*x0+y0*y0+z0*z0);
            if(rho<=0.505f){captured=1;break;}
            if(rho>camera_distance*1.015f && (x0*vx0+y0*vy0+z0*vz0)>0.0f){escaped=1;break;}
            float h=ray_step;
            if(rho<3.0f) h=fminf(h,fmaxf(0.0010f,0.025f*(rho-0.5f)));
            float oldx=x0,oldy=y0,oldz=z0;
            sm19_rk4(state,h);
            float plane_now=nx*state[0]+ny*state[1]+nz*state[2];
            if((prev_plane>0.0f && plane_now<=0.0f)||(prev_plane<0.0f && plane_now>=0.0f)) {
                float denom=prev_plane-plane_now;
                float f=(fabsf(denom)>1.0e-12f)?sm19_clamp(prev_plane/denom,0.0f,1.0f):0.5f;
                float px=oldx+(state[0]-oldx)*f, py=oldy+(state[1]-oldy)*f, pz=oldz+(state[2]-oldz)*f;
                float rhoi=sqrtf(px*px+py*py+pz*pz);
                if(rhoi>0.5005f) {
                    float areal=rhoi*powf(1.0f+0.5f/rhoi,2.0f);
                    if(areal>=rin && areal<=rout) {
                        float tx=ny*pz-nz*py, ty=nz*px-nx*pz, tz=nx*py-ny*px;
                        float tn=sqrtf(tx*tx+ty*ty+tz*tz); if(tn>1.0e-10f){tx/=tn;ty/=tn;tz/=tn;}
                        float mu=-(state[3]*tx+state[4]*ty+state[5]*tz);
                        float beta=fminf(0.7f,sqrtf(1.0f/fmaxf(areal-2.0f,1.0e-3f)));
                        float grav=sqrtf(fmaxf(1.0f-3.0f/areal,0.0f));
                        float g=grav/fmaxf(1.0f-beta*mu,0.10f);
                        float thermal=powf(rin/areal,0.75f)*g;
                        float er=sm19_clamp(2.6f*thermal-0.25f,0.0f,1.0f);
                        float eg=sm19_clamp(2.2f*thermal-0.80f,0.0f,1.0f);
                        float eb=sm19_clamp(3.0f*thermal-1.80f,0.0f,1.0f);
                        float dp=atan2f(py, px*nz - pz*nx);
                        float hot=1.0f+hotspot_amp*cosf(dp-phase);
                        float emiss=powf(rin/areal,3.0f)*powf(g,4.0f)*hot*7.0f;
                        sumR+=emiss*er;sumG+=emiss*eg;sumB+=emiss*eb;
                    }
                }
            }
            prev_plane=plane_now;
        }
        float br=0.0f,bg=0.0f,bb=0.0f;
        if(escaped) {
            float pr=sqrtf(state[0]*state[0]+state[1]*state[1]+state[2]*state[2]);
            if(pr>1.0e-6f) sm19_sky(state[0]/pr,state[1]/pr,state[2]/pr,&br,&bg,&bb);
        } else if(!captured && max_steps>0) { sm19_sky(state[3],state[4],state[5],&br,&bg,&bb); }
        R=sumR+br;G=sumG+bg;B=sumB+bb;
    } else if(mode==8 || mode==9 || mode==10) {
        float volR=(mode==8?2.2f:(mode==9?1.8f:1.25f))*radius;
        float b= camera_distance*dz;
        float cc=camera_distance*camera_distance-volR*volR;
        float disc=b*b-cc;
        if(disc>0.0f) {
            float root=sqrtf(disc), t0=fmaxf(0.0f,-b-root), t1=-b+root;
            float accumR=0.0f,accumG=0.0f,accumB=0.0f;
            const int S=64; float dt=(t1-t0)/(float)S;
            float ci=cosf(inclination),si=sinf(inclination),rot=rotation*0.01745329252f;
            for(int j=0;j<S;j++) {
                float t=t0+((float)j+0.5f)*dt;
                float x=dx*t,y=dy*t,z=camera_distance+dz*t;
                float xr=x*cosf(rot)+y*sinf(rot), yr=-x*sinf(rot)+y*cosf(rot);
                float xl=xr*ci+z*si, zl=-xr*si+z*ci;
                float rad=sqrtf(xl*xl+yr*yr);
                float den=0.0f,rr=0.5f,gg=0.28f,bl=0.95f;
                if(mode==8) {
                    float vert=fabsf(zl)/(0.07f*radius+1.0e-6f);
                    float armang=atan2f(yr,xl)-1.7f*logf(fmaxf(rad/radius,0.04f));
                    float arms=0.20f+0.80f*powf(0.5f+0.5f*cosf(2.5f*armang),6.0f);
                    den=expf(-rad/(0.45f*radius+1e-6f))*expf(-vert)*arms;
                    float core=expf(-(x*x+y*y+z*z)/(0.055f*radius*radius+1e-6f));
                    rr=0.42f+0.55f*core;gg=0.30f+0.48f*core;bl=0.62f+0.32f*core;
                } else if(mode==9) {
                    float rr3=sqrtf(x*x+y*y+z*z)/(radius+1e-6f);
                    float turbulence=0.35f+0.65f*fabsf(sinf(3.8f*x/radius+1.2f*sinf(2.0f*y/radius))*cosf(4.2f*z/radius-2.5f*y/radius));
                    den=expf(-2.7f*rr3*rr3)*turbulence;
                    rr=0.54f+0.25f*sinf(1.5f*x/radius);gg=0.12f+0.18f*turbulence;bl=0.55f+0.35f*turbulence;
                } else {
                    float rr3=sqrtf(x*x+y*y+z*z)/(radius+1e-6f);
                    den=expf(-3.5f*rr3)*0.25f;
                    float speck=sm19_hash01((int)(x*211.0f),(int)(y*211.0f));
                    if(speck>0.993f) den+=0.6f;
                    rr=0.75f;gg=0.72f;bl=0.62f;
                }
                float alpha=1.0f-expf(-fmaxf(den,0.0f)*dt/(radius+1e-6f)*0.9f);
                accumR+=(1.0f-(accumR>0.999f?1.0f:0.0f))*alpha*rr;
                accumG+=(1.0f-(accumG>0.999f?1.0f:0.0f))*alpha*gg;
                accumB+=(1.0f-(accumB>0.999f?1.0f:0.0f))*alpha*bl;
            }
            R=accumR;G=accumG;B=accumB;
        }
        R+=skyR*0.20f;G+=skyG*0.20f;B+=skyB*0.20f;
    } else {
        float hitT=1.0e30f, hx=0,hy=0,hz=0,hnx=0,hny=0,hnz=0; int hit=0, which=0;
        float orb=rotation*0.01745329252f;
        int sphereCount=(mode==11)?2:1;
        for(int si=0;si<sphereCount;si++) {
            float cx=0.0f,cy=0.0f,cz=0.0f,sr=radius;
            if(mode==11) {float sign=(si==0?-1.0f:1.0f);cx=sign*1.15f*radius*cosf(orb);cy=sign*1.15f*radius*sinf(orb);sr=0.78f*radius;}
            float ox=-cx,oy=-cy,oz=camera_distance-cz;
            float qb=ox*dx+oy*dy+oz*dz,qc=ox*ox+oy*oy+oz*oz-sr*sr;
            float qdisc=qb*qb-qc;
            if(qdisc>=0.0f) {
                float tt=-qb-sqrtf(qdisc);
                if(tt>0.0f && tt<hitT) {float lx=ox+tt*dx,ly=oy+tt*dy,lz=oz+tt*dz;hitT=tt;hx=lx+cx;hy=ly+cy;hz=lz+cz;hnx=lx/sr;hny=ly/sr;hnz=lz/sr;hit=1;which=si;}
            }
        }
        float ringT=1.0e30f,ringR=0.0f;
        if(rings && (mode==2 || mode==3 || mode==12)) {
            float rt=ring_tilt*0.01745329252f,nrx=sinf(rt),nry=0.0f,nrz=cosf(rt);
            float den=nrx*dx+nry*dy+nrz*dz;
            if(fabsf(den)>1.0e-6f) {
                ringT=-(nrz*camera_distance)/den;
                if(ringT>0.0f) {float rx=ringT*dx,ry=ringT*dy,rz=camera_distance+ringT*dz;
                    float proj=rx*nrx+ry*nry+rz*nrz;rx-=proj*nrx;ry-=proj*nry;rz-=proj*nrz;
                    ringR=sqrtf(rx*rx+ry*ry+rz*rz);
                    if(ringR<1.25f*radius || ringR>2.25f*radius) ringT=1.0e30f;
                }
            }
        }
        int ringFront=(ringT<hitT);
        if(ringFront) {
            float bands=0.45f+0.25f*sinf(ringR*31.0f/radius)+0.18f*sinf(ringR*73.0f/radius);
            R=0.48f*bands;G=0.38f*bands;B=0.22f*bands;
        } else if(hit) {
            float nr=sqrtf(hnx*hnx+hny*hny+hnz*hnz);hnx/=fmaxf(nr,1.0e-6f);hny/=fmaxf(nr,1.0e-6f);hnz/=fmaxf(nr,1.0e-6f);
            float sr=cr,sg=cg,sb=cb;
            if(use_texture) sm19_texture(tex,tw,th,hnx,hny,hnz,rotation,&sr,&sg,&sb);
            else if(mode==1 || mode==5 || mode==6) sm19_temp_rgb(temperature,&sr,&sg,&sb);
            else if(mode==2 || mode==3) {
                float lat=asinf(sm19_clamp(hny,-1.0f,1.0f));
                float lon=atan2f(hnz,hnx)+rotation*0.01745329252f;
                float bands=0.78f+0.22f*sinf(11.0f*lat+2.0f*sinf(3.0f*lon));
                float clouds=0.80f+0.20f*sinf(5.0f*lon+9.0f*lat)*cosf(7.0f*lat-3.0f*lon);
                sr*=bands*clouds;sg*=bands*clouds;sb*=bands*clouds;
                if(mode==3) {float crat=0.90f+0.10f*sinf(21.0f*lon+17.0f*lat)*sinf(23.0f*lat);sr*=crat;sg*=crat;sb*=crat;}
            } else if(mode==4) {
                float rock=0.68f+0.18f*sinf(23.0f*hnx+11.0f*hny)*cosf(18.0f*hnz-5.0f*hny);
                sr*=rock;sg*=rock;sb*=rock;
            }
            float diffuse=fmaxf(0.0f,sm19_dot3(hnx,hny,hnz,0.45f,0.58f,0.68f)/0.985f);
            float shade=(mode==1 || mode==5 || mode==6)?(0.68f+0.50f*(0.5f+0.5f*sinf(hnx*19.0f+hny*11.0f))):(0.12f+0.88f*diffuse);
            float limb=powf(1.0f-fabsf(dz*hnz+dx*hnx+dy*hny),3.0f);
            if(mode==5){shade*=1.2f;R=sr*shade+0.30f*limb;G=sg*shade+0.38f*limb;B=sb*shade+0.75f*limb;}
            else if(mode==1 || mode==6){R=sr*shade;G=sg*shade;B=sb*shade;}
            else {R=sr*shade+0.015f*limb;G=sg*shade+0.025f*limb;B=sb*shade+0.06f*limb;}
            if(mode==7) {float coma=0.10f*expf(-(hx*hx+hy*hy+hz*hz)/(4.0f*radius*radius));R+=0.30f*coma;G+=0.55f*coma;B+=0.62f*coma;}
        } else {
            R=skyR;G=skyG;B=skyB;
            if(mode==7) {
                float tclosest=-(camera_distance*dz);
                float px=dx*tclosest,py=dy*tclosest,pz=camera_distance+dz*tclosest;
                float dist=sqrtf(py*py+pz*pz);
                if(px>radius && px<6.0f*radius) {float dens=expf(-dist*dist/(0.20f*radius*radius+1e-6f))*expf(-(px-radius)/(3.0f*radius));R+=0.10f*dens;G+=0.28f*dens;B+=0.38f*dens;}
            }
        }
    }
    sm19_write(out,idx,R,G,B,exposure);
}
}'''


def _sm19_get_cupy_kernel(cp):
    """Compile/cache the one-file CUDA renderer lazily on the active Colab GPU."""
    global _SM19_UNIVERSE_KERNEL_CACHE
    try:
        cache = _SM19_UNIVERSE_KERNEL_CACHE
    except NameError:
        cache = {}
        _SM19_UNIVERSE_KERNEL_CACHE = cache
    key = int(cp.cuda.Device().id)
    if key not in cache:
        cache[key] = cp.RawKernel(_SM19_UNIVERSE_CUDA_SOURCE, "sm19_universe_render", options=("--std=c++11",))
    return cache[key]


def _sm19_universe_normalize_body(body_type):
    key = str(body_type).strip().lower().replace("-", "_")
    key = _SM19_UNIVERSE_BODY_ALIASES.get(key, key)
    if key not in _SM19_UNIVERSE_BODY_MODES:
        available = ", ".join(_SM19_UNIVERSE_BODY_MODES)
        raise ValueError(f"Unknown body_type={body_type!r}. Supported types: {available}")
    return key, _SM19_UNIVERSE_BODY_MODES[key]


def _sm19_universe_cpu_frame(body_type, width, height, *, inclination_deg=70.0,
                             disk_outer_radius_rg=25.0, camera_distance=None,
                             field_of_view_deg=48.0, body_radius=1.0,
                             body_color=(0.24,0.48,0.82), temperature_k=5778.0,
                             rotation_deg=0.0, rings=False, ring_tilt_deg=25.0,
                             mass_solar=6.5e9, ray_steps=260, exposure=1.5,
                             texture_path=None, frame_phase=0.0):
    """CPU fallback. BH frames reuse SM19's existing CPU ray tracer; other bodies use NumPy ray/surface shaders."""
    import numpy as _np
    from pathlib import Path as _Path
    h, w = int(height), int(width)
    typ, mode = _sm19_universe_normalize_body(body_type)
    yy, xx = _np.mgrid[0:h, 0:w].astype(_np.float32)
    tanf = _np.tan(_np.deg2rad(float(field_of_view_deg))*0.5)
    asp = w / max(h,1)
    sx=(2*(xx+0.5)/w-1)*asp*tanf
    sy=(1-2*(yy+0.5)/h)*tanf
    dn=_np.sqrt(sx*sx+sy*sy+1)
    dx,dy,dz=sx/dn,sy/dn,-1/dn
    rng=_np.random.default_rng(1947)
    sky=_np.zeros((h,w,3),dtype=_np.float32)
    sky[...,0]=0.8;sky[...,1]=1.4;sky[...,2]=3.5
    stars=rng.random((h,w))>0.996
    starv=rng.uniform(90,255,(h,w,1)).astype(_np.float32)
    sky += stars[...,None]*starv
    out=_np.clip(sky,0,255).astype(_np.uint8)
    if typ == "black_hole":
        state=_trace_schwarzschild_disk(mass_solar=mass_solar,width=w,height=h,
              inclination_deg=float(_np.clip(inclination_deg,5.0,89.0)),field_height_rg=36.0,
              outer_radius_rg=float(disk_outer_radius_rg),steps=max(80,int(ray_steps)),
              eddington_ratio=0.03,radiative_efficiency=0.1)
        mask=state["disk_mask"]
        rgb=_blackbody_disk_rgb(state["temperature_K"],state["g_factor"],mask)
        out[mask]=rgb[mask]
        out[state["shadow_mask"]]=0
        if MATPLOTLIB_AVAILABLE:
            # A subtle blurred glow is only a display effect; ray/disk calculations remain SM19's CPU model.
            out=_blur_rgb_fast(out, radius=2)
        return out
    radius=max(float(body_radius),1e-5)
    cam=float(camera_distance) if camera_distance is not None else (4.6*radius if mode not in (8,9,10) else 5.0*radius)
    ox,oy,oz=0.0,0.0,cam
    if mode in (8,9,10):
        # Bounded volumetric fallback visualization (CPU); GPU mode uses volume ray integration.
        ci,si=_np.cos(_np.deg2rad(inclination_deg)),_np.sin(_np.deg2rad(inclination_deg))
        u=dx*cam;v=dy*cam;z=cam+dz*cam
        xr=u*ci+z*si;zr=-u*si+z*ci
        rad=_np.sqrt(xr*xr+v*v)/radius;vert=_np.abs(zr)/radius
        if mode==8:
            arm=_np.cos(2.5*(_np.arctan2(v,xr)-1.7*_np.log(_np.maximum(rad,.05))))
            den=_np.exp(-rad/0.48)*_np.exp(-vert/.10)*(0.2+0.8*(0.5+0.5*arm)**6)
            col=_np.stack([1.0*den,0.55*den,0.28*den],axis=-1)
        elif mode==9:
            den=_np.exp(-1.8*(rad*rad+vert*vert))*(0.35+0.65*_np.abs(_np.sin(7*xr/radius)*_np.cos(8*v/radius)))
            col=_np.stack([0.55*den,0.18*den,0.88*den],axis=-1)
        else:
            den=_np.exp(-rad/0.8-vert*vert)*0.4
            col=_np.stack([0.8*den,0.74*den,0.62*den],axis=-1)
        out=_np.clip(col*255+sky*0.2,0,255).astype(_np.uint8)
        return out
    # CPU surface shader, using ray/sphere intersection in vectorized NumPy.
    centers=[(0.0,0.0,0.0,radius)]
    if typ=="binary_star":
        ph=_np.deg2rad(rotation_deg+frame_phase*360.0)
        centers=[(-1.15*radius*_np.cos(ph),-1.15*radius*_np.sin(ph),0,.78*radius),
                 (1.15*radius*_np.cos(ph),1.15*radius*_np.sin(ph),0,.78*radius)]
    best=_np.full((h,w),_np.inf,dtype=_np.float32); best_hit=_np.zeros((h,w),bool)
    bestx=_np.zeros((h,w),dtype=_np.float32);besty=bestx.copy();bestz=bestx.copy();bestr=bestx.copy()
    for cx,cy,cz,sr in centers:
        qb=(ox-cx)*dx+(oy-cy)*dy+(oz-cz)*dz
        qc=(ox-cx)**2+(oy-cy)**2+(oz-cz)**2-sr*sr
        disc=qb*qb-qc; good=disc>=0
        t=-qb-_np.sqrt(_np.maximum(disc,0))
        good &= (t>0)&(t<best)
        px=(ox-cx)+t*dx;py=(oy-cy)+t*dy;pz=(oz-cz)+t*dz
        best[good]=t[good];best_hit|=good
        bestx[good]=px[good]/sr;besty[good]=py[good]/sr;bestz[good]=pz[good]/sr;bestr[good]=sr
    tex=None
    if texture_path:
        try:
            from PIL import Image as _Image
            tex=_np.asarray(_Image.open(texture_path).convert("RGB"),dtype=_np.uint8)
        except Exception as exc:
            raise ValueError(f"Could not load texture_path={texture_path!r}: {exc}") from exc
    if _np.any(best_hit):
        nx,ny,nz=bestx,besty,bestz
        br,bg,bb=[float(_np.clip(v,0,1)) for v in body_color]
        if tex is not None:
            u=(_np.arctan2(ny,nx)/(2*_np.pi)+0.5+rotation_deg/360.0)%1.0
            v=_np.arccos(_np.clip(nz,-1,1))/_np.pi
            tx=(u*tex.shape[1]).astype(int)%tex.shape[1];ty=_np.clip((v*tex.shape[0]).astype(int),0,tex.shape[0]-1)
            surf=tex[ty,tx].astype(_np.float32)/255.0
        elif typ in ("star","neutron_star","white_dwarf"):
            # Planck-derived colour from SM19's own helper (the one autonomous_physics_image uses). The previous code
            # multiplied a 3-sample Planck ratio by an ad-hoc blue/orange tint, which rendered a 5778 K Sun pale cyan.
            star_rgb=_blackbody_rgb_from_planck(_np.array([[float(temperature_k)]]))[0,0]
            surf=_np.broadcast_to(star_rgb,(h,w,3)).astype(_np.float32)
        else:
            # Longitude about the polar (+y) axis is atan2(nz, nx), exactly as in the CUDA kernel. The old
            # atan2(ny, nx) ignored depth, which is what produced the pinched, front=back pattern.
            lon=_np.arctan2(nz,nx)+_np.deg2rad(rotation_deg)
            lat=_np.arcsin(_np.clip(ny,-1,1))
            pattern=0.80+0.20*_np.sin(11*lat+2*_np.sin(3*lon))
            if typ=="moon": pattern*=0.90+0.10*_np.sin(21*lon+17*lat)*_np.sin(23*lat)
            if typ=="asteroid": pattern*=0.68+0.18*_np.sin(23*nx+11*ny)*_np.cos(18*nz-5*ny)
            surf=_np.stack([br*pattern,bg*pattern,bb*pattern],axis=-1)
        light=_np.array([0.45,0.58,0.68],dtype=_np.float32);light/= _np.linalg.norm(light)
        diffuse=_np.maximum(0,nx*light[0]+ny*light[1]+nz*light[2])
        if typ in ("star","neutron_star","white_dwarf"):
            shade=0.7+0.3*(0.5+0.5*_np.sin(nx*19+ny*11))
        else: shade=0.12+0.88*diffuse
        rendered=_np.clip(surf*shade[...,None]*255,0,255).astype(_np.uint8)
        out[best_hit]=rendered[best_hit]
    if rings and typ in ("planet","moon","custom"):
        rt=_np.deg2rad(ring_tilt_deg); nring=_np.array([_np.sin(rt),0.0,_np.cos(rt)])
        den=dx*nring[0]+dz*nring[2]
        good=_np.abs(den)>1e-6
        t=_np.where(good,-cam*nring[2]/den,-1)
        rx=t*dx;ry=t*dy;rz=cam+t*dz;proj=rx*nring[0]+rz*nring[2]
        rx-=proj*nring[0];rz-=proj*nring[2]
        rr=_np.sqrt(rx*rx+ry*ry+rz*rz)
        mask=good&(t>0)&(rr>=1.25*radius)&(rr<=2.25*radius)&(t<best)
        bands=(0.45+0.25*_np.sin(rr*31/radius)+0.18*_np.sin(rr*73/radius))
        ring_rgb=_np.stack([0.48*bands,0.38*bands,0.22*bands],axis=-1)
        out[mask]=_np.clip(ring_rgb[mask]*255,0,255).astype(_np.uint8)
    return out


def render_universe_body_image(output_path=None, body_type="black_hole", width=640, height=360,
        *, use_gpu=True, require_gpu=False, mass_solar=6.5e9, distance_mpc=16.8,
        inclination_deg=70.0, disk_outer_radius_rg=25.0, camera_distance=None,
        field_of_view_deg=48.0, body_radius=1.0, body_color=(0.24,0.48,0.82),
        temperature_k=5778.0, rotation_deg=0.0, rings=False, ring_tilt_deg=25.0,
        texture_path=None, surface_style="procedural", ray_step=0.06, max_steps=None,
        ray_steps=260, exposure=1.5, hotspot_amplitude=0.15, frame_phase=0.0,
        return_image=True):
    """Render one celestial body. CuPy CUDA path includes Schwarzschild optical-metric ray tracing.

    Supported types: black_hole, star, planet, moon, asteroid, comet, neutron_star,
    white_dwarf, galaxy, nebula, star_cluster, binary_star, custom. Spherical bodies
    can use an equirectangular RGB texture via texture_path. Without a texture, surfaces
    are procedural visual models, not measured images or detailed fluid simulations.

    In black-hole mode, ray paths are integrated in isotropic Schwarzschild coordinates
    using the optical refractive index n=(1+1/(2 rho))^3/(1-1/(2 rho)) and RK4. The
    emitting disk is a simplified optically thin, circular-orbit model with an approximate
    relativistic g-factor. This is not Kerr/rotating-BH GRMHD or full radiative transfer.
    """
    import os as _os
    from pathlib import Path as _Path
    import numpy as _np
    typ, mode = _sm19_universe_normalize_body(body_type)
    width,height=int(width),int(height)
    if width<16 or height<16: raise ValueError("width and height must both be >=16")
    if not 0.1<float(field_of_view_deg)<170: raise ValueError("field_of_view_deg must be between 0.1 and 170")
    if body_radius<=0: raise ValueError("body_radius must be positive")
    if len(body_color)!=3: raise ValueError("body_color must be an RGB triple in [0,1]")
    if typ=="black_hole":
        if camera_distance is None: camera_distance=34.0
        if camera_distance<=float(disk_outer_radius_rg): camera_distance=float(disk_outer_radius_rg)*1.35
    elif camera_distance is None:
        camera_distance=(4.6 if mode not in (8,9,10) else 5.0)*float(body_radius)
    camera_distance=float(camera_distance)
    if max_steps is None:
        max_steps=int(min(8000,max(500,2.15*camera_distance/max(float(ray_step),0.004)+500)))
    max_steps=int(max_steps)
    if not 1<=max_steps<=20000: raise ValueError("max_steps must be in [1, 20000]")
    gpu_info=sm19_gpu_status() if use_gpu else {"cuda_available":False,"device":None,"error":"GPU disabled by caller"}
    backend="numpy_cpu"
    rgb=None
    texture_cpu=None
    if use_gpu and gpu_info.get("cuda_available"):
        try:
            import cupy as cp
            from PIL import Image as _Image
            if texture_path:
                texture_cpu=_np.asarray(_Image.open(texture_path).convert("RGB"),dtype=_np.uint8)
            else:
                texture_cpu=_np.asarray([[[_np.uint8(_np.clip(body_color[0],0,1)*255),_np.uint8(_np.clip(body_color[1],0,1)*255),_np.uint8(_np.clip(body_color[2],0,1)*255)]]],dtype=_np.uint8).reshape(1,1,3)
            tex_gpu=cp.asarray(texture_cpu.reshape(-1),dtype=cp.uint8)
            out_gpu=cp.empty((height,width,3),dtype=cp.uint8)
            kernel=_sm19_get_cupy_kernel(cp)
            style=1 if texture_path else (0 if str(surface_style).lower()=="procedural" else 2)
            args=(out_gpu,tex_gpu,_np.int32(texture_cpu.shape[1]),_np.int32(texture_cpu.shape[0]),
                  _np.int32(width),_np.int32(height),_np.int32(mode),_np.int32(style),_np.int32(bool(texture_path)),
                  _np.int32(bool(rings)),_np.int32(max_steps),_np.float32(_np.tan(_np.deg2rad(field_of_view_deg)*0.5)),
                  _np.float32(camera_distance),_np.float32(max(float(ray_step),0.001)),_np.float32(6.0),
                  _np.float32(disk_outer_radius_rg),_np.float32(exposure),_np.float32(_np.deg2rad(_np.clip(inclination_deg,0.0,89.9))),
                  _np.float32(body_radius),_np.float32(temperature_k),_np.float32(body_color[0]),_np.float32(body_color[1]),
                  _np.float32(body_color[2]),_np.float32(rotation_deg),_np.float32(ring_tilt_deg),
                  _np.float32(hotspot_amplitude),_np.float32(2.0*_np.pi*frame_phase))
            threads=128; blocks=(width*height+threads-1)//threads
            kernel((blocks,),(threads,),args)
            cp.cuda.Stream.null.synchronize()
            rgb=cp.asnumpy(out_gpu)
            backend=f"cupy_cuda:{gpu_info.get('device','GPU')}"
        except Exception as exc:
            if require_gpu:
                raise RuntimeError(f"GPU rendering failed: {type(exc).__name__}: {exc}") from exc
            gpu_info["render_error"]=f"{type(exc).__name__}: {exc}"
    elif require_gpu:
        raise RuntimeError(f"CUDA/CuPy GPU required but unavailable: {gpu_info}")
    if rgb is None:
        rgb=_sm19_universe_cpu_frame(typ,width,height,inclination_deg=inclination_deg,
             disk_outer_radius_rg=disk_outer_radius_rg,camera_distance=camera_distance,
             field_of_view_deg=field_of_view_deg,body_radius=body_radius,body_color=body_color,
             temperature_k=temperature_k,rotation_deg=rotation_deg,rings=rings,
             ring_tilt_deg=ring_tilt_deg,mass_solar=mass_solar,ray_steps=ray_steps,
             exposure=exposure,texture_path=texture_path,frame_phase=frame_phase)
        backend="sm19_numpy_cpu_fallback" if typ=="black_hole" else "numpy_cpu_fallback"
    path=None
    if output_path is not None:
        path=_Path(output_path).expanduser()
        if not path.suffix: path=path.with_suffix(".png")
        path.parent.mkdir(parents=True,exist_ok=True)
        from PIL import Image as _Image
        _Image.fromarray(_np.asarray(rgb,dtype=_np.uint8),mode="RGB").save(path)
        path=str(path.resolve())
    result={"status":"success","mode":"universe_body_image","body_type":typ,
            "width":width,"height":height,"backend":backend,"gpu":gpu_info,
            "path":path,"mass_solar":float(mass_solar) if typ=="black_hole" else None,
            "distance_mpc":float(distance_mpc) if typ=="black_hole" else None,
            "gravitational_model":"Schwarzschild isotropic optical metric + RK4" if typ=="black_hole" and backend.startswith("cupy_cuda") else ("existing SM19 CPU thin-disk tracer" if typ=="black_hole" else "procedural surface/volume model"),
            "model_limitations":["Schwarzschild only; no Kerr spin, full GRMHD, absorption/scattering transfer, or measured object texture unless texture_path is supplied.",
                "Procedural non-black-hole bodies are visual models. Use a real texture/map and validated object parameters for a specific astronomical object."]}
    if return_image: result["image"]=rgb
    return result


def render_universe_body_video(output_path=None, body_type="black_hole",
        width=None,height=None,fps=None,frames=None,*,quality="preview",use_gpu=True,require_gpu=False,
        mass_solar=6.5e9,distance_mpc=16.8,inclination_deg=70.0,disk_outer_radius_rg=25.0,
        camera_distance=None,field_of_view_deg=48.0,body_radius=1.0,body_color=(0.24,0.48,0.82),
        temperature_k=5778.0,rotation_deg=0.0,rings=False,ring_tilt_deg=25.0,texture_path=None,
        ray_step=0.06,max_steps=None,ray_steps=260,exposure=1.5,hotspot_amplitude=0.15,
        animate=True):
    """Render an MP4 of a body or system using the same one-file renderer.

    Quality presets: preview (320x180, 12 fps, 24 frames), balanced (640x360, 20 fps, 48 frames),
    cinematic (1280x720, 24 fps, 96 frames). Explicit dimensions/frame arguments override presets.
    Black-hole frames animate a simple emissivity hot spot; surface bodies rotate their texture.
    """
    from pathlib import Path as _Path
    import numpy as _np
    try:
        import imageio.v2 as _imageio
    except Exception as exc:
        raise RuntimeError("MP4 output requires imageio and imageio-ffmpeg; run !pip -q install imageio imageio-ffmpeg") from exc
    profiles={"preview":(320,180,12,24),"balanced":(640,360,20,48),"cinematic":(1280,720,24,96)}
    q=str(quality).lower().strip()
    if q not in profiles: raise ValueError("quality must be preview, balanced, or cinematic")
    pw,ph,pfps,pframes=profiles[q]
    # `None` not accepted for public defaults; the documented default is preview,
    # while callers may pass any explicit width/height/fps/frame values.
    width=int(width if width is not None else pw);height=int(height if height is not None else ph)
    fps=int(fps if fps is not None else pfps);frames=int(frames if frames is not None else pframes)
    if (width<16 or height<16 or fps<1 or frames<1): raise ValueError("Invalid video dimensions, fps, or frame count")
    if output_path is None: output_path=_sm19_default_path("sm19_universe_body.mp4")
    out=_Path(output_path).expanduser()
    if out.suffix.lower()!=".mp4": out=out.with_suffix(".mp4")
    out.parent.mkdir(parents=True,exist_ok=True)
    render_kwargs=dict(use_gpu=use_gpu,require_gpu=require_gpu,mass_solar=mass_solar,distance_mpc=distance_mpc,
        inclination_deg=inclination_deg,disk_outer_radius_rg=disk_outer_radius_rg,camera_distance=camera_distance,
        field_of_view_deg=field_of_view_deg,body_radius=body_radius,body_color=body_color,temperature_k=temperature_k,
        rotation_deg=rotation_deg,rings=rings,ring_tilt_deg=ring_tilt_deg,texture_path=texture_path,
        ray_step=ray_step,max_steps=max_steps,ray_steps=ray_steps,exposure=exposure,hotspot_amplitude=hotspot_amplitude,
        return_image=True)
    gpu0=sm19_gpu_status() if use_gpu else {"cuda_available":False,"device":None}
    backend="cupy_cuda" if gpu0.get("cuda_available") else "cpu_fallback"
    try:
        with _imageio.get_writer(str(out),fps=fps,codec="libx264",quality=8,macro_block_size=1) as writer:
            for fi in range(frames):
                phase=fi/max(frames,1) if animate else 0.0
                kw=dict(render_kwargs)
                kw["frame_phase"]=phase
                if animate and _sm19_universe_normalize_body(body_type)[0] not in ("black_hole","galaxy","nebula","star_cluster"):
                    kw["rotation_deg"]=float(rotation_deg)+360.0*phase
                frame=render_universe_body_image(None,body_type,width,height,**kw)
                writer.append_data(frame["image"])
                backend=frame["backend"]
        return {"status":"success","path":str(out.resolve()),"body_type":_sm19_universe_normalize_body(body_type)[0],
                "width":width,"height":height,"fps":fps,"frames":frames,"duration_seconds":frames/fps,
                "backend":backend,"gpu":gpu0,"quality":q,
                "note":"This is a rendered visualization. The BH path uses Schwarzschild geodesics; non-BH bodies use procedural surface/volume shaders unless a texture is supplied."}
    except Exception:
        # Do not leave a misleading zero-byte MP4 behind after encoder/render failure.
        try:
            if out.exists() and out.stat().st_size==0: out.unlink()
        except Exception: pass
        raise



def sm19_gpu_self_test(output_dir=None, require_gpu=False):
    """Run small real image renders and report failures instead of claiming GPU success blindly.

    On a CUDA-enabled Colab runtime this compiles and executes the CuPy RawKernel.
    Without CUDA it checks the documented CPU fallback. Files are saved under output_dir.
    """
    import json as _json
    from pathlib import Path as _Path
    if output_dir is None: output_dir=_sm19_default_path("sm19_gpu_self_test")
    out=_Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    device=sm19_gpu_status()
    tests={}
    artifacts={}
    for body, name, extra in (
        ("planet","planet.png",{"body_type":"planet","rings":True}),
        ("black_hole","black_hole.png",{"body_type":"black_hole","ray_steps":120,
          "camera_distance":20.0,"disk_outer_radius_rg":14.0,"max_steps":900}),
    ):
        try:
            kwargs=dict(extra)
            kind=kwargs.pop("body_type")
            result=render_universe_body_image(str(out/name),kind,width=96,height=64,
                use_gpu=True,require_gpu=bool(require_gpu or device.get("cuda_available")),
                return_image=True,**kwargs)
            image=result["image"]
            ok=(image.shape==(64,96,3) and image.dtype==__import__("numpy").uint8 and
                int(image.max())>0 and _Path(result["path"]).is_file() and _Path(result["path"]).stat().st_size>100)
            tests[f"{body}_render_and_file"]={"passed":bool(ok),"backend":result["backend"],"path":result["path"]}
            artifacts[body]=result["path"]
        except Exception as exc:
            tests[f"{body}_render_and_file"]={"passed":False,"error":f"{type(exc).__name__}: {exc}"}
    report={"status":"success" if all(v.get("passed",False) for v in tests.values()) else "failed",
            "cuda":device,"tests":tests,"artifacts":artifacts,
            "note":"A GPU pass is reported only if a CUDA device was actually detected and the CUDA renderer ran. CPU fallback tests do not validate CUDA compilation."}
    (out/"self_test_report.json").write_text(_json.dumps(report,indent=2),encoding="utf-8")
    return report


def sm19_universe_body_examples():
    """Return copy/paste examples for Colab and a compact supported-object list."""
    return {
        "supported_body_types":list(_SM19_UNIVERSE_BODY_MODES),
        "colab_install":"!pip -q install cupy-cuda12x imageio imageio-ffmpeg pillow",
        "gpu_check":"print(sm19_gpu_status())",
        "black_hole_image":"render_universe_body_image('/content/black_hole.png', body_type='black_hole', width=640, height=360, require_gpu=True)",
        "planet_image":"render_universe_body_image('/content/planet.png', body_type='planet', texture_path='/content/earth_texture.jpg', rings=False, width=640, height=360)",
        "star_video":"render_universe_body_video('/content/star.mp4', body_type='star', temperature_k=5778, width=320, height=180, frames=24, fps=12)",
        "nebula_video":"render_universe_body_video('/content/nebula.mp4', body_type='nebula', body_radius=2.0, width=320, height=180, frames=24, fps=12)",
    }




# ============================================================================
# SM19 UNIVERSAL SCIENCE/DATA EXTENSION — ADDITIVE ONLY
# Original SM19 functions above are deliberately not replaced or monkey-patched.
# ============================================================================

SM19_EQUATION_CATALOG = {
    "photon_energy": {
        "equation": "E = h*c/lambda", "inputs": ["wavelength_m"],
        "output": "energy_J", "domain": "lambda > 0", "model": "Planck photon relation"},
    "frequency_from_wavelength": {
        "equation": "nu = c/lambda", "inputs": ["wavelength_m"],
        "output": "frequency_Hz", "domain": "lambda > 0", "model": "vacuum electromagnetic wave"},
    "planck_spectral_radiance": {
        "equation": "B_lambda = 2*h*c^2/lambda^5 / (exp(h*c/(lambda*k*T))-1)",
        "inputs": ["temperature_K", "wavelength_m"], "output": "W m^-3 sr^-1",
        "domain": "T > 0, lambda > 0", "model": "ideal blackbody in thermal equilibrium"},
    "wien_displacement": {
        "equation": "lambda_max = b/T", "inputs": ["temperature_K"],
        "output": "wavelength_m", "domain": "T > 0", "model": "ideal blackbody"},
    "stefan_boltzmann_flux": {
        "equation": "F = sigma*T^4", "inputs": ["temperature_K"],
        "output": "W m^-2", "domain": "T >= 0", "model": "blackbody surface"},
    "spherical_blackbody_luminosity": {
        "equation": "L = 4*pi*R^2*sigma*T^4", "inputs": ["radius_m", "temperature_K"],
        "output": "W", "domain": "R >= 0, T >= 0", "model": "uniform spherical blackbody"},
    "inverse_square_flux": {
        "equation": "F = L/(4*pi*d^2)", "inputs": ["luminosity_W", "distance_m"],
        "output": "W m^-2", "domain": "L >= 0, d > 0", "model": "isotropic source in transparent space"},
    "newtonian_surface_gravity": {
        "equation": "g = G*M/R^2", "inputs": ["mass_kg", "radius_m"],
        "output": "m s^-2", "domain": "M >= 0, R > 0", "model": "spherical Newtonian approximation"},
    "newtonian_escape_speed": {
        "equation": "v_escape = sqrt(2*G*M/R)", "inputs": ["mass_kg", "radius_m"],
        "output": "m s^-1", "domain": "M >= 0, R > 0", "model": "Newtonian; not valid as a relativistic speed prediction near compact objects"},
    "schwarzschild_radius": {
        "equation": "r_s = 2*G*M/c^2", "inputs": ["mass_kg"],
        "output": "m", "domain": "M >= 0", "model": "non-rotating uncharged black hole"},
    "eddington_luminosity": {
        "equation": "L_Edd = 4*pi*G*M*m_p*c/sigma_T", "inputs": ["mass_kg"],
        "output": "W", "domain": "M >= 0", "model": "spherical ionized hydrogen, electron-scattering opacity"},
    "kepler_circular_orbit": {
        "equation": "v = sqrt(G*M/r); P = 2*pi*sqrt(r^3/(G*M))", "inputs": ["mass_kg", "orbital_radius_m"],
        "output": "m s^-1 and s", "domain": "M > 0, r > 0", "model": "Newtonian circular orbit around dominant point mass"},
    "relativistic_doppler_wavelength": {
        "equation": "lambda_obs/lambda_rest = sqrt((1+beta)/(1-beta))", "inputs": ["wavelength_rest_m", "radial_beta"],
        "output": "m", "domain": "abs(beta) < 1; beta > 0 receding", "model": "special-relativistic radial Doppler shift"},
    "beer_lambert_attenuation": {
        "equation": "I = I0*exp(-tau)", "inputs": ["intensity_in", "optical_depth"],
        "output": "intensity_out", "domain": "intensity_in >= 0, tau >= 0", "model": "pure attenuation; no in-scattering"},
    "gravitational_frequency_factor_schwarzschild": {
        "equation": "g = sqrt(1-r_s/r)", "inputs": ["mass_kg", "emission_radius_m"],
        "output": "nu_obs/nu_emit", "domain": "r > r_s", "model": "static emitter and observer at infinity in Schwarzschild spacetime"},
    "newtonian_gravitational_potential": {
        "equation": "Phi = -G*M/r", "inputs": ["mass_kg", "orbital_radius_m"],
        "output": "J kg^-1", "domain": "M >= 0, r > 0", "model": "Newtonian point-mass potential"},
    "weak_field_lensing_deflection": {
        "equation": "alpha = 4*G*M/(b*c^2)", "inputs": ["mass_kg", "impact_parameter_m"],
        "output": "rad", "domain": "b > 0, weak-field/small-angle limit", "model": "point-mass lens, weak-field approximation"},
    "radiation_pressure": {
        "equation": "P = F/c (absorbing); 2F/c (perfectly reflecting)", "inputs": ["radiative_flux_W_m2", "reflecting_surface"],
        "output": "Pa", "domain": "F >= 0", "model": "normally incident beam on ideal surface"},
    "blackbody_radiation_energy_density": {
        "equation": "u = 4*sigma*T^4/c", "inputs": ["temperature_K"],
        "output": "J m^-3", "domain": "T >= 0", "model": "equilibrium blackbody radiation field"},
    "blackbody_radiation_pressure": {
        "equation": "P = u/3", "inputs": ["temperature_K"],
        "output": "Pa", "domain": "T >= 0", "model": "isotropic equilibrium radiation field"},
    "cosmological_redshift": {
        "equation": "lambda_obs = lambda_emit*(1+z)", "inputs": ["wavelength_rest_m", "redshift_z"],
        "output": "m", "domain": "z > -1", "model": "cosmological wavelength relation; no peculiar-velocity separation"},
    "hubble_law_low_redshift": {
        "equation": "v = H0*d", "inputs": ["distance_m", "hubble_constant_km_s_mpc"],
        "output": "km s^-1", "domain": "low redshift only", "model": "linear Hubble-Lemaître law; H0 must be chosen"},
    "electron_plasma_frequency": {
        "equation": "omega_p = sqrt(n_e*e^2/(epsilon_0*m_e)); f_p=omega_p/(2*pi)",
        "inputs": ["electron_density_m3"], "output": "Hz", "domain": "n_e >= 0, cold unmagnetized plasma approximation", "model": "electron plasma frequency"},
    "jeans_length_isothermal_approximation": {
        "equation": "lambda_J = c_s*sqrt(pi/(G*rho)); c_s=sqrt(gamma*k*T/(mu*m_p))",
        "inputs": ["temperature_K", "mass_density_kg_m3", "mean_molecular_weight", "adiabatic_index"],
        "output": "m", "domain": "T > 0, rho > 0, mu > 0", "model": "ideal gas, local homogeneous medium; approximate Jeans criterion"},
    "accretion_luminosity": {
        "equation": "L = eta*mdot*c^2", "inputs": ["mass_accretion_rate_kg_s", "radiative_efficiency"],
        "output": "W", "domain": "mdot >= 0, 0 <= eta <= 1", "model": "radiatively efficient accretion bookkeeping, not a flow solution"},
}


def sm19_equation_catalog():
    """Return the available equation registry with assumptions and domains."""
    return json.loads(json.dumps(SM19_EQUATION_CATALOG))


def sm19_compute_physics(properties=None, wavelengths_nm=None, spectrum_points=256):
    """Compute only quantities supported by the supplied measurements/parameters.

    Accepted property keys: mass_kg, radius_m, temperature_K, luminosity_W,
    distance_m, orbital_radius_m, radial_beta, emission_radius_m, optical_depth.
    Missing physical inputs remain null rather than being silently invented.
    """
    p = dict(properties or {})
    out = {"inputs": p, "derived": {}, "equations_used": [], "assumptions": [],
           "equation_catalog": "SM19_EQUATION_CATALOG"}
    def getnum(key):
        v = p.get(key)
        if v is None: return None
        try:
            x = float(v)
            return x if math.isfinite(x) else None
        except (TypeError, ValueError): return None
    def put(key, value, equation):
        if value is not None and math.isfinite(float(value)):
            out["derived"][key] = float(value)
            out["equations_used"].append(equation)
    M, R, T, L, d = (getnum(k) for k in ("mass_kg", "radius_m", "temperature_K", "luminosity_W", "distance_m"))
    rorb = getnum("orbital_radius_m")
    lam = getnum("wavelength_m")
    beta = getnum("radial_beta")
    emit_r = getnum("emission_radius_m")
    tau = getnum("optical_depth")
    rest_lam = getnum("wavelength_rest_m") or lam
    rho = getnum("mass_density_kg_m3")
    ne = getnum("electron_density_m3")
    F_rad = getnum("radiative_flux_W_m2")
    mdot = getnum("mass_accretion_rate_kg_s")
    eta = getnum("radiative_efficiency")
    z_cos = getnum("redshift_z")
    b_lens = getnum("impact_parameter_m")
    if M is not None and M >= 0:
        put("schwarzschild_radius_m", 2*G_NEWTON*M/C_LIGHT**2, "schwarzschild_radius")
        mp = 1.67262192369e-27
        sigma_T = 6.6524587321e-29
        put("eddington_luminosity_W", 4*math.pi*G_NEWTON*M*mp*C_LIGHT/sigma_T, "eddington_luminosity")
    if M is not None and R is not None and M >= 0 and R > 0:
        put("surface_gravity_m_s2", G_NEWTON*M/(R*R), "newtonian_surface_gravity")
        vesc = math.sqrt(2*G_NEWTON*M/R)
        put("newtonian_escape_speed_m_s", vesc, "newtonian_escape_speed")
        out["derived"]["newtonian_escape_speed_is_relativistically_valid"] = bool(vesc < 0.1*C_LIGHT)
        if vesc >= 0.1*C_LIGHT:
            out["assumptions"].append("Newtonian escape speed is only a diagnostic here; use relativistic modelling for compact objects.")
    if T is not None and T > 0:
        put("wien_peak_wavelength_m", WIEN_B/T, "wien_displacement")
        put("blackbody_surface_flux_W_m2", SIGMA_SB*T**4, "stefan_boltzmann_flux")
    if R is not None and T is not None and R >= 0 and T >= 0:
        put("spherical_blackbody_luminosity_W", 4*math.pi*R*R*SIGMA_SB*T**4, "spherical_blackbody_luminosity")
    if L is not None and d is not None and L >= 0 and d > 0:
        put("bolometric_flux_W_m2", L/(4*math.pi*d*d), "inverse_square_flux")
    if M is not None and rorb is not None and M > 0 and rorb > 0:
        put("kepler_circular_speed_m_s", math.sqrt(G_NEWTON*M/rorb), "kepler_circular_orbit")
        put("kepler_circular_period_s", 2*math.pi*math.sqrt(rorb**3/(G_NEWTON*M)), "kepler_circular_orbit")
    if lam is None and wavelengths_nm is not None:
        try: lam = float(wavelengths_nm[0])*1e-9
        except (TypeError, ValueError, IndexError): lam = None
    if lam is not None and lam > 0:
        put("photon_energy_J", H_PLANCK*C_LIGHT/lam, "photon_energy")
        put("frequency_Hz", C_LIGHT/lam, "frequency_from_wavelength")
    if beta is not None and abs(beta) < 1 and rest_lam is not None and rest_lam > 0:
        put("relativistic_doppler_wavelength_m", rest_lam*math.sqrt((1+beta)/(1-beta)), "relativistic_doppler_wavelength")
    if M is not None and emit_r is not None and emit_r > 0:
        rs = 2*G_NEWTON*M/C_LIGHT**2
        if emit_r > rs:
            put("schwarzschild_frequency_shift_factor", math.sqrt(1-rs/emit_r), "gravitational_frequency_factor_schwarzschild")
        else:
            out["derived"]["schwarzschild_frequency_shift_factor"] = None
            out["assumptions"].append("Emission radius is at or inside r_s; the static Schwarzschild-emitter formula is not applicable.")
    if M is not None and rorb is not None and M >= 0 and rorb > 0:
        put("newtonian_gravitational_potential_J_kg", -G_NEWTON*M/rorb, "newtonian_gravitational_potential")
    if M is not None and b_lens is not None and M >= 0 and b_lens > 0:
        put("weak_field_lensing_deflection_rad", 4*G_NEWTON*M/(b_lens*C_LIGHT**2), "weak_field_lensing_deflection")
    if T is not None and T >= 0:
        rad_u = 4*SIGMA_SB*T**4/C_LIGHT
        put("blackbody_radiation_energy_density_J_m3", rad_u, "blackbody_radiation_energy_density")
        put("blackbody_radiation_pressure_Pa", rad_u/3.0, "blackbody_radiation_pressure")
    if F_rad is not None and F_rad >= 0:
        mult = 2.0 if bool(p.get("reflecting_surface", False)) else 1.0
        put("radiation_pressure_Pa", mult*F_rad/C_LIGHT, "radiation_pressure")
        if rest_lam is not None and rest_lam > 0:
            put("photon_number_flux_m2_s", F_rad*rest_lam/(H_PLANCK*C_LIGHT), "photon_energy")
    if z_cos is not None and z_cos > -1 and rest_lam is not None and rest_lam > 0:
        put("cosmologically_redshifted_wavelength_m", rest_lam*(1+z_cos), "cosmological_redshift")
        put("cosmological_observed_frequency_Hz", C_LIGHT/(rest_lam*(1+z_cos)), "cosmological_redshift")
    H0 = getnum("hubble_constant_km_s_mpc")
    if d is not None and d >= 0 and H0 is not None and H0 > 0:
        put("low_redshift_hubble_velocity_km_s", H0*(d/(1e6*PARSEC)), "hubble_law_low_redshift")
        out["assumptions"].append("Linear Hubble law is only a low-redshift approximation; the adopted H0 is an input, not inferred.")
    if ne is not None and ne >= 0:
        e_charge, eps0, m_e = 1.602176634e-19, 8.8541878128e-12, 9.1093837139e-31
        omega_p = math.sqrt(ne*e_charge**2/(eps0*m_e))
        put("electron_plasma_frequency_Hz", omega_p/(2*math.pi), "electron_plasma_frequency")
    if T is not None and T > 0 and rho is not None and rho > 0:
        mu = getnum("mean_molecular_weight") or 0.6
        gamma = getnum("adiabatic_index") or (5/3)
        if mu > 0 and gamma > 0:
            m_p = 1.67262192369e-27
            c_s = math.sqrt(gamma*K_BOLTZMANN*T/(mu*m_p))
            put("gas_adiabatic_sound_speed_m_s", c_s, "jeans_length_isothermal_approximation")
            put("jeans_length_m", c_s*math.sqrt(math.pi/(G_NEWTON*rho)), "jeans_length_isothermal_approximation")
            out["assumptions"].append(f"Jeans length uses ideal gas mean molecular weight mu={mu:g} and gamma={gamma:g} (defaults if not supplied).")
    if mdot is not None and mdot >= 0 and eta is not None and 0 <= eta <= 1:
        put("accretion_luminosity_W", eta*mdot*C_LIGHT**2, "accretion_luminosity")
    if getnum("intensity_in") is not None and tau is not None and getnum("intensity_in") >= 0 and tau >= 0:
        put("attenuated_intensity", getnum("intensity_in")*math.exp(-min(tau, 700)), "beer_lambert_attenuation")
    # Output a calculated Planck curve where a positive temperature is actually supplied.
    if T is not None and T > 0:
        try:
            n = max(16, min(4096, int(spectrum_points)))
            if wavelengths_nm is None:
                peak_nm = WIEN_B/T*1e9
                lo_nm, hi_nm = max(1.0, peak_nm*0.1), min(1e7, peak_nm*10.0)
                wl_nm = np.geomspace(lo_nm, hi_nm, n)
            else:
                wl_nm = np.asarray(wavelengths_nm, dtype=float).reshape(-1)
                wl_nm = wl_nm[np.isfinite(wl_nm) & (wl_nm > 0)]
            if wl_nm.size:
                wl_m = wl_nm*1e-9
                expo = np.clip(H_PLANCK*C_LIGHT/(wl_m*K_BOLTZMANN*T), 1e-10, 700)
                bb = (2*H_PLANCK*C_LIGHT**2)/(wl_m**5*np.expm1(expo))
                out["planck_spectrum"] = {"wavelength_nm": wl_nm.tolist(),
                    "spectral_radiance_W_m-3_sr-1": bb.tolist(),
                    "units_note": "per metre of wavelength, per steradian; ideal blackbody, not a measured spectrum"}
                out["equations_used"].append("planck_spectral_radiance")
        except Exception as exc:
            out["spectrum_warning"] = f"Could not build Planck curve: {type(exc).__name__}: {exc}"
    out["equations_used"] = sorted(set(out["equations_used"]))
    out["not_computed"] = ["A missing parameter is not guessed. Unknown density, composition, magnetic field, spin, velocity field, 3D geometry, and calibrated spectrum require observations or explicit assumptions."]
    return out


def sm19_query_exoplanet_archive(target_name, timeout=30, max_rows=8):
    """Query the current NASA Exoplanet Archive TAP service for matching catalog entries.

    Returns archive rows and provenance; it does not assume every astronomical target
    is an exoplanet or that a name match is unique.
    """
    from urllib.parse import urlencode
    name = str(target_name or "").strip()
    if not name: raise ValueError("target_name cannot be blank")
    safe = name.replace("'", "''")
    cols = "pl_name,hostname,pl_bmasse,pl_rade,pl_orbper,pl_orbsmax,pl_eqt,st_mass,st_teff,st_rad,st_lum,sy_dist"
    query = (f"select top {max(1,min(int(max_rows),50))} {cols} from pscomppars "
             f"where lower(pl_name) like lower('%{safe}%') or lower(hostname) like lower('%{safe}%')")
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urlencode({"query": query, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": "SM19-scientific-renderer/2.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception as exc:
        return {"status": "unavailable", "target": name, "error": f"{type(exc).__name__}: {exc}", "source": "NASA Exoplanet Archive TAP"}
    if not isinstance(payload, list):
        return {"status": "unexpected_response", "target": name, "payload_preview": str(payload)[:1200], "source": url}
    return {"status": "success", "target": name, "rows": payload, "count": len(payload),
            "source": "NASA Exoplanet Archive TAP", "url": url,
            "units": {"pl_bmasse": "Earth masses", "pl_rade": "Earth radii", "pl_orbper": "days", "pl_orbsmax": "AU", "pl_eqt": "K", "st_teff": "K", "st_rad": "solar radii", "st_lum": "log10 solar luminosities when supplied", "sy_dist": "pc"}}


def sm19_exoplanet_row_to_properties(row, target_name=None):
    """Convert an exact NASA Exoplanet Archive match to SI without mixing host and planet properties.

    A partial search hit is metadata only. For planetary parameters the object name must
    exactly match pl_name; for stellar parameters it must exactly match hostname.
    """
    def num(k):
        v = row.get(k)
        try:
            x = float(v)
            return x if math.isfinite(x) else None
        except (TypeError, ValueError): return None
    target = str(target_name or "").strip().casefold()
    pl_name = str(row.get("pl_name") or "").strip()
    hostname = str(row.get("hostname") or "").strip()
    exact_planet = bool(target and pl_name.casefold() == target)
    exact_host = bool(target and hostname.casefold() == target)
    earth_mass, earth_radius = 5.9722e24, 6.371e6
    props = {"source": "NASA Exoplanet Archive TAP", "catalog_row": dict(row),
             "exact_target_match": bool(exact_planet or exact_host),
             "matched_as": "planet" if exact_planet else ("host_star" if exact_host else "partial_match_only")}
    if (exact_planet or exact_host) and num("sy_dist") is not None:
        props["distance_m"] = num("sy_dist")*PARSEC
    if exact_planet:
        if num("pl_bmasse") is not None: props["mass_kg"] = num("pl_bmasse")*earth_mass
        if num("pl_rade") is not None: props["radius_m"] = num("pl_rade")*earth_radius
        if num("pl_eqt") is not None:
            props["equilibrium_temperature_K"] = num("pl_eqt")
            props["equilibrium_temperature_note"] = "Catalog equilibrium-temperature estimate, not a measured surface-temperature map."
    elif exact_host:
        if num("st_mass") is not None: props["mass_kg"] = num("st_mass")*M_SUN
        if num("st_rad") is not None: props["radius_m"] = num("st_rad")*R_SUN
        if num("st_teff") is not None: props["temperature_K"] = num("st_teff")
        if num("st_lum") is not None: props["luminosity_W"] = (10.0**num("st_lum"))*L_SUN
    else:
        props["note"] = "Partial search result only; physical values are not used as if they belong to the requested target."
    return props


def sm19_query_mast_products(target_name, download_dir=None, max_products=6, radius_deg=0.03):
    """Query public MAST observations and attempt to download a small set of science FITS products.

    astroquery/astropy are optional extras. Errors are returned in a structured report so
    the caller can continue to NASA's general image API rather than failing silently.
    """
    name = str(target_name or "").strip()
    if download_dir is None: download_dir = _sm19_default_path("sm19_mast_data")
    report = {"status": "unavailable", "target": name, "source": "MAST/STScI public archive", "products": [], "errors": []}
    if not name:
        report["errors"].append("target_name is blank"); return report
    try:
        from astroquery.mast import Observations
        from astropy.table import Table
        root = Path(download_dir).expanduser(); root.mkdir(parents=True, exist_ok=True)
        obs = Observations.query_object(name, radius=f"{float(radius_deg)} deg")
        report["observation_count"] = int(len(obs))
        if len(obs) == 0:
            report["errors"].append("MAST returned no observations for this object name/radius"); return report
        # Prefer actual image products from HST/JWST; retain other MAST mission data if needed.
        try:
            obs = obs[obs["dataproduct_type"] == "image"]
        except Exception: pass
        if len(obs) == 0:
            report["errors"].append("MAST returned observations but no image data products"); return report
        try:
            coll = np.asarray(obs["obs_collection"]).astype(str)
            preferred = np.isin(coll, ["HST", "JWST", "GALEX"])
            if np.any(preferred): obs = obs[preferred]
        except Exception: pass
        obs = obs[:min(len(obs), 12)]
        products = Observations.get_product_list(obs)
        if len(products) == 0:
            report["errors"].append("MAST observations had no downloadable products"); return report
        filtered = None
        try:
            filtered = Observations.filter_products(products,
                productSubGroupDescription=["DRZ", "DRC", "I2D", "SCI"], extension="fits")
        except Exception as exc:
            report["errors"].append(f"preferred product filter failed: {type(exc).__name__}: {exc}")
        if filtered is None or len(filtered) == 0:
            try: filtered = Observations.filter_products(products, extension="fits")
            except Exception: filtered = products[:0]
        if len(filtered) == 0:
            report["errors"].append("No public FITS products matched the science-image filters"); return report
        # Avoid pathological downloads. MAST's size column is commonly in KB.
        try:
            sizes = np.asarray(filtered["size"], dtype=float)
            filtered = filtered[sizes <= 500_000]
        except Exception: pass
        filtered = filtered[:max(1, min(int(max_products), 8))]
        manifest = Observations.download_products(filtered, download_dir=str(root), cache=True)
        for rec in manifest:
            try:
                status = str(rec["Status"])
                local = str(rec["Local Path"])
            except Exception:
                status, local = "unknown", ""
            if local and Path(local).is_file():
                report["products"].append({"path": str(Path(local).resolve()), "status": status})
        report["status"] = "success" if report["products"] else "no_downloaded_files"
        report["filter_note"] = "Public image products are selected heuristically; check each FITS header/filter/exposure before scientific analysis."
        return report
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
        report["install_hint"] = "Install optional astronomy archive clients with: pip install astroquery astropy"
        return report


def sm19_fetch_nasa_image(query, output_dir=None, timeout=30):
    """Search NASA's Image and Video Library and download the first usable public image asset."""
    from urllib.parse import urlencode, quote
    name = str(query or "").strip()
    if not name: raise ValueError("query cannot be blank")
    if output_dir is None: output_dir = _sm19_default_path("sm19_nasa_media")
    root = Path(output_dir).expanduser(); root.mkdir(parents=True, exist_ok=True)
    search_url = NASADataClient.IMAGE_SEARCH_ENDPOINT + "?" + urlencode({"q": name, "media_type": "image", "page": 1})
    payload = NASADataClient._get_json(search_url, timeout=timeout)
    items = payload.get("collection", {}).get("items", [])
    errors = []
    for item in items[:20]:
        meta = (item.get("data") or [{}])[0]
        nasa_id = meta.get("nasa_id")
        if not nasa_id: continue
        try:
            asset_url = "https://images-api.nasa.gov/asset/" + quote(str(nasa_id), safe="")
            # urllib is imported at file scope as a package on this base; keep fallback robust.
            asset = NASADataClient._get_json(asset_url, timeout=timeout)
            entries = asset.get("collection", {}).get("items", [])
            candidates = []
            for ent in entries:
                href = ent.get("href")
                if not href: continue
                low = href.lower().split("?")[0]
                if low.endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")):
                    # Prefer full-size JPEG/PNG/TIFF candidates and avoid thumbnails.
                    score = (1000 if "~orig" in low or "orig" in low else 0) + min(len(low), 250)
                    if "thumb" in low or "small" in low: score -= 1000
                    candidates.append((score, href))
            if not candidates:
                candidates = [(1, u) for u in (item.get("links") or []) if str(u.get("href", "")).lower().endswith((".jpg", ".jpeg", ".png"))]
                candidates = [(sc, u["href"]) for sc, u in candidates]
            for _, href in sorted(candidates, reverse=True):
                try:
                    req = urllib.request.Request(href, headers={"User-Agent": "SM19-scientific-renderer/2.0"})
                    with urllib.request.urlopen(req, timeout=float(timeout)) as response:
                        blob = response.read(80_000_000 + 1)
                    if len(blob) > 80_000_000: raise RuntimeError("asset exceeds 80 MB guard")
                    from PIL import Image as _PILImage
                    import io as _io
                    im = _PILImage.open(_io.BytesIO(blob)); im.load()
                    ext = ".png" if im.format == "PNG" else (".tif" if im.format == "TIFF" else ".jpg")
                    path = root / (re.sub(r"[^A-Za-z0-9_.-]+", "_", str(nasa_id))[:100] + ext)
                    im.convert("RGB").save(path)
                    return {"status": "success", "path": str(path.resolve()), "query": name,
                        "source": "NASA Image and Video Library", "source_page": f"https://images.nasa.gov/details/{nasa_id}",
                        "asset_url": href, "metadata": meta, "search_url": search_url,
                        "note": "This is an existing archive image chosen by search relevance, not necessarily calibrated scientific data."}
                except Exception as exc:
                    errors.append(f"{href}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            errors.append(f"asset {nasa_id}: {type(exc).__name__}: {exc}")
    return {"status": "not_found", "query": name, "source": "NASA Image and Video Library", "search_url": search_url,
            "total_hits": payload.get("collection", {}).get("metadata", {}).get("total_hits"),
            "errors": errors[-8:], "message": "No downloadable image returned. Try MAST/STScI, ESA/Hubble, or provide a FITS/image file."}


def sm19_fits_to_rgb(fits_path, stretch="asinh", percentile=(1.0, 99.7)):
    """Read a FITS science image as a displayable array plus FITS metadata.

    This is visualization stretch only. It does not calibrate raw detector counts or
    convert units; use calibrated SCI/DRZ/I2D products and inspect BUNIT/filters.
    """
    try:
        from astropy.io import fits
    except Exception as exc:
        raise RuntimeError("FITS input requires astropy: pip install astropy") from exc
    with fits.open(fits_path, memmap=True) as hdul:
        chosen = None; extname = None; chosen_header = {}
        primary_header = dict(hdul[0].header)
        for hdu in hdul:
            data = getattr(hdu, "data", None)
            if data is not None and np.asarray(data).ndim >= 2 and np.asarray(data).size > 0:
                arr = np.asarray(data)
                while arr.ndim > 2:
                    arr = arr[0]
                if arr.ndim == 2:
                    chosen, extname = np.array(arr, dtype=np.float64, copy=True), getattr(hdu, "name", "PRIMARY")
                    chosen_header = dict(getattr(hdu, "header", {}))
                    break
        header = dict(primary_header)
        header.update(chosen_header)
        if chosen is None: raise ValueError(f"No 2D image plane found in {fits_path}")
    finite = np.isfinite(chosen)
    if not np.any(finite): raise ValueError("FITS image has no finite pixels")
    lo, hi = np.nanpercentile(chosen[finite], [float(percentile[0]), float(percentile[1])])
    scaled = np.zeros_like(chosen, dtype=np.float32)
    if hi <= lo: hi = lo + 1.0
    x = np.clip((chosen - lo)/(hi-lo), 0, 1)
    if str(stretch).lower() == "asinh": x = np.arcsinh(10*x)/np.arcsinh(10.0)
    elif str(stretch).lower() == "log": x = np.log1p(100*x)/np.log1p(100.0)
    elif str(stretch).lower() != "linear": raise ValueError("stretch must be asinh, log, or linear")
    scaled[finite] = x[finite]
    # Green-neutral display of a single spectral channel; not claimed as true color.
    rgb = np.stack([0.70*scaled, scaled, 0.88*scaled], axis=-1)
    rgb = np.clip(rgb*255, 0, 255).astype(np.uint8)
    keys = ["TELESCOP", "INSTRUME", "DETECTOR", "FILTER", "FILTER1", "FILTER2", "WAVELNTH", "PHOTPLAM", "BUNIT", "DATE-OBS", "EXPTIME", "OBJECT", "RA_TARG", "DEC_TARG", "TARGNAME"]
    meta = {k: header[k] for k in keys if k in header and isinstance(header[k], (str, int, float, bool))}
    meta.update({"source_path": str(Path(fits_path).resolve()), "selected_hdu": extname,
                 "input_shape": list(chosen.shape), "display_stretch": stretch,
                 "stretch_percentiles": list(percentile),
                 "scientific_caveat": "Display-stretched single FITS plane. No calibration, spectral fitting, physical RGB, or 3D geometry inferred."})
    return rgb, meta


def sm19_load_observation_rgb(path):
    """Load raster or FITS observation, returning RGB pixels and source metadata."""
    path = Path(path).expanduser()
    if not path.is_file(): raise FileNotFoundError(str(path))
    if path.suffix.lower() in (".fits", ".fit", ".fts", ".gz") and ("fits" in path.name.lower() or path.suffix.lower() != ".gz"):
        return sm19_fits_to_rgb(str(path))
    from PIL import Image as _Image, ImageOps as _ImageOps
    with _Image.open(path) as im:
        im = _ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.asarray(im, dtype=np.uint8)
    return rgb, {"source_path": str(path.resolve()), "input_shape": list(rgb.shape[:2]),
                 "source_type": "raster image", "scientific_caveat": "Processed image values are not calibrated physical fluxes unless source metadata establishes that."}


def sm19_compose_multiband_fits(fits_paths, output_path=None,
        wavelengths_nm=None, stretch="asinh", percentile=(1.0, 99.7)):
    """Create a documented three-band display composite from aligned FITS image planes.

    Three calibrated/registered images are expected. If central wavelengths are supplied,
    shortest maps to blue, middle to green, longest to red (astronomical display convention).
    If wavelengths are missing, input order maps to RGB and the report explicitly marks the
    mapping as arbitrary, not physical color. Shape mismatch is rejected rather than resized.
    """
    if output_path is None: output_path = _sm19_default_path("SM19_multiband_composite.png")
    paths = [str(x) for x in fits_paths]
    if len(paths) != 3: raise ValueError("Exactly three registered FITS paths are required")
    try:
        from astropy.io import fits
    except Exception as exc: raise RuntimeError("FITS input requires astropy: pip install astropy") from exc
    planes, metas = [], []
    for path in paths:
        with fits.open(path, memmap=True) as hdul:
            chosen = None; hdr = dict(hdul[0].header); extname = None
            for hdu in hdul:
                data = getattr(hdu, "data", None)
                if data is None: continue
                arr = np.asarray(data)
                while arr.ndim > 2: arr = arr[0]
                if arr.ndim == 2 and arr.size:
                    chosen = np.array(arr, dtype=np.float64, copy=True)
                    hdr.update(dict(getattr(hdu, "header", {}))); extname = getattr(hdu, "name", "PRIMARY"); break
            if chosen is None: raise ValueError(f"No 2D FITS image plane found in {path}")
        if planes and chosen.shape != planes[0].shape:
            raise ValueError("FITS planes have different shapes; register/reproject them to a common WCS grid first. SM19 will not align them by guessing.")
        finite = np.isfinite(chosen)
        if not finite.any(): raise ValueError(f"No finite data in {path}")
        lo, hi = np.nanpercentile(chosen[finite], [float(percentile[0]), float(percentile[1])])
        if hi <= lo: hi = lo+1.0
        x = np.clip((chosen-lo)/(hi-lo), 0.0, 1.0)
        if stretch == "asinh": x = np.arcsinh(10*x)/np.arcsinh(10.0)
        elif stretch == "log": x = np.log1p(100*x)/np.log1p(100.0)
        elif stretch != "linear": raise ValueError("stretch must be asinh, log, or linear")
        x[~finite] = 0
        planes.append(x.astype(np.float32))
        keys = ["TELESCOP","INSTRUME","DETECTOR","FILTER","FILTER1","FILTER2","WAVELNTH","PHOTPLAM","BUNIT","DATE-OBS","EXPTIME","OBJECT","RA_TARG","DEC_TARG","TARGNAME"]
        metas.append({"path": str(Path(path).resolve()), "hdu": extname, **{k: hdr[k] for k in keys if k in hdr and isinstance(hdr[k],(str,int,float,bool))}})
    sorted_by_wave = None
    if wavelengths_nm is not None:
        wl = np.asarray(wavelengths_nm, dtype=float).reshape(-1)
        if wl.size != 3 or np.any(~np.isfinite(wl)) or np.any(wl <= 0): raise ValueError("wavelengths_nm must be exactly 3 positive values")
        sorted_by_wave = np.argsort(wl)
        # Shortest wavelength -> B, middle -> G, longest -> R.
        blue, green, red = [planes[int(sorted_by_wave[i])] for i in range(3)]
        mapping = {"R": int(sorted_by_wave[2]), "G": int(sorted_by_wave[1]), "B": int(sorted_by_wave[0])}
    else:
        red, green, blue = planes[0], planes[1], planes[2]
        wl = None
        mapping = {"R":0,"G":1,"B":2}
    rgb = np.clip(np.stack([red,green,blue],axis=-1)*255.0,0,255).astype(np.uint8)
    from PIL import Image as _Image
    out = Path(output_path).expanduser(); out.parent.mkdir(parents=True,exist_ok=True); _Image.fromarray(rgb).save(out)
    report = {"status":"success","path":str(out.resolve()),"inputs":metas,"wavelengths_nm_per_input":wl.tolist() if wl is not None else None,
              "channel_mapping":mapping,"stretch":stretch,"stretch_percentile":list(percentile),
              "scientific_notes":["Input planes must already be calibrated/registered to a common grid.",
                "Each channel uses an independent percentile display stretch; relative channel brightness is not preserved.",
                "Without wavelength metadata, channel order is arbitrary. With wavelength metadata, the mapped colors are still a display convention, not calibrated visible color."]}
    report_path=out.with_suffix(".json"); report_path.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    report["report_path"]=str(report_path.resolve())
    return {"image":rgb,"report":report}


def sm19_render_observation_video_gpu(image_path, output_path=None,
        width=960, height=720, fps=24, frames=120, max_zoom=1.35, require_gpu=True,
        pan_amplitude=0.012, rotation_amplitude_deg=0.18, report_path=None):
    """Render a camera move over a real image/FITS-derived image using the CUDA GPU.

    The source pixels are preserved except for bilinear resampling. The GPU performs
    the inverse camera transform and interpolation in parallel. It does not create
    unobserved 3D structure or invent physical time evolution.
    """
    import imageio.v2 as _imageio
    from PIL import Image as _Image
    if int(width) < 32 or int(height) < 32 or int(fps) < 1 or int(frames) < 2:
        raise ValueError("width/height >=32, fps >=1 and frames >=2 are required")
    if not 1.0 <= float(max_zoom) <= 2.5: raise ValueError("max_zoom must be between 1.0 and 2.5")
    gpu = sm19_gpu_status()
    if require_gpu and not gpu.get("cuda_available"):
        raise RuntimeError(f"CUDA GPU required; no CPU fallback was permitted: {gpu}")
    rgb, input_meta = sm19_load_observation_rgb(image_path)
    # Cap upload dimensions to avoid transferring huge 100+ MP FITS products to VRAM.
    src_img = _Image.fromarray(rgb, mode="RGB")
    max_side = 4096
    if max(src_img.size) > max_side:
        factor = max_side/max(src_img.size)
        src_img = src_img.resize((max(2, round(src_img.width*factor)), max(2, round(src_img.height*factor))), _Image.Resampling.LANCZOS)
        input_meta["gpu_source_downsampled_to_px"] = list(src_img.size)
    src = np.asarray(src_img, dtype=np.uint8)
    sh, sw = src.shape[:2]
    if output_path is None: output_path = _sm19_default_path("SM19_observation_GPU.mp4")
    out_path = Path(output_path).expanduser()
    if out_path.suffix.lower() != ".mp4": out_path = out_path.with_suffix(".mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cupy as cp
        if not cp.cuda.is_available(): raise RuntimeError("CuPy cannot access CUDA")
    except Exception as exc:
        if require_gpu: raise RuntimeError(f"Could not initialize CuPy CUDA: {type(exc).__name__}: {exc}") from exc
        cp = None
    cuda_source = r'''extern "C" __global__ void sm19_observation_reproject(
        const unsigned char* src, unsigned char* dst, int sw, int sh, int ow, int oh,
        float fit_scale, float zoom, float panx, float pany, float angle) {
      int idx=(int)(blockDim.x*blockIdx.x+threadIdx.x); int n=ow*oh; if(idx>=n)return;
      int x=idx%ow; int y=idx/ow;
      float ox=((float)x+0.5f)-0.5f*(float)ow;
      float oy=((float)y+0.5f)-0.5f*(float)oh;
      float c=cosf(angle), s=sinf(angle), scale=fit_scale/fmaxf(zoom,0.001f);
      float sx=0.5f*(float)sw+(c*ox+s*oy)*scale+panx*(float)sw;
      float sy=0.5f*(float)sh+(-s*ox+c*oy)*scale+pany*(float)sh;
      int ob=idx*3;
      if(sx<0.0f||sy<0.0f||sx>=(float)(sw-1)||sy>=(float)(sh-1)) {dst[ob]=0;dst[ob+1]=0;dst[ob+2]=0;return;}
      int x0=(int)floorf(sx),y0=(int)floorf(sy),x1=min(x0+1,sw-1),y1=min(y0+1,sh-1);
      float fx=sx-(float)x0,fy=sy-(float)y0;
      int p00=(y0*sw+x0)*3,p10=(y0*sw+x1)*3,p01=(y1*sw+x0)*3,p11=(y1*sw+x1)*3;
      for(int ch=0;ch<3;ch++){
       float a=(float)src[p00+ch]*(1.0f-fx)+(float)src[p10+ch]*fx;
       float b=(float)src[p01+ch]*(1.0f-fx)+(float)src[p11+ch]*fx;
       float v=a*(1.0f-fy)+b*fy; v=fminf(255.0f,fmaxf(0.0f,v)); dst[ob+ch]=(unsigned char)(v+0.5f);
      }
    }'''
    backend = "numpy_cpu_fallback"
    if cp is not None:
        # CUDA math intrinsics are compiler built-ins; deliberately no math.h header.
        kernel = cp.RawKernel(cuda_source, "sm19_observation_reproject", options=("--std=c++11",))
        src_gpu = cp.asarray(src.reshape(-1), dtype=cp.uint8)
        dst_gpu = cp.empty((int(height)*int(width)*3,), dtype=cp.uint8)
        threads = 256
        blocks = ((int(width)*int(height)+threads-1)//threads,)
        backend = f"cupy_cuda:{gpu.get('device', 'GPU')}"
    else:
        src_gpu = dst_gpu = kernel = None
    fit_scale = min(sw/float(width), sh/float(height))
    start = time.time()
    preview_first = None
    with _imageio.get_writer(str(out_path), fps=int(fps), codec="libx264", quality=8, macro_block_size=1, ffmpeg_log_level="error") as writer:
        for fi in range(int(frames)):
            t = fi/(int(frames)-1)
            zoom = 1.0+(float(max_zoom)-1.0)*(math.sin(math.pi*t)**2)
            panx = float(pan_amplitude)*math.sin(2*math.pi*t)
            pany = float(pan_amplitude)*math.sin(4*math.pi*t)
            angle = math.radians(float(rotation_amplitude_deg)*math.sin(2*math.pi*t))
            if cp is not None:
                kernel(blocks, (threads,), (src_gpu, dst_gpu, np.int32(sw), np.int32(sh), np.int32(width), np.int32(height),
                    np.float32(fit_scale), np.float32(zoom), np.float32(panx), np.float32(pany), np.float32(angle)))
                cp.cuda.Stream.null.synchronize()
                frame = cp.asnumpy(dst_gpu).reshape(int(height), int(width), 3)
            else:
                # CPU fallback is available only when require_gpu=False.
                from PIL import Image as _Image
                from PIL import ImageOps as _ImageOps
                canvas_w = max(2, int(sw*float(zoom))); canvas_h = max(2, int(sh*float(zoom)))
                tmp = _Image.fromarray(src).resize((canvas_w, canvas_h), _Image.Resampling.BILINEAR)
                tmp = tmp.rotate(math.degrees(angle), resample=_Image.Resampling.BILINEAR)
                cx = canvas_w/2-panx*sw; cy = canvas_h/2-pany*sh
                box = (int(cx-int(width*fit_scale)/2), int(cy-int(height*fit_scale)/2),
                       int(cx+int(width*fit_scale)/2), int(cy+int(height*fit_scale)/2))
                frame = np.asarray(tmp.crop(box).resize((int(width),int(height)),_Image.Resampling.BILINEAR).convert("RGB"),dtype=np.uint8)
            if fi == 0: preview_first = frame.copy()
            writer.append_data(frame)
            if (fi+1) % max(1,int(fps)) == 0 or fi == frames-1:
                print(f"SM19 {backend}: rendered frame {fi+1}/{frames}")
    if backend.startswith("cupy_cuda"):
        try: del src_gpu, dst_gpu; cp.get_default_memory_pool().free_all_blocks()
        except Exception: pass
    preview_path = out_path.with_name(out_path.stem+"_first_frame.png")
    _Image.fromarray(preview_first).save(preview_path)
    # Confirm frame sequence can be decoded and is not a one-frame/still file.
    reader = _imageio.get_reader(str(out_path))
    try:
        first = reader.get_data(0).astype(np.int16)
        middle = reader.get_data(int(frames)//2).astype(np.int16)
        last = reader.get_data(int(frames)-1).astype(np.int16)
        meta = reader.get_meta_data()
    finally: reader.close()
    frame_diffs = {"first_to_middle_mean_abs_pixel_difference": float(np.mean(np.abs(first-middle))),
                   "first_to_last_mean_abs_pixel_difference": float(np.mean(np.abs(first-last)))}
    if max(frame_diffs.values()) <= 0.01:
        raise RuntimeError("Decoded output contains no meaningful frame change; rejecting as a failed animation test.")
    report = {"status": "success", "renderer": "SM19 observation-image GPU reprojection", "gpu_backend": backend,
        "gpu_status": gpu, "input_observation": input_meta, "video_path": str(out_path.resolve()),
        "preview_path": str(preview_path.resolve()), "resolution_px": [int(width), int(height)],
        "fps": int(fps), "frame_count": int(frames), "duration_s": int(frames)/int(fps),
        "video_size_bytes": out_path.stat().st_size, "elapsed_seconds": time.time()-start,
        "frame_validation": frame_diffs, "codec_metadata": {k: meta.get(k) for k in ("codec", "fps", "size", "duration") if k in meta},
        "motion_is_camera_only": True,
        "scientific_limitations": ["Camera motion only: a still observation does not determine the object's time evolution.",
          "No hidden 3D geometry, gas velocity, magnetic field, chemical abundance, or unobserved spectrum is fabricated.",
          "FITS stretch is for display. Photometry and scientific interpretation require calibration and instrument-specific processing."]}
    rpt = Path(report_path).expanduser() if report_path else out_path.with_suffix(".json")
    rpt.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(rpt.resolve())
    return report


def sm19_render_target_from_archives(target_name, output_path=None,
        image_path=None, source="auto", width=960, height=720, fps=24, frames=120,
        require_gpu=True, max_zoom=1.35, query_catalogs=True, query_horizons=True,
        mast_download_dir=None, mast_max_products=6,
        physical_properties=None, wavelengths_nm=None):
    """End-to-end data-driven target renderer.

    Resolution order: explicit user image/FITS -> public MAST FITS observation -> NASA Image
    and Video Library image. It also queries the NASA Exoplanet Archive for catalog values.
    A real observation is required by default; this function never replaces a failed lookup
    with a made-up nebula/galaxy silhouette.
    """
    target = str(target_name or "").strip()
    if not target: raise ValueError("target_name cannot be blank")
    if output_path is None: output_path = _sm19_default_path("SM19_target_GPU.mp4")
    if mast_download_dir is None: mast_download_dir = _sm19_default_path("sm19_mast_data")
    report = {"target": target, "status": "starting", "source_queries": [],
              "catalog_properties": None, "physics_calculations": None,
              "observation": None, "video": None,
              "data_policy": "Missing physical values remain unknown; no undocumented geometry or spectrum is generated."}
    chosen_path = None
    data_source = None
    # A user may supply one raster/FITS path or three aligned FITS filter planes.
    if isinstance(image_path, (list, tuple)):
        if len(image_path) == 1:
            chosen_path = str(image_path[0])
        elif len(image_path) == 3:
            composite_path = str(Path(output_path).with_name(Path(output_path).stem + "_multiband.png"))
            composite = sm19_compose_multiband_fits(image_path, composite_path, wavelengths_nm=wavelengths_nm)
            chosen_path = composite["report"]["path"]
            report["multiband_composite"] = composite["report"]
        else:
            raise ValueError("image_path must be one path or exactly three registered FITS filter paths")
    elif image_path:
        chosen_path = str(image_path)
    if chosen_path:
        data_source = "user-supplied local image/FITS"
    # Search metadata catalogs separately from rendered observation media.
    if query_catalogs:
        report["source_queries"].append({"source": "NASA Exoplanet Archive TAP", "url": "https://exoplanetarchive.ipac.caltech.edu/TAP", "purpose": "planet/host-star catalog parameters when available"})
        ep = sm19_query_exoplanet_archive(target)
        report["exoplanet_archive"] = ep
        if ep.get("status") == "success" and ep.get("rows"):
            # Only an exact planet/host-star match contributes physical values.
            # Partial substring search hits are retained as provenance metadata, never used as target measurements.
            exact = next((row for row in ep["rows"] if str(row.get("pl_name") or "").strip().casefold() == target.casefold()), None)
            if exact is None:
                exact = next((row for row in ep["rows"] if str(row.get("hostname") or "").strip().casefold() == target.casefold()), None)
            if exact is not None:
                report["catalog_properties"] = sm19_exoplanet_row_to_properties(exact, target_name=target)
            else:
                report["catalog_properties"] = {"source": "NASA Exoplanet Archive TAP", "exact_target_match": False,
                    "matched_as": "partial_match_only", "note": "Search results are retained for inspection, but no physical parameters are assigned to the requested target without an exact name match.",
                    "partial_matches": ep["rows"]}
        report["source_queries"].append({"source": "JPL Horizons", "url": JPLHorizonsClient.ENDPOINT, "purpose": "ephemerides/position-velocity for supported Solar System targets; not an all-universe catalog"})
        report["source_queries"].append({"source": "MAST/STScI", "url": "https://mast.stsci.edu/", "purpose": "public Hubble/JWST and other space-telescope observation products"})
        if query_horizons:
            try:
                from datetime import datetime, timedelta, timezone
                start_date = datetime.now(timezone.utc).date()
                stop_date = start_date + timedelta(days=7)
                hresult = JPLHorizonsClient.vectors(command=target, start_time=start_date.isoformat(),
                    stop_time=stop_date.isoformat(), step_size="1 d", timeout=18)
                raw_vectors = hresult.get("result", "")
                parsed_vectors = _parse_horizons_vectors(raw_vectors)
                report["jpl_horizons"] = {"status": "success", "raw_result": raw_vectors,
                    "parsed_vectors": parsed_vectors, "cache_hit": hresult.get("cache_hit", False),
                    "source": JPLHorizonsClient.ENDPOINT,
                    "note": "Ephemeris vectors are returned only if Horizons resolves this target. Coordinates are JPL Horizons outputs, not image-derived data."}
            except Exception as exc:
                report["jpl_horizons"] = {"status": "not_available_for_target_or_query_failed",
                    "error": f"{type(exc).__name__}: {exc}", "source": JPLHorizonsClient.ENDPOINT,
                    "note": "Non-fatal: Horizons mainly serves Solar System ephemerides; extragalactic objects may not resolve."}
    # Find a true science-image product if the caller has not supplied one.
    if chosen_path is None and str(source).lower() in ("auto", "mast", "stsci"):
        mast = sm19_query_mast_products(target, download_dir=mast_download_dir, max_products=mast_max_products)
        report["mast_query"] = mast
        if mast.get("products"):
            downloaded = [p["path"] for p in mast["products"] if Path(p["path"]).is_file()]
            if len(downloaded) >= 3:
                try:
                    composite_path = str(Path(output_path).with_name(Path(output_path).stem + "_mast_multiband.png"))
                    # Use PHOTPLAM (angstroms -> nm) if all three files provide it; otherwise do not invent wavelengths.
                    inferred_wl = []
                    try:
                        from astropy.io import fits as _afits
                        for fp in downloaded[:3]:
                            with _afits.open(fp, memmap=True) as _hdul:
                                head = dict(_hdul[0].header)
                                for _hdu in _hdul[1:]: head.update(dict(_hdu.header))
                            if "PHOTPLAM" in head: inferred_wl.append(float(head["PHOTPLAM"])/10.0)
                            else: inferred_wl.append(None)
                    except Exception: inferred_wl = []
                    distinct_bands = (len(inferred_wl)==3 and all(v is not None and v>0 for v in inferred_wl)
                                      and len({round(float(v), 1) for v in inferred_wl}) == 3)
                    if distinct_bands:
                        composite = sm19_compose_multiband_fits(downloaded[:3], composite_path, wavelengths_nm=inferred_wl)
                        chosen_path = composite["report"]["path"]
                        report["multiband_composite"] = composite["report"]
                        data_source = "MAST/STScI three-band public FITS composite"
                    else:
                        report["multiband_composite_warning"] = "Three distinct PHOTPLAM wavelengths were not found; no false RGB composite was made. Using first FITS product and retaining all discovered products in the report."

                except Exception as exc:
                    report["multiband_composite_warning"] = f"Could not safely composite multiple archive products: {type(exc).__name__}: {exc}; first product selected."
            if chosen_path is None:
                candidate = downloaded[0] if downloaded else None
                if candidate and Path(candidate).is_file():
                    chosen_path, data_source = candidate, "MAST/STScI public FITS product"
    # Broad NASA library is fallback for public media, not a substitute for calibrated raw data.
    if chosen_path is None and str(source).lower() in ("auto", "nasa", "nasa_images", "images"):
        nasa = sm19_fetch_nasa_image(target)
        report["nasa_images_query"] = nasa
        if nasa.get("status") == "success": chosen_path, data_source = nasa["path"], "NASA Image and Video Library public image"
    if chosen_path is None:
        report["status"] = "no_observation_found"
        report["message"] = ("No usable source observation was acquired. Install astroquery/astropy, check internet access, "
                              "or pass image_path='/content/your_observation.fits' (or PNG/JPEG). No synthetic object has been substituted.")
        out = Path(output_path).with_suffix(".json"); out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        report["report_path"] = str(out.resolve())
        raise RuntimeError(json.dumps(report, indent=2, default=str))
    report["observation"] = {"path": str(Path(chosen_path).resolve()), "source": data_source}
    # Physics can only be calculated from actually supplied or catalogued measurements.
    props = dict((report.get("catalog_properties") or {}).copy())
    explicit_props = dict(physical_properties or {})
    props.update(explicit_props)  # explicit values override catalog values; report records the override below
    report["explicit_physical_properties"] = explicit_props
    report["physics_calculations"] = sm19_compute_physics(props, wavelengths_nm=wavelengths_nm)
    report["equations_available"] = sm19_equation_catalog()
    report["equation_catalog_note"] = "This is the implemented equation set, not every known law of physics; extend it only with defined equations, units, citations and validity domains."
    video_report = sm19_render_observation_video_gpu(chosen_path, output_path=output_path,
        width=width, height=height, fps=fps, frames=frames, max_zoom=max_zoom,
        require_gpu=require_gpu)
    report["video"] = video_report
    report["status"] = "success"
    report_path = Path(output_path).with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    return report


def sm19_gravity_field_gpu(source_positions_m, source_masses_kg, query_positions_m,
        softening_m=0.0, chunk_size=4096, require_gpu=True):
    """Compute Newtonian acceleration and potential at query points using CUDA/CuPy.

    Positions are Nx3 / Mx3 in metres, source masses are kg, acceleration is m/s^2,
    potential is J/kg. Work is chunked so the full query-by-source matrix is not held
    in VRAM. This is Newtonian gravity, not a GR solver.

    require_gpu=False runs the identical chunked maths on the CPU with NumPy when CuPy or a CUDA device is
    unavailable. (Before this fix the flag did nothing: both cases raised, and a missing CuPy surfaced as a raw
    ModuleNotFoundError.)
    """
    try:
        import cupy as cp
        gpu_ok = bool(cp.cuda.is_available())
    except Exception:          # CuPy not installed, or a CUDA driver/runtime problem
        cp, gpu_ok = None, False
    if require_gpu and not gpu_ok:
        raise RuntimeError("sm19_gravity_field_gpu requires CuPy and a working CUDA GPU "
                           "(pip install cupy-cuda12x); pass require_gpu=False to use the NumPy CPU path")
    xp = cp if gpu_ok else np
    src_np = np.asarray(source_positions_m, dtype=np.float64)
    m_np = np.asarray(source_masses_kg, dtype=np.float64).reshape(-1)
    q_np = np.asarray(query_positions_m, dtype=np.float64)
    if src_np.ndim != 2 or src_np.shape[1] != 3 or src_np.shape[0] != len(m_np) or not len(m_np):
        raise ValueError("source_positions_m must have shape (N,3), with N matching non-empty source_masses_kg")
    if q_np.ndim != 2 or q_np.shape[1] != 3 or not len(q_np):
        raise ValueError("query_positions_m must have shape (M,3) and M >= 1")
    if not np.all(np.isfinite(src_np)) or not np.all(np.isfinite(q_np)) or not np.all(np.isfinite(m_np)):
        raise ValueError("positions/masses must be finite")
    if np.any(m_np < 0): raise ValueError("masses must be non-negative")
    soft = float(softening_m)
    if not math.isfinite(soft) or soft < 0: raise ValueError("softening_m must be finite and >= 0")
    if len(m_np) > 5_000_000: raise ValueError("More than 5 million sources exceeds the guarded source count")
    src_gpu = xp.asarray(src_np); mass_gpu = xp.asarray(m_np); q_gpu = xp.asarray(q_np)
    acc_gpu = xp.empty((len(q_np),3), dtype=xp.float64)
    pot_gpu = xp.empty((len(q_np),), dtype=xp.float64)
    max_pairs = 1_000_000
    batch = max(1, min(int(chunk_size), max_pairs // max(1,len(m_np))))
    batch = min(batch, 65536)
    soft2 = soft*soft
    # Floor the squared distance well above float64 underflow; exact zero-distance
    # pairs are still masked out when softening_m == 0.
    tiny = 1.0e-100
    for lo in range(0, len(q_np), batch):
        hi = min(len(q_np), lo+batch)
        delta = q_gpu[lo:hi,None,:] - src_gpu[None,:,:]
        d2 = xp.sum(delta*delta, axis=2) + soft2
        valid = d2 > 0.0
        safe_d2 = xp.maximum(d2, tiny)
        invr3 = xp.where(valid, 1.0/(safe_d2*xp.sqrt(safe_d2)), 0.0)
        invr = xp.where(valid, 1.0/xp.sqrt(safe_d2), 0.0)
        weighted = invr3 * mass_gpu[None,:]
        acc_gpu[lo:hi] = -G_NEWTON * xp.sum(delta*weighted[:,:,None], axis=1)
        pot_gpu[lo:hi] = -G_NEWTON * xp.sum(invr*mass_gpu[None,:], axis=1)
    if gpu_ok: cp.cuda.Stream.null.synchronize()
    props = sm19_gpu_status()
    acceleration = cp.asnumpy(acc_gpu) if gpu_ok else acc_gpu
    potential = cp.asnumpy(pot_gpu) if gpu_ok else pot_gpu
    return {"acceleration_m_s2": acceleration, "potential_J_kg": potential,
        "report": {"status":"success", "backend": (f"cupy_cuda:{props.get('device')}" if gpu_ok else "numpy_cpu"), "gpu":props,
            "source_count":int(len(m_np)), "query_count":int(len(q_np)), "softening_m":soft,
            "chunk_size_used":int(batch), "equations":["a(q)=-G*sum_i(m_i*(q-r_i)/(|q-r_i|^2+epsilon^2)^(3/2)) with configured Plummer softening",
                "Phi(q)=-G*sum_i(m_i/sqrt(|q-r_i|^2+epsilon^2))"],
            "limitations":["Newtonian point-mass gravity only; no GR, pressure, hydrodynamics, radiation force, or tidal disruption.",
                "At exact co-location with zero softening, the singular source term is numerically omitted; physical interpretation is undefined there."]}}


def sm19_nbody_acceleration_gpu(positions_m, masses_kg, softening_m=0.0, chunk_size=4096, require_gpu=True):
    """Convenience wrapper: Newtonian acceleration of each body due to all others (CUDA; NumPy if require_gpu=False)."""
    result = sm19_gravity_field_gpu(positions_m, masses_kg, positions_m, softening_m=softening_m, chunk_size=chunk_size, require_gpu=require_gpu)
    return {"acceleration_m_s2":result["acceleration_m_s2"], "potential_J_kg":result["potential_J_kg"], "report":result["report"]}


def sm19_render_spectral_field_gpu(temperature_map_K, wavelength_nm=(650.0, 550.0, 450.0),
        optical_depth_map=None, frequency_shift_map=None, output_path=None,
        exposure=1.0, report_path=None):
    """GPU Planck-radiance synthesis from caller-provided temperature/opacity/redshift maps.

    `frequency_shift_map` is g=nu_observed/nu_emitted; g<1 is redshift, g>1 is blueshift.
    The blackbody assumption is explicit; it is not a plasma/line-emission model.
    Wavelength maps are observer-frame band centers, passed in [R,G,B] order (default 650/550/450 nm).
    RGB is a visualization mapping, not a calibrated human-eye spectrum.
    """
    try:
        import cupy as cp
        gpu_ok = bool(cp.cuda.is_available())
    except Exception as exc:
        raise RuntimeError("sm19_render_spectral_field_gpu requires CuPy and an active CUDA GPU (pip install cupy-cuda12x); "
                           f"it has no CPU fallback: {type(exc).__name__}: {exc}") from exc
    if not gpu_ok: raise RuntimeError("This operation requires an active CUDA GPU; no CPU fallback was requested.")
    T_np = np.asarray(temperature_map_K, dtype=np.float32)
    if T_np.ndim != 2 or T_np.size == 0: raise ValueError("temperature_map_K must be a non-empty 2D array")
    if np.any(~np.isfinite(T_np)) or np.any(T_np < 0): raise ValueError("temperature map must contain finite non-negative Kelvin")
    wl = np.asarray(wavelength_nm, dtype=np.float64).reshape(-1)
    if wl.size != 3 or np.any(~np.isfinite(wl)) or np.any(wl <= 0): raise ValueError("wavelength_nm must contain exactly 3 positive wavelengths [R,G,B] in nm")
    H, W = T_np.shape
    tau_np = np.zeros_like(T_np) if optical_depth_map is None else np.asarray(optical_depth_map, dtype=np.float32)
    g_np = np.ones_like(T_np) if frequency_shift_map is None else np.asarray(frequency_shift_map, dtype=np.float32)
    if tau_np.shape != T_np.shape or g_np.shape != T_np.shape: raise ValueError("all maps must have the same shape")
    if np.any(~np.isfinite(tau_np)) or np.any(tau_np < 0): raise ValueError("optical depth must be finite and non-negative")
    if np.any(~np.isfinite(g_np)) or np.any(g_np <= 0) or np.any(g_np > 10.0): raise ValueError("frequency shift g must satisfy 0 < g <= 10 for numerical stability")
    if not math.isfinite(float(exposure)) or float(exposure) <= 0: raise ValueError("exposure must be positive and finite")
    cuda_source = r'''extern "C" __global__ void sm19_planck_rgb(
      const float* T,const float* tau,const float* g,unsigned char* out,int n,
      float lamR,float lamG,float lamB,float exposure) {
      int i=(int)(blockDim.x*blockIdx.x+threadIdx.x); if(i>=n)return;
      float temp=T[i], optical=tau[i], shift=g[i];
      float lambdas[3]={lamR,lamG,lamB};
      for(int ch=0;ch<3;ch++){
        float lam_obs=lambdas[ch];
        float lam_emit=lam_obs*shift;
        float intensity=0.0f;
        if(temp>0.0f){
          float x=1.438776877e-2f/(lam_emit*temp);
          x=fminf(80.0f,fmaxf(1.0e-8f,x));
          float denom=expf(x)-1.0f;
          float B=1.191042972e-16f/(powf(lam_emit,5.0f)*fmaxf(denom,1.0e-30f));
          // I_lambda,obs = g^5 I_lambda,em evaluated at lambda_em=g*lambda_obs.
          intensity=B*powf(shift,5.0f)*expf(-fminf(optical,80.0f));
        }
        // Log compression is a display transform; the physical radiance stays in report metadata.
        float value=log1pf(fmaxf(0.0f,intensity)*fmaxf(exposure,1.0e-30f)/1.0e11f);
        float encoded=powf(fminf(1.0f,fmaxf(0.0f,value/12.0f)),0.45454545f);
        out[3*i+ch]=(unsigned char)(255.0f*encoded);
      }
    }'''
    cp_T = cp.asarray(T_np.ravel()); cp_tau = cp.asarray(tau_np.ravel()); cp_g = cp.asarray(g_np.ravel())
    cp_out = cp.empty((H*W*3,), dtype=cp.uint8)
    ker = cp.RawKernel(cuda_source, "sm19_planck_rgb", options=("--std=c++11",))
    threads = 256; blocks = ((H*W+threads-1)//threads,)
    ker(blocks, (threads,), (cp_T, cp_tau, cp_g, cp_out, np.int32(H*W),
        np.float32(wl[0]*1e-9), np.float32(wl[1]*1e-9), np.float32(wl[2]*1e-9), np.float32(exposure)))
    cp.cuda.Stream.null.synchronize()
    rgb = cp.asnumpy(cp_out).reshape(H, W, 3)
    info = sm19_gpu_status()
    report = {"status": "success", "backend": f"cupy_cuda:{info.get('device')}", "gpu": info,
        "image_shape": [int(H),int(W)], "wavelength_nm_rgb_bands": wl.tolist(),
        "equation": "Planck spectral radiance B_lambda; attenuation exp(-tau); optional Schwarzschild-like frequency factor I_lambda,obs=g^5*I_lambda,emit(lambda_emit=g*lambda_obs)",
        "inputs": {"temperature_map_K_minmax": [float(T_np.min()), float(T_np.max())],
                   "optical_depth_minmax": [float(tau_np.min()), float(tau_np.max())],
                   "frequency_shift_minmax": [float(g_np.min()), float(g_np.max())]},
        "limitations": ["Requires supplied temperature, optical-depth and frequency-shift maps; no values are inferred from an ordinary RGB photograph.",
          "Blackbody continuum only; line emission, chemistry, scattering, polarization, plasma physics, magnetic fields and full radiative transfer are not solved.",
          "Display tone mapping is not calibrated colorimetry or absolute photometry."]}
    if output_path:
        from PIL import Image as _Image
        path = Path(output_path).expanduser(); path.parent.mkdir(parents=True, exist_ok=True)
        _Image.fromarray(rgb).save(path); report["path"] = str(path.resolve())
    if report_path:
        p = Path(report_path).expanduser(); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8"); report["report_path"] = str(p.resolve())
    return {"image": rgb, "report": report}


def sm19_gpu_science_self_test(output_dir=None, require_gpu=True):
    """Non-destructive self-test: physics equations always run; GPU is explicitly required by default."""
    if output_dir is None: output_dir = _sm19_default_path("SM19_GPU_Science_SelfTest")
    out = Path(output_dir).expanduser(); out.mkdir(parents=True, exist_ok=True)
    status = sm19_gpu_status()
    physics = sm19_compute_physics({"mass_kg": 1.98847e30, "radius_m": 6.957e8, "temperature_K": 5772.0,
                                    "distance_m": 1.495978707e11, "luminosity_W": 3.828e26,
                                    "wavelength_m": 500e-9})
    assert physics["derived"]["schwarzschild_radius_m"] > 0
    assert physics["derived"]["wien_peak_wavelength_m"] > 0
    assert len(physics["planck_spectrum"]["wavelength_nm"]) >= 16
    if require_gpu and not status.get("cuda_available"):
        raise RuntimeError(f"GPU self-test requires CUDA; status={status}")
    # Execute both spectral-radiation and gravity kernels on controlled small inputs.
    spectral = gravity = None
    if status.get("cuda_available"):
        yy, xx = np.mgrid[-1:1:32j, -1:1:48j]
        temperature = 8000*np.exp(-4*(xx*xx+yy*yy))+1500
        tau = 0.3*np.exp(-3*(xx*xx+yy*yy))
        g = np.full_like(temperature, 0.92)
        spectral = sm19_render_spectral_field_gpu(temperature, (650,550,450), tau, g,
                    output_path=str(out/"spectral_test.png"))
        assert spectral["image"].shape == (32,48,3) and spectral["image"].dtype == np.uint8
        sources = np.array([[0.,0.,0.],[1.0e7,0.,0.]],dtype=np.float64)
        masses = np.array([5.9722e24, 7.342e22],dtype=np.float64)
        queries = np.array([[2.0e7,0.,0.],[0.,2.0e7,0.]],dtype=np.float64)
        gravity = sm19_gravity_field_gpu(sources,masses,queries,softening_m=1.0)
        assert gravity["acceleration_m_s2"].shape == (2,3) and np.all(np.isfinite(gravity["acceleration_m_s2"]))
    report = {"status": "success", "gpu": status, "equation_tests": "passed",
        "equation_count": len(SM19_EQUATION_CATALOG), "spectral_cuda_test": "passed" if spectral else "not_run_no_gpu",
        "gravity_cuda_test": "passed" if gravity else "not_run_no_gpu",
        "physics_example": physics, "output_dir": str(out.resolve()),
        "note": "A CUDA pass is reported only when the spectral CUDA kernel was actually executed."}
    (out/"self_test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

# SM19 Unified Plugin API
_SM19_PLUGIN_REGISTRY = None
_SM19_PLUGIN_REGISTRY_LOCK = threading.RLock()


def _sm19_get_plugin_registry(refresh=False):
    global _SM19_PLUGIN_REGISTRY

    with _SM19_PLUGIN_REGISTRY_LOCK:
        if refresh or _SM19_PLUGIN_REGISTRY is None:
            from sm19_plugins import (
                SM19PluginRegistry,
                register_builtin_plugins,
            )

            registry = SM19PluginRegistry()
            register_builtin_plugins(registry, sys.modules[__name__])
            registry.discover()
            _SM19_PLUGIN_REGISTRY = registry

        return _SM19_PLUGIN_REGISTRY


def sm19_plugin_status(refresh=False):
    return _sm19_get_plugin_registry(refresh=refresh).status()


def sm19_plugin_call(plugin, operation, parameters=None):
    return _sm19_get_plugin_registry().call(
        plugin,
        operation,
        parameters or {},
    )

# ================================================================
# SM19 ADVANCED N-BODY ENGINE
# Direct gravity | Adaptive velocity-Verlet | Energy conservation
# 4096x4096 scientific renderer | SI units
# ================================================================

def sm19_nbody_energy_ledger(
    positions_m,
    velocities_m_s,
    masses_kg,
    softening_m=0.0,
    additional_energy_J=None,
):
    """
    Energy ledger in joules.

    Mechanical energy is calculated from the N-body state.
    Other energy forms are accepted as measured/modelled inputs.
    They are NOT fabricated or inferred from point-mass gravity.
    """
    p = np.asarray(positions_m, dtype=np.float64)
    v = np.asarray(velocities_m_s, dtype=np.float64)
    m = np.asarray(masses_kg, dtype=np.float64)

    kinetic = 0.5 * np.sum(m[:, None] * v * v)
    gravitational = 0.0
    eps2 = float(softening_m) ** 2

    for i in range(len(m)):
        delta = p[i + 1:] - p[i]
        if len(delta):
            r2 = np.sum(delta * delta, axis=1) + eps2
            valid = r2 > 0
            gravitational -= G_NEWTON * m[i] * np.sum(
                m[i + 1:][valid] / np.sqrt(r2[valid])
            )

    supplied = dict(additional_energy_J or {})

    forms = {
        "translational_kinetic_J": float(kinetic),
        "newtonian_gravitational_J": float(gravitational),
        "rotational_kinetic_J": float(supplied.get("rotational", 0.0)),
        "thermal_internal_J": float(supplied.get("thermal", 0.0)),
        "chemical_J": float(supplied.get("chemical", 0.0)),
        "nuclear_binding_J": float(supplied.get("nuclear", 0.0)),
        "electromagnetic_field_J": float(supplied.get("electromagnetic", 0.0)),
        "radiation_J": float(supplied.get("radiation", 0.0)),
        "elastic_J": float(supplied.get("elastic", 0.0)),
        "fluid_internal_J": float(supplied.get("fluid_internal", 0.0)),
        "enthalpy_J": float(supplied.get("enthalpy", 0.0)),
        "rest_mass_energy_J": float(np.sum(m) * C_LIGHT**2),
    }

    forms["mechanical_total_J"] = (
        forms["translational_kinetic_J"]
        + forms["newtonian_gravitational_J"]
    )

    forms["tracked_total_J"] = sum(
        value for key, value in forms.items()
        if key.endswith("_J") and key != "tracked_total_J"
    )

    return forms


def sm19_nbody_acceleration_direct(
    positions_m, masses_kg, softening_m=0.0, chunk_size=128
):
    """Direct O(N^2) Newtonian acceleration with bounded temporary memory."""
    p = np.asarray(positions_m, dtype=np.float64)
    m = np.asarray(masses_kg, dtype=np.float64)

    n = len(m)
    if p.shape != (n, 3) or n < 2:
        raise ValueError("Need at least two bodies with positions shaped (N,3).")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(m)):
        raise ValueError("Positions and masses must be finite.")
    if np.any(m <= 0):
        raise ValueError("All masses must be positive.")
    if softening_m < 0:
        raise ValueError("Softening must be non-negative.")

    result = np.zeros_like(p)
    eps2 = float(softening_m) ** 2

    for start in range(0, n, int(chunk_size)):
        end = min(n, start + int(chunk_size))
        delta = p[None, :, :] - p[start:end, None, :]
        r2 = np.sum(delta * delta, axis=2) + eps2

        # Exclude each body's self-interaction.
        rows = np.arange(start, end)
        r2[np.arange(end - start), rows] = np.inf

        inv_r3 = np.zeros_like(r2)
        valid = np.isfinite(r2) & (r2 > 0)
        inv_r3[valid] = r2[valid] ** -1.5

        result[start:end] = (
            G_NEWTON
            * np.sum(
                delta * (m[None, :] * inv_r3)[:, :, None],
                axis=1,
            )
        )

    return result


def sm19_nbody_adaptive_simulation(
    positions_m,
    velocities_m_s,
    masses_kg,
    duration_s,
    dt_max_s,
    softening_m=0.0,
    eta=0.025,
    max_steps=200000,
    history_stride=1,
    additional_energy_J=None,
):
    """
    Adaptive-step velocity-Verlet N-body simulation.

    Inputs use SI units.
    Direct gravity is used; no Barnes-Hut approximation.
    """
    p = np.asarray(positions_m, dtype=np.float64).copy()
    v = np.asarray(velocities_m_s, dtype=np.float64).copy()
    m = np.asarray(masses_kg, dtype=np.float64).copy()

    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("positions_m must have shape (N,3).")
    if v.shape != p.shape or m.shape != (len(p),):
        raise ValueError("Velocity and mass dimensions do not match.")
    if len(p) < 2 or np.any(m <= 0):
        raise ValueError("At least two bodies with positive masses are required.")
    if duration_s <= 0 or dt_max_s <= 0 or not 0 < eta <= 0.1:
        raise ValueError("Invalid duration, timestep, or eta.")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(v)):
        raise ValueError("Initial state contains non-finite values.")

    initial_ledger = sm19_nbody_energy_ledger(
        p, v, m, softening_m, additional_energy_J
    )
    initial_energy = initial_ledger["mechanical_total_J"]

    history = [p.copy()]
    times = [0.0]
    t = 0.0
    step_count = 0
    min_dt = float("inf")
    max_acceleration = 0.0

    acceleration = sm19_nbody_acceleration_direct(
        p, m, softening_m
    )

    while t < duration_s and step_count < max_steps:
        a_norm = np.linalg.norm(acceleration, axis=1)
        max_acceleration = max(
            max_acceleration, float(np.max(a_norm))
        )

        # Find the nearest distinct-body separation.
        nearest = float("inf")
        max_relative_speed = 0.0

        for i in range(len(m)):
            delta = p[i + 1:] - p[i]
            if len(delta):
                distances = np.linalg.norm(delta, axis=1)
                nearest = min(nearest, float(np.min(distances)))

                relative = v[i + 1:] - v[i]
                if len(relative):
                    max_relative_speed = max(
                        max_relative_speed,
                        float(np.max(np.linalg.norm(relative, axis=1))),
                    )

        acceleration_scale = max(
            float(np.max(a_norm)), 1e-300
        )

        dynamical_dt = eta * np.sqrt(
            max(nearest, 1e-100) / acceleration_scale
        )

        crossing_dt = (
            eta * nearest / max_relative_speed
            if max_relative_speed > 0 else dt_max_s
        )

        dt = min(
            dt_max_s,
            dynamical_dt,
            crossing_dt,
            duration_s - t,
        )

        # Avoid a zero-length step caused by floating-point rounding.
        dt = max(dt, np.finfo(np.float64).eps * max(abs(t), 1.0))
        min_dt = min(min_dt, dt)

        # Velocity-Verlet position update.
        p_new = p + v * dt + 0.5 * acceleration * dt * dt

        a_new = sm19_nbody_acceleration_direct(
            p_new, m, softening_m
        )

        # Velocity update using both endpoint accelerations.
        v_new = v + 0.5 * (acceleration + a_new) * dt

        p, v, acceleration = p_new, v_new, a_new
        t += dt
        step_count += 1

        if step_count % max(1, int(history_stride)) == 0:
            history.append(p.copy())
            times.append(t)

    if not np.array_equal(history[-1], p):
        history.append(p.copy())
        times.append(t)

    final_ledger = sm19_nbody_energy_ledger(
        p, v, m, softening_m, additional_energy_J
    )
    final_energy = final_ledger["mechanical_total_J"]

    energy_delta = final_energy - initial_energy
    relative_energy_error = (
        abs(energy_delta) / abs(initial_energy)
        if initial_energy != 0 else None
    )

    total_mass = np.sum(m)
    initial_momentum = np.sum(m[:, None] * np.asarray(velocities_m_s), axis=0)
    final_momentum = np.sum(m[:, None] * v, axis=0)

    center_of_mass_initial = np.sum(
        m[:, None] * np.asarray(positions_m), axis=0
    ) / total_mass
    center_of_mass_final = np.sum(m[:, None] * p, axis=0) / total_mass

    return {
        "status": "success" if t >= duration_s else "max_steps_reached",
        "positions_m": p,
        "velocities_m_s": v,
        "masses_kg": m,
        "trajectory_m": np.asarray(history),
        "time_history_s": np.asarray(times),
        "duration_completed_s": float(t),
        "steps": int(step_count),
        "minimum_timestep_s": float(min_dt),
        "maximum_acceleration_m_s2": float(max_acceleration),
        "initial_energy_ledger": initial_ledger,
        "final_energy_ledger": final_ledger,
        "energy_change_J": float(energy_delta),
        "relative_mechanical_energy_error": relative_energy_error,
        "momentum_initial_kg_m_s": initial_momentum,
        "momentum_final_kg_m_s": final_momentum,
        "momentum_error_kg_m_s": float(
            np.linalg.norm(final_momentum - initial_momentum)
        ),
        "center_of_mass_drift_m": float(
            np.linalg.norm(center_of_mass_final - center_of_mass_initial)
        ),
        "solver": "adaptive velocity-Verlet, direct pairwise Newtonian gravity",
        "equations": [
            "F_ij = G*m_i*m_j*(r_j-r_i)/|r_j-r_i|^3",
            "a_i = sum_(j!=i) F_ij/m_i",
            "K = sum_i 0.5*m_i*|v_i|^2",
            "U = -G*sum_(i<j) m_i*m_j/|r_i-r_j|",
            "p_total = sum_i m_i*v_i",
            "r_COM = sum_i m_i*r_i / sum_i m_i",
            "r_(n+1) = r_n + v_n*dt + 0.5*a_n*dt^2",
            "v_(n+1) = v_n + 0.5*(a_n+a_(n+1))*dt",
            "E_mechanical = K + U",
            "relative_error = |E_final-E_initial|/|E_initial|",
            "E_rest = m*c^2",
            "E_total = K + U + E_internal + E_radiation + E_EM + ...",
        ],
        "energy_conservation_note": (
            "For an isolated Newtonian point-mass system, K+U is conserved. "
            "Other energy channels require additional physical models and "
            "must not be assumed constant when energy is exchanged."
        ),
    }


def sm19_render_nbody_4096(
    simulation,
    output_path="SM19_NBody_4096.png",
    width=4096,
    height=4096,
    trail_limit=1200,
    star_count=9000,
    temperature_K=None,
):
    """
    Render the evolved 3D N-body trajectories into one high-resolution image.
    Orthographic scientific projection; output is 4096x4096 by default.
    """
    from PIL import Image, ImageDraw
    import hashlib

    if width != 4096 or height != 4096:
        raise ValueError("This renderer is configured for exactly 4096x4096.")

    trajectory = np.asarray(simulation["trajectory_m"], dtype=np.float64)
    masses = np.asarray(simulation["masses_kg"], dtype=np.float64)
    final_positions = trajectory[-1]

    if len(final_positions) < 2:
        raise ValueError("At least two bodies are required.")

    # Camera: deterministic isometric-like projection.
    camera = np.array([
        [0.81649658, -0.40824829, 0.40824829],
        [0.0,         0.70710678, 0.70710678],
    ])
    projected = trajectory @ camera.T

    all_xy = projected.reshape(-1, 2)
    low = np.min(all_xy, axis=0)
    high = np.max(all_xy, axis=0)
    center = 0.5 * (low + high)
    span = max(float(np.max(high - low)), 1e-100)

    margin = 220
    scale = (min(width, height) - 2 * margin) / span

    def screen(xy):
        x = (xy[0] - center[0]) * scale + width / 2
        y = height / 2 - (xy[1] - center[1]) * scale
        return int(x), int(y)

    image = Image.new("RGB", (width, height), (2, 4, 12))
    draw = ImageDraw.Draw(image, "RGBA")

    # Deterministic star background.
    seed = hashlib.sha256(
        str(len(masses)).encode("utf-8")
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))

    for _ in range(int(star_count)):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        brightness = int(rng.integers(35, 145))
        radius = 1 if brightness < 110 else 2
        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(brightness, brightness, min(255, brightness+25), 210),
        )

    # Draw trajectories from older to newer positions.
    history = projected[-max(2, int(trail_limit)):]
    for body_index in range(len(masses)):
        points = [
            screen(frame[body_index])
            for frame in history
        ]
        if len(points) >= 2:
            draw.line(points, fill=(65, 155, 235, 115), width=2)

    # Physical temperature input affects star color only when supplied.
    temps = (
        np.asarray(temperature_K, dtype=np.float64)
        if temperature_K is not None else None
    )
    if temps is not None and temps.shape != (len(masses),):
        raise ValueError("temperature_K must contain one value per body.")

    mass_scale = np.sqrt(masses / np.max(masses))
    for i, pos in enumerate(final_positions):
        x, y = screen(projected[-1, i])
        radius = int(np.clip(3 + 13 * mass_scale[i], 3, 24))

        if temps is None:
            color = (225, 235, 255)
        else:
            temp = max(float(temps[i]), 1.0)
            # Approximate blackbody color-temperature visualization.
            t = np.clip(temp / 12000.0, 0.05, 2.0)
            color = (
                int(255 * min(1.0, 1.2*t)),
                int(220 * min(1.0, t)),
                int(255 * min(1.0, 0.35 + 0.65*t)),
            )

        # Glow layers.
        draw.ellipse(
            (x-radius*3, y-radius*3, x+radius*3, y+radius*3),
            fill=(*color, 18),
        )
        draw.ellipse(
            (x-radius*2, y-radius*2, x+radius*2, y+radius*2),
            fill=(*color, 38),
        )
        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(*color, 255),
        )

    draw.text(
        (70, 65),
        "SM19 | DIRECT N-BODY GRAVITY | 4096 x 4096",
        fill=(190, 220, 255, 255),
    )
    draw.text(
        (70, 105),
        f"Elapsed simulation time: {simulation['duration_completed_s']:.6e} s",
        fill=(160, 190, 225, 255),
    )
    draw.text(
        (70, 145),
        f"Bodies: {len(masses)} | Steps: {simulation['steps']}",
        fill=(160, 190, 225, 255),
    )

    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)

    return {
        "status": "success",
        "path": str(path.resolve()),
        "width": width,
        "height": height,
        "format": "PNG",
        "bodies": int(len(masses)),
        "trajectory_frames_rendered": int(len(history)),
    }


def sm19_nbody_full_run(
    positions_m,
    velocities_m_s,
    masses_kg,
    duration_s,
    dt_max_s,
    output_path="SM19_NBody_4096.png",
    softening_m=0.0,
    additional_energy_J=None,
):
    """Run the simulation, render one 4096 image, and save its JSON report."""
    result = sm19_nbody_adaptive_simulation(
        positions_m=positions_m,
        velocities_m_s=velocities_m_s,
        masses_kg=masses_kg,
        duration_s=duration_s,
        dt_max_s=dt_max_s,
        softening_m=softening_m,
        additional_energy_J=additional_energy_J,
    )

    render = sm19_render_nbody_4096(
        result,
        output_path=output_path,
    )

    report = {
        "simulation": {
            key: value for key, value in result.items()
            if not isinstance(value, np.ndarray)
        },
        "render": render,
        "units": {
            "position": "m",
            "velocity": "m/s",
            "mass": "kg",
            "time": "s",
            "energy": "J",
            "momentum": "kg*m/s",
            "acceleration": "m/s^2",
        },
        "accuracy_warning": (
            "Numerical error is measured, not assumed to be zero. "
            "This is Newtonian point-mass gravity. It does not solve "
            "general relativity, hydrodynamics, radiation transport, "
            "magnetohydrodynamics, or nuclear reactions."
        ),
    }

    report_path = Path(output_path).with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    return {
        "status": result["status"],
        "image": render,
        "report_path": str(report_path.resolve()),
        "energy_error": result["relative_mechanical_energy_error"],
        "momentum_error": result["momentum_error_kg_m_s"],
        "steps": result["steps"],
    }

# ================================================================
# SM19 ADVANCED N-BODY ENGINE
# Direct gravity | Adaptive velocity-Verlet | Energy conservation
# 4096x4096 scientific renderer | SI units
# ================================================================

def sm19_nbody_energy_ledger(
    positions_m,
    velocities_m_s,
    masses_kg,
    softening_m=0.0,
    additional_energy_J=None,
):
    """
    Energy ledger in joules.

    Mechanical energy is calculated from the N-body state.
    Other energy forms are accepted as measured/modelled inputs.
    They are NOT fabricated or inferred from point-mass gravity.
    """
    p = np.asarray(positions_m, dtype=np.float64)
    v = np.asarray(velocities_m_s, dtype=np.float64)
    m = np.asarray(masses_kg, dtype=np.float64)

    kinetic = 0.5 * np.sum(m[:, None] * v * v)
    gravitational = 0.0
    eps2 = float(softening_m) ** 2

    for i in range(len(m)):
        delta = p[i + 1:] - p[i]
        if len(delta):
            r2 = np.sum(delta * delta, axis=1) + eps2
            valid = r2 > 0
            gravitational -= G_NEWTON * m[i] * np.sum(
                m[i + 1:][valid] / np.sqrt(r2[valid])
            )

    supplied = dict(additional_energy_J or {})

    forms = {
        "translational_kinetic_J": float(kinetic),
        "newtonian_gravitational_J": float(gravitational),
        "rotational_kinetic_J": float(supplied.get("rotational", 0.0)),
        "thermal_internal_J": float(supplied.get("thermal", 0.0)),
        "chemical_J": float(supplied.get("chemical", 0.0)),
        "nuclear_binding_J": float(supplied.get("nuclear", 0.0)),
        "electromagnetic_field_J": float(supplied.get("electromagnetic", 0.0)),
        "radiation_J": float(supplied.get("radiation", 0.0)),
        "elastic_J": float(supplied.get("elastic", 0.0)),
        "fluid_internal_J": float(supplied.get("fluid_internal", 0.0)),
        "enthalpy_J": float(supplied.get("enthalpy", 0.0)),
        "rest_mass_energy_J": float(np.sum(m) * C_LIGHT**2),
    }

    forms["mechanical_total_J"] = (
        forms["translational_kinetic_J"]
        + forms["newtonian_gravitational_J"]
    )

    forms["tracked_total_J"] = sum(
        value for key, value in forms.items()
        if key.endswith("_J") and key != "tracked_total_J"
    )

    return forms


def sm19_nbody_acceleration_direct(
    positions_m, masses_kg, softening_m=0.0, chunk_size=128
):
    """Direct O(N^2) Newtonian acceleration with bounded temporary memory."""
    p = np.asarray(positions_m, dtype=np.float64)
    m = np.asarray(masses_kg, dtype=np.float64)

    n = len(m)
    if p.shape != (n, 3) or n < 2:
        raise ValueError("Need at least two bodies with positions shaped (N,3).")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(m)):
        raise ValueError("Positions and masses must be finite.")
    if np.any(m <= 0):
        raise ValueError("All masses must be positive.")
    if softening_m < 0:
        raise ValueError("Softening must be non-negative.")

    result = np.zeros_like(p)
    eps2 = float(softening_m) ** 2

    for start in range(0, n, int(chunk_size)):
        end = min(n, start + int(chunk_size))
        delta = p[None, :, :] - p[start:end, None, :]
        r2 = np.sum(delta * delta, axis=2) + eps2

        # Exclude each body's self-interaction.
        rows = np.arange(start, end)
        r2[np.arange(end - start), rows] = np.inf

        inv_r3 = np.zeros_like(r2)
        valid = np.isfinite(r2) & (r2 > 0)
        inv_r3[valid] = r2[valid] ** -1.5

        result[start:end] = (
            G_NEWTON
            * np.sum(
                delta * (m[None, :] * inv_r3)[:, :, None],
                axis=1,
            )
        )

    return result


def sm19_nbody_adaptive_simulation(
    positions_m,
    velocities_m_s,
    masses_kg,
    duration_s,
    dt_max_s,
    softening_m=0.0,
    eta=0.025,
    max_steps=200000,
    history_stride=1,
    additional_energy_J=None,
):
    """
    Adaptive-step velocity-Verlet N-body simulation.

    Inputs use SI units.
    Direct gravity is used; no Barnes-Hut approximation.
    """
    p = np.asarray(positions_m, dtype=np.float64).copy()
    v = np.asarray(velocities_m_s, dtype=np.float64).copy()
    m = np.asarray(masses_kg, dtype=np.float64).copy()

    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("positions_m must have shape (N,3).")
    if v.shape != p.shape or m.shape != (len(p),):
        raise ValueError("Velocity and mass dimensions do not match.")
    if len(p) < 2 or np.any(m <= 0):
        raise ValueError("At least two bodies with positive masses are required.")
    if duration_s <= 0 or dt_max_s <= 0 or not 0 < eta <= 0.1:
        raise ValueError("Invalid duration, timestep, or eta.")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(v)):
        raise ValueError("Initial state contains non-finite values.")

    initial_ledger = sm19_nbody_energy_ledger(
        p, v, m, softening_m, additional_energy_J
    )
    initial_energy = initial_ledger["mechanical_total_J"]

    history = [p.copy()]
    times = [0.0]
    t = 0.0
    step_count = 0
    min_dt = float("inf")
    max_acceleration = 0.0

    acceleration = sm19_nbody_acceleration_direct(
        p, m, softening_m
    )

    while t < duration_s and step_count < max_steps:
        a_norm = np.linalg.norm(acceleration, axis=1)
        max_acceleration = max(
            max_acceleration, float(np.max(a_norm))
        )

        # Find the nearest distinct-body separation.
        nearest = float("inf")
        max_relative_speed = 0.0

        for i in range(len(m)):
            delta = p[i + 1:] - p[i]
            if len(delta):
                distances = np.linalg.norm(delta, axis=1)
                nearest = min(nearest, float(np.min(distances)))

                relative = v[i + 1:] - v[i]
                if len(relative):
                    max_relative_speed = max(
                        max_relative_speed,
                        float(np.max(np.linalg.norm(relative, axis=1))),
                    )

        acceleration_scale = max(
            float(np.max(a_norm)), 1e-300
        )

        dynamical_dt = eta * np.sqrt(
            max(nearest, 1e-100) / acceleration_scale
        )

        crossing_dt = (
            eta * nearest / max_relative_speed
            if max_relative_speed > 0 else dt_max_s
        )

        dt = min(
            dt_max_s,
            dynamical_dt,
            crossing_dt,
            duration_s - t,
        )

        # Avoid a zero-length step caused by floating-point rounding.
        dt = max(dt, np.finfo(np.float64).eps * max(abs(t), 1.0))
        min_dt = min(min_dt, dt)

        # Velocity-Verlet position update.
        p_new = p + v * dt + 0.5 * acceleration * dt * dt

        a_new = sm19_nbody_acceleration_direct(
            p_new, m, softening_m
        )

        # Velocity update using both endpoint accelerations.
        v_new = v + 0.5 * (acceleration + a_new) * dt

        p, v, acceleration = p_new, v_new, a_new
        t += dt
        step_count += 1

        if step_count % max(1, int(history_stride)) == 0:
            history.append(p.copy())
            times.append(t)

    if not np.array_equal(history[-1], p):
        history.append(p.copy())
        times.append(t)

    final_ledger = sm19_nbody_energy_ledger(
        p, v, m, softening_m, additional_energy_J
    )
    final_energy = final_ledger["mechanical_total_J"]

    energy_delta = final_energy - initial_energy
    relative_energy_error = (
        abs(energy_delta) / abs(initial_energy)
        if initial_energy != 0 else None
    )

    total_mass = np.sum(m)
    initial_momentum = np.sum(m[:, None] * np.asarray(velocities_m_s), axis=0)
    final_momentum = np.sum(m[:, None] * v, axis=0)

    center_of_mass_initial = np.sum(
        m[:, None] * np.asarray(positions_m), axis=0
    ) / total_mass
    center_of_mass_final = np.sum(m[:, None] * p, axis=0) / total_mass

    return {
        "status": "success" if t >= duration_s else "max_steps_reached",
        "positions_m": p,
        "velocities_m_s": v,
        "masses_kg": m,
        "trajectory_m": np.asarray(history),
        "time_history_s": np.asarray(times),
        "duration_completed_s": float(t),
        "steps": int(step_count),
        "minimum_timestep_s": float(min_dt),
        "maximum_acceleration_m_s2": float(max_acceleration),
        "initial_energy_ledger": initial_ledger,
        "final_energy_ledger": final_ledger,
        "energy_change_J": float(energy_delta),
        "relative_mechanical_energy_error": relative_energy_error,
        "momentum_initial_kg_m_s": initial_momentum,
        "momentum_final_kg_m_s": final_momentum,
        "momentum_error_kg_m_s": float(
            np.linalg.norm(final_momentum - initial_momentum)
        ),
        "center_of_mass_drift_m": float(
            np.linalg.norm(center_of_mass_final - center_of_mass_initial)
        ),
        "solver": "adaptive velocity-Verlet, direct pairwise Newtonian gravity",
        "equations": [
            "F_ij = G*m_i*m_j*(r_j-r_i)/|r_j-r_i|^3",
            "a_i = sum_(j!=i) F_ij/m_i",
            "K = sum_i 0.5*m_i*|v_i|^2",
            "U = -G*sum_(i<j) m_i*m_j/|r_i-r_j|",
            "p_total = sum_i m_i*v_i",
            "r_COM = sum_i m_i*r_i / sum_i m_i",
            "r_(n+1) = r_n + v_n*dt + 0.5*a_n*dt^2",
            "v_(n+1) = v_n + 0.5*(a_n+a_(n+1))*dt",
            "E_mechanical = K + U",
            "relative_error = |E_final-E_initial|/|E_initial|",
            "E_rest = m*c^2",
            "E_total = K + U + E_internal + E_radiation + E_EM + ...",
        ],
        "energy_conservation_note": (
            "For an isolated Newtonian point-mass system, K+U is conserved. "
            "Other energy channels require additional physical models and "
            "must not be assumed constant when energy is exchanged."
        ),
    }


def sm19_render_nbody_4096(
    simulation,
    output_path="SM19_NBody_4096.png",
    width=4096,
    height=4096,
    trail_limit=1200,
    star_count=9000,
    temperature_K=None,
):
    """
    Render the evolved 3D N-body trajectories into one high-resolution image.
    Orthographic scientific projection; output is 4096x4096 by default.
    """
    from PIL import Image, ImageDraw
    import hashlib

    if width != 4096 or height != 4096:
        raise ValueError("This renderer is configured for exactly 4096x4096.")

    trajectory = np.asarray(simulation["trajectory_m"], dtype=np.float64)
    masses = np.asarray(simulation["masses_kg"], dtype=np.float64)
    final_positions = trajectory[-1]

    if len(final_positions) < 2:
        raise ValueError("At least two bodies are required.")

    # Camera: deterministic isometric-like projection.
    camera = np.array([
        [0.81649658, -0.40824829, 0.40824829],
        [0.0,         0.70710678, 0.70710678],
    ])
    projected = trajectory @ camera.T

    all_xy = projected.reshape(-1, 2)
    low = np.min(all_xy, axis=0)
    high = np.max(all_xy, axis=0)
    center = 0.5 * (low + high)
    span = max(float(np.max(high - low)), 1e-100)

    margin = 220
    scale = (min(width, height) - 2 * margin) / span

    def screen(xy):
        x = (xy[0] - center[0]) * scale + width / 2
        y = height / 2 - (xy[1] - center[1]) * scale
        return int(x), int(y)

    image = Image.new("RGB", (width, height), (2, 4, 12))
    draw = ImageDraw.Draw(image, "RGBA")

    # Deterministic star background.
    seed = hashlib.sha256(
        str(len(masses)).encode("utf-8")
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], "little"))

    for _ in range(int(star_count)):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        brightness = int(rng.integers(35, 145))
        radius = 1 if brightness < 110 else 2
        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(brightness, brightness, min(255, brightness+25), 210),
        )

    # Draw trajectories from older to newer positions.
    history = projected[-max(2, int(trail_limit)):]
    for body_index in range(len(masses)):
        points = [
            screen(frame[body_index])
            for frame in history
        ]
        if len(points) >= 2:
            draw.line(points, fill=(65, 155, 235, 115), width=2)

    # Physical temperature input affects star color only when supplied.
    temps = (
        np.asarray(temperature_K, dtype=np.float64)
        if temperature_K is not None else None
    )
    if temps is not None and temps.shape != (len(masses),):
        raise ValueError("temperature_K must contain one value per body.")

    mass_scale = np.sqrt(masses / np.max(masses))
    for i, pos in enumerate(final_positions):
        x, y = screen(projected[-1, i])
        radius = int(np.clip(3 + 13 * mass_scale[i], 3, 24))

        if temps is None:
            color = (225, 235, 255)
        else:
            temp = max(float(temps[i]), 1.0)
            # Approximate blackbody color-temperature visualization.
            t = np.clip(temp / 12000.0, 0.05, 2.0)
            color = (
                int(255 * min(1.0, 1.2*t)),
                int(220 * min(1.0, t)),
                int(255 * min(1.0, 0.35 + 0.65*t)),
            )

        # Glow layers.
        draw.ellipse(
            (x-radius*3, y-radius*3, x+radius*3, y+radius*3),
            fill=(*color, 18),
        )
        draw.ellipse(
            (x-radius*2, y-radius*2, x+radius*2, y+radius*2),
            fill=(*color, 38),
        )
        draw.ellipse(
            (x-radius, y-radius, x+radius, y+radius),
            fill=(*color, 255),
        )

    draw.text(
        (70, 65),
        "SM19 | DIRECT N-BODY GRAVITY | 4096 x 4096",
        fill=(190, 220, 255, 255),
    )
    draw.text(
        (70, 105),
        f"Elapsed simulation time: {simulation['duration_completed_s']:.6e} s",
        fill=(160, 190, 225, 255),
    )
    draw.text(
        (70, 145),
        f"Bodies: {len(masses)} | Steps: {simulation['steps']}",
        fill=(160, 190, 225, 255),
    )

    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)

    return {
        "status": "success",
        "path": str(path.resolve()),
        "width": width,
        "height": height,
        "format": "PNG",
        "bodies": int(len(masses)),
        "trajectory_frames_rendered": int(len(history)),
    }


def sm19_nbody_full_run(
    positions_m,
    velocities_m_s,
    masses_kg,
    duration_s,
    dt_max_s,
    output_path="SM19_NBody_4096.png",
    softening_m=0.0,
    additional_energy_J=None,
):
    """Run the simulation, render one 4096 image, and save its JSON report."""
    result = sm19_nbody_adaptive_simulation(
        positions_m=positions_m,
        velocities_m_s=velocities_m_s,
        masses_kg=masses_kg,
        duration_s=duration_s,
        dt_max_s=dt_max_s,
        softening_m=softening_m,
        additional_energy_J=additional_energy_J,
    )

    render = sm19_render_nbody_4096(
        result,
        output_path=output_path,
    )

    report = {
        "simulation": {
            key: value for key, value in result.items()
            if not isinstance(value, np.ndarray)
        },
        "render": render,
        "units": {
            "position": "m",
            "velocity": "m/s",
            "mass": "kg",
            "time": "s",
            "energy": "J",
            "momentum": "kg*m/s",
            "acceleration": "m/s^2",
        },
        "accuracy_warning": (
            "Numerical error is measured, not assumed to be zero. "
            "This is Newtonian point-mass gravity. It does not solve "
            "general relativity, hydrodynamics, radiation transport, "
            "magnetohydrodynamics, or nuclear reactions."
        ),
    }

    report_path = Path(output_path).with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, default=str),
        encoding="utf-8",
    )

    return {
        "status": result["status"],
        "image": render,
        "report_path": str(report_path.resolve()),
        "energy_error": result["relative_mechanical_energy_error"],
        "momentum_error": result["momentum_error_kg_m_s"],
        "steps": result["steps"],
    }

if __name__ == "__main__":
    print("SM19 Scientific Astrophysics Renderer — standalone test")
    print(json.dumps(sm19_self_test(),indent=2,default=str))
    interactive_test()
