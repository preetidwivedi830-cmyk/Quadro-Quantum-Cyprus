"""Web adapters for the user's original Anjay SM modules.

These adapters do not replace the scientific programs. They call the classes,
methods and calculation functions already present in sm1.py ... sm20.py and
sm19.py. When a request does not contain enough physical inputs, they return a
clear requirement message instead of silently inventing values.
"""
from __future__ import annotations

import importlib
import math
import re
import uuid
from pathlib import Path
from typing import Any, Optional


def _number(text: str, patterns: tuple[str, ...]) -> Optional[float]:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                value = float(match.group(1).replace(",", ""))
                if math.isfinite(value):
                    return value
            except (ValueError, TypeError):
                continue
    return None


def _mass_kg(text: str, solar_mass: float) -> Optional[float]:
    value = _number(text, (
        r"(?:mass\s*(?:=|of|is|:)?\s*)([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:kg|kilograms?)\b",
        r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*kg\b",
    ))
    if value is not None:
        return value
    solar = _number(text, (
        r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:solar\s*masses?|m☉|m_sun)\b",
        r"(?:mass\s*(?:=|of|is|:)?\s*)([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:solar\s*masses?|m☉|m_sun)\b",
    ))
    if solar is not None:
        return solar * solar_mass
    if re.search(r"\b(the\s+)?sun\b", text, re.I):
        return solar_mass
    return None


def _radius_m(text: str, solar_radius: float) -> Optional[float]:
    value = _number(text, (
        r"(?:radius\s*(?:=|of|is|:)?\s*)([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:m|metres?|meters?)\b",
        r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:m|metres?|meters?)\b",
    ))
    if value is not None:
        return value
    solar = _number(text, (
        r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:solar\s*radii|r☉|r_sun)\b",
    ))
    if solar is not None:
        return solar * solar_radius
    if re.search(r"\b(the\s+)?sun\b", text, re.I):
        return solar_radius
    return None


def _temperature_K(text: str) -> Optional[float]:
    return _number(text, (
        r"(?:temperature\s*(?:=|of|is|:)?\s*)([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:k|kelvin)\b",
        r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:k|kelvin)\b",
    ))


def _redshift(text: str) -> Optional[float]:
    return _number(text, (
        r"(?:redshift|\bz\s*=)\s*([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)",
    ))


def _density(text: str) -> Optional[float]:
    return _number(text, (
        r"(?:electron\s+)?density\s*(?:=|of|is|:)?\s*([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:m\^?[- ]?3|m\^-3|per\s*cubic\s*met(?:er|re)s?)?",
        r"([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(?:m\^?[- ]?3|m\^-3)\b",
    ))


def _clean(value: Any, depth: int = 0) -> Any:
    if depth > 7:
        return "[nested value omitted]"
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            if value.size <= 1000:
                return _clean(value.tolist(), depth + 1)
            return {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _clean(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v, depth + 1) for v in value[:200]]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _clean(value.item(), depth + 1)
        except Exception:
            pass
    return str(value)


def _sm19_run(prompt: str, media_dir: Path) -> dict[str, Any]:
    sm19 = importlib.import_module("sm19")
    lowered = prompt.lower()
    if any(word in lowered for word in ("video", "movie", "fly-through", "fly through")):
        ext = ".mp4"
    elif any(word in lowered for word in ("animation", "animate", "rotating star")):
        ext = ".gif"
    else:
        ext = ".png"
    output = media_dir / f"sm19_nl_{uuid.uuid4().hex}{ext}"
    cfg = sm19.SM19Config(
        width=640, height=360, fps=8, max_particles=100_000,
        chunk_size=8192, use_cuda=False, random_seed=19,
        output_dir=str(media_dir),
    )
    result = sm19.execute_request(
        prompt,
        resolution=48,
        config=cfg,
        output_path=str(output),
        show=False,
        size=320,
        frames=24,
        fps=8,
        n_particles=800,
        raytrace_width=160,
        steps=80,
        duration_seconds=3,
    )
    if not isinstance(result, dict):
        return {"status": "success", "module": "SM19", "result": _clean(result)}
    if result.get("status") == "error":
        return {"status": "unsupported", "module": "SM19", "error": result.get("error"), "requested_mode": result.get("mode")}
    payload = dict(result)
    figure = payload.pop("figure", None)
    if figure is not None and not output.exists():
        figure.savefig(output, dpi=110, bbox_inches="tight")
        try:
            import matplotlib.pyplot as plt
            plt.close(figure)
        except Exception:
            pass
    file_path = None
    for key in ("path", "output_path", "image_path", "video_path"):
        candidate = payload.get(key)
        if isinstance(candidate, str) and Path(candidate).is_file():
            file_path = Path(candidate)
            break
    if file_path is None and output.is_file():
        file_path = output
    return {
        "status": "success",
        "module": "SM19",
        "mode": payload.get("mode", "SM19 local route"),
        "result": _clean(payload),
        "media_file": str(file_path) if file_path else None,
    }


def route_science_request(prompt: str, media_dir: Path) -> Optional[dict[str, Any]]:
    """Dispatch common natural-language requests to the user's existing SM classes."""
    text = prompt.strip()
    low = text.lower()
    if not text:
        return None

    # The user's separate SM19 Big Bang-style plasma-expansion animation program.
    if any(k in low for k in ("big bang", "cosmic expansion", "primordial plasma", "hot plasma expansion")):
        bigbang = importlib.import_module("sm19_bigbang_blast")
        output = media_dir / f"sm19_bigbang_{uuid.uuid4().hex}.mp4"
        preview = output.with_name(output.stem + "_preview.png")
        report = output.with_name(output.stem + "_report.json")
        result = bigbang.render(
            str(output), str(preview), str(report),
            width=640, height=360, fps=12, duration=4.0, particles=2500, seed=19019,
        )
        result = dict(result)
        result["media_file"] = str(output)
        result["preview_file"] = str(preview)
        result["report_file"] = str(report)
        return {"status": "success", "module": "SM19 Big Bang", "operation": "hot_plasma_expansion_video", "result": _clean(result), "media_file": str(output)}

    # SM19 is the user's broad renderer / local scientific visualisation program.
    sm19_intent = any(k in low for k in (
        "sm19", "render", "visuali", "animation", "animate", "nebula",
        "black hole image", "black-hole image", "solar system", "star image",
        "scientific image", "scientific video", "fly-through", "fly through",
        "effective temperature of the sun", "temperature of the sun", "sun's temperature",
        "solar temperature",
    ))
    if sm19_intent:
        return _sm19_run(text, media_dir)

    # SM1: exact integer and combinatoric operations from ExtremeNumberEngine.
    if "factorial" in low:
        import sm1
        n = _number(low, (r"factorial\s*(?:of|\()?\s*(\d+)", r"(\d+)\s*!"))
        if n is None:
            return {"status": "needs_input", "module": "SM1", "message": "Give an integer, for example: factorial of 12."}
        return {"status": "success", "module": "SM1", "operation": "factorial", "result": _clean(sm1.ExtremeNumberEngine().factorial(int(n)))}
    if "combination" in low or "choose" in low:
        import sm1
        vals = re.findall(r"\d+", low)
        if len(vals) < 2:
            return {"status": "needs_input", "module": "SM1", "message": "Give n and k, for example: combination 10 choose 3."}
        return {"status": "success", "module": "SM1", "operation": "combination", "result": _clean(sm1.ExtremeNumberEngine().combination(int(vals[0]), int(vals[1])))}

    # SM19: exact photon relationships from the user's equation catalogue.
    if "photon energy" in low or "photon frequency" in low:
        import sm19
        wavelength_nm = _number(text, (
            r"wavelength\s*(?:=|of|is|:)?\s*([\d.eE+-]+)\s*nm\b",
            r"([\d.eE+-]+)\s*nm\b",
        ))
        wavelength_m = _number(text, (
            r"wavelength\s*(?:=|of|is|:)?\s*([\d.eE+-]+)\s*m\b",
        ))
        if wavelength_nm is None and wavelength_m is None:
            return {"status": "needs_input", "module": "SM19", "message": "Give a wavelength, for example 500 nm."}
        props = {"wavelength_m": wavelength_m if wavelength_m is not None else wavelength_nm * 1e-9}
        result = sm19.sm19_compute_physics(props, spectrum_points=32)
        return {"status": "success", "module": "SM19", "operation": "photon_energy_and_frequency", "inputs": props, "result": _clean(result)}

    # SM9: the original RadiationTransportModule wrapper.
    if any(k in low for k in ("wien", "blackbody spectrum", "blackbody flux", "radiation pressure", "radiation energy density")):
        import sm9
        t = _temperature_K(text)
        if t is None:
            return {"status": "needs_input", "module": "SM9", "message": "Specify temperature in kelvin, e.g. 5778 K."}
        if "wien" in low or "peak wavelength" in low:
            result = sm9.ANJAY_SM9.calculate("wien", temperature=t)
            operation = "wien_peak_wavelength"
        elif "radiation pressure" in low:
            energy = _number(text, (r"energy\s*density\s*(?:=|of|is|:)?\s*([\d.eE+-]+)",))
            if energy is None:
                return {"status": "needs_input", "module": "SM9", "message": "SM9 radiation pressure requires energy density in J/m³."}
            result = sm9.ANJAY_SM9.calculate("radiation_pressure", energy_density=energy)
            operation = "radiation_pressure"
        elif "blackbody flux" in low or "surface flux" in low:
            result = sm9.ANJAY_SM9.calculate("blackbody_flux", temperature=t)
            operation = "blackbody_flux"
        else:
            result = sm9.ANJAY_SM9.calculate("radiation_energy", temperature=t)
            operation = "radiation_energy_density"
        return {"status": "success", "module": "SM9", "operation": operation, "inputs": {"temperature_K": t}, "result": _clean(result)}

    # SM10: original plasma wrapper with explicit required inputs.
    if any(k in low for k in ("plasma frequency", "debye length", "alfven velocity", "alfven speed")):
        import sm10
        density = _density(text)
        temperature = _temperature_K(text)
        if density is None:
            return {"status": "needs_input", "module": "SM10", "message": "Specify plasma number density in m⁻³, for example density 1e18 m^-3."}
        if "debye" in low:
            if temperature is None:
                return {"status": "needs_input", "module": "SM10", "message": "Debye length also needs temperature in kelvin."}
            result = sm10.ANJAY_SM10.calculate("debye_length", temperature=temperature, density=density)
            operation = "debye_length"
        elif "alfven" in low:
            magnetic = _number(text, (r"magnetic\s+field\s*(?:=|of|is|:)?\s*([\d.eE+-]+)",))
            if magnetic is None:
                return {"status": "needs_input", "module": "SM10", "message": "Alfvén velocity also needs magnetic field strength in tesla."}
            result = sm10.ANJAY_SM10.calculate("alfven", magnetic_field=magnetic, density=density)
            operation = "alfven_velocity"
        else:
            result = sm10.ANJAY_SM10.calculate("plasma_frequency", density=density)
            operation = "plasma_frequency"
        return {"status": "success", "module": "SM10", "operation": operation, "inputs": {"density_m-3": density, "temperature_K": temperature}, "result": _clean(result)}

    # SM11: original cosmology wrapper.
    if any(k in low for k in ("cosmic age", "age of the universe", "lookback time", "comoving distance", "luminosity distance", "hubble parameter")):
        import sm11
        z = _redshift(text)
        if z is None:
            z = 0.0 if "age of the universe" in low or "cosmic age" in low else None
        if z is None:
            return {"status": "needs_input", "module": "SM11", "message": "Specify a redshift, for example z=2.5."}
        if "lookback" in low:
            op = "lookback"
        elif "comoving" in low:
            op = "comoving_distance"
        elif "luminosity distance" in low:
            op = "luminosity_distance"
        elif "hubble" in low:
            op = "hubble"
        else:
            op = "age"
        result = sm11.ANJAY_SM11.calculate(op, redshift=z)
        return {"status": "success", "module": "SM11", "operation": op, "inputs": {"redshift": z}, "result": _clean(result)}

    # SM12: exact quantum program operations which need no extra matrices/state.
    if "bell state" in low:
        import sm12
        result = sm12.ANJAY_SM12.run("bell_state", index=0)
        return {"status": "success", "module": "SM12", "operation": "bell_state", "result": _clean(result)}
    if "particle in a box" in low or "particle in box" in low:
        import sm12
        n = int(_number(text, (r"(?:n|level)\s*(?:=|is)?\s*(\d+)",)) or 1)
        mass = _number(text, (r"mass\s*(?:=|is|of|:)?\s*([\d.eE+-]+)\s*kg",))
        length = _number(text, (r"length\s*(?:=|is|of|:)?\s*([\d.eE+-]+)\s*m",))
        if mass is None or length is None:
            return {"status": "needs_input", "module": "SM12", "message": "Particle-in-a-box energy needs mass in kg and box length in metres."}
        result = sm12.ANJAY_SM12.run("box_energy", n=n, mass=mass, length=length)
        return {"status": "success", "module": "SM12", "operation": "box_energy", "inputs": {"n": n, "mass_kg": mass, "length_m": length}, "result": _clean(result)}
    if "harmonic oscillator" in low or "oscillator energy" in low:
        import sm12
        n = int(_number(text, (r"(?:n|level)\s*(?:=|is)?\s*(\d+)",)) or 0)
        omega = _number(text, (r"(?:omega|angular frequency|frequency)\s*(?:=|is|of|:)?\s*([\d.eE+-]+)",))
        if omega is None:
            return {"status": "needs_input", "module": "SM12", "message": "Harmonic-oscillator energy needs angular frequency omega in rad/s."}
        result = sm12.ANJAY_SM12.run("oscillator_energy", n=n, omega=omega)
        return {"status": "success", "module": "SM12", "operation": "oscillator_energy", "inputs": {"n": n, "omega_rad_s": omega}, "result": _clean(result)}

    # SM3 / SM4 / SM14 / SM17: user's astrophysics and relativity engines.
    if any(k in low for k in ("schwarzschild radius", "event horizon radius", "escape velocity", "orbital period", "circular orbit velocity")):
        import sm3, sm4, sm14, sm17, sm19
        mass = _mass_kg(text, sm19.M_SUN)
        radius = _radius_m(text, sm19.R_SUN)
        if "schwarzschild" in low or "event horizon" in low:
            if mass is None:
                return {"status": "needs_input", "module": "SM3/SM4/SM17", "message": "Specify mass in kg or solar masses, e.g. mass 10 solar masses."}
            result = sm3.ExtremeAstrophysicsEngine().schwarzschild_radius(mass)
            return {"status": "success", "module": "SM3", "operation": "schwarzschild_radius", "inputs": {"mass_kg": mass}, "result": _clean(result)}
        if mass is None or radius is None:
            return {"status": "needs_input", "module": "SM3/SM14", "message": "Specify mass and radius (kg and metres, or solar masses and solar radii)."}
        if "orbital period" in low:
            result = sm3.ExtremeAstrophysicsEngine().orbital_period(mass, radius)
            operation = "orbital_period"
        elif "circular orbit" in low:
            result = sm3.ExtremeAstrophysicsEngine().circular_orbit_velocity(mass, radius)
            operation = "circular_orbit_velocity"
        else:
            result = sm3.ExtremeAstrophysicsEngine().escape_velocity(mass, radius)
            operation = "escape_velocity"
        return {"status": "success", "module": "SM3", "operation": operation, "inputs": {"mass_kg": mass, "radius_m": radius}, "result": _clean(result)}

    # SM8: existing stellar physics methods.
    if any(k in low for k in ("stellar effective temperature", "effective temperature", "stellar luminosity", "surface gravity of star", "blackbody luminosity")):
        import sm8, sm19
        mass = _mass_kg(text, sm19.M_SUN)
        radius = _radius_m(text, sm19.R_SUN)
        luminosity = _number(text, (r"luminosity\s*(?:=|of|is|:)?\s*([\d.eE+-]+)\s*(?:w|watts?)\b",))
        if "effective temperature" in low:
            if luminosity is None or radius is None:
                return {"status": "needs_input", "module": "SM8", "message": "Effective temperature requires luminosity (W) and radius (m)."}
            result = sm8.StellarPhysics.effective_temperature(luminosity, radius)
            operation = "effective_temperature"
        elif "stellar luminosity" in low or "blackbody luminosity" in low:
            t = _temperature_K(text)
            if t is None or radius is None:
                return {"status": "needs_input", "module": "SM8", "message": "Stellar luminosity requires temperature (K) and radius (m)."}
            result = sm8.StellarPhysics.luminosity_from_radius_temperature(radius, t)
            operation = "luminosity_from_radius_temperature"
        else:
            if mass is None or radius is None:
                return {"status": "needs_input", "module": "SM8", "message": "Surface gravity requires mass (kg) and radius (m)."}
            result = sm8.StellarPhysics.surface_gravity(mass, radius)
            operation = "surface_gravity"
        return {"status": "success", "module": "SM8", "operation": operation, "result": _clean(result)}

    # SM14 object report gives multiple physical quantities from the user's engine.
    if "analyze object" in low or "object report" in low:
        import sm14, sm19
        mass = _mass_kg(text, sm19.M_SUN)
        radius = _radius_m(text, sm19.R_SUN)
        if mass is None or radius is None:
            return {"status": "needs_input", "module": "SM14", "message": "SM14 object analysis needs mass and radius."}
        return {"status": "success", "module": "SM14", "operation": "analyze_object", "result": _clean(sm14.SM14().analyze_object(mass, radius))}

    # SM15: symbolic calculations using the user's existing symbolic engine.
    if any(k in low for k in ("simplify", "factorize", "factorise", "symbolic expression")):
        import sm15
        match = re.search(r"(?:simplify|factori[sz]e|symbolic expression)\s+(.+)$", text, flags=re.I)
        if not match:
            return {"status": "needs_input", "module": "SM15", "message": "Provide an expression, e.g. simplify x^2 - 1."}
        expression = match.group(1).strip().rstrip("?.")
        operation = "factor" if "factor" in low else "simplify"
        result = sm15.SM15ExtremeCompute().symbolic_calculate(expression, operation)
        return {"status": "success", "module": "SM15", "operation": operation, "result": _clean(result)}

    # If a specific SM20 simulation is requested, input arrays are required; the REST operation API can accept them.
    return None


# The direct module API intentionally exposes numerical/scientific operations only.
# It does not expose shell, file, process, notebook, or arbitrary code execution.
MODULE_APIS: dict[str, dict[str, list[str]]] = {
    "sm1": {
        "ExtremeNumberEngine": ["factorial", "combination", "integer_power", "power_of_ten", "scientific_form", "high_precision"],
        "ExtremeMatrixEngine": ["determinant", "eigenvalues", "eigenvectors", "rank", "trace", "transpose", "multiply", "inverse", "norm"],
        "NumericalCalculusEngine": ["derivative", "second_derivative", "integrate", "solve_root"],
        "ResourceAnalyzer": ["describe", "cpu_count", "system_memory"],
    },
    "sm2": {
        "AutoComputeEngine": ["system_report", "matrix_multiply"],
        "CPUManager": ["information", "logical_threads", "physical_cores"],
        "GPUManager": ["available", "current_device", "device_count", "devices", "memory"],
        "LargeArrayEngine": ["sum", "mean", "dot"],
    },
    "sm3": {
        "ExtremeAstrophysicsEngine": ["calculate_gravity", "circular_orbit_velocity", "escape_velocity", "orbital_period", "schwarzschild_radius", "simulate"],
        "OrbitalMechanics": ["circular_velocity", "escape_velocity", "orbital_period", "schwarzschild_radius", "specific_orbital_energy"],
        "AstrophysicsFactory": ["earth", "sun", "earth_sun_system"],
    },
    "sm4": {
        "RelativisticAstrophysicsEngine": ["black_hole_report", "relativity_report"],
        "SchwarzschildEngine": ["schwarzschild_radius", "escape_velocity", "gravitational_redshift", "gravitational_time_factor", "photon_sphere", "innermost_stable_circular_orbit"],
        "KerrBlackHoleEngine": ["horizon_radius", "inner_horizon_radius", "ergosphere_radius", "rotational_energy"],
        "SpecialRelativityEngine": ["lorentz_factor", "relativistic_energy", "relativistic_momentum", "time_dilation", "length_contraction", "velocity_addition"],
        "CosmologicalRelativityEngine": ["hubble_parameter", "recession_velocity_from_redshift", "redshift_from_recession_velocity"],
    },
    "sm5": {
        "TensorEngine": ["contract", "determinant", "identity", "inverse", "norm", "trace", "zeros"],
        "NumericalMetricEngine": ["minkowski_metric", "schwarzschild_metric"],
        "EinsteinTensorEngine": ["einstein_tensor", "scalar_curvature"],
    },
    "sm6": {
        "NeutronStarEngine": ["compactness", "gravitational_redshift", "report", "schwarzschild_radius", "surface_gravity"],
        "StellarStructureEngine": ["escape_velocity", "gravitational_acceleration", "hydrostatic_pressure_gradient"],
        "RelativisticEOS": ["relativistic_sound_speed", "specific_enthalpy"],
    },
    "sm7": {
        "RelativisticKinematics": ["lorentz_factor", "velocity_to_beta"],
        "RelativisticMagnetism": ["alfven_speed_squared", "magnetic_pressure", "magnetization"],
        "RotatingStarEngine": ["angular_momentum", "break_up_angular_velocity", "break_up_frequency", "compactness", "equatorial_velocity", "moment_of_inertia", "report", "rotation_parameter", "rotational_energy", "rotational_support_fraction"],
        "AdvancedRelativisticAstrophysicsEngine": ["analyze_eos", "create_piecewise_eos", "create_polytrope", "create_rotating_star", "stress_energy"],
    },
    "sm8": {
        "StellarPhysics": ["effective_temperature", "escape_velocity", "gravitational_binding_energy", "luminosity_from_radius_temperature", "mean_density", "surface_gravity"],
        "StellarScaling": ["main_sequence_lifetime_years", "mass_luminosity", "mass_radius"],
        "StellarEOS": ["ideal_gas_pressure", "radiation_pressure", "total_pressure"],
        "StellarEvolutionModule": ["create_star", "create_structure_grid"],
    },
    "sm9": {"RadiationTransportModule": ["calculate"]},
    "sm10": {"PlasmaPhysicsModule": ["calculate"]},
    "sm11": {"CosmologyModule": ["calculate"]},
    "sm12": {"QuantumMechanicsModule": ["run", "self_test"]},
    "sm13": {
        "SM13": ["status"],
        "ExtremeNumberEngine": ["digits", "power", "scientific"],
        "MemoryEstimator": ["bytes_for_matrix", "estimate_matmul_memory", "human_bytes"],
    },
    "sm14": {"SM14": ["analyze_object"], "AstroPhysics": ["density", "escape_velocity", "orbital_period", "orbital_velocity", "schwarzschild_radius", "surface_gravity"]},
    "sm15": {"SM15ExtremeCompute": ["matrix_multiply", "orbital_analysis", "plan", "status", "symbolic_calculate"], "RelativityEngine": ["lorentz_factor", "relativistic_energy", "relativistic_momentum", "schwarzschild_radius", "time_dilation"]},
    "sm16": {"SM16ExtremeFieldEngine": ["analyze_field", "diffusion_1d", "heat_2d", "poisson_2d", "status", "wave_1d"]},
    "sm17": {"SM17ExtremeAstroEngine": ["analyze", "simulate"], "Relativity": ["escape_velocity_relativity", "gravitational_time_factor", "schwarzschild_radius"], "OrbitalMechanics": ["angular_momentum", "center_of_mass", "eccentricity", "escape_velocity"]},
    "sm18": {"SM18ExtremeQuantumEngine": ["analyze", "bell_state", "prepare_bell_state", "cnot", "cz", "h", "measure", "rx", "ry", "rz", "x", "y", "z"]},
    "sm19": {"module": ["execute_request", "sm19_compute_physics", "sm19_self_test"]},
    "sm20": {"SM20SimulationEngine": ["run", "step", "energy", "results"]},
}


def module_catalog() -> dict[str, Any]:
    return {name: {cls: methods[:] for cls, methods in classes.items()} for name, classes in MODULE_APIS.items()}


def execute_module_operation(module_name: str, operation: str, parameters: dict[str, Any]) -> Any:
    """Call an allow-listed method from one of the user's existing SM modules."""
    name = module_name.strip().lower()
    op = operation.strip().lower()
    if name not in MODULE_APIS:
        raise ValueError("module must be one of sm1 through sm20")
    module = importlib.import_module(name)
    p = dict(parameters or {})

    if name == "sm19":
        if op == "sm19_compute_physics":
            return module.sm19_compute_physics(p.get("properties", {}), p.get("wavelengths_nm"), p.get("spectrum_points", 256))
        if op == "sm19_self_test":
            return module.sm19_self_test()
        if op == "execute_request":
            request = p.pop("request", p.pop("mode", ""))
            return module.execute_request(request, **p)
        raise ValueError("SM19 operations: execute_request, sm19_compute_physics, sm19_self_test")

    if name == "sm9":
        if op != "calculate":
            raise ValueError("SM9 operation is calculate(operation_name, ...parameters).")
        operation_name = p.pop("operation")
        return module.ANJAY_SM9.calculate(operation_name, **p)
    if name == "sm10":
        if op != "calculate":
            raise ValueError("SM10 operation is calculate(operation_name, ...parameters).")
        operation_name = p.pop("operation")
        return module.ANJAY_SM10.calculate(operation_name, **p)
    if name == "sm11":
        if op != "calculate":
            raise ValueError("SM11 operation is calculate(operation_name, ...parameters).")
        operation_name = p.pop("operation")
        return module.ANJAY_SM11.calculate(operation_name, **p)
    if name == "sm12":
        if op not in ("run", "self_test"):
            raise ValueError("SM12 operation is run(operation_name, ...parameters) or self_test.")
        if op == "self_test":
            return module.ANJAY_SM12.self_test()
        operation_name = p.pop("operation")
        return module.ANJAY_SM12.run(operation_name, **p)

    if name == "sm14" and op == "analyze_object":
        return module.SM14().analyze_object(p["mass"], p["radius"])
    if name == "sm15" and op == "symbolic_calculate":
        return module.SM15ExtremeCompute().symbolic_calculate(p["expression"], p.get("calculation", "simplify"), p.get("variable"))
    if name == "sm20" and op == "run":
        engine = module.SM20SimulationEngine(p["positions"], p["velocities"], p["masses"], config=p.get("config"), integrator=p.get("integrator", "verlet"))
        return engine.run(steps=p.get("steps"))
    if name == "sm18":
        if op not in {"analyze", "bell_state", "prepare_bell_state", "cnot", "cz", "h", "measure", "rx", "ry", "rz", "x", "y", "z"}:
            raise ValueError("SM18 operation is not in the allow-list.")
        qubits = int(p.pop("qubits", 2))
        engine = module.SM18ExtremeQuantumEngine(qubits)
        if op == "bell_state":
            engine.h(0); engine.cnot(0, 1)
            return engine.analyze()
        if op == "prepare_bell_state":
            engine.h(0); engine.cnot(0, 1)
            return {"analysis": engine.analyze(), "measurement": engine.measure(shots=p.get("shots", 1000), seed=p.get("seed"))}
        if op in MODULE_APIS[name]["SM18ExtremeQuantumEngine"]:
            return getattr(engine, op)(**p)
        raise ValueError("SM18 operation is not in the allow-list.")

    # Classes with no-argument constructors; method names are restricted per module.
    for class_name, allowed in MODULE_APIS[name].items():
        if class_name == "module" or op not in allowed:
            continue
        cls = getattr(module, class_name, None)
        if cls is None:
            continue
        constructor_args = p.pop("constructor", {})
        if not isinstance(constructor_args, dict):
            raise ValueError("constructor must be a JSON object when a class needs initialization values.")
        target = cls if not isinstance(cls, type) else cls(**constructor_args)
        method = getattr(target, op, None)
        if callable(method):
            return method(**p)
        if method is not None and not p:
            return method

    raise ValueError(f"{name.upper()} does not expose allow-listed operation '{op}' with the supplied parameters.")
