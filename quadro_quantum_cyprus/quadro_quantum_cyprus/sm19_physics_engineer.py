"""SM19 AI Physics Engineer.

Additive engineering layer: OpenRouter diagnoses missing physical models and
chooses a plan; deterministic local routines execute vetted equations. Model-
generated source is saved as a reviewable draft and is NEVER executed here.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any

import requests

G = 6.67430e-11
C = 299_792_458.0
SIGMA_T = 6.6524587321e-29
M_PROTON = 1.67262192369e-27
SIGMA_SB = 5.670374419e-8
M_SUN = 1.98847e30

MAX_GOAL_CHARS = 6000
MAX_CODE_CHARS = 60000
ALLOWED_IMPORTS = {"math", "numpy", "scipy", "sympy", "typing", "dataclasses", "__future__"}
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "input", "globals",
    "locals", "breakpoint", "help", "os", "sys", "subprocess", "socket",
}


def _finite_number(value: Any, name: str, *, minimum: float | None = None,
                   maximum: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _clean_text(value: Any, limit: int = 1200) -> str:
    return str(value if value is not None else "").strip()[:limit]


def _module_manifest(sm19: Any) -> dict[str, Any]:
    """Describe actual installed SM19 capabilities without reading/executing source text."""
    equation_catalog = {}
    try:
        equation_catalog = sm19.sm19_equation_catalog()
    except Exception:
        raw = getattr(sm19, "SM19_EQUATION_CATALOG", {})
        equation_catalog = raw if isinstance(raw, dict) else {}

    relevant_functions = []
    for name in dir(sm19):
        if name.startswith("_"):
            continue
        lowered = name.lower()
        if any(word in lowered for word in (
            "black_hole", "schwarzschild", "kerr", "nbody", "gravity",
            "equation", "radiation", "accretion", "geodesic", "physics",
        )):
            try:
                if callable(getattr(sm19, name)):
                    relevant_functions.append(name)
            except Exception:
                continue

    catalog_keys = sorted(str(key) for key in equation_catalog)
    return {
        "existing_models": [
            {
                "id": "schwarzschild_null_geodesic_renderer",
                "status": "implemented",
                "details": "SM19 has a Schwarzschild null-geodesic ray map and locally generated image/video renderer.",
                "evidence_functions": [
                    name for name in relevant_functions
                    if "schwarzschild" in name.lower() or "black_hole" in name.lower()
                ][:20],
            },
            {
                "id": "newtonian_thin_disk_emission",
                "status": "implemented_with_limits",
                "details": "The current Schwarzschild ray tracer samples a steady Newtonian thin-disk flux and applies approximate redshift/Doppler emission factors; it is not GRMHD.",
            },
            {
                "id": "direct_newtonian_nbody",
                "status": "implemented_with_limits",
                "details": "Direct pairwise Newtonian point-mass gravity with adaptive velocity-Verlet integration and energy/momentum diagnostics; no relativistic back-reaction.",
                "evidence_functions": [name for name in relevant_functions if "nbody" in name.lower()][:12],
            },
        ],
        "equation_catalog": dict(list(equation_catalog.items())[:80]) if isinstance(equation_catalog, dict) else {},
        "equation_ids": catalog_keys,
        "relevant_functions": relevant_functions[:100],
        "known_limitations_to_check": [
            "No full Kerr metric/geodesic integration has been identified in the installed SM19 function registry.",
            "No coupled general-relativistic magnetohydrodynamics (GRMHD) solver has been identified.",
            "No full covariant emission/absorption/scattering radiative-transfer solver has been identified.",
            "The current N-body integrator is Newtonian and is not a relativistic multi-body solver.",
            "Current procedural animation/emissivity patterns must not be reported as fluid dynamics.",
        ],
    }


def solve_black_hole_physics(parameters: dict[str, Any]) -> dict[str, Any]:
    """Execute a vetted black-hole formula set in SI units; no AI-generated formula is evaluated."""
    p = dict(parameters or {})
    mass_kg = p.get("mass_kg")
    if mass_kg is None and p.get("mass_solar") is not None:
        mass_kg = _finite_number(p["mass_solar"], "mass_solar", minimum=1e-30) * M_SUN
    if mass_kg is None:
        return {
            "status": "missing_inputs",
            "required_inputs": [{"name": "mass_kg or mass_solar", "unit": "kg or solar masses"}],
            "message": "Mass is required before black-hole length and time scales can be calculated.",
            "derived": {}, "equations_used": [],
        }

    mass_kg = _finite_number(mass_kg, "mass_kg", minimum=1e-20)
    spin = _finite_number(p.get("dimensionless_spin", p.get("spin_parameter", 0.0)),
                          "dimensionless_spin", minimum=-0.998, maximum=0.998)
    orientation = str(p.get("orbit_orientation", "prograde")).strip().lower()
    if orientation not in {"prograde", "retrograde"}:
        raise ValueError("orbit_orientation must be 'prograde' or 'retrograde'")

    rg = G * mass_kg / C**2
    rs = 2.0 * rg
    root = math.sqrt(max(0.0, 1.0 - spin * spin))
    r_h = rg * (1.0 + root)

    # Bardeen-Press-Teukolsky equatorial Kerr ISCO expression.
    a = abs(spin)
    z1 = 1.0 + (1.0 - a*a) ** (1.0/3.0) * (
        (1.0 + a) ** (1.0/3.0) + (1.0 - a) ** (1.0/3.0)
    )
    z2 = math.sqrt(3.0*a*a + z1*z1)
    direction = 1.0 if orientation == "prograde" else -1.0
    r_isco_rg = 3.0 + z2 - direction * math.sqrt(max(0.0, (3.0-z1)*(3.0+z1+2.0*z2)))

    if orientation == "prograde":
        r_ph_rg = 2.0 * (1.0 + math.cos((2.0/3.0) * math.acos(-a)))
    else:
        r_ph_rg = 2.0 * (1.0 + math.cos((2.0/3.0) * math.acos(a)))

    l_edd = 4.0 * math.pi * G * mass_kg * M_PROTON * C / SIGMA_T
    horizon_omega = (C**3 / (2.0 * G * mass_kg)) * spin / (1.0 + root)
    derived: dict[str, Any] = {
        "mass_kg": mass_kg,
        "mass_solar": mass_kg / M_SUN,
        "dimensionless_spin": spin,
        "gravitational_radius_rg_m": rg,
        "schwarzschild_radius_m": rs,
        "kerr_outer_horizon_radius_boyer_lindquist_m": r_h,
        "equatorial_photon_orbit_radius_m": r_ph_rg * rg,
        "equatorial_isco_radius_m": r_isco_rg * rg,
        "kerr_horizon_angular_velocity_rad_s": horizon_omega,
        "gravitational_time_unit_s": G * mass_kg / C**3,
        "eddington_luminosity_W": l_edd,
    }

    formulae = [
        {"id": "gravitational_radius", "formula": "r_g = G M / c^2", "domain": "M > 0", "units": "m"},
        {"id": "schwarzschild_radius", "formula": "r_s = 2 G M / c^2", "domain": "non-rotating horizon scale; M > 0", "units": "m"},
        {"id": "kerr_outer_horizon", "formula": "r_+ = r_g (1 + sqrt(1 - a_*^2))", "domain": "|a_*| < 1; Boyer-Lindquist radial coordinate", "units": "m"},
        {"id": "kerr_equatorial_isco", "formula": "r_ISCO = r_g [3 + Z2 - s sqrt((3-Z1)(3+Z1+2 Z2))]", "domain": "equatorial circular orbit; |a_*| < 1; s=+1 prograde, -1 retrograde", "units": "m"},
        {"id": "kerr_equatorial_photon_orbit", "formula": "r_ph = 2 r_g [1 + cos((2/3) arccos(∓a_*))]", "domain": "equatorial circular photon orbit; orientation-dependent", "units": "m"},
        {"id": "kerr_horizon_angular_velocity", "formula": "Omega_H = (c^3/(2 G M)) a_* / (1 + sqrt(1-a_*^2))", "domain": "|a_*| < 1", "units": "rad s^-1"},
        {"id": "gravitational_time_unit", "formula": "t_g = G M / c^3", "domain": "M > 0", "units": "s"},
        {"id": "eddington_luminosity", "formula": "L_Edd = 4 pi G M m_p c / sigma_T", "domain": "spherical ionized hydrogen, electron-scattering opacity", "units": "W"},
    ]

    if abs(spin) < 1e-14:
        derived["schwarzschild_photon_sphere_radius_m"] = 3.0 * rg
        derived["schwarzschild_critical_impact_parameter_m"] = 3.0 * math.sqrt(3.0) * rg
        formulae.extend([
            {"id": "schwarzschild_photon_sphere", "formula": "r_ph = 3 G M / c^2", "domain": "Schwarzschild spacetime", "units": "m"},
            {"id": "schwarzschild_critical_impact_parameter", "formula": "b_crit = 3 sqrt(3) G M / c^2", "domain": "Schwarzschild shadow critical impact parameter at infinity", "units": "m"},
        ])

    if p.get("eddington_ratio") is not None:
        f_edd = _finite_number(p["eddington_ratio"], "eddington_ratio", minimum=0.0, maximum=10.0)
        derived["eddington_ratio"] = f_edd
        derived["bolometric_luminosity_estimate_W"] = f_edd * l_edd
        if p.get("radiative_efficiency") is not None:
            eta = _finite_number(p["radiative_efficiency"], "radiative_efficiency", minimum=1e-6, maximum=1.0)
            derived["radiative_efficiency_assumption"] = eta
            derived["mass_accretion_rate_estimate_kg_s"] = (f_edd * l_edd) / (eta * C**2)
            formulae.append({"id": "accretion_rate_from_eddington_ratio", "formula": "Mdot = f_Edd L_Edd / (eta c^2)", "domain": "assumed radiative efficiency eta > 0", "units": "kg s^-1"})

    mdot = p.get("mass_accretion_rate_kg_s", derived.get("mass_accretion_rate_estimate_kg_s"))
    disk_radius_rg = p.get("disk_radius_rg")
    if mdot is not None and disk_radius_rg is not None:
        mdot = _finite_number(mdot, "mass_accretion_rate_kg_s", minimum=0.0)
        radius_rg = _finite_number(disk_radius_rg, "disk_radius_rg", minimum=1e-8)
        radius_m = radius_rg * rg
        inner_rg = r_isco_rg
        if radius_rg <= inner_rg:
            derived["disk_flux_status"] = "not_calculated_radius_inside_or_at_ISCO"
        else:
            # Explicitly Newtonian steady thin-disk flux, not a Novikov-Thorne or GRMHD solution.
            flux = (3.0 * G * mass_kg * mdot / (8.0 * math.pi * radius_m**3)) * (
                1.0 - math.sqrt((inner_rg * rg) / radius_m)
            )
            derived["newtonian_thin_disk_local_flux_W_m2"] = flux
            derived["newtonian_thin_disk_effective_temperature_K"] = (flux / SIGMA_SB) ** 0.25 if flux > 0 else 0.0
            derived["thin_disk_model_label"] = "Newtonian steady thin disk; not GRMHD/Novikov-Thorne"
            formulae.append({"id": "newtonian_thin_disk_flux", "formula": "F(r)=3 G M Mdot/(8 pi r^3) [1-sqrt(r_in/r)]", "domain": "steady, geometrically thin, optically thick Newtonian disk; r > r_in", "units": "W m^-2"})

    emission_radius_rg = p.get("emission_radius_rg")
    if emission_radius_rg is not None and abs(spin) < 1e-14:
        rr = _finite_number(emission_radius_rg, "emission_radius_rg", minimum=2.0 + 1e-12)
        derived["schwarzschild_static_gravitational_frequency_factor"] = math.sqrt(1.0 - 2.0 / rr)
        formulae.append({"id": "schwarzschild_static_redshift", "formula": "nu_inf/nu_emit = sqrt(1-2 r_g/r)", "domain": "static emitter in Schwarzschild spacetime; r > 2 r_g", "units": "dimensionless"})

    return {
        "status": "success",
        "inputs": {**p, "mass_kg": mass_kg, "dimensionless_spin": spin, "orbit_orientation": orientation},
        "derived": derived,
        "equations_used": formulae,
        "assumptions": [
            "Kerr radii use Boyer-Lindquist coordinates; equatorial photon orbit and ISCO are not a complete 3-D ray-tracing solution.",
            "The spin magnitude is limited to |a_*| <= 0.998 for this implementation.",
            "The Newtonian thin-disk flux is only used when accretion rate and disk radius are supplied; it is not a relativistic disk solution.",
            "No GRMHD fluid evolution, self-consistent magnetic field, or full covariant radiation transfer is solved by these formula calculators.",
        ],
    }


def _openrouter_call(messages: list[dict[str, str]], *, code: bool = False,
                     json_mode: bool = False, max_tokens: int = 6000) -> tuple[str, str]:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OpenRouter is not configured. Add OPENROUTER_API_KEY to Render Environment.")
    model_env = "OPENROUTER_CODE_MODEL" if code else "OPENROUTER_PHYSICS_MODEL"
    model = os.getenv(model_env, "openrouter/auto-code" if code else "openrouter/auto").strip()
    tier = "low"
    if tier not in {"low", "medium", "high", "xhigh", "max"}:
        tier = "high"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.1 if not code else 0.15,
        "max_tokens": max_tokens,
    }
    if not code:
        payload["reasoning"] = {
            "effort": "none",
            "enabled": False,
            "exclude": True
        }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if model in {"openrouter/auto", "openrouter/auto-code", "openrouter/auto-beta"}:
        payload["plugins"] = [{"id": "auto-router", "cost_tier": tier}]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://quadro-quantum-cyprus-3.onrender.com"),
        "X-Title": os.getenv("OPENROUTER_APP_NAME", "Anjay AI - SM19 Physics Engineer"),
    }
    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers=headers, json=payload, timeout=(15, 180 if code else 120),
    )
    if not response.ok:
        detail = response.text[:1800]
        raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {detail}")
    data = response.json()

    if isinstance(data.get("error"), dict):
        error = data["error"]
        raise RuntimeError(
            f"OpenRouter error {error.get('code')}: "
            f"{error.get('message', 'Unknown provider error')}"
        )

    choices = data.get("choices") or []

    if not choices:
        raise RuntimeError(
            "OpenRouter returned no choices. "
            f"Response ID: {data.get('id')}; "
            f"response: {json.dumps(data)[:1200]}"
        )

    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    finish_reason = choice.get("finish_reason")

    if isinstance(content, list):
        content = "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        )

    # Some reasoning providers still consume most of max_tokens even when
    # reasoning is disabled in the request. Retry truncated planner reports
    # once with a plain instruction model and no reasoning parameter.
    if not code and finish_reason == "length":
        fallback_model = os.getenv(
            "OPENROUTER_PHYSICS_FALLBACK_MODEL",
            "meta-llama/llama-3.3-70b-instruct",
        ).strip()
        if fallback_model and fallback_model != str(data.get("model") or model):
            fallback_payload = dict(payload)
            fallback_payload["model"] = fallback_model
            fallback_payload.pop("reasoning", None)
            fallback_response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=fallback_payload,
                timeout=(15, 120),
            )
            if not fallback_response.ok:
                detail = fallback_response.text[:1200]
                raise RuntimeError(
                    f"Physics planner exhausted the primary model budget; "
                    f"fallback {fallback_model} returned HTTP "
                    f"{fallback_response.status_code}: {detail}"
                )
            data = fallback_response.json()
            if isinstance(data.get("error"), dict):
                error = data["error"]
                raise RuntimeError(
                    f"OpenRouter fallback error {error.get('code')}: "
                    f"{error.get('message', 'Unknown provider error')}"
                )
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(
                    f"OpenRouter fallback model {fallback_model} returned no choices."
                )
            choice = choices[0] or {}
            message = choice.get("message") or {}
            content = message.get("content")
            finish_reason = choice.get("finish_reason")
            if isinstance(content, list):
                content = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict)
                )
            if finish_reason == "length":
                fallback_usage = data.get("usage") or {}
                fallback_details = fallback_usage.get("completion_tokens_details") or {}
                raise RuntimeError(
                    f"Physics planner fallback {data.get('model', fallback_model)} "
                    f"also exhausted the {max_tokens}-token output budget; "
                    f"reasoning tokens: {fallback_details.get('reasoning_tokens', 'unknown')}."
                )

    if not isinstance(content, str) or not content.strip():
        usage = data.get("usage") or {}
        completion_details = usage.get("completion_tokens_details") or {}

        reasoning_tokens = completion_details.get("reasoning_tokens", "unknown")

        if finish_reason == "length":
            raise RuntimeError(
                "OpenRouter exhausted its output-token budget before "
                "producing the physics report. "
                f"Model: {data.get('model', model)}; "
                f"reasoning tokens: {reasoning_tokens}; "
                f"requested budget: {max_tokens}. "
                "The planner fallback also could not complete the report. Check the configured fallback model or output budget."
            )

        if finish_reason == "tool_calls":
            raise RuntimeError(
                "OpenRouter requested a tool call instead of returning "
                "the required physics JSON report."
            )

        raise RuntimeError(
            "OpenRouter returned empty content. "
            f"Model: {data.get('model', model)}; "
            f"provider: {data.get('provider', 'unknown')}; "
            f"finish_reason: {finish_reason}; "
            f"response_id: {data.get('id')}; "
            f"reasoning_tokens: {reasoning_tokens}"
        )

    used_model = str(data.get("model") or model)
    return content.strip(), used_model


def _parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise RuntimeError("OpenRouter did not return a JSON object") from exc
        data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise RuntimeError("OpenRouter plan must be a JSON object")
    return data


def analyze_physics_request(sm19: Any, goal: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    goal = _clean_text(goal, MAX_GOAL_CHARS)
    if len(goal) < 8:
        raise ValueError("Describe the physical system in at least 8 characters")
    params = parameters if isinstance(parameters, dict) else {}
    manifest = _module_manifest(sm19)
    system = """You are Anjay SM19 Physics Engineer. Audit the user's requested physical fidelity against the exact installed SM19 manifest supplied in the user message.
Return ONLY one valid JSON object. Do not use Markdown or add text before or after the JSON.
Include exactly these required keys:
- fidelity_assessment: concise string comparing the requested fidelity with what SM19 currently supports.
- implemented_physics: array of concise strings; report only capabilities explicitly supported by the manifest.
- partial_physics: array of concise strings describing real capabilities with stated limits.
- missing_physics: array of concise strings describing important missing capabilities for this goal.
- selected_equations: array of objects with keys id, name, equation, variables, units, execution_status, and reason. Prefer IDs present in equation_ids. For any equation not present in the catalog, mark execution_status as needs_verification_before_execution.
- solver_architecture: concise string describing a suitable numerical architecture and its limits.
- implementation_work: array of specific additive tasks; preserve existing SM19 modules and outputs.
- validation_tests: array of measurable tests, including numerical convergence or conservation checks where relevant.
- priority_order: array of short ordered priorities.
Keep every array to at most 6 items and keep the complete JSON report compact (preferably under 1,200 visible tokens). Be scientifically conservative: do not claim a calculation, solver, or physical effect is implemented unless the manifest supports it. Distinguish Newtonian from relativistic physics, approximate rendering from radiative transfer, and proposed equations from vetted executable calculators. Do not invent measurements or pretend that proposed code has already been installed."""
    user = {
        "user_goal": goal,
        "user_parameters": params,
        "installed_SM19_manifest": manifest,
        "instruction": "Audit this exact installed architecture and decide what is needed for the requested physical fidelity. Preserve all existing modules and outputs.",
    }
    raw, model = _openrouter_call(
        [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=False, default=str)}],
        json_mode=True, max_tokens=1800,
    )
    plan = _parse_json_object(raw)
    required = ["fidelity_assessment", "implemented_physics", "partial_physics", "missing_physics", "selected_equations", "solver_architecture", "implementation_work", "validation_tests", "priority_order"]
    for key in required:
        if key not in plan:
            raise RuntimeError(f"OpenRouter plan is missing required field: {key}")
    for key in ("implemented_physics", "partial_physics", "missing_physics", "selected_equations", "implementation_work", "validation_tests", "priority_order"):
        if not isinstance(plan[key], list):
            raise RuntimeError(f"OpenRouter field {key} must be a list")
        plan[key] = plan[key][:8]
    known_equations = set(manifest["equation_ids"])
    for item in plan["selected_equations"]:
        if not isinstance(item, dict):
            continue
        equation_id = str(item.get("id", ""))
        item["catalog_status"] = "present_in_SM19_catalog" if equation_id in known_equations else "AI_proposed_not_yet_executable"
        if item.get("execution_status") == "implemented_or_calculable_now" and equation_id not in known_equations:
            item["execution_status"] = "needs_verification_before_execution"
    plan["model"] = model
    plan["equation_catalog_count"] = len(known_equations)
    plan["installed_manifest"] = {
        "existing_models": manifest["existing_models"],
        "equation_ids": manifest["equation_ids"],
        "relevant_functions": manifest["relevant_functions"],
    }
    plan["parameters_received"] = params
    return plan


def generate_implementation_draft(plan: dict[str, Any], goal: str) -> tuple[str, str]:
    system = """You are Anjay SM19's senior scientific Python implementation agent. Generate one additive Python module that implements the proposed missing physics in the supplied plan.
Requirements:
- Return Python source code only, with no Markdown fences.
- Preserve existing SM19: do not overwrite, monkey-patch, or redefine existing SM19 functions/classes.
- Use SI units, typed function arguments, explicit domains, finite-value checks, and numerical error diagnostics.
- Implement only the physics in the approved plan; do not invent observations or claim GRMHD if it is not implemented.
- Include docstrings with governing equations, variable meanings, units, assumptions, and limits.
- Include local self-tests/verification functions and compare limiting cases against known solutions.
- Do not use file/network/process/environment APIs, dynamic imports, eval/exec/compile, or arbitrary code execution.
- Allowed imports: math, numpy, scipy, sympy. No external API calls.
- The resulting module is a reviewable extension draft. It will not be executed automatically.
"""
    user = json.dumps({"goal": goal, "approved_physics_plan": plan}, ensure_ascii=False, default=str)
    raw, model = _openrouter_call(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        code=True, max_tokens=12000,
    )
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", raw.strip(), flags=re.I)
    if len(code) > MAX_CODE_CHARS:
        raise RuntimeError(f"Generated implementation exceeds {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise RuntimeError(f"Generated implementation has a Python syntax error at line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise RuntimeError(f"Generated module imports disallowed package: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise RuntimeError(f"Generated module imports disallowed package: {node.module}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            raise RuntimeError(f"Generated module contains disallowed operation: {node.id}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            raise RuntimeError(f"Generated module calls disallowed operation: {node.func.id}")
    public_defs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
    if not public_defs:
        raise RuntimeError("Generated implementation contains no public functions or classes")
    return code, model


def run_engineering_request(sm19: Any, goal: str, parameters: dict[str, Any] | None,
                            *, generate_code: bool = False, output_dir: str | Path) -> dict[str, Any]:
    params = parameters if isinstance(parameters, dict) else {}
    plan = analyze_physics_request(sm19, goal, params)
    calculations: dict[str, Any] = {"status": "not_run", "message": "No matching deterministic calculator was selected."}
    goal_lower = goal.lower()
    if any(token in goal_lower for token in ("black hole", "black-hole", "kerr", "schwarzschild", "event horizon", "accretion disk")):
        calculations = solve_black_hole_physics(params)
    else:
        try:
            calculations = sm19.sm19_compute_physics(params)
        except Exception as exc:
            calculations = {"status": "calculation_error", "error": f"{type(exc).__name__}: {exc}"}

    if isinstance(calculations, dict):
        selected = plan.get("selected_equations", [])
        calculations["ai_selected_equations"] = selected
        calculations["selection_execution_note"] = (
            "OpenRouter selected the equations and implementation priorities. Numeric values are executed only by "
            "the deterministic, locally implemented formula solvers. AI-proposed equations not present in a vetted "
            "solver are marked as proposals and are not evaluated as executable code."
        )

    result: dict[str, Any] = {
        "status": "success",
        "engine": "SM19 AI Physics Engineer",
        "planner_provider": "OpenRouter",
        "plan": plan,
        "deterministic_calculations": calculations,
        "safety": {
            "AI_selects_models_and_proposes_equations": True,
            "vetted_local_calculators_execute_numeric_results": True,
            "AI_generated_code_executed_automatically": False,
            "reason": "Generated source must be reviewed and tested before being added to the live scientific engine.",
        },
    }

    if generate_code:
        code, code_model = generate_implementation_draft(plan, goal)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        code_name = f"sm19_physics_extension_{token}.py"
        report_name = f"sm19_physics_engineering_{token}.json"
        code_path = out / code_name
        report_path = out / report_name
        code_path.write_text(code, encoding="utf-8")
        result["implementation_draft"] = {
            "filename": code_name,
            "url": f"/api/generated/{code_name}",
            "model": code_model,
            "syntax_validated": True,
            "static_import_and_execution_checks": "passed",
            "public_definitions": [
                n.name for n in ast.parse(code).body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_")
            ],
            "executed": False,
        }
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        result["report_url"] = f"/api/generated/{report_name}"

    return result


def status() -> dict[str, Any]:
    return {
        "configured": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
        "planner_model": os.getenv("OPENROUTER_PHYSICS_MODEL", "openrouter/auto"),
        "implementation_model": os.getenv("OPENROUTER_CODE_MODEL", "openrouter/auto-code"),
        "cost_tier": os.getenv("SM19_OPENROUTER_COST_TIER", "high"),
        "code_execution": "disabled_until_review_and_manual_integration",
    }
