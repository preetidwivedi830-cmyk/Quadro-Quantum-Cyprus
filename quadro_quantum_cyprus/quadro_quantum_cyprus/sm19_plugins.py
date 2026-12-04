"""SM19 plugin registry.

External plugins are opt-in Python modules. Only load plugins whose source you
trust: a Python plugin runs with the same operating-system permissions as Anjay.
Plugins register public operations through register_sm19_plugin(registry).
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

__version__ = "1.0.0"
_NAME_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")


class SM19PluginRegistry:
    """Thread-safe registry for built-in and explicitly enabled SM19 plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, dict[str, Any]] = {}
        self._operations: dict[tuple[str, str], dict[str, Any]] = {}
        self._errors: dict[str, str] = {}
        self._loaded_modules: dict[str, Any] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_name(value: str, label: str) -> str:
        name = str(value or "").strip().lower()
        if not _NAME_RE.fullmatch(name):
            raise ValueError(
                f"{label} must start with a letter and contain only "
                "letters, digits, dots, underscores, or hyphens (max 64 chars)"
            )
        return name

    def register_plugin(
        self,
        name: str,
        *,
        version: str = "1.0.0",
        description: str = "",
        capabilities: tuple[str, ...] | list[str] = (),
        source: str = "external",
    ) -> None:
        plugin_name = self._validate_name(name, "plugin name")
        with self._lock:
            if plugin_name in self._plugins:
                raise ValueError(f"Plugin already registered: {plugin_name}")
            self._plugins[plugin_name] = {
                "name": plugin_name,
                "version": str(version or "1.0.0")[:40],
                "description": str(description or "")[:500],
                "capabilities": [str(item)[:100] for item in list(capabilities)[:40]],
                "source": str(source or "external")[:300],
                "operations": {},
                "calls": 0,
                "last_run_seconds": None,
                "last_error": None,
            }

    def register_operation(
        self,
        plugin: str,
        operation: str,
        handler: Callable[..., Any],
        *,
        description: str = "",
    ) -> None:
        plugin_name = self._validate_name(plugin, "plugin name")
        operation_name = self._validate_name(operation, "operation name")
        if not callable(handler):
            raise TypeError("Plugin operation handler must be callable")
        key = (plugin_name, operation_name)
        with self._lock:
            if plugin_name not in self._plugins:
                raise KeyError(f"Register plugin {plugin_name!r} before its operations")
            if key in self._operations:
                raise ValueError(f"Operation already registered: {plugin_name}.{operation_name}")
            text = str(description or "")[:500]
            self._operations[key] = {"handler": handler, "description": text}
            self._plugins[plugin_name]["operations"][operation_name] = {
                "description": text
            }

    def _rollback_registration(
        self,
        previous_plugins: set[str],
        previous_operations: set[tuple[str, str]],
    ) -> None:
        with self._lock:
            for key in set(self._operations) - previous_operations:
                self._operations.pop(key, None)
            for name in set(self._plugins) - previous_plugins:
                self._plugins.pop(name, None)
            # Keep each public manifest synchronized if a failed plugin had
            # temporarily attached an operation to an already registered group.
            for name, info in self._plugins.items():
                info["operations"] = {
                    operation: {"description": operation_info["description"]}
                    for (plugin_name, operation), operation_info in self._operations.items()
                    if plugin_name == name
                }

    def _load_module(self, module_name: str, path: Path | None = None) -> dict[str, Any]:
        """Load one explicit plugin module and roll back partial registration on error."""
        source_label = str(path.resolve()) if path else module_name
        module_key = f"file:{source_label}" if path else f"module:{module_name}"
        with self._lock:
            if module_key in self._loaded_modules:
                return {"status": "already_loaded", "source": source_label}

        previous_plugins = set(self._plugins)
        previous_operations = set(self._operations)
        loaded_name = module_name
        try:
            if path is not None:
                path = path.resolve()
                if not path.is_file() or path.suffix.lower() != ".py":
                    raise ValueError("Plugin path must point to a Python .py file")
                safe_stem = re.sub(r"[^a-zA-Z0-9_]", "_", path.stem)
                unique = abs(hash(str(path))) & 0xFFFFFFFF
                loaded_name = f"anjay_sm19_plugin_{safe_stem}_{unique:08x}"
                spec = importlib.util.spec_from_file_location(loaded_name, path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Could not create an import loader for {path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[loaded_name] = module
                spec.loader.exec_module(module)
            else:
                module = importlib.import_module(module_name)

            register = getattr(module, "register_sm19_plugin", None)
            if not callable(register):
                raise AttributeError("Plugin must expose register_sm19_plugin(registry)")
            register(self)
            with self._lock:
                self._loaded_modules[module_key] = module
                self._errors.pop(source_label, None)
            return {
                "status": "loaded",
                "source": source_label,
                "plugins_added": sorted(set(self._plugins) - previous_plugins),
            }
        except Exception as exc:
            self._rollback_registration(previous_plugins, previous_operations)
            if path is not None:
                sys.modules.pop(loaded_name, None)
            message = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._errors[source_label] = message
            return {"status": "error", "source": source_label, "error": message}

    def discover(
        self,
        *,
        plugin_modules: list[str] | tuple[str, ...] | None = None,
        plugin_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Load only modules named explicitly or placed in the configured folder."""
        modules = list(plugin_modules or [])
        if plugin_modules is None:
            modules.extend(
                item.strip()
                for item in os.getenv("ANJAY_SM19_PLUGIN_MODULES", "").split(",")
                if item.strip()
            )

        results = []
        for module_name in dict.fromkeys(modules):
            results.append(self._load_module(str(module_name).strip()))

        configured_dir = (
            plugin_dir if plugin_dir is not None else os.getenv("ANJAY_SM19_PLUGIN_DIR", "")
        )
        if configured_dir:
            directory = Path(configured_dir).expanduser()
            if not directory.is_dir():
                message = f"Plugin directory does not exist or is not a directory: {directory}"
                with self._lock:
                    self._errors[str(directory)] = message
                results.append({"status": "error", "source": str(directory), "error": message})
            else:
                resolved_dir = directory.resolve()
                plugin_files = []
                for candidate in sorted(directory.glob("*.py")):
                    try:
                        resolved = candidate.resolve()
                        if resolved.parent == resolved_dir and candidate.name != "__init__.py":
                            plugin_files.append(resolved)
                    except OSError:
                        continue
                if len(plugin_files) > 32:
                    message = "Plugin directory contains more than 32 Python files; discovery was limited."
                    with self._lock:
                        self._errors[str(directory)] = message
                    plugin_files = plugin_files[:32]
                for path in plugin_files:
                    results.append(self._load_module(path.stem, path))
        failed = any(item.get("status") == "error" for item in results)
        return {"status": "partial" if failed else "success", "results": results}

    def call(
        self,
        plugin: str,
        operation: str,
        parameters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        plugin_name = self._validate_name(plugin, "plugin name")
        operation_name = self._validate_name(operation, "operation name")
        params = parameters or {}
        if not isinstance(params, dict):
            raise TypeError("Plugin parameters must be a dictionary")

        key = (plugin_name, operation_name)
        with self._lock:
            plugin_info = self._plugins.get(plugin_name)
            operation_info = self._operations.get(key)
            if plugin_info is None:
                raise KeyError(f"Unknown SM19 plugin: {plugin_name}")
            if operation_info is None:
                raise KeyError(f"Unknown operation: {plugin_name}.{operation_name}")
            handler = operation_info["handler"]

        started = time.perf_counter()
        try:
            result = handler(**params)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            with self._lock:
                plugin_info["calls"] += 1
                plugin_info["last_run_seconds"] = elapsed
                plugin_info["last_error"] = f"{type(exc).__name__}: {exc}"
            return {
                "status": "error",
                "plugin": plugin_name,
                "operation": operation_name,
                "duration_seconds": round(elapsed, 6),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }

        elapsed = time.perf_counter() - started
        with self._lock:
            plugin_info["calls"] += 1
            plugin_info["last_run_seconds"] = elapsed
            plugin_info["last_error"] = None
        return {
            "status": "success",
            "plugin": plugin_name,
            "operation": operation_name,
            "duration_seconds": round(elapsed, 6),
            "result": result,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            plugins = []
            for name in sorted(self._plugins):
                info = self._plugins[name]
                plugins.append({
                    "name": info["name"],
                    "version": info["version"],
                    "description": info["description"],
                    "capabilities": list(info["capabilities"]),
                    "source": info["source"],
                    "operations": [
                        {"name": op_name, **dict(op_info)}
                        for op_name, op_info in sorted(info["operations"].items())
                    ],
                    "calls": int(info["calls"]),
                    "last_run_seconds": info["last_run_seconds"],
                    "last_error": info["last_error"],
                })
            errors = dict(self._errors)
        return {
            "status": "success" if not errors else "partial",
            "plugin_api_version": __version__,
            "plugin_count": len(plugins),
            "operation_count": sum(len(item["operations"]) for item in plugins),
            "plugins": plugins,
            "load_errors": errors,
            "security_note": (
                "External plugins are normal Python code. Only enable source code "
                "that you trust; plugins run with Anjay's permissions."
            ),
        }


def register_builtin_plugins(registry: SM19PluginRegistry, core: Any) -> None:
    """Register adapters for SM19's existing public APIs without replacing them."""
    groups = {
        "physics": (
            "Core equations, unit-aware calculations, and physics diagnostics.",
            ("equations", "compute", "diagnostics"),
            {
                "equations": (core.sm19_equation_catalog, "Return the built-in equation catalog."),
                "compute": (core.sm19_compute_physics, "Compute derived quantities from supplied SI properties."),
                "diagnostics": (core.SM19Diagnostics.physics_check, "Run the blackbody and solar consistency check."),
            },
        ),
        "black_holes": (
            "Local Schwarzschild ray tracing and thin-disk visualizations.",
            ("ray_tracing", "accretion_disk", "image", "video"),
            {
                "render_image": (core.render_schwarzschild_black_hole_image, "Render a local Schwarzschild thin-disk image."),
                "render_video": (core.render_schwarzschild_black_hole_video_preset, "Render a preset-quality Schwarzschild thin-disk video."),
                "profile": (core.calculate_m87_black_hole_profile, "Calculate a black-hole reference profile."),
            },
        ),
        "stars_planets": (
            "Stellar thermal models, rotating-star images, and solar-system views.",
            ("stellar_physics", "planetary_rendering", "solar_system"),
            {
                "rotating_star": (core.render_rotating_star_animation, "Render a rotating-star animation."),
                "solar_system": (core.render_solar_system, "Render the built-in solar-system model."),
                "universe_body_image": (core.render_universe_body_image, "Render a supported universe body."),
                "universe_body_video": (core.render_universe_body_video, "Render an animated universe body."),
            },
        ),
        "nebulae": (
            "Procedural nebula and emission-structure rendering.",
            ("nebula_model", "volume_rendering", "video"),
            {
                "image": (core.render_nebula_model, "Render a procedural nebula image."),
                "video": (core.render_nebula_video, "Render a camera animation through a nebula model."),
                "horsehead": (core.render_horsehead_nebula, "Render the local Horsehead Nebula model."),
            },
        ),
        "scientific_data": (
            "Local scientific image, array, video, and signal analysis.",
            ("csv", "fits", "hdf5", "netcdf", "cdf", "wav", "spectra", "video"),
            {
                "render": (core.render_scientific_data, "Render a local scientific data file."),
                "render_video": (core.render_scientific_data_video, "Animate scientific data across a selected axis."),
                "wave_spectrum": (core.analyze_scientific_wave_data, "Compute a signal frequency spectrum."),
            },
        ),
        "archives": (
            "Optional public NASA and JPL data lookups; network access is not required by core physics.",
            ("nasa_apod", "nasa_media_search", "jpl_horizons"),
            {
                "nasa_apod": (core.NASADataClient.apod, "Retrieve NASA APOD metadata and media."),
                "nasa_search": (core.NASADataClient.search_media, "Search NASA's public media catalog."),
                "jpl_vectors": (core.JPLHorizonsClient.vectors, "Retrieve JPL Horizons state vectors."),
            },
        ),
        "sm_engines": (
            "Lazy adapters for the independent SM1-SM18 and SM20 engine files.",
            ("engine_catalog", "engine_status", "explicit_engine_call", "self_test"),
            {
                "catalog": (core.sm19_engine_catalog, "Catalog available SM engine exports."),
                "status": (core.sm19_engine_status, "Report loaded, pending, and unavailable SM engines."),
                "describe": (core.sm19_engine_describe, "Describe an explicitly selected SM engine."),
                "call": (core.sm19_engine_call, "Call an explicitly named public engine method."),
                "self_test": (core.sm19_engine_self_test, "Run an installed engine's self-test."),
            },
        ),
        "gpu": (
            "Optional CUDA/CuPy acceleration and explicit GPU health checks.",
            ("cuda_status", "gravity_kernel", "nbody", "spectral_render"),
            {
                "status": (core.sm19_gpu_status, "Report CUDA and CuPy availability and memory."),
                "self_test": (core.sm19_gpu_science_self_test, "Run the SM19 GPU science checks."),
                "gravity_field": (core.sm19_gravity_field_gpu, "Calculate a GPU gravity field."),
                "nbody_acceleration": (core.sm19_nbody_acceleration_gpu, "Calculate N-body accelerations."),
                "spectral_render": (core.sm19_render_spectral_field_gpu, "Render a Planck-based spectral field."),
            },
        ),
        "diagnostics": (
            "Built-in regression and pipeline diagnostics.",
            ("self_test", "pipeline_test", "benchmark"),
            {
                "self_test": (core.sm19_self_test, "Run the fast core physics checks."),
                "pipeline_test": (core.sm19_pipeline_test, "Run local renderer and request-pipeline checks."),
                "benchmark": (core.SM19Diagnostics.benchmark, "Time a callable in local use."),
            },
        ),
    }

    for plugin_name, (description, capabilities, operations) in groups.items():
        registry.register_plugin(
            plugin_name,
            version="SM19",
            description=description,
            capabilities=capabilities,
            source="builtin",
        )
        for operation_name, (handler, operation_description) in operations.items():
            registry.register_operation(
                plugin_name,
                operation_name,
                handler,
                description=operation_description,
            )


__all__ = ["SM19PluginRegistry", "register_builtin_plugins", "__version__"]
