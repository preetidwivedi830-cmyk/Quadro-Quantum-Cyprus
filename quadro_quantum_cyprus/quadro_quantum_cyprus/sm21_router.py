"""
route
"""
# ============================================================
# ANJAY SM21 — SCIENTIFIC MODULE ROUTER
# Loads SM1-SM20 and routes scientific requests.
# ============================================================

from __future__ import annotations

import importlib
import inspect
import re
import traceback
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SM_MODULES = {
    f"sm{i}": {
        "id": i,
        "name": f"SM{i}",
        "module": f"sm{i}",
    }
    for i in range(1, 21)
}


# ============================================================
# ROUTER
# ============================================================

class ScientificRouter:

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = Path(base_dir or BASE_DIR)
        self.modules: dict[str, Any] = {}
        self.status: dict[str, dict[str, Any]] = {}

        self._load_modules()

    # --------------------------------------------------------
    # LOAD SM1-SM20
    # --------------------------------------------------------

    def _load_modules(self):

        for module_name, info in SM_MODULES.items():

            try:

                if str(self.base_dir) not in __import__("sys").path:
                    __import__("sys").path.insert(0, str(self.base_dir))

                module = importlib.import_module(module_name)

                self.modules[module_name] = module

                self.status[module_name] = {
                    "loaded": True,
                    "error": None,
                    "id": info["id"],
                }

            except Exception as exc:

                self.status[module_name] = {
                    "loaded": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "id": info["id"],
                }

    # --------------------------------------------------------
    # RELOAD
    # --------------------------------------------------------

    def reload(self):

        for name, module in list(self.modules.items()):

            try:
                self.modules[name] = importlib.reload(module)

            except Exception as exc:

                self.status[name]["loaded"] = False
                self.status[name]["error"] = (
                    f"{type(exc).__name__}: {exc}"
                )

        self._load_modules()

    # --------------------------------------------------------
    # MODULE INFORMATION
    # --------------------------------------------------------

    def available_modules(self):

        return [
            name
            for name, info in self.status.items()
            if info.get("loaded")
        ]

    def unavailable_modules(self):

        return {
            name: info.get("error")
            for name, info in self.status.items()
            if not info.get("loaded")
        }

    # --------------------------------------------------------
    # FIND CALLABLES
    # --------------------------------------------------------

    def _find_callables(self, module):

        preferred = [
            "execute_request",
            "execute",
            "route",
            "router",
            "run_request",
            "solve",
            "calculate",
            "compute",
            "simulate",
            "process",
            "handle",
        ]

        found = []

        for name in preferred:

            fn = getattr(module, name, None)

            if callable(fn):
                found.append(
                    (name, fn)
                )

        return found
        found = []

        for name in preferred:

            fn = getattr(module, name, None)

            if callable(fn):
                found.append((name, fn))

        return found
    # --------------------------------------------------------
    # EXECUTE MODULE
    # --------------------------------------------------------

    def execute_module(
        self,
        module_name: str,
        request: str,
        context: dict[str, Any] | None = None,
    ):

        module = self.modules.get(
            module_name
        )

        if module is None:
            return None

        context = context or {}

        # ====================================================
        # HARD SCIENTIFIC EXECUTION INTERFACE
        # ====================================================

        execute_request = getattr(
            module,
            "execute_request",
            None
        )

        if callable(execute_request):

            try:

                result = execute_request(
                    request,
                    context
                )

                return {
                    "module":
                        module_name,

                    "function":
                        "execute_request",

                    "result":
                        result,
                }

            except Exception as exc:

                return {
                    "module":
                        module_name,

                    "function":
                        "execute_request",

                    "result":
                        None,

                    "errors": [
                        {
                            "function":
                                "execute_request",

                            "error":
                                f"{type(exc).__name__}: {exc}"
                        }
                    ]
                }

        # ====================================================
        # GENERIC SCIENTIFIC INTERFACES
        # ====================================================

        functions = self._find_callables(
            module
        )

        if not functions:
            return None

        errors = []

        for function_name, function in functions:

            # NEVER execute CLI main()
            if function_name == "main":
                continue

            try:

                result = self._call_function(
                    function,
                    request,
                    context
                )

                if result is not None:

                    return {
                        "module":
                            module_name,

                        "function":
                            function_name,

                        "result":
                            result,
                    }

            except Exception as exc:

                errors.append(
                    {
                        "function":
                            function_name,

                        "error":
                            f"{type(exc).__name__}: {exc}"
                    }
                )

        return {
            "module":
                module_name,

            "function":
                None,

            "result":
                None,

            "errors":
                errors,
        }
    # --------------------------------------------------------
    # KEYWORD ROUTING
    # --------------------------------------------------------

    def _score_module(self, module_name: str, request: str):

        text = request.lower()

        keyword_map = {

            "sm1": [
                "math",
                "mathematics",
                "calculate",
                "equation",
                "algebra",
            ],

            "sm2": [
                "calculus",
                "derivative",
                "integral",
                "limit",
            ],

            "sm3": [
                "matrix",
                "linear algebra",
                "vector",
                "eigenvalue",
                "tensor",
            ],

            "sm4": [
                "numerical",
                "numerical analysis",
                "precision",
                "approximation",
            ],

            "sm5": [
                "ode",
                "differential equation",
                "pde",
                "differential",
            ],

            "sm6": [
                "probability",
                "statistics",
                "monte carlo",
                "random",
            ],

            "sm7": [
                "optimization",
                "optimize",
                "minimize",
                "maximize",
            ],

            "sm8": [
                "physics",
                "force",
                "energy",
                "momentum",
                "motion",
            ],

            "sm9": [
                "orbit",
                "orbital",
                "gravity",
                "planet",
                "trajectory",
            ],

            "sm10": [
                "n body",
                "n-body",
                "gravitational simulation",
                "particles",
            ],

            "sm11": [
                "quantum",
                "quantum mechanics",
                "schrodinger",
                "qubit",
            ],

            "sm12": [
                "relativity",
                "einstein",
                "spacetime",
                "black hole",
                "gravitational time",
            ],

            "sm13": [
                "star",
                "stellar",
                "supernova",
                "neutron star",
                "white dwarf",
            ],

            "sm14": [
                "galaxy",
                "galaxies",
                "cosmology",
                "universe",
                "dark matter",
            ],

            "sm15": [
                "astrophysics",
                "astronomy",
                "space",
                "cosmic",
            ],

            "sm16": [
                "render",
                "rendering",
                "visualization",
                "visualise",
                "visualize",
                "plot",
                "3d",
            ],

            "sm17": [
                "gpu",
                "cuda",
                "parallel",
                "parallel computing",
                "accelerate",
            ],

            "sm18": [
                "verify",
                "verification",
                "validate",
                "validation",
                "error",
                "accuracy",
            ],

            "sm19": [
                "renderer",
                "render engine",
                "animation",
                "scene",
                "visualization engine",
            ],

            "sm20": [
                "simulation",
                "simulate",
                "n-body simulation",
                "trajectory",
                "checkpoint",
                "simulation state",
            ],
        }

        score = 0

        for keyword in keyword_map.get(module_name, []):

            if keyword in text:
                score += 1

        return score

    # --------------------------------------------------------
    # SELECT MODULES
    # --------------------------------------------------------

    def select_modules(self, request: str):

        ranked = []

        for module_name in self.modules:

            score = self._score_module(
                module_name,
                request
            )

            if score > 0:
                ranked.append(
                    (score, int(module_name[2:]), module_name)
                )

        ranked.sort(
            key=lambda x: (-x[0], x[1])
        )

        return [
            module_name
            for _, _, module_name in ranked
        ]

    # --------------------------------------------------------
    # SAFE FUNCTION CALL
    # --------------------------------------------------------

    def _call_function(self, fn, request, context):

        signatures = []

        try:
            sig = inspect.signature(fn)
            signatures = list(sig.parameters.values())

        except Exception:
            signatures = []

        try:

            if len(signatures) == 0:
                return fn()

            if len(signatures) == 1:
                return fn(request)

            return fn(
                request,
                context
            )

        except TypeError:

            # Compatibility fallback for modules
            # exposing unusual signatures.

            try:
                return fn(request)

            except TypeError:

                return fn()

    # --------------------------------------------------------
    # EXECUTE MODULE
    # --------------------------------------------------------

    def execute_module(
        self,
        module_name: str,
        request: str,
        context: dict[str, Any] | None = None,
    ):

        module = self.modules.get(module_name)

        if module is None:
            return None

        context = context or {}

        functions = self._find_callables(module)

        if not functions:
            return None

        errors = []

        for function_name, function in functions:

            try:

                result = self._call_function(
                    function,
                    request,
                    context
                )

                if result is not None:

                    return {
                        "module": module_name,
                        "function": function_name,
                        "result": result,
                    }

            except Exception as exc:

                errors.append({
                    "function": function_name,
                    "error": (
                        f"{type(exc).__name__}: {exc}"
                    ),
                })

        return {
            "module": module_name,
            "function": None,
            "result": None,
            "errors": errors,
        }

    # --------------------------------------------------------
    # MAIN ROUTER FUNCTION
    # --------------------------------------------------------

    def route(
        self,
        request: str,
        context: dict[str, Any] | None = None,
    ):

        if not isinstance(request, str):
            request = str(request)

        request = request.strip()

        if not request:
            return {
                "success": False,
                "error": "Empty scientific request.",
                "modules": [],
            }

        selected = self.select_modules(request)

        # If keyword routing finds nothing,
        # don't randomly execute every SM.
        if not selected:

            return {
                "success": False,
                "error": "No scientific SM matched the request.",
                "modules": [],
                "available_modules": self.available_modules(),
            }

        results = []

        for module_name in selected:

            result = self.execute_module(
                module_name,
                request,
                context,
            )

            if result is not None:

                results.append(result)

        successful = [
            result
            for result in results
            if result.get("result") is not None
        ]

        return {
            "success": bool(successful),
            "request": request,
            "modules": selected,
            "results": results,
            "successful_results": successful,
        }


# ============================================================
# GLOBAL ROUTER INSTANCE
# ============================================================

_scientific_router = ScientificRouter()


# ============================================================
# FUNCTION FOR MAIN ANJAY SOURCE
# ============================================================

def router(
    request: str,
    context: dict[str, Any] | None = None,
):

    return _scientific_router.route(
        request,
        context,
    )


# ============================================================
# SIMPLE STRING RESULT FUNCTION
# ============================================================

def router_text(
    request: str,
    context: dict[str, Any] | None = None,
):

    result = router(
        request,
        context,
    )

    if not result.get("success"):

        return (
            "[SCIENTIFIC ROUTER ERROR] "
            + str(result.get("error"))
        )

    outputs = []

    for item in result["successful_results"]:

        outputs.append(
            f"[{item['module']}] "
            f"{item['result']}"
        )

    return "\n".join(outputs)


# ============================================================
# ROUTER STATUS
# ============================================================

def router_status():

    return {
        "loaded": _scientific_router.available_modules(),
        "failed": _scientific_router.unavailable_modules(),
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ANJAY SM21 SCIENTIFIC ROUTER")
    print("=" * 60)

    status = router_status()

    print(
        f"Loaded modules: "
        f"{len(status['loaded'])}/20"
    )

    if status["failed"]:

        print("\nFailed modules:")

        for name, error in status["failed"].items():
            print(f"  {name}: {error}")

    print("\nRouter ready.")
