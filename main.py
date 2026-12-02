"""Render entry point for the complete Anjay AI web application.

Render starts `app.main:app` from the outer project directory. The full Anjay
backend, SM1-SM20 modules, SM21 router, SM19 renderer, adapters and enhanced
frontend live in the nested `quadro_quantum_cyprus/` directory.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CORE_DIR = PROJECT_DIR / "quadro_quantum_cyprus"
CORE_APP = CORE_DIR / "app" / "main.py"

if not CORE_APP.is_file():
    raise RuntimeError(
        "Anjay's full backend was not found. Expected: " + str(CORE_APP)
    )

# Preserve the original import names used by the user's SM modules.
sys.path.insert(0, str(CORE_DIR))

spec = importlib.util.spec_from_file_location("anjay_full_backend", CORE_APP)
if spec is None or spec.loader is None:
    raise RuntimeError("Could not create a loader for Anjay's full backend.")

backend = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = backend
spec.loader.exec_module(backend)

# Keep Render's existing start command: uvicorn app.main:app --host 0.0.0.0 --port $PORT
app = backend.app
