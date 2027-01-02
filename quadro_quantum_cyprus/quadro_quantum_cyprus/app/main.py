from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MEDIA_DIR = BASE_DIR / "media_output"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)
FORGE_JOBS_DIR = MEDIA_DIR / "anjay_forge_jobs"
FORGE_JOBS_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_SESSIONS_DIR = BASE_DIR / "runtime_sessions"
MEMORY_SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
MEMORY_ENGINE_SOURCE = BASE_DIR / "memory_engine.py"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SM19_OUTPUT_DIR", str(MEDIA_DIR))

app = FastAPI(title="Quadro Quantum Cyprus | Anjay AI")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.middleware("http")
async def limit_public_api_usage(request: Request, call_next):
    """Small in-process guard against accidental public API-credit exhaustion."""
    rule = RATE_LIMITS.get(request.url.path)
    if rule is not None:
        limit, window = rule
        address = request.client.host if request.client else "unknown"
        key = f"{address}:{request.url.path}"
        now = time.monotonic()
        with RATE_LOCK:
            started, count = RATE_STATE.get(key, (now, 0))
            if now - started >= window:
                started, count = now, 0
            if count >= limit:
                retry_after = max(1, int(window - (now - started)))
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Anjay request limit reached. Please retry after the rate-limit window."},
                    headers={"Retry-After": str(retry_after)},
                )
            RATE_STATE[key] = (started, count + 1)
            if len(RATE_STATE) > 5000:
                # Expired buckets are cheap to discard; this is not persistent user data.
                RATE_STATE.clear()
    return await call_next(request)

MEMORY_CACHE: dict[str, Any] = {}
MEMORY_LOCK = threading.RLock()
SM19_MODULE: Any = None
SM19_LOCK = threading.RLock()
RATE_LOCK = threading.RLock()
RATE_STATE: dict[str, tuple[float, int]] = {}
RATE_LIMITS = {
    "/api/sm19/physics-engineer": (3, 300),
    "/api/chat": (40, 60),
    "/api/code": (8, 3600),
    "/api/media": (8, 3600),
    "/api/sm19/render": (5, 60),
    "/api/sm19/compute": (60, 60),
    "/api/sm/execute": (40, 60),
    "/api/sm19/nbody": (1, 60),
    "/api/forge/build": (1, 600),
}

SCIENTIFIC_KEYWORDS = (
    "simulate", "simulation", "n-body", "n body", "gravitational", "gravity",
    "star", "stars", "stellar", "astrophysics", "astronomy", "orbit", "orbital",
    "black hole", "relativity", "spacetime", "cosmology", "galaxy", "galaxies",
    "plasma", "neutron star", "supernova", "white dwarf", "particle simulation",
    "nebula", "radiation transport", "quantum", "solar system", "redshift",
    "big bang", "cosmic expansion", "primordial plasma", "hot plasma expansion",
    "cosmic age", "age of the universe", "universe age", "wien", "blackbody",
    "plasma frequency", "debye length", "photon energy", "photon frequency",
    "schwarzschild radius", "event horizon", "factorial", "combination",
    "symbolic expression", "simplify", "pde", "wave equation", "diffusion",
)

SYSTEM_PROMPT = """You are Anjay AI. You are a versatile assistant for mathematics, science, programming, engineering, research, and everyday questions. Answer naturally and accurately. Use connected Anjay scientific engines for scientific requests. Admit uncertainty. Never claim a calculation, file operation, or tool call succeeded unless it actually did."""

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)

class CodeRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=12000)

class ForgeBuildRequest(BaseModel):
    prompt: str = Field(min_length=8, max_length=6000)

class MediaRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=2000)
    media_type: str = "image"

class SM19ComputeRequest(BaseModel):
    properties: dict[str, Any] = Field(default_factory=dict)
    wavelengths_nm: Optional[list[float]] = None
    spectrum_points: int = Field(default=256, ge=16, le=1024)

class SM19RenderRequest(BaseModel):
    mode: str = Field(min_length=1, max_length=80)
    prompt: str = Field(default="", max_length=2000)
    parameters: dict[str, Any] = Field(default_factory=dict)
class SM19NBodyRequest(BaseModel):
    positions_m: list[list[float]] = Field(min_length=2, max_length=24)
    velocities_m_s: list[list[float]] = Field(min_length=2, max_length=24)
    masses_kg: list[float] = Field(min_length=2, max_length=24)
    duration_s: float = Field(gt=0, le=1.0e15)
    dt_max_s: float = Field(gt=0, le=1.0e12)
    softening_m: float = Field(default=0.0, ge=0.0, le=1.0e70)
    max_steps: int = Field(default=4000, ge=10, le=4000)
    history_stride: int = Field(default=10, ge=1, le=1000)
class SM19PhysicsEngineerRequest(BaseModel):
    goal: str = Field(min_length=8, max_length=6000)
    parameters: dict[str, Any] = Field(default_factory=dict)
    generate_code: bool = False
class SMExecuteRequest(BaseModel):
    module: str = Field(pattern=r"^sm(?:[1-9]|1[0-9]|20)$")
    operation: str = Field(min_length=1, max_length=80)
    parameters: dict[str, Any] = Field(default_factory=dict)


def is_scientific_request(text: str) -> bool:
    lowered = str(text).lower().strip()
    return any(re.search(r"\b" + re.escape(term) + r"\b", lowered) for term in SCIENTIFIC_KEYWORDS)


def _session_key(raw: Optional[str]) -> str:
    try:
        return str(uuid.UUID(str(raw)))
    except (ValueError, TypeError, AttributeError):
        return str(uuid.uuid4())


def get_memory_engine(session_id: Optional[str]):
    """Load the user's original memory engine in an isolated directory per browser session."""
    if not MEMORY_ENGINE_SOURCE.is_file():
        return None
    sid = _session_key(session_id)
    key = hashlib.sha256(sid.encode("utf-8")).hexdigest()
    with MEMORY_LOCK:
        if key in MEMORY_CACHE:
            return MEMORY_CACHE[key]
        session_dir = MEMORY_SESSIONS_DIR / key
        session_dir.mkdir(parents=True, exist_ok=True)
        module_path = session_dir / "memory_engine.py"
        if not module_path.exists():
            shutil.copy2(MEMORY_ENGINE_SOURCE, module_path)
        module_name = f"anjay_memory_{key}"
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        module.initialize_memory()
        MEMORY_CACHE[key] = module
        return module


def _memory_context(session_id: Optional[str], prompt: str) -> str:
    memory = get_memory_engine(session_id)
    if memory is None:
        return ""
    try:
        return memory.build_memory_context(prompt, conversation_id="web", conversation_limit=12)
    except Exception:
        return ""


def _remember_exchange(session_id: Optional[str], user_text: str, assistant_text: str) -> None:
    memory = get_memory_engine(session_id)
    if memory is None:
        return
    try:
        memory.save_conversation_message("user", user_text, conversation_id="web")
        memory.save_conversation_message("assistant", assistant_text, conversation_id="web")
        memory.save_explicit_memory(user_text)
    except Exception:
        # A memory write failure must not make an otherwise successful answer fail.
        return


def _gemini_client():
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Gemini is not configured. Add GEMINI_API_KEY in Render Environment.")
    try:
        from google import genai
        return genai.Client(api_key=key)
    except Exception as exc:
        raise HTTPException(503, f"Gemini client is unavailable: {type(exc).__name__}: {exc}")


def gemini_reply(prompt: str) -> str:
    client = _gemini_client()
    try:
        response = client.models.generate_content(model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"), contents=prompt)
        return response.text or "Anjay returned an empty response."
    except Exception:
        raise HTTPException(502, "Gemini chat is temporarily unavailable.")


def _groq_chat_reply(prompt: str) -> str:
    from groq import Groq
    client = Groq(api_key=os.environ["GROQ_API_KEY"].strip(), timeout=45, max_retries=1)
    result = client.chat.completions.create(
        model=os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b"),
        messages=[{"role": "user", "content": prompt}],
        max_completion_tokens=4096,
    )
    answer = result.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("Groq returned an empty response.")
    return answer.strip()


def general_chat_reply(prompt: str) -> tuple[str, str]:
    """Use Groq reasoning chat, with optional Gemini fallback."""
    if os.getenv("GROQ_API_KEY", "").strip():
        try:
            answer = _groq_chat_reply(prompt)
            return answer, "Groq / " + os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")
        except Exception:
            # Provider exceptions can contain credentials or request data.
            pass
    if os.getenv("ANJAY_ENABLE_GEMINI_FALLBACK", "").lower() in {"1", "true", "yes"}:
        return gemini_reply(prompt), "Gemini / " + os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
    raise HTTPException(503, "Groq chat is unavailable. Check the Groq key and model quota.")


def _code_generation_engines(prompt: str):
    """The same provider order and models used by Anjay's original code() function."""
    engines = []

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        def run_groq():
            from groq import Groq
            client = Groq(api_key=groq_key)
            result = client.chat.completions.create(
                model=os.getenv("GROQ_CODE_MODEL", os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")),
                messages=[
                    {"role": "system", "content": "You are Anjay AI, an expert programmer. Generate complete runnable code only. Preserve requested functionality."},
                    {"role": "user", "content": f"Generate exactly what I ask. Return complete code only, no explanation or Markdown fences.\n\n{prompt}"},
                ],
                temperature=0.2,
            )
            return result.choices[0].message.content
        engines.append(("Groq", run_groq))

    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if openrouter_key:
        def run_openrouter():
            from openai import OpenAI
            client = OpenAI(api_key=openrouter_key, base_url="https://openrouter.ai/api/v1")
            result = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {"role": "system", "content": "You are Anjay AI, an expert programmer. Generate complete runnable code only. Preserve requested functionality."},
                    {"role": "user", "content": prompt},
                ],
            )
            return result.choices[0].message.content
        engines.append(("OpenRouter", run_openrouter))

    if os.getenv("ANJAY_ENABLE_GEMINI_FALLBACK", "").lower() in {"1", "true", "yes"} and os.getenv("GEMINI_API_KEY", "").strip():
        engines.append(("Gemini", lambda: _gemini_client().models.generate_content(
            model="gemini-2.5-flash", contents=prompt).text))

    meta_key = os.getenv("META_API_KEY", "").strip()
    if meta_key:
        def run_meta():
            from openai import OpenAI
            client = OpenAI(api_key=meta_key, base_url="https://api.llama.com/compat/v1/")
            result = client.chat.completions.create(
                model="Llama-4-Maverick-17B-128E-Instruct-FP8",
                messages=[
                    {"role": "system", "content": "You are Anjay AI's expert coding engine. Generate complete runnable code only. Do not explain or use Markdown fences."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return result.choices[0].message.content
        engines.append(("Meta AI", run_meta))

    return engines


def generate_code_with_original_fallback(prompt: str) -> tuple[str, str]:
    errors = []
    engines = _code_generation_engines(prompt)
    if not engines:
        raise HTTPException(503, "No Anjay code-generation provider is configured. Add one of GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, or META_API_KEY.")
    for name, engine in engines:
        try:
            result = engine()
            if not isinstance(result, str) or not result.strip():
                raise RuntimeError("Provider returned an empty code response.")
            code = result.strip()
            if code.startswith("```"):
                code = "\n".join(code.splitlines()[1:-1]).strip()
            return code, name
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise HTTPException(502, "All configured Anjay code engines failed. " + " | ".join(errors))


def wolfram_result(prompt: str) -> Optional[str]:
    """Preserve the original Anjay Wolfram-first helper, using a Render secret instead of a code literal."""
    app_id = os.getenv("WOLFRAM_APP_ID", "").strip()
    if not app_id or is_scientific_request(prompt):
        return None
    try:
        response = requests.get(
            "https://api.wolframalpha.com/v1/result",
            params={"appid": app_id, "i": prompt},
            timeout=18,
        )
        if response.status_code == 200:
            text = response.text.strip()
            lowered = text.lower()
            if text and "did not understand" not in lowered and "no short answer available" not in lowered:
                return text
    except requests.RequestException:
        return None
    return None


def is_news_request(prompt: str) -> bool:
    text = prompt.lower().strip()
    return any(term in text for term in ("news", "headlines", "headline", "latest news"))


def news_reply() -> str:
    """Use the NewsAPI BBC News endpoint present in the original Anjay terminal program."""
    key = os.getenv("NEWS_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "News is not configured. Add NEWS_API_KEY in Render Environment.")
    try:
        response = requests.get(
            "https://newsapi.org/v2/top-headlines",
            params={"sources": "bbc-news", "apiKey": key},
            timeout=18,
        )
        response.raise_for_status()
        payload = response.json()
        articles = payload.get("articles", [])[:5]
        if not articles:
            return "BBC News returned no headlines right now."
        rows = []
        for index, article in enumerate(articles, start=1):
            title = str(article.get("title") or "Untitled headline")
            description = str(article.get("description") or "").strip()
            url = str(article.get("url") or "").strip()
            rows.append(f"{index}. {title}" + (f"\n   {description}" if description else "") + (f"\n   {url}" if url else ""))
        return "BBC News headlines\n\n" + "\n\n".join(rows)
    except requests.RequestException as exc:
        raise HTTPException(502, f"Anjay NewsAPI request failed: {type(exc).__name__}: {exc}")
    except (ValueError, TypeError) as exc:
        raise HTTPException(502, f"NewsAPI returned invalid data: {type(exc).__name__}: {exc}")


def scientific_reply(prompt: str) -> tuple[str, str]:
    # Use the user's original SM21 keyword router to record the modules it selects,
    # then call the real module APIs through the web adapter. Most original SM files
    # expose classes, not top-level execute_request functions.
    selected = []
    try:
        router = importlib.import_module("sm21_router")
        selected = router._scientific_router.select_modules(prompt)
    except Exception:
        router = None

    try:
        from anjay_web_adapters import route_science_request
        adapted = route_science_request(prompt, MEDIA_DIR)
    except Exception as exc:
        raise HTTPException(500, f"Anjay's original SM adapter failed: {type(exc).__name__}: {exc}")

    if adapted is not None:
        media_file = adapted.get("media_file") if isinstance(adapted, dict) else None
        if media_file:
            info = _media_file_response(Path(media_file))
            if info:
                adapted["media_url"] = info["media_url"]
        for source_key, target_key in (("preview_file", "preview_url"), ("report_file", "report_url")):
            candidate = adapted.get(source_key)
            if candidate:
                info = _media_file_response(Path(candidate))
                if info:
                    adapted[target_key] = info["media_url"]
        adapted["sm21_selected_modules"] = selected
        return json.dumps(_json_safe(adapted), ensure_ascii=False, indent=2), str(adapted.get("module", "Anjay SM engine"))

    # Preserve the original SM21 router for any module that already exposes its
    # expected interface. Do not send failed scientific requests to Gemini.
    if router is not None:
        try:
            result = router.router(prompt, {"source": "anjay", "mode": "scientific"})
        except Exception as exc:
            result = {"success": False, "error": f"{type(exc).__name__}: {exc}"}
        if isinstance(result, dict) and result.get("success"):
            items = result.get("successful_results", [])
            reply_parts = []
            for item in items:
                value = item.get("result") if isinstance(item, dict) else item
                reply_parts.append(json.dumps(_json_safe(value), ensure_ascii=False, indent=2)
                                   if isinstance(value, (dict, list)) else str(value))
            return "\n\n".join(part for part in reply_parts if part) or "SM21 returned an empty result.", "SM21: " + ", ".join(result.get("modules", []))

    status = router.router_status() if router is not None else {}
    failed = status.get("failed", {}) if isinstance(status, dict) else {}
    return json.dumps({
        "status": "needs_module_parameters",
        "message": "Anjay kept this request on the scientific route. The selected SM module has no natural-language adapter for this particular request yet. Use the SM module operation API with the program's explicit operation and input parameters.",
        "sm21_selected_modules": selected,
        "loaded_modules": status.get("loaded", []) if isinstance(status, dict) else [],
        "failed_modules": failed,
    }, ensure_ascii=False, indent=2), "SM21 scientific router"


def _load_sm19():
    global SM19_MODULE
    if SM19_MODULE is not None:
        return SM19_MODULE
    with SM19_LOCK:
        if SM19_MODULE is None:
            try:
                SM19_MODULE = importlib.import_module("sm19")
            except Exception as exc:
                raise HTTPException(503, f"Anjay SM19 could not load: {type(exc).__name__}: {exc}")
    return SM19_MODULE


def _json_safe(value: Any, depth: int = 0):
    if depth > 7:
        return "[nested value omitted]"
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            if value.size <= 1200:
                return _json_safe(value.tolist(), depth + 1)
            finite = value[np.isfinite(value)] if np.issubdtype(value.dtype, np.number) else np.array([])
            summary = {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
            if finite.size:
                summary.update({"min": float(finite.min()), "max": float(finite.max()), "mean": float(finite.mean())})
            return summary
        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in value.items()
                if k not in {"figure", "engine", "renderer", "module"}}
    if isinstance(value, (list, tuple)):
        if len(value) > 300:
            return {"type": "sequence", "length": len(value), "preview": [_json_safe(v, depth + 1) for v in value[:20]]}
        return [_json_safe(v, depth + 1) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _media_file_response(path: Path) -> Optional[dict[str, str]]:
    try:
        full = path.resolve()
        if full.parent != MEDIA_DIR.resolve() or not full.is_file():
            return None
        return {"media_url": f"/api/generated/{full.name}", "filename": full.name}
    except OSError:
        return None

STOCKFISH_ASSETS = {
    "stockfish-19-lite-single.js": [
        "https://cdn.jsdelivr.net/npm/stockfish@19.0.1/bin/stockfish-19-lite-single.js",
        "https://unpkg.com/stockfish@19.0.1/bin/stockfish-19-lite-single.js",
        "https://github.com/nmrugg/stockfish.js/releases/download/v19.0.1/stockfish-19-lite-single.js",
    ],
    "stockfish-19-lite-single.wasm": [
        "https://cdn.jsdelivr.net/npm/stockfish@19.0.1/bin/stockfish-19-lite-single.wasm",
        "https://unpkg.com/stockfish@19.0.1/bin/stockfish-19-lite-single.wasm",
        "https://github.com/nmrugg/stockfish.js/releases/download/v19.0.1/stockfish-19-lite-single.wasm",
    ],
}


@app.get("/api/stockfish/{asset_name}")
def stockfish_asset(asset_name: str):
    urls = STOCKFISH_ASSETS.get(asset_name)

    if not urls:
        raise HTTPException(
            status_code=404,
            detail="Stockfish asset not found"
        )

    for url in urls:
        try:
            result = requests.get(url, timeout=30)
            result.raise_for_status()

            if len(result.content) > 4 * 1024 * 1024:
                raise HTTPException(
                    status_code=413,
                    detail="Asset too large"
                )

            content_type = (
                "application/wasm"
                if asset_name.endswith(".wasm")
                else "application/javascript"
            )

            return Response(
                content=result.content,
                media_type=content_type,
                headers={
                    "Cache-Control": "public, max-age=86400",
                    "X-Content-Type-Options": "nosniff",
                },
            )

        except requests.RequestException as exc:
            print(
                f"Stockfish download failed: {url} - {exc}",
                flush=True
            )

    raise HTTPException(
        status_code=502,
        detail="All Stockfish download sources failed"
    )

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")

@app.get("/api/health")
def health():
    return {
        "status": "online",
        "assistant": "Anjay AI",
        "chat_model": {
            "primary": os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b") if os.getenv("GROQ_API_KEY", "").strip() else None,
            "fallback": os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")
                        if os.getenv("ANJAY_ENABLE_GEMINI_FALLBACK", "").lower() in {"1", "true", "yes"} else None,
        },
        "providers": {
            "gemini": bool(os.getenv("GEMINI_API_KEY")),
            "groq": bool(os.getenv("GROQ_API_KEY")),
            "openrouter": bool(os.getenv("OPENROUTER_API_KEY")),
            "meta": bool(os.getenv("META_API_KEY")),
            "wolfram": bool(os.getenv("WOLFRAM_APP_ID")),
            "pollinations": bool(os.getenv("POLLINATIONS_API_KEY")),
            "news": bool(os.getenv("NEWS_API_KEY")),
        },
        "programs": {
            "memory_engine": MEMORY_ENGINE_SOURCE.is_file(),
            "sm21_router_source": (BASE_DIR / "sm21_router.py").is_file(),
            "sm19_source": (BASE_DIR / "sm19.py").is_file(),
            "sm_modules_present": all((BASE_DIR / f"sm{i}.py").is_file() for i in range(1, 21)),
            "sm19_bigbang_program": (BASE_DIR / "sm19_bigbang_blast.py").is_file(),
        },
        "note": "The public Render instance has CPU-only, resource-limited execution; no local PC GPU is exposed to this service.",
    }

@app.get("/api/providers")
def provider_status():
    return health()["providers"]

@app.get("/api/news")
def news():
    return {"source": "BBC News", "headlines": news_reply()}

@app.get("/api/memory/stats")
def memory_stats(x_anjay_session: Optional[str] = Header(default=None)):
    memory = get_memory_engine(x_anjay_session)
    if memory is None:
        return {"available": False}
    stats = memory.memory_stats()
    return {"available": True, "permanent_count": stats.get("permanent_count", 0),
            "conversation_count": stats.get("conversation_count", 0),
            "minute_count": stats.get("minute_count", 0),
            "storage_note": "This Render instance uses local ephemeral storage; memory may reset after a restart or redeploy."}

@app.post("/api/chat")
def chat(body: ChatRequest, x_anjay_session: Optional[str] = Header(default=None)):
    prompt = body.message.strip()
    session_id = _session_key(x_anjay_session)
    memory_context = _memory_context(session_id, prompt)
    full_prompt = SYSTEM_PROMPT
    if memory_context:
        full_prompt += "\n\n" + memory_context
    full_prompt += "\n\nUSER: " + prompt

    if is_scientific_request(prompt):
        reply, route = scientific_reply(prompt)
    elif is_news_request(prompt):
        reply, route = news_reply(), "BBC News / NewsAPI"
    else:
        result = wolfram_result(prompt)
        if result:
            reply, route = result, "Wolfram Alpha"
        else:
            reply, route = general_chat_reply(full_prompt)

    _remember_exchange(session_id, prompt, reply)
    return {"reply": reply, "route": route, "session_id": session_id}

@app.post("/api/code")
def code(body: CodeRequest, x_anjay_session: Optional[str] = Header(default=None)):
    session_id = _session_key(x_anjay_session)
    context = _memory_context(session_id, body.prompt)
    prompt = body.prompt if not context else context + "\n\n" + body.prompt
    generated, provider = generate_code_with_original_fallback(prompt)
    _remember_exchange(session_id, body.prompt, generated)
    return {"reply": generated, "route": f"Code generation / {provider}", "session_id": session_id}

@app.get("/api/forge/status")
def forge_status():
    """Show which Anjay coding providers can participate in Forge."""
    forge = importlib.import_module("anjay_forge")
    return forge.provider_status()

@app.post("/api/forge/build")
def forge_build(body: ForgeBuildRequest):
    """Queue a 500-part additive code-generation job."""
    forge = importlib.import_module("anjay_forge")
    try:
        return forge.start_build(body.prompt, BASE_DIR, FORGE_JOBS_DIR)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except RuntimeError as exc:
        message = str(exc)
        code = 429 if "already running" in message.lower() else 503
        raise HTTPException(code, message)

@app.get("/api/forge/jobs/{job_id}")
def forge_job_status(job_id: str):
    forge = importlib.import_module("anjay_forge")
    try:
        return forge.get_job_status(job_id, FORGE_JOBS_DIR)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))

@app.get("/api/forge/download/{job_id}")
def forge_download(job_id: str):
    forge = importlib.import_module("anjay_forge")
    try:
        archive = forge.get_download_path(job_id, FORGE_JOBS_DIR)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))
    return FileResponse(archive, media_type="application/zip", filename="anjay_forge_500.zip")

@app.get("/api/sm/status")
def sm_status():
    try:
        router = importlib.import_module("sm21_router")
        return router.router_status()
    except Exception as exc:
        raise HTTPException(503, f"SM21 status unavailable: {type(exc).__name__}: {exc}")

@app.get("/api/sm/catalog")
def sm_catalog():
    from anjay_web_adapters import module_catalog
    router_status = sm_status()
    return {"modules": module_catalog(), "router": router_status}

@app.post("/api/sm/execute")
def sm_execute(body: SMExecuteRequest):
    from anjay_web_adapters import execute_module_operation
    try:
        result = execute_module_operation(body.module, body.operation, body.parameters)
        return {"status": "success", "module": body.module, "operation": body.operation, "result": _json_safe(result)}
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, f"{body.module.upper()}.{body.operation}: {exc}")
    except Exception as exc:
        raise HTTPException(500, f"{body.module.upper()}.{body.operation} failed: {type(exc).__name__}: {exc}")

@app.get("/api/sm19/status")
def sm19_status():
    sm19 = _load_sm19()
    return {
        "status": "loaded",
        "version": "SM19 Universal Scientific Renderer",
        "backend": sm19.SM19Backend.status(),
        "gpu": sm19.sm19_gpu_status(),
        "self_test": sm19.sm19_self_test(),
    }
@app.get("/api/sm19/plugins")
def sm19_plugin_status_api():
    """List installed SM19 plugin groups and operations."""
    sm19 = _load_sm19()

    try:
        return _json_safe(sm19.sm19_plugin_status())
    except Exception as exc:
        raise HTTPException(
            503,
            f"SM19 plugin registry unavailable: {type(exc).__name__}: {exc}",
        )
@app.post("/api/sm19/compute")
def sm19_compute(body: SM19ComputeRequest):
    sm19 = _load_sm19()
    result = sm19.sm19_compute_physics(
        body.properties,
        wavelengths_nm=body.wavelengths_nm,
        spectrum_points=body.spectrum_points,
    )
    return _json_safe(result)
@app.get("/api/sm19/physics-engineer/status")
def sm19_physics_engineer_status():
    try:
        engineer = importlib.import_module("sm19_physics_engineer")
        return engineer.status()
    except Exception as exc:
        raise HTTPException(
            503,
            f"Physics Engineer unavailable: {type(exc).__name__}: {exc}"
        )


@app.post("/api/sm19/physics-engineer")
def sm19_physics_engineer(body: SM19PhysicsEngineerRequest):
    try:
        engineer = importlib.import_module("sm19_physics_engineer")

        result = engineer.run_engineering_request(
            _load_sm19(),
            body.goal,
            body.parameters,
            generate_code=body.generate_code,
            output_dir=MEDIA_DIR,
        )

        return _json_safe(result)

    except ValueError as exc:
        raise HTTPException(422, str(exc))

    except Exception as exc:
        raise HTTPException(
            502,
            f"SM19 Physics Engineer failed: {type(exc).__name__}: {exc}"
        )
@app.post("/api/sm19/nbody")
def sm19_nbody(body: SM19NBodyRequest):
    """Run bounded direct-gravity N-body integration and render one 4096x4096 image."""
    import numpy as np

    count = len(body.positions_m)

    if not 2 <= count <= 24:
        raise HTTPException(422, "Use between 2 and 24 bodies.")

    if len(body.velocities_m_s) != count or len(body.masses_kg) != count:
        raise HTTPException(422, "Positions, velocities, and masses must match.")

    if any(len(row) != 3 for row in body.positions_m):
        raise HTTPException(422, "Each position needs exactly 3 coordinates.")

    if any(len(row) != 3 for row in body.velocities_m_s):
        raise HTTPException(422, "Each velocity needs exactly 3 components.")

    positions = np.asarray(body.positions_m, dtype=np.float64)
    velocities = np.asarray(body.velocities_m_s, dtype=np.float64)
    masses = np.asarray(body.masses_kg, dtype=np.float64)

    if not (
        np.all(np.isfinite(positions))
        and np.all(np.isfinite(velocities))
        and np.all(np.isfinite(masses))
    ):
        raise HTTPException(422, "All input values must be finite.")

    if np.any(masses <= 0):
        raise HTTPException(422, "Every body must have a positive mass.")

    if (
        np.max(np.abs(positions)) > 1.0e70
        or np.max(np.abs(velocities)) > 1.0e70
        or np.max(np.abs(masses)) > 1.0e70
    ):
        raise HTTPException(422, "Input magnitudes exceed the supported numerical range.")

    if body.softening_m == 0:
        for i in range(count):
            distances = np.linalg.norm(positions[i + 1:] - positions[i], axis=1)
            if np.any(distances == 0):
                raise HTTPException(
                    422,
                    "Two bodies occupy the same position. Use nonzero softening or separate them."
                )

    sm19 = _load_sm19()

    filename = f"sm19_nbody_{uuid.uuid4().hex}.png"
    output_path = MEDIA_DIR / filename
    report_path = output_path.with_suffix(".report.json")

    try:
        simulation = sm19.sm19_nbody_adaptive_simulation(
            positions_m=positions,
            velocities_m_s=velocities,
            masses_kg=masses,
            duration_s=body.duration_s,
            dt_max_s=body.dt_max_s,
            softening_m=body.softening_m,
            max_steps=body.max_steps,
            history_stride=body.history_stride,
        )

        render = sm19.sm19_render_nbody_4096(
            simulation,
            output_path=str(output_path),
            width=4096,
            height=4096,
        )

        report = {
            "simulation": {
                key: value
                for key, value in simulation.items()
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
            "accuracy_scope": (
                "Direct Newtonian point-mass gravity with adaptive velocity-Verlet. "
                "Numerical mechanical-energy and momentum errors are measured. "
                "This does not solve general relativity, collisions, hydrodynamics, "
                "magnetohydrodynamics, radiation transport, or nuclear reactions."
            ),
            "hosted_limits": {
                "maximum_bodies": 24,
                "maximum_steps": 4000,
                "history_stride": body.history_stride,
            },
        }

        report_path.write_text(
            json.dumps(
                _json_safe(report),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    except Exception as exc:
        for generated in (output_path, report_path):
            try:
                generated.unlink(missing_ok=True)
            except OSError:
                pass

        raise HTTPException(
            500,
            f"SM19 N-body simulation failed: {type(exc).__name__}: {exc}",
        )

    return {
        "status": simulation["status"],
        "image_url": f"/api/generated/{filename}",
        "report_url": f"/api/generated/{report_path.name}",
        "metrics": {
            "solver": simulation["solver"],
            "steps": simulation["steps"],
            "duration_completed_s": simulation["duration_completed_s"],
            "relative_mechanical_energy_error": (
                simulation["relative_mechanical_energy_error"]
            ),
            "momentum_error_kg_m_s": simulation["momentum_error_kg_m_s"],
            "center_of_mass_drift_m": simulation["center_of_mass_drift_m"],
            "minimum_timestep_s": simulation["minimum_timestep_s"],
            "maximum_acceleration_m_s2": (
                simulation["maximum_acceleration_m_s2"]
            ),
        },
        "render": {
            "width": render["width"],
            "height": render["height"],
            "format": render["format"],
            "bodies": render["bodies"],
        },
    }
SM19_WEB_PARAMETERS = {
    "body_type", "temperature", "temperature_K", "temperature_k", "wavelength_min_nm",
    "wavelength_max_nm", "samples", "width", "height", "size", "seed", "n_particles",
    "particles", "n_depth", "fps", "frames", "steps", "duration_seconds", "raytrace_width",
    "equation", "bounds", "epoch_days", "mass_solar", "distance_mpc", "inclination_deg",
    "disk_outer_radius_rg", "camera_distance", "field_of_view_deg", "body_radius", "body_color",
    "rotation_deg", "rings", "ring_tilt_deg", "ray_step", "max_steps", "ray_steps",
    "exposure", "hotspot_amplitude", "animate", "luminosity_W", "radius_m", "mass_kg",
    "distance_m", "energy_density", "density", "magnetic_field",
}

def _bounded_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError, OverflowError):
        return default


@app.post("/api/sm19/render")
def sm19_render(body: SM19RenderRequest):
    sm19 = _load_sm19()
    mode = body.mode.strip().lower().replace("-", "_").replace(" ", "_")
    allowed_modes = {
        "stellar_temperature", "stellar_luminosity", "blackbody_spectrum", "thermal_map",
        "stellar_disk", "gravity_field", "radiation_rays", "equation_surface", "solar_system",
        "rotating_star_animation", "eagle_nebula", "nebula_model", "nebula_video",
        "schwarzschild_black_hole_image", "schwarzschild_black_hole_video", "local_supernova_video",
        "black_hole_accretion_video", "black_hole_particle_video", "nasa_black_hole_video",
        "nasa_supernova_time_lapse", "nasa_kepler_supernova_lifecycle",
        "horsehead_nebula", "jpl_horizons_vectors", "jpl_horizons_observer",
        "nasa_search", "nasa_apod", "autonomous_image",
        "universe_body_image", "universe_body_video", "big_bang_expansion_video",
    }
    if mode not in allowed_modes:
        raise HTTPException(400, f"Unsupported SM19 mode. Choose one of: {', '.join(sorted(allowed_modes))}")

    video_modes = {
        "nebula_video", "schwarzschild_black_hole_video", "local_supernova_video",
        "black_hole_accretion_video", "black_hole_particle_video", "nasa_black_hole_video",
        "nasa_supernova_time_lapse", "nasa_kepler_supernova_lifecycle", "universe_body_video",
        "big_bang_expansion_video",
    }
    gif_modes = {"rotating_star_animation"}
    extension = ".mp4" if mode in video_modes else (".gif" if mode in gif_modes else ".png")
    filename = f"sm19_{mode}_{uuid.uuid4().hex}{extension}"
    output_path = MEDIA_DIR / filename

    raw_params = dict(body.parameters or {})
    # Ignore file paths, shell-like controls, and unknown kwargs from public callers.
    params = {k: v for k, v in raw_params.items() if k in SM19_WEB_PARAMETERS}
    # Keep hosted jobs within the small CPU/RAM budget of Render Free. The exact same
    # source programs can run at higher settings locally on the user's RTX GPU.
    params.update({"mode": mode, "show": False, "output_path": str(output_path), "prompt": body.prompt})
    if mode == "equation_surface" and body.prompt.strip():
        params.setdefault("equation", body.prompt.strip())
    params["use_gpu"] = False
    params["size"] = _bounded_int(params.get("size", 320 if mode in {"nebula_video", "eagle_nebula", "nebula_model"} else 512), 320, 64, 512)
    params["width"] = _bounded_int(params.get("width", 640), 640, 64, 640)
    params["height"] = _bounded_int(params.get("height", 360), 360, 64, 360)
    params["fps"] = _bounded_int(params.get("fps", 8), 8, 1, 12)
    params["frames"] = _bounded_int(params.get("frames", 24), 24, 2, 48)
    params["n_depth"] = _bounded_int(params.get("n_depth", 18), 18, 4, 24)
    params["particles"] = _bounded_int(params.get("particles", 3500), 3500, 100, 5000)
    params["n_particles"] = _bounded_int(params.get("n_particles", 800), 800, 100, 5000)
    params["raytrace_width"] = _bounded_int(params.get("raytrace_width", 160), 160, 64, 320)
    params["steps"] = _bounded_int(params.get("steps", 80), 80, 1, 120)
    params["duration_seconds"] = _bounded_int(params.get("duration_seconds", 3), 3, 1, 5)
    params["max_steps"] = _bounded_int(params.get("max_steps", 1600), 1600, 100, 2000)
    params["ray_steps"] = _bounded_int(params.get("ray_steps", 300), 300, 50, 600)
    params["quality"] = 5
    config = sm19.SM19Config(
        width=640, height=360, fps=8, max_particles=100_000,
        chunk_size=8192, use_cuda=False, random_seed=19, output_dir=str(MEDIA_DIR),
    )
    try:
        if mode == "big_bang_expansion_video":
            # This calls the user's separate SM19 Big Bang-style hot-plasma animation program.
            # Hosted preset is intentionally modest; local PC use can retain the larger defaults.
            bigbang = importlib.import_module("sm19_bigbang_blast")
            preview_path = output_path.with_name(output_path.stem + "_preview.png")
            report_path = output_path.with_name(output_path.stem + "_report.json")
            result = bigbang.render(
                str(output_path), str(preview_path), str(report_path),
                width=640, height=360, fps=12, duration=4.0, particles=2500, seed=19019,
            )
            result = dict(result)
            result["preview_image"] = str(preview_path)
            result["report_path"] = str(report_path)
        elif mode == "universe_body_image":
            prompt_body = re.search(r"\b(black_hole|star|planet|moon|asteroid|comet|neutron_star|white_dwarf|galaxy|nebula|star_cluster|binary_star|custom)\b", body.prompt.lower())
            body_type = str(params.pop("body_type", prompt_body.group(1) if prompt_body else "black_hole"))
            width = int(params.pop("width", 640))
            height = int(params.pop("height", 360))
            image_fn = sm19.render_universe_body_image
            reserved = {"output_path", "body_type", "width", "height", "use_gpu", "require_gpu", "return_image"}
            render_kwargs = {k: v for k, v in params.items() if k in inspect.signature(image_fn).parameters and k not in reserved}
            result = image_fn(
                output_path=str(output_path), body_type=body_type, width=width, height=height,
                use_gpu=False, require_gpu=False, **render_kwargs
            )
        elif mode == "universe_body_video":
            prompt_body = re.search(r"\b(black_hole|star|planet|moon|asteroid|comet|neutron_star|white_dwarf|galaxy|nebula|star_cluster|binary_star|custom)\b", body.prompt.lower())
            body_type = str(params.pop("body_type", prompt_body.group(1) if prompt_body else "black_hole"))
            width = int(params.pop("width", 320))
            height = int(params.pop("height", 180))
            fps = int(params.pop("fps", 8))
            frames = int(params.pop("frames", 16))
            video_fn = sm19.render_universe_body_video
            reserved = {"output_path", "body_type", "width", "height", "fps", "frames", "quality", "use_gpu", "require_gpu", "animate"}
            render_kwargs = {k: v for k, v in params.items() if k in inspect.signature(video_fn).parameters and k not in reserved}
            result = video_fn(
                output_path=str(output_path), body_type=body_type, width=width, height=height,
                fps=fps, frames=frames, quality="preview", use_gpu=False, require_gpu=False, **render_kwargs
            )
        else:
            result = sm19.execute_request(params, resolution=48, config=config)
    except Exception as exc:
        raise HTTPException(500, f"SM19 execution failed: {type(exc).__name__}: {exc}")
    if isinstance(result, dict) and result.get("status") == "error":
        raise HTTPException(422, {"message": result.get("error", "SM19 request failed"), "mode": mode})

    figure = result.pop("figure", None) if isinstance(result, dict) else None
    if figure is not None and not output_path.exists():
        try:
            figure.savefig(output_path, dpi=110, bbox_inches="tight")
        finally:
            try:
                import matplotlib.pyplot as plt
                plt.close(figure)
            except Exception:
                pass

    file_info = _media_file_response(output_path)
    if file_info is None and isinstance(result, dict):
        for key in ("path", "output_path", "image_path", "video_path"):
            candidate = result.get(key)
            if isinstance(candidate, str):
                file_info = _media_file_response(Path(candidate))
                if file_info:
                    break
    safe_result = _json_safe(result)
    response_payload = {"status": "success", "mode": mode, "result": safe_result, **(file_info or {})}
    if isinstance(result, dict):
        for key, url_key in (("preview_image", "preview_url"), ("contact_sheet", "contact_sheet_url")):
            candidate = result.get(key)
            if candidate:
                info = _media_file_response(Path(candidate))
                if info:
                    response_payload[url_key] = info["media_url"]
        report_candidate = result.get("report_path")
        if report_candidate:
            info = _media_file_response(Path(report_candidate))
            if info:
                response_payload["report_url"] = info["media_url"]
    return response_payload

@app.post("/api/media")
def media(body: MediaRequest):
    kind = body.media_type.lower().strip()
    if kind not in ("image", "video"):
        raise HTTPException(400, "media_type must be image or video")
    key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Media generation is not configured. Add POLLINATIONS_API_KEY in Render Environment.")
    endpoint = "image" if kind == "image" else "video"
    from urllib.parse import quote
    url = f"https://gen.pollinations.ai/{endpoint}/{quote(body.prompt.strip(), safe='')}"
    try:
        response = requests.get(url, headers={"Authorization": f"Bearer {key}"}, timeout=300)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").split(";")[0].lower()
        ext_map = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
                   "video/mp4": ".mp4", "video/webm": ".webm"}
        ext = ext_map.get(content_type)
        if not ext or not response.content:
            raise HTTPException(502, "Media provider did not return a supported media file.")
        name = f"anjay_{uuid.uuid4().hex}{ext}"
        path = MEDIA_DIR / name
        path.write_bytes(response.content)
        return {"url": f"/api/generated/{name}", "media_type": kind}
    except requests.RequestException as exc:
        raise HTTPException(502, f"Media provider error: {exc}")

@app.get("/api/generated/{filename}")
def get_generated(filename: str):
    path = (MEDIA_DIR / Path(filename).name).resolve()
    if not path.is_file() or path.parent != MEDIA_DIR.resolve():
        raise HTTPException(404, "Generated file not found. It may have expired after a Render restart.")
    return FileResponse(path)
