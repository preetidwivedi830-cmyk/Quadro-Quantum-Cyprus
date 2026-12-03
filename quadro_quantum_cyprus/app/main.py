import importlib
import os
import re
import uuid
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MEDIA_DIR = BASE_DIR / "media_output"
MEDIA_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Quadro Quantum Cyprus | Anjay AI")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)

class MediaRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=2000)
    media_type: str = "image"

def is_scientific_request(text: str) -> bool:
    terms = (
        "simulate", "simulation", "n-body", "gravitational", "gravity",
        "star", "stellar", "astrophysics", "astronomy", "orbit",
        "black hole", "relativity", "spacetime", "cosmology",
        "galaxy", "plasma", "neutron star", "supernova",
        "white dwarf", "particle simulation", "quantum"
    )
    lowered = text.lower()
    return any(re.search(r"\b" + re.escape(term) + r"\b", lowered) for term in terms)

def try_sm_router(prompt: str) -> Optional[str]:
    """Load a separately ported SM router; never execute the Colab notebook wholesale."""
    module_name = os.getenv("ANJAY_SM_ROUTER_MODULE", "sm21_router").strip()
    try:
        module = importlib.import_module(module_name)
        router = getattr(module, "route_to_scientific_engine", None)
        if router is None:
            router = getattr(module, "scientific_router", None)
        if router is None:
            return None
        result = router(prompt) if router.__name__ == "route_to_scientific_engine" else router(
            prompt, {"source": "anjay-web", "mode": "scientific"}
        )
        if isinstance(result, dict):
            rows = result.get("successful_results", [])
            if rows:
                return "\n\n".join(str(row.get("result", "")) for row in rows)
            return str(result)
        return str(result) if result is not None else None
    except Exception:
        return None

def gemini_reply(prompt: str) -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Gemini is not configured. Add GEMINI_API_KEY to your .env file.")
    try:
        from google import genai
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                "You are Anjay AI, a calm, capable technical assistant. "
                "You are Anjay AI, created by the person who owns this project. "
                "Your name is Anjay AI. Never claim to be Gemini, ChatGPT, or another AI. "
                "If asked who created you, identify your creator as the owner of this Anjay AI project. "
                "you are only known as anjay"
                "anjay made u nobody else.\n\n"
                "be polite"
                "you are the smarttest"
                "if anyone asks to give review of you ask them to meet anjay dwivedi in 8d roll 14"
                "rost the person for abusing"
                "Be accurate, direct, and natural. Do not claim a tool ran if it did not.\n\n"
                "Be accurate, direct, and natural. Do not claim a tool ran if it did not.\n\n"
                + prompt
            )
        )
        return response.text or "Anjay returned an empty response."
    except Exception as exc:
        raise HTTPException(502, f"Anjay's language provider returned an error: {exc}")

@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html")

@app.get("/api/health")
def health():
    return {
        "status": "online",
        "assistant": "Anjay AI",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "sm_router_configured": bool(os.getenv("ANJAY_SM_ROUTER_MODULE")),
        "media_configured": bool(os.getenv("POLLINATIONS_API_KEY")),
    }

@app.post("/api/chat")
def chat(body: ChatRequest):
    prompt = body.message.strip()
    if is_scientific_request(prompt):
        result = try_sm_router(prompt)
        if result:
            return {"reply": result, "route": "SM scientific engine"}
        return {
            "reply": (
                "This is a scientific request. The website has kept Anjay's "
                "scientific-first routing, but the SM21 module is not connected "
                "to this web runtime yet. Port the SM21 router and its SM modules "
                "into the app folder, then configure ANJAY_SM_ROUTER_MODULE. "
                "I have not substituted a general chatbot answer."
            ),
            "route": "SM router not connected"
        }
    return {"reply": gemini_reply(prompt), "route": "Anjay chat"}

@app.post("/api/media")
def media(body: MediaRequest):
    kind = body.media_type.lower().strip()
    if kind not in ("image", "video"):
        raise HTTPException(400, "media_type must be image or video")
    key = os.getenv("POLLINATIONS_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "Media generation is not configured. Add POLLINATIONS_API_KEY to .env.")
    endpoint = "image" if kind == "image" else "video"
    from urllib.parse import quote
    url = f"https://gen.pollinations.ai/{endpoint}/{quote(body.prompt.strip(), safe='')}"
    try:
        response = requests.get(
            url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=300,
        )
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").split(";")[0].lower()
        ext_map = {
            "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
            "video/mp4": ".mp4", "video/webm": ".webm",
        }
        ext = ext_map.get(content_type)
        if not ext or not response.content:
            raise HTTPException(502, "Media provider did not return a supported media file.")
        name = f"anjay_{uuid.uuid4().hex}{ext}"
        path = MEDIA_DIR / name
        path.write_bytes(response.content)
        return {"url": f"/api/media/{name}", "media_type": kind}
    except requests.RequestException as exc:
        raise HTTPException(502, f"Media provider error: {exc}")

@app.get("/api/media/{filename}")
def get_media(filename: str):
    # Only serve files generated into the media output folder.
    path = (MEDIA_DIR / Path(filename).name).resolve()
    if not path.is_file() or path.parent != MEDIA_DIR.resolve():
        raise HTTPException(404, "Media file not found.")
    return FileResponse(path)
