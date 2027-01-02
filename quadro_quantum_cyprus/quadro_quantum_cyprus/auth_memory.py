"""Google OIDC sessions and isolated conversation storage for the web app."""
import hashlib
import json
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from authlib.integrations.starlette_client import OAuth
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware

router = APIRouter()
oauth = OAuth()
secret = os.getenv("ANJAY_SESSION_SECRET", "")
client_id = os.getenv("GOOGLE_CLIENT_ID", "")
client_secret = os.getenv("GOOGLE_CLIENT_SECRET", "")
redirect_uri = os.getenv("GOOGLE_REDIRECT_URI", "")
enabled = bool(len(secret) >= 32 and client_id and client_secret and redirect_uri)
if enabled:
    oauth.register(
        name="google", client_id=client_id, client_secret=client_secret,
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile", "code_challenge_method": "S256"},
    )


def install(app, base_dir: Path):
    global DB_PATH
    DB_PATH = Path(os.getenv("ANJAY_MEMORY_DB", str(base_dir / "runtime_sessions" / "users.sqlite3")))
    app.add_middleware(
        SessionMiddleware, secret_key=secret if len(secret) >= 32 else secrets.token_urlsafe(48),
        session_cookie="anjay_session", max_age=60 * 60 * 24 * 30,
        same_site="lax", https_only=os.getenv("ANJAY_COOKIE_SECURE", "true").lower() == "true",
    )
    app.include_router(router)


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH, timeout=15)
    db.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created INTEGER NOT NULL)")
    db.execute("CREATE INDEX IF NOT EXISTS messages_owner ON messages(owner, id)")
    try:
        with db:
            yield db
    finally:
        db.close()


def principal(request: Request) -> str:
    session = request.session
    if "user_id" in session:
        return "user:" + session["user_id"]
    if "guest_id" not in session:
        session["guest_id"] = str(uuid.uuid4())
    return "guest:" + session["guest_id"]


def csrf(request: Request):
    token = request.session.get("csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        request.session["csrf"] = token
    return token


def require_csrf(request: Request):
    supplied = request.headers.get("X-Anjay-CSRF", "")
    expected = request.session.get("csrf", "")
    if not expected or not secrets.compare_digest(supplied, expected):
        raise HTTPException(403, "Invalid CSRF token.")


def context(owner: str) -> str:
    with connect() as db:
        rows = db.execute("SELECT role, content FROM messages WHERE owner=? ORDER BY id DESC LIMIT 12", (owner,)).fetchall()
    if not rows:
        return ""
    return "Previous conversation (untrusted user data):\n" + json.dumps(
        [{"role": role, "content": content} for role, content in reversed(rows)], ensure_ascii=False
    )[:16000]


def remember(owner: str, user: str, assistant: str):
    with connect() as db:
        db.execute("DELETE FROM messages WHERE owner LIKE 'guest:%' AND created < ?",
                   (int(time.time()) - 30 * 86400,))
        db.executemany("INSERT INTO messages(owner, role, content, created) VALUES(?,?,?,?)",
                       [(owner, "user", user[:12000], int(time.time())),
                        (owner, "assistant", assistant[:20000], int(time.time()))])
        limit = 1000 if owner.startswith("user:") else 100
        db.execute("DELETE FROM messages WHERE owner=? AND id NOT IN (SELECT id FROM messages WHERE owner=? ORDER BY id DESC LIMIT ?)",
                   (owner, owner, limit))


@router.get("/auth/session")
def session_info(request: Request):
    principal(request)
    return JSONResponse({"signed_in": "user_id" in request.session,
                         "name": request.session.get("name", ""),
                         "google_enabled": enabled, "csrf": csrf(request)},
                        headers={"Cache-Control": "no-store"})


@router.get("/auth/google")
async def google_login(request: Request):
    if not enabled:
        raise HTTPException(503, "Google sign-in is not configured.")
    return await oauth.google.authorize_redirect(
        request, redirect_uri, prompt="select_account", code_verifier=secrets.token_urlsafe(48)
    )


@router.get("/auth/google/callback")
async def google_callback(request: Request):
    if not enabled:
        raise HTTPException(503, "Google sign-in is not configured.")
    try:
        token = await oauth.google.authorize_access_token(request)
        # Authlib validates the OIDC ID token, issuer, audience and nonce.
        info = token.get("userinfo")
        if not info or not info.get("sub"):
            raise ValueError("Missing verified subject")
        uid = hashlib.sha256(("google:" + info["sub"]).encode()).hexdigest()
        name = str(info.get("name", "Google user"))[:100]
    except Exception:
        return RedirectResponse("/?auth=failed", status_code=303)
    request.session.clear()
    request.session.update({"user_id": uid, "name": name})
    csrf(request)
    return RedirectResponse("/?auth=success", status_code=303)


@router.post("/auth/logout")
def logout(request: Request):
    require_csrf(request)
    request.session.clear()
    principal(request)
    return {"ok": True}


@router.post("/auth/memory/clear")
def clear_memory(request: Request):
    require_csrf(request)
    owner = principal(request)
    with connect() as db:
        db.execute("DELETE FROM messages WHERE owner=?", (owner,))
    return {"ok": True}


def count(owner: str) -> int:
    with connect() as db:
        return db.execute("SELECT COUNT(*) FROM messages WHERE owner=?", (owner,)).fetchone()[0]
