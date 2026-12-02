# Quadro Quantum Cyprus — Anjay AI web runtime

This web application is a browser interface and API wrapper around the Python programs supplied for Anjay AI. It does not replace the local Anjay programs with a different scientific engine.

## Included original Anjay programs

- `sm1.py` through `sm20.py`: extracted from the user's saved SM rebuild package / original embedded project modules.
- `sm21_router.py`: the original SM21 module-selection router from the Anjay source.
- `sm19.py`: the user's SM19 Universal Scientific Renderer v3 source.
- `sm19_bigbang_blast.py`: the user's separate frame-by-frame SM19 hot-plasma expansion animation program.
- `science_engine.py`, `matrix.py`, `memory.py`, `memory_engine.py`: source modules embedded in the original Anjay project.
- `reference/anjay_original_source_redacted.py`: the redacted original Colab export for reference. It is deliberately not imported as a server entry point because it contains notebook shell commands and a terminal `while True` loop.

The web layer calls functions/classes in those programs. It does not execute the Colab notebook wholesale. The separate local neuron-model checkpoint/weights are not included in this repository package; the deployed general-chat path follows the original `ask_ai()` Gemini path, while the original provider fallback is used by code generation. The desktop terminal loop, shell/Colab commands, Stockfish session, and self-modifying local workflow are not exposed as public HTTP endpoints.

## Main website capabilities

- Anjay chat using the source project's Gemini 2.5 Flash route.
- Original Wolfram-first helper for supported short-answer calculations.
- Original code-generation provider order and model choices: Groq → OpenRouter → Gemini → Meta. This is used for the source project's coding route; ordinary general chat remains on Gemini as in `ask_ai()`.
- Original Pollinations media endpoint pattern used by the saved Anjay source for both image and video requests.
- The original BBC NewsAPI headline intent, enabled only when `NEWS_API_KEY` is configured.
- SM1–SM20 module files loaded by the original SM21 router, plus a web adapter for common operations and a direct allow-listed module operation API.
- SM19 Lab calling the actual SM19 renderer and `sm19_compute_physics()` equation engine, plus the user's separate Big Bang-style hot-plasma expansion animation source.
- Original permanent/conversation/minute memory engine, isolated per browser session.

## Updating the existing GitHub and Render deployment

1. Extract the supplied ZIP on your computer.
2. Open your existing GitHub repository and enter its `quadro_quantum_cyprus` folder.
3. Choose **Add file → Upload files**.
4. From the extracted `quadro_quantum_cyprus` folder, upload its contents (including `app`, `static`, and the `sm*.py` files) while preserving their folder structure. Do not create a second nested `quadro_quantum_cyprus/quadro_quantum_cyprus` folder.
5. Commit the upload to the `main` branch. Render should detect the commit and redeploy the existing service.

Keep the Render Web Service **Root Directory** set to `quadro_quantum_cyprus`.

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

Set these environment variables in Render **Environment** (values must be your own current credentials):

- `GEMINI_API_KEY`
- `GROQ_API_KEY`
- `OPENROUTER_API_KEY`
- `META_API_KEY`
- `WOLFRAM_APP_ID`
- `POLLINATIONS_API_KEY`
- `NEWS_API_KEY` (optional, for the original BBC headlines intent)

The saved Anjay source uses a single Pollinations key for its image/video generation function; this project does not invent a separate video provider that is not present in that source. If you have another separate video-generation program, it is not present in the source file used for this web build and has not been connected here. Do not put API values in this repository, a browser page, or a chat message.

## API routes

- `GET /api/health` — application and provider configuration status (never returns secrets).
- `GET /api/providers` — provider configured/not-configured flags.
- `GET /api/sm/status` — original SM21 load status.
- `GET /api/sm/catalog` — allow-listed operations exposed from the SM programs.
- `POST /api/sm/execute` — invoke an allow-listed SM class/method with JSON parameters.
- `GET /api/sm19/status` — SM19 backend and self-test report.
- `POST /api/sm19/compute` — calls `sm19_compute_physics()`.
- `POST /api/sm19/render` — calls the existing SM19 `execute_request()` renderer.
- `POST /api/chat` — Anjay chat / scientific routing.
- `POST /api/code` — original code-generation provider fallback order.
- `POST /api/media` — original Pollinations image/video route.
- `GET /api/news` — the original BBC NewsAPI headlines route.
- `GET /api/generated/{filename}` — serves generated media during the current instance lifetime.

## Resource and deployment limits

Render Free is CPU-only and has limited RAM, request duration and ephemeral disk. The website's SM19 cloud presets are intentionally reduced. The Big Bang-style animation uses the original user's own renderer at 640×360, 12 fps, 4 seconds and 2,500 tracers on the hosted CPU. The hosted instance cannot use the RTX 3050 in the user's own PC. For full-resolution, high-particle-count, GPU/CUDA and long video work, run these same source programs locally on the PC with their normal Python/CUDA environment.

Render Free local storage is ephemeral. The included memory engine uses per-browser-session directories to avoid mixing visitors' memories, but files can be lost when the instance restarts or redeploys. Do not store sensitive information there.

The site does not yet have individual user accounts or billing. The web API has basic per-client-IP request limits to reduce accidental provider-credit and CPU exhaustion (chat 40/min, code 8/hour, media 8/hour, SM19 renders 5/min, SM operations 40/min). These are a first guard, not a substitute for full authentication and per-user quotas before a wider public launch.

## Run locally on Windows

```powershell
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Add your own values to `.env`, then open `http://127.0.0.1:8000`.
