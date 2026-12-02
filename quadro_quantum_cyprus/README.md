# Quadro Quantum Cyprus — Anjay AI web app

This is a web-app starter built around the uploaded Anjay AI source.

## What is included
- Black-and-white responsive dashboard and navigation.
- Chat API using the Gemini 2.5 Flash model from the source project.
- Image/video generation endpoint using the Pollinations API pattern from the source.
- Scientific-first routing: requests matching the source's scientific keywords are sent to an optional SM router. If the SM router is not installed, the app explicitly reports that instead of silently answering with Gemini.
- A redacted reference copy of the uploaded source at `reference/anjay_original_source_redacted.py`.

## Important: original source compatibility
The uploaded file is a large Google Colab notebook export, not a web-server module. It contains notebook shell commands (`!pip`, `apt-get`), Colab-only APIs, an interactive `while True` terminal loop, multiple standalone demos, and code that creates/loads separate SM files. Importing it directly into a web server would execute notebook setup and terminal code and is not a safe web integration strategy.

This project therefore preserves the supplied source as a redacted reference and provides web routes around the functions that can be safely adapted. The SM21/SM19 modules must be ported as importable modules and tested separately before scientific execution is enabled in the hosted web process. Do not run the entire notebook export as a server module.

## Run locally (Windows)
1. Install Python 3.11 or newer.
2. Extract this ZIP.
3. Open a terminal in the extracted `quadro_quantum_cyprus` folder.
4. Create and activate a virtual environment:
   - `py -m venv .venv`
   - `.venv\\Scripts\\activate`
5. Install dependencies:
   - `pip install -r requirements.txt`
6. Copy `.env.example` to `.env` and add NEW keys:
   - `GEMINI_API_KEY=...`
   - `POLLINATIONS_API_KEY=...`
7. Start:
   - `uvicorn app.main:app --reload`
8. Open `http://127.0.0.1:8000`

## API routes
- `GET /api/health`
- `POST /api/chat` with `{"message":"Hello"}`
- `POST /api/media` with `{"prompt":"..." ,"media_type":"image"}` or `"video"`

## Before public launch
- Rotate every credential that appeared in the uploaded source. The bundled reference copy redacts embedded key values.
- Add authentication, per-user quotas, rate limiting, abuse controls, persistent database storage and billing before accepting public sign-ups.
- Set real pricing only after deciding actual plans and usage limits.
- Add the ported SM modules and run their tests before advertising SM features as live.
- Configure HTTPS and production secrets in your hosting provider, not in source code.
