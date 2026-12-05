# CausalTwin — Starter Full-Stack Dashboard

Phase 1 foundation for **CausalTwin**, featuring a React (Vite) frontend, Django (ASGI) backend with JWT auth, a fast chunked/cached `data_pipeline/`, shared `pydantic-settings` configuration, and Pydantic Logfire observability.

> **Note:** The Chatbot and LSTM-RNN + SCM + Transformer models are intentionally stubbed behind `/api/chat/health/` and `/api/chat/query/` for Phase 2.

## Project Structure

```text
CausalTwin/
├── config/                  # Shared pydantic-settings & Logfire observability
│   ├── settings.py
│   └── logging.py
├── data_pipeline/           # Fast chunked/cached sample telemetry pipeline
│   ├── schemas.py
│   ├── ingest.py
│   ├── preprocess.py
│   ├── cache.py
│   └── runner.py
├── backend/                 # Django ASGI project
│   ├── manage.py
│   ├── config/              # Django settings, urls, asgi, wsgi
│   ├── accounts/            # Register, JWT login/refresh, /api/auth/me/
│   ├── dashboard/           # /api/dashboard/summary/, /metrics/, /pipeline/refresh/
│   └── chat/                # Stubbed /api/chat/health/ & /api/chat/query/
├── frontend/                # React + Vite dashboard UI
│   ├── package.json
│   ├── vite.config.js
│   └── src/
├── pyproject.toml
└── .env.example
```

## Local Run Commands

### 1. Backend (Django ASGI + uv)

```powershell
cd c:\Users\DELL\Desktop\projects\CausalTwin
copy .env.example .env

# Install Python dependencies into .venv
uv sync

# Run database migrations
uv run python backend/manage.py migrate

# Start Django ASGI server with Uvicorn
uv run uvicorn config.asgi:application --app-dir backend --reload --host 127.0.0.1 --port 8000
```

### 2. Run Backend Tests

```powershell
cd c:\Users\DELL\Desktop\projects\CausalTwin
uv run pytest
```

### 3. Frontend (React + Vite)

Requires Node.js 18+ and npm.

```powershell
cd c:\Users\DELL\Desktop\projects\CausalTwin\frontend
npm install
npm run dev
```

Open http://localhost:5173 in your browser.
