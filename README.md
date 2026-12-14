# FarmGenius 🌾

An AI-powered agricultural assistant platform that combines crop recommendations, plant disease detection, weather analytics, commodity price tracking, government scheme discovery, and an intelligent multilingual chatbot — all in one unified system.

## Technology Stack

| Layer | Technology |
|-------|-----------|
| **Frontend** | React 19, Vite 8, TypeScript 6, Tailwind CSS 3, Framer Motion, Recharts, Zustand, React Query |
| **Backend** | Python 3.13+, FastAPI 0.141+, SQLAlchemy 2.0, SQLite (local dev) / PostgreSQL (production) |
| **ML Inference** | ONNX Runtime, TensorFlow, scikit-learn, RandomForest, MobileNetV2 |
| **LLM Integration** | DeepSeek via OpenRouter API |
| **Database** | PostgreSQL 16 (Neon, production), SQLite (local dev) |
| **Deployment** | Vercel (frontend + backend serverless) |

## Key Features

- **Smart Chat** — NLP-powered chatbot with intent routing to specialized ML models (crop, weather, price, disease, FAQ) with DeepSeek fallback for complex queries
- **Crop Advisor** — ML-based crop recommendations from soil parameters (N, P, K, pH, EC, micronutrients) using RandomForest with GridSearchCV optimization
- **Disease Detection** — Image-based plant disease identification using ONNX-optimized MobileNetV2 (22 disease classes across Cashew, Cassava, Maize, Tomato) with detailed treatment recommendations
- **Weather Intelligence** — Current conditions, 7-day forecasts, and crop-specific weather advisories with live API support (WeatherAPI.com) and synthetic fallback
- **Market Prices** — Commodity price lookup, 30-day trends, and analytics with data.gov.in API integration and synthetic fallback for 20+ commodities
- **Government Schemes** — Discover and check eligibility for agricultural schemes and subsidies
- **Multilingual** — Full i18n support for English, Hindi, Kannada, Marathi, Tamil, Telugu, with chat answers translated through Google Translate (deep-translator) and a keyless MyMemory fallback; on a translation outage the English answer is returned unchanged
- **Voice Interaction** — Speech-to-text and text-to-speech using Google Speech Recognition and gTTS
- **RBAC User System** — Role-based access control (farmer, expert, admin), JWT authentication, per-user chat history, preferences, and activity statistics
- **Offline Resilience** — Graceful degradation with cached data when APIs are unavailable

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                          Vercel                                   │
│  ┌─────────────────────┐              ┌────────────────────────┐ │
│  │     Frontend        │              │      Backend           │ │
│  │   React 19 SPA      │──────────────│   FastAPI Serverless   │ │
│  │   (Vite CDN)        │  /api/*      │   (Python 3.13)       │ │
│  │                     │              │                        │ │
│  │  Pages:             │              │  Services:             │ │
│  │  • Dashboard        │              │  • Chatbot             │ │
│  │  • Chat             │              │  • Crop Model          │ │
│  │  • Scan             │              │  • Disease Model       │ │
│  │  • Market           │              │  • Weather Model       │ │
│  │  • Weather          │              │  • Price Model         │ │
│  │  • Crops            │              │  • Language / Voice    │ │
│  │  • Schemes          │              │  • DeepSeek LLM        │ │
│  │  • Profile          │              │  • Auth (JWT + RBAC)   │ │
│  └─────────────────────┘              └────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

- **Frontend** serves the React SPA; in development Vite runs on port 5173 and the API client hits `http://localhost:8000/api`
- **Backend** handles business logic, ML inference, database operations, and external API integrations. All routes are prefixed with `/api`
- **Database** stores user profiles, chat history, and query logs (PostgreSQL in production, SQLite locally at `data/farmgenius.db`)
- **ML Models** are stored as ONNX (~30 MB) and pickle files under `models/`

## Running Locally

### Prerequisites

- [Python](https://www.python.org/downloads/) 3.10+ (tested with 3.13)
- [Node.js](https://nodejs.org/) 18+ (tested with 20+)
- [Git](https://git-scm.com/downloads/)

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/dipeshkumar123/FarmGenius.git
cd FarmGenius

# 2. Set up the Python virtual environment
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows CMD:
# .venv\Scripts\activate.bat
# macOS/Linux:
# source .venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. The .env file is already configured for local development.
#    The app auto-falls back to SQLite — no PostgreSQL needed.
#    Optional: edit .env to add your own API keys for live data.

# 5. Start the backend (keep this terminal open)
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
# Backend runs at http://localhost:8000
# API docs at http://localhost:8000/docs

# 6. Open a NEW terminal, then start the frontend
cd frontend
npm install
npm run dev
# Frontend runs at http://localhost:5173
```

> **Note:** On first startup the backend creates `data/farmgenius.db` (SQLite) automatically.
> No database server installation is required for local development.

### Windows PowerShell — One Command

```powershell
.\run_all.ps1
```

> `run_all.ps1` starts the canonical backend (`src.app`) and the Vite dev server.

### Access the Application

| Service | URL | Notes |
|---------|-----|-------|
| Frontend (React SPA) | http://localhost:5173 | Main app UI |
| Backend API | http://localhost:8000 | FastAPI app from `src/app.py` (JSON only; no SPA serving) |
| Swagger API Docs | http://localhost:8000/docs | Interactive API explorer |
| ReDoc API Docs | http://localhost:8000/redoc | API documentation |

### Quick Demo

No registration needed — click **"Try Demo"** on the login page to explore the app with a pre-configured demo farmer account.

### Environment Variables

A `.env` file is included in the repo with working defaults for local development.
Copy `.env.example` to `.env` if you need a fresh start.

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `DATABASE_URL` | No | (SQLite) | PostgreSQL connection string. Omit to use local SQLite. |
| `DEEPSEEK_API_KEY` | No | (synthetic) | OpenRouter API key for DeepSeek LLM fallback |
| `USE_LIVE_WEATHER_DATA` | No | `False` | Set to `True` for live weather from Open-Meteo (no API key needed) |
| `PRICE_API_KEY` | No | (reference) | Free data.gov.in API key for live Agmarknet mandi prices |
| `USE_LIVE_PRICE_DATA` | No | `True` | Live quotes when a key is set; clearly-labelled reference estimates otherwise |
| `JWT_SECRET_KEY` | No | (dev fallback) | Secret for signing JWT tokens. Set in production. |
| `API_HOST` | No | `0.0.0.0` | Backend bind host |
| `API_PORT` | No | `8000` | Backend port |
| `DEBUG` | No | `False` | Set to `True` for uvicorn hot-reload |

> All optional services have synthetic fallback data generators — the app works fully offline.

### Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'sqlalchemy'` | Run `pip install -r requirements.txt` (all deps are included now) |
| `ModuleNotFoundError: No module named 'nltk'` | Run `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'langdetect'` | Run `pip install -r requirements.txt` |
| `ImportError: cannot import name 'validate_core_schema'` | Run `pip install --upgrade pydantic pydantic-core` |
| `TypeError: Router.__init__() got unexpected keyword argument 'on_startup'` | Run `pip install --upgrade fastapi` (needs >=0.115.5 for Starlette 1.x) |
| Frontend shows "Could not connect to backend" | Ensure the backend is running on port 8000. The API client expects `http://localhost:8000/api` |
| `npm run dev` fails | Run `cd frontend && npm install` first |
| Port 8000 already in use | Kill the existing process: `taskkill /F /PID <pid>` (Windows) or `kill <pid>` (macOS/Linux) |
| `http://localhost:8000/` returns 404 | The API only serves `/api/*` plus `/health`; the UI lives at `http://localhost:5173/`. Start the API with `python -m uvicorn src.app:app --reload --port 8000`. |

## Project Structure

```
FarmGenius/
├── src/                        # Main backend (FastAPI)
│   ├── app.py                  # FastAPI app + startup (uvicorn entry)
│   ├── routes.py               # All API route definitions
│   ├── services/               # ML model services
│   │   ├── chatbot.py          # Main chatbot orchestrator
│   │   ├── crop_model.py       # Crop recommendation (RandomForest)
│   │   ├── disease_model.py    # Disease detection (ONNX/TF)
│   │   ├── weather_model.py    # Weather data & forecasts
│   │   ├── price_model.py      # Commodity prices & trends
│   │   ├── faq_model.py        # FAQ semantic search
│   │   ├── language_model.py   # Translation & detection
│   │   ├── voice_model.py      # Speech-to-text & TTS
│   │   └── deepseek_model.py   # DeepSeek LLM integration
│   ├── db/                     # Database layer
│   │   ├── connection.py       # SQLAlchemy engine & session
│   │   ├── models.py           # ORM models (User, ChatHistory, QueryLog)
│   │   └── crud.py             # CRUD operations
│   └── utils/                  # Utilities
├── frontend/                   # React SPA
│   ├── src/
│   │   ├── api/                # API client (axios)
│   │   ├── components/         # Reusable UI components
│   │   │   ├── layout/         # App shell, navigation
│   │   │   └── ui/             # Cards, banners, loaders
│   │   ├── pages/              # Route pages (10 pages)
│   │   ├── store/              # Zustand state management
│   │   ├── locales/            # i18n translations (6 languages)
│   │   └── utils/              # Localization helpers
│   ├── package.json
│   └── index.html
├── legacy/                     # Archived pre-rewrite code (git-ignored, not executed)
├── models/                     # Trained ML model files
│   ├── crop_recommendation_model.pkl
│   ├── disease_model.onnx
│   ├── disease_class_map.json
│   └── faq_embeddings.pkl
├── data/                       # Runtime data (auto-created)
│   ├── farmgenius.db           # SQLite database
│   ├── disease_database.json   # Disease info database
│   └── languages/              # Translation caches
├── tests/                      # Playwright e2e tests
│   ├── playwright.config.ts
│   └── e2e/app.spec.ts
├── scripts/                    # Training & utility scripts
├── alembic/                    # Database migrations
├── requirements.txt            # Python dependencies
├── .env                        # Environment variables (pre-configured)
├── .env.example                # Environment variable template
├── migrate_db.py               # DB schema migration script
└── run_all.ps1                 # PowerShell launcher (legacy)
```

## API Overview

All API endpoints are prefixed with `/api`. Full interactive docs at `/docs` (Swagger).

### Authentication

Production sign-in uses **Supabase Auth** (email + password, email verification, password reset emails, session refresh). The SPA sends the Supabase access token as a Bearer token; the API verifies it against the project JWKS and links it to a profile row (`users.supabase_user_id`). Set `SUPABASE_URL` on the API and `VITE_SUPABASE_URL` / `VITE_SUPABASE_ANON_KEY` on the SPA to enable it. Local JWT auth stays available for development, offline use and the demo account when `SUPABASE_URL` is empty.

**Email confirmation is off in the current project.** Supabase's built-in mailer sends only 2 emails per hour and only to the project team's addresses. While confirmation is on, real users cannot finish signing up. Before launch, add custom SMTP in Supabase (Authentication -> Emails -> SMTP Settings), then turn email confirmation back on (Authentication -> Sign In / Providers -> Confirm email). Password reset links also use this mailer, so custom SMTP is needed for reliable resets. See [docs/EMAIL_SETUP.md](docs/EMAIL_SETUP.md) for the provider comparison and the full switch-on checklist.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/auth/register` | POST | Register a new farmer account |
| `/api/auth/login` | POST | Login with email & password |
| `/api/auth/send-otp` | POST | Send OTP to phone number |
| `/api/auth/verify-otp` | POST | Verify phone OTP (demo: 123456) |
| `/api/auth/me` | GET | Get current user profile (JWT required) |
| `/api/auth/profile` | PUT | Update user profile (JWT required) |
| `/api/auth/logout` | POST | End all sessions for the account |
| `/api/auth/change-password` | POST | Change password and return a fresh token |
| `/api/auth/password-reset/request` | POST | Send a reset code to the account phone |
| `/api/auth/password-reset/confirm` | POST | Set a new password with the reset code |
| `/api/auth/me` | DELETE | Delete the account and its data (password required) |
| `/api/my/history` | GET | Get authenticated user's chat history |
| `/api/my/history` | DELETE | Clear authenticated user's chat history |
| `/api/my/stats` | GET | Get authenticated user's activity statistics |

### Admin

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/admin/users` | GET | List users; filter with `q`, `role`, `is_active` (admin only) |
| `/api/admin/users/{id}/role` | PUT | Update user role (admin only) |
| `/api/admin/users/{id}/status` | PUT | Activate or deactivate an account (admin only) |
| `/api/admin/users/{id}` | DELETE | Deactivate user (admin only) |

### Chat

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/query` | POST | Process a natural language query |

### Crops

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/crops/recommend` | POST | Get crop recommendations from soil parameters |

### Weather

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/weather/current` | POST | Get current weather for a location |
| `/api/weather/forecast` | POST | Get weather forecast (1-7 days) |
| `/api/weather/crop-advice` | POST | Get crop-specific weather advice |

### Prices

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/prices/get` | POST | Get commodity price with optional trends |
| `/api/prices/commodities` | GET | List all available commodities |
| `/api/prices/trends` | POST | Get price trends with analysis |

### Diseases

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/diseases/identify-image` | POST | Identify plant disease from uploaded image |

### Language

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/languages` | GET | List supported languages |
| `/api/languages/detect` | POST | Detect language of input text |
| `/api/translate` | POST | Translate text between languages |

### Users

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/history` | POST | Get conversation history for a user |
| `/api/users/{id}/preferences` | GET/PUT | Get/update user preferences |
| `/api/users/{id}/statistics` | GET | Get user usage statistics |
| `/api/users/{id}/price-alerts` | POST | Add a price alert |
| `/api/users/{id}/weather-alerts` | POST | Add a weather alert |

### System

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check endpoint |

## RBAC Roles

| Role | Level | Description |
|------|-------|-------------|
| `farmer` | 0 | Default. Full access to farming features. |
| `expert` | 1 | Agricultural expert. Can provide advice, manage schemes. |
| `admin` | 2 | System administrator. Full access + user management. |

## Deployment

### Vercel (Recommended)

The project is configured for automatic deployment to Vercel:

1. Push the repository to GitHub
2. In Vercel Dashboard, click **"Add New Project"**
3. Import your GitHub repository
4. Add environment variables in the Vercel dashboard:
   - `DATABASE_URL` — Your Neon PostgreSQL connection string
   - `DEEPSEEK_API_KEY` — OpenRouter API key (optional)
   - `PRICE_API_KEY` — data.gov.in key (optional)
5. Deploy

### Docker

No Dockerfile ships with the canonical backend. Run it with `uvicorn src.app:app` or use the `vercel.json` deployment configuration.

## License

MIT
