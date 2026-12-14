# FarmGenius Remediation Spec (v3.0 — "production-ready")

This document is the **single source of truth** for the remediation. Backend, frontend, ML, DevOps and QA
must implement exactly this contract. If a change outside your ownership scope is needed, message the Lead —
do not edit another owner's files.

## 1. Goal & definition of done

One deployable product:

- **Backend:** `src/` only. FastAPI, API-only (no SPA serving). One clean REST API under `/api`.
- **Frontend:** `frontend/` only (React 19 + Vite + TS). Talks to the backend via `VITE_API_URL`.
- **Legacy** `backend/` + `public/` are removed from the repo at the end by the Lead (archived in `legacy/`).
- No fabricated data anywhere: no random prices presented as live, no invented pesticide dosages, no fake
  disease diagnoses. Unavailable data is reported honestly (`available:false` / `estimated:true` / abstain).
- All Critical/High security findings from `PROJECT_ANALYSIS.md` §6 and §11 fixed in code.
- Reproducible deploy: `Dockerfile`, `docker-compose.yml` (API + Postgres), `render.yaml`, root CI.
- `pytest` suite green, `tsc --noEmit` + `vite build` green, contract test between frontend endpoint list and
  backend OpenAPI green.
- README rewritten to match reality.

### Explicit non-goals (cannot be done in this session)

- Retraining the disease model to 90 %+ (needs GPU/TensorFlow + hours). Instead: fix preprocessing, fix
  class-map/DB mismatch, add abstention, expose measured metrics honestly in API + UI.
- Rotating the leaked third-party credentials (operator action in provider dashboards — documented in
  `SECURITY.md`). Code-side: stop tracking secret files, add `.gitignore` rules, add secret scanning to CI.
- Provisioning external services (Postgres, SMS provider, LLM keys). All must be optional/environment-driven.

## 2. Canonical topology

```
frontend/ (static SPA, Vercel)  --HTTPS-->  src/ FastAPI (Docker/Render/Fly)  -->  Postgres (prod) / SQLite (dev)
                                                |
                                                +--> models/ (ONNX disease, crop RF+scaler)
                                                +--> data/ (schemes.json, reference_prices.json, disease_database.json)
```

- Frontend build reads `VITE_API_URL` (e.g. `https://api.example.com/api`). Dev default:
  `http://127.0.0.1:8000/api`. There is no `/api` same-origin assumption.
- Backend never serves HTML/JS. CORS allow-list comes from `CORS_ORIGINS`.
- Prod uses Postgres via `DATABASE_URL`; dev/tests use SQLite automatically.

## 3. API contract (v1)

- Base URL: `{host}/api`. JSON everywhere except the disease upload (multipart).
- Auth: `Authorization: Bearer <jwt>` (HS256). Token claims: `sub` (user_id), `role`, `iat`, `exp`, `iss=farmgenius`,
  `aud=farmgenius-web`. Expiry 24 h.
- User object shape (never includes `password_hash`):
```json
{"user_id":"uuid","email":"a@b.c","display_name":"Asha","role":"farmer","is_active":true,
 "phone":"9876543210","district":"Pune","state":"Maharashtra","farm_size_acres":2.5,
 "soil_type":"loam","primary_crops":["Tomato"],"farm_coordinates":null,"language":"en",
 "preferences":{},"created_at":"2026-10-30T12:00:00Z","last_active":"2026-10-30T12:00:00Z"}
```
- Errors (all non-2xx), including validation errors:
```json
{"error":{"code":"validation_error","message":"Human readable message","request_id":"..."}}
```
  Response header `X-Request-ID` always present. Codes: `validation_error`, `unauthorized`, `forbidden`,
  `not_found`, `conflict`, `rate_limited`, `unsupported_media_type`, `payload_too_large`,
  `insufficient_data`, `internal_error`.

| # | Method & path | Auth | Request | Success response |
|---|---|---|---|---|
| 1 | `GET /health` | — | — | `{"status":"ok"|"degraded","version":"3.0.0","checks":{"db":"ok","models":{"crop":"ok","disease":"ok","faq":"ok"}}}` (503 if a required check fails) |
| 2 | `POST /auth/register` | — | `{email, password, display_name?, phone?, district?, state?, farm_size_acres?, soil_type?, primary_crops?, language?}` | `201 {token, user}`; `409 conflict` duplicate email; `422` password < 8 chars or no letter+digit |
| 3 | `POST /auth/login` | — | `{email, password}` | `{token, user}`; `401 unauthorized` |
| 4 | `POST /auth/send-otp` | — | `{phone}` | `{message:"If this number is registered, an OTP has been sent."}` (never returns the OTP; 60 s resend cooldown; rate-limited) |
| 5 | `POST /auth/verify-otp` | — | `{phone, otp}` | `{token, user}`; `401` if no OTP sent / expired / used / wrong; max 5 attempts then invalidate; OTP TTL 5 min |
| 6 | `POST /auth/demo` | — | — | `{token, user}` for the demo farmer; only when `ALLOW_DEMO=true`, else `404` |
| 7 | `GET /auth/me` | user | — | `user` |
| 8 | `PUT /auth/profile` | user | subset of user fields | `user` |
| 9 | `GET /my/history?limit=50&offset=0` | user | query params bounded 1..100 | `{entries:[{id,query,response,intent,confidence,source,timestamp}], total}` |
| 10 | `DELETE /my/history` | user | — | `{deleted:n}` |
| 11 | `GET /my/stats` | user | — | `{total_queries, queries_by_intent:{}, last_active, created_at}` |
| 12 | `GET /my/preferences` | user | — | `{preferences:{}…}` |
| 13 | `PUT /my/preferences` | user | `{language?, region?, crops?, notifications_enabled?}` | `{preferences}` |
| 14 | `GET /my/alerts` | user | — | `{price_alerts:[…], weather_alerts:[…]}` |
| 15 | `POST /my/alerts/price` | user | `{commodity, target_price, is_above?}` | `201 {alert}` |
| 16 | `POST /my/alerts/weather` | user | `{location, conditions}` | `201 {alert}` |
| 17 | `DELETE /my/alerts/{alert_id}` | user | — | `{deleted:true}` |
| 18 | `POST /chat` | optional | `{query (1..2000 chars), language?}` | `{response, intent, confidence, source, response_id, model?, created_at}`; persisted to history when authenticated |
| 19 | `POST /crops/recommend` | — | `{N,P,K,ph,EC?,S?,Cu?,Fe?,Mn?,Zn?,B?}` all numbers (floats allowed; 0..2000 for N/P/K, 0..14 ph, etc.) | `{recommendations:[{rank,crop,confidence}], soil_params:{…}, model:{name,version,accuracy,notes}}`; `422` on missing/invalid |
| 20 | `POST /diseases/detect` | — | multipart `file` (jpg/jpeg/png/webp, ≤ 5 MB) | `{detected, is_healthy, disease_name, crop, confidence, severity:"none"|"low"|"medium"|"high", treatment:{organic,chemical,dosage}, top_predictions:[{disease_name,crop,confidence}], model:{name,version,accuracy,disclaimer}, message?}`; `413` too large; `415` bad type; abstain (low confidence) returns `200 {detected:false, message:"…low confidence…"}` |
| 21 | `GET /weather?district=&state=&days=5` | — | query params, days 1..7 | `{location:{district,state}, current:{temp_c,humidity,condition,wind_kmh,precipitation_mm}, forecast:[{date,max_temp,min_temp,rainfall_mm,wind_kmh}], advisories:[str], source:"live"|"synthetic", updated_at}` |
| 22 | `GET /prices?commodity=&district=&state=` | — | query params | `{commodity,district,state,modal_price,min_price,max_price,unit:"INR/quintal",date,available,estimated,source:"live"|"reference"}`; when unknown commodity → `404 not_found`; reference estimates must set `estimated:true` |
| 23 | `GET /prices/commodities` | — | — | `{commodities:[{id,name,unit}]}` |
| 24 | `GET /prices/trends?commodity=&district=&state=&days=30` | — | days 7..90 | `{commodity, points:[{date,modal_price}], summary:{min,max,avg,change_pct}, source}` |
| 25 | `GET /schemes?crop=&state=` | — | filters optional | `{schemes:[{scheme_name,category,amount,eligibility,description,link,state}]}` |
| 26 | `GET /languages` | — | — | `{languages:{en:"English",hi:"हिन्दी",…}}` |
| 27 | `POST /languages/detect` | — | `{text}` | `{language, confidence}` |
| 28 | `POST /translate` | — | `{text,target_lang,source_lang?}` | `{translated_text,source_lang,target_lang}` |
| 29 | `GET /admin/users?limit=50&offset=0` | admin | — | `{users:[user], total, limit, offset}` |
| 30 | `PUT /admin/users/{user_id}/role` | admin | `{role:"farmer"|"expert"|"admin"}` | `{user}`; `404` unknown |
| 31 | `DELETE /admin/users/{user_id}` | admin | — | `{user}` (deactivated); `400` cannot deactivate self |

Rules: all list endpoints bounded; all timestamps ISO-8601 UTC with `Z`; unknown routes → 404 envelope; method
not allowed → 405 envelope. `/docs`, `/redoc`, `/openapi.json` enabled only when `ENV != production`.

**Removed endpoints** (and their compat aliases): `POST /api/query`, `POST /api/history`,
`GET /api/users/{id}/history|preferences|statistics`, `POST /api/users/{id}/price-alerts|weather-alerts`,
`POST /api/crop/recommend`, `GET /api/weather`, `GET /api/prices` (legacy shapes), `POST /api/chat` legacy
shape is replaced by #18, `POST /api/disease/detect` replaced by #20. Any code still calling them must be updated.

## 4. Data model (SQLAlchemy)

- `users` — as today, plus unique constraints on `email` and `phone` (nullable), `token_version` not required.
- `chat_history` — as today (`user_id` FK, query, response, intent, confidence, source, timestamp).
- `query_log` — keep.
- `otp_codes` — NEW: `id`, `phone`, `code_hash`, `expires_at`, `attempts`, `consumed_at`, `created_at`.
- `alerts` — NEW: `id`, `user_id` FK, `kind` ("price"|"weather"), `payload` JSON, `created_at`.
- `user_model.py` / `data/users.db` legacy store is deleted; all user data through SQLAlchemy only.
- Alembic: baseline revision `0001_initial` creating all tables; `alembic upgrade head` is idempotent and runs in
  the container entrypoint; `init_db()` remains for tests/dev only.
- SQLite pragmas: `foreign_keys=ON`, `busy_timeout=5000`; Postgres uses pool sizing from env.

## 5. Configuration (environment)

| Var | Default | Notes |
|---|---|---|
| `ENV` | `development` | `production` enables strict validation, disables docs/demo |
| `DEBUG` | `false` | uvicorn reload only |
| `DATABASE_URL` | SQLite `data/farmgenius.db` | `postgresql+psycopg://…` in prod |
| `JWT_SECRET_KEY` | dev random | **Required ≥ 32 chars when ENV=production** (startup fails otherwise) |
| `JWT_EXPIRE_MINUTES` | 1440 | |
| `CORS_ORIGINS` | `http://localhost:5173` | comma-separated exact allow-list; no regex |
| `ALLOW_DEMO` | true in dev, false in prod | enables `/auth/demo` |
| `LLM_ENABLED` | false when no `DEEPSEEK_API_KEY` | when false, chat uses FAQ/static replies only, no network |
| `TRANSLATE_ENABLED` | false when no network config | translation via deep-translator when true |
| `USE_LIVE_WEATHER_DATA` | false | live Open-Meteo weather (keyless) when true; synthetic labelled fallback otherwise |
| `USE_LIVE_PRICE_DATA` / `PRICE_API_KEY` | false/— | live data.gov.in when both set |
| `OTP_DEBUG_LOG` | false | log OTP code server-side only (never in response) |
| `RATE_LIMIT_ENABLED` | true | in-memory limiter (documented single-instance) |
| `LOG_LEVEL` | INFO | |

Startup validation (fail fast in production): JWT secret, CORS non-empty, DATABASE_URL not SQLite, ALLOW_DEMO
false. Log one line per check.

## 6. Service interfaces (Python — backend boundary)

`src/routes.py` (owner: backend-api) only validates/serializes and calls these exact methods. Backend-ml owns
the implementations and must keep these signatures/return shapes.

```python
# src/services/chatbot.py
class FarmChatbot:
    def process_query(self, query: str, user_id: str | None = None,
                      language: str = "en") -> dict:
        """-> {"response": str, "intent": str, "confidence": float,
                "source": "faq|ml|llm|static", "model": str | None}"""
    def feature_health(self) -> dict:  # {"faq":bool,"crop":bool,"disease":bool,"llm":bool}

# src/services/crop_model.py
class CropRecommendationModel:
    def predict(self, soil: dict) -> dict:
        """-> {"status":"ok"|"error", "recommendations":[{"rank":int,"crop":str,"confidence":float}],
                "model": {"name":str,"version":str,"accuracy":float,"notes":str},
                "message": str | None}"""
    @staticmethod
    def feature_schema() -> dict  # name -> (min,max,required)

# src/services/disease_model.py
class DiseaseModel:
    def predict_image(self, image_bytes: bytes) -> dict:
        """-> {"status":"ok"|"abstained"|"error", "detected":bool, "is_healthy":bool,
                "disease_name":str|None, "crop":str|None, "confidence":float,
                "severity":"none"|"low"|"medium"|"high",
                "treatment":{"organic":str|None,"chemical":str|None,"dosage":str|None},
                "top_predictions":[{"disease_name":str,"crop":str,"confidence":float}],
                "model":{"name":str,"version":str,"accuracy":float,"disclaimer":str},
                "message":str|None}"""
    def health(self) -> bool

# src/services/price_model.py
class CommodityPriceModel:
    def get_price(self, commodity: str, district: str | None = None,
                  state: str | None = None) -> dict:
        """-> {"available":bool,"estimated":bool,"modal_price":float|None,
                "min_price":float|None,"max_price":float|None,"unit":"INR/quintal",
                "date":str,"source":"live"|"reference","message":str|None}"""
    def commodities(self) -> list[dict]                 # [{"id","name","unit"}]
    def trends(self, commodity, district=None, state=None, days=30) -> dict
        # {"commodity","points":[{"date","modal_price"}],"summary":{"min","max","avg","change_pct"},"source"}
    def health(self) -> bool

# src/services/weather_model.py
class WeatherModel:
    def get_weather(self, district: str, state: str, days: int = 5) -> dict
    def health(self) -> bool

# src/services/language_model.py
class LanguageModel:
    def detect(self, text: str) -> dict            # {"language","confidence"}
    def translate(self, text, target_lang, source_lang=None) -> dict
```

**Forbidden in services:** `random` for user-visible values; writing to `dataset/`/`models/` at request time;
network calls without a timeout (use 5–10 s and degrade honestly); returning "success" when a fallback was used
without labelling it (`estimated`/`source`/`message`).

## 7. ML behaviour requirements (backend-ml)

1. **Disease preprocessing**: match training — MobileNetV2 `preprocess_input` (`x/127.5 - 1`), 224×224 RGB.
   Add a unit test that pins it. Store model metadata in `models/model_metadata.json`
   (`name, version, input_size, preprocess, accuracy_top1, accuracy_top3, macro_accuracy, evaluated_on, date`).
2. **Class map / DB alignment**: every class in `models/disease_class_map.json` must have an entry in
   `data/disease_database.json` under the exact same key. Add a startup/test assertion; fix the two misspelled
   keys, and normalise slugs in one place (`src/services/disease_classes.py` if useful).
3. **Abstention**: if top-1 softmax < `DISEASE_MIN_CONFIDENCE` (default 0.55) or entropy is high → return
   `status:"abstained", detected:false`, do not show a diagnosis, and advise consulting an expert.
4. **Honest bounds**: never label a "healthy" class with severity above `none`; severity is a confidence bucket,
   and the response must include `model.accuracy` + `disclaimer` ("Experimental model, ~51 % top-1 accuracy on
   the bundled validation set; do not use as the sole basis for treatment").
5. **Crop model**: save a single artifact `models/crop_recommendation_model.pkl` containing
   `{"model","scaler","feature_names","classes","metrics","version","trained_at"}`; train on **raw**
   `dataset/processed/processed_crop_data.csv` (960 rows) with `StandardScaler`; validate on a stratified 20 %
   holdout (target ≥ 85 % top-1). Inference: validate input → `scaler.transform(raw)` **once** → `predict_proba`.
   Add `scripts/train_crop_model.py --eval` that reproduces the artifact and prints metrics. Write measured
   accuracy into `models/model_metadata.json`.
6. **No online retraining**: delete the `_retrain_local_model` call from the request path (`deepseek_model.py`);
   move it to an explicit offline script (`scripts/update_faq_from_feedback.py`) that is never imported by the app.
   Remove the NLTK/lemmatizer dependency from FAQ preprocessing (plain regex tokenisation) so a clean install
   works without NLTK corpora.
7. **Intent router**: must support `faq` intent; FAQ is tried before LLM for knowledge questions; 31/102
   formerly hijacked curated FAQs should route to `faq` or their correct domain. Add a small regression test
   (`tests/backend/test_intent.py`) with a curated question set. Pure Hindi input: detect language; when
   `TRANSLATE_ENABLED`, translate→en for retrieval/LLM and translate the answer back; without it, return a clear
   English answer plus a `language` note (no silent 0.0 similarity).
8. **Prices**: never random. Live API when configured; otherwise deterministic reference estimate from
   `data/reference_prices.json` (`{commodity: {"modal":n,"min":n,"max":n,"unit":"INR/quintal","as_of":"YYYY-MM-DD"}}`)
   with `source:"reference", estimated:true`. Unknown commodity → `available:false` (route returns 404). Trends
   use the same reference series with a deterministic seasonal factor, labelled `estimated`.
9. **Weather synthetic**: deterministic per (district, state, date) with realistic seasonal ranges (no 30 °C
   Delhi January); mark `source:"synthetic"` and advisories as general guidance.
10. **Chat fallbacks**: no fabricated prices/dosages. If all providers fail: `source:"static"`, a short message
    plus 3 suggested questions; never invent chemical application rates.

## 8. Frontend requirements (frontend-app)

1. `src/api/endpoints.ts` — single exported `ENDPOINTS` object with **exact** paths from §3 (used by all pages;
   QA parses this file for the contract test).
2. `src/api/client.ts` — base URL `import.meta.env.VITE_API_URL` (trim trailing `/`), dev fallback
   `http://127.0.0.1:8000/api`; throws a clear build/runtime error if unset in production; parses error envelope;
   `401` → clear token + emit `fg:unauthorized`; request timeout 30 s (120 s for uploads).
3. Auth: token in `localStorage` key `fg_token`; on app boot call `GET /auth/me` when a token exists; store
   `{user, token, status:'idle'|'loading'|'authenticated'|'anonymous'}`; protected routes redirect to `/login`
   with `next`; logout clears; language persisted in the store and applied to i18n.
4. Remove **all fabricated** user-visible content: chat fallback answers with prices/dosages, fake scan
   diagnosis, dashboard/market hard-coded numbers, invented farmers/testimonials, fake progress timers.
   Replace with real API data, empty states, or clearly labelled "reference/estimated/synthetic" badges.
5. Page contract updates: Crops (render `recommendations[{rank,crop,confidence}]` + model accuracy note; no
   `name` access), Scan (handle `detected:false` abstain + 413/415 errors; no fake result), Chat (persist via
   `/my/history` when signed in; remove fake timers/mock fallback), Weather/Market/Dashboard (new shapes; show
   `source` badge + stale banner when cached), Schemes (render `category`/`amount`), Profile (persist fields +
   preferences; remove dead toggles or persist them), Login (register/login/OTP/demo against new contract).
6. Build: add `vite.config.ts` (React plugin, `manualChunks` for vendor/charts/i18n, target `es2020`); route-level
   `React.lazy` + `Suspense`; remove unused deps (`puppeteer`, `date-fns`, `zod`, `react-hook-form`,
   `@hookform/resolvers`, `posthog-js` unless env-gated, `@axe-core/playwright` if unused) and run
   `npm install` to refresh `package-lock.json`; enable TS `strict` if feasible (if not, leave a documented
   follow-up — do not break the build).
7. A11y baseline: labels (`htmlFor`/`aria-label`) on all inputs/icon buttons, `aria-live` for chat + async
   results, keyboard-operable dropdowns, `prefers-reduced-motion` respected, skip-link, `lang` attribute updated
   on language change, no dead buttons (`href="#"` → real route or remove).
8. `frontend/index.html`: real title/description/theme-color; `frontend/.env.example` with `VITE_API_URL`.

## 9. i18n requirements (frontend-i18n)

- All 6 locales (`en,hi,kn,mr,ta,te`) have **identical key sets**; no raw key may render.
- Fix the 42 existing missing keys (`crops_page.*`, `dashboard_activities.*`) in all 5 non-English locales and
  the rehydration bug (`i18n.ts` initialises to `en`; must read persisted language before first render).
- Landing page must use `t()` for its visible copy (add keys in `en` + translate).
- Lazy-load locale JSON per language (`i18next` dynamic import) to cut the main bundle.
- After frontend-app completes, translate any new `en` keys it added; `en.json` is the source of truth. A QA
  test asserts key parity across all 6 files and fails on missing/extra keys.

## 10. DevOps requirements (devops)

- `Dockerfile` (repo root): python:3.13-slim, non-root user, install `requirements-deploy.txt`, copy `src/`,
  `models/`, `data/` (only JSON), `alembic/` + `alembic.ini`; `HEALTHCHECK`; `CMD` runs `alembic upgrade head &&
  uvicorn src.app:app --host 0.0.0.0 --port $PORT`; no `.env` copied (`.dockerignore` excludes `.env*`, `.venv*`,
  `dataset/`, `tests/`, `frontend/node_modules`, `legacy/`).
- `docker-compose.yml`: `api` + `postgres:16` with healthchecks, volumes, `DATABASE_URL` wired; dev-friendly.
- `render.yaml` at repo root (API docker service + managed Postgres), no secrets inline.
- `vercel.json` at repo root = **frontend only**: install/build commands for `frontend/`, `outputDirectory:
  frontend/dist`, SPA rewrite `/(.*) → /index.html`; no Python build; document that `VITE_API_URL` is a Vercel
  env var. Remove the legacy backend build.
- `.github/workflows/ci.yml` at repo root: jobs `backend` (ruff + pytest), `frontend` (npm ci, tsc, build),
  `security` (gitleaks + pip-audit, non-blocking if services unavailable — must be valid YAML); cache pip/npm.
- `.github/workflows/deploy.yml` optional: build Docker image on main (no push without secrets).
- `requirements.txt` (runtime, bounded versions matching the local venv), `requirements-dev.txt` (pytest, httpx,
  ruff), `requirements-deploy.txt` (runtime + gunicorn/uvicorn workers + `psycopg[binary]`); remove unused
  `aiohttp`/`tenacity` if the code no longer imports them (coordinate with backend).
- `.gitignore`: `.env*` (keep `.env.example`), `data/*.db*`, `data/history/`, `.analysis/`, `.venv*`,
  `frontend/node_modules`, `frontend/dist`, `legacy/`, `test-results/`, `.agents/`.
- Delete `.env.vercel` from git tracking (Lead will run `git rm --cached`; devops adds ignore rule).
- `.env.example` rewritten with every var in §5 and placeholder values only.

## 11. QA requirements (qa-verifier)

- `tests/backend/` pytest suite (run with `.venv\Scripts\pytest`): at minimum
  auth (register/login/me, weak password, duplicate email), OTP (send→wrong→401, no-send→401, correct→200,
  expiry, 5-attempt lockout), RBAC (farmer→admin 403), IDOR (history requires auth; body `user_id` ignored),
  crops (floats accepted, 422 missing, shape), disease (415/413, abstain object, no 200-on-exception),
  prices (unknown→404; reference → `estimated:true`; no randomness: same call twice equals),
  weather shape, schemes shape, chat with `LLM_ENABLED=false` (no network, non-empty response),
  error envelope for 404/422/500, health shape, rate limiter returns 429 when enabled with tiny limits.
- `tests/backend/test_intent.py` curated intent/FAQ regression set.
- `tests/contract/test_api_contract.py`: parse `frontend/src/api/endpoints.ts`, assert every path exists in
  `app.openapi()`, and assert every §3 endpoint is present; assert no legacy removed paths exist.
- `tests/backend/test_ml.py`: crop scaler applied once (fixture prediction sanity), disease preprocessing pins
  `[-1,1]`, class-map ↔ disease DB key parity.
- Update `tests/playwright.config.ts` + `tests/e2e/app.spec.ts` to the new app (no system-python hardcoding;
  env-driven URLs), keep it runnable but optional.
- Provide `scripts/verify_smoke.py` (or `scripts/smoke_api.py`) that boots the API assumptions: exercises the
  §3 endpoints against a running server and prints a pass/fail table; exit non-zero on failure.

## 12. Ownership (no cross-edits)

| Owner | Files |
|---|---|
| backend-api | `src/app.py`, `src/routes.py`, new `src/core/*`, `src/services/auth.py`, `src/services/price_model.py`, `src/services/weather_model.py`, `src/services/language_model.py`, `src/services/voice_model.py`, `src/services/user_model.py` (delete usage), `src/db/*`, `src/utils/*`, `alembic/*`, `data/schemes.json`, `data/reference_prices.json` |
| backend-ml | `src/services/chatbot.py`, `chatbot_service.py`, `llm_service.py`, `deepseek_model.py`, `crop_model.py`, `disease_model.py`, `faq_model.py`, `text_embeddings.py`, new `src/services/disease_classes.py`, `models/*`, `scripts/train_crop_model.py`, `scripts/update_faq_from_feedback.py`, `data/disease_database.json`, `data/faq_static.json` (if needed) |
| frontend-app | `frontend/**` except `src/locales/*`, `src/i18n.ts`, `src/utils/localization.ts` |
| frontend-i18n | `frontend/src/locales/*`, `frontend/src/i18n.ts`, `frontend/src/utils/localization.ts` |
| devops | root deploy/CI/requirements/ignore/env files listed in §10 |
| qa-verifier | `tests/**`, `scripts/smoke_api.py` |
| lead | `docs/*`, `README.md`, `SECURITY.md`, `PROJECT_ANALYSIS.md` refresh, legacy archiving, final integration |

## 13. Conventions

- Python: ruff clean (E,F,W), no bare `except Exception` that hides errors without logging, all timestamps
  timezone-aware UTC, no secrets in logs, no `str(e)` to clients.
- TypeScript: no `any` added; typed API responses in `src/api/types.ts`.
- Every new behavior gets a test or a documented reason it cannot be tested.
- Commit-ready diff: no debug prints, no commented-out code, no TODO placeholders for required behavior.
- Tests/verification run by the Lead at integration; owners run their own checks before reporting done.
