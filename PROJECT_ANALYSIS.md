# FarmGenius — Comprehensive Project Analysis

**Analyzed:** 2026-10-29/30 · **Repository:** `D:\Projects\FarmGenius` · **Snapshot:** `main @ 7bf30e8` + 27 uncommitted modified files
**Method:** static review of all first-party source (≈26,000 LOC), artifact inspection (ONNX/H5/pickle/CSV), live local boot of the primary backend with endpoint probes, live probes of the deployed site, git-history/secret audit, quantitative ML evaluation on the committed validation split.
**Supporting deep-dives:** [`.analysis/backend.md`](.analysis/backend.md) · [`.analysis/frontend.md`](.analysis/frontend.md) · [`.analysis/infra.md`](.analysis/infra.md) · [`.analysis/ml-data.md`](.analysis/ml-data.md)

---

## 0. TL;DR — Verdict

FarmGenius is an **ambitious, feature-rich agri-tech demo** (chatbot, crop advisor, disease scanner, weather, mandi prices, schemes, RBAC, 6-language UI) that is **not production-ready and materially misrepresents its own capabilities**. It is four projects in one repository that were never reconciled into one system:

1. **`src/`** — the "real" backend documented in the README (9,906 LOC, JWT/RBAC, SQLAlchemy, ONNX).
2. **`backend/`** — a legacy FastAPI app with Supabase/Groq; **this is the one actually deployed**.
3. **`frontend/`** — a React 19 SPA written against the *deployed* backend.
4. **`public/`** — a 5,041-LOC vanilla-JS SPA that still shadows the React app at the server root.

**Five headline findings**

| # | Finding | Severity |
|---|---|---|
| 1 | **Production runs the legacy backend.** `vercel.json` builds `backend/main.py`; the live site returns 404 for `/api/auth/login`, `/api/auth/register`, `/api/crops/recommend`, `/api/query`, `/api/languages`, `/api/prices/commodities` — i.e. most of the React app's core flows are dead in production. | Critical |
| 2 | **Live credentials leaked in a public git history** (`.env` committed then deleted; `.env.vercel` OIDC token still tracked at HEAD). | Critical |
| 3 | **The flagship ML features don't work as advertised.** Disease model measured **49.15%** top-1 on its own val split (Tomato 27.8%; Cassava healthy 0.8%; Tomato healthy 1.1%) and the image endpoint crashes with `NameError`. Crop advisor has a **double-scaling bug** that drops deployed-path accuracy to **7.67%**. | Critical |
| 4 | **Auth can be bypassed.** `verify-otp` accepts any code if `send-otp` was never called (verified: HTTP 200 + JWT + auto-created user); universal OTP `123456` is returned in the API response; a hard-coded JWT secret is the current active config; `POST /api/history` exposes any user's history unauthenticated. | Critical |
| 5 | **The app fabricates agronomic data and presents it as fact** — invented pesticide dosages in chat fallbacks, a fake "Tomato Late Blight 94%" scan result, random commodity prices labelled `found: true`, fake dashboard/market numbers. For a farming tool this is a safety issue, not a UX quirk. | Critical |

**Scorecard**

| Dimension | Grade | One-line reason |
|---|---|---|
| Architecture | D+ | Four overlapping apps, two user stores, four model trees, no integration contract |
| Security | F | Leaked live keys, OTP bypass, IDOR/BOLA, no rate limiting, fallback JWT secret |
| ML accuracy | D | Disease 49% (undertrained), crop 7.7% live, FAQ 0% for pure Hindi |
| Reliability | D− | Live prod 404s for core flows; image endpoint raises; synthetic fallbacks mask failures |
| Frontend engineering | C | Good visual design, but crashing page, fake data, broken i18n, 435 KB gz bundle |
| Deployment/DevOps | F | Wrong backend deployed, deps exceed serverless limit, CI never runs |
| Testing | F | No backend tests; 29 e2e tests untracked and not wired |
| Documentation | D | README architecture/API/deployment sections describe a system that isn't deployed |
| **Overall** | **D** | Impressive breadth, unsuitable for real users without a substantial remediation pass |

---

## 1. Project at a glance

**What it is:** an AI agricultural assistant for Indian farmers. Intended capabilities: crop recommendation from soil parameters, plant-disease detection from leaf photos, weather + advisories, commodity (mandi) prices, government schemes, a multilingual chatbot, voice I/O, user accounts with RBAC, and offline resilience.

**Declared stack**

| Layer | Declared |
|---|---|
| Frontend | React 19, Vite 8, TypeScript 6, Tailwind 3, Framer Motion, Recharts, Zustand, React Query (installed, unused) |
| Backend | Python 3.13, FastAPI 0.141, SQLAlchemy 2.0, PostgreSQL (Neon) / SQLite |
| ML | ONNX Runtime, TensorFlow/Keras (training), scikit-learn (crop RF, TF-IDF FAQ) |
| LLM | DeepSeek via OpenRouter |
| Deploy | Vercel (Python serverless + static SPA) |

**Measured size**

| Area | Files | LOC |
|---|---:|---:|
| `src/` (primary backend) | 34 | 9,906 |
| `backend/app/` (legacy backend) | 25 | 1,083 |
| `frontend/src/` (React SPA) | 23 | 7,879 |
| `public/` (vanilla SPA) | 19 | 5,041 |
| `scripts/` (training/data) | 13 | 1,884 |
| `tests/` (untracked) | 2 | 383 |
| Dataset | 25,220 images (22 classes, ~2.5 GB) | — |
| Model artifacts | 5 files (~56.7 MB) | — |

**Repository state:** 240 tracked files, 53 commits (2025-04-13 → 2026-07-29), 3 stale `subagent-*` branches, 55 tracked files in `.agents/`, 20 uncommitted modified files, `.git` = 267 MB (committed model weights), working tree ≈ 2.6 GB incl. 2.5 GB dataset and 3.5 GB virtualenvs.

---

## 2. Repository map — "two of everything"

| Concern | Canonical/current | Duplicate/legacy | Status |
|---|---|---|---|
| Backend | `src/app.py` (documented; local dev/tests) | `backend/main.py` (**deployed** on Vercel) | Divergent, both live in different contexts |
| Frontend | `frontend/` (React 19) | `public/` (vanilla JS, served at API root) | React app is the build target; `public/` still shadows `/` |
| User store | SQLAlchemy `src/db/models.py` → `data/farmgenius.db` | raw-sqlite `src/services/user_model.py` → `data/users.db` | Split-brain: alerts/preferences hit the legacy store and 404 for JWT users |
| Model tree | `models/` | `backend/models/`, `backend/app/ml_models/`, `model/` | 4 copies/lineages; 2× ONNX (13.6 MB each) committed |
| FAQ embeddings | `models/faq_embeddings.pkl` | same file **rewritten at runtime** by the LLM path | Dataset+model mutate on user requests |
| Entry point | `scripts/run_api.py` → `src.app` | `run_all.ps1` → `backend`; `vercel.json` → `backend/main.py` | Three "run" stories |
| Deployment config | root `vercel.json` (legacy backend + React static) | `frontend/vercel.json`, `backend/vercel.json`, `backend/render.yaml` | Four competing deploy definitions; two linked Vercel projects |
| Chatbot | `src/services/chatbot.py` | `backend/app/services/{chatbot,llm}_service.py`, `src/services/chatbot_service.py` | Three chatbot implementations |

**Hygiene items found:** `.agents/` (agent-swarm scratch: 55 tracked files), empty `alembic/versions/` (no migrations), untracked-but-referenced `tests/` and `migrate_db.py`, dead `requirements-deploy.txt`, `data/users.db` and `data/history/*.json` tracked in git, and `dataset/` (2.5 GB) untracked.

---

## 3. Architecture (as designed)

```
Browser ── React SPA (frontend/, Vite) ── /api/* (axios) ─┐
                                                          ▼
                                              FastAPI router (src/routes.py, 37 paths)
                                                          │
     ┌───────────────┬───────────────┬───────────────┬─────┴─────────┬──────────────┐
     ▼               ▼               ▼               ▼               ▼              ▼
 chatbot.py      crop_model.py   disease_model   weather_model   price_model   auth + db_crud
 (regex intent)  (RF + scaler)   (ONNX MobileNet)(live/synthetic) (live/synthetic)(JWT/RBAC)
     │                                                 │               │
     ├── FAQ (TF-IDF) ──► models/faq_embeddings.pkl    └── WeatherAPI    └── data.gov.in
     ├── DeepSeek (OpenRouter) ──► *rewrites FAQ CSV + retrains pkl at request time*
     └── SQLAlchemy (users, chat_history, query_log) + legacy raw-sqlite users.db
```

**Startup:** `src/app.py` lifespan → `init_db()` (`create_all`). Importing the app **eagerly loads every model** (crop pickle, ONNX disease model, FAQ TF-IDF, pygame audio init): measured **8.1 s** in a warm venv and **19.8 s** including pygame banner in another, i.e. a cold start of 8–20 s+ before the first request. `voice_model.py` initialises the audio device at import, which fails/hangs on headless hosts.

**Chat routing:** regex intent classifier → crop / weather / price / disease / FAQ / fallback DeepSeek. The router **can never return `faq`**, so 31 of 102 curated FAQ questions are hijacked to another intent (backend §M1, ml §4.4).

### Architecture (as it actually runs)

| Environment | Backend | Evidence |
|---|---|---|
| Local dev & Playwright config | `src/app.py` (`src/routes.py`, JWT/RBAC, local models) | `tests/playwright.config.ts:18`; `README:90` |
| Vercel production | `backend/main.py` (Supabase + Groq, OTP-only auth) | root [`vercel.json`](vercel.json) lines 5–8, 17–21 |
| Live probe 2026-10-30 | legacy confirmed — `/api/health` → `{"status":"ok","message":"FarmGenius API is running gracefully."}`; `/api/auth/send-otp` → `{"message":"Mock OTP sent successfully"}`; `/api/weather?district=Pune&state=Maharashtra` → 200; **`/api/auth/login`, `/api/auth/register`, `/api/crops/recommend`, `/api/query`, `/api/languages`, `/api/prices/commodities` → 404** | live HTTPS probes |

**Consequence:** the React SPA's login, registration, profile save, AI chat, crop advisor, language list and price-commodity list are broken in production, while the local dev experience differs from production in request/response shapes. Git history confirms production was being fixed in the legacy tree (commit `bcdbdc5` patched `backend/app/api/routes/disease.py` for a production 503) — the `src/` backend has never been deployed.

---

## 4. Runtime verification

Local boot (`.venv`, Python 3.13): app imports, `init_db`, health OK.

| Probe (local `src/` backend) | Result | Assessment |
|---|---|---|
| `GET /api/health` | 200 `{"status":"healthy"}` | OK (but always 200, no dependency checks) |
| `GET /api/languages` | 200, 10 languages (not the 6 UI languages) | Shape is `{supported_languages, detected_language}` — odd envelope |
| `POST /api/languages/detect` ("मेरा गेहूं…") | 200, `hi`, 1.1 s | OK |
| `POST /api/crops/recommend` | **422** when micronutrients are decimals (`Cu: 1.2`); 200 with integers | Schema types `Cu/Fe/Mn/Zn/B` as `int` — real clients send floats |
| ↳ recommendation text | "Tomato… **grows best in Consult a local agricultural extension for specific growing conditions..**" | Template/grammar bug; top-1 31.6% |
| `POST /api/weather/current` (Pune) | 200, synthetic or live | Works |
| `POST /api/prices/get` (`Wheat`, live off) | 200 `found:false`, `"Error getting price data: 'CommodityPriceModel' object has no attribute '_generate_synthetic_trends'"` | Broken fallback path |
| ↳ `unobtainium-xyz` | 200 `found:true, price:3812.64` (random each call) | Fabricated data |
| `POST /api/query` (no token) | **200** in 4.4 s — unauthenticated despite OpenAPI security | Auth not enforced |
| `POST /api/chat` (empty query) | 200 in **10.5 s**; on a DeepSeek answer it **appended to `dataset/processed/processed_faq.csv` and retrained `models/faq_embeddings.pkl`** | Runtime data/model mutation (reproduced during this analysis) |
| `POST /api/history` (`user_id:"user123"`, no token) | 200 | Unauthenticated history read by user_id |
| `POST /api/diseases/identify-image` (real Tomato leaf) | 200 `{"found":false,"message":"Error processing image: name 'disease_model' is not defined"}` | Endpoint is broken (NameError) |
| `POST /api/disease/detect` (compat) | 200 `{"disease_name":"No disease detected","confidence":0}` | Silent false negative |
| `POST /api/auth/register` | 200, `{token, user}` (field is `token`, not `access_token`); accepts empty password | Auth works; weak validation |
| `POST /api/auth/login` / `GET /api/auth/me` / `PUT /api/auth/profile` | 200 | Works |
| `GET /api/admin/users` as farmer | **403** `"Access denied. Required role: admin"` | RBAC works on the happy path |
| `POST /api/auth/verify-otp` **without** `send-otp` | **200 + JWT**, auto-created user `{phone}@farmgenius.phone` | **OTP auth bypass** |
| `POST /api/auth/send-otp` | 200 `{"message":…, "debug_otp":"123456"}` | OTP disclosed to client |
| `POST /api/translate` | 200 in 1.2 s | OK |

**Also measured:** registration with `password=""` succeeds; JWT is HS256 with 24 h expiry signed by a hard-coded fallback secret when `JWT_SECRET_KEY` is unset (the current state); deactivated users/admins still pass role checks; `/api/prices` compat requires `commodity`+`district`+`state` query params while docs show a JSON body (contract drift).

---

## 5. Feature status matrix

| Feature | README claim | Local (`src/`) | Production (live) | Verdict |
|---|---|---|---|---|
| Chatbot / AI chat | ✅ NLP routing + DeepSeek fallback | Works, 4–10 s, static/ML/LLM paths | `/api/query` **404** | Broken in prod; fallbacks fabricate facts |
| Crop advisor | ✅ RandomForest + GridSearchCV | Returns results, but double-scaled features → **7.67%** effective accuracy | **404** | Broken/misleading |
| Disease scan | ✅ ONNX MobileNetV2, 22 classes | Endpoint **NameError**; model **49.15%** val top-1 | Legacy Groq route exists (not the ONNX one) | Broken/misleading |
| Weather | ✅ live + synthetic | Works (synthetic when API off) | `/api/weather?district&state` works | Partial — shape differs from local |
| Mandi prices | ✅ live + synthetic, 20 commodities | `found:true` random prices; broken trends fallback | `/api/prices/commodities` **404** | Fabricated/broken |
| Government schemes | ✅ eligibility | Hard-coded list, `state` ignored | `/api/schemes` 422 without params | Partial |
| Email/password auth | ✅ register/login | Works, weak validation | **404** (only OTP) | Broken in prod |
| OTP auth | ✅ demo 123456 | Works — and bypassable | Mock OTP 200, any phone | Insecure |
| RBAC (farmer/expert/admin) | ✅ | Works happy-path; inactive bypass | Admin routes absent in prod | Incomplete |
| History/preferences/alerts | ✅ | History works (unauth IDOR); alerts hit legacy store → 404 | Absent | Broken |
| i18n (6 languages) | ✅ full | 42 keys missing in 5 locales; language not rehydrated | SPA mostly hard-coded English | Partial |
| Voice STT/TTS | ✅ | Code exists, **no endpoint**, pygame audio init at import | — | Dead code |
| Offline resilience | ✅ graceful degradation | Fallbacks often fabricate rather than degrade | — | Misleading |
| Admin UI | ✅ | Backend exists, no frontend page/routes wired | — | Missing |
| Tests | ✅ Playwright e2e | `frontend/ npm run test:e2e` → **0 tests**; real suite untracked | — | Not wired/CI |

---

## 6. Security audit

### 6.1 Secret exposure (values deliberately not reproduced)

| Secret | Exposure | Status |
|---|---|---|
| `PRICE_API_KEY` (data.gov.in), `DEEPSEEK_API_KEY` (OpenRouter), `WEATHER_API_KEY`, Mongo URI | Committed in `.env` (`9c3fcb7`), deleted in `2203bb3` — **still in public git history**; the current live PRICE key was byte-identical to the leaked one | **Rotate immediately** |
| `VERCEL_OIDC_TOKEN` (1,333-char JWT) | Tracked at HEAD in `.env.vercel` (`.gitignore` doesn't cover it) | **Rotate + purge** |
| Supabase service-role key, JWT secret, DB password, Groq key | Present in untracked `backend/.env`; **`backend/Dockerfile` copies the whole tree with no `.dockerignore`** | High — rotate if images were built/pushed |
| Hard-coded JWT fallback secret | `src/services/auth.py:31-35` when env var missing (current state) | Critical |
| Legacy JWT signing | Legacy auth signs tokens with the **Supabase service key** (`backend/app/core/security.py`), accepts OTP `123456` for any phone, 30-day tokens, no audience/issuer validation | Critical |
| `data/users.db`, `data/history/*.json` | Tracked personal data artifacts | Medium |

### 6.2 Authentication

- **OTP bypass** (verified): `verify-otp` accepts any code when no OTP record exists; universal `123456`; OTP returned as `debug_otp`; no expiry/single-use/attempt limit; in-memory store per worker.
- **No password policy**: empty password accepted; email is a plain `str`; phone unvalidated.
- **No token revocation / logout-all / password reset**; 24 h access tokens (legacy: 30 days); `is_active` not checked in `require_user`.
- **Role is trusted from the JWT claim**, and `require_role` has an `is_active` bypass logic error — deactivated admins retain access (measured).

### 6.3 Authorization & data exposure

- `POST /api/history` — unauthenticated read of **any** user's chat history by `user_id` (IDOR).
- `POST /api/query` / `/api/chat` — accept body `user_id`/`farmer_id` and persist under it (unauthenticated writes, row injection); legacy chat has the same BOLA.
- Upload endpoints accept `user_id` from form data.
- `/api/users/{id}/*` endpoints require a token but do not verify the token's user matches `{id}`.
- `/docs`, `/redoc`, `/openapi.json` public in production.

### 6.4 Transport/API hardening

- **No rate limiting anywhere** in `src/` — login brute-force, OTP spam, unauthenticated LLM spend (each chat can trigger 2 OpenRouter calls plus a TF-IDF retrain), image inference abuse.
- **CORS:** `allow_credentials=True` with an origin **regex matching any `farmgenius*.vercel.app` / `frontend-*.vercel.app`** — any attacker-registered subdomain matching the pattern is trusted.
- **Uploads:** size checked *after* the whole file is buffered; the compat endpoint has no size/type limit at all; Pillow decompression-bomb guards absent.
- **Error handling leaks internals:** ~20 handlers return `str(e)`; failures often returned as HTTP 200 (`/api/chat`, `/api/translate`, disease detect), so clients cannot distinguish success from failure.
- **No SQL injection found** (SQLAlchemy/parameterised SQL; legacy uses PostgREST). **SSRF** is limited to fixed provider URLs but no outbound timeouts exist.
- **Unsafe deserialisation:** pickle models loaded from disk with no integrity check, one of which the app **rewrites from HTTP requests**.

---

## 7. ML / AI & data quality

### 7.1 Disease detection (flagship feature)

| Metric | Measured |
|---|---|
| Architecture | MobileNetV2 + GAP + Dense1024 + Dense22 softmax, 3.59 M params; ONNX identical to H5 (max diff 3e-7) |
| Validation set | 5,032 images, 22 classes |
| **Top-1 accuracy** | **49.15 %** with deployed `/255` preprocessing · **51.05 %** with training-time `preprocess_input` |
| Top-3 | 85.0 % |
| Macro accuracy | 46.4 % |
| Crop cohorts | Cashew 64.7 % · Cassava 45.0 % · Maize 59.1 % · **Tomato 27.8 %** |
| Safety-critical "healthy" classes | Cashew 68.2 % · **Cassava healthy 0.8 %** · Maize 45.0 % · **Tomato healthy 1.1 %** · **Tomato leaf curl 0 %** |
| Train-sample accuracy | 45–46 % → the committed checkpoint is **barely trained**, not overfit |

**Defects**
- **Class-name typo bridge is broken:** `disease_class_map.json` uses `Maize grasshoper` / `Tomato verticulium wilt`, while `data/disease_database.json` uses correct spellings → `AttributeError` inside identification; **42.1 %** of val images have a DB-missing class in the top-5 (17.9 % top-1).
- **Normalisation contract mismatch:** inference divides by 255; training used `[-1, 1]`. Per-class swing up to 55 pp.
- **Severity = confidence bucket** (`>0.8` high) — a "healthy" prediction at 0.9 is labelled *high severity*. No abstain threshold: black image → 99.8 %, white → 100.0 %, noise → 99.6 % confident.
- **Train/val leakage:** 128 val files (2.54 %; **23.3 % of Tomato septoria val**) are byte-identical train copies; `split_disease_data.py` shuffles filenames with no dedup. 94 images lost by the cleanup script.
- **Class imbalance 13.4×** (208 vs 2,743) with no class weighting.
- **No metrics/provenance stored** (no history, no seeds) — the 90 %+ accuracy implied by the docs cannot be substantiated.

### 7.2 Crop advisor

- **Critical double-scaling bug:** `CropProcessor` saves already-standardised features; `crop_model.py` fits a second scaler and applies it to *raw* user input. Measured on the model's own 1,200-row raw distribution: **7.67 %** top-1 (vs 88.67 % when preprocessing is consistent). Predictions collapse to Sugarcane/Tomato; `live /api/crops/recommend` returns near-random crops with plausible confidence.
- Micronutrients typed as `int` → 422 for realistic decimal inputs; missing fields silently default to 0.
- Fallback invents confident defaults (Wheat 0.80 …) with `is_default`; names don't match trained labels.
- Artifact stores only `model`+`scaler` — README's "RandomForest with GridSearchCV optimisation" is unverifiable.

### 7.3 Chatbot / FAQ

- TF-IDF (345 vocabulary, 117 documents) — measured 95.7 % self-retrieval, 50 % paraphrase, **0.0 for pure Hindi** (client-side i18n does not cover free text).
- Regex intent router never returns `faq`; 31/102 curated FAQs hijacked; `crop rotation` → unknown, `weeds` → disease.
- **Runtime mutation (reproduced):** every DeepSeek answer triggers `_retrain_local_model` — appended the current query to `dataset/processed/processed_faq.csv` (117 vs 102 curated docs; one row from this very analysis) and rewrote `models/faq_embeddings.pkl`. Non-deterministic, race-prone, unbounded data poisoning (an unauthenticated `POST /api/chat` can write into training data).
- NLTK corpora are not installed → `LookupError` in `FAQModel` preprocessing on a clean machine.

### 7.4 Data provenance

- Weather and price datasets are **fully synthetic** (`setup_datasets.py`): Delhi in January averages 30.3 °C, cross-city correlation 0.017, price lag-1 autocorrelation −0.03 (i.e. random walk), dates frozen to Jan 2026.
- `recent_prices.csv` is actually all 1,500 rows; several processed CSVs are orphaned (no consumer).
- `dataset/disease_images` (25,220 images) is real but duplicated/renamed; `model/` describes a different 21/30/31-class lineage than the shipped 22-class ONNX; `backend/models/disease_model_quant.tflite` is a **30-byte placeholder**; `model/create_real_dummy_model.py` generates dummy weights.
- Training is not reproducible from `requirements.txt` (TensorFlow/torch/tqdm commented out, no `tf2onnx`), scripts hardcode `D:\` paths, and the notebook has **0/18 cells executed**.

---

## 8. Frontend

**Strengths:** coherent visual design system, 10 routed screens, responsive layouts, charts, Framer Motion polish, thoughtful offline/loading components (though unused). TypeScript compiles cleanly.

**Defects (severity-ranked in `.analysis/frontend.md`, 26 issues)**

1. **Contract mismatch (P0):** SPA targets the *legacy* API (OTP `{token, farmer_id}`, crop `{name, …}`), while dev/tests run `src/`. Consequences, verified live: sign-up/login/profile save 404 in production; on the local backend **`/crops` crashes** (`crop.name.toLowerCase()` on `{crop,confidence}`) and the ErrorBoundary blanks the SPA after a *successful* recommendation.
2. **Fabricated agronomic data (P0, safety):** chat fallback returns invented pesticide dosages/prices ("Imidacloprid 17.5 SL @0.5 ml/L", "Mancozeb 2 g/L"); a failed scan falls back to a fake **"Tomato Late Blight 94 %"**; dashboard shows fake prices/humidity 65 %/pest alert; market %-change is `Math.random()`; landing page invents 50,000 farmers and testimonials.
3. **Auth is cosmetic (P0):** boolean `isAuthenticated` flag, token in plaintext `localStorage` (bypassable by editing storage), no `/auth/me` hydration, 401 logout only for URL substrings `/chat|/disease|/auth` → expired tokens silently break weather/schemes/prices/crops.
4. **i18n (P1):** English has 278 keys vs 236 in each of hi/kn/mr/ta/te — exactly 42 keys missing (`crops_page.*`, `dashboard_activities.*`) so raw keys render as UI text; `i18n.ts` initialises to `en` and never rehydrates the persisted language; Landing/Login/Profile largely hard-coded English; 72 unused English keys.
5. **Build (P1):** no `vite.config.*` at all → no code splitting, no dev Fast Refresh config; single **1.61 MB / 435 KB gzip** JS chunk containing all 6 locales + Recharts + Framer Motion + PostHog. Six unused/duplicate dependencies (`date-fns`, `zod`, `react-hook-form`, `@hookform/resolvers`, `puppeteer` ~300 MB Chromium, `@axe-core/playwright`); React Query configured but **zero `useQuery`**; 1,123 LOC of unused UI kit.
6. **Legacy `public/` (P1):** 5,041 LOC serves the API root (`src/app.py:89-116`) yet calls canonical endpoints that don't exist in the deployed backend → dead in production, two divergent UIs, separate token key.
7. **Tests (P1):** `frontend/npm run test:e2e` finds 0 tests (no config there); the real 29-test suite lives in untracked `tests/`, ignores `baseURL`, needs system `python`, and contains tautological assertions. CI confidence is illusory.
8. **A11y/UX (P2–P3):** 25 aria-labels across ~30 screens, unlabelled icon buttons/toggles, no `aria-live` chat, no `prefers-reduced-motion` despite pervasive animations; mobile chat layout clips the input bar (`calc(100vh - 4rem)`); Profile toggles (dark mode/notifications) are non-functional; dead CTAs and `href="#"` links.

---

## 9. Deployment & operations

| Area | Finding |
|---|---|
| **Deploy target** | Root `vercel.json` builds `backend/main.py` (`@vercel/python`) + `frontend` static build. Two Vercel projects are linked (`farmgenius-monorepo`, `backend`). The documented `src/app.py` is deployed nowhere. |
| **Live behaviour** | Confirmed legacy: legacy health string, mock OTP, district/state weather; 404 on the SPA's login/register/crops/query/languages/prices-commodities. |
| **Serverless feasibility** | Vercel Python limit is 250 MB unzipped; measured dependency sets are **282 MB** (ML) and **396 MB** (root requirements) → deploy either fails or ships a broken subset. Reproduced locally: legacy `main.py` catches its own import failure and serves 503 with a traceback. Root `requirements.txt` also omits `groq`, `supabase`, `pydantic-settings` needed by the deployed app. |
| **Runtime model** | 13.6 MB ONNX + 41.4 MB H5 committed; models loaded at import (8–20 s cold start); `src/` writes SQLite on Vercel's read-only filesystem; no `maxDuration` configured. |
| **CI/CD** | Both workflows live in `backend/.github/workflows/` — GitHub only reads root `.github/` → **no CI, no deploy gate, no keepalive** ever runs. No root CI, no tracked tests, deps unpinned (`>=`). |
| **Docker/Render** | `backend/render.yaml` is in a subdirectory (Render Blueprints scan root); Dockerfile installs legacy deps but lacks `.dockerignore`, so it bakes `.env` + a 110 MB venv into the image. |
| **Ignore files** | `.vercelignore` typos (`/app/`, `model/` vs `models/`) and does not exclude `.venv*` (3.5 GB), `dataset/` (2.5 GB), `tests/`, `.agents/`, `.env*` → CLI deploys are hazardous. |
| **Observability** | No structured logging, no request IDs, no error tracking/Sentry, no uptime checks; `/api/health` doesn't check DB/models/APIs. |

**Recommendation:** keep Vercel for the static SPA only; run one canonical backend on a container host (Render/Fly/ECS) with managed Postgres, lazy model loading, external/model storage or slim ONNX-only deps.

---

## 10. Code quality & maintainability

- **Duplication over reuse:** 3 chatbot implementations, 2 backends, 2 frontends, 4 model trees, 2 user stores, 6 copy-pasted mock datasets, language lists defined 3× — drift is already visible (dashboard vs market prices disagree).
- **Dead code:** `voice_model` (no endpoint), `chatbot_service.py`, `llm_service.py`, `utils/history.py` (dead but has a path-traversal filename), unused request models, unused UI kit, 6 unused deps.
- **Tests:** zero backend tests; pytest is configured in `pyproject.toml` but there are no `test_*.py`; Playwright suite untracked and mis-wired. No contract tests despite two divergent APIs.
- **Typing/lint:** Ruff configured but ignores `F401`; frontend TS is non-strict (no `strict`, no `noUnusedLocals`) with 15+ `any`/`!` escapes; no ESLint/Prettier.
- **Dependency hygiene:** unpinned `>=` ranges, no lockfile for Python, unused `aiohttp`/`tenacity`, mandatory `pygame`/`SpeechRecognition` for an unused feature; sklearn model pickled on 1.8.0, loaded on 1.9.0 (version warnings at import).
- **Docs drift:** README architecture, API tables, deployment steps, env-var docs, project structure, "tests", and "Docker" sections largely describe the non-deployed `src/` backend; the documented `run_all.ps1` points at the legacy app. 10 false/stale claims enumerated in `.analysis/infra.md §6.2`.
- **Data/PII in git:** `data/users.db`, `data/history/*.json` tracked.

---

## 11. Consolidated issue register (top 25)

| ID | Sev | Area | Issue |
|---|---|---|---|
| S1 | Critical | Secrets | Live data.gov.in/OpenRouter/Weather keys in public git history; still valid |
| S2 | Critical | Secrets | Vercel OIDC token tracked at HEAD (`.env.vercel`) |
| S3 | Critical | AuthN | OTP verify bypass (any OTP if no `send-otp`), universal `123456`, `debug_otp` returned |
| S4 | Critical | AuthN | Hard-coded JWT fallback secret in active config; legacy signs with Supabase service key |
| S5 | Critical | AuthZ | Unauthenticated IDOR on `POST /api/history`; body-supplied `user_id` writes; inactive-user bypass |
| S6 | Critical | Deploy | Production runs legacy backend; core React flows 404 live |
| S7 | Critical | ML | Disease model 49 % top-1; healthy classes ~1 %; endpoint NameError |
| S8 | Critical | ML | Crop double-scaling → 7.67 % live accuracy |
| S9 | Critical | UX/Safety | Fabricated pesticide dosages, fake scan diagnoses, fake prices shown as real |
| S10 | Critical | ML/Data | LLM path rewrites FAQ dataset + retrains model on every user request |
| S11 | High | Data | Disease class-map/DB typo mismatch breaks 42 % of identifications |
| S12 | High | ML | Train/val leakage (128 byte-identical pairs; 23 % of one class) |
| S13 | High | ML | Normalisation mismatch `/255` vs `[-1,1]` (up to 55 pp class swing) |
| S14 | High | API | No rate limiting; unauthenticated expensive LLM/inference paths |
| S15 | High | API | Prices fabricated (`found:true`, random) + broken synthetic-trend fallback |
| S16 | High | API | Crop schema rejects decimal micronutrients; regex intent router never routes to FAQ |
| S17 | High | Frontend | `/crops` crash; prod auth 404; auth guard bypassable |
| S18 | High | Frontend | 42 missing i18n keys in 5 languages; language not rehydrated |
| S19 | High | Ops | Vercel serverless infeasible (282–396 MB deps, 250 MB limit, SQLite writes, cold start) |
| S20 | High | Ops | CI inert (workflows under `backend/.github`), no tracked tests |
| S21 | Medium | Ops | `.vercelignore`/no `.dockerignore` → secrets + 3.5 GB venv eligible for deploy/image |
| S22 | Medium | Architecture | Two backends, two frontends, two user stores, four model trees — no single source of truth |
| S23 | Medium | Frontend | 435 KB gz bundle, unused deps/React Query/UI kit, no vite config |
| S24 | Medium | Data | Weather/price data synthetic with unrealistic distributions; orphaned CSVs |
| S25 | Medium | Quality | No migrations (empty Alembic), dead code, weak typing/lint, docs drift |

---

## 12. Prioritized remediation roadmap

### P0 — next 48 hours (stop the bleeding)

1. **Rotate every credential** in history (data.gov.in, OpenRouter/DeepSeek, WeatherAPI, Mongo, Vercel OIDC, Supabase service role/JWT secret, Groq). `git rm --cached .env.vercel`; add `.env*` to `.gitignore`; purge with `git filter-repo`; add gitleaks to CI/pre-commit.
2. **Decide the production backend** and deploy it deliberately. Recommended: `src/` (real auth/RBAC; documented API), porting the few legacy-only pieces (OTP provider, feedback), then delete `backend/`. If the Android client needs the legacy API, split it into its own service.
3. **Close the auth holes:** server-side OTP records with TTL/attempt limits, never return OTPs, fail startup without `JWT_SECRET_KEY`, `is_active` checks, auth-scope `/api/history` and all `user_id`-keyed endpoints.
4. **Fix or hide the broken features:** repair `disease_model`/`save_to_history`; stop returning fabricated prices/advice/scan results — return explicit "unavailable"/`estimated:true` states.
5. **Remove request-path retraining** and the DeepSeek write into `dataset/`/`models/`.

### P1 — week 1–2 (make it honest and operable)

6. Move API off Vercel to a container + managed Postgres; one slim requirements set; lazy-load models; single `vercel.json` for the SPA.
7. Rebuild the ML story: retrain/recover a proper disease checkpoint (target ≥90 %), fix normalisation contract, dedup split, align class names with the DB, add metrics/provenance; fix the crop scaler bug and add decimal-tolerant schemas.
8. Add rate limiting, outbound timeouts, upload limits, unified error envelopes (`{error:{code,message,request_id}}`), security headers, docs off in prod.
9. Frontend: one API contract (generate a client from OpenAPI), fix `/crops`, session hydration + 401 handling, complete the 42 missing locale keys, code-split (route-level lazy + per-locale chunks), remove fabricated fallback content.
10. Root CI (ruff + pytest + `tsc && vite build` + pip-audit + gitleaks) and a smoke-tested deploy gate.

### P2 — weeks 3–6 (quality & correctness)

11. Backend test suite covering auth/RBAC/IDOR/OTP/prices/upload paths; contract tests between SPA and API.
12. Baseline Alembic migration; single SQLAlchemy user store; delete legacy `users.db`/`data/history`.
13. Replace the regex intent router with an embedding/ML classifier, add an `faq` route, add Hindi/Hinglish support; rebuild FAQ retrieval quality.
14. Accessibility pass (labels, aria-live, keyboard dropdowns, reduced motion) and responsive fixes; remove dead toggles/CTAs.
15. Delete `public/` or make it the only frontend; consolidate the 4 model trees and 3 chatbot modules; remove `.agents/`, stale branches, committed weights (Git LFS or model registry).

### P3 — backlog

16. Observability (structured JSON logs, request IDs, Sentry, dependency-aware `/health`).
17. Real scheme/price/weather data pipelines with provenance and caching; drop synthetic CSVs from runtime.
18. Docs rewrite around the deployed reality; strict TS, ESLint/Prettier, dependency pinning/lockfiles.
19. Re-evaluate "offline resilience" and voice features (currently dead code) — implement or remove from the product story.

---

## 13. If you only do five things

1. **Rotate the leaked keys today** — they are live and public.
2. **Deploy one backend and delete the other** — right now production cannot register, log in, chat, or recommend crops.
3. **Stop fabricating agronomic advice** — invented pesticide doses and fake disease diagnoses are a safety liability.
4. **Fix or withdraw the disease/crop ML claims** — 49 % and 7.7 % accuracy cannot ship under "AI-powered".
5. **Close the OTP bypass, the IDOR, and the JWT fallback secret** before anyone else finds them.

---

## Appendix A — How this was verified

- **Static:** every first-party Python/TS/JS/CSS/JSON/HTML file reviewed (≈26k LOC); configs, env templates, git history/branches/status, tracked-file secret audit.
- **Runtime (local):** primary backend booted on 127.0.0.1 with a throw-away SQLite DB; 40+ probes covering health, ML, weather, prices, auth, RBAC, OTP, uploads, history; timings measured; one probe deliberately left `send-otp` unsent to test the OTP path.
- **Production:** read-only HTTPS probes of `farmgenius-monorepo.vercel.app` authentication, crop, query, languages, prices, schemes, weather and health endpoints on 2026-10-30; no writes, no credential use.
- **ML:** committed ONNX evaluated on the full 5,032-image validation split (two preprocessing variants); train-sample evaluation; duplicate detection via canonical filenames + MD5 + perceptual hashing; crop model exercised through the deployed code path on raw data; FAQ retrieval and intent-routing measured on the curated set.
- **Frontend:** full source read, `npx tsc --noEmit` (passes), bundle gzip/brotli measured, locale key-set diff, dependency import audit, Playwright `--list` on both configs.

## Appendix B — Analysis side effects & repo state

- Source files were **not modified by the analysis**. Two artifacts were touched by a live probe and have been restored: `models/faq_embeddings.pkl` (`git checkout` → HEAD version) and the injected trailing row in `dataset/processed/processed_faq.csv` (now back to its 117-row state). This incident *is* evidence for finding S10.
- `data/users.db` was backed up before probing and confirmed unchanged; local probes used `.analysis/scratch/smoke.db`.
- Scratch scripts/outputs remain under `.analysis/scratch/`; the four supporting reports are in `.analysis/`. `git status` matches the pre-analysis state: the same 27 pre-existing modified files, plus untracked `.analysis/` (this work), `tests/` and `migrate_db.py` (both pre-existing but untracked).

## Appendix C — Where the detail lives

| Report | Contents |
|---|---|
| [`.analysis/backend.md`](.analysis/backend.md) | Full endpoint inventory (39 operations), auth/security, data layer, correctness bugs, 6 Critical / 15 High / 25 Medium / 15 Low findings with `file:line` + fixes |
| [`.analysis/frontend.md`](.analysis/frontend.md) | Route map, every API call, contract mismatches, i18n diff, dependency audit, a11y, legacy `public/`, 26 ranked issues |
| [`.analysis/infra.md`](.analysis/infra.md) | Deployment truth, legacy-vs-primary comparison, secret inventory, Vercel size measurements, CI/Docker/Render, repo hygiene, README errors, 20 issues + ordered remediation |
| [`.analysis/ml-data.md`](.analysis/ml-data.md) | Disease per-class accuracy tables, leakage counts, crop double-scaling analysis, FAQ retrieval metrics, data provenance, 17 issues |

*Report generated from the analysis run of 2026-10-29/30. All severity calls are evidence-based; measured numbers are reproducible from the commands referenced in the supporting reports.*
