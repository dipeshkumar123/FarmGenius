"""FarmGenius API application (spec v3.0).

API-only: this process never serves HTML/JS. The React SPA is deployed
separately and reaches this API through ``VITE_API_URL``.

Wiring lives here and nowhere else:

- settings come from ``src.core.config`` (fail fast in production),
- ``X-Request-ID`` / security headers / rate limiting are applied as
  middleware,
- every non-2xx response uses the documented ``{"error": {...}}`` envelope.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.config import API_VERSION, configure_logging, get_settings
from src.core.errors import register_exception_handlers
from src.core.middleware import RequestIDMiddleware, SecurityHeadersMiddleware
from src.core.rate_limit import RateLimitMiddleware
from src.db.connection import init_db
from src.routes import router

configure_logging()
logger = logging.getLogger(__name__)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepare local/dev schema. Production schema is owned by Alembic."""
    if not settings.is_production:
        logger.info("Initializing database tables (development mode)...")
        init_db()
    else:
        logger.info("Production mode: expecting schema from `alembic upgrade head`")
    yield


docs_enabled = settings.docs_enabled

app = FastAPI(
    title="FarmGenius API",
    description=(
        "Agricultural support API: chat, crop recommendations, disease "
        "detection, weather, mandi prices, schemes, languages and accounts."
    ),
    version=API_VERSION,
    docs_url="/docs" if docs_enabled else None,
    redoc_url="/redoc" if docs_enabled else None,
    openapi_url="/openapi.json" if docs_enabled else None,
    lifespan=lifespan,
)

# CORS: exact allow-list only (no wildcard/regex origins).
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)

# Added last == outermost. RequestID runs first so every response (including
# rate-limit rejections) carries a correlatable id.
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(RequestIDMiddleware)

register_exception_handlers(app)

app.include_router(router, prefix="/api")


@app.get("/", include_in_schema=False)
async def root():
    """Small service descriptor; this API does not serve the SPA."""
    return {
        "name": "FarmGenius API",
        "version": API_VERSION,
        "docs": "/docs" if docs_enabled else None,
        "health": "/api/health",
    }
