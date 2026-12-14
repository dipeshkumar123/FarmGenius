"""Application configuration.

Every runtime knob comes from the environment (optionally seeded from a local
``.env`` file).  In development the app must stay bootable with zero
configuration; in production all mandatory/security-sensitive values are
validated at startup and the process fails fast when anything is unsafe.
"""

from __future__ import annotations

import logging
import os
import secrets
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_VERSION = "3.0.0"
JWT_ISSUER = "farmgenius"
JWT_AUDIENCE = "farmgenius-web"

# python-dotenv does not override variables that already exist in the
# environment, so explicit process env (containers, tests) always wins.
load_dotenv(PROJECT_ROOT / ".env")

_LOGGER = logging.getLogger(__name__)
_TRUTHY = {"1", "true", "yes", "on"}


class ConfigError(RuntimeError):
    """Raised when the configuration is invalid for the current environment."""


def _as_bool(raw: str | None, default: bool) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() in _TRUTHY


def _as_int(raw: str | None, default: int) -> int:
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return default


def _as_csv(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not raw:
        return default
    items = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    return items or default


def _resolve_database_url(raw: str | None) -> str:
    """Resolve DATABASE_URL, defaulting to a local SQLite file in development."""
    if raw and str(raw).strip():
        url = str(raw).strip()
        # Heroku/Neon style URLs use the legacy postgres:// scheme.
        if url.startswith("postgres://"):
            url = "postgresql+psycopg://" + url[len("postgres://") :]
        elif url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    # Serverless hosts mount the code directory read-only; keep the local
    # SQLite fallback in the writable temp directory there.
    if os.getenv("VERCEL"):
        return "sqlite:////tmp/farmgenius.db"

    default_path = PROJECT_ROOT / "data" / "farmgenius.db"
    default_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{default_path.as_posix()}"


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the environment."""

    env: str = "development"
    debug: bool = False
    database_url: str = ""
    jwt_secret_key: str = field(default="", repr=False)
    jwt_expire_minutes: int = 1440
    # Supabase Auth (optional). When SUPABASE_URL is set the API accepts
    # Supabase access tokens in addition to local JWTs.
    supabase_url: str = ""
    supabase_publishable_key: str = field(default="", repr=False)
    supabase_jwt_secret: str = field(default="", repr=False)
    supabase_service_role_key: str = field(default="", repr=False)
    cors_origins: tuple[str, ...] = (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )
    allow_demo: bool = True
    llm_enabled: bool = False
    # Keyless translation fallback is bundled, so translated answers and the
    # /translate endpoint work out of the box. Set TRANSLATE_ENABLED=false to
    # keep answer text on this server only.
    translate_enabled: bool = True
    use_live_weather_data: bool = False
    use_live_price_data: bool = False
    price_api_key: str = field(default="", repr=False)
    price_api_url: str = "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
    otp_debug_log: bool = False
    rate_limit_enabled: bool = True
    log_level: str = "INFO"
    db_pool_size: int = 10
    db_max_overflow: int = 20

    @property
    def is_production(self) -> bool:
        return self.env.lower() == "production"

    @property
    def docs_enabled(self) -> bool:
        return not self.is_production

    @property
    def price_live_enabled(self) -> bool:
        return self.use_live_price_data and bool(self.price_api_key)

    @property
    def supabase_enabled(self) -> bool:
        return bool(self.supabase_url)


def _validate(settings: Settings) -> None:
    """Fail fast on unsafe production configuration; log one line per check."""
    failures: list[str] = []

    def check(ok: bool, description: str) -> None:
        if ok:
            _LOGGER.info("config check: %s -> ok", description)
        else:
            _LOGGER.error("config check: %s -> FAILED", description)
            failures.append(description)

    if settings.is_production:
        check(
            bool(settings.jwt_secret_key) and len(settings.jwt_secret_key) >= 32,
            "JWT_SECRET_KEY set and >= 32 characters",
        )
        check(bool(settings.cors_origins), "CORS_ORIGINS non-empty")
        check(not settings.database_url.startswith("sqlite"), "DATABASE_URL is not SQLite")
        check(settings.allow_demo is False, "ALLOW_DEMO disabled")
        if settings.supabase_url:
            check(
                settings.supabase_url.startswith("https://"),
                "SUPABASE_URL uses https",
            )
        if failures:
            raise ConfigError("Invalid production configuration: " + "; ".join(failures))
    else:
        _LOGGER.info("config check: development mode -> strict production checks skipped")


def _load_settings() -> Settings:
    env = (os.getenv("ENV") or "development").strip().lower()
    is_production = env == "production"

    raw_secret = (os.getenv("JWT_SECRET_KEY") or "").strip()
    if raw_secret:
        jwt_secret = raw_secret
    elif is_production:
        # Empty secret -> validation fails and the app refuses to start.
        jwt_secret = ""
    else:
        jwt_secret = secrets.token_urlsafe(48)
        _LOGGER.warning(
            "JWT_SECRET_KEY is not set; generated an ephemeral development secret. "
            "Tokens will not survive a restart."
        )

    deepseek_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    allow_demo_default = not is_production
    supabase_url = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")

    settings = Settings(
        env=env,
        debug=_as_bool(os.getenv("DEBUG"), False),
        database_url=_resolve_database_url(os.getenv("DATABASE_URL")),
        jwt_secret_key=jwt_secret,
        jwt_expire_minutes=_as_int(os.getenv("JWT_EXPIRE_MINUTES"), 1440),
        supabase_url=supabase_url,
        supabase_publishable_key=(os.getenv("SUPABASE_PUBLISHABLE_KEY") or "").strip(),
        supabase_jwt_secret=(os.getenv("SUPABASE_JWT_SECRET") or "").strip(),
        supabase_service_role_key=(os.getenv("SUPABASE_SERVICE_ROLE_KEY") or "").strip(),
        cors_origins=_as_csv(
            os.getenv("CORS_ORIGINS"),
            ("http://localhost:5173", "http://127.0.0.1:5173"),
        ),
        allow_demo=_as_bool(os.getenv("ALLOW_DEMO"), allow_demo_default),
        llm_enabled=_as_bool(os.getenv("LLM_ENABLED"), bool(deepseek_key) or bool(groq_key)),
        translate_enabled=_as_bool(os.getenv("TRANSLATE_ENABLED"), True),
        use_live_weather_data=_as_bool(os.getenv("USE_LIVE_WEATHER_DATA"), False),
        use_live_price_data=_as_bool(os.getenv("USE_LIVE_PRICE_DATA"), False),
        price_api_key=(os.getenv("PRICE_API_KEY") or "").strip(),
        price_api_url=(
            os.getenv("PRICE_API_URL")
            or "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070"
        ).strip(),
        otp_debug_log=_as_bool(os.getenv("OTP_DEBUG_LOG"), False),
        rate_limit_enabled=_as_bool(os.getenv("RATE_LIMIT_ENABLED"), True),
        log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
        db_pool_size=_as_int(os.getenv("DB_POOL_SIZE"), 10),
        db_max_overflow=_as_int(os.getenv("DB_MAX_OVERFLOW"), 20),
    )
    _validate(settings)
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide configuration snapshot."""
    return _load_settings()


def reload_settings() -> Settings:
    """Clear the cached snapshot (used by tests that mutate the environment)."""
    get_settings.cache_clear()
    return get_settings()


def configure_logging() -> None:
    """Configure root logging from LOG_LEVEL once per process."""
    level_name = get_settings().log_level
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def allow_demo_enabled() -> bool:
    """Evaluate ALLOW_DEMO dynamically so tests can toggle it without a restart."""
    raw = os.getenv("ALLOW_DEMO")
    if raw is not None and str(raw).strip() != "":
        return _as_bool(raw, get_settings().allow_demo)
    return get_settings().allow_demo
