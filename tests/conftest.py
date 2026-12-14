"""Root pytest configuration for the FarmGenius remediation test suite.

Everything in here must be import-safe: the environment is configured *before*
``src.app`` is imported so that the backend reads test settings (throw-away
SQLite database, offline flags, demo mode) at import time.

The suite is hermetic: outbound network access is blocked in every test by the
autouse ``network_calls`` fixture, and the database is a temporary SQLite file
outside the repository.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Environment — must be set before importing src.app / src.core.config.
# ``load_dotenv`` never overrides existing environment variables, so these
# values win over the repository's .env file.
# ---------------------------------------------------------------------------
_TEST_RUN_DIR = Path(tempfile.mkdtemp(prefix="farmgenius-pytest-"))
TEST_DATABASE_URL = "sqlite:///" + (_TEST_RUN_DIR / "farmgenius_test.db").as_posix()

TEST_ENV: Dict[str, str] = {
    "ENV": "development",
    "DEBUG": "false",
    "DATABASE_URL": TEST_DATABASE_URL,
    "JWT_SECRET_KEY": "test-secret-32-characters-minimum-000",
    # Spec §3 fixes the access-token lifetime at 24h; the auth suite asserts it.
    "JWT_EXPIRE_MINUTES": "1440",
    "CORS_ORIGINS": "http://localhost:5173,http://127.0.0.1:5173",
    "ALLOW_DEMO": "true",
    "LLM_ENABLED": "false",
    "TRANSLATE_ENABLED": "false",
    "USE_LIVE_WEATHER_DATA": "false",
    "USE_LIVE_PRICE_DATA": "false",
    "WEATHER_API_KEY": "",
    "WEATHER_API_URL": "",
    "PRICE_API_KEY": "",
    "DEEPSEEK_API_KEY": "",
    "DEEPSEEK_API_URL": "",
    "OTP_DEBUG_LOG": "true",
    # The live repository .env may point at a real Supabase project. Tests run
    # the local auth flow unless a test sets SUPABASE_URL itself.
    "SUPABASE_URL": "",
    "SUPABASE_PUBLISHABLE_KEY": "",
    "SUPABASE_JWT_SECRET": "",
    "SUPABASE_SERVICE_ROLE_KEY": "",
    "RATE_LIMIT_ENABLED": "false",
    "LOG_LEVEL": "INFO",
    "DISEASE_MIN_CONFIDENCE": "0.55",
}
for _key, _value in TEST_ENV.items():
    os.environ[_key] = _value


# ---------------------------------------------------------------------------
# Session-scoped app
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path of the repository root."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def app():
    """The real FastAPI application instance, imported once per session."""
    import src.app as app_module  # noqa: PLC0415 - deliberately late import

    return app_module.app


# ---------------------------------------------------------------------------
# Network isolation
# ---------------------------------------------------------------------------
class NetworkBlocked(RuntimeError):
    """Raised when production code attempts an outbound network connection."""


@pytest.fixture(autouse=True)
def network_calls(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """Block and record outbound network access for every test.

    Tests that assert offline behaviour can request ``network_calls`` and check
    that it stayed empty. The ASGI test transport used by ``TestClient`` is
    not affected (it does not go through ``httpx.HTTPTransport`` or sockets).
    """
    calls: List[Any] = []

    _real_connect = socket.socket.connect
    _real_create_connection = socket.create_connection
    _LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", ""}

    def _is_loopback(address: Any) -> bool:
        """True for loopback targets (asyncio's self-pipe needs one on Windows)."""
        host = ""
        if isinstance(address, tuple) and address:
            host = str(address[0])
        elif isinstance(address, str):
            host = address
        return host in _LOOPBACK or host.startswith("127.")

    def deny(*args: Any, **kwargs: Any) -> None:
        calls.append(args[:2])
        raise NetworkBlocked(
            "Outbound network access is disabled in the test suite "
            f"(attempted call: {args[:2]!r})"
        )

    def deny_connect(sock: Any, address: Any = None, *args: Any, **kwargs: Any) -> Any:
        address = address if address is not None else kwargs.get("address")
        if _is_loopback(address):
            return _real_connect(sock, address, *args, **kwargs)
        return deny(sock, address, *args, **kwargs)

    def deny_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_loopback(address):
            return _real_create_connection(address, *args, **kwargs)
        return deny(address, *args, **kwargs)

    # Raw sockets (requests/urllib/httpx default transports all end up here).
    monkeypatch.setattr(socket.socket, "connect", deny_connect)
    monkeypatch.setattr(socket, "create_connection", deny_create_connection)

    # requests — patch the transport-level entry point.
    try:
        import requests

        monkeypatch.setattr(requests.sessions.Session, "request", deny)
        monkeypatch.setattr(requests.sessions.Session, "send", deny)
        monkeypatch.setattr(requests, "get", deny)
        monkeypatch.setattr(requests, "post", deny)
        monkeypatch.setattr(requests, "request", deny)
    except Exception:  # pragma: no cover - requests is a hard runtime dep
        pass

    # httpx — patch transports, not Client.send (TestClient uses that).
    try:
        import httpx

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny)
        monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", deny)
    except Exception:  # pragma: no cover - httpx is a test-only dep
        pass

    # Standard library urllib (older service code paths).
    try:
        import urllib.request

        monkeypatch.setattr(urllib.request, "urlopen", deny)
    except Exception:  # pragma: no cover
        pass

    return calls
