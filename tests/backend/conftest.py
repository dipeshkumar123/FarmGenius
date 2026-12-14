"""Fixtures for the FarmGenius backend API test suite.

The suite talks to the real ASGI application through ``TestClient`` against a
throw-away SQLite database. Outbound network access is blocked by the root
``network_calls`` fixture.

All fixtures are written against the contract in ``docs/REMEDIATION_SPEC.md``
§3/§4/§5; if the implementation names something differently the test should
fail loudly rather than silently skip.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API = "/api"
DEFAULT_PASSWORD = "FarmGenius1"
ALLOWED_ORIGIN = "http://localhost:5173"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def unique_email(prefix: str = "farmer") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}@example.com"


def unique_phone() -> str:
    """A valid-looking, unique 10-digit Indian mobile number."""
    return "9" + f"{uuid.uuid4().int % 10**9:09d}"


def body_preview(response) -> str:
    """Truncated response text for assertion messages."""
    try:
        text = response.text
    except Exception:  # pragma: no cover - defensive
        text = "<no body>"
    return text[:800]


def model_by_tablename(table: str):
    """Look up an ORM model by ``__tablename__`` without importing private names."""
    models = importlib.import_module("src.db.models")
    for value in vars(models).values():
        if getattr(value, "__tablename__", None) == table:
            return value
    raise AssertionError(
        f"No SQLAlchemy model with __tablename__={table!r} found in src.db.models; "
        f"tables seen: {sorted({getattr(v, '__tablename__', None) for v in vars(models).values() if getattr(v, '__tablename__', None)})}"
    )


def reset_rate_limiter() -> None:
    """Best-effort reset of the in-memory rate limiter between tests."""
    try:
        module = importlib.import_module("src.core.rate_limit")
    except Exception:
        return
    candidates: List[Any] = [module]
    for name in (
        "limiter",
        "_limiter",
        "RATE_LIMITER",
        "rate_limiter",
        "LIMITER",
        "_rate_limiter",
        "RATE_LIMIT",
    ):
        obj = getattr(module, name, None)
        if obj is not None:
            candidates.append(obj)
    for obj in candidates:
        for method_name in ("reset", "clear", "clear_all", "reset_all"):
            method = getattr(obj, method_name, None)
            if callable(method):
                try:
                    method()
                except TypeError:
                    try:
                        method(None)  # type: ignore[misc]
                    except Exception:
                        pass
                except Exception:
                    pass
        for attr in (
            "_requests",
            "_hits",
            "_windows",
            "_buckets",
            "_store",
            "_counters",
            "_history",
            "hits",
            "windows",
            "storage",
            "buckets",
            "counters",
            "history",
        ):
            container = getattr(obj, attr, None)
            if isinstance(container, dict):
                try:
                    container.clear()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def db_engine(app):
    connection = importlib.import_module("src.db.connection")
    return connection.engine


@pytest.fixture(scope="session")
def schema(app, db_engine):
    """Create the schema once for the whole session (tests then reset data)."""
    connection = importlib.import_module("src.db.connection")
    base = connection.Base
    try:
        initialise = getattr(connection, "init_db", None)
        if callable(initialise):
            initialise()
        else:  # pragma: no cover - alternative implementation
            base.metadata.create_all(bind=db_engine)
    except Exception:  # pragma: no cover - fall back to metadata
        base.metadata.create_all(bind=db_engine)
    yield


@pytest.fixture(autouse=True)
def clean_db(schema, db_engine):
    """Ensure every test starts with empty tables and a clean rate limiter."""
    connection = importlib.import_module("src.db.connection")
    base = connection.Base
    base.metadata.drop_all(bind=db_engine)
    base.metadata.create_all(bind=db_engine)
    reset_rate_limiter()
    yield


@pytest.fixture
def db():
    """A SQLAlchemy session for direct database verification in tests."""
    connection = importlib.import_module("src.db.connection")
    session = connection.SessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(app):
    """Synchronous ASGI test client with lifespan executed once per session."""
    from fastapi.testclient import TestClient

    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Auth fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def register_user(client):
    """Factory: register a farmer and return ``(user_dict, token)``."""

    def _register(
        email: Optional[str] = None,
        password: str = DEFAULT_PASSWORD,
        expect_status: int = 201,
        **profile_fields: Any,
    ) -> Tuple[Dict[str, Any], str]:
        payload: Dict[str, Any] = {
            "email": email or unique_email(),
            "password": password,
            "display_name": profile_fields.pop("display_name", "Test Farmer"),
        }
        payload.setdefault("phone", unique_phone())
        payload.update(profile_fields)
        response = client.post(f"{API}/auth/register", json=payload)
        assert response.status_code == expect_status, (
            f"POST {API}/auth/register -> {response.status_code}, "
            f"expected {expect_status}. Body: {body_preview(response)}"
        )
        if expect_status >= 400:
            return {}, ""
        data = response.json()
        assert "token" in data and "user" in data, f"unexpected register body: {data!r}"
        return data["user"], data["token"]

    return _register


@pytest.fixture
def farmer(register_user) -> Tuple[Dict[str, Any], str]:
    """A registered farmer plus their JWT."""
    return register_user()


@pytest.fixture
def auth_headers():
    """Factory: build Bearer auth headers from a token."""

    def _headers(token: str) -> Dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    return _headers


@pytest.fixture
def set_role(db):
    """Directly set a user's role via the ORM (used to bootstrap admins)."""

    def _set(user_id: str, role: str) -> None:
        user_model = model_by_tablename("users")
        row = db.query(user_model).filter(user_model.user_id == user_id).one()
        row.role = role
        db.commit()
        db.refresh(row)

    return _set


@pytest.fixture
def admin(client, register_user, set_role) -> Tuple[Dict[str, Any], str]:
    """A registered admin with a fresh token issued after the role change."""
    user, _token = register_user(email=unique_email("admin"))
    set_role(user["user_id"], "admin")
    response = client.post(
        f"{API}/auth/login",
        json={"email": user["email"], "password": DEFAULT_PASSWORD},
    )
    assert response.status_code == 200, body_preview(response)
    return user, response.json()["token"]


@pytest.fixture
def login(client):
    """Factory: log in and return the raw response."""

    def _login(email: str, password: str):
        return client.post(f"{API}/auth/login", json={"email": email, "password": password})

    return _login


# ---------------------------------------------------------------------------
# Error-envelope assertion helper (spec §3)
# ---------------------------------------------------------------------------
@pytest.fixture
def expect_error():
    """Assert a response uses the spec error envelope and request-id header."""

    def _check(response, status: Optional[int] = None, code: Optional[str] = None) -> Dict[str, Any]:
        if status is not None:
            assert response.status_code == status, (
                f"expected HTTP {status}, got {response.status_code}. Body: {body_preview(response)}"
            )
        request_id_header = response.headers.get("X-Request-ID")
        assert request_id_header, "missing X-Request-ID response header on an error response"
        try:
            body = response.json()
        except Exception:  # pragma: no cover - defensive
            raise AssertionError(f"error response is not JSON: {body_preview(response)}") from None
        assert isinstance(body, dict) and set(body.keys()) == {"error"}, (
            f"expected top-level 'error' envelope, got keys {list(body.keys())}: {body!r}"
        )
        error = body["error"]
        assert isinstance(error, dict), f"'error' must be an object, got {type(error)!r}"
        message = error.get("message")
        assert isinstance(message, str) and message.strip(), f"error.message must be a non-empty string: {error!r}"
        request_id = error.get("request_id")
        assert isinstance(request_id, str) and request_id.strip(), f"error.request_id missing: {error!r}"
        if code is not None:
            assert error.get("code") == code, f"expected error.code={code!r}, got {error.get('code')!r} ({error!r})"
        else:
            assert isinstance(error.get("code"), str) and error["code"].strip(), (
                f"error.code must be a non-empty string: {error!r}"
            )
        return error

    return _check


# ---------------------------------------------------------------------------
# OTP helpers (spec §3 #4/#5)
# ---------------------------------------------------------------------------
def _patch_otp_generator(monkeypatch: pytest.MonkeyPatch, code: str) -> bool:
    """Force the OTP generator to emit ``code``; returns True if a known hook was patched."""
    patched = False
    candidate_modules = ("src.services.auth", "src.services.otp", "src.services.otp_service", "src.core.otp")
    candidate_names = (
        "generate_otp",
        "_generate_otp",
        "_new_otp",
        "new_otp",
        "gen_otp",
        "_create_otp_code",
        "create_otp_code",
        "generate_code",
        "_generate_code",
    )
    for module_name in candidate_modules:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        for name in candidate_names:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, lambda *args, _c=code, **kwargs: _c)
                patched = True

    # Lowest-level fallback: deterministic secrets.
    try:
        import secrets as secrets_module

        monkeypatch.setattr(
            secrets_module,
            "randbelow",
            lambda n: int(code) % max(int(n), 1),
        )
        digits = iter(code * 8)

        def deterministic_choice(sequence):
            try:
                first = next(digits)
            except StopIteration:  # pragma: no cover - exhausted
                return sequence[0]
            if sequence and str(sequence[0]).isdigit():
                return first
            return sequence[0]

        monkeypatch.setattr(secrets_module, "choice", deterministic_choice)
    except Exception:  # pragma: no cover - defensive
        pass
    return patched


def _extract_otp_from_caplog(records: Iterable[logging.LogRecord]) -> Optional[str]:
    """Recover the OTP from server-side debug logs (OTP_DEBUG_LOG=true in tests)."""
    for record in records:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive
            continue
        match = re.search(r"\b(\d{6})\b", message)
        if match:
            return match.group(1)
    return None


@pytest.fixture
def otp(client, monkeypatch, caplog):
    """Factory: send an OTP and return ``{"phone","code","response"}``.

    The generator is monkeypatched to a known code; when the implementation
    generates the code elsewhere the server-side debug log is used instead.
    """
    caplog.set_level(logging.DEBUG)

    def _send(phone: Optional[str] = None, code: str = "123456") -> Dict[str, Any]:
        phone = phone or unique_phone()
        _patch_otp_generator(monkeypatch, code)
        caplog.clear()
        response = client.post(f"{API}/auth/send-otp", json={"phone": phone})
        logged = _extract_otp_from_caplog(caplog.records)
        resolved = logged or code
        return {"phone": phone, "code": resolved, "response": response}

    return _send


@pytest.fixture
def otp_row(db):
    """Fetch the latest persisted OTP row for a phone number (spec §4)."""

    def _get(phone: str):
        otp_model = model_by_tablename("otp_codes")
        return (
            db.query(otp_model)
            .filter(otp_model.phone == phone)
            .order_by(otp_model.id.desc())
            .first()
        )

    return _get


@pytest.fixture
def expire_otp(db):
    """Backdate an OTP's ``expires_at`` so expiry behaviour can be tested."""

    def _expire(phone: str) -> None:
        otp_model = model_by_tablename("otp_codes")
        past = datetime.now(timezone.utc) - timedelta(minutes=10)
        db.query(otp_model).filter(otp_model.phone == phone).update({"expires_at": past})
        db.commit()

    return _expire


# ---------------------------------------------------------------------------
# Isolated subprocess helper (for behaviour that depends on startup env)
# ---------------------------------------------------------------------------
_ISOLATED_BOOTSTRAP = r'''
import json
import os
from fastapi.testclient import TestClient
import src.app as app_module
from src.db.connection import init_db
try:
    init_db()
except Exception:
    pass
client = TestClient(app_module.app, raise_server_exceptions=False)
results = {}
'''


@pytest.fixture(scope="session")
def isolated_app(project_root):
    """Run a small script against a *freshly booted* app in a child process.

    Used for settings that are read once at import/startup time
    (``ALLOW_DEMO``, ``RATE_LIMIT_ENABLED``) so the test exercises real startup
    behaviour instead of monkeypatching cached configuration.
    """

    def _run(body: str, env_extra: Optional[Dict[str, str]] = None, timeout: int = 150) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["DATABASE_URL"] = (
            "sqlite:///" + (Path(tempfile.mkdtemp(prefix="fg-isolated-")) / "test.db").as_posix()
        )
        env.update(env_extra or {})
        script = _ISOLATED_BOOTSTRAP + "\n" + body
        return subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            env=env,
            timeout=timeout,
        )

    return _run


@pytest.fixture(scope="session")
def isolated_json(isolated_app):
    """Like ``isolated_app`` but parses the ``__RESULT__`` JSON line."""

    def _run_json(body: str, env_extra: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        process = isolated_app(body, env_extra)
        if process.returncode != 0:
            raise AssertionError(
                "isolated app subprocess failed\n"
                f"STDOUT tail:\n{process.stdout[-4000:]}\nSTDERR tail:\n{process.stderr[-4000:]}"
            )
        for line in process.stdout.splitlines():
            if line.startswith("__RESULT__"):
                return json.loads(line[len("__RESULT__") :])
        raise AssertionError(
            "isolated app produced no __RESULT__ line\n"
            f"STDOUT tail:\n{process.stdout[-4000:]}\nSTDERR tail:\n{process.stderr[-4000:]}"
        )

    return _run_json
