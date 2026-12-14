"""Database engine/session setup.

- PostgreSQL (production) via ``DATABASE_URL`` with configurable pool sizing.
- SQLite (development/tests) with ``foreign_keys``/``busy_timeout`` pragmas.

``init_db()`` exists for tests and local development only; production schema
management is handled by Alembic (``alembic upgrade head`` in the container
entrypoint).
"""

from __future__ import annotations

import logging

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.core.config import get_settings

logger = logging.getLogger(__name__)

_settings = get_settings()
DATABASE_URL: str = _settings.database_url

_IS_SQLITE = DATABASE_URL.startswith("sqlite")

_engine_kwargs: dict = {"pool_pre_ping": True, "future": True}
if _IS_SQLITE:
    _engine_kwargs["connect_args"] = {"check_same_thread": False}
    _engine_kwargs.pop("pool_pre_ping")
else:
    _engine_kwargs.update(
        pool_size=_settings.db_pool_size,
        max_overflow=_settings.db_max_overflow,
        pool_recycle=1800,
    )

engine: Engine = create_engine(DATABASE_URL, **_engine_kwargs)


if _IS_SQLITE:

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, connection_record):  # noqa: ANN001
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA journal_mode=WAL")
        finally:
            cursor.close()


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    bind=engine,
)

Base = declarative_base()


def get_db():
    """Yield a database session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create missing tables (tests/dev only; production uses Alembic)."""
    from src.db import models  # noqa: F401 - register mappers

    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created/verified (init_db)")


def check_db_health() -> bool:
    """Return True when the database answers a trivial query."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - health checks must not raise
        logger.exception("Database health check failed")
        return False
