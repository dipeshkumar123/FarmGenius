"""UTC time helpers.

The database stores naive UTC datetimes (portable across SQLite/Postgres);
the API always renders ISO-8601 UTC with a trailing ``Z``.
"""

from __future__ import annotations

from datetime import datetime, timezone


def utc_now() -> datetime:
    """Timezone-aware current UTC time (JWT claims, ISO output)."""
    return datetime.now(timezone.utc)


def db_now() -> datetime:
    """Naive UTC timestamp for database columns."""
    return utc_now().replace(tzinfo=None)


def to_iso_z(value: datetime | None) -> str | None:
    """Render a datetime as ISO-8601 UTC with a trailing ``Z``."""
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")
