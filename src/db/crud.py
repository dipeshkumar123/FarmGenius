"""CRUD helpers for FarmGenius.

All functions take an explicit SQLAlchemy ``Session``.  List queries are always
bounded by the caller (the HTTP layer validates the 1..100/offset bounds).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from sqlalchemy import desc, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.models import (
    ROLE_FARMER,
    VALID_ROLES,
    Alert,
    ChatHistory,
    OtpCode,
    QueryLog,
    User,
)
from src.utils.time import db_now, to_iso_z

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

def get_user(db: Session, user_id: str) -> User | None:
    return db.query(User).filter(User.user_id == user_id).first()


def get_user_by_email(db: Session, email: str) -> User | None:
    if not email:
        return None
    return db.query(User).filter(func.lower(User.email) == email.strip().lower()).first()


def get_user_by_phone(db: Session, phone: str) -> User | None:
    if not phone:
        return None
    return db.query(User).filter(User.phone == phone.strip()).first()


def get_user_by_supabase_id(db: Session, supabase_user_id: str) -> User | None:
    if not supabase_user_id:
        return None
    return db.query(User).filter(User.supabase_user_id == supabase_user_id).first()


def link_supabase_user(db: Session, user_id: str, supabase_user_id: str) -> User | None:
    """Attach a Supabase identity to an existing profile (or return None on clash)."""
    user = get_user(db, user_id)
    if user is None:
        return None
    user.supabase_user_id = supabase_user_id
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        return None
    db.refresh(user)
    return user


def create_registered_user(
    db: Session,
    *,
    user_id: str,
    email: str | None,
    display_name: str | None,
    password_hash: str | None,
    role: str = ROLE_FARMER,
    phone: str | None = None,
    district: str | None = None,
    state: str | None = None,
    farm_size_acres: float | None = None,
    soil_type: str | None = None,
    primary_crops: list | None = None,
    language: str = "en",
) -> User:
    """Persist a new user. Caller is responsible for uniqueness checks."""
    now = db_now()
    user = User(
        user_id=user_id,
        email=(email.strip().lower() if email else None),
        display_name=display_name,
        password_hash=password_hash,
        role=role if role in VALID_ROLES else ROLE_FARMER,
        phone=phone,
        district=district,
        state=state,
        farm_size_acres=farm_size_acres,
        soil_type=soil_type,
        primary_crops=primary_crops or [],
        language=language or "en",
        preferences={},
        created_at=now,
        last_active=now,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    logger.info("Registered user %s", user_id)
    return user


def set_token_version(db: Session, user_id: str, version: int) -> User | None:
    """Set the session version, invalidating every token issued before it."""
    user = get_user(db, user_id)
    if user is None:
        return None
    user.token_version = int(version)
    db.commit()
    db.refresh(user)
    return user


def revoke_user_sessions(db: Session, user_id: str) -> User | None:
    """Invalidate every existing token for the user."""
    user = get_user(db, user_id)
    if user is None:
        return None
    user.token_version = int(user.token_version or 0) + 1
    db.commit()
    db.refresh(user)
    logger.info("Revoked sessions for user %s (version %s)", user_id, user.token_version)
    return user


def set_user_active(db: Session, user_id: str, active: bool) -> User | None:
    user = get_user(db, user_id)
    if user is None:
        return None
    user.is_active = bool(active)
    user.token_version = int(user.token_version or 0) + 1
    db.commit()
    db.refresh(user)
    logger.info("Set user %s active=%s", user_id, active)
    return user


def count_active_admins(db: Session, *, exclude_user_id: str | None = None) -> int:
    query = db.query(User).filter(User.role == "admin", User.is_active.is_(True))
    if exclude_user_id:
        query = query.filter(User.user_id != exclude_user_id)
    return int(query.count())


def update_user_profile(db: Session, user_id: str, fields: dict[str, Any]) -> User | None:
    """Apply a whitelisted subset of profile fields to a user."""
    user = get_user(db, user_id)
    if user is None:
        return None
    editable = {
        "display_name",
        "phone",
        "district",
        "state",
        "farm_size_acres",
        "soil_type",
        "primary_crops",
        "language",
        "preferences",
        "farm_coordinates",
    }
    for key, value in fields.items():
        if key in editable and value is not None:
            setattr(user, key, value)
    user.last_active = db_now()
    db.commit()
    db.refresh(user)
    return user


def update_user_role(db: Session, user_id: str, new_role: str) -> User | None:
    if new_role not in VALID_ROLES:
        return None
    user = get_user(db, user_id)
    if user is None:
        return None
    if user.role != new_role:
        # Old tokens carry the old role; revoke them.
        user.token_version = int(user.token_version or 0) + 1
    user.role = new_role
    user.last_active = db_now()
    db.commit()
    db.refresh(user)
    logger.info("Updated role for user %s to %s", user_id, new_role)
    return user


def deactivate_user(db: Session, user_id: str) -> User | None:
    return set_user_active(db, user_id, False)


def delete_user(db: Session, user_id: str) -> bool:
    """Permanently delete the account and its related rows."""
    user = get_user(db, user_id)
    if user is None:
        return False
    phone = user.phone
    db.delete(user)
    if phone:
        db.query(OtpCode).filter(OtpCode.phone == phone).delete()
    db.commit()
    logger.info("Deleted user %s", user_id)
    return True


def touch_user(db: Session, user_id: str) -> None:
    user = get_user(db, user_id)
    if user is not None:
        user.last_active = db_now()
        db.commit()


def list_users(
    db: Session,
    *,
    limit: int = 50,
    offset: int = 0,
    role: str | None = None,
    is_active: bool | None = None,
    search: str | None = None,
) -> tuple[list[User], int]:
    """Return a bounded, filterable page of users plus the total count."""
    query = db.query(User)
    if role:
        query = query.filter(User.role == role)
    if is_active is not None:
        query = query.filter(User.is_active.is_(bool(is_active)))
    term = (search or "").strip()
    if term:
        like = f"%{term.lower()}%"
        query = query.filter(
            func.lower(User.email).like(like)
            | func.lower(User.display_name).like(like)
            | User.phone.like(like)
        )
    total = query.count()
    users = query.order_by(desc(User.created_at)).offset(offset).limit(limit).all()
    return users, total


def update_user_preferences(db: Session, user_id: str, preferences: dict[str, Any]) -> User | None:
    """Merge preferences and mirror the language onto the user row."""
    user = get_user(db, user_id)
    if user is None:
        return None
    merged = dict(user.preferences or {})
    merged.update(preferences)
    user.preferences = merged
    if preferences.get("language"):
        user.language = str(preferences["language"])[:10]
    user.last_active = db_now()
    db.commit()
    db.refresh(user)
    return user


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

def add_chat_entry(
    db: Session,
    *,
    user_id: str,
    query: str,
    response: str,
    intent: str | None = None,
    confidence: float | None = None,
    source: str | None = None,
) -> ChatHistory:
    entry = ChatHistory(
        user_id=user_id,
        query=query,
        response=response,
        intent=intent,
        confidence=confidence,
        source=source,
        timestamp=db_now(),
    )
    db.add(entry)
    user = get_user(db, user_id)
    if user is not None:
        user.last_active = db_now()
    db.commit()
    db.refresh(entry)
    return entry


def get_chat_history(db: Session, user_id: str, *, limit: int = 20, offset: int = 0) -> list[ChatHistory]:
    return (
        db.query(ChatHistory)
        .filter(ChatHistory.user_id == user_id)
        .order_by(desc(ChatHistory.timestamp), desc(ChatHistory.id))
        .offset(offset)
        .limit(limit)
        .all()
    )


def count_chat_history(db: Session, user_id: str) -> int:
    return db.query(func.count(ChatHistory.id)).filter(ChatHistory.user_id == user_id).scalar() or 0


def clear_chat_history(db: Session, user_id: str) -> int:
    deleted = db.query(ChatHistory).filter(ChatHistory.user_id == user_id).delete()
    db.commit()
    return int(deleted or 0)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def get_user_statistics(db: Session, user_id: str) -> dict[str, Any]:
    """Activity statistics shape used by ``GET /my/stats``."""
    user = get_user(db, user_id)
    if user is None:
        return {
            "total_queries": 0,
            "queries_by_intent": {},
            "last_active": None,
            "created_at": None,
        }
    total = count_chat_history(db, user_id)
    intent_counts = (
        db.query(ChatHistory.intent, func.count(ChatHistory.id))
        .filter(ChatHistory.user_id == user_id)
        .group_by(ChatHistory.intent)
        .all()
    )
    by_intent = {(intent or "unknown"): int(count) for intent, count in intent_counts}
    return {
        "total_queries": int(total),
        "queries_by_intent": by_intent,
        "last_active": to_iso_z(user.last_active),
        "created_at": to_iso_z(user.created_at),
    }


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

def create_alert(db: Session, *, user_id: str, kind: str, payload: dict[str, Any]) -> Alert:
    alert = Alert(user_id=user_id, kind=kind, payload=payload, created_at=db_now())
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return alert


def list_alerts(db: Session, user_id: str, *, kind: str | None = None) -> list[Alert]:
    query = db.query(Alert).filter(Alert.user_id == user_id)
    if kind:
        query = query.filter(Alert.kind == kind)
    return query.order_by(desc(Alert.created_at), desc(Alert.id)).all()


def delete_alert(db: Session, *, user_id: str, alert_id: int) -> bool:
    deleted = db.query(Alert).filter(Alert.user_id == user_id, Alert.id == alert_id).delete()
    db.commit()
    return bool(deleted)


# ---------------------------------------------------------------------------
# OTP codes
# ---------------------------------------------------------------------------

def create_otp(db: Session, *, phone: str, code_hash: str, expires_at: datetime) -> OtpCode:
    otp = OtpCode(
        phone=phone,
        code_hash=code_hash,
        expires_at=expires_at,
        attempts=0,
        created_at=db_now(),
    )
    db.add(otp)
    db.commit()
    db.refresh(otp)
    return otp


def latest_otp(db: Session, phone: str) -> OtpCode | None:
    return (
        db.query(OtpCode)
        .filter(OtpCode.phone == phone)
        .order_by(desc(OtpCode.created_at), desc(OtpCode.id))
        .first()
    )


# ---------------------------------------------------------------------------
# Query log
# ---------------------------------------------------------------------------

def add_query_log(
    db: Session,
    *,
    user_id: str,
    query_type: str,
    query_text: str | None = None,
    response_summary: str | None = None,
    metadata: dict | None = None,
) -> QueryLog:
    entry = QueryLog(
        user_id=user_id,
        query_type=query_type,
        query_text=query_text,
        response_summary=response_summary,
        metadata_=metadata,
        timestamp=db_now(),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry
