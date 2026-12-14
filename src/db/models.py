"""SQLAlchemy ORM models for FarmGenius.

Tables:
  - users:        user profiles, RBAC role, farmer details and preferences
  - chat_history: per-user conversation log
  - query_log:    typed query log for analytics
  - otp_codes:    one-time login codes (hashed, single use, rate limited)
  - alerts:       user price/weather alert subscriptions

All timestamps are stored as naive UTC and rendered as ISO-8601 UTC ("Z").
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import relationship

from src.db.connection import Base
from src.utils.time import db_now, to_iso_z

# Allowed roles and their hierarchy (higher = more permissions).
ROLE_FARMER = "farmer"
ROLE_EXPERT = "expert"
ROLE_ADMIN = "admin"
VALID_ROLES = {ROLE_FARMER, ROLE_EXPERT, ROLE_ADMIN}
ROLE_HIERARCHY = {ROLE_FARMER: 0, ROLE_EXPERT: 1, ROLE_ADMIN: 2}


class User(Base):
    __tablename__ = "users"

    user_id = Column(String(128), primary_key=True, index=True)
    email = Column(String(256), unique=True, nullable=True, index=True)
    display_name = Column(String(128), nullable=True)
    password_hash = Column(String(256), nullable=True)  # nullable for OTP-only accounts

    role = Column(String(32), default=ROLE_FARMER, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)

    # Session revocation: every token carries the value it was issued with, and
    # a token whose version is stale is rejected. Bumped on password change,
    # role change, deactivation and explicit logout-all.
    # Supabase Auth identity linked to this profile. Legacy/local accounts have
    # NULL here; a Supabase sign-in adopts the matching email once.
    supabase_user_id = Column(String(64), unique=True, nullable=True, index=True)
    token_version = Column(Integer, default=0, nullable=False)
    # Brute-force protection: consecutive failed logins and a temporary lock.
    failed_login_attempts = Column(Integer, default=0, nullable=False)
    locked_until = Column(DateTime, nullable=True)

    phone = Column(String(20), nullable=True, unique=True, index=True)
    district = Column(String(128), nullable=True)
    state = Column(String(128), nullable=True)
    farm_size_acres = Column(Float, nullable=True)
    soil_type = Column(String(64), nullable=True)
    primary_crops = Column(JSON, default=list)
    farm_coordinates = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=db_now, nullable=False)
    last_active = Column(DateTime, default=db_now, nullable=False)
    preferences = Column(JSON, default=dict)
    language = Column(String(10), default="en")

    chat_history = relationship("ChatHistory", back_populates="user", cascade="all, delete-orphan")
    query_logs = relationship("QueryLog", back_populates="user", cascade="all, delete-orphan")
    alerts = relationship("Alert", back_populates="user", cascade="all, delete-orphan")

    def has_role(self, required_role: str) -> bool:
        """True when the user's role is at least ``required_role`` and active."""
        if not self.is_active:
            return False
        return ROLE_HIERARCHY.get(self.role, 0) >= ROLE_HIERARCHY.get(required_role, 0)

    def to_dict(self) -> dict:
        """Public representation — never includes ``password_hash``."""
        return {
            "user_id": self.user_id,
            "email": self.email,
            "display_name": self.display_name,
            "role": self.role,
            "is_active": self.is_active,
            "has_password": bool(self.password_hash),
            "auth_provider": "supabase" if self.supabase_user_id else "local",
            "phone": self.phone,
            "district": self.district,
            "state": self.state,
            "farm_size_acres": self.farm_size_acres,
            "soil_type": self.soil_type,
            "primary_crops": self.primary_crops or [],
            "farm_coordinates": self.farm_coordinates,
            "language": self.language or "en",
            "preferences": self.preferences or {},
            "created_at": to_iso_z(self.created_at),
            "last_active": to_iso_z(self.last_active),
        }


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(128), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False)
    query = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    intent = Column(String(64), nullable=True)
    confidence = Column(Float, nullable=True)
    source = Column(String(64), nullable=True)
    timestamp = Column(DateTime, default=db_now, nullable=False)

    user = relationship("User", back_populates="chat_history")

    def to_entry_dict(self) -> dict:
        """Shape used by ``GET /my/history`` (exact API contract)."""
        return {
            "id": self.id,
            "query": self.query,
            "response": self.response,
            "intent": self.intent,
            "confidence": self.confidence,
            "source": self.source,
            "timestamp": to_iso_z(self.timestamp),
        }

    def to_dict(self) -> dict:
        payload = self.to_entry_dict()
        payload["user_id"] = self.user_id
        return payload


class QueryLog(Base):
    __tablename__ = "query_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(128), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False)
    query_type = Column(String(32), nullable=False)
    query_text = Column(Text, nullable=True)
    response_summary = Column(Text, nullable=True)
    metadata_ = Column("metadata", JSON, nullable=True)
    timestamp = Column(DateTime, default=db_now, nullable=False)

    user = relationship("User", back_populates="query_logs")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "query_type": self.query_type,
            "query_text": self.query_text,
            "response_summary": self.response_summary,
            "metadata": self.metadata_,
            "timestamp": to_iso_z(self.timestamp),
        }


class OtpCode(Base):
    __tablename__ = "otp_codes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    phone = Column(String(20), nullable=False, index=True)
    code_hash = Column(String(128), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    attempts = Column(Integer, default=0, nullable=False)
    consumed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=db_now, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "phone": self.phone,
            "expires_at": to_iso_z(self.expires_at),
            "attempts": self.attempts,
            "consumed_at": to_iso_z(self.consumed_at),
            "created_at": to_iso_z(self.created_at),
        }


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(128), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False)
    kind = Column(String(16), nullable=False)  # "price" | "weather"
    payload = Column(JSON, default=dict)
    created_at = Column(DateTime, default=db_now, nullable=False)

    user = relationship("User", back_populates="alerts")

    def to_dict(self) -> dict:
        payload = dict(self.payload or {})
        payload.update(
            {
                "id": self.id,
                "kind": self.kind,
                "created_at": to_iso_z(self.created_at),
            }
        )
        return payload
