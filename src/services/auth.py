"""Authentication, authorization and OTP service.

- Passwords: bcrypt (72-byte safe truncation, as required by the algorithm).
- Tokens: HS256 JWT with ``sub``/``role``/``iat``/``exp``/``iss``/``aud``.
- OTP: 6-digit code generated with ``secrets``, stored as an HMAC-SHA256 hash,
  5-minute TTL, 5 attempts, single use, 60-second resend cooldown.

The JWT secret and OTP pepper are read from configuration.  Development may
fall back to an ephemeral random secret (warned); production refuses to boot
without a strong ``JWT_SECRET_KEY``.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import secrets
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from typing import Optional

import bcrypt
import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.core.config import JWT_AUDIENCE, JWT_ISSUER, get_settings
from src.core.errors import APIError
from src.db import crud
from src.db.connection import get_db
from src.db.models import OtpCode, User
from src.utils.time import db_now, utc_now

logger = logging.getLogger(__name__)

ALGORITHM = "HS256"
OTP_TTL_MINUTES = 5
OTP_MAX_ATTEMPTS = 5
OTP_RESEND_COOLDOWN_SECONDS = 60
OTP_LENGTH = 6

#: Consecutive failed password logins before the account is temporarily locked.
MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15

bearer_scheme = HTTPBearer(auto_error=False)

_PHONE_SANITIZER = re.compile(r"[^0-9+]")


# ---------------------------------------------------------------------------
# Password helpers
# ---------------------------------------------------------------------------

def hash_password(plain: str) -> str:
    """Hash a plaintext password with bcrypt (max 72 bytes by algorithm)."""
    password = (plain or "").encode("utf-8")[:72]
    return bcrypt.hashpw(password, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str | None) -> bool:
    if not plain or not hashed:
        return False
    try:
        return bcrypt.checkpw(plain.encode("utf-8")[:72], hashed.encode("utf-8"))
    except (ValueError, TypeError):
        return False


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """A throw-away bcrypt hash used to equalise timing for unknown accounts."""
    return hash_password(secrets.token_urlsafe(24))


def password_problem(password: str) -> str | None:
    """Return a human-readable policy violation, or ``None`` when acceptable."""
    value = password or ""
    if len(value) < 8:
        return "Password must be at least 8 characters"
    if len(value) > 128:
        return "Password must be at most 128 characters"
    if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
        return "Password must contain at least one letter and one digit"
    return None


# ---------------------------------------------------------------------------
# Login with brute-force protection
# ---------------------------------------------------------------------------

def authenticate_user(db: Session, email: str, password: str) -> tuple[User | None, str, int]:
    """Check an email/password pair.

    Returns ``(user, reason, retry_after_seconds)`` where reason is one of
    ``ok``, ``invalid``, ``inactive`` or ``locked``. Five consecutive failures
    lock the account for 15 minutes; a successful login clears the counter.
    """
    user = crud.get_user_by_email(db, email)
    if user is None:
        # Compare against a dummy hash so a missing account is not faster.
        verify_password(password, _dummy_password_hash())
        return None, "invalid", 0

    now = db_now()
    if user.locked_until is not None and user.locked_until > now:
        retry_after = max(1, int((user.locked_until - now).total_seconds()))
        return None, "locked", retry_after

    if not verify_password(password, user.password_hash):
        attempts = int(user.failed_login_attempts or 0) + 1
        if attempts >= MAX_FAILED_LOGINS:
            user.failed_login_attempts = 0
            user.locked_until = now + timedelta(minutes=LOCKOUT_MINUTES)
            db.commit()
            logger.warning("Locked account %s after %s failed logins", user.user_id, MAX_FAILED_LOGINS)
            return None, "locked", LOCKOUT_MINUTES * 60
        user.failed_login_attempts = attempts
        db.commit()
        return None, "invalid", 0

    if not user.is_active:
        return None, "inactive", 0

    if user.failed_login_attempts or user.locked_until is not None:
        user.failed_login_attempts = 0
        user.locked_until = None
        db.commit()
    return user, "ok", 0


def change_password(db: Session, user: User, current_password: str, new_password: str) -> User:
    """Replace the password after checking the current one; revokes old tokens."""
    if not verify_password(current_password, user.password_hash):
        raise APIError(400, "validation_error", "Your current password is incorrect.")
    problem = password_problem(new_password)
    if problem:
        raise APIError(422, "validation_error", problem)
    if verify_password(new_password, user.password_hash):
        raise APIError(422, "validation_error", "Choose a password you have not used before.")
    user.password_hash = hash_password(new_password)
    user.token_version = int(user.token_version or 0) + 1
    user.failed_login_attempts = 0
    user.locked_until = None
    db.commit()
    db.refresh(user)
    logger.info("Password changed for user %s", user.user_id)
    return user


def reset_password_with_otp(db: Session, phone: str, code: str, new_password: str) -> User:
    """Set a new password after a valid phone OTP; revokes old tokens."""
    problem = password_problem(new_password)
    if problem:
        raise APIError(422, "validation_error", problem)
    user, reason = verify_otp(db, phone, code)
    if user is None:
        raise APIError(401, "unauthorized", "Invalid or expired OTP.")
    user.password_hash = hash_password(new_password)
    user.token_version = int(user.token_version or 0) + 1
    user.failed_login_attempts = 0
    user.locked_until = None
    db.commit()
    db.refresh(user)
    logger.info("Password reset for user %s", user.user_id)
    return user


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------

def create_access_token(user_id: str, role: str = "farmer", extra: dict | None = None) -> str:
    """Create a signed access token valid for ``JWT_EXPIRE_MINUTES``."""
    settings = get_settings()
    now = utc_now()
    payload = {
        "sub": str(user_id),
        "role": role,
        "ver": int(extra.get("ver", 0)) if extra else 0,
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
        "iss": JWT_ISSUER,
        "aud": JWT_AUDIENCE,
    }
    if extra:
        payload.update(extra)
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=ALGORITHM)


def decode_token(token: str) -> dict:
    """Decode and verify a JWT. Raises ``jwt.InvalidTokenError`` subclasses."""
    settings = get_settings()
    return jwt.decode(
        token,
        settings.jwt_secret_key,
        algorithms=[ALGORITHM],
        audience=JWT_AUDIENCE,
        issuer=JWT_ISSUER,
        options={"require": ["exp", "iat", "sub", "iss", "aud"]},
    )


# ---------------------------------------------------------------------------
# FastAPI dependencies
# ---------------------------------------------------------------------------

def _unauthorized(message: str) -> APIError:
    return APIError(
        401,
        "unauthorized",
        message,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Optional[User]:
    """Return the authenticated active user, or ``None`` when no token was sent.

    An invalid/expired token always raises 401 — it is never silently treated
    as anonymous.
    """
    if credentials is None:
        return None
    token = credentials.credentials
    # Supabase issues its own tokens; the local JWT flow stays for dev/offline.
    from src.services import supabase_auth

    if supabase_auth.is_supabase_token(token):
        return supabase_auth.authenticate(db, token)
    try:
        payload = decode_token(token)
    except jwt.ExpiredSignatureError as exc:
        raise _unauthorized("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid token") from exc

    user_id = payload.get("sub")
    if not user_id:
        raise _unauthorized("Invalid token")
    user = crud.get_user(db, str(user_id))
    if user is None:
        raise _unauthorized("Invalid token")
    # A token issued before a password change, role change or logout is stale.
    if int(payload.get("ver", 0)) != int(user.token_version or 0):
        raise _unauthorized("Session has ended. Please sign in again.")
    if not user.is_active:
        raise _unauthorized("Account is disabled")
    return user


async def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    """Strict dependency: raises 401 when unauthenticated."""
    if user is None:
        raise _unauthorized("Authentication required")
    return user


def require_role(*allowed_roles: str):
    """Dependency factory requiring one of the exact given roles."""

    async def _check_role(user: User = Depends(require_user)) -> User:
        if user.role not in allowed_roles:
            raise APIError(403, "forbidden", "You do not have permission to perform this action.")
        return user

    return _check_role


# ---------------------------------------------------------------------------
# OTP service
# ---------------------------------------------------------------------------

def normalize_phone(phone: str) -> str:
    """Normalise a phone number for storage/comparison."""
    return _PHONE_SANITIZER.sub("", (phone or "").strip())


def _otp_pepper() -> str:
    # Reuse the JWT secret as the HMAC pepper; it is already secret+validated.
    return get_settings().jwt_secret_key


def hash_otp(phone: str, code: str) -> str:
    message = f"{phone}:{code}".encode("utf-8")
    return hmac.new(_otp_pepper().encode("utf-8"), message, hashlib.sha256).hexdigest()


def generate_otp_code() -> str:
    return f"{secrets.randbelow(10 ** OTP_LENGTH):0{OTP_LENGTH}d}"


@dataclass(frozen=True)
class OtpIssueResult:
    sent: bool
    retry_after: int = 0
    code: str | None = None


def issue_otp(db: Session, phone: str) -> OtpIssueResult:
    """Create a new OTP unless a resend cooldown is still active."""
    normalized = normalize_phone(phone)
    if not normalized:
        return OtpIssueResult(sent=False)

    latest = crud.latest_otp(db, normalized)
    if latest is not None and latest.created_at is not None:
        elapsed = (db_now() - latest.created_at).total_seconds()
        if elapsed < OTP_RESEND_COOLDOWN_SECONDS:
            return OtpIssueResult(
                sent=False,
                retry_after=max(1, int(OTP_RESEND_COOLDOWN_SECONDS - elapsed)),
            )

    code = generate_otp_code()
    crud.create_otp(
        db,
        phone=normalized,
        code_hash=hash_otp(normalized, code),
        expires_at=db_now() + timedelta(minutes=OTP_TTL_MINUTES),
    )
    return OtpIssueResult(sent=True, code=code)


def verify_otp(db: Session, phone: str, code: str) -> tuple[User | None, str]:
    """Verify an OTP. Returns ``(user, reason)``; reason is "ok" on success."""
    normalized = normalize_phone(phone)
    record: OtpCode | None = crud.latest_otp(db, normalized)
    if record is None:
        return None, "missing"
    if record.consumed_at is not None:
        return None, "used"
    if record.expires_at <= db_now():
        record.consumed_at = db_now()
        db.commit()
        return None, "expired"
    if (record.attempts or 0) >= OTP_MAX_ATTEMPTS:
        record.consumed_at = db_now()
        db.commit()
        return None, "locked"

    expected = hash_otp(normalized, (code or "").strip())
    if not hmac.compare_digest(record.code_hash, expected):
        record.attempts = (record.attempts or 0) + 1
        if record.attempts >= OTP_MAX_ATTEMPTS:
            record.consumed_at = db_now()
        db.commit()
        return None, "invalid"

    record.consumed_at = db_now()
    db.commit()

    user = crud.get_user_by_phone(db, normalized)
    if user is None:
        user = crud.create_registered_user(
            db,
            user_id=secrets.token_hex(16),
            email=None,
            display_name=f"Farmer {normalized[-4:]}",
            password_hash=None,
            phone=normalized,
            language="en",
        )
    if not user.is_active:
        return None, "inactive"
    return user, "ok"


# ---------------------------------------------------------------------------
# Demo account
# ---------------------------------------------------------------------------

DEMO_EMAIL = "demo@farmgenius.local"


def get_or_create_demo_user(db: Session) -> User:
    """Return the shared demo farmer, creating it on first use."""
    user = crud.get_user_by_email(db, DEMO_EMAIL)
    if user is not None:
        if not user.is_active:
            user.is_active = True
            db.commit()
        return user
    return crud.create_registered_user(
        db,
        user_id=secrets.token_hex(16),
        email=DEMO_EMAIL,
        display_name="Demo Farmer",
        password_hash=hash_password(secrets.token_urlsafe(32)),
        phone=None,
        district="Pune",
        state="Maharashtra",
        farm_size_acres=2.5,
        soil_type="loam",
        primary_crops=["Tomato", "Wheat"],
        language="en",
    )
