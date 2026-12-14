"""Supabase Auth integration.

Supabase owns credentials, email verification, password reset emails and
session refresh. This API verifies the Supabase access token and links it to a
local profile row:

- asymmetric tokens (RS256/ES256) are checked locally against the project
  JWKS (cached by PyJWT) — no network call per request;
- legacy HS256 tokens are checked with ``SUPABASE_JWT_SECRET`` when set;
- a verified identity is mapped by ``users.supabase_user_id``. A profile with
  the same verified email is adopted once, so a farmer does not get a second
  empty account when the app moves to Supabase.

The local JWT flow stays available for development, offline use and the demo
account; ``get_current_user`` picks the flow from the token issuer.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import jwt
from jwt import PyJWKClient
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.core.errors import APIError
from src.db import crud
from src.db.models import User

logger = logging.getLogger(__name__)

_ASYMMETRIC_ALGS = {"RS256", "RS384", "RS512", "ES256", "ES384", "ES512"}
_REQUIRED_CLAIMS = ["exp", "sub"]


@dataclass(frozen=True)
class SupabaseIdentity:
    subject: str
    email: str | None
    phone: str | None
    display_name: str | None
    language: str | None
    district: str | None = None
    state: str | None = None
    farm_size_acres: float | None = None
    soil_type: str | None = None
    primary_crops: tuple[str, ...] = ()


def _unauthorized(message: str) -> APIError:
    return APIError(401, "unauthorized", message, headers={"WWW-Authenticate": "Bearer"})


def issuer_url() -> str:
    return f"{get_settings().supabase_url}/auth/v1"


def is_supabase_token(token: str) -> bool:
    """True when the token issuer is the configured Supabase project."""
    settings = get_settings()
    if not settings.supabase_url:
        return False
    try:
        claims = jwt.decode(
            token,
            options={
                "verify_signature": False,
                "verify_aud": False,
                "verify_exp": False,
            },
        )
    except jwt.InvalidTokenError:
        return False
    issuer = str(claims.get("iss") or "")
    return issuer.rstrip("/") == issuer_url()


@lru_cache(maxsize=4)
def _jwks_client(jwks_url: str) -> PyJWKClient:
    # PyJWKClient caches keys and refetches when a new ``kid`` appears.
    return PyJWKClient(jwks_url, cache_keys=True, lifespan=600)


def verify_token(token: str) -> dict[str, Any]:
    """Verify a Supabase access token; raise 401 when it is not valid."""
    settings = get_settings()
    if not settings.supabase_url:
        raise _unauthorized("Supabase sign-in is not configured.")
    try:
        header = jwt.get_unverified_header(token)
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid token") from exc

    algorithm = str(header.get("alg") or "")
    try:
        if algorithm == "HS256":
            if not settings.supabase_jwt_secret:
                raise _unauthorized("Invalid token")
            return jwt.decode(
                token,
                settings.supabase_jwt_secret,
                algorithms=["HS256"],
                audience="authenticated",
                issuer=issuer_url(),
                options={"require": _REQUIRED_CLAIMS},
            )
        if algorithm not in _ASYMMETRIC_ALGS:
            raise _unauthorized("Invalid token")
        signing_key = _jwks_client(
            f"{settings.supabase_url}/auth/v1/.well-known/jwks.json"
        ).get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=[algorithm],
            audience="authenticated",
            issuer=issuer_url(),
            options={"require": _REQUIRED_CLAIMS},
        )
    except APIError:
        raise
    except jwt.PyJWKClientError as exc:
        logger.warning("Supabase JWKS lookup failed: %s", exc)
        raise _unauthorized("Invalid token") from exc
    except jwt.InvalidTokenError as exc:
        raise _unauthorized("Invalid token") from exc


def _clean_text(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:limit] or None


def _clean_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number >= 0 else None


def _identity(claims: dict[str, Any]) -> SupabaseIdentity:
    metadata = claims.get("user_metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    display_name = metadata.get("display_name") or metadata.get("full_name")
    language = metadata.get("language")
    crops = metadata.get("primary_crops")
    if not isinstance(crops, list):
        crops = []
    return SupabaseIdentity(
        subject=str(claims.get("sub") or ""),
        email=(str(claims.get("email") or "").strip().lower() or None),
        phone=(
            str(claims.get("phone") or metadata.get("phone") or "").strip()
            or None
        ),
        display_name=_clean_text(display_name, 128),
        language=_clean_text(language, 10),
        district=_clean_text(metadata.get("district"), 128),
        state=_clean_text(metadata.get("state"), 128),
        farm_size_acres=_clean_float(metadata.get("farm_size_acres")),
        soil_type=_clean_text(metadata.get("soil_type"), 64),
        primary_crops=tuple(str(crop).strip()[:64] for crop in crops if str(crop).strip()),
    )


def provision_user(db: Session, identity: SupabaseIdentity) -> User:
    """Return the profile for a Supabase identity, creating or adopting it."""
    user = crud.get_user_by_supabase_id(db, identity.subject)
    if user is None:
        # Adopt an existing local profile with the same verified email so the
        # farmer keeps their history, alerts and role.
        if identity.email:
            user = crud.get_user_by_email(db, identity.email)
        if user is None:
            # The sign-up form sends farm details as Supabase metadata; apply
            # them once, so the new profile is complete on first sign-in.
            phone = identity.phone
            if phone and crud.get_user_by_phone(db, phone) is not None:
                phone = None
            user = crud.create_registered_user(
                db,
                user_id=str(uuid.uuid4()),
                email=identity.email,
                display_name=identity.display_name
                or (identity.email.split("@")[0] if identity.email else "Farmer"),
                password_hash=None,
                phone=phone,
                district=identity.district,
                state=identity.state,
                farm_size_acres=identity.farm_size_acres,
                soil_type=identity.soil_type,
                primary_crops=list(identity.primary_crops) or None,
                language=identity.language or "en",
            )
            logger.info("Provisioned Supabase user %s", user.user_id)
        linked = crud.link_supabase_user(db, user.user_id, identity.subject)
        if linked is None:
            user = crud.get_user_by_supabase_id(db, identity.subject)
            if user is None:
                raise APIError(409, "conflict", "This account is linked to another user.")
            return user
        user = linked

    if not user.is_active:
        raise _unauthorized("Account is disabled")
    return user


def authenticate(db: Session, token: str) -> User:
    """Verify a Supabase token and return the linked active profile."""
    claims = verify_token(token)
    identity = _identity(claims)
    if not identity.subject:
        raise _unauthorized("Invalid token")
    return provision_user(db, identity)


def delete_auth_user(supabase_user_id: str) -> bool:
    """Delete the Supabase Auth account (needs the service role key).

    Returns False when no service key is configured; the caller then keeps the
    profile disabled instead of silently pretending the identity is gone.
    """
    settings = get_settings()
    if not settings.supabase_service_role_key or not settings.supabase_url:
        return False
    import requests

    try:
        response = requests.delete(
            f"{settings.supabase_url}/auth/v1/admin/users/{supabase_user_id}",
            headers={
                "apikey": settings.supabase_service_role_key,
                "Authorization": f"Bearer {settings.supabase_service_role_key}",
            },
            timeout=10,
        )
    except requests.RequestException:
        logger.warning("Could not delete Supabase user %s", supabase_user_id, exc_info=True)
        return False
    if response.status_code not in (200, 204):
        logger.warning(
            "Supabase user delete failed for %s: HTTP %s", supabase_user_id, response.status_code
        )
        return False
    return True
