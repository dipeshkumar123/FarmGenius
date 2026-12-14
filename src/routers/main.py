"""HTTP layer for the FarmGenius API (docs/REMEDIATION_SPEC.md §3).

This module only validates, authenticates, calls a service and serializes.
ML/NLP services are resolved lazily through ``src.core.services`` so that
importing the app stays fast and a broken model cannot take the API down.

There are intentionally no legacy aliases here: the previous ``/api/query``,
``/api/history`` and ``/api/*/compat`` routes are gone.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.core.config import API_VERSION, allow_demo_enabled, get_settings
from src.core.errors import APIError
from src.core.services import (
    get_chatbot,
    get_crop_model,
    get_disease_model,
    get_language_model,
    get_price_model,
    get_weather_model,
)
from src.db import crud
from src.db.connection import check_db_health, get_db
from src.db.models import ROLE_ADMIN, User
from src.services import scheme_catalog
from src.services.auth import (
    authenticate_user,
    change_password,
    create_access_token,
    get_current_user,
    get_or_create_demo_user,
    hash_password,
    issue_otp,
    normalize_phone,
    require_role,
    require_user,
    reset_password_with_otp,
    verify_otp,
    verify_password,
)

logger = logging.getLogger(__name__)

router = APIRouter()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
_ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _auth_payload(user: User) -> dict[str, Any]:
    return {
        "token": create_access_token(user.user_id, role=user.role, extra={"ver": int(user.token_version or 0)}),
        "user": user.to_dict(),
    }


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    email: str
    password: str
    display_name: Optional[str] = Field(default=None, max_length=128)
    phone: Optional[str] = None
    district: Optional[str] = Field(default=None, max_length=128)
    state: Optional[str] = Field(default=None, max_length=128)
    farm_size_acres: Optional[float] = Field(default=None, ge=0)
    soil_type: Optional[str] = Field(default=None, max_length=64)
    primary_crops: Optional[list[str]] = None
    language: Optional[str] = Field(default="en", max_length=10)

    @field_validator("email")
    @classmethod
    def _valid_email(cls, value: str) -> str:
        value = (value or "").strip().lower()
        if not _EMAIL_RE.match(value):
            raise ValueError("Enter a valid email address")
        return value

    @field_validator("password")
    @classmethod
    def _strong_password(cls, value: str) -> str:
        if len(value or "") < 8:
            raise ValueError("Password must be at least 8 characters")
        if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
            raise ValueError("Password must contain at least one letter and one digit")
        return value

    @field_validator("phone")
    @classmethod
    def _valid_phone(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not str(value).strip():
            return None
        normalized = normalize_phone(value)
        if not (7 <= len(normalized.lstrip("+")) <= 15):
            raise ValueError("Enter a valid phone number")
        return normalized


class LoginRequest(BaseModel):
    email: str
    password: str


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class PasswordResetRequest(BaseModel):
    phone: str


class PasswordResetConfirmRequest(BaseModel):
    phone: str
    otp: str = Field(min_length=1, max_length=12)
    new_password: str = Field(min_length=1, max_length=128)


class DeleteAccountRequest(BaseModel):
    password: str = Field(min_length=1, max_length=128)


class SendOtpRequest(BaseModel):
    phone: str


class VerifyOtpRequest(BaseModel):
    phone: str
    otp: str


class ProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, max_length=128)
    phone: Optional[str] = None
    district: Optional[str] = Field(default=None, max_length=128)
    state: Optional[str] = Field(default=None, max_length=128)
    farm_size_acres: Optional[float] = Field(default=None, ge=0)
    soil_type: Optional[str] = Field(default=None, max_length=64)
    primary_crops: Optional[list[str]] = None
    language: Optional[str] = Field(default=None, max_length=10)

    @field_validator("phone")
    @classmethod
    def _valid_phone(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not str(value).strip():
            return None
        normalized = normalize_phone(value)
        if not (7 <= len(normalized.lstrip("+")) <= 15):
            raise ValueError("Enter a valid phone number")
        return normalized


class ChatTurn(BaseModel):
    """One earlier turn, so a follow-up like "what about the cost?" has context."""

    role: Literal["user", "bot", "assistant"]
    text: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    language: Optional[str] = Field(default="en", max_length=10)
    # Oldest first. Bounded so a long chat cannot grow the prompt without limit.
    history: list[ChatTurn] = Field(default_factory=list, max_length=8)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    language: Optional[str] = Field(default="en", max_length=10)


class SoilRequest(BaseModel):
    N: float = Field(ge=0, le=2000)
    P: float = Field(ge=0, le=2000)
    K: float = Field(ge=0, le=2000)
    ph: float = Field(ge=0, le=14)
    EC: Optional[float] = Field(default=0.0, ge=0, le=2000)
    S: Optional[float] = Field(default=0.0, ge=0, le=2000)
    Cu: Optional[float] = Field(default=0.0, ge=0, le=2000)
    Fe: Optional[float] = Field(default=0.0, ge=0, le=2000)
    Mn: Optional[float] = Field(default=0.0, ge=0, le=2000)
    Zn: Optional[float] = Field(default=0.0, ge=0, le=2000)
    B: Optional[float] = Field(default=0.0, ge=0, le=2000)


class PreferencesRequest(BaseModel):
    language: Optional[str] = Field(default=None, max_length=10)
    region: Optional[str] = Field(default=None, max_length=128)
    crops: Optional[list[str]] = None
    notifications_enabled: Optional[bool] = None


class PriceAlertRequest(BaseModel):
    commodity: str = Field(min_length=1, max_length=100)
    target_price: float = Field(gt=0)
    is_above: bool = True


class WeatherAlertRequest(BaseModel):
    location: str = Field(min_length=1, max_length=200)
    conditions: str = Field(min_length=1, max_length=200)


class RoleUpdateRequest(BaseModel):
    role: Literal["farmer", "expert", "admin"]


class UserStatusRequest(BaseModel):
    is_active: bool


class LanguageDetectRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    target_lang: str = Field(min_length=2, max_length=10)
    source_lang: Optional[str] = Field(default=None, max_length=10)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def _model_artifact(name: str) -> str:
    return "ok" if (PROJECT_ROOT / "models" / name).exists() else "error"


@router.get("/health", tags=["system"])
def health():
    """Dependency-aware health check; 503 only when the database is down."""
    from fastapi.responses import JSONResponse

    db_ok = check_db_health()
    models = {
        "crop": _model_artifact("crop_recommendation_model.pkl"),
        "disease": _model_artifact("disease_model.onnx"),
        "faq": _model_artifact("faq_embeddings.pkl"),
    }
    payload = {
        "status": "ok" if db_ok and all(v == "ok" for v in models.values()) else "degraded",
        "version": API_VERSION,
        "checks": {"db": "ok" if db_ok else "error", "models": models},
    }
    if not db_ok:
        return JSONResponse(status_code=503, content=payload)
    return payload


# ---------------------------------------------------------------------------
# Auth (#2–#8)
# ---------------------------------------------------------------------------

@router.post("/auth/register", status_code=201, tags=["auth"])
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    if get_settings().supabase_enabled:
        # One identity provider only: a second local row could reuse the same
        # email and split the farmer's history.
        raise APIError(
            409,
            "conflict",
            "Email accounts are managed by the sign-in service. Use the sign-in screen.",
        )
    email = body.email.strip().lower()
    if crud.get_user_by_email(db, email) is not None:
        raise APIError(409, "conflict", "This email is already registered.")

    phone = normalize_phone(body.phone) if body.phone else None
    if phone and crud.get_user_by_phone(db, phone) is not None:
        raise APIError(409, "conflict", "This phone number is already registered.")

    try:
        user = crud.create_registered_user(
            db,
            user_id=str(uuid.uuid4()),
            email=email,
            display_name=body.display_name or email.split("@")[0],
            password_hash=hash_password(body.password),
            phone=phone,
            district=body.district,
            state=body.state,
            farm_size_acres=body.farm_size_acres,
            soil_type=body.soil_type,
            primary_crops=body.primary_crops,
            language=body.language or "en",
        )
    except IntegrityError as exc:
        # Two concurrent registrations can pass the pre-checks; the unique
        # constraint is the real guard and must surface as 409, not 500.
        db.rollback()
        raise APIError(409, "conflict", "This email or phone number is already registered.") from exc
    return _auth_payload(user)


@router.post("/auth/login", tags=["auth"])
def login(body: LoginRequest, db: Session = Depends(get_db)):
    if get_settings().supabase_enabled:
        raise APIError(
            409,
            "conflict",
            "Email sign-in is managed by the sign-in service. Use the sign-in screen.",
        )
    user, reason, retry_after = authenticate_user(db, body.email, body.password)
    if user is None:
        if reason == "locked":
            raise APIError(
                429,
                "account_locked",
                f"Too many failed attempts. Try again in {max(1, retry_after // 60)} minutes.",
                headers={"Retry-After": str(retry_after)},
            )
        if reason == "inactive":
            raise APIError(401, "unauthorized", "Account is disabled.")
        raise APIError(401, "unauthorized", "Invalid email or password.")
    crud.touch_user(db, user.user_id)
    return _auth_payload(user)


@router.post("/auth/send-otp", tags=["auth"])
def send_otp(body: SendOtpRequest, db: Session = Depends(get_db)):
    """Issue an OTP. The response never reveals whether the phone is known."""
    phone = normalize_phone(body.phone)
    if not phone:
        raise APIError(422, "validation_error", "Invalid request — phone: Enter a valid phone number")

    result = issue_otp(db, phone)
    if result.sent and result.code and get_settings().otp_debug_log:
        # Development diagnostics only; never returned to the client.
        logger.info("OTP for %s is %s (expires in 5 minutes)", phone, result.code)
    if not result.sent and result.retry_after:
        logger.info("OTP resend cooldown active for %s (%ss)", phone, result.retry_after)

    return {"message": "If this number is registered, an OTP has been sent."}


@router.post("/auth/verify-otp", tags=["auth"])
def verify_otp_endpoint(body: VerifyOtpRequest, db: Session = Depends(get_db)):
    user, reason = verify_otp(db, body.phone, body.otp)
    if user is None:
        raise APIError(401, "unauthorized", "Invalid or expired OTP.")
    crud.touch_user(db, user.user_id)
    return _auth_payload(user)


@router.post("/auth/demo", tags=["auth"])
def demo_login(db: Session = Depends(get_db)):
    if not allow_demo_enabled():
        raise APIError(404, "not_found", "Not found.")
    return _auth_payload(get_or_create_demo_user(db))


@router.post("/auth/logout", tags=["auth"])
def logout(user: User = Depends(require_user), db: Session = Depends(get_db)):
    """End every session for this account, including the current one."""
    crud.revoke_user_sessions(db, user.user_id)
    return {"message": "Signed out."}


@router.post("/auth/change-password", tags=["auth"])
def change_my_password(
    body: ChangePasswordRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Change the password and return a fresh token for this session."""
    updated = change_password(db, user, body.current_password, body.new_password)
    return _auth_payload(updated)


@router.post("/auth/password-reset/request", tags=["auth"])
def request_password_reset(body: PasswordResetRequest, db: Session = Depends(get_db)):
    """Send a reset OTP. The answer never reveals whether the phone is known."""
    phone = normalize_phone(body.phone)
    if not phone:
        raise APIError(422, "validation_error", "Invalid request — phone: Enter a valid phone number")
    result = issue_otp(db, phone)
    if result.sent and result.code and get_settings().otp_debug_log:
        logger.info("Password reset OTP for %s is %s", phone, result.code)
    return {"message": "If this number is registered, a reset code has been sent."}


@router.post("/auth/password-reset/confirm", tags=["auth"])
def confirm_password_reset(body: PasswordResetConfirmRequest, db: Session = Depends(get_db)):
    user = reset_password_with_otp(db, body.phone, body.otp, body.new_password)
    crud.touch_user(db, user.user_id)
    return _auth_payload(user)


@router.delete("/auth/me", tags=["auth"])
def delete_my_account(
    body: DeleteAccountRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    """Permanently delete the account and its history, alerts and OTP rows."""
    if user.password_hash and not verify_password(body.password, user.password_hash):
        raise APIError(400, "validation_error", "Password is incorrect.")
    if user.role == ROLE_ADMIN and crud.count_active_admins(db, exclude_user_id=user.user_id) == 0:
        raise APIError(409, "conflict", "You are the last admin. Make another user an admin first.")
    identity_deleted = True
    if user.supabase_user_id:
        from src.services.supabase_auth import delete_auth_user

        identity_deleted = delete_auth_user(user.supabase_user_id)
        if not identity_deleted:
            # Without SUPABASE_SERVICE_ROLE_KEY the profile is removed and the
            # local row disabled, so the old token cannot be used again.
            logger.warning(
                "Deleted profile but could not delete Supabase identity %s",
                user.supabase_user_id,
            )
            crud.set_user_active(db, user.user_id, False)
            return {"deleted": True, "identity_deleted": False}
    if not crud.delete_user(db, user.user_id):  # pragma: no cover - just authenticated
        raise APIError(404, "not_found", "User not found.")
    return {"deleted": True, "identity_deleted": identity_deleted}


@router.get("/auth/me", tags=["auth"])
def me(user: User = Depends(require_user)):
    return user.to_dict()


@router.put("/auth/profile", tags=["auth"])
def update_profile(
    body: ProfileUpdateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if body.phone:
        owner = crud.get_user_by_phone(db, normalize_phone(body.phone))
        if owner is not None and owner.user_id != user.user_id:
            raise APIError(409, "conflict", "This phone number is already in use.")
    # Only whitelisted profile fields; role/is_active are not accepted.
    try:
        updated = crud.update_user_profile(
            db,
            user.user_id,
            body.model_dump(exclude_none=True),
        )
    except IntegrityError as exc:
        db.rollback()
        raise APIError(409, "conflict", "This phone number is already in use.") from exc
    if updated is None:  # pragma: no cover - the user was just authenticated
        raise APIError(404, "not_found", "User not found.")
    return updated.to_dict()


# ---------------------------------------------------------------------------
# Current user: history, stats, preferences, alerts (#9–#17)
# ---------------------------------------------------------------------------

def _history_entry(entry) -> dict[str, Any]:
    payload = entry.to_entry_dict()
    payload["id"] = str(payload.get("id"))
    return payload


@router.get("/my/history", tags=["me"])
def my_history(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    entries = crud.get_chat_history(db, user.user_id, limit=limit, offset=offset)
    return {
        "entries": [_history_entry(entry) for entry in entries],
        "total": crud.count_chat_history(db, user.user_id),
    }


@router.delete("/my/history", tags=["me"])
def clear_my_history(user: User = Depends(require_user), db: Session = Depends(get_db)):
    return {"deleted": crud.clear_chat_history(db, user.user_id)}


@router.get("/my/stats", tags=["me"])
def my_stats(user: User = Depends(require_user), db: Session = Depends(get_db)):
    return crud.get_user_statistics(db, user.user_id)


@router.get("/my/preferences", tags=["me"])
def get_preferences(user: User = Depends(require_user)):
    return {"preferences": user.preferences or {}}


@router.put("/my/preferences", tags=["me"])
def update_preferences(
    body: PreferencesRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    updated = crud.update_user_preferences(db, user.user_id, body.model_dump(exclude_none=True))
    if updated is None:  # pragma: no cover
        raise APIError(404, "not_found", "User not found.")
    return {"preferences": updated.preferences or {}}


def _alert_payload(alert) -> dict[str, Any]:
    payload = alert.to_dict()
    payload["id"] = str(payload.get("id"))
    return payload


@router.get("/my/alerts", tags=["me"])
def list_my_alerts(user: User = Depends(require_user), db: Session = Depends(get_db)):
    price_alerts = [_alert_payload(a) for a in crud.list_alerts(db, user.user_id, kind="price")]
    weather_alerts = [_alert_payload(a) for a in crud.list_alerts(db, user.user_id, kind="weather")]
    return {"price_alerts": price_alerts, "weather_alerts": weather_alerts}


@router.post("/my/alerts/price", status_code=201, tags=["me"])
def create_price_alert(
    body: PriceAlertRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    alert = crud.create_alert(
        db,
        user_id=user.user_id,
        kind="price",
        payload={
            "commodity": body.commodity,
            "target_price": body.target_price,
            "is_above": body.is_above,
        },
    )
    return {"alert": _alert_payload(alert)}


@router.post("/my/alerts/weather", status_code=201, tags=["me"])
def create_weather_alert(
    body: WeatherAlertRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    alert = crud.create_alert(
        db,
        user_id=user.user_id,
        kind="weather",
        payload={"location": body.location, "conditions": body.conditions},
    )
    return {"alert": _alert_payload(alert)}


@router.delete("/my/alerts/{alert_id}", tags=["me"])
def delete_alert(
    alert_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    if not crud.delete_alert(db, user_id=user.user_id, alert_id=alert_id):
        raise APIError(404, "not_found", "Alert not found.")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# Chat (#18)
# ---------------------------------------------------------------------------

def _normalize_source(source: str | None) -> str:
    value = (source or "static").lower()
    if "faq" in value:
        return "faq"
    if "deepseek" in value or "llm" in value:
        return "llm"
    if "ml" in value or "model" in value:
        return "ml"
    return "static"


@router.post("/chat", tags=["chat"])
def chat(
    body: ChatRequest,
    user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        history = [
            {"role": turn.role, "text": turn.text.strip()}
            for turn in body.history
            if turn.text.strip()
        ]
        result = get_chatbot().process_query(
            query=body.query,
            user_id=user.user_id if user else None,
            target_lang=body.language,
            district=user.district if user else None,
            state=user.state if user else None,
            history=history,
        )
    except Exception:  # noqa: BLE001 - the chatbot must never 500 the API
        logger.exception("Chatbot failed")
        result = {
            "response_text": "The assistant is temporarily unavailable. Please try again.",
            "intent": "unknown",
            "confidence": 0.0,
            "source": "static",
        }

    response_text = str(result.get("response_text") or result.get("response") or "").strip()
    if not response_text:
        response_text = "I could not find an answer to that. Could you rephrase the question?"
    intent = str(result.get("intent") or "unknown")
    confidence = float(result.get("confidence") or 0.0)
    source = _normalize_source(result.get("source"))
    model = result.get("model")

    if user is not None:
        try:
            crud.add_chat_entry(
                db,
                user_id=user.user_id,
                query=body.query,
                response=response_text,
                intent=intent,
                confidence=confidence,
                source=source,
            )
        except Exception:  # noqa: BLE001 - history is best-effort
            logger.exception("Could not persist chat history")

    return {
        "response": response_text,
        "intent": intent,
        "confidence": confidence,
        "source": source,
        # True when the answer passed the checks in answer_validator; the UI can
        # show a shortened answer honestly instead of pretending it is whole.
        "validated": bool(result.get("validated", True)),
        "truncated": bool(result.get("truncated", False)),
        "response_id": str(uuid.uuid4()),
        "model": model if isinstance(model, str) else None,
        "created_at": _now_iso(),
    }


@router.post("/chat/speech", tags=["chat"])
async def chat_speech(body: SpeechRequest):
    """MP3 of an answer in a natural Indian voice, the same on every device.

    The first chunk is fetched before the response starts, so a broken voice
    service answers 503 instead of an empty 200. The page then falls back to
    the device voice.
    """
    from src.services import speech_model

    text = speech_model.normalize_text(body.text)
    if not text:
        raise APIError(422, "empty_text", "Send some text to speak.")

    stream = speech_model.synthesize(text, body.language)
    try:
        first = await stream.__anext__()
    except StopAsyncIteration:
        raise APIError(
            503,
            "speech_unavailable",
            "The natural voice is unavailable right now. Please try again.",
        )

    async def audio():
        yield first
        async for chunk in stream:
            yield chunk

    return StreamingResponse(
        audio(),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/chat/offline-pack", tags=["chat"])
def chat_offline_pack():
    """Curated Q&A plus the scheme list, cached by the client for offline chat.

    Serving the same text offline as tier 1 serves online means an offline
    answer is never a different, model-guessed claim.
    """
    try:
        return get_chatbot().offline_pack()
    except Exception:  # noqa: BLE001 - offline support must never 500 the API
        logger.exception("Could not build the offline chat pack")
        raise APIError(503, "unavailable", "The offline answer pack is unavailable.")


# ---------------------------------------------------------------------------
# Crops (#19)
# ---------------------------------------------------------------------------

def _crop_model_info() -> dict[str, Any]:
    """Model metadata from the trained artifact (accuracy only when recorded)."""
    try:
        return get_crop_model().info()
    except Exception:  # noqa: BLE001 - metadata must never break the response
        logger.warning("Could not read crop model metadata", exc_info=True)
        return {
            "name": "RandomForest crop recommender",
            "version": "1.0",
            "accuracy": 0.0,
            "notes": "Accuracy has not been independently validated for this artifact.",
        }


@router.post("/crops/recommend", tags=["crops"])
def recommend_crops(body: SoilRequest):
    soil = body.model_dump()
    prediction = get_crop_model().predict(soil)
    rows = prediction.get("top_recommendations") or []
    recommendations = [
        {
            "rank": index + 1,
            "crop": str(row.get("crop", "")).strip().title(),
            "confidence": round(float(row.get("confidence") or 0.0), 4),
        }
        for index, row in enumerate(rows[:5])
        if row.get("crop")
    ]
    if not recommendations:
        raise APIError(
            503,
            "insufficient_data",
            "The crop model is unavailable right now. Please try again later.",
        )
    return {"recommendations": recommendations, "soil_params": soil, "model": _crop_model_info()}


# ---------------------------------------------------------------------------
# Disease detection (#20)
# ---------------------------------------------------------------------------

def _disease_model_info() -> dict[str, Any]:
    info = {
        "name": "MobileNetV2 (ONNX)",
        "version": "1.0",
        "accuracy": 0.0,
        "disclaimer": (
            "This model has not been independently validated. Treat the result as a "
            "guide only and confirm with a local agricultural extension officer."
        ),
    }
    path = PROJECT_ROOT / "models" / "disease_model_metadata.json"
    try:
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            info.update({k: stored[k] for k in ("name", "version", "accuracy", "disclaimer") if k in stored})
    except Exception:  # noqa: BLE001 - metadata is optional
        logger.warning("Could not read disease model metadata", exc_info=True)
    return info


def _treatment_fields(items: list[str]) -> dict[str, Optional[str]]:
    """Split curated treatment lines into organic/chemical buckets; never invent doses."""
    organic: Optional[str] = None
    chemical: Optional[str] = None
    for line in items:
        lowered = line.lower()
        if organic is None and any(word in lowered for word in ("neem", "organic", "compost", "biocontrol")):
            organic = line
        elif chemical is None and any(
            word in lowered for word in ("fungicide", "pesticide", "insecticide", "spray", "chemical")
        ):
            chemical = line
    return {"organic": organic, "chemical": chemical, "dosage": None}


@router.get("/diseases/classes", tags=["diseases"])
def disease_classes():
    """List the crops and conditions the bundled model can recognise."""
    return {**get_disease_model().coverage(), "model": _disease_model_info()}


@router.post("/diseases/detect", tags=["diseases"])
async def detect_disease(file: UploadFile = File(...)):
    filename = file.filename or "upload"
    suffix = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower().split(";")[0]
    if content_type not in _ALLOWED_IMAGE_TYPES and suffix not in _ALLOWED_IMAGE_SUFFIXES:
        raise APIError(415, "unsupported_media_type", "Upload a JPG, PNG or WebP image.")

    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise APIError(413, "payload_too_large", "Image is larger than 5 MB.")
    if not content:
        raise APIError(422, "validation_error", "Invalid request — file: The image is empty.")

    temp_path = Path(os.path.join(str(Path(os.environ.get("TEMP", "/tmp"))), f"fg_{uuid.uuid4().hex}{suffix or '.jpg'}"))
    temp_path.write_bytes(content)
    try:
        result = get_disease_model().identify_disease_from_image(str(temp_path))
    finally:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            pass

    rows = result.get("results") or []
    top = rows[0] if rows else None
    min_confidence = float(os.getenv("DISEASE_MIN_CONFIDENCE", "0.55"))
    confidence = round(float(top.get("confidence") or 0.0), 4) if top else 0.0
    disease_name = str(top.get("name") or "").strip() if top else ""
    is_healthy = "healthy" in disease_name.lower()
    decisive = str(result.get("status") or "ok") == "ok"
    confident = confidence >= min_confidence and decisive
    detected = bool(top) and confident and not is_healthy

    top_predictions = [
        {
            "disease_name": str(row.get("name") or "").replace("_", " ").strip(),
            "crop": str(row.get("crop") or "").strip() or "Unknown",
            "disease_type": str(row.get("type") or "").strip() or "Unknown",
            "confidence": round(float(row.get("confidence") or 0.0), 4),
        }
        for row in rows[:3]
    ]

    guidance = [str(item) for item in ((top or {}).get("treatment") or [])] if detected else []
    symptoms = [str(item) for item in ((top or {}).get("symptoms") or [])] if detected else []

    if detected:
        severity = "high" if confidence >= 0.8 else "medium" if confidence >= 0.65 else "low"
        treatment = _treatment_fields(guidance)
        message = None
    else:
        severity = "none"
        treatment = {"organic": None, "chemical": None, "dosage": None}
        if top is None:
            message = result.get("message") or "No disease could be identified from this image."
        elif is_healthy and confident:
            message = "The plant looks healthy in this image."
        elif confidence < min_confidence:
            message = (
                "The model is not confident enough to name a disease from this image. "
                "Try a closer, well-lit photo of the affected leaves."
            )
        else:
            message = (
                "This image matches several conditions about equally, so a single name would "
                "be a guess. Take a close photo of one affected leaf in daylight."
            )

    # Crop and type are only named when the answer is a real diagnosis or a
    # confident "healthy"; an uncertain result must not imply either.
    named = detected or (is_healthy and confident)
    return {
        "detected": detected,
        "is_healthy": is_healthy and confident,
        "uncertain": not named,
        "disease_name": disease_name if detected else None,
        "disease_type": (top.get("type") if detected and top else None),
        "crop": (top.get("crop") if named and top else None),
        "confidence": confidence,
        "severity": severity,
        "treatment": treatment,
        "guidance": guidance,
        "symptoms": symptoms,
        "top_predictions": top_predictions,
        "model": _disease_model_info(),
        "message": message,
    }


# ---------------------------------------------------------------------------
# Weather (#21)
# ---------------------------------------------------------------------------

def _advisories(forecast: list[dict[str, Any]]) -> list[str]:
    advisories: list[str] = []
    if any(day["rainfall_mm"] > 20 for day in forecast):
        advisories.append("Heavy rain expected: avoid spraying and check field drainage.")
    elif any(day["rainfall_mm"] > 5 for day in forecast):
        advisories.append("Some rain expected: plan irrigation and spraying around it.")
    if any(day["max_temp"] > 35 for day in forecast):
        advisories.append("High temperatures expected: irrigate early morning or evening.")
    if not advisories:
        advisories.append("Conditions look favourable for routine field work.")
    return advisories


@router.get("/weather", tags=["weather"])
def get_weather(
    district: str = Query(min_length=1, max_length=128),
    state: str = Query(min_length=1, max_length=128),
    days: int = Query(5, ge=1, le=7),
):
    weather_model = get_weather_model()
    location = f"{district}, {state}, India"
    current = weather_model.get_current_weather(location)
    forecast_result = weather_model.get_weather_forecast(location, days=days)
    forecast_payload = forecast_result.get("forecast_data") or {}
    raw_days = forecast_payload.get("forecast_days") or []

    # Report the source the payload actually came from, not the configuration
    # flag: with live data enabled but unreachable, the model silently falls
    # back to synthetic values and those must never be labelled "live".
    current_is_live = str(current.get("data_source", "")) == "live_api"
    forecast_is_live = str(forecast_payload.get("data_source", "")) == "live_api"
    weather_source = "live" if current_is_live and forecast_is_live else "synthetic"

    def _num(value: Any, default: float = 0.0) -> float:
        try:
            return round(float(value), 1)
        except (TypeError, ValueError):
            return default

    condition = current.get("condition")
    if isinstance(condition, dict):
        condition = condition.get("text")
    forecast = [
        {
            "date": str(day.get("date") or ""),
            "max_temp": _num(day.get("temp_c_max", day.get("temperature_c", 0))),
            "min_temp": _num(day.get("temp_c_min", day.get("temperature_c", 0))),
            "rainfall_mm": _num(day.get("precipitation_mm", 0)),
            "wind_kmh": _num(day.get("wind_speed_kmh", 0)),
        }
        for day in raw_days
    ]

    return {
        "location": {"district": district, "state": state},
        "current": {
            "temp_c": _num(current.get("temperature_c", current.get("temp_c", 0))),
            "humidity": int(_num(current.get("humidity", 0))),
            "condition": str(condition or "Unknown"),
            "wind_kmh": _num(current.get("wind_speed_kmh", current.get("wind_kmh", 0))),
            "precipitation_mm": _num(current.get("precipitation_mm", 0)),
        },
        "forecast": forecast,
        "advisories": _advisories(forecast),
        "source": weather_source,
        "updated_at": _now_iso(),
    }


# ---------------------------------------------------------------------------
# Prices (#22–#24)
# ---------------------------------------------------------------------------

@router.get("/prices", tags=["prices"])
def get_price(
    commodity: str = Query(min_length=1, max_length=100),
    district: Optional[str] = Query(default=None, max_length=128),
    state: Optional[str] = Query(default=None, max_length=128),
):
    price = get_price_model().get_price(commodity, district=district, state=state)
    if not price.get("available"):
        raise APIError(404, "not_found", f"No price data is available for '{commodity}'.")
    return {
        "commodity": commodity,
        "district": district,
        "state": state,
        "modal_price": price.get("modal_price"),
        "min_price": price.get("min_price"),
        "max_price": price.get("max_price"),
        "unit": price.get("unit", "INR/quintal"),
        "date": price.get("date"),
        "available": True,
        "estimated": bool(price.get("estimated")),
        "source": price.get("source", "reference"),
        # Live quotes name the reporting mandi and how far the search widened
        # (district → state → national) when the local mandi had no quote.
        "market": price.get("market"),
        "variety": price.get("variety"),
        "scope": price.get("scope"),
        "message": price.get("message"),
    }


@router.get("/prices/commodities", tags=["prices"])
def list_commodities():
    return {"commodities": get_price_model().commodities()}


@router.get("/prices/trends", tags=["prices"])
def price_trends(
    commodity: str = Query(min_length=1, max_length=100),
    district: Optional[str] = Query(default=None, max_length=128),
    state: Optional[str] = Query(default=None, max_length=128),
    days: int = Query(30, ge=7, le=90),
):
    trends = get_price_model().trends(commodity, district=district, state=state, days=days)
    if not trends.get("points"):
        raise APIError(404, "not_found", f"No price history is available for '{commodity}'.")
    return trends


# ---------------------------------------------------------------------------
# Schemes (#25)
# ---------------------------------------------------------------------------

@router.get("/schemes", tags=["schemes"])
def list_schemes(
    crop: Optional[str] = Query(default=None, max_length=100),
    state: Optional[str] = Query(default=None, max_length=128),
):
    """Static national scheme list.

    Filters are literal: a crop that matches no scheme returns an empty list
    rather than silently falling back to every scheme, so the UI cannot claim
    a scheme is relevant to a crop it never mentioned. The catalog is shared
    with the chatbot so both describe the same schemes.
    """
    return {"schemes": scheme_catalog.filter_schemes(crop=crop, state=state)}


# ---------------------------------------------------------------------------
# Languages (#26–#28)
# ---------------------------------------------------------------------------

@router.get("/languages", tags=["languages"])
def list_languages():
    return {"languages": get_language_model().get_supported_languages()}


@router.post("/languages/detect", tags=["languages"])
def detect_language(body: LanguageDetectRequest):
    result = get_language_model().detect_language(body.text)
    return {
        "language": str(result.get("detected_language") or "en"),
        "confidence": round(float(result.get("confidence") or 0.0), 4),
    }


@router.post("/translate", tags=["languages"])
def translate(body: TranslateRequest):
    if not get_settings().translate_enabled:
        raise APIError(
            503,
            "insufficient_data",
            "Translation is not available on this deployment right now.",
        )
    model = get_language_model()
    source = body.source_lang or str(model.detect_language(body.text).get("detected_language") or "en")
    translated = model.translate(body.text, target_lang=body.target_lang, source_lang=source)
    if not translated:
        raise APIError(503, "insufficient_data", "Translation could not be completed right now.")
    return {
        "translated_text": translated,
        "source_lang": source,
        "target_lang": body.target_lang,
    }


# ---------------------------------------------------------------------------
# Admin (#29–#31)
# ---------------------------------------------------------------------------

@router.get("/admin/users", tags=["admin"])
def list_users(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    q: Optional[str] = Query(default=None, max_length=128),
    role: Optional[Literal["farmer", "expert", "admin"]] = Query(default=None),
    is_active: Optional[bool] = Query(default=None),
    _admin: User = Depends(require_role(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    users, total = crud.list_users(
        db,
        limit=limit,
        offset=offset,
        role=role,
        is_active=is_active,
        search=q,
    )
    return {
        "users": [user.to_dict() for user in users],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.put("/admin/users/{user_id}/role", tags=["admin"])
def update_role(
    user_id: str,
    body: RoleUpdateRequest,
    admin: User = Depends(require_role(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    if user_id == admin.user_id:
        raise APIError(400, "validation_error", "You cannot change your own role.")
    existing = crud.get_user(db, user_id)
    if existing is None:
        raise APIError(404, "not_found", "User not found.")
    if existing.role == ROLE_ADMIN and body.role != ROLE_ADMIN:
        if crud.count_active_admins(db, exclude_user_id=user_id) == 0:
            raise APIError(409, "conflict", "You cannot remove the last active admin.")
    user = crud.update_user_role(db, user_id, body.role)
    if user is None:  # pragma: no cover - role validated by pydantic
        raise APIError(404, "not_found", "User not found.")
    return user.to_dict()


@router.put("/admin/users/{user_id}/status", tags=["admin"])
def set_user_status(
    user_id: str,
    body: UserStatusRequest,
    admin: User = Depends(require_role(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    """Activate or deactivate an account. Existing sessions end at once."""
    if user_id == admin.user_id:
        raise APIError(400, "validation_error", "You cannot change your own account status.")
    existing = crud.get_user(db, user_id)
    if existing is None:
        raise APIError(404, "not_found", "User not found.")
    if not body.is_active and existing.role == ROLE_ADMIN:
        if crud.count_active_admins(db, exclude_user_id=user_id) == 0:
            raise APIError(409, "conflict", "You cannot deactivate the last active admin.")
    user = crud.set_user_active(db, user_id, body.is_active)
    if user is None:  # pragma: no cover
        raise APIError(404, "not_found", "User not found.")
    return user.to_dict()


@router.delete("/admin/users/{user_id}", tags=["admin"])
def deactivate_user(
    user_id: str,
    admin: User = Depends(require_role(ROLE_ADMIN)),
    db: Session = Depends(get_db),
):
    if user_id == admin.user_id:
        raise APIError(400, "validation_error", "You cannot deactivate your own account.")
    existing = crud.get_user(db, user_id)
    if existing is None:
        raise APIError(404, "not_found", "User not found.")
    if existing.role == ROLE_ADMIN and crud.count_active_admins(db, exclude_user_id=user_id) == 0:
        raise APIError(409, "conflict", "You cannot deactivate the last active admin.")
    user = crud.deactivate_user(db, user_id)
    if user is None:  # pragma: no cover
        raise APIError(404, "not_found", "User not found.")
    return user.to_dict()
