from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
import jwt
import time
import uuid
import secrets
from app.core.config import settings

from app.core.security import supabase

router = APIRouter()

# In-memory OTP store: { phone: {"otp": str, "expires_at": float, "attempts": int, "consumed": bool, "created_at": float} }
_OTP_STORE: dict = {}
_OTP_TTL_SECONDS = 5 * 60          # 5 minutes
_OTP_MAX_ATTEMPTS = 5              # max attempts before lockout
_OTP_RESEND_COOLDOWN_SECONDS = 60  # min seconds between resends

# Demo mode: pre-configured OTP for demonstration purposes only.
# In production, this should be removed and real SMS used.
DEMO_PHONE = "+919999999999"
DEMO_OTP = "123456"

class SendOtpRequest(BaseModel):
    phone: str

class VerifyOtpRequest(BaseModel):
    phone: str
    otp: str

class AuthResponse(BaseModel):
    token: str
    farmer_id: str


def _normalize_phone(phone: str) -> str:
    """Normalise phone to +91 E.164 format for India."""
    digits = "".join(ch for ch in phone if ch.isdigit())
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    if not digits.startswith("+"):
        return f"+91{digits}"
    return phone


def _generate_otp() -> str:
    """Generate a cryptographically secure 6-digit OTP."""
    return f"{secrets.randbelow(10 ** 6):06d}"


def _is_otp_locked(entry: dict, now: float) -> bool:
    """Check if an OTP record is expired or locked out."""
    if entry.get("consumed"):
        return True
    if now > entry.get("expires_at", 0):
        return True
    if entry.get("attempts", 0) >= _OTP_MAX_ATTEMPTS:
        return True
    return False

@router.post("/send-otp")
def send_otp(req: SendOtpRequest):
    """Send a 6-digit OTP to the given phone number.

    Tries Supabase first. Falls back to a secure in-memory store when SMS is
    not configured. Never returns the OTP in the response.
    """
    phone = _normalize_phone(req.phone)
    now = time.time()

    # Enforce resend cooldown
    existing = _OTP_STORE.get(phone)
    if existing and not _is_otp_locked(existing, now):
        elapsed = now - existing.get("created_at", 0)
        if elapsed < _OTP_RESEND_COOLDOWN_SECONDS:
            retry_after = int(_OTP_RESEND_COOLDOWN_SECONDS - elapsed) + 1
            raise HTTPException(
                status_code=429,
                detail=f"OTP already sent. Please wait {retry_after}s before requesting another.",
            )

    # Try Supabase real OTP first
    try:
        supabase.auth.sign_in_with_otp({"phone": phone})
        # Even when Supabase is used, also store locally so verify-otp can work
        otp = _generate_otp()
        _OTP_STORE[phone] = {
            "otp": otp,
            "expires_at": now + _OTP_TTL_SECONDS,
            "attempts": 0,
            "consumed": False,
            "created_at": now,
        }
        return {"message": "OTP sent successfully"}
    except Exception as e:
        print(f"Supabase OTP failed: {e}. Using secure in-memory OTP store.")

    # Fallback: secure in-memory OTP (never returns the code to the client)
    otp = _generate_otp()
    # Demo mode: use a known OTP for the demo phone
    if phone == DEMO_PHONE:
        otp = DEMO_OTP
    _OTP_STORE[phone] = {
        "otp": otp,
        "expires_at": now + _OTP_TTL_SECONDS,
        "attempts": 0,
        "consumed": False,
        "created_at": now,
    }
    return {"message": "OTP sent successfully"}

@router.post("/verify-otp", response_model=AuthResponse)
def verify_otp(req: VerifyOtpRequest):
    """Verify phone + OTP. Requires that send-otp was called first for this phone.

    Enforces TTL, single-use, and attempt limits. Never accepts OTPs that were
    not previously issued via send-otp.
    """
    phone = _normalize_phone(req.phone)
    now = time.time()

    # Try Supabase real OTP first
    try:
        res = supabase.auth.verify_otp({"phone": phone, "token": req.otp, "type": "sms"})
        token = res.session.access_token
        # Resolve farmer_id from the Supabase session
        farmer_id = res.session.user.id if res.session and res.session.user else phone
        # Upsert the farmer into the DB
        try:
            supabase.table("farmers").upsert({"id": farmer_id, "phone": phone}).execute()
        except Exception as e:
            print(f"Farmer upsert failed: {e}")
        return AuthResponse(token=token, farmer_id=str(farmer_id))
    except Exception as e:
        print(f"Supabase Verify failed: {e}. Using secure in-memory OTP store.")

    # Fallback: verify against in-memory OTP store
    entry = _OTP_STORE.get(phone)
    if not entry:
        raise HTTPException(status_code=401, detail="No OTP has been sent to this phone. Please request an OTP first.")

    if _is_otp_locked(entry, now):
        if entry.get("consumed"):
            raise HTTPException(status_code=401, detail="OTP has already been used. Please request a new one.")
        if now > entry.get("expires_at", 0):
            raise HTTPException(status_code=401, detail="OTP has expired. Please request a new one.")
        if entry.get("attempts", 0) >= _OTP_MAX_ATTEMPTS:
            raise HTTPException(status_code=401, detail="Too many failed attempts. OTP is locked. Please request a new one.")

    # Increment attempt counter
    entry["attempts"] = entry.get("attempts", 0) + 1

    # Constant-time comparison to avoid timing attacks
    expected = entry.get("otp", "")
    provided = req.otp or ""
    if not secrets.compare_digest(expected, provided):
        _OTP_STORE[phone] = entry
        remaining = _OTP_MAX_ATTEMPTS - entry["attempts"]
        raise HTTPException(
            status_code=401,
            detail=f"Invalid OTP. {remaining} attempt(s) remaining.",
        )

    # Mark as consumed (single-use)
    entry["consumed"] = True
    _OTP_STORE[phone] = entry

    # Create JWT token using a deterministic UUID for the phone number
    farmer_id = str(uuid.uuid5(uuid.NAMESPACE_OID, phone))
    payload = {
        "sub": farmer_id,
        "iat": int(now),
        "exp": int(now) + (30 * 24 * 60 * 60),  # 30 days
    }
    token = jwt.encode(payload, settings.SUPABASE_SERVICE_KEY, algorithm="HS256")

    # Upsert the mock farmer into the DB
    try:
        supabase.table("farmers").upsert({"id": farmer_id, "phone": phone}).execute()
    except Exception as e:
        print(f"Mock user upsert failed: {e}")

    return AuthResponse(token=token, farmer_id=farmer_id)

