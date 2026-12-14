"""Supabase Auth integration tests.

The tests generate a real ES256 key pair and patch the JWKS lookup, so token
verification runs with no network access. They cover provisioning, adoption of
an existing profile by verified email, HS256 fallback and rejection paths.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from conftest import unique_email

API = "/api"
SUPABASE_URL = "https://testproject.supabase.co"


@pytest.fixture(scope="module")
def signing_key():
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture
def supabase(monkeypatch, signing_key):
    """Patch settings and JWKS so Supabase tokens verify in-process."""
    settings = SimpleNamespace(
        supabase_url=SUPABASE_URL,
        supabase_jwt_secret="",
        supabase_service_role_key="",
    )
    from src.services import supabase_auth

    monkeypatch.setattr(supabase_auth, "get_settings", lambda: settings)
    monkeypatch.setattr(
        supabase_auth,
        "_jwks_client",
        lambda _url: SimpleNamespace(
            get_signing_key_from_jwt=lambda _token: SimpleNamespace(
                key=signing_key.public_key()
            )
        ),
    )
    return settings


def _token(signing_key, *, sub: str, email: str | None = None, **extra) -> str:
    claims = {
        "sub": sub,
        "aud": "authenticated",
        "iss": f"{SUPABASE_URL}/auth/v1",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
        "role": "authenticated",
    }
    if email:
        claims["email"] = email
    claims.update(extra)
    return jwt.encode(claims, signing_key, algorithm="ES256", headers={"kid": "test-key"})


def test_supabase_token_provisions_a_profile(client, supabase, signing_key):
    email = unique_email("supabase")
    token = _token(signing_key, sub="11111111-1111-4111-8111-111111111111", email=email)

    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["email"] == email
    assert body["auth_provider"] == "supabase"
    assert body["role"] == "farmer"

    # A second request reuses the same profile.
    again = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert again.status_code == 200
    assert again.json()["user_id"] == body["user_id"]


def test_supabase_sign_in_adopts_existing_email_profile(
    client, supabase, signing_key, register_user
):
    user, login_token = register_user()
    assert client.get(
        f"{API}/auth/me", headers={"Authorization": f"Bearer {login_token}"}
    ).status_code == 200

    token = _token(signing_key, sub="22222222-2222-4222-8222-222222222222", email=user["email"])
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200, response.text
    assert response.json()["user_id"] == user["user_id"]
    assert response.json()["auth_provider"] == "supabase"


def test_supabase_metadata_fills_the_profile(client, supabase, signing_key):
    token = _token(
        signing_key,
        sub="33333333-3333-4333-8333-333333333333",
        email=unique_email("meta"),
        user_metadata={
            "display_name": "Asha Patil",
            "language": "hi",
            "phone": "9876501234",
            "district": "Pune",
            "state": "Maharashtra",
            "farm_size_acres": 3.5,
            "soil_type": "loam",
            "primary_crops": ["Wheat", "Onion"],
        },
    )
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["display_name"] == "Asha Patil"
    assert body["language"] == "hi"
    assert body["phone"] == "9876501234"
    assert body["district"] == "Pune"
    assert body["state"] == "Maharashtra"
    assert body["farm_size_acres"] == 3.5
    assert body["soil_type"] == "loam"
    assert body["primary_crops"] == ["Wheat", "Onion"]


def test_expired_supabase_token_is_rejected(client, supabase, signing_key):
    token = _token(
        signing_key,
        sub="44444444-4444-4444-8444-444444444444",
        email=unique_email(),
        exp=int(time.time()) - 60,
    )
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_supabase_token_with_bad_signature_is_rejected(client, supabase):
    attacker_key = ec.generate_private_key(ec.SECP256R1())
    token = _token(attacker_key, sub="55555555-5555-4555-8555-555555555555")
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_supabase_token_for_wrong_project_is_treated_as_local(client, supabase, signing_key):
    claims = {
        "sub": "66666666-6666-4666-8666-666666666666",
        "aud": "farmgenius-web",
        "iss": "not-supabase",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600,
    }
    token = jwt.encode(claims, signing_key, algorithm="ES256")
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_legacy_hs256_token_uses_the_shared_secret(client, supabase, monkeypatch):
    supabase.supabase_jwt_secret = "shared-secret-value"
    token = jwt.encode(
        {
            "sub": "77777777-7777-4777-8777-777777777777",
            "aud": "authenticated",
            "iss": f"{SUPABASE_URL}/auth/v1",
            "email": unique_email("legacy"),
            "iat": int(time.time()),
            "exp": int(time.time()) + 3600,
        },
        "shared-secret-value",
        algorithm="HS256",
    )
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200, response.text
    assert response.json()["auth_provider"] == "supabase"


def test_local_email_auth_is_disabled_when_supabase_is_on(isolated_json):
    """No local email row can be created next to a Supabase identity."""
    result = isolated_json(
        """
response = client.post('/api/auth/register', json={'email': 'dup@example.com', 'password': 'FarmGenius1'})
results['register_status'] = response.status_code
results['register_body'] = response.json()
response = client.post('/api/auth/login', json={'email': 'dup@example.com', 'password': 'FarmGenius1'})
results['login_status'] = response.status_code
results['login_body'] = response.json()
print('__RESULT__' + json.dumps(results))
""",
        {"SUPABASE_URL": SUPABASE_URL},
    )
    assert result["register_status"] == 409, result
    assert result["login_status"] == 409, result
    assert result["register_body"]["error"]["code"] == "conflict"
    assert result["login_body"]["error"]["code"] == "conflict"


def test_disabled_supabase_profile_is_rejected(client, supabase, signing_key, set_role, db):
    from conftest import model_by_tablename

    email = unique_email("disabled")
    token = _token(signing_key, sub="88888888-8888-4888-8888-888888888888", email=email)
    first = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert first.status_code == 200, first.text

    user_model = model_by_tablename("users")
    row = db.query(user_model).filter(user_model.user_id == first.json()["user_id"]).one()
    row.is_active = False
    db.commit()

    second = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert second.status_code == 401
