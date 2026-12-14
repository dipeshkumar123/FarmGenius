"""Auth contract tests — spec §3 endpoints 2, 3, 6, 7, 8 and §5 password policy."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from conftest import ALLOWED_ORIGIN as _unused_origin  # noqa: F401  (documented contract origin)

API = "/api"
PASSWORD = "FarmGenius1"


def _assert_user_shape(user: Dict[str, Any], *, email: str) -> None:
    expected_keys = {
        "user_id",
        "email",
        "display_name",
        "role",
        "is_active",
        "phone",
        "district",
        "state",
        "farm_size_acres",
        "soil_type",
        "primary_crops",
        "farm_coordinates",
        "language",
        "preferences",
        "created_at",
        "last_active",
    }
    missing = expected_keys - set(user.keys())
    assert not missing, f"user object missing keys {sorted(missing)}: {user!r}"
    assert user["email"] == email
    assert user["role"] in {"farmer", "expert", "admin"}
    assert user["is_active"] is True
    assert isinstance(user["primary_crops"], list)
    assert isinstance(user["preferences"], dict)
    assert "password_hash" not in user, "user object must never expose password_hash"
    assert isinstance(user["user_id"], str) and user["user_id"]
    for field in ("created_at", "last_active"):
        value = user[field]
        assert isinstance(value, str) and (value.endswith("Z") or "+00:00" in value), (
            f"{field} must be ISO-8601 UTC, got {value!r}"
        )


def test_register_201_token_and_user(client, register_user):
    user, token = register_user()
    assert isinstance(token, str) and len(token) > 20
    _assert_user_shape(user, email=user["email"])


def test_register_response_has_no_password_hash(client):
    email = f"hash-{__import__('uuid').uuid4().hex[:10]}@example.com"
    response = client.post(
        f"{API}/auth/register",
        json={"email": email, "password": PASSWORD, "phone": "9" + "123456789"},
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    serialized = repr(payload)
    assert "password_hash" not in payload.get("user", {})
    assert PASSWORD not in serialized, "response must not echo the password"
    token = payload["token"]
    # A JWT must not carry the password either.
    import base64
    import json as json_module

    parts = token.split(".")
    assert len(parts) == 3, "expected a 3-part JWT"
    payload_segment = parts[1] + "=" * (-len(parts[1]) % 4)
    claims = json_module.loads(base64.urlsafe_b64decode(payload_segment))
    assert claims.get("iss") == "farmgenius", f"JWT iss claim mismatch: {claims!r}"
    assert claims.get("aud") == "farmgenius-web", f"JWT aud claim mismatch: {claims!r}"
    assert claims.get("sub") == payload["user"]["user_id"]
    assert claims.get("role") == payload["user"]["role"]
    assert isinstance(claims.get("exp"), int) and isinstance(claims.get("iat"), int)
    assert claims["exp"] - claims["iat"] == 24 * 60 * 60, "token expiry must be 24h per §3"


@pytest.mark.parametrize(
    "password",
    [
        "Short1",  # too short
        "abcdefgh",  # no digit
        "12345678",  # no letter
        "Ab1",  # too short
    ],
)
def test_register_weak_password_422(client, expect_error, password):
    response = client.post(
        f"{API}/auth/register",
        json={
            "email": f"weak-{__import__('uuid').uuid4().hex[:10]}@example.com",
            "password": password,
            "phone": "9" + str(__import__("uuid").uuid4().int % 10**9).zfill(9),
        },
    )
    expect_error(response, 422, "validation_error")


def test_register_invalid_email_422(client, expect_error):
    response = client.post(
        f"{API}/auth/register",
        json={"email": "not-an-email", "password": PASSWORD},
    )
    expect_error(response, 422, "validation_error")


def test_register_duplicate_email_409(client, register_user, expect_error):
    user, _token = register_user()
    response = client.post(
        f"{API}/auth/register",
        json={"email": user["email"], "password": PASSWORD},
    )
    expect_error(response, 409, "conflict")


def test_register_duplicate_phone_409(client, register_user, expect_error):
    phone = "9" + str(__import__("uuid").uuid4().int % 10**9).zfill(9)
    user, _token = register_user(phone=phone)
    response = client.post(
        f"{API}/auth/register",
        json={
            "email": f"dup-{__import__('uuid').uuid4().hex[:10]}@example.com",
            "password": PASSWORD,
            "phone": phone,
        },
    )
    expect_error(response, 409, "conflict")


def test_login_success(client, register_user):
    user, _token = register_user()
    response = client.post(f"{API}/auth/login", json={"email": user["email"], "password": PASSWORD})
    assert response.status_code == 200, response.text
    data = response.json()
    assert isinstance(data.get("token"), str) and data["token"]
    _assert_user_shape(data["user"], email=user["email"])


def test_login_wrong_password_401(client, register_user, expect_error):
    user, _token = register_user()
    response = client.post(f"{API}/auth/login", json={"email": user["email"], "password": "WrongPass1"})
    expect_error(response, 401, "unauthorized")


def test_login_unknown_email_401(client, expect_error):
    response = client.post(
        f"{API}/auth/login",
        json={"email": "nobody@example.com", "password": "Whatever1"},
    )
    expect_error(response, 401, "unauthorized")


def test_me_requires_auth(client, expect_error):
    response = client.get(f"{API}/auth/me")
    expect_error(response, 401, "unauthorized")


def test_me_with_token_returns_user(client, farmer, auth_headers):
    user, token = farmer
    response = client.get(f"{API}/auth/me", headers=auth_headers(token))
    assert response.status_code == 200, response.text
    _assert_user_shape(response.json(), email=user["email"])


def test_me_rejects_garbage_token(client, expect_error):
    response = client.get(f"{API}/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    expect_error(response, 401, "unauthorized")


def test_profile_update_persists(client, farmer, auth_headers):
    user, token = farmer
    update = {
        "display_name": "Asha Patil",
        "phone": "9" + str(__import__("uuid").uuid4().int % 10**9).zfill(9),
        "district": "Pune",
        "state": "Maharashtra",
        "farm_size_acres": 2.5,
        "soil_type": "loam",
        "primary_crops": ["Tomato", "Onion"],
        "language": "hi",
    }
    response = client.put(f"{API}/auth/profile", json=update, headers=auth_headers(token))
    assert response.status_code == 200, response.text
    body = response.json()
    for key, value in update.items():
        assert body[key] == value, f"profile field {key!r} not updated: {body!r}"

    me = client.get(f"{API}/auth/me", headers=auth_headers(token))
    assert me.status_code == 200, me.text
    for key, value in update.items():
        assert me.json()[key] == value, f"profile field {key!r} not persisted: {me.json()!r}"


def test_profile_cannot_escalate_role(client, farmer, auth_headers):
    user, token = farmer
    response = client.put(
        f"{API}/auth/profile",
        json={"display_name": "Escalate", "role": "admin", "is_active": False},
        headers=auth_headers(token),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["role"] == "farmer", "PUT /auth/profile must not allow role escalation"
    assert body["is_active"] is True, "PUT /auth/profile must not allow self-deactivation"
    me = client.get(f"{API}/auth/me", headers=auth_headers(token)).json()
    assert me["role"] == "farmer"


def test_password_hash_is_bcrypt_not_plaintext(client, db):
    from conftest import model_by_tablename

    email = f"bcrypt-{__import__('uuid').uuid4().hex[:10]}@example.com"
    phone = "9" + str(__import__("uuid").uuid4().int % 10**9).zfill(9)
    response = client.post(
        f"{API}/auth/register",
        json={"email": email, "password": PASSWORD, "phone": phone},
    )
    assert response.status_code == 201, response.text
    user_model = model_by_tablename("users")
    row = db.query(user_model).filter(user_model.email == email).one()
    assert row.password_hash != PASSWORD
    assert row.password_hash.startswith("$2"), f"expected bcrypt hash, got {row.password_hash[:12]!r}"


def test_demo_allowed_when_enabled(client):
    """§3 #6: POST /auth/demo works when ALLOW_DEMO=true (test env)."""
    response = client.post(f"{API}/auth/demo")
    assert response.status_code == 200, (
        f"POST {API}/auth/demo should succeed with ALLOW_DEMO=true; got {response.status_code}: {response.text[:400]}"
    )
    data = response.json()
    assert isinstance(data.get("token"), str) and data["token"]
    _assert_user_shape(data["user"], email=data["user"]["email"])
    assert data["user"]["role"] == "farmer"


def test_demo_returns_404_when_disabled(isolated_json):
    """§3 #6: demo endpoint must be absent (404 envelope) when ALLOW_DEMO=false."""
    result = isolated_json(
        """
response = client.post('/api/auth/demo')
results['status'] = response.status_code
results['body'] = response.json() if response.headers.get('content-type','').startswith('application/json') else response.text
results['request_id'] = response.headers.get('X-Request-ID')
print('__RESULT__' + json.dumps(results))
""",
        {"ALLOW_DEMO": "false"},
    )
    assert result["status"] == 404, f"expected 404 with ALLOW_DEMO=false, got {result}"
    body = result["body"]
    assert isinstance(body, dict) and "error" in body, f"expected error envelope, got {body!r}"
    assert body["error"]["code"] == "not_found", f"wrong error code: {body['error']!r}"
