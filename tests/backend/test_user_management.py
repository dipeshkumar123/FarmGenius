"""Account security and admin user-management contract tests.

Covers lockout, session revocation, password change/reset, account deletion
and the admin status/role guards added for production readiness.
"""

from __future__ import annotations

from typing import Any, Dict

from conftest import unique_email, unique_phone

API = "/api"
PASSWORD = "FarmGenius1"
NEW_PASSWORD = "NewSecret99"


def _register(client, *, phone: str | None = None) -> tuple[Dict[str, Any], str]:
    payload: Dict[str, Any] = {
        "email": unique_email(),
        "password": PASSWORD,
        "display_name": "Security Farmer",
        "phone": phone or unique_phone(),
    }
    response = client.post(f"{API}/auth/register", json=payload)
    assert response.status_code == 201, response.text
    data = response.json()
    return data["user"], data["token"]


def _login(client, email: str, password: str = PASSWORD):
    return client.post(f"{API}/auth/login", json={"email": email, "password": password})


def _me(client, token: str):
    return client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})


def test_failed_logins_lock_the_account(client, expect_error):
    user, _token = _register(client)
    for _ in range(4):
        response = _login(client, user["email"], "WrongPass1")
        expect_error(response, 401, "unauthorized")

    response = _login(client, user["email"], "WrongPass1")
    expect_error(response, 429, "account_locked")
    assert response.headers.get("Retry-After")

    # The correct password does not bypass the temporary lock.
    locked = _login(client, user["email"], PASSWORD)
    expect_error(locked, 429, "account_locked")


def test_successful_login_clears_failed_attempts(client):
    user, _token = _register(client)
    for _ in range(3):
        _login(client, user["email"], "WrongPass1")
    assert _login(client, user["email"], PASSWORD).status_code == 200
    for _ in range(4):
        _login(client, user["email"], "WrongPass1")
    # Four new failures after a success must not lock (counter was reset).
    assert _login(client, user["email"], PASSWORD).status_code == 200


def test_change_password_revokes_old_tokens(client, expect_error):
    user, token = _register(client)

    bad = client.post(
        f"{API}/auth/change-password",
        json={"current_password": "WrongPass1", "new_password": NEW_PASSWORD},
        headers={"Authorization": f"Bearer {token}"},
    )
    expect_error(bad, 400, "validation_error")

    weak = client.post(
        f"{API}/auth/change-password",
        json={"current_password": PASSWORD, "new_password": "abcdefgh"},
        headers={"Authorization": f"Bearer {token}"},
    )
    expect_error(weak, 422, "validation_error")

    changed = client.post(
        f"{API}/auth/change-password",
        json={"current_password": PASSWORD, "new_password": NEW_PASSWORD},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert changed.status_code == 200, changed.text
    new_token = changed.json()["token"]
    assert new_token != token

    # The token used for the change is stale; the returned one works.
    expect_error(_me(client, token), 401, "unauthorized")
    assert _me(client, new_token).status_code == 200

    assert _login(client, user["email"], PASSWORD).status_code == 401
    assert _login(client, user["email"], NEW_PASSWORD).status_code == 200


def test_logout_revokes_every_session(client, expect_error):
    user, token = _register(client)
    other = _login(client, user["email"]).json()["token"]

    response = client.post(
        f"{API}/auth/logout", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200, response.text
    expect_error(_me(client, token), 401, "unauthorized")
    expect_error(_me(client, other), 401, "unauthorized")


def test_profile_rejects_phone_used_by_another_account(client, expect_error):
    _first, first_token = _register(client)
    second_user, _second_token = _register(client)

    response = client.put(
        f"{API}/auth/profile",
        json={"phone": second_user["phone"]},
        headers={"Authorization": f"Bearer {first_token}"},
    )
    expect_error(response, 409, "conflict")


def test_password_reset_with_otp(client, otp):
    user, _token = _register(client)
    issued = otp(phone=user["phone"])
    assert issued["response"].status_code == 200, issued["response"].text

    confirm = client.post(
        f"{API}/auth/password-reset/confirm",
        json={
            "phone": user["phone"],
            "otp": issued["code"],
            "new_password": NEW_PASSWORD,
        },
    )
    assert confirm.status_code == 200, confirm.text
    assert _login(client, user["email"], NEW_PASSWORD).status_code == 200


def test_password_reset_rejects_bad_otp(client, expect_error):
    user, _token = _register(client)
    client.post(f"{API}/auth/password-reset/request", json={"phone": user["phone"]})
    response = client.post(
        f"{API}/auth/password-reset/confirm",
        json={"phone": user["phone"], "otp": "000000", "new_password": NEW_PASSWORD},
    )
    expect_error(response, 401, "unauthorized")


def test_delete_account_requires_password_and_removes_user(client, expect_error):
    user, token = _register(client)

    wrong = client.request(
        "DELETE",
        f"{API}/auth/me",
        json={"password": "WrongPass1"},
        headers={"Authorization": f"Bearer {token}"},
    )
    expect_error(wrong, 400, "validation_error")

    deleted = client.request(
        "DELETE",
        f"{API}/auth/me",
        json={"password": PASSWORD},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["deleted"] is True
    expect_error(_me(client, token), 401, "unauthorized")
    assert _login(client, user["email"], PASSWORD).status_code == 401


def test_admin_can_deactivate_and_reactivate(client, admin, set_role, register_user, expect_error):
    _admin_user, admin_token = admin
    target_user, target_token = register_user()
    headers = {"Authorization": f"Bearer {admin_token}"}

    off = client.put(
        f"{API}/admin/users/{target_user['user_id']}/status",
        json={"is_active": False},
        headers=headers,
    )
    assert off.status_code == 200, off.text
    assert off.json()["is_active"] is False
    expect_error(_me(client, target_token), 401, "unauthorized")
    assert _login(client, target_user["email"]).status_code == 401

    on = client.put(
        f"{API}/admin/users/{target_user['user_id']}/status",
        json={"is_active": True},
        headers=headers,
    )
    assert on.status_code == 200, on.text
    assert on.json()["is_active"] is True
    assert _login(client, target_user["email"]).status_code == 200


def test_admin_cannot_change_own_role_or_status(client, admin, expect_error):
    admin_user, token = admin
    headers = {"Authorization": f"Bearer {token}"}

    role = client.put(
        f"{API}/admin/users/{admin_user['user_id']}/role",
        json={"role": "farmer"},
        headers=headers,
    )
    expect_error(role, 400, "validation_error")

    status = client.put(
        f"{API}/admin/users/{admin_user['user_id']}/status",
        json={"is_active": False},
        headers=headers,
    )
    expect_error(status, 400, "validation_error")


def test_role_change_revokes_the_users_token(client, admin):
    _admin_user, admin_token = admin
    target_user, target_token = _register(client)
    headers = {"Authorization": f"Bearer {admin_token}"}

    response = client.put(
        f"{API}/admin/users/{target_user['user_id']}/role",
        json={"role": "expert"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    assert response.json()["role"] == "expert"
    assert _me(client, target_token).status_code == 401


def test_admin_user_list_filters_by_search_role_and_status(client, admin, register_user):
    _admin_user, admin_token = admin
    expert_user, _token = register_user(email=unique_email("searchable"))
    set_role_payload = {"role": "expert"}
    client.put(
        f"{API}/admin/users/{expert_user['user_id']}/role",
        json=set_role_payload,
        headers={"Authorization": f"Bearer {admin_token}"},
    )

    headers = {"Authorization": f"Bearer {admin_token}"}
    by_role = client.get(f"{API}/admin/users", params={"role": "expert"}, headers=headers)
    assert by_role.status_code == 200, by_role.text
    assert [u["user_id"] for u in by_role.json()["users"]] == [expert_user["user_id"]]

    by_search = client.get(
        f"{API}/admin/users", params={"q": "searchable"}, headers=headers
    )
    assert by_search.status_code == 200, by_search.text
    assert [u["user_id"] for u in by_search.json()["users"]] == [expert_user["user_id"]]

    active = client.get(
        f"{API}/admin/users", params={"is_active": "true"}, headers=headers
    )
    assert active.status_code == 200, active.text
    assert all(user["is_active"] for user in active.json()["users"])


def test_last_admin_cannot_delete_own_account(client, admin, expect_error):
    _admin_user, token = admin
    response = client.request(
        "DELETE",
        f"{API}/auth/me",
        json={"password": PASSWORD},
        headers={"Authorization": f"Bearer {token}"},
    )
    expect_error(response, 409, "conflict")
