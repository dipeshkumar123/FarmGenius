"""Scheme-list tests: filters must be literal, not silently widened.

The endpoint serves a static national list. An earlier version fell back to
*every* scheme when a crop matched nothing, so the UI could show a scheme the
farmer's crop never appeared in. These tests pin the honest behaviour.
"""

from __future__ import annotations

API = "/api"


def test_schemes_list_returns_national_entries(client):
    response = client.get(f"{API}/schemes")
    assert response.status_code == 200, response.text
    schemes = response.json()["schemes"]
    assert schemes, "the national scheme list should not be empty"
    assert "PM-KISAN" in {scheme["scheme_name"] for scheme in schemes}
    for scheme in schemes:
        assert scheme["state"] == "All India"
        assert scheme["link"].startswith("https://")


def test_unmatched_crop_filter_returns_nothing(client):
    response = client.get(f"{API}/schemes", params={"crop": "dragonfruit"})
    assert response.status_code == 200, response.text
    assert response.json()["schemes"] == []


def test_crop_filter_matches_scheme_text(client):
    response = client.get(f"{API}/schemes", params={"crop": "insurance"})
    assert response.status_code == 200, response.text
    names = [scheme["scheme_name"] for scheme in response.json()["schemes"]]
    assert names == ["Pradhan Mantri Fasal Bima Yojana"]


def test_state_filter_keeps_national_schemes(client):
    response = client.get(f"{API}/schemes", params={"state": "Maharashtra"})
    assert response.status_code == 200, response.text
    schemes = response.json()["schemes"]
    assert len(schemes) == len(client.get(f"{API}/schemes").json()["schemes"])
