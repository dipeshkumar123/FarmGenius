"""Disease API tests: honest coverage, abstention and upload validation.

The scan page repeats whatever these endpoints say, so the tests pin the three
promises the UI relies on: reported coverage matches the bundled model, a weak
match is reported as uncertain instead of a guess, and a non-image upload is
rejected before the model runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

API = "/api"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _class_map() -> dict:
    return json.loads((PROJECT_ROOT / "models" / "disease_class_map.json").read_text(encoding="utf-8"))


def _disease_db() -> dict:
    return json.loads((PROJECT_ROOT / "data" / "disease_database.json").read_text(encoding="utf-8"))


def test_classes_report_real_coverage(client):
    """Coverage must come from the model, not from a marketing list."""
    response = client.get(f"{API}/diseases/classes")
    assert response.status_code == 200, response.text
    body = response.json()

    classes = _class_map()["classes"]
    assert body["conditions"] == len(classes)
    assert body["healthy_check"] is True
    assert isinstance(body["ready"], bool)
    assert body["model"]["disclaimer"].strip()

    database = _disease_db()
    expected_crops = sorted({database[name]["crop"] for name in classes if name in database})
    assert expected_crops, "the class map must resolve to curated crops"
    if body["ready"]:
        assert body["crops"] == expected_crops
    # Crops the model has no images for must never be advertised.
    assert "Potato" not in body["crops"]
    assert "Rice" not in body["crops"]


class _StubModel:
    """Stands in for the real model so the abstention path is deterministic."""

    def __init__(self, result: dict) -> None:
        self._result = result

    def identify_disease_from_image(self, image_path: str, crop: str | None = None) -> dict:
        return self._result

    def coverage(self) -> dict:  # pragma: no cover - the route no longer asks
        raise AssertionError("detect must not call coverage() as well")


def _weak_match() -> dict:
    return {
        "found": True,
        "status": "abstained",
        "margin": 0.02,
        "entropy": 2.9,
        "message": "The model is not decisive enough for a diagnosis from this image.",
        "results": [
            {
                "name": "Maize leaf spot",
                "confidence": 0.41,
                "crop": "Maize",
                "type": "Fungal",
                "symptoms": ["Small brown spots"],
                "treatment": ["Apply fungicide"],
            },
            {
                "name": "Maize streak virus",
                "confidence": 0.39,
                "crop": "Maize",
                "type": "Viral",
                "symptoms": ["Yellow streaks on leaves"],
                "treatment": ["Control leafhoppers"],
            },
        ],
    }


def test_weak_match_is_reported_as_uncertain(client, monkeypatch):
    """Two close guesses must not become a named disease or advice."""
    import src.routers.main as main_router

    monkeypatch.setattr(main_router, "get_disease_model", lambda: _StubModel(_weak_match()))

    response = client.post(
        f"{API}/diseases/detect",
        files={"file": ("leaf.jpg", b"\xff\xd8\xff\xe0fake-jpeg", "image/jpeg")},
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["detected"] is False
    assert body["is_healthy"] is False
    assert body["uncertain"] is True
    assert body["disease_name"] is None
    assert body["disease_type"] is None
    assert body["crop"] is None, "an uncertain result must not name a crop"
    assert body["severity"] == "none"
    assert body["confidence"] == pytest.approx(0.41, abs=1e-4)
    assert "not confident" in body["message"].lower()

    # No regime, dose or symptoms for a guess.
    assert body["symptoms"] == []
    assert body["guidance"] == []
    assert body["treatment"] == {"organic": None, "chemical": None, "dosage": None}

    # The candidates stay visible so the UI can offer "Other matches".
    assert [row["disease_name"] for row in body["top_predictions"]] == [
        "Maize leaf spot",
        "Maize streak virus",
    ]
    assert "coverage" not in body, "coverage belongs to GET /diseases/classes only"


def test_non_image_upload_is_rejected(client, expect_error):
    response = client.post(
        f"{API}/diseases/detect",
        files={"file": ("notes.txt", b"this is not an image", "text/plain")},
    )
    expect_error(response, status=415, code="unsupported_media_type")
