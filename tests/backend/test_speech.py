"""Tests for the server voice behind the chat "Listen" button.

The speech provider is always replaced, so these tests never touch the
network. They pin the voice per language, the streamed audio response and the
two failure answers.
"""

from __future__ import annotations

import pytest

from src.services import speech_model

FAKE_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00fake-mp3-bytes"


def _fake_synthesize(*_args, **_kwargs):
    async def stream():
        yield FAKE_MP3

    return stream()


def test_voice_map_covers_the_six_app_languages() -> None:
    assert set(speech_model.VOICES) == {"en", "hi", "kn", "mr", "ta", "te"}
    assert speech_model.voice_for("en") == "en-IN-NeerjaExpressiveNeural"
    assert speech_model.voice_for("hi") == "hi-IN-SwaraNeural"
    assert speech_model.voice_for("kn") == "kn-IN-SapnaNeural"
    assert speech_model.voice_for("mr") == "mr-IN-AarohiNeural"
    assert speech_model.voice_for("ta") == "ta-IN-PallaviNeural"
    assert speech_model.voice_for("te") == "te-IN-ShrutiNeural"


def test_unknown_language_falls_back_to_indian_english() -> None:
    assert speech_model.voice_for("fr") == "en-IN-NeerjaExpressiveNeural"
    assert speech_model.voice_for(None) == "en-IN-NeerjaExpressiveNeural"
    # Region codes and case are accepted.
    assert speech_model.voice_for("HI-in") == "hi-IN-SwaraNeural"


def test_normalize_text_collapses_space_and_caps_length() -> None:
    assert speech_model.normalize_text("  hello \n\n farmer  ") == "hello farmer"
    assert speech_model.normalize_text(None) == ""
    assert len(speech_model.normalize_text("x" * 5000)) == speech_model.MAX_TEXT_CHARS


def test_spoken_text_reads_prices_and_dates_like_a_person() -> None:
    spoken = speech_model.spoken_text(
        "The price of Gram (Chana) is 9,250 rupees per quintal on 11 Dec 2026."
    )
    assert spoken == "The price of Gram (Chana) is 9,250 rupees per quintal on 11 Dec 2026."

    assert (
        speech_model.spoken_text("9250.0 INR/quintal as of 2026-12-11")
        == "9250 rupees per quintal as of 11 December 2026"
    )
    assert "percent" in speech_model.spoken_text("नमी: 52%")
    assert speech_model.spoken_text(None) == ""


def test_spoken_text_skips_markdown_and_symbols() -> None:
    spoken = speech_model.spoken_text(
        "## Today's price 🌾\n- **Tomato**: ₹1200/quintal\n- Weather: 28°C"
    )
    assert "*" not in spoken and "#" not in spoken
    assert "🌾" not in spoken
    assert "rupees" in spoken and "per quintal" in spoken
    assert "28 degrees Celsius" in spoken


def test_speech_route_streams_mp3(client, monkeypatch) -> None:
    monkeypatch.setattr(speech_model, "synthesize", _fake_synthesize)

    response = client.post(
        "/api/chat/speech",
        json={"text": "Your tomato leaves have early blight.", "language": "hi"},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/mpeg")
    assert response.headers["cache-control"] == "no-store"
    assert response.content == FAKE_MP3


def test_speech_route_rejects_blank_text(client) -> None:
    response = client.post("/api/chat/speech", json={"text": "   ", "language": "en"})

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_text"


def test_speech_route_rejects_text_over_the_cap(client) -> None:
    response = client.post(
        "/api/chat/speech", json={"text": "x" * 1300, "language": "en"}
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_speech_route_reports_a_broken_provider(client, monkeypatch) -> None:
    async def no_audio(*_args, **_kwargs):
        if False:  # pragma: no cover - keeps this an async generator
            yield b""

    monkeypatch.setattr(speech_model, "synthesize", no_audio)

    response = client.post(
        "/api/chat/speech", json={"text": "Hello farmer", "language": "en"}
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "speech_unavailable"


@pytest.mark.parametrize("language", ["en", "hi", "kn", "mr", "ta", "te"])
def test_speech_route_accepts_every_app_language(client, monkeypatch, language) -> None:
    monkeypatch.setattr(speech_model, "synthesize", _fake_synthesize)

    response = client.post(
        "/api/chat/speech", json={"text": "Namaste farmer", "language": language}
    )

    assert response.status_code == 200
    assert response.content == FAKE_MP3
