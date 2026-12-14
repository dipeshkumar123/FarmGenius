"""Translation and capability-honesty tests for the chat feature.

Chat answers are translated to the selected language. The Google provider is
rate-limited without credentials, so a keyless fallback is required; when every
provider fails the original text must be returned rather than fabricating a
translation.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from src.services import chatbot as chatbot_module
from src.services import language_model as language_model_module
from src.services.chatbot import FarmChatbot
from src.services.language_model import LanguageModel

UI_LANGUAGES = {"en", "hi", "kn", "te", "ta", "mr"}


class _FakeResponse:
    def __init__(self, translated: str) -> None:
        self._translated = translated

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Dict[str, Any]:
        return {"responseData": {"translatedText": self._translated}}


class _FailingGoogleTranslator:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def translate(self, text: str) -> str:  # pragma: no cover - raises
        raise RuntimeError("429 Too Many Requests")


def _model(tmp_path) -> LanguageModel:
    model = LanguageModel(data_dir=str(tmp_path / "languages"))
    model.translator_available = True
    return model


def test_supported_languages_cover_the_ui_languages(tmp_path) -> None:
    supported = set(_model(tmp_path).get_supported_languages())
    assert UI_LANGUAGES <= supported, f"missing UI languages: {sorted(UI_LANGUAGES - supported)}"


def test_translate_falls_back_to_mymemory_when_google_fails(tmp_path, monkeypatch) -> None:
    model = _model(tmp_path)
    monkeypatch.setattr(language_model_module, "GoogleTranslator", _FailingGoogleTranslator)

    calls: List[Dict[str, Any]] = []

    def fake_get(url, params=None, timeout=None):
        calls.append({"url": url, "params": params})
        return _FakeResponse(f"अनुवादित {len(calls)}")

    monkeypatch.setattr(language_model_module.requests, "get", fake_get)

    assert model.translate("The price of wheat is 2450 rupees.", "hi") == "अनुवादित 1"
    assert calls and calls[0]["params"]["langpair"] == "en|hi"


def test_translated_answer_is_cached(tmp_path, monkeypatch) -> None:
    model = _model(tmp_path)
    monkeypatch.setattr(language_model_module, "GoogleTranslator", _FailingGoogleTranslator)

    calls = {"count": 0}

    def fake_get(url, params=None, timeout=None):
        calls["count"] += 1
        return _FakeResponse("ಅನುವಾದ")

    monkeypatch.setattr(language_model_module.requests, "get", fake_get)

    assert model.translate("Tomato leaf blight.", "kn") == "ಅನುವಾದ"
    assert model.translate("Tomato leaf blight.", "kn") == "ಅನುವಾದ"
    assert calls["count"] == 1, "identical answers must not be translated twice"


def test_translation_failure_returns_original_text(tmp_path, monkeypatch) -> None:
    model = _model(tmp_path)
    monkeypatch.setattr(language_model_module, "GoogleTranslator", _FailingGoogleTranslator)

    def failing_get(*args, **kwargs):
        raise OSError("network disabled")

    monkeypatch.setattr(language_model_module.requests, "get", failing_get)

    original = "The price of wheat is 2450 rupees."
    assert model.translate(original, "hi") == original


class _SlowGoogleTranslator:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def translate(self, text: str) -> str:
        time.sleep(1.0)
        return "too late"


def test_google_timeout_falls_back_quickly(tmp_path, monkeypatch) -> None:
    """A hung Google request must not delay the answer; MyMemory takes over."""
    model = _model(tmp_path)
    model.GOOGLE_TIMEOUT_SECONDS = 0.2
    monkeypatch.setattr(language_model_module, "GoogleTranslator", _SlowGoogleTranslator)
    monkeypatch.setattr(
        language_model_module.requests,
        "get",
        lambda *args, **kwargs: _FakeResponse("ಫಲಿತಾಂಶ"),
    )

    started = time.monotonic()
    result = model.translate("Tomato leaf blight is a fungal disease.", "kn")
    elapsed = time.monotonic() - started

    assert result == "ಫಲಿತಾಂಶ"
    assert elapsed < 0.9, f"fallback waited {elapsed:.2f}s for the hung Google call"


class _StubLanguageModel:
    def __init__(self) -> None:
        self.calls: List[tuple] = []

    def translate(self, text: str, target_lang: str, source_lang: Optional[str] = None) -> str:
        self.calls.append((text, target_lang))
        return f"[{target_lang}] {text}"


def _patch_translate_enabled(monkeypatch, enabled: bool) -> None:
    monkeypatch.setattr(
        chatbot_module, "get_settings", lambda: SimpleNamespace(translate_enabled=enabled)
    )


def test_process_query_translates_the_answer(monkeypatch) -> None:
    _patch_translate_enabled(monkeypatch, True)
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.language_model = _StubLanguageModel()
    bot.conversation_history = {}

    response = bot.process_query("hello", target_lang="hi")

    assert bot.language_model.calls, "the chatbot must translate when a language is selected"
    assert response["response_text"].startswith("[hi] ")
    assert response["language"] == "hi"


def test_process_query_skips_translation_when_disabled(monkeypatch) -> None:
    """TRANSLATE_ENABLED=false must keep answer text on this server."""
    _patch_translate_enabled(monkeypatch, False)
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.language_model = _StubLanguageModel()
    bot.conversation_history = {}

    response = bot.process_query("hello", target_lang="hi")

    assert bot.language_model.calls == [], "no translation request may leave the server"
    assert not response["response_text"].startswith("[hi] ")
    assert "language" not in response


def test_feature_health_reports_llm_only_when_configured() -> None:
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.faq_model = object()
    bot.crop_model = object()
    bot.disease_model = object()
    bot.deepseek_model = type("Client", (), {"available": False})()

    assert bot.feature_health()["llm"] is False, "an unkeyed client cannot answer LLM queries"

    bot.deepseek_model.available = True
    assert bot.feature_health()["llm"] is True
