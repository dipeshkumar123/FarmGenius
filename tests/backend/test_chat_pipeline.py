"""Pipeline tests: routing tiers, the translation gate, logging and the API contract.

These exercise ``FarmChatbot.process_query`` end to end with fake models, so the
behaviour is pinned without a network call or a real provider key.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.services.chatbot import FAQ_MATCH_THRESHOLD, NO_ANSWER, FarmChatbot

API = "/api"


class _FaqRecorder:
    """FAQ stand-in that records the similarity threshold it was called with."""

    def __init__(self, found: bool = False, answer: str = "", score: float = 0.9):
        self.found = found
        self.answer = answer
        self.score = score
        self.thresholds: list[float | None] = []

    def get_answer(self, query, threshold=None, max_results=3):
        self.thresholds.append(threshold)
        if not self.found:
            return {"found_answer": False, "results": []}
        return {
            "found_answer": True,
            "results": [
                {
                    "question": "curated question",
                    "answer": self.answer,
                    "score": self.score,
                }
            ],
        }


class _FakeLlm:
    """LLM stand-in returning one canned result and recording its context."""

    def __init__(self, result: dict):
        self.result = result
        self.contexts: list[dict] = []

    def generate_response(self, query, context=None):
        self.contexts.append(context or {})
        return dict(self.result)


class _FakeLanguageModel:
    def __init__(self, translated: str):
        self.translated = translated
        self.calls = 0

    def translate(self, text, language):
        self.calls += 1
        return self.translated


class _FakeDiseaseModel:
    class_names = ["Wheat rust"]
    disease_db = {
        "Wheat rust": {
            "crop": "Wheat",
            "type": "Fungal",
            "symptoms": ["Orange pustules on leaves"],
            "treatment": ["Grow resistant varieties"],
        }
    }


def _bot(**overrides) -> FarmChatbot:
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.conversation_history = {}
    bot._last_scheme = {}
    bot.faq_model = None
    bot.deepseek_model = None
    bot.language_model = None
    bot.disease_model = None
    bot.price_model = None
    bot.weather_model = None
    bot.crop_model = None
    for name, value in overrides.items():
        setattr(bot, name, value)
    return bot


def test_faq_lookup_uses_the_stricter_threshold() -> None:
    faq = _FaqRecorder(found=True, answer="Add organic matter every season.", score=0.9)
    bot = _bot(faq_model=faq)

    bot.process_query("What is crop rotation?")

    assert faq.thresholds == [FAQ_MATCH_THRESHOLD]
    assert FAQ_MATCH_THRESHOLD >= 0.4, "a low threshold is what produced confident nonsense"


def test_low_similarity_answer_is_not_served_as_faq() -> None:
    faq = _FaqRecorder(found=False)
    llm = _FakeLlm(
        {
            "response_text": "Ask your KVK before changing any dose.",
            "found": True,
            "validated": True,
            "source": "deepseek_api",
            "confidence": 0.8,
        }
    )
    bot = _bot(faq_model=faq, deepseek_model=llm)

    result = bot.process_query("how do I store onions for six months")

    assert llm.contexts, "no FAQ match must reach the LLM"
    assert result["source"] == "deepseek_api"
    assert result["validated"] is True


def test_english_llm_answer_is_not_served_to_a_hindi_farmer(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.chatbot.get_settings",
        lambda: SimpleNamespace(translate_enabled=True),
    )
    llm = _FakeLlm(
        {
            "response_text": "Apply urea after the first irrigation.",
            "found": True,
            "validated": True,
            "source": "deepseek_api",
            "confidence": 0.8,
        }
    )
    # Translation failed and handed back the English text.
    language = _FakeLanguageModel("Apply urea after the first irrigation.")
    bot = _bot(deepseek_model=llm, language_model=language)

    result = bot.process_query("how do I store onions", target_lang="hi")

    assert language.calls == 1
    assert result["response_text"] == NO_ANSWER["hi"]
    assert result["source"] == "static"


def test_rejected_llm_answer_falls_back_to_the_local_record() -> None:
    llm = _FakeLlm(
        {
            "response_text": "bad answer",
            "found": False,
            "validated": False,
            "source": "deepseek_api",
            "confidence": 0.0,
        }
    )
    bot = _bot(deepseek_model=llm, disease_model=_FakeDiseaseModel())

    result = bot.process_query("how do I control yellow rust in wheat")

    assert result["source"] == "disease_model"
    assert "Wheat rust" in result["response_text"]
    assert "bad answer" not in result["response_text"]


def test_rejected_answer_with_no_local_record_gets_the_kvk_reply() -> None:
    llm = _FakeLlm(
        {"response_text": "bad", "found": False, "validated": False, "source": "deepseek_api"}
    )
    bot = _bot(deepseek_model=llm)

    result = bot.process_query("what is the best way to store onions")

    assert result["response_text"] == NO_ANSWER["en"]
    assert result["confidence"] == 0.0


def test_disease_record_is_passed_to_the_llm_as_grounding() -> None:
    llm = _FakeLlm(
        {
            "response_text": "Remove infected leaves and ask your KVK.",
            "found": True,
            "validated": True,
            "source": "deepseek_api",
        }
    )
    bot = _bot(deepseek_model=llm, disease_model=_FakeDiseaseModel())

    bot.process_query("what do I spray for yellow rust in wheat")

    assert "Wheat rust" in llm.contexts[0].get("grounding", "")


def test_every_served_answer_is_logged(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CHAT_LEARNING_DIR", str(tmp_path))
    bot = _bot()

    bot.process_query("hello", user_id="u-1")

    log = tmp_path / "answers.jsonl"
    assert log.exists(), "a served answer must reach the learning log"
    row = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert row["intent"] == "greeting"
    assert row["validated"] is True
    assert row["user_id"] == "u-1"


def test_chat_route_reports_validation_flags(client, farmer, auth_headers) -> None:
    _user, token = farmer

    response = client.post(
        f"{API}/chat",
        json={"query": "गेहूं का भाव", "language": "hi"},
        headers=auth_headers(token),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["validated"] is True
    assert body["truncated"] is False


def test_offline_pack_exposes_curated_answers_and_schemes(client) -> None:
    response = client.get(f"{API}/chat/offline-pack")

    assert response.status_code == 200, response.text
    pack = response.json()
    assert pack["faq"], "offline answers must be available"
    assert pack["schemes"], "schemes must be available offline"
    assert {"name", "eligibility", "link"} <= set(pack["schemes"][0])
    assert all(set(row) == {"q", "a"} for row in pack["faq"])


# ── Language handling ────────────────────────────────────────────────────────

HINDI_ANSWER = (
    "मिट्टी की नमी जाँचने के बाद ही सिंचाई करें। खरपतवार अभी हटा दें। "
    "किसी भी छिड़काव से पहले उत्पाद का लेबल पढ़ें।"
)


def test_a_hindi_answer_is_rejected_when_english_was_asked() -> None:
    from src.services.answer_validator import validate_answer

    check = validate_answer(HINDI_ANSWER, "en")

    assert check.ok is False
    assert "wrong-language" in check.reasons


def test_an_english_answer_with_one_hindi_word_still_passes() -> None:
    from src.services.answer_validator import validate_answer

    check = validate_answer(
        "Irrigate only after checking soil moisture, and ask your KVK (कृषि विज्ञान केंद्र) for local advice.",
        "en",
    )

    assert check.ok is True


def test_hindi_answer_is_not_translated_into_hindi_again(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.services.chatbot.get_settings",
        lambda: SimpleNamespace(translate_enabled=True),
    )
    llm = _FakeLlm(
        {
            "response_text": HINDI_ANSWER,
            "found": True,
            "validated": True,
            "source": "deepseek_api",
        }
    )
    language = _FakeLanguageModel("should not be used")
    bot = _bot(deepseek_model=llm, language_model=language)

    result = bot.process_query("मिट्टी की नमी कैसे जाँचें", target_lang="hi")

    assert language.calls == 0
    assert result["response_text"] == HINDI_ANSWER


def test_prompt_tells_the_model_which_language_to_answer_in() -> None:
    from src.services.deepseek_model import DeepSeekModel

    model = DeepSeekModel.__new__(DeepSeekModel)

    english = model._prepare_prompt("what is crop rotation", {"language": "en"})
    kannada = model._prepare_prompt("what is crop rotation", {"language": "kn"})

    assert "whole answer in English" in english
    assert "Kannada" in kannada


def test_small_talk_is_treated_as_a_greeting() -> None:
    bot = _bot()

    for query in ("what's up", "how are you", "Namaste"):
        assert bot._detect_intent(query) == "greeting", query


def test_structure_only_check_accepts_a_non_english_answer() -> None:
    from src.services.answer_validator import validate_answer

    check = validate_answer(HINDI_ANSWER, None)

    assert check.ok is True


def test_llm_answer_in_the_wrong_language_is_replaced() -> None:
    llm = _FakeLlm(
        {
            "response_text": HINDI_ANSWER,
            "found": True,
            "validated": True,
            "source": "deepseek_api",
        }
    )
    bot = _bot(deepseek_model=llm)

    result = bot.process_query("how do I store onions", target_lang="en")

    assert result["response_text"] == NO_ANSWER["en"]
    assert HINDI_ANSWER not in result["response_text"]


def test_conversation_messages_merges_and_drops_leading_assistant() -> None:
    from src.services.deepseek_model import _conversation_messages

    turns = [
        {"role": "bot", "text": "Welcome!"},
        {"role": "user", "text": "My tomato leaves have yellow spots."},
        {"role": "user", "text": "Mostly on lower leaves."},
        {"role": "bot", "text": "That can be early blight or nutrient deficiency."},
    ]

    msgs = _conversation_messages(turns)

    assert msgs == [
        {
            "role": "user",
            "content": "My tomato leaves have yellow spots.\n\nMostly on lower leaves.",
        },
        {
            "role": "assistant",
            "content": "That can be early blight or nutrient deficiency.",
        },
    ]


def test_generate_response_includes_history_and_skips_faq_shortcut(monkeypatch) -> None:
    from src.services.deepseek_model import DeepSeekModel

    class _MustNotCallFaq:
        def __init__(self, *args, **kwargs):
            raise AssertionError("FAQ shortcut must not run when conversation history is present")

    monkeypatch.setattr("src.services.faq_model.FAQModel", _MustNotCallFaq)
    model = DeepSeekModel.__new__(DeepSeekModel)
    model.max_tokens = 1000
    model.max_tokens_retry = 1600
    model.temperature = 0.7

    seen_messages: list[list[dict]] = []

    def fake_chat(messages, temperature=0.7, max_tokens=1000):
        seen_messages.append(messages)
        return {
            "found": True,
            "finish_reason": "stop",
            "response": "Apply neem oil only in the evening and check your local KVK for exact spacing.",
        }

    model.chat = fake_chat  # type: ignore[assignment]
    result = model.generate_response(
        "Please tell me more about that.",
        {
            "language": "en",
            "conversation": [
                {"role": "user", "text": "How do I manage aphids on mustard?"},
                {"role": "bot", "text": "Spray neem oil or plain water first."},
            ],
        },
    )

    assert result["validated"] is True
    roles = [m["role"] for m in seen_messages[0]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "aphids on mustard" in seen_messages[0][1]["content"]
    assert "Please tell me more" in seen_messages[0][3]["content"]


def test_chat_route_forwards_history_to_chatbot(client, farmer, auth_headers, monkeypatch) -> None:
    _user, token = farmer
    recorded: list[dict] = []

    class _RecordingBot:
        def process_query(self, **kwargs):
            recorded.append(kwargs)
            return {
                "response_text": "Keep checking the leaves every three days.",
                "intent": "unknown",
                "confidence": 0.8,
                "source": "deepseek_api",
                "validated": True,
                "truncated": False,
            }

    monkeypatch.setattr("src.routers.main.get_chatbot", lambda: _RecordingBot())

    response = client.post(
        f"{API}/chat",
        json={
            "query": "Please tell me more about that.",
            "language": "en",
            "history": [
                {"role": "user", "text": "How do I store onions?"},
                {"role": "bot", "text": "Cure bulbs for 10 days before storing."},
            ],
        },
        headers=auth_headers(token),
    )

    assert response.status_code == 200, response.text
    assert recorded[0]["history"] == [
        {"role": "user", "text": "How do I store onions?"},
        {"role": "bot", "text": "Cure bulbs for 10 days before storing."},
    ]
