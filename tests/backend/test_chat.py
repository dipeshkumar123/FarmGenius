"""Chat contract tests — intent routing, honest sources and no invented data.

The chat UI offers quick replies in six languages, so these tests pin the
routing for those exact prompts, the "no fabricated soil values" rule from
docs/REMEDIATION_SPEC.md, and the rule that canned text is never labelled as
an LLM response.
"""

from __future__ import annotations

import pytest

from src.services.chatbot import FarmChatbot
from src.services.deepseek_model import DeepSeekModel

API = "/api"


def _bare_chatbot() -> FarmChatbot:
    """A chatbot without loading any model artifacts (unit-level tests)."""
    return FarmChatbot.__new__(FarmChatbot)


@pytest.mark.parametrize(
    "query, expected",
    [
        # The chat page's English quick replies.
        ("What crops to grow?", "crop"),
        ("What crops should I grow?", "crop"),
        ("Check wheat price", "price"),
        ("Disease in my tomato", "disease"),
        ("Weather this week", "weather"),
        # The localized quick replies (hi/kn/te/ta/mr).
        ("कौन सी फसल उगाएं?", "crop"),
        ("गेहूं का भाव", "price"),
        ("टमाटर में रोग", "disease"),
        ("इस हफ्ते मौसम", "weather"),
        ("ಯಾವ ಬೆಳೆ ಬೆಳೆಯಬೇಕು?", "crop"),
        ("ಗೋಧಿ ಬೆಲೆ", "price"),
        ("ಟೊಮ್ಯಾಟೊ ರೋಗ", "disease"),
        ("ಈ ವಾರ ಹವಾಮಾನ", "weather"),
        ("ఏ పంట వేయాలి?", "crop"),
        ("గోధుమ ధర", "price"),
        ("టమాటో వ్యాధి", "disease"),
        ("ఈ వారం వాతావరణం", "weather"),
        ("என்ன பயிர் வளர்க்கலாம்?", "crop"),
        ("கோதுமை விலை", "price"),
        ("தக்காளி நோய்", "disease"),
        ("இந்த வார வானிலை", "weather"),
        ("कोणते पीक घ्यावे?", "crop"),
        ("गव्हाचा भाव", "price"),
        ("टोमॅटोचा रोग", "disease"),
        ("या आठवड्याचे हवामान", "weather"),
        # Greetings and soil-health questions.
        ("नमस्ते", "greeting"),
        ("How do I improve soil health?", "unknown"),
        # Stated soil test values are a crop query even without the word crop.
        ("NPK 120 60 40, pH 6.8", "crop"),
        # Scheme / eligibility questions (the schemes page's chat prefill).
        ("Am I eligible for Kisan Credit Card? My farm is in Karnataka.", "scheme"),
        ("Which government schemes can I apply for?", "scheme"),
        ("PM-KISAN yojana eligibility", "scheme"),
    ],
)
def test_intent_detection_routes_ui_prompts(query: str, expected: str) -> None:
    assert _bare_chatbot()._detect_intent(query) == expected


class _ExplodingCropModel:
    """Fails the test if the crop model is asked to predict made-up values."""

    def predict(self, soil_params):  # pragma: no cover - must not be called
        raise AssertionError(f"crop model called with invented soil values: {soil_params!r}")


def test_crop_question_without_soil_test_asks_for_values() -> None:
    bot = _bare_chatbot()
    bot.crop_model = _ExplodingCropModel()

    response = bot._get_crop_recommendation("What crops to grow?")

    assert response["found"] is True
    assert response["source"] == "static"
    assert "soil test values" in response["response_text"]
    assert "NPK" in response["response_text"]
    assert "100-50-100" not in response["response_text"], "must not invent NPK values"


def test_soil_extraction_returns_nothing_for_generic_question() -> None:
    assert _bare_chatbot()._extract_soil_params("What crops to grow?") == {}


def test_scheme_answer_quotes_published_eligibility_not_a_decision() -> None:
    bot = _bare_chatbot()
    response = bot._get_scheme_information("Am I eligible for Kisan Credit Card?")

    assert response["intent"] == "scheme"
    assert response["source"] == "scheme_catalog"
    assert "Published eligibility" in response["response_text"]
    assert "myscheme.gov.in" in response["response_text"]
    assert "Only the implementing agency" in response["response_text"]


class _RecordingWeatherModel:
    def __init__(self) -> None:
        self.default_location = None
        self.used_location = None

    def _extract_location_from_query(self, query, default_location=None):
        self.default_location = default_location
        return default_location or "New Delhi, India"

    def get_weather(self, location):
        self.used_location = location
        return {"current": {"location": location, "temperature_c": 25.0}}

    def format_weather_response(self, weather_data, include_forecast=False):
        return f"Weather for {weather_data['location']}"


def test_weather_question_uses_farmer_location_when_none_is_named() -> None:
    bot = _bare_chatbot()
    bot.weather_model = _RecordingWeatherModel()

    response = bot._get_weather_information(
        "Weather this week", default_location="Pune, Maharashtra, India"
    )

    assert response["found"] is True
    assert bot.weather_model.default_location == "Pune, Maharashtra, India"
    assert bot.weather_model.used_location == "Pune, Maharashtra, India"
    assert "Pune" in response["response_text"]


def test_native_crop_names_resolve_for_prices() -> None:
    bot = _bare_chatbot()

    assert bot._extract_commodity_info("गेहूं का भाव")["commodity"] == "wheat"
    # The price service's canonical key, not the plural from the old list.
    assert bot._extract_commodity_info("ಟೊಮ್ಯಾಟೊ ಬೆಲೆ")["commodity"] == "tomato"


class _FakeDiseaseModel:
    class_names = ["Tomato leaf blight"]
    disease_db = {
        "Tomato leaf blight": {
            "crop": "Tomato",
            "type": "Fungal",
            "symptoms": ["Brown spots with yellow halos"],
            "treatment": ["Remove infected leaves"],
        }
    }


def test_native_crop_names_match_disease_database() -> None:
    bot = _bare_chatbot()
    bot.disease_model = _FakeDiseaseModel()

    response = bot._get_disease_information("टमाटर में रोग")

    assert response["intent"] == "disease"
    assert "Tomato leaf blight" in response["response_text"]


def test_canned_fallback_is_not_labelled_as_llm() -> None:
    # No API key and no network: this is canned text, not an LLM completion.
    model = DeepSeekModel.__new__(DeepSeekModel)
    result = model._generate_fallback_response("an unusual question")

    assert result["source"] == "static", "canned fallback must not masquerade as an LLM reply"


def test_chat_route_routes_localized_quick_reply(client, farmer, auth_headers):
    """The Hindi price chip must reach the price model, not a generic answer."""
    _user, token = farmer

    response = client.post(
        f"{API}/chat",
        json={"query": "गेहूं का भाव", "language": "hi"},
        headers=auth_headers(token),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["intent"] == "price", body
    assert body["source"] == "ml", body
    assert "Wheat" in body["response"]
    assert "reference estimate" in body["response"]


def test_chat_route_weather_defaults_to_profile_district(client, register_user, auth_headers):
    user, token = register_user(district="Pune", state="Maharashtra")

    response = client.post(
        f"{API}/chat",
        json={"query": "Weather this week", "language": "en"},
        headers=auth_headers(token),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["intent"] == "weather", body
    assert "Pune" in body["response"], f"expected the farmer's district in: {body['response']!r}"
    assert user["district"] == "Pune"
