"""Price questions in the words farmers actually use.

The chat used to route "channe ka bhav" and "gehu ka rate" to the language
model, which then guessed a rupee amount. These tests pin the contract: a price
question either reaches the price service or gets an honest local reply.
"""

from __future__ import annotations

import pytest

from src.services.chatbot import ASK_CROP, FarmChatbot
from src.services.price_model import CommodityPriceModel


class _RecordingLlm:
    def __init__(self, text: str = "Advice from the model."):
        self.text = text
        self.contexts: list[dict] = []

    def generate_response(self, query, context=None):
        self.contexts.append(context or {})
        return {
            "response_text": self.text,
            "confidence": 0.8,
            "source": "deepseek_api",
            "found": True,
            "validated": True,
        }


def _bot(**overrides) -> FarmChatbot:
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.conversation_history = {}
    bot._last_scheme = {}
    bot.faq_model = None
    bot.deepseek_model = None
    bot.language_model = None
    bot.disease_model = None
    bot.price_model = CommodityPriceModel()
    bot.weather_model = None
    bot.crop_model = None
    for name, value in overrides.items():
        setattr(bot, name, value)
    return bot


def test_commodity_matcher_understands_farmer_words() -> None:
    model = CommodityPriceModel()
    assert model.find_commodity("channe ka bhav aaj kya hai") == "gram"
    assert model.find_commodity("gehu ka rate batao") == "wheat"
    assert model.find_commodity("sarson ka bhav") == "mustard"
    assert model.find_commodity("सरसों का भाव") == "mustard"
    assert model.find_commodity("टमाटर का रेट") == "tomato"
    assert model.find_commodity("गेहूं का भाव") == "wheat"


def test_kilogram_is_a_unit_not_a_crop() -> None:
    model = CommodityPriceModel()
    assert model.find_commodity("price per kilogram") is None
    # "gram" on its own still means chana.
    assert model.find_commodity("gram ka bhav") == "gram"


def test_hinglish_questions_get_the_right_intent() -> None:
    bot = _bot()
    assert bot._detect_intent("channe ka bhav aaj kya hai") == "price"
    assert bot._detect_intent("kab bechun chana") == "price"
    assert bot._detect_intent("mausam kaisa hai") == "weather"
    assert bot._detect_intent("tamatar me keeda lag gaya") == "disease"
    assert bot._detect_intent("kaun si fasal boai kare") == "crop"


def test_price_question_answers_from_our_own_data_not_the_model() -> None:
    llm = _RecordingLlm()
    bot = _bot(deepseek_model=llm)

    result = bot.process_query("channe ka bhav aaj kya hai", target_lang="hi")

    assert result["source"] == "price_model", result
    assert "5,700" in result["response_text"], result["response_text"]
    assert "INR/quintal" not in result["response_text"]
    assert llm.contexts == [], "a price question must not be answered by the model"


def test_selling_question_gets_the_real_price_as_grounding() -> None:
    llm = _RecordingLlm("चना अभी बेचना ठीक है।")
    bot = _bot(deepseek_model=llm)

    result = bot.process_query("kab bechun chana", target_lang="hi")

    assert result["source"] == "deepseek_api"
    assert llm.contexts, "the model should be asked for selling advice"
    grounding = llm.contexts[0].get("grounding", "")
    assert "5,700" in grounding, "the model must see today's verified price"


def test_price_question_without_a_crop_asks_for_the_crop() -> None:
    llm = _RecordingLlm()
    bot = _bot(deepseek_model=llm)

    result = bot.process_query("aaj ka bhav kya hai", target_lang="hi")

    assert result["source"] == "static"
    assert result["response_text"] == ASK_CROP["hi"]
    assert llm.contexts == []


def test_hinglish_spellings_find_the_crop() -> None:
    """Phone-keyboard spellings ("pyaaz", "nariyal") must reach the price service."""
    model = CommodityPriceModel()

    assert model.find_commodity("pyaaz ka rate") == "onion"
    assert model.find_commodity("nariyal ka bhav") == "coconut"
    assert model.find_commodity("tamatar me rog lag gaya hai") == "tomato"


def test_hindi_rate_word_asks_a_price_question() -> None:
    """"रेट" is the common Hindi word for a mandi rate."""
    bot = _bot()

    assert bot._detect_intent("गेहूं का रेट क्या है") == "price"
    assert bot._detect_intent("टमाटर का रेट क्या है") == "price"


def test_credit_questions_are_schemes_not_prices() -> None:
    """"KCC interest rate" says "rate" but asks about a loan scheme."""
    bot = _bot()

    assert bot._detect_intent("KCC interest rate") == "scheme"
    assert bot._detect_intent("documents needed for Kisan Credit Card") == "scheme"
    assert bot._detect_intent("किसान क्रेडिट कार्ड के दस्तावेज") == "scheme"
    assert bot._detect_intent("గోధుమ ధర") == "price"


def test_chip_follow_up_uses_the_crop_from_the_last_turn() -> None:
    """"When to sell?" names no crop; the chat above it does."""
    bot = _bot()

    result = bot.process_query(
        "When should I sell my crop?",
        target_lang="en",
        history=[
            {"role": "user", "text": "tomato price today"},
            {"role": "bot", "text": "The price of Tomato is 2,400 rupees per quintal."},
        ],
    )

    assert "Tomato" in result["response_text"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("టొమాటో ధర చెప్పండి", "tomato"),
        ("టొమాటో వ్యాధి", "tomato"),
        ("ఉల్లిపాయ ధర", "onion"),
        ("బంగాళదుంప ధర", "potato"),
        ("ಟೊಮ್ಯಾಟೊ ಬೆಲೆ ಹೇಳಿ", "tomato"),
        ("ಈರುಳ್ಳಿ ಬೆಲೆ", "onion"),
        ("தக்காளி விலை சொல்லுங்கள்", "tomato"),
        ("உருளைக்கிழங்கு விலை", "potato"),
        ("टोमॅटोचा भाव सांगा", "tomato"),
        ("टमाटर का भाव बताओ", "tomato"),
    ],
)
def test_six_script_crop_names_find_the_crop(query: str, expected: str) -> None:
    """A crop typed in its own script must reach the price service."""
    assert CommodityPriceModel().find_commodity(query) == expected
