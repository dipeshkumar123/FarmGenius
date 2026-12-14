"""Answer-quality contract for the chat pipeline.

Pins the three behaviours the farmer-facing chat promises:
  * an answer cut at the token cap is never presented as complete,
  * invented links/citations and overclaims are stripped or rejected,
  * a rejected answer falls back to curated text or an honest KVK reply.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.services.answer_validator import validate_answer
from src.services.chatbot import FarmChatbot
from src.services.deepseek_model import DeepSeekModel


class _NoFaqModel:
    """FAQ stand-in that never matches, so the LLM path is exercised."""

    def __init__(self, *args, **kwargs):  # noqa: D401 - signature compatibility
        pass

    def get_answer(self, query, threshold=None):
        return {"found_answer": False, "results": []}


def _bare_model(monkeypatch) -> DeepSeekModel:
    monkeypatch.setattr("src.services.faq_model.FAQModel", _NoFaqModel)
    model = DeepSeekModel.__new__(DeepSeekModel)
    model.max_tokens = 1000
    model.max_tokens_retry = 1600
    model.temperature = 0.7
    return model


def test_retries_once_when_provider_cuts_the_answer(monkeypatch) -> None:
    model = _bare_model(monkeypatch)
    budgets: list[int] = []

    def fake_chat(messages, temperature=0.7, max_tokens=1000):
        budgets.append(max_tokens)
        if len(budgets) == 1:
            return {
                "found": True,
                "finish_reason": "length",
                "response": "Apply urea after the first irrigation and then",
            }
        return {
            "found": True,
            "finish_reason": "stop",
            "response": (
                "Apply urea after the first irrigation. Confirm the dose with your "
                "local KVK before changing it."
            ),
        }

    model.chat = fake_chat  # type: ignore[assignment]
    result = model.generate_response("how much urea for wheat", {"language": "en"})

    assert budgets == [1000, 1600], "a length-limited answer must be retried once"
    assert result["validated"] is True
    assert result["truncated"] is False
    assert result["response_text"].endswith("changing it.")


def test_answer_still_cut_after_retry_is_not_marked_valid(monkeypatch) -> None:
    model = _bare_model(monkeypatch)

    def fake_chat(messages, temperature=0.7, max_tokens=1000):
        return {
            "found": True,
            "finish_reason": "length",
            "response": "First point about rust.\n- Chemical Rotation:",
        }

    model.chat = fake_chat  # type: ignore[assignment]
    result = model.generate_response("rust plan", {"language": "en"})

    assert result["validated"] is False
    assert result["truncated"] is True
    assert result["found"] is False


def test_off_topic_question_does_not_take_a_faq_answer() -> None:
    """"How to make biryani" must not inherit the compost answer."""
    bot = FarmChatbot.__new__(FarmChatbot)
    compost = {
        "found_answer": True,
        "results": [{"question": "How do I make compost at home?", "answer": "Layer it."}],
    }

    assert bot._faq_answer_fits("how to make biryani", compost) is False
    assert bot._faq_answer_fits("how to make compost", compost) is True


def test_old_price_answer_is_rejected() -> None:
    """A model that dates its facts to 2023 is quoting stale prices."""
    stale = (
        "As of my last update (October 2023), the MSP of wheat is 2,125 rupees "
        "per quintal for the 2023-24 season."
    )
    assert validate_answer(stale, "en").ok is False

    fresh = "The price of wheat is 2,450 rupees per quintal on 13 Dec 2026."
    assert validate_answer(fresh, "en").ok is True


def test_invented_citation_and_link_are_removed() -> None:
    check = validate_answer(
        "Apply neem oil spray every 7 days and re-check the leaves.\n"
        "Source: [ICAR Tomato Nutrient Guidelines](https://www.icar.org.in)",
        "en",
    )

    assert check.ok is True
    assert "http" not in check.text
    assert "Source:" not in check.text
    assert check.text.startswith("Apply neem oil spray")


def test_dangling_list_item_is_trimmed_to_a_complete_sentence() -> None:
    check = validate_answer(
        "This describes the first control step for wheat rust in the field. - **Chemical Rotation**:",
        "en",
    )

    assert check.ok is True
    assert check.truncated is True
    assert check.text.endswith("field.")


def test_english_answer_is_rejected_for_a_hindi_farmer() -> None:
    check = validate_answer("Apply urea after the first irrigation.", "hi")

    assert check.ok is False
    assert "wrong-language" in check.reasons


def test_overclaim_only_answer_is_rejected() -> None:
    check = validate_answer("This spray is 100% effective against every aphid.", "en")

    assert check.ok is False
    assert "overclaim-removed" in check.reasons


@pytest.mark.parametrize(
    "query, expected",
    [
        ("How do I control yellow rust in wheat organically?", True),
        ("what do I spray for leaf spots", True),
        ("What is late blight?", False),
        ("टमाटर में रोग", False),
    ],
)
def test_action_questions_are_detected(query: str, expected: bool) -> None:
    assert FarmChatbot._wants_action_advice(FarmChatbot.__new__(FarmChatbot), query) is expected


def test_no_verified_answer_is_localized_and_honest() -> None:
    bot = FarmChatbot.__new__(FarmChatbot)
    hindi = bot._no_verified_answer("hi")
    english = bot._no_verified_answer("en")

    assert hindi["response_text"] != english["response_text"]
    assert "KVK" in english["response_text"]
    assert english["confidence"] == 0.0


class _PackFaqModel:
    faq_data = pd.DataFrame(
        [
            {"question": "How do I improve soil health?", "answers": "Add organic matter each season."},
            {"question": "When should I sow wheat?", "answers": "Sow wheat in November after the first rains."},
        ]
    )


def test_offline_pack_mirrors_curated_answers_and_schemes() -> None:
    bot = FarmChatbot.__new__(FarmChatbot)
    bot.faq_model = _PackFaqModel()
    pack = bot.offline_pack()

    assert [row["q"] for row in pack["faq"]] == [
        "How do I improve soil health?",
        "When should I sow wheat?",
    ]
    assert pack["schemes"], "schemes must be available offline too"
    assert {"name", "category", "amount", "eligibility", "link"} <= set(pack["schemes"][0])
