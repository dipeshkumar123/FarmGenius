"""Promotion batch job: what may enter the curated corpus, and what may not."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

import scripts.promote_answers as promote
import src.services.text_embeddings as text_embeddings

SAFE_ANSWER = "Cure onion bulbs in the shade for a week before storing them."


def _row(query: str, answer: str, **overrides) -> dict:
    row = {
        "query": query,
        "answer": answer,
        "language": "en",
        "intent": "unknown",
        "source": "deepseek_api",
        "validated": True,
        "truncated": False,
        "user_id": "u-1",
    }
    row.update(overrides)
    return row


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    """Point the job at a throw-away corpus and record embedding rebuilds."""
    path = tmp_path / "processed_faq.csv"
    monkeypatch.setattr(promote, "FAQ_PATH", path)
    monkeypatch.setattr(
        promote,
        "load_csv_data",
        lambda *a, **k: pd.DataFrame(
            {
                "question": ["What is crop rotation?"],
                "answers": ["Rotate crops to break pest cycles."],
                "clean_question": ["what is crop rotation"],
            }
        ),
    )
    rebuilds: list[dict] = []

    def fake_build(faq_data=None, save_path=None):
        rebuilds.append({"rows": len(faq_data), "save_path": save_path})
        return object()

    monkeypatch.setattr(text_embeddings, "create_embeddings_from_faq", fake_build)
    monkeypatch.setattr(sys, "argv", ["promote_answers.py"])
    return path, rebuilds


def test_promotes_an_answer_seen_three_times(corpus, monkeypatch, tmp_path) -> None:
    path, rebuilds = corpus
    rows = [_row("how do I store onions for six months", SAFE_ANSWER) for _ in range(3)]
    monkeypatch.setattr(promote, "read_answers", lambda: rows)

    assert promote.main() == 0

    written = pd.read_csv(path)
    assert len(written) == 2
    assert written.iloc[-1]["answers"] == SAFE_ANSWER
    assert rebuilds and rebuilds[0]["rows"] == 2


def test_two_occurrences_are_not_enough(corpus, monkeypatch) -> None:
    path, rebuilds = corpus
    rows = [_row("how do I store onions for six months", SAFE_ANSWER) for _ in range(2)]
    monkeypatch.setattr(promote, "read_answers", lambda: rows)

    assert promote.main() == 0
    assert not path.exists()
    assert rebuilds == []


def test_an_answer_with_a_dose_is_never_promoted(corpus, monkeypatch) -> None:
    path, rebuilds = corpus
    risky = "Apply 50 kg per acre of urea after the first irrigation, then water."
    rows = [_row("how much urea for wheat", risky) for _ in range(4)]
    monkeypatch.setattr(promote, "read_answers", lambda: rows)

    assert promote.main() == 0
    assert not path.exists(), "dosages belong with a label, not in the offline corpus"
    assert rebuilds == []


def test_an_answer_with_a_link_is_never_promoted(corpus, monkeypatch) -> None:
    path, _ = corpus
    linked = "See https://example.gov.in/guide for the full storage procedure details."
    rows = [_row("how do I store onions", linked) for _ in range(3)]
    monkeypatch.setattr(promote, "read_answers", lambda: rows)

    assert promote.main() == 0
    assert not path.exists()


def test_unvalidated_or_truncated_answers_are_ignored(corpus, monkeypatch) -> None:
    path, _ = corpus
    rows = [
        _row("how do I store onions for six months", SAFE_ANSWER, validated=False),
        _row("how do I store onions for six months", SAFE_ANSWER, truncated=True),
        _row("how do I store onions for six months", SAFE_ANSWER, source="faq_model"),
    ]
    monkeypatch.setattr(promote, "read_answers", lambda: rows)

    assert promote.main() == 0
    assert not path.exists()


def test_an_unsafe_answer_is_not_promoted(monkeypatch) -> None:
    assert promote.is_safe("Apply 2 ml per litre of the product before sowing.") is False
    assert promote.is_safe("See https://icar.org.in for details on the scheme.") is False
    assert promote.is_safe(SAFE_ANSWER) is True


def test_dry_run_writes_nothing(corpus, monkeypatch) -> None:
    path, rebuilds = corpus
    rows = [_row("how do I store onions for six months", SAFE_ANSWER) for _ in range(3)]
    monkeypatch.setattr(promote, "read_answers", lambda: rows)
    monkeypatch.setattr(sys, "argv", ["promote_answers.py", "--dry-run"])

    assert promote.main() == 0
    assert not path.exists()
    assert rebuilds == []
