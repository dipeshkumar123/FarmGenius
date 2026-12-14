"""Append-only log of served chat answers, used for offline review and promotion.

Nothing in the request path trains a model. This module only records what the
chatbot answered so ``scripts/promote_answers.py`` can decide later whether an
answer deserves a place in the curated FAQ corpus.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_DIR = os.path.join("data", "learning")


def _log_dir() -> Path:
    configured = os.getenv("CHAT_LEARNING_DIR", DEFAULT_DIR)
    root = Path(os.getenv("PROJECT_ROOT") or Path(__file__).resolve().parents[2])
    path = root / configured
    try:
        path.mkdir(parents=True, exist_ok=True)
        # Confirm the directory is actually writable (serverless hosts mount
        # the code directory read-only).
        probe = path / ".write_probe"
        probe.touch()
        probe.unlink()
    except OSError:
        path = Path(tempfile.gettempdir()) / "farmgenius_learning"
        path.mkdir(parents=True, exist_ok=True)
    return path


def log_answer(
    *,
    query: str,
    answer: str,
    language: str,
    intent: str,
    source: str,
    validated: bool,
    truncated: bool = False,
    user_id: Optional[str] = None,
) -> None:
    """Append one served answer to ``answers.jsonl``.

    Logging is best effort: a chat answer must never fail because the log file
    could not be written.
    """
    record: Dict[str, Any] = {
        "at": datetime.now(timezone.utc).isoformat(),
        "query": (query or "").strip(),
        "answer": (answer or "").strip(),
        "language": (language or "en").lower()[:2],
        "intent": intent,
        "source": source,
        "validated": bool(validated),
        "truncated": bool(truncated),
        "user_id": user_id,
    }
    if not record["query"] or not record["answer"]:
        return
    try:
        path = _log_dir() / "answers.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - logging must never break a reply
        logger.warning("Could not append chat answer to the learning log", exc_info=True)


def read_answers(limit: Optional[int] = None) -> list[dict]:
    """Read logged answers, newest last. Used by the promotion batch job."""
    path = _log_dir() / "answers.jsonl"
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if limit is not None:
        return rows[-limit:]
    return rows
