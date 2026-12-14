"""Tokenization helpers that work with or without NLTK.

NLTK is a training-only dependency (see ``requirements.txt``), so the deployed
API must tokenize without it. When NLTK and its ``punkt`` data are available we
use them; otherwise we fall back to a script-aware regex that keeps Latin and
Indic words intact.
"""

from __future__ import annotations

import re

try:  # pragma: no cover - depends on the installed extras
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize as _nltk_word_tokenize
except Exception:  # noqa: BLE001 - NLTK is optional at runtime
    WordNetLemmatizer = None  # type: ignore[assignment]
    _nltk_word_tokenize = None  # type: ignore[assignment]

_WORD_RE = re.compile(
    r"[0-9a-z]+"
    r"|[\u0900-\u097F]+"  # Devanagari (hi, mr)
    r"|[\u0980-\u09FF]+"  # Bengali
    r"|[\u0A00-\u0A7F]+"  # Gurmukhi
    r"|[\u0A80-\u0AFF]+"  # Gujarati
    r"|[\u0B80-\u0BFF]+"  # Tamil
    r"|[\u0C00-\u0C7F]+"  # Telugu
    r"|[\u0C80-\u0CFF]+"  # Kannada
    r"|[\u0D00-\u0D7F]+"  # Malayalam
    r"|[\u0E00-\u0E7F]+",  # Thai
    re.IGNORECASE,
)

_lemmatizer = None
if WordNetLemmatizer is not None:
    try:
        _lemmatizer = WordNetLemmatizer()
        _lemmatizer.lemmatize("test")  # touch the corpus once
    except Exception:  # noqa: BLE001 - WordNet corpus may be absent
        _lemmatizer = None


def tokenize(text: str) -> list[str]:
    """Split text into word tokens, with or without NLTK data."""
    if _nltk_word_tokenize is not None:
        try:
            return list(_nltk_word_tokenize(text))
        except Exception:  # noqa: BLE001 - missing punkt data
            pass
    return _WORD_RE.findall(text)


def lemmatize(tokens: list[str]) -> list[str]:
    """Lemmatize tokens when WordNet is available, else return them as-is."""
    if _lemmatizer is None:
        return tokens
    try:
        return [_lemmatizer.lemmatize(token) for token in tokens]
    except Exception:  # noqa: BLE001 - missing corpus
        return tokens
