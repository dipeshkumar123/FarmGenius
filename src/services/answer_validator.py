"""Checks applied to model-generated chat answers before they reach a farmer.

The LLM is useful but it has produced invented citations and answers cut off at
the token limit. Everything it writes passes through :func:`validate_answer`,
which repairs or rejects the text instead of showing it raw.

The validator deliberately does not attempt agronomic fact-checking: it cannot
tell a correct dose from a wrong one. It enforces the properties we can check —
no invented links, no overclaims, a complete sentence, the right script.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

#: Scripts an answer must be written in, per UI language.
NATIVE_RANGES = {
    "hi": (0x0900, 0x097F),
    "mr": (0x0900, 0x097F),
    "kn": (0x0C80, 0x0CFF),
    "te": (0x0C00, 0x0C7F),
    "ta": (0x0B80, 0x0BFF),
}

#: Minimum share of native-script letters for a non-English answer.
MIN_NATIVE_SHARE = 0.35

#: Above this share of Indic-script letters, an "English" answer is not English.
MAX_FOREIGN_SHARE = 0.2

#: Indic blocks that must not dominate an English answer.
_INDIC_RANGES = (
    (0x0900, 0x097F),  # Devanagari
    (0x0980, 0x09FF),  # Bengali
    (0x0A00, 0x0A7F),  # Gurmukhi
    (0x0A80, 0x0AFF),  # Gujarati
    (0x0B00, 0x0B7F),  # Oriya
    (0x0B80, 0x0BFF),  # Tamil
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
)

#: A trimmed answer shorter than this is a stub, not an answer.
MIN_TRIMMED_CHARS = 40

_MARKDOWN_LINK = re.compile(r"\[([^\]\n]{1,80})\]\((?:https?://|www\.)[^)\s]+\)")
_BARE_URL = re.compile(r"(?:https?://|www\.)\S+")
_CITATION_LINE = re.compile(r"^\s*(?:source|sources|reference|references|citation)\s*[:\-].*$", re.IGNORECASE)
_OVERCALIM = re.compile(
    r"\b(?:guaranteed(?: to work)?|100\s*%\s*(?:effective|safe|cure)|miracle|"
    r"cure[- ]all|permanently eliminates?|never fails?)\b",
    re.IGNORECASE,
)
#: A model that dates its facts to an old year is quoting stale prices. The
#: sweep found "As of my last update (October 2023) ... MSP ₹2,125" answers.
_STALE_CLAIM = re.compile(
    r"\bas of my last update\b|\bmy last update\b|"
    r"\bas of\s+[\w\s,]{0,20}?20(?:1\d|2[0-5])\b|"
    r"\b20(?:1\d|2[0-5])-\d{2}\s+season\b",
    re.IGNORECASE,
)

_SENTENCE_END = ".!?।॥\"')]}”’"
_TRAILING_FRAGMENTS = (":", ",", ";", "-", "–", "—", "(", "**", "*", "_")


@dataclass
class AnswerCheck:
    """Result of validating one answer.

    ``text`` is always safe to show: when ``ok`` is False the caller must use a
    fallback, but ``text`` still holds the sanitised fragment for logging.
    """

    text: str
    ok: bool
    truncated: bool = False
    reasons: List[str] = field(default_factory=list)


def _strip_markdown_links(text: str) -> tuple[str, bool]:
    cleaned = _MARKDOWN_LINK.sub(r"\1", text)
    cleaned = _BARE_URL.sub("", cleaned)
    # A model that cited a link often leaves a dangling "Read more at ." tail.
    cleaned = re.sub(r"\b(?:read|learn|see|visit)\s+more\s+(?:at|on|here)\s*\.?", "", cleaned, flags=re.IGNORECASE)
    return cleaned, cleaned != text


def _drop_citation_lines(text: str) -> tuple[str, bool]:
    lines = text.splitlines()
    kept = [line for line in lines if not _CITATION_LINE.match(line)]
    cleaned = "\n".join(kept)
    return cleaned, len(kept) != len(lines)


def _drop_overclaims(text: str) -> tuple[str, bool]:
    if not _OVERCALIM.search(text):
        return text, False
    sentences = re.split(r"(?<=[.!?।॥])\s+", text)
    kept = [s for s in sentences if not _OVERCALIM.search(s)]
    cleaned = " ".join(kept).strip()
    return cleaned, len(kept) != len(sentences)


def _looks_unfinished(text: str) -> bool:
    tail = text.rstrip()
    if not tail:
        return True
    if tail.endswith(_TRAILING_FRAGMENTS):
        return True
    return tail[-1] not in _SENTENCE_END


def _trim_to_last_sentence(text: str) -> str:
    """Cut ``text`` back to its last complete sentence (or drop the last line)."""
    stripped = text.rstrip()
    # Bullet lists usually break on a line boundary, which is cleaner to cut.
    for index in range(len(stripped) - 1, 0, -1):
        if stripped[index] in _SENTENCE_END:
            candidate = stripped[: index + 1].rstrip()
            # Too little left to be an answer at all: report nothing usable so
            # the caller falls back instead of serving a stub sentence.
            return candidate if len(candidate) >= MIN_TRIMMED_CHARS else ""
    lines = stripped.splitlines()
    if len(lines) > 1:
        candidate = "\n".join(lines[:-1]).rstrip()
        return candidate if len(candidate) >= MIN_TRIMMED_CHARS else ""
    return ""


#: Generic words that prove nothing about a FAQ match ("how to make biryani"
#: and "how do I make compost" share only "make").
STOPWORDS = {
    "what", "which", "when", "where", "with", "this", "that", "these",
    "those", "have", "does", "will", "should", "would", "could", "about",
    "from", "your", "yours", "best", "good", "better", "help", "make",
    "making", "tell", "give", "there", "their", "them", "they", "some",
    "more", "most", "very", "into", "know", "need", "want", "like",
    "just", "also", "than", "then", "time", "many", "much",
}


def shares_content_word(query: str, text: str) -> bool:
    """True when the question and the matched FAQ question share a real word."""
    asked = {
        word
        for word in re.findall(r"[a-z]{4,}", str(query or "").lower())
        if word not in STOPWORDS
    }
    if not asked:
        return False
    known = set(re.findall(r"[a-z]{4,}", str(text or "").lower()))
    return bool(asked & (known - STOPWORDS))


def has_stale_data(text: str) -> bool:
    """True when an answer dates its facts to an old year."""
    return bool(_STALE_CLAIM.search(str(text or "")))


def native_share(text: str, language: str) -> float:
    """Share of letters written in ``language``'s script (1.0 for English)."""
    span = NATIVE_RANGES.get(language)
    if not span:
        return 1.0
    low, high = span
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    native = sum(1 for ch in letters if low <= ord(ch) <= high)
    return native / len(letters)


def foreign_share(text: str) -> float:
    """Share of letters written in any Indic script."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0

    def is_indic(ch: str) -> bool:
        code = ord(ch)
        return any(low <= code <= high for low, high in _INDIC_RANGES)

    return sum(1 for ch in letters if is_indic(ch)) / len(letters)


def validate_answer(raw: str, language: str | None = "en") -> AnswerCheck:
    """Sanitise and check a generated answer.

    Pass ``language=None`` to check only structure, for callers that have not
    finished deciding the answer's language yet.

    Returns an :class:`AnswerCheck`; ``ok`` False means the caller must not show
    this text to the farmer.
    """
    text = (raw or "").strip()
    reasons: List[str] = []
    if not text:
        return AnswerCheck(text="", ok=False, reasons=["empty"])

    text, links_removed = _strip_markdown_links(text)
    if links_removed:
        reasons.append("links-removed")

    text, citations_removed = _drop_citation_lines(text)
    if citations_removed:
        reasons.append("citation-removed")

    text, overclaims_removed = _drop_overclaims(text)
    if overclaims_removed:
        reasons.append("overclaim-removed")

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return AnswerCheck(text="", ok=False, reasons=reasons + ["empty-after-sanitise"])

    truncated = False
    if _looks_unfinished(text):
        trimmed = _trim_to_last_sentence(text)
        if trimmed and trimmed != text and not _looks_unfinished(trimmed):
            text = trimmed
            truncated = True
            reasons.append("incomplete-ending-trimmed")
        else:
            reasons.append("fragment")
            return AnswerCheck(text=text, ok=False, truncated=True, reasons=reasons)

    if len(text) < 15:
        return AnswerCheck(text=text, ok=False, reasons=reasons + ["too-short"])

    if _STALE_CLAIM.search(text):
        # Old prices would mislead a farmer worse than no answer at all.
        reasons.append("stale-data")
        return AnswerCheck(text=text, ok=False, reasons=reasons)

    if language is None:
        return AnswerCheck(text=text, ok=True, truncated=truncated, reasons=reasons)

    lang = (language or "en").lower()[:2]
    if lang in NATIVE_RANGES:
        if native_share(text, lang) < MIN_NATIVE_SHARE:
            reasons.append("wrong-language")
            return AnswerCheck(text=text, ok=False, reasons=reasons)
    elif foreign_share(text) > MAX_FOREIGN_SHARE:
        # The farmer asked for English and the model answered in Hindi (or
        # another Indic script); showing that is worse than falling back.
        reasons.append("wrong-language")
        return AnswerCheck(text=text, ok=False, reasons=reasons)

    return AnswerCheck(text=text, ok=True, truncated=truncated, reasons=reasons)
