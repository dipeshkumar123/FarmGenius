"""Server-side speech for chat answers.

The chat "Listen" button should sound the same on every device. Device voices
differ, and many phones have none for Indian languages. This module asks
Microsoft's online neural voices through ``edge-tts``: free, no API key, and
one warm Indian voice for each app language.

The service is unofficial and may break. Callers must treat a missing chunk
as "speech unavailable" and let the page fall back to the device voice.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import AsyncIterator, Optional

logger = logging.getLogger(__name__)

# One friendly voice per app language. Female voices are easier to follow in
# noisy fields; the male voices (Madhur, Gagan, Mohan, Valluvar, Manohar,
# Prabhat) are available if a choice is added later.
VOICES: dict[str, str] = {
    "en": "en-IN-NeerjaExpressiveNeural",
    "hi": "hi-IN-SwaraNeural",
    "kn": "kn-IN-SapnaNeural",
    "mr": "mr-IN-AarohiNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
}

DEFAULT_LANGUAGE = "en"
MAX_TEXT_CHARS = 1200

# Natural talking speed. A slow, raised or lowered voice sounds robotic.
RATE = "+0%"
PITCH = "+0Hz"


def voice_for(language: Optional[str]) -> str:
    """Voice name for a language code, with English India as the fallback."""
    code = str(language or DEFAULT_LANGUAGE).strip().lower().split("-")[0]
    return VOICES.get(code, VOICES[DEFAULT_LANGUAGE])


def normalize_text(text: object) -> str:
    """Collapse whitespace and cap the length so a request stays small."""
    return " ".join(str(text or "").split())[:MAX_TEXT_CHARS]


def _say_date(match: re.Match[str]) -> str:
    """2026-12-11 is spoken as "11 December 2026"."""
    try:
        return datetime.strptime(match.group(0), "%Y-%m-%d").strftime("%d %B %Y")
    except ValueError:
        return match.group(0)


# Emoji and picture symbols. A voice would say their names or stop on them.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
# Markdown that is read aloud as "star", "hash" or nothing at all.
_MARKDOWN = (
    (re.compile(r"\*\*|__|`+|~~"), ""),
    (re.compile(r"(?m)^\s*#{1,6}\s*"), ""),
    (re.compile(r"(?m)^\s*[-*•]\s+"), " "),
    (re.compile(r"\|"), " "),
)


def spoken_text(text: object) -> str:
    """The answer written the way a person says it aloud.

    A voice reads "9250.0 INR/quintal as of 2026-12-11" as a string of symbols.
    These small rewrites make prices, dates and units sound natural in all six
    languages, because the numbers stay numbers and the units become words.
    """
    clean = normalize_text(text)
    if not clean:
        return ""
    clean = _EMOJI.sub("", clean)
    for pattern, replacement in _MARKDOWN:
        clean = pattern.sub(replacement, clean)
    clean = re.sub(r"[₹]\s*/\s*quintal", "rupees per quintal", clean)
    clean = re.sub(r"[₹]", " rupees ", clean)
    clean = re.sub(r"\bINR\s*/\s*quintal\b", "rupees per quintal", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bINR\b", "rupees", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\s*/\s*quintal\b", " per quintal", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _say_date, clean)
    clean = re.sub(r"(?<=\d)\.0(?=\D|$)", "", clean)
    clean = clean.replace("°C", " degrees Celsius").replace("%", " percent")
    clean = clean.replace("&", " and ")
    return " ".join(clean.split())


async def synthesize(text: str, language: Optional[str] = None) -> AsyncIterator[bytes]:
    """Yield MP3 bytes for the text.

    The first chunk arrives as soon as the provider has it, so the page can
    start playing before the whole answer is ready. A provider error is
    logged and ends the stream; it never raises to the caller.
    """
    clean = spoken_text(text)
    if not clean:
        return

    try:
        import edge_tts
    except ImportError:  # pragma: no cover - depends on the install
        logger.error("edge-tts is not installed; server speech is unavailable")
        return

    voice = voice_for(language)
    try:
        communicate = edge_tts.Communicate(clean, voice, rate=RATE, pitch=PITCH)
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                yield chunk["data"]
    except Exception:  # noqa: BLE001 - a broken voice must not break chat
        logger.exception("Server speech failed for voice %s", voice)


async def first_chunk(text: str, language: Optional[str] = None) -> Optional[bytes]:
    """Return the first audio chunk, or None when the provider gives nothing.

    The router uses this to answer 503 before it starts a streaming response.
    """
    stream = synthesize(text, language)
    try:
        return await stream.__anext__()
    except StopAsyncIteration:
        return None
