"""Read the sweep answers and report what looks wrong.

Usage: python scripts/analyze_sweep.py [results.jsonl]
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.services.price_model import CommodityPriceModel  # noqa: E402

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__import__("tempfile").gettempdir()) / "farm_sweep_results.jsonl"
)

SCRIPT_RANGES = {
    "hi": ("\u0900", "\u097f"),
    "mr": ("\u0900", "\u097f"),
    "kn": ("\u0c80", "\u0cff"),
    "te": ("\u0c00", "\u0c7f"),
    "ta": ("\u0b80", "\u0bff"),
}

ERROR_MARKERS = [
    "temporarily unavailable",
    "unavailable right now",
    "could not find an answer",
    "did not understand",
    "didn't understand",
    "समझ नहीं",
    "अर्थ नहीं",
    "तात्पर्य",
    "ಅರ್ಥವಾಗಲಿಲ್ಲ",
    "అర్థం కాలేదు",
    "புரியவில்லை",
    "समजले नाही",
    "not understand",
]

WHICH_CROP_MARKERS = ["Which crop", "फसल?", "फसल बताएं", "ಯಾವ ಬೆಳೆ", "ఏ పంట", "எந்த பயிர்", "कोणते पीक"]

PRICE_WORDS = re.compile(
    r"\b(price|rate|bhav|bhaav|mandi|भाव|रेट|बेलೆ|ಬೆಲೆ|ధర|விலை|भाव)\b", re.IGNORECASE
)


def script_share(text: str, lang: str) -> float:
    """Share of letters that are in the language's own script."""
    if lang == "en" or lang not in SCRIPT_RANGES:
        return 1.0
    low, high = SCRIPT_RANGES[lang]
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    native = sum(1 for ch in letters if low <= ch <= high)
    return native / len(letters)


def main() -> None:
    model = CommodityPriceModel()
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = len(rows)
    statuses = Counter(row["status"] for row in rows)
    latencies = [row["ms"] for row in rows if row["ms"] > 0]

    print(f"total answers: {total}")
    print("status:", dict(statuses))
    if latencies:
        print(
            f"latency ms: median {int(statistics.median(latencies))}, "
            f"p95 {int(sorted(latencies)[int(len(latencies) * 0.95) - 1])}, "
            f"max {max(latencies)}"
        )

    problems: dict[str, list[dict]] = {
        "http_error": [],
        "empty": [],
        "error_text": [],
        "wrong_language": [],
        "crop_mismatch": [],
        "price_question_without_number": [],
        "which_crop": [],
        "markup_leak": [],
        "timeout": [],
        "tooshort_for_question": [],
    }

    for row in rows:
        answer = str(row["answer"] or "")
        question = str(row["q"] or "")
        lang = row["lang"]
        if row["status"] != 200:
            problems["http_error"].append(row)
            continue
        if not answer.strip():
            problems["empty"].append(row)
            continue
        if answer == "TIMEOUT":
            problems["timeout"].append(row)
            continue
        low = answer.lower()
        if any(marker.lower() in low for marker in ERROR_MARKERS):
            problems["error_text"].append(row)
        if any(marker.lower() in low for marker in WHICH_CROP_MARKERS):
            problems["which_crop"].append(row)
        if lang != "en" and script_share(answer, lang) < 0.35:
            problems["wrong_language"].append(row)
        if re.search(r"\*\*|__|INR/quintal|\bNone\b|\bnan\b|\{|\}|#", answer):
            problems["markup_leak"].append(row)
        asked_crop = model.find_commodity(question)
        if asked_crop:
            answered_crop = model.find_commodity(answer)
            if answered_crop and answered_crop != asked_crop:
                problems["crop_mismatch"].append(row)
        if asked_crop and PRICE_WORDS.search(question) and not re.search(r"\d", answer):
            problems["price_question_without_number"].append(row)
        if asked_crop and len(answer) < 60:
            problems["tooshort_for_question"].append(row)

    for name, items in problems.items():
        print(f"\n## {name}: {len(items)}")
        for row in items[:12]:
            answer = " ".join(str(row["answer"]).split())[:220]
            print(f"  [{row['lang']}] {row['q']!r} -> {answer}")


if __name__ == "__main__":
    main()
