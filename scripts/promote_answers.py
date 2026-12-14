"""Promote repeatedly-served, validated LLM answers into the curated FAQ corpus.

This is the only place chat answers become "local knowledge". Nothing is
promoted from inside a request: a wrong answer would then be served offline as
fact, which is exactly what the validation layer exists to prevent.

Promotion rules (all must hold):
  * the answer came from the validated LLM path,
  * the same normalised question was asked at least ``--min-count`` times,
  * every instance passed validation and was not truncated,
  * the answer carries no URL, no dose-like number+unit, and no scheme names,
  * no existing FAQ question is already a near match.

Run it by hand or from a scheduler:
    py -3 scripts/promote_answers.py --dry-run
    py -3 scripts/promote_answers.py --min-count 3
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.services.learning_store import read_answers  # noqa: E402
from src.utils.file_utils import get_dataset_path, load_csv_data  # noqa: E402

#: The corpus the FAQ model actually loads (dataset/processed, not data/).
FAQ_PATH = Path(get_dataset_path("processed_faq.csv", "processed"))

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:kg|g|ml|l|litre|liter|acre|ha|hectare|%)\b", re.IGNORECASE)
_SCHEME = re.compile(r"\b(?:PM-KISAN|Fasal Bima|Kisan Credit|e-NAM|Krishi Sinchayee)\b", re.IGNORECASE)


def normalise(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\s\u0900-\u0DFF]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_safe(answer: str) -> bool:
    """An answer may enter the corpus only if it makes no checkable claim we can't store."""
    if len(answer) < 40:
        return False
    if _URL.search(answer) or _DOSE.search(answer) or _SCHEME.search(answer):
        return False
    return True


def near_existing(question: str, existing: list[str], threshold: float = 0.86) -> bool:
    candidate = normalise(question)
    for other in existing:
        if SequenceMatcher(None, candidate, normalise(other)).ratio() >= threshold:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-count", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = read_answers()
    if not rows:
        print("No logged answers yet; nothing to promote.")
        return 0

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("source") != "deepseek_api" or not row.get("validated") or row.get("truncated"):
            continue
        groups[normalise(row.get("query", ""))].append(row)

    try:
        faq = load_csv_data("processed_faq.csv", directory="processed")
        existing_questions = [str(q) for q in faq["question"].tolist()]
    except Exception:  # noqa: BLE001 - first run may have no corpus yet
        faq = None
        existing_questions = []

    promoted: list[dict] = []
    for key, items in groups.items():
        if not key or len(items) < args.min_count:
            continue
        answers = {normalise(item["answer"]) for item in items}
        if len(answers) != 1:
            # The model answered the same question differently each time; that
            # is not a fact worth memorising.
            continue
        answer = items[-1]["answer"].strip()
        question = items[-1]["query"].strip()
        if not is_safe(answer) or near_existing(question, existing_questions):
            continue
        promoted.append({"question": question, "answers": answer, "clean_question": normalise(question)})

    print(f"Promoted candidates: {len(promoted)}")
    for row in promoted:
        print(f"  Q: {row['question']}\n  A: {row['answers'][:120]}…\n")

    if not promoted or args.dry_run:
        if args.dry_run:
            print("Dry run: corpus and embeddings left untouched.")
        return 0

    import pandas as pd

    new_rows = pd.DataFrame(promoted)
    combined = pd.concat([faq, new_rows], ignore_index=True) if faq is not None else new_rows
    FAQ_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(FAQ_PATH, index=False)
    print(f"Wrote corpus to {FAQ_PATH}")

    from src.services.text_embeddings import create_embeddings_from_faq

    create_embeddings_from_faq(faq_data=combined, save_path=str(ROOT / "models" / "faq_embeddings.pkl"))
    print(f"Wrote {len(promoted)} rows to {FAQ_PATH} and rebuilt models/faq_embeddings.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
