"""Live smoke test for the chat answer pipeline (spends a few LLM calls).

The pytest suite runs offline with fake models, and the Playwright suite avoids
the LLM so it costs nothing. This script is the third leg: it asks the running
API real questions and checks the properties that only a real completion can
break — a complete answer, no invented citations, honest truncation flags.

Usage (API must be running):
    py -3 scripts/smoke_chat.py
    py -3 scripts/smoke_chat.py --base http://127.0.0.1:8000 --language en
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

CASES = [
    (
        "Give me a detailed week by week plan for managing pink bollworm in cotton "
        "for the whole season including scouting schedule pheromone traps and chemical rotation",
        "long advice answer",
    ),
    (
        "how do I control yellow rust in wheat organically this season",
        "disease advice",
    ),
    (
        "what is the best fertilizer dose for tomato after transplanting",
        "fertilizer advice",
    ),
]

SENTENCE_END = ".!?।॥\"')]}”’"


def post(url: str, payload: dict, token: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def demo_token(base: str) -> str | None:
    try:
        body = post(
            f"{base}/api/auth/demo",
            {
                "display_name": "Smoke",
                "district": "Dharwad",
                "state": "Karnataka",
                "language": "en",
            },
        )
        return body.get("token")
    except urllib.error.HTTPError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--language", default="en")
    args = parser.parse_args()

    token = demo_token(args.base)
    if not token:
        print("Could not sign in (is ALLOW_DEMO enabled?). Pass a token instead.")
        return 2

    failures: list[str] = []
    print(f"{'case':<22} {'source':<12} {'len':>5} {'flags'}")
    print("-" * 62)

    for query, label in CASES:
        body = post(
            f"{args.base}/api/chat",
            {"query": query, "language": args.language},
            token,
        )
        text = (body.get("response") or "").strip()
        source = body.get("source")
        truncated = bool(body.get("truncated"))
        validated = bool(body.get("validated", True))
        flags = f"validated={validated} truncated={truncated}"
        print(f"{label:<22} {source:<12} {len(text):>5} {flags}")

        if not text:
            failures.append(f"{label}: empty answer")
            continue
        if "http://" in text or "https://" in text:
            failures.append(f"{label}: contains a URL the model may have invented")
        if not validated:
            failures.append(f"{label}: answer failed validation but was returned")
        if not truncated and text.rstrip()[-1] not in SENTENCE_END:
            failures.append(f"{label}: ends mid-sentence without a truncation flag")
        if truncated and text.rstrip()[-1] not in SENTENCE_END:
            failures.append(f"{label}: trimmed answer still ends mid-sentence")

    print()
    if failures:
        print("FAILED")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("All chat smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
