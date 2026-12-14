"""Ask the running backend the cases that failed the 1000-question sweep."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "frontend" / ".env.local"


def env_value(key: str) -> str:
    text = ENV.read_text(encoding="utf-8")
    return re.search(rf"^{key}=(\S+)", text, re.MULTILINE).group(1)


def sign_in() -> str:
    url = env_value("VITE_SUPABASE_URL").rstrip("/") + "/auth/v1/token?grant_type=password"
    needs = {
        "email": "panjiyardipesh123+farmvoice@gmail.com",
        "password": "FarmVoice#2026",
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(needs).encode(),
        headers={"Content-Type": "application/json", "apikey": env_value("VITE_SUPABASE_ANON_KEY")},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["access_token"]


def ask(token: str, question: str, language: str) -> str:
    body = json.dumps({"query": question, "language": language, "history": []}).encode()
    request = urllib.request.Request(
        "http://127.0.0.1:8000/api/chat",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return str(json.load(response).get("response") or "")
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:120]}"


CASES = [
    ("hi", "गेहूं का रेट क्या है"),
    ("hi", "टमाटर का रेट क्या है"),
    ("en", "KCC interest rate"),
    ("en", "is wheat good for health"),
    ("en", "when to sow wheat"),
    ("en", "should I sell wheat now"),
    ("en", "how to make biryani"),
    ("en", "how to make compost"),
    ("en", "fertilizer for tomato"),
    ("kn", "ಮಾವು ಬೆಲೆ"),
    ("te", "సోయాబీన్ ధర"),
    ("mr", "टोमॅटोचा भाव सांगा"),
]


def main() -> None:
    token = sign_in()
    for language, question in CASES:
        answer = " ".join(ask(token, question, language).split())
        print(f"[{language}] {question}\n   -> {answer[:300]}\n", flush=True)
        time.sleep(2.2)


if __name__ == "__main__":
    main()
