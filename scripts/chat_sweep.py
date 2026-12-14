"""Send the sweep questions to the running backend and save every answer.

The chat page sends one request per question. The browser tab slows its timers
when it is hidden, so this script does the same requests from here, one at a
time, under the server's 30-per-minute limit.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ENV = ROOT / "frontend" / ".env.local"
QUESTIONS = ROOT / "frontend" / "dist" / "farm_sweep.json"
OUT = Path(__import__("tempfile").gettempdir()) / "farm_sweep_results.jsonl"
PAUSE = 1.4  # answer time plus this stays under 30 requests per minute
WINDOW = 60.0  # the server allows 30 chat requests in one minute
BUDGET = 27  # stay under the limit with a small margin
TIMEOUT = 60


def env_value(key: str) -> str:
    text = FRONTEND_ENV.read_text(encoding="utf-8")
    match = re.search(rf"^{key}=(\S+)", text, re.MULTILINE)
    if not match:
        raise SystemExit(f"{key} missing in {FRONTEND_ENV}")
    return match.group(1)


def sign_in() -> str:
    url = env_value("VITE_SUPABASE_URL").rstrip("/") + "/auth/v1/token?grant_type=password"
    key = env_value("VITE_SUPABASE_ANON_KEY")
    body = json.dumps(
        {"email": "panjiyardipesh123+farmvoice@gmail.com", "password": "FarmVoice#2026"}
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", "apikey": key}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["access_token"]


def ask(token: str, question: str, language: str) -> tuple[int, str]:
    body = json.dumps(
        {"query": question, "language": language, "history": []}
    ).encode()
    request = urllib.request.Request(
        "http://127.0.0.1:8000/api/chat",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.status, str(json.load(response).get("response") or "")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        return error.code, detail


def done_indexes() -> set[int]:
    """Questions already answered in an earlier run of this script.

    A rate-limited answer is not an answer, so those questions run again.
    """
    if not OUT.exists():
        return set()
    done: set[int] = set()
    for line in OUT.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001 - a torn last line is ignored
            continue
        if int(row.get("status") or 0) == 200:
            done.add(int(row["i"]))
    return done


SENT_AT: list[float] = []


def wait_turn() -> None:
    """Keep the last 60 seconds under the server's request budget."""
    now = time.time()
    SENT_AT[:] = [stamp for stamp in SENT_AT if now - stamp < WINDOW]
    if len(SENT_AT) >= BUDGET:
        rest = WINDOW - (now - SENT_AT[0]) + 0.5
        if rest > 0:
            time.sleep(rest)
            SENT_AT[:] = [stamp for stamp in SENT_AT if time.time() - stamp < WINDOW]
    SENT_AT.append(time.time())


LOCK = OUT.with_suffix(".lock")


def take_lock() -> None:
    """Only one sweep may run; two would break the request budget."""
    if LOCK.exists():
        raise SystemExit(f"another sweep holds {LOCK}")
    LOCK.write_text(str(__import__("os").getpid()), encoding="utf-8")


def main() -> None:
    take_lock()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    token = sign_in()
    done = done_indexes()
    sent = 0
    for index, item in enumerate(questions[start:], start=start):
        if index in done:
            continue
        question, language = item["q"], item["lang"]
        if not question.strip():
            with OUT.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"i": index, "lang": language, "q": question,
                                         "status": 0, "answer": "SKIPPED_EMPTY",
                                         "ms": 0}, ensure_ascii=False) + "\n")
            continue
        wait_turn()
        began = time.time()
        status, answer = ask(token, question, language)
        for _ in range(3):
            if status != 429:
                break
            time.sleep(20)
            wait_turn()
            status, answer = ask(token, question, language)
        ms = int((time.time() - began) * 1000)
        with OUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"i": index, "lang": language, "q": question,
                                     "status": status, "answer": answer, "ms": ms},
                                    ensure_ascii=False) + "\n")
        sent += 1
        if sent % 25 == 0:
            print(f"{index + 1}/{len(questions)} done", flush=True)
        time.sleep(PAUSE)
    LOCK.unlink(missing_ok=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
