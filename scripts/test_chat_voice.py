"""Check the chat page voice features in real Chrome.

Two things a normal page test cannot see:
  * Listen: the server sends MP3, and the browser plays it. Stop stops it.
  * Speak: the browser records, and a transcript fills the text box.

It uses the Chrome installed on the computer (not the bundled Chromium),
because the mic part needs Chrome's speech recognition. The mic part uses
Chrome's fake audio device, so no real microphone is needed.

Usage:
    python scripts/test_chat_voice.py

Prerequisites:
    * Backend on http://127.0.0.1:8000 (it must answer /api/health) with
      edge-tts installed: pip install "edge-tts>=7,<8".
    * Frontend built with VITE_API_URL=http://127.0.0.1:8000/api and served on
      http://127.0.0.1:5173 (for example: npm run build, then
      npx vite preview --port 5173 --host 127.0.0.1, in the frontend folder).
    * Playwright: pip install playwright

Environment (optional):
    FG_BASE_URL   frontend URL, default http://127.0.0.1:5173
    FG_API_URL    backend URL, default http://127.0.0.1:8000
    FG_TEMP_DIR   folder for screenshots, default system temp folder
"""

import json
import os
import tempfile
import urllib.request

from playwright.sync_api import sync_playwright

BASE = os.environ.get("FG_BASE_URL", "http://127.0.0.1:5173")
API = os.environ.get("FG_API_URL", "http://127.0.0.1:8000")
SHOTS = os.environ.get("FG_TEMP_DIR", tempfile.gettempdir())

MIC_ARGS = [
    "--use-fake-device-for-media-stream",
    "--use-fake-ui-for-media-stream",
    "--autoplay-policy=no-user-gesture-required",
]

# Records every audio element the page plays, and every device utterance.
PROBE = """
window.__audio = [];
window.__spoken = [];
const origPlay = HTMLMediaElement.prototype.play;
HTMLMediaElement.prototype.play = function () {
  const record = { ended: false, errors: 0 };
  window.__audio.push(record);
  window.__lastAudio = this;
  this.addEventListener('ended', () => { record.ended = true; });
  this.addEventListener('error', () => { record.errors += 1; });
  return origPlay.apply(this, arguments);
};
const synth = window.speechSynthesis;
if (synth) {
  const origSpeak = synth.speak.bind(synth);
  synth.speak = function (utterance) {
    window.__spoken.push(utterance.text.slice(0, 30));
    return origSpeak(utterance);
  };
}
"""

# A fake recognition object. It proves the page handles a transcript; the real
# recognition engine is tested with the fake microphone in check_speak.
STUB_RECOGNITION = """
window.__stubUsed = false;
class StubRecognition {
  constructor() { this.lang = ''; this.interimResults = false; this.maxAlternatives = 1; }
  start() {
    window.__stubUsed = true;
    setTimeout(() => {
      this.onresult && this.onresult({
        results: [[{ transcript: 'My tomato leaves have yellow spots' }]],
      });
      this.onend && this.onend();
    }, 600);
  }
  abort() { this.onend && this.onend(); }
  stop() { this.onend && this.onend(); }
}
Object.defineProperty(window, 'webkitSpeechRecognition', { value: StubRecognition });
Object.defineProperty(window, 'SpeechRecognition', { value: StubRecognition });
"""


def demo_token() -> str:
    """Sign in through the demo endpoint and return a token."""
    request = urllib.request.Request(
        API + "/api/auth/demo",
        data=json.dumps({"phone": "9999999999"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read())["token"]


def open_chat(browser, token: str, extra_script: str = ""):
    context = browser.new_context(viewport={"width": 390, "height": 844})
    context.grant_permissions(["microphone"], origin=BASE)
    context.add_init_script("localStorage.setItem('fg_token', '%s');" % token)
    context.add_init_script(PROBE)
    if extra_script:
        context.add_init_script(extra_script)
    page = context.new_page()
    page.on("pageerror", lambda error: print("PAGE ERROR:", error))
    page.goto(BASE + "/chat", wait_until="networkidle", timeout=40000)
    page.wait_for_timeout(2500)
    if "/login" in page.url:
        raise SystemExit(
            "The app sent the session to /login. Check that the frontend build "
            "uses " + API + "/api as VITE_API_URL."
        )
    return context, page


def check_listen(browser, token: str) -> None:
    """Part 1: the server voice plays, and Stop stops it."""
    context, page = open_chat(browser, token)
    speech_calls = []

    def on_request(request):
        if "/chat/speech" in request.url:
            try:
                speech_calls.append(json.loads(request.post_data or "{}"))
            except ValueError:
                speech_calls.append({})

    page.on("request", on_request)
    page.get_by_role("button", name="Listen").last.click()
    page.wait_for_timeout(4000)

    state = page.evaluate(
        "() => window.__lastAudio ? {paused: window.__lastAudio.paused,"
        " time: Math.round(window.__lastAudio.currentTime * 10) / 10,"
        " duration: Math.round(window.__lastAudio.duration * 10) / 10} : null"
    )
    print("server speech requests:", len(speech_calls))
    print("audio element:", state)
    print("Stop shown:", page.get_by_role("button", name="Stop").count() > 0)
    page.screenshot(path=os.path.join(SHOTS, "fg-voice-server.png"), full_page=True)

    page.get_by_role("button", name="Stop").last.click()
    page.wait_for_timeout(1200)
    print("paused after Stop:", page.evaluate("window.__lastAudio.paused"))
    print("Listen shown again:", page.get_by_role("button", name="Listen").count() > 0)

    # Too many requests must not break the page.
    print("page still on chat:", page.url.endswith("/chat"))
    context.close()

    # Fallback: block the server voice; the device voice must take over.
    context = browser.new_context(viewport={"width": 390, "height": 844})
    context.add_init_script("localStorage.setItem('fg_token', '%s');" % token)
    context.add_init_script(PROBE)
    context.route("**/api/chat/speech", lambda route: route.abort())
    page = context.new_page()
    page.goto(BASE + "/chat", wait_until="networkidle", timeout=40000)
    page.wait_for_timeout(2500)
    page.get_by_role("button", name="Listen").last.click()
    page.wait_for_timeout(4000)
    print("fallback device utterances:", page.evaluate("window.__spoken.length"))
    print("fallback speaking:", page.evaluate("speechSynthesis.speaking"))
    page.screenshot(path=os.path.join(SHOTS, "fg-voice-fallback.png"), full_page=True)
    context.close()


def check_speak(browser, token: str) -> None:
    """Part 2: the mic starts, and a transcript fills the text box."""
    context, page = open_chat(browser, token)
    has_api = page.evaluate(
        "!!(window.SpeechRecognition || window.webkitSpeechRecognition)"
    )
    print("SpeechRecognition available:", has_api)
    page.get_by_role("button", name="Speak").click()
    page.wait_for_timeout(1500)
    print("Listening banner shown:", page.get_by_text("Listening", exact=False).count() > 0)
    page.screenshot(path=os.path.join(SHOTS, "fg-voice-recording.png"), full_page=True)
    page.wait_for_timeout(12000)
    print("text from fake microphone:", repr(page.get_by_role("textbox").last.input_value()))
    print("recording stopped:", page.get_by_role("button", name="Speak").count() > 0)
    context.close()

    context, page = open_chat(browser, token, STUB_RECOGNITION)
    page.get_by_role("button", name="Speak").click()
    page.wait_for_timeout(2500)
    print("stub used:", page.evaluate("window.__stubUsed"))
    print("transcript in box:", repr(page.get_by_role("textbox").last.input_value()))
    context.close()


def main() -> None:
    token = demo_token()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True, args=MIC_ARGS)
        print("--- Listen (server voice) ---")
        check_listen(browser, token)
        print("--- Speak (microphone) ---")
        check_speak(browser, token)
        browser.close()
    print("done")


if __name__ == "__main__":
    main()
