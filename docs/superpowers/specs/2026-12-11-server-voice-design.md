# Server voice for the FarmGenius chat

Date: 2026-12-11
Status: approved and built

## Intent

The chat "Listen" button should speak in a natural Indian voice. The voice
must be the same on every phone, tablet and computer. Today the button uses
the device voice. That voice sounds robotic, and many devices have no voice
for Hindi, Kannada, Marathi, Tamil or Telugu.

## Goals

- One good Indian neural voice per app language (en, hi, kn, mr, ta, te).
- No device voice needed for the main path.
- Same voice on Android, iPhone, Windows and Linux.
- Free. No paid account and no API key.
- Speech starts fast and can be stopped at any time.
- Works as a fallback when the server voice fails or the phone is offline.

## Non-goals

- A voice picker (male/female/child). One warm voice per language.
- Speech input (the microphone path stays as it is).
- Downloading audio for offline listening.
- Replacing the answer text.

## Constraints

- Only free services.
- The app already talks to the backend over `/api`, and the CORS origins are
  fixed, so the audio must come from the same backend.
- The free voice service is Microsoft's Edge read-aloud endpoint, used through
  the `edge-tts` Python package. It has no key and no promise of up time. It
  can change or break. A paid or official service must be a one-function swap
  later.

## Approaches

- **A. Server voice with `edge-tts`.** The backend makes MP3 with a free
  Indian neural voice and sends it to the app. Cheap, no signup, all six
  languages. Risk: unofficial service, no SLA.
- **B. Official cloud voice (Azure, Google, Sarvam).** Same design, but a key
  and a free monthly limit. Safer for a paid product, heavier setup.
- **C. Keep the device voice.** No internet needed, but this is the problem:
  most devices lack Indian voices and sound robotic.

Picked: **A**, built so B is a one-function swap.

## Design

### Backend

New `src/services/speech_model.py`:

- `VOICES`: language code to voice name.
  en `en-IN-NeerjaNeural`, hi `hi-IN-SwaraNeural`, kn `kn-IN-SapnaNeural`,
  mr `mr-IN-AarohiNeural`, ta `ta-IN-PallaviNeural`,
  te `te-IN-ShrutiNeural`.
- `voice_for(language)` returns the voice or a safe Indian English fallback
  for an unknown language.
- `synthesize(text, language)` is an async generator of MP3 bytes, so the
  first sound leaves the server before the whole file is ready.
- The service does not raise on provider failure; it yields nothing and the
  router answers 503 with a clear code.

New route in `src/routers/main.py`:

- `POST /api/chat/speech` with `{text, language}`.
- Returns `audio/mpeg` as a streaming response with
  `Cache-Control: no-store`.
- `text` is trimmed and limited to 1200 characters. An empty text answers
  422 `empty_text`. A provider failure answers 503 `speech_unavailable`.
- No login needed, the same as `/chat`.

`requirements.txt` gets `edge-tts>=7,<8`.

### Frontend

- `ENDPOINTS.chatSpeech = "/chat/speech"`.
- `chatService.speech({text, language})` returns an MP3 `Blob`. The API client
  gets a small `postBlob` path, so no ad-hoc `fetch` is added.
- `ChatPage` "Listen": the answer is split into sentence groups of about 200
  characters (the helper already exists). The page asks the backend for the
  first group, plays it, and fetches the next group while the current one
  plays. This gives a quick start and a small pause at each full stop.
- The playing audio is one `HTMLAudioElement`. **Stop** pauses it, cancels the
  next fetch and clears the speaking state.
- Each group is cached in memory by text and language for the session, so a
  second Listen on the same answer is instant.
- If the request fails, or the app is offline, the page uses the current
  device voice. The farmer still hears the answer.
- The existing voice picking and sentence splitting stay for that fallback.

### Tests

- Voice map covers exactly the six app languages.
- Empty text answers 422. Provider failure answers 503.
- `synthesize` is monkeypatched, so no test touches the network.
- The frontend contract test finds `/chat/speech` in the OpenAPI document.
- Browser check with the real backend: Listen plays audio (the audio element
  reports a duration and a current time), Stop stops it, and the button
  returns to Listen. The check runs on desktop and phone widths.

## What is left to the builder

- Exact `rate` and `pitch` values for the voices.
- Whether the memory cache should be capped, and how.
- The final wording of the 503 message in the six locales.
- Where the voice names live if a language is added later.
