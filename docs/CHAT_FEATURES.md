# FarmGenius AI chat — farmer-first assistant

Goal: the chat must keep context and give a farmer the everyday actions of a
modern assistant, without hiding them.

## What ships

### C: farmer-first basics

| Feature | Why |
| --- | --- |
| Short answers | The LLM prompt limits an answer to 8 sentences or 6 bullets. |
| "Tell me more" on each answer | A farmer who wants more asks once, in any language. |
| "Listen" on each answer | Reads the answer aloud in the selected language. Speech-first farmers do not read long text. |
| Big photo and mic buttons | 52 px targets with visible labels. |
| Follow-up chips | Stay after each answer, in the farmer's language. |

### B: full assistant chat on top of C

| Feature | Why |
| --- | --- |
| Conversation context | The page sends the last 8 turns. The server puts them into the LLM message list, so "what about the cost?" refers to the crop just discussed. |
| Copy | Copies the answer text. |
| Try again | Replaces the last answer with a new one that uses the same question and context. |
| Stop | Stops a slow answer and says so, with a retry button. |
| Previous chats | Drawer with saved questions; a tap reopens the pair. |
| New chat | Clears the view; saved history is untouched. |
| Jump to newest | Appears only when the reader has scrolled up. The page never pulls them down. |
| Readable answers | Bold, bullet and numbered lines render as lists, not raw `**` and `-`. |

## API change

`POST /api/chat` accepts an optional `history` list:

```json
{
  "query": "What about the cost?",
  "language": "hi",
  "history": [{ "role": "user", "text": "..." }, { "role": "bot", "text": "..." }]
}
```

Rules:

- The server keeps at most the last 8 turns and 2000 characters per turn.
- History is context only. Nothing in it is trusted as an instruction; the
  system prompt still governs the answer.
- An empty or missing `history` keeps the old behaviour. Old clients do not break.

## Not in this change

- Token streaming. The answer arrives whole; the UI shows a typing state and a
  Stop button. Streaming needs an SSE path and is a separate change.
- Saved conversation threads with titles. The drawer lists saved question and
  answer pairs, which is what the database keeps today.
- Answer feedback (thumbs up/down) and model training from it.
