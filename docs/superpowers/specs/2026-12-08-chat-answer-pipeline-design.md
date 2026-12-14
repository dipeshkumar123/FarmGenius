# Chat answer pipeline — design

Status: approved (user delegated the choice on 2026-12-08).

## Intent and why

The chat currently mixes canned regex-routed answers with unvalidated LLM text.
Two symptoms were reproduced against the running API:

1. A long answer was returned cut mid-list (`- **Chemical Rotation**:`) because
   the provider call used `max_tokens=500` and `finish_reason` was ignored.
2. An LLM answer ended with an invented citation
   (`Source: [ICAR Tomato Nutrient Guidelines](https://www.icar.org.in)`), and
   every LLM answer reported a hardcoded `confidence=0.8`.
3. Offline, the chat is a dead end: the client shows one fixed apology string
   and never consults local knowledge.
4. Disease questions that ask for action ("what do I spray?") are answered with
   a generic template at confidence 0.85, ignoring the question.

## Goals

- A farmer never receives a truncated answer presented as complete.
- The same question gets the same answer when the answer is a fact we hold.
- LLM text is checked before it reaches the farmer.
- Offline chat still answers the questions we have curated.
- Answers can improve the local knowledge base without per-request retraining.

## Non-goals

- Streaming responses.
- Free-text medical/legal advice; dosage validation against product labels.
- Per-request model mutation (rejected: refitting a shared TF-IDF index per
  request is unsafe under concurrency and would bake unverified LLM text into
  offline answers).

## Tiers

| Tier | Source | When | Validated |
|------|--------|------|-----------|
| 0 | Price / weather / scheme / crop-value / disease-record handlers | Always, offline included | n/a (structured data) |
| 1 | FAQ embedding retrieval at ≥ 0.45 similarity | Online or offline (bundled pack) | n/a (curated) |
| 2 | LLM (OpenRouter DeepSeek) | Online only, after 0 and 1 decline | Yes — `answer_validator` |
| — | "No verified answer, contact your KVK" | When 2 fails validation or is unavailable | n/a |

Disease questions that *ask for an action* (`how`, `control`, `spray`, `dose`,
`organic`, …) are answered by tier 2 grounded on the matching disease record;
descriptive questions keep the tier-0 record. Offline, the record is the answer.

## Truncation handling

`max_tokens=1000`. If `finish_reason == "length"`, retry once at 1600 tokens
with an instruction to finish concisely. If still length-limited, trim to the
last complete sentence and set `truncated=true` so the caller can say so.

## Validation (`src/services/answer_validator.py`)

- strips markdown links to their label and removes bare URLs,
- drops `Source:` / `Reference:` lines (models invent them),
- removes overclaim sentences ("guaranteed", "100% effective", "miracle"),
- rejects answers that do not end on a complete sentence after trimming,
- requires native script for hi/kn/te/ta/mr answers,
- rejects fragments under 15 characters.

A rejected answer falls back to the tier-0/1 answer if one exists, otherwise to
the KVK message — never to the rejected text.

## Learning loop

Every served answer is appended to `data/learning/answers.jsonl`
(`query, answer, language, source, intent, validated, truncated, user_id`).
`scripts/promote_answers.py` is the only thing that writes the FAQ corpus: it
promotes an LLM answer only when it is validated, appears for the same
normalised question at least 3 times, contains no URL, number-with-unit dosage
or brand-like capitalised token, and the question is not already covered. It
then rebuilds `models/faq_embeddings.pkl`. There is no runtime retraining.

## Left to the builder

- Threshold tuning once real traffic exists.
- Whether the review gate becomes human review later.
