import type { OfflineAnswerPack } from "../api/types";

/**
 * Offline chat answers.
 *
 * The pack is the same curated text tier 1 serves online, so an offline reply
 * is never a different, model-generated claim. Matching is deliberately simple
 * and local: token overlap against curated questions, plus the scheme list.
 */

const CACHE_KEY = "fg_chat_pack";

const STOP_WORDS = new Set([
  "what",
  "which",
  "how",
  "the",
  "and",
  "for",
  "with",
  "from",
  "that",
  "this",
  "should",
  "would",
  "could",
  "can",
  "does",
  "did",
  "are",
  "was",
  "were",
  "is",
  "my",
  "me",
  "you",
  "your",
  "please",
  "about",
  "when",
  "where",
  "why",
  "kya",
  "kaise",
  "kaun",
  "mera",
  "meri",
  "hai",
  "hain",
  "ke",
  "ki",
  "ka",
]);

function tokens(text: string): string[] {
  return (text || "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter((token) => token.length > 1 && !STOP_WORDS.has(token));
}

export function readCachedPack(): OfflineAnswerPack | null {
  try {
    const raw = localStorage.getItem(CACHE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as OfflineAnswerPack;
    if (!parsed || !Array.isArray(parsed.faq)) return null;
    return parsed;
  } catch {
    // A corrupt cache simply means no offline answers, not a crash.
    return null;
  }
}

export function cachePack(pack: OfflineAnswerPack): void {
  try {
    localStorage.setItem(CACHE_KEY, JSON.stringify(pack));
  } catch {
    // Storage may be full or blocked; offline answers stay unavailable.
  }
}

function schemeAnswer(pack: OfflineAnswerPack, query: string): string | null {
  const lowered = query.toLowerCase();
  const match = pack.schemes.find((scheme) => {
    const name = (scheme.name || "").toLowerCase();
    if (name && lowered.includes(name)) return true;
    const distinctive = name.split(/\s+/).filter((word) => word.length > 4);
    return distinctive.some((word) => lowered.includes(word));
  });
  if (!match) return null;
  return [
    `${match.name} (${match.category}) — ${match.amount}.`,
    `Published eligibility: ${match.eligibility}.`,
    `Official details: ${match.link}`,
    "Only the implementing agency can confirm your application.",
  ].join("\n");
}

export function findOfflineAnswer(
  query: string,
  pack: OfflineAnswerPack,
): string | null {
  const scheme = schemeAnswer(pack, query);
  if (scheme) return scheme;

  const queryTokens = tokens(query);
  if (queryTokens.length === 0) return null;

  let best: { score: number; answer: string } | null = null;
  for (const row of pack.faq) {
    const rowTokens = new Set(tokens(row.q));
    if (rowTokens.size === 0) continue;
    const hits = queryTokens.filter((token) => rowTokens.has(token)).length;
    const score = hits / Math.max(3, Math.min(queryTokens.length, 6));
    if (!best || score > best.score) {
      best = { score, answer: row.a };
    }
  }

  // Below this the "match" is a couple of shared common words, which reads as
  // a wrong answer. Say nothing rather than something misleading.
  return best && best.score >= 0.5 ? best.answer : null;
}
