// Pure helpers behind the "type your own sentence" lab on /attention.
// No React, DOM or model dependencies so everything here can be tested in Node.

/** Longest typed sentence, in characters and in GPT-2 tokens. */
export const MAX_SENTENCE_CHARS = 90;
export const MAX_PROMPT_TOKENS = 14;
/** Typed tokens plus picked ones. Beyond this the grid is unreadable on a phone. */
export const MAX_TOTAL_TOKENS = 18;
export const NEXT_WORD_COUNT = 8;
/** GPT-2's "document ends here" marker. It isn't a word anyone can add to a sentence. */
export const END_OF_TEXT_ID = 50256;
/**
 * Never offered as next words: the end marker, and "\n" and "\n\n". After one line
 * break GPT-2 is almost certain of another, which would leave nothing to choose.
 */
export const HIDDEN_NEXT_IDS: readonly number[] = [END_OF_TEXT_ID, 198, 628];

export interface NextWord {
  id: number;
  /** Exact text the token adds, including its leading space if it has one. */
  text: string;
  prob: number;
}

export interface NextWordStep {
  ids: number[];
  /** Exact text of each token. */
  tokens: string[];
  /** Attention weights as [layer][head][from][to]. */
  attention: number[][][][];
  nextWords: NextWord[];
}

/** Trim and collapse spaces: a trailing space is its own token and spoils GPT-2's guess. */
export function normalizeSentence(input: string): string {
  return input.replace(/\s+/g, " ").trim();
}

/** Softmax over the whole vocabulary for the last position, then the `count` likeliest ids. */
export function topNextIds(
  logits: ArrayLike<number>,
  vocabSize: number,
  count: number,
  skip: readonly number[] = [],
): { id: number; prob: number }[] {
  const offset = logits.length - vocabSize;
  let max = -Infinity;
  for (let i = 0; i < vocabSize; i++) max = Math.max(max, logits[offset + i]);
  let sum = 0;
  for (let i = 0; i < vocabSize; i++) sum += Math.exp(logits[offset + i] - max);

  const best: { id: number; prob: number }[] = [];
  for (let id = 0; id < vocabSize; id++) {
    if (skip.includes(id)) continue;
    const prob = Math.exp(logits[offset + id] - max) / sum;
    if (best.length === count && prob <= best[count - 1].prob) continue;
    const at = best.findIndex((b) => prob > b.prob);
    best.splice(at === -1 ? best.length : at, 0, { id, prob });
    if (best.length > count) best.pop();
  }
  return best;
}

/** Turn a flat [1, heads, n, n] tensor into [head][from][to]. */
export function unpackAttention(data: ArrayLike<number>, heads: number, n: number): number[][][] {
  return Array.from({ length: heads }, (_, h) =>
    Array.from({ length: n }, (_, from) =>
      Array.from({ length: n }, (_, to) => data[(h * n + from) * n + to]),
    ),
  );
}

export function averageHeads(heads: number[][][]): number[][] {
  return heads[0].map((row, from) =>
    row.map((_, to) => heads.reduce((sum, head) => sum + head[from][to], 0) / heads.length),
  );
}

/**
 * What to print for a token that follows `before` (nothing, at the start). A piece
 * that joins the word before it gets a hyphen, as in "-ing".
 */
export function tokenLabel(text: string, before = ""): string {
  const word = text.trim();
  if (!word) return text.includes("\n") ? "↵ new line" : "space";
  if (word.includes("\uFFFD")) return "part of a symbol";
  const joins = /\S$/.test(before) && !/^\s/.test(text) && /^[\p{L}\p{N}]/u.test(word);
  return joins ? `-${word}` : word;
}
