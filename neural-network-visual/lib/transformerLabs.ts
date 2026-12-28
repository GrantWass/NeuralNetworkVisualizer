// Pure math behind the transformer and attention interactive labs.
// No React or DOM dependencies so everything here can be tested in Node.

/** Numerically stable softmax with temperature (τ). Lower τ → sharper distribution. */
export function softmax(scores: number[], temperature = 1): number[] {
  const t = Math.max(temperature, 1e-3);
  const scaled = scores.map((s) => s / t);
  const max = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(s - max));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/** Dot product of two equal-length vectors. */
export function dot(a: number[], b: number[]): number {
  let sum = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) sum += (a[i] ?? 0) * (b[i] ?? 0);
  return sum;
}

// ─── Positional encoding ─────────────────────────────────────────────────────

/** Sinusoidal positional encoding value for one position and one dimension. */
export function positionalEncoding(pos: number, dim: number, dModel = 64): number {
  const pair = Math.floor(dim / 2);
  const angle = pos / Math.pow(10000, (2 * pair) / dModel);
  return dim % 2 === 0 ? Math.sin(angle) : Math.cos(angle);
}

/** The full (positions × dModel) encoding matrix. */
export function positionalMatrix(positions: number, dModel = 64): number[][] {
  return Array.from({ length: positions }, (_, pos) =>
    Array.from({ length: dModel }, (_, dim) => positionalEncoding(pos, dim, dModel)),
  );
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const d = dot(a, b);
  const na = Math.sqrt(dot(a, a));
  const nb = Math.sqrt(dot(b, b));
  if (na === 0 || nb === 0) return 0;
  return d / (na * nb);
}

// ─── Head attention split ────────────────────────────────────────────────────

export interface AttentionSplit {
  earlier: number;
  previous: number;
  self: number;
  later: number;
}

/**
 * How a head divides its attention, averaged over words: two or more words back,
 * the word just before, the word itself, and words after. The parts sum to 1.
 * Special tokens like [CLS] are dropped and each row is rescaled without them.
 */
export function attentionSplit(tokens: string[], matrix: number[][]): AttentionSplit {
  const keep = tokens.map((_, i) => i).filter((i) => !/^\[.*\]$/.test(tokens[i]));
  const split: AttentionSplit = { earlier: 0, previous: 0, self: 0, later: 0 };
  let rows = 0;
  keep.forEach((from, i) => {
    const row = keep.map((to) => matrix[from]?.[to] ?? 0);
    const sum = row.reduce((a, b) => a + b, 0);
    if (sum <= 0) return;
    rows++;
    row.forEach((v, j) => {
      const part = j > i ? "later" : j === i ? "self" : j === i - 1 ? "previous" : "earlier";
      split[part] += v / sum;
    });
  });
  if (rows > 0) for (const key of Object.keys(split) as (keyof AttentionSplit)[]) split[key] /= rows;
  return split;
}
