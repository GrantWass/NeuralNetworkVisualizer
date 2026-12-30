/**
 * In-browser GPT-2 inference using the custom ONNX model at /models/gpt2-viz-q8.onnx.
 *
 * The model was exported with all intermediate tensors as named outputs:
 *   logits          [1, seq, 50257]
 *   l{N}.q          [1, 12, seq, 64]   real query vectors
 *   l{N}.k          [1, 12, seq, 64]   real key vectors
 *   l{N}.v          [1, 12, seq, 64]   real value vectors
 *   l{N}.attn       [1, 12, seq, seq]  real softmax attention weights
 *   l{N}.ffn_in     [1, seq, 768]      LayerNorm'd residual entering FFN
 *   l{N}.ffn_hidden [1, seq, 3072]     post-GELU hidden activations
 *   l{N}.ffn_out    [1, seq, 768]      FFN output before residual add
 *
 * Tokenisation reuses @xenova/transformers. /transformers calls runGPT2Inference;
 * the "type your own sentence" lab on /attention calls encodeGPT2, loadGPT2 and
 * runNextWordStep. Both share one download and one session.
 */

import type { LayerData, VizExample } from "@/components/transformer/TransformerArchitectureViz";
import { HIDDEN_NEXT_IDS, NEXT_WORD_COUNT, topNextIds, unpackAttention, type NextWordStep } from "./nextWord";

const MODEL_URL = "https://dm8g8td24lur.cloudfront.net/gpt2-viz-q8.onnx"; // bump when model file changes
const MODEL_BYTES = 125_835_532; // only used if the server sends no content-length
const MAX_TOKENS = 8;
const N_LAYERS   = 12;
const N_HEADS    = 12;
const HEAD_DIM   = 64;

// ─── Singletons ───────────────────────────────────────────────────────────────

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let _tokenizer: any     = null;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
let _session:   any     = null;
let _tokenizerPromise: Promise<void> | null = null;
let _sessionPromise: Promise<void> | null = null;

// Whoever asks while a download is already running still sees its progress.
type ProgressListener = (percent: number) => void;
const _listeners = new Set<ProgressListener>();
let _progress = 0;
function report(percent: number) {
  _progress = percent;
  _listeners.forEach((listen) => listen(percent));
}

/** Run a loader once. A failure isn't remembered, so a retry really tries again. */
function loadTokenizer(): Promise<void> {
  _tokenizerPromise ??= loadTokenizerInner().catch((e) => {
    _tokenizerPromise = null;
    throw e;
  });
  return _tokenizerPromise;
}

async function loadAll(onProgress?: ProgressListener): Promise<void> {
  if (onProgress) {
    _listeners.add(onProgress);
    onProgress(_progress);
  }
  try {
    await loadTokenizer();
    _sessionPromise ??= loadSessionInner().catch((e) => {
      _sessionPromise = null;
      _progress = 0;
      throw e;
    });
    await _sessionPromise;
  } finally {
    if (onProgress) _listeners.delete(onProgress);
  }
}

async function loadTokenizerInner(): Promise<void> {
  // ORT must be configured before @xenova/transformers loads it
  const ort = await import("onnxruntime-web");
  ort.env.wasm.wasmPaths = "/ort-wasm/";  // served from public/ort-wasm/
  ort.env.wasm.numThreads = 1;            // no SharedArrayBuffer in dev (no COEP/COOP)

  const { AutoTokenizer, env } = await import("@xenova/transformers");
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (env as any).allowLocalModels = false;
  _tokenizer = await AutoTokenizer.from_pretrained("Xenova/gpt2");
}

async function loadSessionInner(): Promise<void> {
  const ort = await import("onnxruntime-web");
  const response = await fetch(MODEL_URL);
  if (!response.ok) throw new Error(`Failed to fetch model: ${response.status}`);

  // Write straight into one buffer: phones are short on memory, and joining chunks
  // at the end would briefly hold the whole model twice.
  const contentLength = Number(response.headers.get("content-length") ?? 0);
  const reader = response.body!.getReader();
  let buffer = new Uint8Array(contentLength || MODEL_BYTES);
  let received = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (received + value.length > buffer.length) {
      const bigger = new Uint8Array(Math.max(buffer.length * 2, received + value.length));
      bigger.set(buffer.subarray(0, received));
      buffer = bigger;
    }
    buffer.set(value, received);
    received += value.length;
    report(Math.min(95, Math.round(received / buffer.length * 95)));
  }
  if (contentLength && received < contentLength) throw new Error("The model download was cut short.");
  if (received < buffer.length) buffer = buffer.slice(0, received);

  report(98);
  _session = await ort.InferenceSession.create(buffer.buffer, {
    executionProviders: ["wasm"],
  });
  report(100);
}

// ORT can't run one session twice at once, so runs wait their turn.
let _lastRun: Promise<unknown> = Promise.resolve();

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function runSession(tokenIds: number[], outputs?: string[]): Promise<Record<string, any>> {
  const run = _lastRun.then(async () => {
    const ort = await import("onnxruntime-web");
    const input = new ort.Tensor("int64", BigInt64Array.from(tokenIds.map(BigInt)), [1, tokenIds.length]);
    return outputs ? _session.run({ input_ids: input }, outputs) : _session.run({ input_ids: input });
  });
  _lastRun = run.catch(() => {});
  return run;
}

function encode(sentence: string): number[] {
  return Array.from(_tokenizer(sentence).input_ids.data as BigInt64Array, Number);
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

function r4(x: number) { return Math.round(x * 1e4) / 1e4; }

/** Extract [N_HEADS, n, HEAD_DIM] from flat Float32Array with shape [1, N_HEADS, n, HEAD_DIM]. */
function extractHeads(data: Float32Array, n: number): number[][][] {
  return Array.from({ length: N_HEADS }, (_, h) =>
    Array.from({ length: n }, (_, s) =>
      Array.from({ length: HEAD_DIM }, (_, d) =>
        r4(data[h * n * HEAD_DIM + s * HEAD_DIM + d])
      )
    )
  );
}

/** Extract [N_HEADS, n, n] from flat Float32Array with shape [1, N_HEADS, n, n]. */
function extractAttn(data: Float32Array, n: number): number[][][] {
  return Array.from({ length: N_HEADS }, (_, h) =>
    Array.from({ length: n }, (_, row) =>
      Array.from({ length: n }, (_, col) =>
        r4(data[h * n * n + row * n + col])
      )
    )
  );
}

/** Extract [n, dim] from flat Float32Array with shape [1, n, dim]. */
function extract2D(data: Float32Array, n: number, dim: number): number[][] {
  return Array.from({ length: n }, (_, s) =>
    Array.from({ length: dim }, (_, d) => r4(data[s * dim + d]))
  );
}

// ─── Public API ───────────────────────────────────────────────────────────────

export async function runGPT2Inference(
  sentence: string,
  onProgress?: (p: number) => void,
): Promise<VizExample> {
  await loadAll(onProgress);

  // Tokenize and truncate
  const allIds   = encode(sentence);
  const truncatedFromTokenCount = allIds.length > MAX_TOKENS ? allIds.length : undefined;
  const tokenIds = allIds.slice(0, MAX_TOKENS);
  const n        = tokenIds.length;
  const tokens   = tokenIds.map((id) => (_tokenizer.decode([id]) as string).trim() || `[${id}]`);

  // Run ONNX model
  const results = await runSession(tokenIds);

  // ── Next-word probabilities ──────────────────────────────────────────────
  const logitsData = results["logits"].data as Float32Array;
  const vocabSize  = results["logits"].dims[2] as number;
  const lastOff    = (n - 1) * vocabSize;

  let maxL = -Infinity;
  for (let i = lastOff; i < lastOff + vocabSize; i++) if (logitsData[i] > maxL) maxL = logitsData[i];
  const exps = new Float32Array(vocabSize);
  let sumE = 0;
  for (let i = 0; i < vocabSize; i++) { exps[i] = Math.exp(logitsData[lastOff + i] - maxL); sumE += exps[i]; }
  const order = Array.from({ length: vocabSize }, (_, i) => i).sort((a, b) => exps[b] - exps[a]);
  const nextWordProbs = order.slice(0, 20).map((id) => ({
    token: (_tokenizer.decode([id]) as string).trim() || `[${id}]`,
    prob:  r4(exps[id] / sumE),
  }));

  // ── Per-layer real Q / K / V / attention / FFN activations ─────────────
  const FFN_HIDDEN_DIM = 3072;
  const EMBED_DIM      = 768;

  const layers: LayerData[] = Array.from({ length: N_LAYERS }, (_, layerIdx) => {
    // Fail with a diagnosable message if the ONNX export is missing expected outputs
    for (const key of [`l${layerIdx}.q`, `l${layerIdx}.k`, `l${layerIdx}.v`, `l${layerIdx}.attn`]) {
      if (!results[key]) {
        throw new Error(`Model output is missing "${key}" — the ONNX export may be out of date.`);
      }
    }
    const qVecs = extractHeads(results[`l${layerIdx}.q`].data as Float32Array, n);
    const kVecs = extractHeads(results[`l${layerIdx}.k`].data as Float32Array, n);
    const vVecs = extractHeads(results[`l${layerIdx}.v`].data as Float32Array, n);
    const multiHeadAttention = extractAttn(results[`l${layerIdx}.attn`].data as Float32Array, n);

    const attentionMatrix = Array.from({ length: n }, (_, row) =>
      Array.from({ length: n }, (_, col) => {
        let s = 0;
        for (let h = 0; h < N_HEADS; h++) s += multiHeadAttention[h][row][col];
        return r4(s / N_HEADS);
      })
    );

    const ffnIn     = results[`l${layerIdx}.ffn_in`]
      ? extract2D(results[`l${layerIdx}.ffn_in`].data     as Float32Array, n, EMBED_DIM)
      : Array.from({ length: n }, () => [] as number[]);
    const ffnHidden = results[`l${layerIdx}.ffn_hidden`]
      ? extract2D(results[`l${layerIdx}.ffn_hidden`].data  as Float32Array, n, FFN_HIDDEN_DIM)
      : Array.from({ length: n }, () => [] as number[]);
    const ffnOut    = results[`l${layerIdx}.ffn_out`]
      ? extract2D(results[`l${layerIdx}.ffn_out`].data     as Float32Array, n, EMBED_DIM)
      : Array.from({ length: n }, () => [] as number[]);

    return {
      layerIdx, multiHeadAttention, attentionMatrix,
      queryVectors: qVecs, keyVectors: kVecs, valueVectors: vVecs,
      ffnIn, ffnHidden, ffnOut,
    };
  });

  return {
    id: "custom",
    label: `"${sentence}"`,
    tokens,
    layers,
    nextWordProbs,
    truncatedFromTokenCount,
  };
}

/** Token ids for a sentence. Needs only the small tokenizer, so length can be checked before the model download. */
export async function encodeGPT2(sentence: string): Promise<number[]> {
  await loadTokenizer();
  return encode(sentence);
}

/** Download and start the model (~126 MB the first time). Safe to call repeatedly. */
export const loadGPT2 = (onProgress?: ProgressListener): Promise<void> => loadAll(onProgress);

/** One forward pass: every head's attention weights, and the likeliest next tokens. */
export async function runNextWordStep(ids: number[]): Promise<NextWordStep> {
  await loadAll();
  const n = ids.length;
  const attnKeys = Array.from({ length: N_LAYERS }, (_, layer) => `l${layer}.attn`);
  const results = await runSession(ids, ["logits", ...attnKeys]);
  const decode = (id: number) =>
    _tokenizer.decode([id], { clean_up_tokenization_spaces: false }) as string;
  const logits = results["logits"];

  return {
    ids,
    tokens: ids.map(decode),
    attention: attnKeys.map((key) => unpackAttention(results[key].data as Float32Array, N_HEADS, n)),
    nextWords: topNextIds(logits.data as Float32Array, logits.dims[2], NEXT_WORD_COUNT, HIDDEN_NEXT_IDS)
      .map(({ id, prob }) => ({ id, prob, text: decode(id) })),
  };
}
