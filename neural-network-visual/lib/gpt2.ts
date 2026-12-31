export type Gpt2Size = { name: string; layers: number; heads: number; width: number };

/** The four released GPT-2 models: https://huggingface.co/openai-community/gpt2 */
export const GPT2_SIZES: readonly Gpt2Size[] = [
  { name: "GPT-2 small", layers: 12, heads: 12, width: 768 },
  { name: "GPT-2 medium", layers: 24, heads: 16, width: 1024 },
  { name: "GPT-2 large", layers: 36, heads: 20, width: 1280 },
  { name: "GPT-2 XL", layers: 48, heads: 25, width: 1600 },
];

export const GPT2_VOCABULARY = 50257;
export const GPT2_CONTEXT = 1024;

/** Learned numbers in each part. The output layer reuses the token embeddings, so it adds none. */
export function gpt2Parameters({ layers, width }: Pick<Gpt2Size, "layers" | "width">) {
  const tokenEmbeddings = GPT2_VOCABULARY * width;
  const positionEmbeddings = GPT2_CONTEXT * width;
  // Q, K, V and the output projection: width × width weights and one bias per output.
  const attention = layers * 4 * (width * width + width);
  // Up to 4 × width, then back down.
  const feedForward = layers * (width * 4 * width + 4 * width + (4 * width * width + width));
  // A scale and a shift per number: two in each block and one at the end.
  const layerNorm = (layers * 2 + 1) * 2 * width;
  const total = tokenEmbeddings + positionEmbeddings + attention + feedForward + layerNorm;
  return { tokenEmbeddings, positionEmbeddings, attention, feedForward, layerNorm, total };
}
