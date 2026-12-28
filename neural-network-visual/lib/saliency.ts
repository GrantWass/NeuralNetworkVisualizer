import { forwardPassSingle } from "@/components/network/lib/networkUtils";
import type { NetworkState } from "@/components/network/static/types";

const SIZE = 28;
const INK = 0.05;

/**
 * Which parts of a drawn digit mattered. For every inked pixel, erase the 3×3
 * patch around it and measure how far the predicted class's log-probability
 * falls. Positive: that ink supported the prediction. Negative: it hurt it.
 * Blank pixels stay 0, so untrained edge weights can't show up as noise.
 */
export function computeInkImportance(
  network: NetworkState | null,
  pixels: number[] | null,
  targetClass: number,
): number[] | null {
  if (!network?.initialized || !pixels || pixels.length !== SIZE * SIZE) return null;
  const { layers } = network;
  if (!layers[0]?.weights?.length) return null;

  const logProb = (input: number[]): number | null => {
    const { A } = forwardPassSingle(layers, input);
    const out = A[A.length - 1];
    const p = out?.length === 10 ? out[targetClass] : NaN;
    return Number.isFinite(p) ? Math.log(Math.max(p, 1e-12)) : null;
  };

  const base = logProb(pixels);
  if (base === null) return null;

  const importance = new Array<number>(SIZE * SIZE).fill(0);
  for (let row = 0; row < SIZE; row++) {
    for (let col = 0; col < SIZE; col++) {
      if (pixels[row * SIZE + col] <= INK) continue;
      const erased = [...pixels];
      for (let r = Math.max(0, row - 1); r <= Math.min(SIZE - 1, row + 1); r++) {
        for (let c = Math.max(0, col - 1); c <= Math.min(SIZE - 1, col + 1); c++) erased[r * SIZE + c] = 0;
      }
      const without = logProb(erased);
      if (without === null) return null;
      importance[row * SIZE + col] = base - without;
    }
  }
  return importance;
}

/** Largest absolute value, used to scale the colors. */
export function peakMagnitude(values: number[]): number {
  return values.reduce((peak, v) => Math.max(peak, Math.abs(v)), 0);
}
