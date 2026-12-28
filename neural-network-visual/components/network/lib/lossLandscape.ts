import { forwardPassSingle } from "@/components/network/lib/networkUtils";
import type { NetworkState, NeuronLayer } from "@/components/network/static/types";

export interface ConnectionRef {
  layerIndex: number;
  fromIndex: number;
  toIndex: number;
  weight: number;
}

export interface LossPoint {
  w: number;
  loss: number;
}

export interface LossSlice {
  points: LossPoint[];
  minW: number;
  maxW: number;
  lowest: LossPoint;
  currentLoss: number;
  sampleCount: number;
}

function targetFor(dataset: string, row: number[]): number[] {
  if (dataset === "iris") return row.slice(-3);
  if (dataset === "mnist") return row.slice(-10);
  return [row[row.length - 1]];
}

function lossForOutput(dataset: string, out: number[], target: number[], yMean: number | null, yStd: number | null): number {
  const eps = 1e-9;
  if (dataset === "auto_mpg") {
    const scaledTarget = yMean !== null && yStd !== null && yStd > 0 ? (target[0] - yMean) / yStd : target[0];
    const e = (out[0] ?? 0) - scaledTarget;
    return e * e;
  }
  if (dataset === "iris" || dataset === "mnist") {
    const trueIdx = target.indexOf(Math.max(...target));
    const p = Math.min(1 - eps, Math.max(eps, out[trueIdx] ?? eps));
    return -Math.log(p);
  }
  // XOR: sigmoid output + binary cross-entropy
  const p = Math.min(1 - eps, Math.max(eps, out[0] ?? eps));
  const y = target[0] >= 0.5 ? 1 : 0;
  return -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
}

/** Training loss over the stored samples, optionally with one weight replaced. */
export function localLoss(
  network: NetworkState | null,
  originalData: number[][],
  dataset: string,
  yMean: number | null,
  yStd: number | null,
  override?: { layerIndex: number; fromIndex: number; toIndex: number; value: number },
): number | null {
  if (!network?.initialized || originalData.length === 0) return null;
  // Predicting a drawn digit overwrites a row of network.input, so read MNIST
  // pixels from the dataset itself, where they still match their label.
  const inputs = dataset === "mnist" ? originalData.map((row) => row.slice(0, 784)) : (network.input ?? []);
  let layers: NeuronLayer[] = network.layers;
  if (override) {
    layers = network.layers.map((layer, li) => {
      if (li !== override.layerIndex) return layer;
      const weights = layer.weights.map((row, fi) =>
        fi === override.fromIndex
          ? row.map((w, ti) => (ti === override.toIndex ? override.value : w))
          : row,
      );
      return { ...layer, weights } as NeuronLayer;
    });
  }
  const count = Math.min(originalData.length, inputs.length, 24);
  if (count === 0) return null;
  let total = 0;
  let used = 0;
  for (let i = 0; i < count; i++) {
    const x = inputs[i];
    const row = originalData[i];
    if (!x?.length || !row?.length) continue;
    const { A } = forwardPassSingle(layers, x);
    const out = A[A.length - 1];
    if (!out?.length || !out.every(Number.isFinite)) return null;
    total += lossForOutput(dataset, out, targetFor(dataset, row), yMean, yStd);
    used++;
  }
  return used > 0 ? total / used : null;
}

/** Sample the loss as one weight moves around its current value. */
export function computeLossSlice(
  network: NetworkState | null,
  originalData: number[][],
  dataset: string,
  yMean: number | null,
  yStd: number | null,
  connection: ConnectionRef,
  steps = 24,
): LossSlice | null {
  const w0 = connection.weight;
  const span = Math.max(1.25, Math.abs(w0) * 2.25);
  const minW = w0 - span;
  const maxW = w0 + span;
  const points: LossPoint[] = [];
  for (let i = 0; i <= steps; i++) {
    const w = minW + ((maxW - minW) * i) / steps;
    const loss = localLoss(network, originalData, dataset, yMean, yStd, {
      layerIndex: connection.layerIndex,
      fromIndex: connection.fromIndex,
      toIndex: connection.toIndex,
      value: w,
    });
    if (loss === null) return null;
    points.push({ w, loss });
  }
  const lowest = points.reduce((best, p) => (p.loss < best.loss ? p : best), points[0]);
  // The current weight may fall between sampled points; evaluate it exactly.
  const currentLoss = localLoss(network, originalData, dataset, yMean, yStd);
  if (currentLoss === null) return null;
  return { points, minW, maxW, lowest, currentLoss, sampleCount: Math.min(originalData.length, network?.input?.length ?? 0, 24) };
}
