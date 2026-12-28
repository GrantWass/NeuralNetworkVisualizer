"use client";

import { useMemo } from "react";
import type { NetworkState } from "@/components/network/static/types";

interface LayerHealth {
  name: string;
  /** Share of samples on which each neuron outputs more than zero, 0..1 */
  rates: number[];
  sampleCount: number;
  deadCount: number;
}

/**
 * Firing rates for hidden ReLU layers. "Firing" and "dead" only mean something
 * for ReLU, so other activations and the output layer are left out.
 */
export function computeLayerHealth(network: NetworkState | null): LayerHealth[] {
  if (!network?.initialized) return [];
  const out: LayerHealth[] = [];
  // The last two entries are the output layer and an empty placeholder.
  network.layers.slice(0, -2).forEach((layer, i) => {
    const samples = layer.A;
    if (layer.activation !== "relu" || !samples?.length || !samples[0]?.length) return;
    const rates = samples[0].map((_, n) => samples.filter((acts) => (acts?.[n] ?? 0) > 0).length / samples.length);
    out.push({
      name: `Hidden ${i + 1}`,
      rates,
      sampleCount: samples.length,
      deadCount: rates.filter((r) => r === 0).length,
    });
  });
  return out;
}

function cellStyle(rate: number) {
  if (rate === 0) return { background: "#fee2e2", color: "#b91c1c", borderColor: "#fca5a5" };
  const mix = (from: number, to: number) => Math.round(from + (to - from) * rate);
  return {
    background: `rgb(${mix(238, 67)},${mix(242, 56)},${mix(255, 202)})`,
    color: rate > 0.65 ? "#ffffff" : "#1e1b4b",
    borderColor: "transparent",
  };
}

export function NeuronHealth({ network }: { network: NetworkState | null }) {
  const layers = useMemo(() => computeLayerHealth(network), [network]);
  const trained = Boolean(network?.initialized && network.layers[0]?.A?.length);
  const total = layers.reduce((s, l) => s + l.rates.length, 0);
  const dead = layers.reduce((s, l) => s + l.deadCount, 0);

  return (
    <div id="neuron-health" className="bg-white p-3 sm:p-4 rounded-lg border border-gray-200 h-full scroll-mt-20">
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <h3 className="text-sm font-semibold text-gray-800">Neuron Activity</h3>
        {total > 0 && (
          <span
            className={`text-xs font-semibold px-2 py-0.5 rounded-full border ${
              dead > 0 ? "bg-red-50 text-red-700 border-red-200" : "bg-emerald-50 text-emerald-700 border-emerald-200"
            }`}
          >
            {dead > 0 ? `${dead} of ${total} dead` : `All ${total} firing`}
          </span>
        )}
      </div>

      {total === 0 ? (
        <div className="h-28 mt-3 px-4 flex items-center justify-center text-center text-sm text-gray-500 border border-dashed border-gray-200 rounded">
          {trained
            ? "This check is for ReLU neurons. Set a hidden layer to ReLU to use it."
            : "Train the network to see which neurons fire and which are dead"}
        </div>
      ) : (
        <>
          <p className="text-xs text-gray-500 mt-0.5">
            How often each ReLU neuron outputs more than zero, over {layers[0].sampleCount} samples.
          </p>
          <div className="mt-3 space-y-3">
            {layers.map((layer) => (
              <div key={layer.name}>
                <p className="text-xs font-semibold text-gray-700 mb-1.5">{layer.name}</p>
                <div
                  className="grid gap-1"
                  style={{ gridTemplateColumns: `repeat(${Math.min(Math.max(layer.rates.length, 4), 8)}, minmax(0, 1fr))` }}
                >
                  {layer.rates.map((rate, n) => {
                    const label = `${layer.name}, neuron ${n + 1}: fires on ${Math.round(rate * 100)}% of samples${rate === 0 ? " (dead)" : ""}`;
                    return (
                      <div
                        key={n}
                        role="img"
                        aria-label={label}
                        title={label}
                        className="h-7 rounded-[5px] flex items-center justify-center text-[11px] font-semibold tabular-nums border"
                        style={cellStyle(rate)}
                      >
                        {rate === 0 ? "dead" : `${Math.round(rate * 100)}%`}
                      </div>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
          {dead > 0 && (
            <p className="mt-3 text-xs text-gray-600 leading-snug">
              A dead neuron outputs 0 for every sample here, so it gets no gradient and stops learning. Try a lower
              learning rate, or switch the layer to tanh.
            </p>
          )}
        </>
      )}
    </div>
  );
}
