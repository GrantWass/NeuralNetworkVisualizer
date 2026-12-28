"use client";

import { useMemo } from "react";
import type { NetworkState } from "@/components/network/static/types";
import { LabDisclosure } from "@/components/LabDisclosure";
import { computeLayerHealth, NeuronHealth } from "@/components/network/neuron-health";
import { WeightHistogram, weightIssue } from "@/components/network/weight-histogram";

/** What the closed row should warn about, or null when nothing looks wrong. */
export function internalsWarning(network: NetworkState | null): string | null {
  const dead = computeLayerHealth(network).reduce((s, l) => s + l.deadCount, 0);
  const issue = weightIssue(network);
  const notes = [
    dead > 0 ? `${dead} dead neuron${dead === 1 ? "" : "s"}` : null,
    issue === "large" ? "very large weights" : issue === "small" ? "weights near zero" : null,
  ].filter(Boolean);
  return notes.length ? notes.join(", ") : null;
}

export function NetworkInternals({ network }: { network: NetworkState | null }) {
  const warning = useMemo(() => internalsWarning(network), [network]);
  if (!network?.initialized) return null;

  return (
    <div className="mt-3 mx-2">
      <LabDisclosure question="What's going on inside the network?" badge={warning}>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 sm:gap-4">
          <WeightHistogram network={network} />
          <NeuronHealth network={network} />
        </div>
      </LabDisclosure>
    </div>
  );
}
