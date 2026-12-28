"use client";

import { useMemo } from "react";
import useStore from "@/components/network/lib/store";
import { computeInkImportance, peakMagnitude } from "@/lib/saliency";

const HELPED = [79, 70, 229];
const HURT = [234, 88, 12];
const FAINT_INK = 225;

export function SaliencyMap() {
  const { network, drawnDigitPixels, drawnDigitPrediction } = useStore();
  const predicted = drawnDigitPrediction?.predictedClass ?? null;
  const importance = useMemo(
    () => (predicted === null ? null : computeInkImportance(network, drawnDigitPixels, predicted)),
    [network, drawnDigitPixels, predicted],
  );

  const peak = importance ? peakMagnitude(importance) : 0;
  if (!importance || peak < 1e-6) {
    return <p className="text-xs text-gray-500">No single stroke changed this answer.</p>;
  }

  return (
    <div id="saliency-map" className="flex items-center gap-3">
      <svg
        viewBox="0 0 28 28"
        className="h-auto w-32 shrink-0 rounded-lg border border-gray-200 bg-white"
        shapeRendering="crispEdges"
        role="img"
        aria-label={`Your drawing, colored by effect on the prediction. Blue strokes helped the network choose ${predicted}; orange strokes made it less sure.`}
      >
        {importance.map((v, i) => {
          if (v === 0) return null;
          const t = Math.sqrt(Math.abs(v) / peak);
          const color = (v > 0 ? HELPED : HURT).map((c) => Math.round(FAINT_INK + (c - FAINT_INK) * t));
          return (
            <rect key={i} x={i % 28} y={Math.floor(i / 28)} width={1.02} height={1.02} fill={`rgb(${color.join(",")})`} />
          );
        })}
      </svg>
      <div className="min-w-0 space-y-2 text-xs leading-snug text-gray-600">
        <p>We erased each spot in turn to see if the network got more or less sure about {predicted}.</p>
        <p className="flex items-center gap-1.5">
          <span className="h-3 w-3 shrink-0 rounded-[3px] bg-indigo-600" />
          pointed to {predicted}
        </p>
        <p className="flex items-center gap-1.5">
          <span className="h-3 w-3 shrink-0 rounded-[3px] bg-orange-600" />
          pointed away from {predicted}
        </p>
      </div>
    </div>
  );
}
