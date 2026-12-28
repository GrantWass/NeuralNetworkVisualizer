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

  if (predicted === null || !drawnDigitPixels || !importance) return null;
  const peak = peakMagnitude(importance);
  if (peak < 1e-6) return null;

  return (
    <div id="saliency-map" className="mt-3 pt-3 border-t border-gray-100">
      <p className="text-xs font-semibold text-gray-700">Which strokes mattered?</p>
      <p className="mt-0.5 text-xs text-gray-500 leading-snug">
        Each spot is erased in turn to see how the network&rsquo;s confidence in {predicted} changes.
      </p>
      <svg
        viewBox="0 0 28 28"
        className="mx-auto mt-2 w-full max-w-[180px] h-auto rounded-lg border border-gray-200 bg-white"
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
      <div className="mt-2 flex flex-wrap justify-center gap-x-3 gap-y-1 text-[11px] text-gray-600">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-[3px] bg-indigo-600" />
          helped it say {predicted}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 w-3 rounded-[3px] bg-orange-600" />
          made it less sure
        </span>
      </div>
    </div>
  );
}
