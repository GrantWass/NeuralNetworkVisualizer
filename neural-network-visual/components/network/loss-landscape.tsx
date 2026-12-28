"use client";

import { useMemo, useState } from "react";
import type { NetworkState } from "@/components/network/static/types";
import {
  computeLossSlice,
  localLoss,
  type ConnectionRef,
} from "@/components/network/lib/lossLandscape";

function fmtLoss(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0.0000";
  if (v < 0.001) return v.toExponential(2);
  return v.toFixed(4);
}

function fmtWeight(v: number): string {
  return v.toFixed(3);
}

export function LossSlicePanel({
  connection,
  network,
  originalData,
  dataset,
  yMean,
  yStd,
  canApply,
  onApply,
}: {
  connection: ConnectionRef;
  network: NetworkState | null;
  originalData: number[][];
  dataset: string;
  yMean: number | null;
  yStd: number | null;
  canApply: boolean;
  onApply: (value: number) => Promise<void> | void;
}) {
  const slice = useMemo(
    () => computeLossSlice(network, originalData, dataset, yMean, yStd, connection),
    [network, originalData, dataset, yMean, yStd, connection],
  );
  const [preview, setPreview] = useState(connection.weight);
  const [applying, setApplying] = useState(false);

  if (!slice) return null;

  const W = 312;
  const H = 96;
  const pad = { l: 6, r: 6, t: 12, b: 16 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const losses = slice.points.map((p) => p.loss);
  const lo = Math.min(...losses);
  const hi = Math.max(...losses);
  const span = Math.max(hi - lo, 1e-6);
  const xOf = (w: number) => pad.l + ((w - slice.minW) / (slice.maxW - slice.minW)) * plotW;
  const yOf = (loss: number) => pad.t + (1 - (loss - lo) / span) * plotH;
  const path = slice.points
    .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.w).toFixed(2)},${yOf(p.loss).toFixed(2)}`)
    .join(" ");
  const area = `${path} L${xOf(slice.maxW).toFixed(2)},${(pad.t + plotH).toFixed(2)} L${xOf(slice.minW).toFixed(2)},${(pad.t + plotH).toFixed(2)} Z`;

  const previewLoss =
    localLoss(network, originalData, dataset, yMean, yStd, {
      layerIndex: connection.layerIndex,
      fromIndex: connection.fromIndex,
      toIndex: connection.toIndex,
      value: preview,
    }) ?? slice.currentLoss;
  const changed = Math.abs(preview - connection.weight) > 1e-6;
  const px = xOf(preview);
  const py = yOf(previewLoss);
  const lowX = xOf(slice.lowest.w);
  const lowY = yOf(slice.lowest.loss);
  const improvePct = slice.currentLoss > 0 ? ((slice.currentLoss - previewLoss) / slice.currentLoss) * 100 : 0;

  const apply = async () => {
    if (!canApply || !changed || applying) return;
    setApplying(true);
    try {
      await onApply(preview);
    } finally {
      setApplying(false);
    }
  };

  return (
    <div id="loss-slice" className="mt-3 pt-3 border-t border-gray-100">
      <div className="flex items-center justify-between gap-2 mb-1">
        <p className="text-[11px] font-semibold text-gray-500 uppercase tracking-wide">What if this weight changed?</p>
        <span className="text-[11px] font-mono text-gray-500 tabular-nums">loss {fmtLoss(previewLoss)}</span>
      </div>
      <p className="text-xs text-gray-600 leading-snug mb-2">
        Loss as this one weight moves and the rest stay put. The green dot is the lowest point shown.
      </p>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto rounded-lg bg-gray-50 border border-gray-100"
        role="img"
        aria-label={`Loss versus weight from ${fmtWeight(slice.minW)} to ${fmtWeight(slice.maxW)}. At weight ${fmtWeight(preview)} the loss is ${fmtLoss(previewLoss)}. Lowest loss ${fmtLoss(slice.lowest.loss)} at weight ${fmtWeight(slice.lowest.w)}.`}
        style={{ fontFamily: "var(--font-geist-mono, monospace)" }}
      >
        <defs>
          <linearGradient id="loss-slice-fill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#6366f1" stopOpacity={0.28} />
            <stop offset="100%" stopColor="#6366f1" stopOpacity={0.02} />
          </linearGradient>
        </defs>
        {/* baseline */}
        <line x1={pad.l} x2={W - pad.r} y1={pad.t + plotH} y2={pad.t + plotH} stroke="#e5e7eb" />
        <path d={area} fill="url(#loss-slice-fill)" />
        <path d={path} fill="none" stroke="#4f46e5" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
        {/* lowest point */}
        <circle cx={lowX} cy={lowY} r={3.2} fill="#10b981" stroke="#ffffff" strokeWidth={1.2} />
        {/* preview marker */}
        <line x1={px} x2={px} y1={pad.t} y2={pad.t + plotH} stroke="#111827" strokeOpacity={0.25} strokeDasharray="2 2" />
        <circle cx={px} cy={py} r={4.5} fill="#4f46e5" stroke="#ffffff" strokeWidth={1.8} />
        <text x={pad.l} y={H - 3} fontSize={9.5} fill="#6b7280">
          {fmtWeight(slice.minW)}
        </text>
        <text x={W - pad.r} y={H - 3} fontSize={9.5} fill="#6b7280" textAnchor="end">
          {fmtWeight(slice.maxW)}
        </text>
        <text x={pad.l} y={10} fontSize={9.5} fill="#6b7280">
          loss ↑
        </text>
      </svg>

      <div className="mt-2.5">
        <div className="flex items-center justify-between text-xs mb-1">
          <span className="text-gray-600">Test weight</span>
          <span className="font-mono font-semibold text-gray-900 tabular-nums">{preview.toFixed(4)}</span>
        </div>
        <input
          type="range"
          aria-label="Test weight value"
          min={slice.minW}
          max={slice.maxW}
          step={(slice.maxW - slice.minW) / 60}
          value={preview}
          onChange={(e) => setPreview(parseFloat(e.target.value))}
          aria-valuetext={`${preview.toFixed(3)}, loss ${fmtLoss(previewLoss)}`}
          className="w-full accent-indigo-600 cursor-pointer"
        />
        {changed ? (
          <div className="flex flex-wrap items-center gap-2 mt-1.5">
            <button
              type="button"
              onClick={apply}
              disabled={!canApply || applying}
              className="text-xs font-semibold bg-indigo-600 hover:bg-indigo-700 disabled:opacity-40 disabled:cursor-not-allowed text-white rounded-md px-2.5 py-1.5 transition-colors"
            >
              {applying ? "Applying…" : "Apply this weight"}
            </button>
            {!applying && (
              <button
                type="button"
                onClick={() => setPreview(connection.weight)}
                className="text-xs text-gray-500 hover:text-gray-800 underline underline-offset-2"
              >
                Reset
              </button>
            )}
            {canApply && Math.abs(improvePct) > 0.05 && (
              <span className={`text-[11px] font-semibold tabular-nums ${improvePct > 0 ? "text-emerald-700" : "text-red-600"}`}>
                {improvePct > 0 ? "▼" : "▲"} {Math.abs(improvePct).toFixed(1)}% loss
              </span>
            )}
          </div>
        ) : null}
        <p className="text-[11px] text-gray-500 mt-1.5 leading-snug">
          {canApply
            ? changed
              ? "Applying changes the live model and takes this run off the leaderboard."
              : `Drag to try a value. Estimated from ${slice.sampleCount} training samples.`
            : "Initialize the model to apply a new weight."}
        </p>
      </div>
    </div>
  );
}
