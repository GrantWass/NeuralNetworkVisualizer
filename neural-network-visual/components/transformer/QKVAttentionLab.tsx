"use client";

import { useMemo, useRef, useState } from "react";
import { dot, softmax } from "@/lib/transformerLabs";

const TOKENS = ["cat", "sat", "on", "the", "mat"];
const COLORS = ["#4f46e5", "#d97706", "#059669", "#e11d48", "#0284c7"];
const QUERY_COLOR = "#111827";
// Made-up 2-D queries, one per token, each pointing at a different part of the plane.
const QUERIES: [number, number][] = [
  [-0.6, 1.4],
  [1.2, 0.8],
  [-1.3, -0.8],
  [-0.9, -1.0],
  [0.7, -1.3],
];
const D_SCALE = Math.SQRT2;

const INITIAL_KEYS: { x: number; y: number }[] = [
  { x: 2.2, y: 1.5 },
  { x: 1.6, y: 0.2 },
  { x: 0.5, y: -1.5 },
  { x: -0.8, y: 1.4 },
  { x: -1.2, y: -0.6 },
];

const VW = 380;
const VH = 300;
const CX = VW / 2;
const CY = VH / 2 + 4;
const SCALE = 44;
const LIMIT = 3;

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const toPx = (v: number) => CX + v * SCALE;
const toPy = (v: number) => CY - v * SCALE;

export function QKVAttentionLab() {
  const [queryIdx, setQueryIdx] = useState(1);
  const [keys, setKeys] = useState(INITIAL_KEYS);
  const [temperature, setTemperature] = useState(1);
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [selectedKey, setSelectedKey] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const query = QUERIES[queryIdx];
  const { scores, weights } = useMemo(() => {
    const raw = keys.map((k) => dot(query, [k.x, k.y]) / D_SCALE);
    return { scores: raw, weights: softmax(raw, temperature) };
  }, [keys, query, temperature]);

  const topIdx = weights.reduce((best, w, i) => (w > weights[best] ? i : best), 0);

  const moveKey = (idx: number, worldX: number, worldY: number) => {
    setKeys((prev) =>
      prev.map((k, i) =>
        i === idx ? { x: clamp(worldX, -LIMIT, LIMIT), y: clamp(worldY, -LIMIT, LIMIT) } : k,
      ),
    );
  };

  const onPointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (dragIdx === null || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const sx = ((e.clientX - rect.left) / rect.width) * VW;
    const sy = ((e.clientY - rect.top) / rect.height) * VH;
    moveKey(dragIdx, (sx - CX) / SCALE, (CY - sy) / SCALE);
  };

  const onKeyDown = (e: React.KeyboardEvent, idx: number) => {
    const step = e.shiftKey ? 0.5 : 0.15;
    const k = keys[idx];
    let next: { x: number; y: number } | null = null;
    if (e.key === "ArrowLeft") next = { x: k.x - step, y: k.y };
    else if (e.key === "ArrowRight") next = { x: k.x + step, y: k.y };
    else if (e.key === "ArrowUp") next = { x: k.x, y: k.y + step };
    else if (e.key === "ArrowDown") next = { x: k.x, y: k.y - step };
    if (next) {
      e.preventDefault();
      moveKey(idx, next.x, next.y);
    }
  };

  const qx = toPx(query[0]);
  const qy = toPy(query[1]);

  return (
    <div id="qkv-lab" className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden scroll-mt-20">
      <p className="p-4 sm:p-5 pb-0 sm:pb-0 text-sm text-gray-600 leading-relaxed max-w-3xl">
        The arrow is one token&rsquo;s query; the dots are every token&rsquo;s key. The more a key points the same way
        as the query, the more attention it gets. Drag the dots and watch the weights change. (Real models use
        dozens of dimensions; these 2-D vectors are made up.)
      </p>

      <div className="p-4 sm:p-5 grid grid-cols-1 md:grid-cols-2 gap-5 items-start">
        {/* Draggable vector plane */}
        <div className="min-w-0">
          <svg
            ref={svgRef}
            viewBox={`0 0 ${VW} ${VH}`}
            className="w-full h-auto rounded-lg border border-gray-200 bg-gray-50 touch-none select-none"
            role="group"
            aria-label={`Vector plane. The arrow is the query for "${TOKENS[queryIdx]}". Each dot is a key you can drag or move with the arrow keys.`}
            onPointerMove={onPointerMove}
            onPointerUp={() => setDragIdx(null)}
            onPointerCancel={() => setDragIdx(null)}
            style={{ fontFamily: "var(--font-geist-mono, monospace)" }}
          >
            <defs>
              <marker id="qkv-arrow" markerUnits="userSpaceOnUse" markerWidth="16" markerHeight="16" refX="12" refY="8" orient="auto">
                <path d="M0,0 L16,8 L0,16 Z" fill={QUERY_COLOR} />
              </marker>
            </defs>

            {/* grid */}
            {[-3, -2, -1, 0, 1, 2, 3].map((v) => (
              <g key={v}>
                <line x1={toPx(v)} x2={toPx(v)} y1={toPy(3)} y2={toPy(-3)} stroke={v === 0 ? "#cbd5e1" : "#e5e7eb"} />
                <line x1={toPx(-3)} x2={toPx(3)} y1={toPy(v)} y2={toPy(v)} stroke={v === 0 ? "#cbd5e1" : "#e5e7eb"} />
              </g>
            ))}

            {/* Query vector */}
            <line x1={CX} y1={CY} x2={qx} y2={qy} stroke={QUERY_COLOR} strokeWidth={3} strokeLinecap="round" markerEnd="url(#qkv-arrow)" />
            <circle cx={CX} cy={CY} r={3.5} fill={QUERY_COLOR} />

            {/* Keys */}
            {keys.map((k, i) => {
              const px = toPx(k.x);
              const py = toPy(k.y);
              const active = i === selectedKey;
              const isTop = i === topIdx;
              return (
                <g
                  key={TOKENS[i]}
                  tabIndex={0}
                  role="button"
                  aria-label={`Key for "${TOKENS[i]}", ${(weights[i] * 100).toFixed(0)}% of attention. Arrow keys move it.`}
                  className="focus:outline-none"
                  onFocus={() => setSelectedKey(i)}
                  onBlur={() => setSelectedKey(null)}
                  onKeyDown={(e) => onKeyDown(e, i)}
                  style={{ cursor: dragIdx === i ? "grabbing" : "grab" }}
                  onPointerDown={(e) => {
                    e.preventDefault();
                    e.currentTarget.focus();
                    svgRef.current?.setPointerCapture(e.pointerId);
                    setDragIdx(i);
                    setSelectedKey(i);
                  }}
                >
                  {isTop && (
                    <circle cx={px} cy={py} r={15} fill="none" stroke={COLORS[i]} strokeOpacity={0.45} strokeWidth={2} strokeDasharray="3 3" />
                  )}
                  {active && <circle cx={px} cy={py} r={12} fill="none" stroke="#111827" strokeWidth={1.5} />}
                  <circle cx={px} cy={py} r={7.5} fill={COLORS[i]} stroke="#ffffff" strokeWidth={2} />
                  <text
                    x={px}
                    y={py + 23}
                    fontSize={11.5}
                    fontWeight={700}
                    textAnchor="middle"
                    fill={COLORS[i]}
                    style={{ paintOrder: "stroke", stroke: "#f9fafb", strokeWidth: 4, strokeLinejoin: "round" }}
                  >
                    {TOKENS[i]}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-gray-500">
            <span>Drag a dot, or tab to it and use the arrow keys.</span>
            <button
              type="button"
              onClick={() => setKeys(INITIAL_KEYS)}
              className="underline underline-offset-2 hover:text-gray-800"
            >
              Reset keys
            </button>
          </div>
        </div>

        {/* Controls + weights */}
        <div className="space-y-4">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-wide text-gray-500 mb-1.5">
              Query token
            </p>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Query token">
              {TOKENS.map((t, i) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => setQueryIdx(i)}
                  aria-pressed={queryIdx === i}
                  className={`rounded-full border px-2.5 py-1 text-xs font-mono font-semibold transition-colors ${
                    queryIdx === i
                      ? "border-indigo-600 bg-indigo-600 text-white"
                      : "border-gray-300 bg-white text-gray-700 hover:border-indigo-400"
                  }`}
                >
                  {t}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <p className="text-[11px] font-semibold uppercase tracking-wide text-gray-500">
                Attention weights
              </p>
              <span className="text-[10px] font-mono text-gray-500">score = q·k / √2, then softmax</span>
            </div>
            <div className="space-y-1.5">
              {TOKENS.map((t, i) => {
                const w = weights[i];
                return (
                  <div key={t} className="flex items-center gap-2">
                    <span
                      className="w-8 shrink-0 text-right font-mono text-xs font-semibold"
                      style={{ color: COLORS[i] }}
                    >
                      {t}
                    </span>
                    <span className="w-11 shrink-0 text-right font-mono text-[10px] text-gray-500 tabular-nums" title="dot-product score">
                      {scores[i] >= 0 ? "+" : "−"}{Math.abs(scores[i]).toFixed(2)}
                    </span>
                    <div className="flex-1 h-4 rounded-md bg-gray-100 overflow-hidden">
                      <div
                        className="h-full rounded-md transition-[width] duration-150"
                        style={{ width: `${(w * 100).toFixed(1)}%`, background: COLORS[i], opacity: i === topIdx ? 1 : 0.62 }}
                      />
                    </div>
                    <span className="w-9 shrink-0 text-right font-mono text-xs font-bold text-gray-900 tabular-nums">
                      {(w * 100).toFixed(0)}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="rounded-xl border border-gray-200 bg-gray-50 p-3.5">
            <div className="flex items-center justify-between text-sm">
              <label htmlFor="qkv-temp" className="font-semibold text-gray-800">
                Temperature
              </label>
              <span className="font-mono font-bold text-indigo-700 tabular-nums">{temperature.toFixed(2)}</span>
            </div>
            <input
              id="qkv-temp"
              type="range"
              min={0.25}
              max={3}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(parseFloat(e.target.value))}
              className="mt-2 w-full accent-indigo-600 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-gray-500 mt-0.5">
              <span>winner takes most</span>
              <span>more even</span>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}
