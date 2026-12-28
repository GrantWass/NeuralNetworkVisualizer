"use client";

import { useMemo, useState } from "react";
import {
  cosineSimilarity,
  positionalEncoding,
  positionalMatrix,
} from "@/lib/transformerLabs";

const D_MODEL = 64;
const POSITIONS = 32;
const CELL = 9;
const LEFT = 38;
const TOP = 20;
const RIGHT = 30;
const GRID_W = D_MODEL * CELL;
const GRID_H = POSITIONS * CELL;
const W = LEFT + GRID_W + RIGHT;
const H = TOP + GRID_H + 22;

const COLOR_A = "#4f46e5";
const COLOR_B = "#d97706";

function cellColor(v: number): string {
  const t = Math.min(1, Math.abs(v));
  const target = v >= 0 ? [79, 70, 229] : [217, 119, 6];
  const r = Math.round(255 + (target[0] - 255) * t);
  const g = Math.round(255 + (target[1] - 255) * t);
  const b = Math.round(255 + (target[2] - 255) * t);
  return `rgb(${r},${g},${b})`;
}

export function PositionalEncodingExplorer() {
  const [posA, setPosA] = useState(2);
  const [posB, setPosB] = useState(6);

  const matrix = useMemo(() => positionalMatrix(POSITIONS, D_MODEL), []);
  const [similarity, gapSims] = useMemo(() => {
    const a = Array.from({ length: D_MODEL }, (_, d) => positionalEncoding(posA, d, D_MODEL));
    const b = Array.from({ length: D_MODEL }, (_, d) => positionalEncoding(posB, d, D_MODEL));
    const sims = Array.from({ length: 15 }, (_, i) => {
      const gap = i + 1;
      const x = Array.from({ length: D_MODEL }, (_, d) => positionalEncoding(0, d, D_MODEL));
      const y = Array.from({ length: D_MODEL }, (_, d) => positionalEncoding(gap, d, D_MODEL));
      // Rounded: server and browser Math.sin can differ in the last digit, which breaks hydration.
      return Math.round(cosineSimilarity(x, y) * 1e4) / 1e4;
    });
    return [cosineSimilarity(a, b), sims] as const;
  }, [posA, posB]);

  const gap = Math.abs(posA - posB);
  // Mini chart of similarity vs. gap
  const chartW = 250;
  const chartH = 56;
  const simMax = Math.max(...gapSims, 0.01);
  const simMin = Math.min(...gapSims, 0);
  const simSpan = Math.max(simMax - simMin, 1e-6);
  const zeroY = 6 + (simMax / simSpan) * chartH;
  const barW = chartW / gapSims.length;

  return (
    <div id="positional-encoding-lab" className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden scroll-mt-20">
      <p className="p-4 sm:p-5 pb-0 sm:pb-0 text-sm text-gray-600 leading-relaxed max-w-3xl">
        Attention alone can&rsquo;t tell which word came first. The original transformer fixes this by adding a
        unique pattern of sine and cosine values to each position. Each row below is one position&rsquo;s pattern:
        indigo is positive, amber is negative. GPT-2, shown above, learns its patterns during training instead.
      </p>

      <div className="p-4 sm:p-5 grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_290px] gap-5 items-start">
        {/* Heatmap */}
        <div className="min-w-0">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto rounded-lg border border-gray-200 bg-white"
            role="img"
            aria-label={`Positional encoding heatmap for ${POSITIONS} positions and ${D_MODEL} dimensions. Position A is ${posA}, position B is ${posB}. Cosine similarity ${similarity.toFixed(3)}.`}
            style={{ fontFamily: "var(--font-geist-mono, monospace)" }}
          >
            {/* column labels: even columns are sin, odd are cos */}
            <text x={LEFT} y={12} fontSize={9.5} fill="#6b7280">dim 0</text>
            <text x={LEFT + GRID_W / 2} y={12} fontSize={9.5} fill="#6b7280" textAnchor="middle">32</text>
            <text x={LEFT + GRID_W} y={12} fontSize={9.5} fill="#6b7280" textAnchor="end">63</text>

            {matrix.map((row, pos) => (
              <g key={pos}>
                <text
                  x={LEFT - 6}
                  y={TOP + pos * CELL + CELL - 1.5}
                  fontSize={8.5}
                  textAnchor="end"
                  fill={pos === posA ? COLOR_A : pos === posB ? COLOR_B : pos % 4 === 0 ? "#4b5563" : "#9ca3af"}
                  fontWeight={pos === posA || pos === posB || pos % 4 === 0 ? 700 : 400}
                >
                  {pos}
                </text>
                {row.map((v, dim) => (
                  <rect
                    key={dim}
                    x={LEFT + dim * CELL}
                    y={TOP + pos * CELL}
                    width={CELL + 0.02}
                    height={CELL + 0.02}
                    fill={cellColor(v)}
                  />
                ))}
              </g>
            ))}

            {/* Highlight borders + A / B markers */}
            {[
              { pos: posA, color: COLOR_A, label: "A" },
              { pos: posB, color: COLOR_B, label: "B" },
            ].map(({ pos, color, label }) => (
              <g key={label}>
                <rect
                  x={LEFT - 1.5}
                  y={TOP + pos * CELL - 1.5}
                  width={GRID_W + 3}
                  height={CELL + 3}
                  fill="none"
                  stroke={color}
                  strokeWidth={2.4}
                />
                <rect
                  x={LEFT + GRID_W + 8}
                  y={TOP + pos * CELL - 1}
                  width={17}
                  height={CELL + 2}
                  rx={4}
                  fill={color}
                />
                <text
                  x={LEFT + GRID_W + 16.5}
                  y={TOP + pos * CELL + CELL - 1.5}
                  fontSize={8.5}
                  fontWeight={700}
                  textAnchor="middle"
                  fill="#ffffff"
                >
                  {label}
                </text>
              </g>
            ))}

            {/* x-axis caption */}
            <text x={LEFT + 2} y={H - 5} fontSize={9} fill="#6b7280">even dims: sin</text>
            <text x={LEFT + GRID_W - 2} y={H - 5} fontSize={9} fill="#6b7280" textAnchor="end">odd dims: cos</text>
          </svg>

        </div>

        {/* Controls */}
        <div className="space-y-4">
          <div className="rounded-xl border border-gray-200 bg-gray-50 p-4 space-y-4">
            <div>
              <div className="flex items-center justify-between text-sm">
                <label htmlFor="pe-pos-a" className="font-semibold" style={{ color: COLOR_A }}>
                  Position A
                </label>
                <span className="font-mono font-bold tabular-nums" style={{ color: COLOR_A }}>{posA}</span>
              </div>
              <input
                id="pe-pos-a"
                type="range"
                min={0}
                max={POSITIONS - 1}
                step={1}
                value={posA}
                onChange={(e) => setPosA(parseInt(e.target.value, 10))}
                className="mt-1.5 w-full cursor-pointer"
                style={{ accentColor: COLOR_A }}
              />
            </div>
            <div>
              <div className="flex items-center justify-between text-sm">
                <label htmlFor="pe-pos-b" className="font-semibold" style={{ color: COLOR_B }}>
                  Position B
                </label>
                <span className="font-mono font-bold tabular-nums" style={{ color: COLOR_B }}>{posB}</span>
              </div>
              <input
                id="pe-pos-b"
                type="range"
                min={0}
                max={POSITIONS - 1}
                step={1}
                value={posB}
                onChange={(e) => setPosB(parseInt(e.target.value, 10))}
                className="mt-1.5 w-full cursor-pointer"
                style={{ accentColor: COLOR_B }}
              />
            </div>
          </div>

          <div className="rounded-xl border border-gray-200 bg-white p-4">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-gray-500">How alike are A and B?</p>
            <div className="mt-1 flex items-baseline gap-2">
              <span className="text-3xl font-bold tabular-nums text-gray-900">{similarity.toFixed(3)}</span>
              <span className="text-xs text-gray-500">gap of {gap}</span>
            </div>
            <p className="mt-2 text-xs text-gray-600 leading-relaxed">
              1 means identical patterns. Move both sliders by the same amount: the score doesn&rsquo;t change,
              because only the gap matters.
            </p>
          </div>

          <div className="rounded-xl border border-gray-200 bg-white p-4">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-gray-500 mb-2">
              Similarity by gap
            </p>
            <svg viewBox={`0 0 ${chartW} ${chartH + 40}`} className="w-full h-auto" role="img" aria-label={`Cosine similarity between positions by gap. Gap ${gap}: ${similarity.toFixed(3)}.`}>
              <line x1={0} x2={chartW} y1={zeroY} y2={zeroY} stroke="#d1d5db" strokeDasharray="3 3" />
              {gapSims.map((s, i) => {
                const g = i + 1;
                const y = 6 + ((simMax - s) / simSpan) * chartH;
                const top = Math.min(y, zeroY);
                const h = Math.max(Math.abs(zeroY - y), 1.5);
                return (
                  <g key={g}>
                    <rect
                      x={i * barW + 1.5}
                      y={top}
                      width={barW - 3}
                      height={h}
                      rx={2}
                      fill={g === gap ? COLOR_B : "#a5b4fc"}
                    />
                    {g === gap && (
                      <text x={i * barW + barW / 2} y={y - 4} fontSize={9.5} fontWeight={700} textAnchor="middle" fill="#b45309">
                        {s.toFixed(2)}
                      </text>
                    )}
                  </g>
                );
              })}
              {[1, 5, 10, 15].map((g) => (
                <text key={g} x={(g - 0.5) * barW} y={chartH + 21} fontSize={9} textAnchor="middle" fill="#6b7280">
                  {g}
                </text>
              ))}
              <text x={chartW} y={chartH + 35} fontSize={9} textAnchor="end" fill="#6b7280">gap between positions →</text>
            </svg>
            <p className="mt-1 text-xs text-gray-600 leading-snug">
              Neighbors look most alike. Similarity drops over the first few positions, then levels off.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
