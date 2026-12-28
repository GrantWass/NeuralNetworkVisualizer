"use client";

import { useMemo, useState } from "react";
import {
  ACTIVATIONS,
  type ActivationKey,
  getActivation,
  slopeAt,
  slopeNote,
  type ActivationDef,
} from "@/lib/activation";

const X_MIN = -6;
const X_MAX = 6;
const PRESETS = [
  { label: "Negative", x: -4 },
  { label: "Zero", x: 0 },
  { label: "Positive", x: 4 },
];

const SIDES = {
  A: {
    stroke: "#4f46e5",
    soft: "#eef2ff",
    border: "#c7d2fe",
    text: "text-indigo-700",
    badge: "bg-indigo-600 text-white",
  },
  B: {
    stroke: "#d97706",
    soft: "#fffbeb",
    border: "#fde68a",
    text: "text-amber-700",
    badge: "bg-amber-600 text-white",
  },
} as const;

type Side = keyof typeof SIDES;

const CHART_W = 360;
const CHART_H = 210;
const PAD = { l: 42, r: 14, t: 14, b: 26 };

/** Y range that fits both the function and its slope over [-6, 6]. */
function computeDomain(def: ActivationDef): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  const steps = 241;
  for (let i = 0; i < steps; i++) {
    const x = X_MIN + ((X_MAX - X_MIN) * i) / (steps - 1);
    const y = def.fn(x);
    const d = slopeAt(def, x);
    lo = Math.min(lo, y, d);
    hi = Math.max(hi, y, d);
  }
  const span = Math.max(hi - lo, 0.5);
  return [lo - span * 0.1, hi + span * 0.1];
}

function ActivationChart({
  side,
  activationKey,
  x,
  onSelect,
}: {
  side: Side;
  activationKey: ActivationKey;
  x: number;
  onSelect: (key: ActivationKey) => void;
}) {
  const def = getActivation(activationKey);
  const colors = SIDES[side];

  const [domain, fnPath, slopePath, sx, sy] = useMemo(() => {
    const fn = def.fn;
    const [lo, hi] = computeDomain(def);
    const plotW = CHART_W - PAD.l - PAD.r;
    const plotH = CHART_H - PAD.t - PAD.b;
    const toX = (v: number) => PAD.l + ((v - X_MIN) / (X_MAX - X_MIN)) * plotW;
    const toY = (v: number) => PAD.t + (1 - (v - lo) / (hi - lo)) * plotH;
    const steps = 168;
    let fnD = "";
    let slopeD = "";
    for (let i = 0; i <= steps; i++) {
      const xx = X_MIN + ((X_MAX - X_MIN) * i) / steps;
      fnD += `${i === 0 ? "M" : "L"}${toX(xx).toFixed(2)},${toY(fn(xx)).toFixed(2)} `;
      slopeD += `${i === 0 ? "M" : "L"}${toX(xx).toFixed(2)},${toY(slopeAt(def, xx)).toFixed(2)} `;
    }
    return [[lo, hi] as [number, number], fnD, slopeD, toX, toY] as const;
  }, [def]);

  const y = def.fn(x);
  const slope = slopeAt(def, x);
  const xPx = sx(x);
  const yPx = sy(y);
  const tangentSpan = 1.1;
  const tx1 = x - tangentSpan;
  const tx2 = x + tangentSpan;
  const ty1 = Math.max(domain[0], Math.min(domain[1], y - slope * tangentSpan));
  const ty2 = Math.max(domain[0], Math.min(domain[1], y + slope * tangentSpan));

  return (
    <div
      className="rounded-xl border p-3 sm:p-4"
      style={{ borderColor: colors.border, background: `linear-gradient(180deg, ${colors.soft} 0%, #ffffff 45%)` }}
    >
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="flex items-center gap-2 min-w-0">
          <span className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold ${colors.badge}`}>
            {side}
          </span>
          <select
            aria-label={`Activation function ${side}`}
            value={activationKey}
            onChange={(e) => onSelect(e.target.value as ActivationKey)}
            className={`max-w-full cursor-pointer rounded-md border bg-white px-2 py-1 text-sm font-semibold ${colors.text}`}
            style={{ borderColor: colors.border }}
          >
            {ACTIVATIONS.map((a) => (
              <option key={a.key} value={a.key}>
                {a.name}
              </option>
            ))}
          </select>
        </div>
        <div className="text-right shrink-0">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-gray-500">output</p>
          <p className="font-mono text-sm font-bold tabular-nums" style={{ color: colors.stroke }}>
            {y.toFixed(3)}
          </p>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${CHART_W} ${CHART_H}`}
        className="w-full h-auto"
        role="img"
        aria-label={`${def.name}: output ${y.toFixed(3)} and slope ${slope.toFixed(3)} at input ${x.toFixed(2)}`}
        style={{ fontFamily: "var(--font-geist-mono, monospace)" }}
      >
        <defs>
          <clipPath id={`activation-clip-${side}`}>
            <rect x={PAD.l} y={PAD.t} width={CHART_W - PAD.l - PAD.r} height={CHART_H - PAD.t - PAD.b} rx={8} />
          </clipPath>
        </defs>
        <rect
          x={PAD.l}
          y={PAD.t}
          width={CHART_W - PAD.l - PAD.r}
          height={CHART_H - PAD.t - PAD.b}
          rx={8}
          fill="#ffffff"
          stroke="#e5e7eb"
        />
        {/* Zero axes when they fall inside the visible range */}
        {domain[0] < 0 && domain[1] > 0 && (
          <line x1={PAD.l} x2={CHART_W - PAD.r} y1={sy(0)} y2={sy(0)} stroke="#d1d5db" strokeDasharray="3 3" />
        )}
        <line x1={sx(0)} x2={sx(0)} y1={PAD.t} y2={CHART_H - PAD.b} stroke="#d1d5db" strokeDasharray="3 3" />
        {[-6, -3, 0, 3, 6].map((t) => (
          <text key={t} x={sx(t)} y={CHART_H - 9} textAnchor="middle" fontSize={10} fill="#6b7280">
            {t}
          </text>
        ))}
        <text x={PAD.l - 6} y={PAD.t + 9} textAnchor="end" fontSize={10} fill="#6b7280">
          {domain[1].toFixed(1)}
        </text>
        <text x={PAD.l - 6} y={CHART_H - PAD.b} textAnchor="end" fontSize={10} fill="#6b7280">
          {domain[0].toFixed(1)}
        </text>

        <g clipPath={`url(#activation-clip-${side})`}>
          {/* derivative (slope) */}
          <path d={slopePath} fill="none" stroke={colors.stroke} strokeOpacity={0.38} strokeWidth={1.6} strokeDasharray="5 4" />
          {/* function output */}
          <path d={fnPath} fill="none" stroke={colors.stroke} strokeWidth={2.75} strokeLinecap="round" strokeLinejoin="round" />
          {/* current input crosshair + tangent */}
          <line x1={xPx} x2={xPx} y1={PAD.t} y2={CHART_H - PAD.b} stroke={colors.stroke} strokeOpacity={0.35} strokeWidth={1} />
          <line x1={sx(tx1)} y1={sy(ty1)} x2={sx(tx2)} y2={sy(ty2)} stroke="#111827" strokeWidth={1.5} strokeDasharray="2 3" />
          <circle cx={xPx} cy={yPx} r={6.5} fill={colors.stroke} fillOpacity={0.18} />
          <circle cx={xPx} cy={yPx} r={4} fill="#ffffff" stroke={colors.stroke} strokeWidth={2.5} />
        </g>
      </svg>

      <div className="mt-2 flex items-center justify-between gap-2 text-xs">
        <span className="font-mono text-gray-700">{def.formula}</span>
        <span className="font-mono font-semibold tabular-nums shrink-0" style={{ color: colors.stroke }}>
          slope {slope.toFixed(3)}
        </span>
      </div>
      <p className="mt-1 text-xs leading-snug text-gray-600">{slopeNote(def, x)}</p>
    </div>
  );
}

export function ActivationLab() {
  const [a, setA] = useState<ActivationKey>("relu");
  const [b, setB] = useState<ActivationKey>("sigmoid");
  const [x, setX] = useState(-4);

  return (
    <div id="activation-lab" className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden scroll-mt-20">
      <div className="p-4 sm:p-5">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <ActivationChart side="A" activationKey={a} x={x} onSelect={setA} />
          <ActivationChart side="B" activationKey={b} x={x} onSelect={setB} />
        </div>

        <div className="mt-3 flex flex-wrap justify-center gap-4 text-xs text-gray-600">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-5 rounded bg-gray-800" /> output
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-5 border-t-2 border-dashed border-gray-400" /> slope
          </span>
        </div>

        <div className="mt-3 rounded-xl bg-gray-50 border border-gray-200 p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label htmlFor="activation-lab-x" className="text-sm font-semibold text-gray-800">
              Input value <span className="font-mono text-indigo-700 tabular-nums">x = {x.toFixed(2)}</span>
            </label>
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => setX(p.x)}
                  aria-pressed={Math.abs(x - p.x) < 0.05}
                  className={`rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
                    Math.abs(x - p.x) < 0.05
                      ? "border-indigo-600 bg-indigo-600 text-white"
                      : "border-gray-300 bg-white text-gray-700 hover:border-indigo-400 hover:text-indigo-700"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>
          <input
            id="activation-lab-x"
            type="range"
            min={X_MIN}
            max={X_MAX}
            step={0.05}
            value={x}
            onChange={(e) => setX(parseFloat(e.target.value))}
            aria-valuetext={`x equals ${x.toFixed(2)}`}
            className="mt-3 w-full accent-indigo-600 cursor-pointer"
          />
          <div className="flex justify-between font-mono text-[10px] text-gray-500 mt-0.5">
            <span>{X_MIN}</span>
            <span>0</span>
            <span>+{X_MAX}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
