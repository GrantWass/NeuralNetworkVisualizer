"use client";

function traceColor(v: number): string {
  const c = Math.max(0, Math.min(1, v));
  return `rgb(${Math.round(255 - c * 156)},${Math.round(255 - c * 153)},${Math.round(255 - c * 14)})`;
}

/** Token-by-token attention grid. `hoveredRow` is outlined; masked cells are drawn grey. */
export function InferenceHeatmap({
  tokens,
  matrix,
  hoveredRow,
  onHoverRow,
  maskUpperTriangle = false,
  normalizeRows = false,
  cellSize = 28,
  rightPad = 0,
}: {
  tokens: string[];
  matrix: number[][];
  hoveredRow: number | null;
  onHoverRow: (i: number | null) => void;
  maskUpperTriangle?: boolean;
  normalizeRows?: boolean;
  cellSize?: number;
  /** Extra width so the last slanted column label isn't cut off. */
  rightPad?: number;
}) {
  const n = tokens.length;
  const lp = 44, tp = 48;
  const w = lp + n * cellSize + rightPad, h = tp + n * cellSize;

  // Per-row normalization: scale each row by its own max over the visible cells.
  // Needed for the decoder where the attention-sink token absorbs ~80% of every
  // row's budget, washing out the linguistically interesting pairs.
  const displayMatrix = normalizeRows
    ? matrix.map((row, i) => {
        const visibleMax = Math.max(
          ...row.filter((_, j) => !(maskUpperTriangle && j > i)),
          1e-9
        );
        return row.map((v) => v / visibleMax);
      })
    : matrix;

  const globalMax = normalizeRows
    ? 1
    : Math.max(...matrix.flatMap((row, i) => row.filter((_, j) => !(maskUpperTriangle && j > i))), 1e-9);

  const d = (t: string) => (t.length > 6 ? t.slice(0, 5) + "…" : t);

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      width={w}
      height={h}
      style={{ fontFamily: "var(--font-geist-mono,monospace)", display: "block" }}
      onMouseLeave={() => onHoverRow(null)}
    >
      {tokens.map((t, j) => (
        <text
          key={j}
          x={lp + j * cellSize + cellSize / 2}
          y={tp - 6}
          fontSize={9}
          textAnchor="start"
          fill="currentColor"
          transform={`rotate(-45,${lp + j * cellSize + cellSize / 2},${tp - 6})`}
        >
          {d(t)}
        </text>
      ))}
      {hoveredRow !== null && (
        <rect
          x={0}
          y={tp + hoveredRow * cellSize}
          width={w - rightPad}
          height={cellSize}
          fill="rgba(99,102,241,0.10)"
          style={{ pointerEvents: "none" }}
        />
      )}
      {tokens.map((t, i) => (
        <g key={i} onMouseEnter={() => onHoverRow(i)}>
          <rect x={0} y={tp + i * cellSize} width={lp} height={cellSize} fill="transparent" />
          <text
            x={lp - 4}
            y={tp + i * cellSize + cellSize / 2 + 3}
            fontSize={9}
            textAnchor="end"
            fontWeight={hoveredRow === i ? "bold" : "normal"}
            fill="currentColor"
          >
            {d(t)}
          </text>
        </g>
      ))}
      {matrix.map((row, i) =>
        row.map((_, j) => {
          const muted = maskUpperTriangle && j > i;
          return (
            <rect
              key={`${i}-${j}`}
              x={lp + j * cellSize}
              y={tp + i * cellSize}
              width={cellSize}
              height={cellSize}
              fill={muted ? "hsl(var(--muted))" : traceColor(displayMatrix[i][j] / globalMax)}
              stroke={hoveredRow === i ? "rgba(99,102,241,0.35)" : "rgba(0,0,0,0.06)"}
              strokeWidth={hoveredRow === i ? 1 : 0.5}
              onMouseEnter={() => onHoverRow(i)}
            />
          );
        })
      )}
    </svg>
  );
}
