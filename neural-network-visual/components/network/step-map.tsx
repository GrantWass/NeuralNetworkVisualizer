import type { NetworkState } from "@/components/network/static/types";
import type { MathView, StepFocus } from "@/lib/mathSteps";

const HEIGHT = 96;
const COLUMN_GAP = 120;
const PAD_X = 50;
const MIDDLE = 38;
const COLORS = { input: "#3b82f6", hidden: "#475569", output: "#dc2626" };

/** A small picture of the network showing where the current math step happens. */
export function StepMap({ network, view, focus }: { network: NetworkState; view: MathView; focus: StepFocus }) {
  const sizes = network.layers.map((l) => l.size);
  const last = sizes.length - 1;
  const width = PAD_X * 2 + COLUMN_GAP * last;
  const gap = Math.min(18, 68 / Math.max(...sizes));
  const radius = Math.min(6, gap * 0.38);
  const x = (column: number) => PAD_X + column * COLUMN_GAP;
  const y = (column: number, i: number) => MIDDLE + (i - (sizes[column] - 1) / 2) * gap;
  const name = (column: number) => (column === 0 ? "Input" : column === last ? "Output" : `Hidden ${column}`);

  const [left, right] = focus.columns.map(name);
  const caption =
    focus.weights === null
      ? `Error at the ${left.toLowerCase()} layer`
      : view === "forward"
        ? `${left} → ${right}`
        : view === "calculation"
          ? `Error flows ${right} → ${left}`
          : `Weights between ${left} and ${right}`;

  return (
    <figure className="mb-4 rounded-lg border border-gray-200 bg-white px-3 py-2">
      <figcaption className="text-xs font-semibold text-indigo-700">{caption}</figcaption>
      <svg
        viewBox={`0 0 ${width} ${HEIGHT}`}
        className="mx-auto h-auto w-full"
        style={{ maxWidth: width }}
        role="img"
        aria-label={`Network map. This step: ${caption}.`}
      >
        {sizes.slice(0, -1).map((size, column) =>
          Array.from({ length: size }, (_, from) =>
            Array.from({ length: sizes[column + 1] }, (_, to) => {
              const active = column === focus.weights;
              return (
                <line
                  key={`${column}-${from}-${to}`}
                  x1={x(column)}
                  y1={y(column, from)}
                  x2={x(column + 1)}
                  y2={y(column + 1, to)}
                  stroke={active ? "#6366f1" : "#e5e7eb"}
                  strokeWidth={active ? 1.25 : 0.75}
                />
              );
            }),
          ),
        )}
        {sizes.map((size, column) => {
          const active = focus.columns.includes(column);
          const color = column === 0 ? COLORS.input : column === last ? COLORS.output : COLORS.hidden;
          return (
            <g key={column}>
              {Array.from({ length: size }, (_, i) => (
                <g key={i}>
                  {column === focus.target && (
                    <circle cx={x(column)} cy={y(column, i)} r={radius + 2.5} fill="#ffffff" stroke="#6366f1" strokeWidth={1.5} />
                  )}
                  <circle cx={x(column)} cy={y(column, i)} r={radius} fill={active ? color : "#d1d5db"} />
                </g>
              ))}
              <text
                x={x(column)}
                y={HEIGHT - 4}
                textAnchor="middle"
                className="text-[15px] sm:text-[11px]"
                fontWeight={active ? 600 : 400}
                fill={active ? "#111827" : "#6b7280"}
              >
                {name(column)}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}
