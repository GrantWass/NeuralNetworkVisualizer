"use client";

import { ChevronLeft, ChevronRight } from "lucide-react";

const button =
  "inline-flex items-center gap-1 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40";
const plain = `${button} border-gray-300 bg-white text-gray-700 hover:bg-gray-50`;

/** Heading for a math view, with controls to walk through it one step at a time. */
export function StepHeader({
  title,
  subtitle,
  unit,
  index,
  count,
  showAll,
  onStep,
  onShowAll,
}: {
  title: string;
  subtitle: string;
  unit: "Layer" | "Step";
  index: number;
  count: number;
  showAll: boolean;
  onStep: (index: number) => void;
  onShowAll: (showAll: boolean) => void;
}) {
  return (
    <div className="mb-4 flex flex-col gap-3 text-left sm:flex-row sm:items-center sm:justify-between">
      <div>
        <p className="text-base font-bold sm:text-lg">{title}</p>
        <p className="text-xs text-gray-600 sm:text-sm">{subtitle}</p>
      </div>
      {count > 1 && (
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {!showAll && (
            <>
              <button type="button" onClick={() => onStep(index - 1)} disabled={index === 0} className={plain}>
                <ChevronLeft aria-hidden size={14} /> Back
              </button>
              <span className="text-xs font-medium tabular-nums text-gray-600" aria-live="polite">
                {unit} {index + 1} of {count}
              </span>
              <button
                type="button"
                onClick={() => onStep(index + 1)}
                disabled={index >= count - 1}
                className={`${button} border-indigo-600 bg-indigo-600 text-white hover:bg-indigo-700`}
              >
                Next <ChevronRight aria-hidden size={14} />
              </button>
            </>
          )}
          <button type="button" onClick={() => onShowAll(!showAll)} className={plain}>
            {showAll ? "One at a time" : "Show all"}
          </button>
        </div>
      )}
    </div>
  );
}
