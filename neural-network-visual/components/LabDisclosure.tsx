"use client";

import { useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";

/**
 * A closed row that opens an optional lab. Every optional lab uses this, titled
 * with the question it answers, so students learn it means "extra, if curious".
 * Contents mount only while open, so closed labs cost nothing to compute.
 */
export function LabDisclosure({
  question,
  badge,
  compact = false,
  children,
}: {
  question: string;
  /** Short note shown on the closed row when something inside needs attention. */
  badge?: string | null;
  /** For small panels: a plain row under a divider instead of a card. */
  compact?: boolean;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);

  return (
    <details
      data-lab
      open={open}
      onToggle={(e) => setOpen(e.currentTarget.open)}
      className={compact ? "mt-3 border-t border-gray-100 pt-1" : "rounded-lg border border-gray-200 bg-white"}
    >
      <summary
        className={`flex cursor-pointer list-none flex-wrap items-center gap-x-2 gap-y-1 rounded-lg text-gray-700 hover:text-indigo-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-indigo-500 [&::-webkit-details-marker]:hidden ${
          compact ? "py-2 text-xs font-semibold" : "px-4 py-3 text-sm font-medium"
        }`}
      >
        <ChevronRight
          aria-hidden
          className={`h-4 w-4 shrink-0 text-indigo-600 transition-transform motion-reduce:transition-none ${open ? "rotate-90" : ""}`}
        />
        <span className="min-w-0 flex-1 basis-52 sm:flex-none sm:basis-auto">{question}</span>
        {badge && (
          <span className="ml-6 whitespace-nowrap rounded-full border border-red-200 bg-red-50 px-2 py-0.5 sm:ml-auto text-xs font-semibold text-red-700">
            {badge}
          </span>
        )}
      </summary>
      {open && <div className={compact ? "pb-1 pt-2" : "border-t border-gray-100 p-3 sm:p-4"}>{children}</div>}
    </details>
  );
}
