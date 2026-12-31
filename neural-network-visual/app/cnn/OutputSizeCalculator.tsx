"use client";

import { useState } from "react";
import { convOutputSize } from "@/lib/cnn";

const FIELDS = [
  { key: "input", label: "Input size", min: 1, max: 1024 },
  { key: "kernel", label: "Kernel size", min: 1, max: 31 },
  { key: "stride", label: "Stride", min: 1, max: 16 },
  { key: "padding", label: "Padding", min: 0, max: 15 },
] as const;

type Key = (typeof FIELDS)[number]["key"];

/** Feature-map size for any input, kernel, stride and padding, with the formula filled in. */
export function OutputSizeCalculator() {
  const [text, setText] = useState<Record<Key, string>>({ input: "28", kernel: "3", stride: "1", padding: "1" });

  const read = ({ key, min, max }: (typeof FIELDS)[number]) => {
    const value = Number(text[key]);
    return text[key] !== "" && Number.isInteger(value) && value >= min && value <= max ? value : null;
  };
  const [input, kernel, stride, padding] = FIELDS.map(read);
  const ready = input !== null && kernel !== null && stride !== null && padding !== null;
  const size = ready ? convOutputSize(input, kernel, stride, padding) : 0;

  return (
    <div className="max-w-3xl space-y-4 rounded-xl border border-border bg-card p-4 sm:p-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {FIELDS.map((field) => (
          <label key={field.key} className="space-y-1 text-sm font-medium">
            <span className="block">{field.label}</span>
            <input
              type="number"
              inputMode="numeric"
              min={field.min}
              max={field.max}
              value={text[field.key]}
              aria-invalid={read(field) === null}
              onChange={(event) => setText({ ...text, [field.key]: event.target.value })}
              className="h-11 w-full rounded-md border border-border bg-background px-3 text-base tabular-nums aria-invalid:border-red-500"
            />
            <span className="block text-xs font-normal text-muted-foreground">
              {field.min} to {field.max}
            </span>
          </label>
        ))}
      </div>
      <div aria-live="polite" className="space-y-1">
        {!ready ? (
          <p className="text-sm text-muted-foreground">Enter a whole number in each box, within the range below it.</p>
        ) : size === 0 ? (
          <p className="text-sm text-muted-foreground">
            The kernel is larger than the padded input, so it does not fit. Use a smaller kernel or more padding.
          </p>
        ) : (
          <>
            <p className="text-xl font-semibold tabular-nums">
              Output: {size}×{size}
            </p>
            <p className="font-mono text-xs text-muted-foreground">
              floor(({input} + 2×{padding} − {kernel}) / {stride}) + 1 = {size}
            </p>
          </>
        )}
      </div>
    </div>
  );
}
