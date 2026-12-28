import { attentionSplit, type AttentionSplit } from "@/lib/transformerLabs";

// In sentence order, so each bar reads left to right like the text does.
const PARTS: { key: keyof AttentionSplit; label: string; color: string }[] = [
  { key: "earlier", label: "Earlier words", color: "#4f46e5" },
  { key: "previous", label: "Previous word", color: "#d97706" },
  { key: "self", label: "Itself", color: "#0284c7" },
  { key: "later", label: "Later words", color: "#be185d" },
];

interface HeadAttentionSplitProps {
  tokens: string[];
  matrices: number[][][];
  headNumbers: number[];
  labels: { label: string }[];
}

export function HeadAttentionSplit({ tokens, matrices, headNumbers, labels }: HeadAttentionSplitProps) {
  return (
    <div id="head-split" className="rounded-xl border border-gray-200 bg-white p-4 sm:p-5 scroll-mt-20">
      <h3 className="text-base font-semibold text-gray-900">Where each head looks</h3>
      <p className="mt-1 text-sm text-gray-600 leading-relaxed max-w-2xl">
        The same four heads, summed up: on average, how a word splits its attention across the sentence. Special
        tokens such as [CLS] and [SEP] are left out.
      </p>
      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-600">
        {PARTS.map((part) => (
          <span key={part.key} className="inline-flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-[3px]" style={{ background: part.color }} />
            {part.label}
          </span>
        ))}
      </div>
      <div className="mt-4 space-y-3">
        {matrices.map((matrix, i) => {
          const split = attentionSplit(tokens, matrix);
          return (
            <div key={i} className="sm:flex sm:items-center sm:gap-4">
              <p className="text-sm sm:w-52 sm:shrink-0">
                <span className="font-medium">Head {headNumbers[i]}</span>
                <span className="ml-2 text-xs text-gray-500">{labels[i]?.label}</span>
              </p>
              <div className="mt-1 sm:mt-0 flex h-7 flex-1 gap-0.5 overflow-hidden rounded">
                {PARTS.map((part) => {
                  const pct = Math.round(split[part.key] * 100);
                  const label = `Head ${headNumbers[i]}, ${part.label.toLowerCase()}: ${pct}%`;
                  return (
                    <div
                      key={part.key}
                      role="img"
                      aria-label={label}
                      title={label}
                      className="flex items-center justify-center text-xs font-semibold text-white tabular-nums"
                      style={{ width: `${(split[part.key] * 100).toFixed(2)}%`, background: part.color }}
                    >
                      {pct >= 10 ? `${pct}%` : ""}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
