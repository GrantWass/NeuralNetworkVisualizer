"use client";

import { useEffect, useRef, useState, type FormEvent, type MouseEvent } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { InferenceHeatmap } from "@/components/transformer/InferenceHeatmap";
import { encodeGPT2, loadGPT2, runNextWordStep } from "@/lib/gpt2-live-inference";
import {
  averageHeads,
  MAX_PROMPT_TOKENS,
  MAX_SENTENCE_CHARS,
  MAX_TOTAL_TOKENS,
  normalizeSentence,
  tokenLabel,
  type NextWord,
  type NextWordStep,
} from "@/lib/nextWord";

const STARTER = "The animal didn't cross the street because it was too";

// Two heads that do something recognizable on ordinary sentences, plus the average.
// Layer and head are zero-based here and one-based on screen, like the rest of the page.
const VIEWS: { label: string; note: string; layer: number; head: number | null }[] = [
  {
    label: "Layer 5, head 4",
    note: "This head often links a pronoun to the noun it stands for. Pick “it” or “she” in a sentence to check; it isn't always right.",
    layer: 4,
    head: 3,
  },
  {
    label: "Layer 5, head 12",
    note: "This head looks almost only at the token just before, whatever the sentence says.",
    layer: 4,
    head: 11,
  },
  {
    label: "Layer 12, average",
    note: "All 12 heads of the last layer, averaged. GPT-2 tends to park spare attention on the first token, so a high first weight doesn't mean that word matters most.",
    layer: 11,
    head: null,
  },
];

type Status = "idle" | "loading" | "running";

const percent = (p: number) => (p > 0 && p < 0.001 ? "<0.1%" : `${(p * 100).toFixed(1)}%`);

/** Clicks this soon after new words appear were aimed at the old ones (double-clicks, held keys). */
const SETTLE_MS = 300;

export function NextWordLab() {
  const [input, setInput] = useState(STARTER);
  // One entry per forward pass, so undo is instant: the last entry is on screen.
  const [steps, setSteps] = useState<NextWordStep[]>([]);
  const [status, setStatus] = useState<Status>("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [viewIdx, setViewIdx] = useState(0);
  const [pickedRow, setPickedRow] = useState<number | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  // Only the newest request may change the screen.
  const request = useRef(0);
  const shownAt = useRef(0);

  const step = steps[steps.length - 1] ?? null;
  const busy = status !== "idle";

  useEffect(() => { shownAt.current = performance.now(); }, [step]);
  useEffect(() => () => { request.current++; }, []);

  /** Run the model on `ids`; false if a newer request took over. */
  async function advance(ids: number[], mine: number, previous: NextWordStep[]) {
    setStatus("running");
    await new Promise((resolve) => setTimeout(resolve)); // let "Running" paint: the model blocks the page
    if (mine !== request.current) return;
    const next = await runNextWordStep(ids);
    if (mine !== request.current) return;
    setSteps([...previous, next]);
    setPickedRow(null);
    setStatus("idle");
  }

  function fail(e: unknown, mine: number, message: string) {
    if (mine !== request.current) return;
    console.error(e);
    setError(message);
    setStatus("idle");
  }

  async function submit(e: FormEvent) {
    e.preventDefault();
    const mine = ++request.current;
    setError(null);
    const sentence = normalizeSentence(input);
    if (!sentence) {
      setStatus("idle");
      setError("Type a few words first.");
      inputRef.current?.focus();
      return;
    }
    setStatus("loading");
    try {
      const ids = await encodeGPT2(sentence);
      if (mine !== request.current) return;
      if (ids.length > MAX_PROMPT_TOKENS) {
        setStatus("idle");
        setError(`That is ${ids.length} tokens. Please shorten it to ${MAX_PROMPT_TOKENS} or fewer.`);
        inputRef.current?.focus();
        return;
      }
      await loadGPT2((p) => { if (mine === request.current) setProgress(p); });
      if (mine !== request.current) return;
      await advance(ids, mine, []);
    } catch (err) {
      fail(err, mine, "GPT-2 couldn't load or run. Check your connection and try again.");
    }
  }

  async function pick(word: NextWord, e: MouseEvent) {
    if (!step || busy || e.timeStamp < shownAt.current + SETTLE_MS) return;
    const mine = ++request.current;
    setError(null);
    try {
      await advance([...step.ids, word.id], mine, steps);
    } catch (err) {
      fail(err, mine, "GPT-2 couldn't run that step. Please try again.");
    }
  }

  function goBackTo(count: number) {
    if (busy) return;
    setSteps(steps.slice(0, count));
    setPickedRow(null);
    setError(null);
  }

  return (
    <div className="max-w-4xl space-y-4 rounded-lg border border-border bg-card p-3 sm:p-4">
      <form onSubmit={submit} className="space-y-2">
        <label htmlFor="own-sentence" className="text-sm font-medium">Start of a sentence</label>
        <div className="flex flex-col gap-2 sm:flex-row">
          <Input
            ref={inputRef}
            id="own-sentence"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            maxLength={MAX_SENTENCE_CHARS}
            autoComplete="off"
            enterKeyHint="go"
            placeholder={STARTER}
            aria-describedby="own-sentence-note"
          />
          <Button type="submit" className="shrink-0 bg-indigo-600 text-white hover:bg-indigo-700">
            Show attention
          </Button>
        </div>
        <p id="own-sentence-note" className="text-xs text-muted-foreground">
          {step
            ? `Up to ${MAX_PROMPT_TOKENS} tokens. GPT-2 was trained on English. Your text stays in your browser.`
            : "The first run downloads GPT-2 (about 130 MB), so Wi-Fi is best. Your text stays in your browser."}
        </p>
      </form>

      {error && <p role="alert" className="text-sm text-red-600">{error}</p>}

      {status === "loading" && (
        <div className="max-w-md space-y-1.5">
          <p className="text-xs text-muted-foreground">
            {progress < 95 ? `Downloading GPT-2 (about 130 MB)… ${progress}%` : "Starting GPT-2…"}
          </p>
          <div
            role="progressbar"
            aria-label="GPT-2 download"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={progress}
            className="h-1.5 w-full overflow-hidden rounded-full bg-muted"
          >
            <div className="h-full rounded-full bg-indigo-500" style={{ width: `${progress}%` }} />
          </div>
        </div>
      )}
      {!step && status === "running" && <p className="text-xs text-muted-foreground">Running GPT-2…</p>}

      <p className="sr-only" aria-live="polite">
        {step &&
          `Sentence: ${step.tokens.join("")}. Most likely next: ${step.nextWords
            .slice(0, 3)
            .map((w) => `${tokenLabel(w.text, step.tokens.at(-1))} ${percent(w.prob)}`)
            .join(", ")}.`}
      </p>

      {step && (
        <StepView
          step={step}
          promptLength={steps[0].ids.length}
          row={pickedRow ?? step.ids.length - 1}
          onRow={setPickedRow}
          viewIdx={viewIdx}
          onView={setViewIdx}
          busy={busy}
          onPick={pick}
          onUndo={() => goBackTo(steps.length - 1)}
          onReset={() => goBackTo(1)}
        />
      )}
    </div>
  );
}

function StepView({
  step,
  promptLength,
  row,
  onRow,
  viewIdx,
  onView,
  busy,
  onPick,
  onUndo,
  onReset,
}: {
  step: NextWordStep;
  promptLength: number;
  row: number;
  onRow: (row: number) => void;
  viewIdx: number;
  onView: (idx: number) => void;
  busy: boolean;
  onPick: (word: NextWord, e: MouseEvent) => void;
  onUndo: () => void;
  onReset: () => void;
}) {
  const view = VIEWS[viewIdx];
  const layer = step.attention[view.layer];
  const matrix = view.head === null ? averageHeads(layer) : layer[view.head];
  const labels = step.tokens.map((t, i) => tokenLabel(t, step.tokens[i - 1]));
  const n = labels.length;
  const full = n >= MAX_TOTAL_TOKENS;
  const hasPicks = n > promptLength;
  const topProb = step.nextWords[0].prob;
  const shown = step.nextWords.reduce((sum, w) => sum + w.prob, 0);

  return (
    <div className="space-y-5 border-t border-border pt-4">
      {/* The sentence: each token doubles as the row picker for the attention view */}
      <div className="space-y-2">
        <p className="text-sm text-muted-foreground">
          Where <strong className="font-mono text-foreground">{labels[row]}</strong> looks. Click any token to switch.
        </p>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Your sentence. Select a token to see its attention">
          {labels.map((label, i) => {
            const hidden = i > row;
            const weight = matrix[row][i];
            return (
              <button
                key={i}
                type="button"
                onClick={() => onRow(i)}
                aria-pressed={i === row}
                className={[
                  "rounded-md border px-2 py-1 text-center font-mono text-sm leading-tight focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1",
                  i === row ? "border-indigo-600 ring-1 ring-indigo-600" : "border-border hover:border-indigo-400",
                  hidden ? "border-dashed text-muted-foreground" : "",
                ].join(" ")}
                style={hidden ? undefined : { background: `rgba(99,102,241,${(weight * 0.7).toFixed(3)})` }}
              >
                <span className={i >= promptLength ? "underline decoration-indigo-500 decoration-2 underline-offset-2" : ""}>
                  {label}
                </span>{" "}
                <span className="block text-[11px] tabular-nums">{hidden ? "hidden" : `${Math.round(weight * 100)}%`}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="min-w-0 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">Pick the next word</h3>
            <div className="flex gap-1">
              <Button type="button" variant="outline" size="sm" onClick={onUndo} disabled={!hasPicks}>Undo</Button>
              <Button type="button" variant="outline" size="sm" onClick={onReset} disabled={!hasPicks}>Reset</Button>
            </div>
          </div>
          {full ? (
            <p className="text-sm text-muted-foreground">
              That&apos;s the {MAX_TOTAL_TOKENS}-token limit here. Undo or reset to try other words.
            </p>
          ) : (
            // Keyed by rank, so keyboard focus stays put when the words change.
            <ol className="space-y-0.5" aria-busy={busy}>
              {step.nextWords.map((word, rank) => (
                <li key={rank}>
                  <button
                    type="button"
                    onClick={(e) => onPick(word, e)}
                    aria-disabled={busy}
                    aria-label={`Add ${tokenLabel(word.text, step.tokens[n - 1])}, ${percent(word.prob)}`}
                    className="group flex min-h-9 w-full items-center gap-2 rounded px-1 text-left hover:bg-indigo-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:hover:bg-indigo-950"
                  >
                    <span className="w-24 shrink-0 truncate font-mono text-sm">{tokenLabel(word.text, step.tokens[n - 1])}</span>
                    <span className="h-4 min-w-0 flex-1 overflow-hidden rounded-sm bg-muted/50">
                      <span
                        className="block h-full rounded-sm bg-indigo-400 group-hover:bg-indigo-500"
                        style={{ width: `${((word.prob / topProb) * 100).toFixed(1)}%` }}
                      />
                    </span>
                    <span className="w-12 shrink-0 text-right text-xs tabular-nums text-muted-foreground">
                      {percent(word.prob)}
                    </span>
                  </button>
                </li>
              ))}
            </ol>
          )}
          {!full && (
            <p className="text-xs text-muted-foreground">
              {busy
                ? "Running GPT-2…"
                : `GPT-2's other 50,000 or so tokens, including line breaks, share the remaining ${percent(1 - shown)}. This is the smallest GPT-2, from 2019: it continues text plausibly but often gets facts wrong.`}
            </p>
          )}
        </div>

        <div className="min-w-0 space-y-2">
          <h3 className="text-sm font-semibold">Attention for every token</h3>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Attention head">
            {VIEWS.map((v, i) => (
              <button
                key={v.label}
                type="button"
                onClick={() => onView(i)}
                aria-pressed={i === viewIdx}
                className={`rounded-full border px-3 py-1.5 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-1 ${
                  i === viewIdx
                    ? "border-indigo-600 bg-indigo-600 text-white"
                    : "border-border bg-background text-muted-foreground hover:border-indigo-400 hover:text-foreground"
                }`}
              >
                {v.label}
              </button>
            ))}
          </div>
          <p className="text-xs text-muted-foreground">{view.note}</p>
          <div className="overflow-x-auto" role="img" aria-label={`Attention grid for ${view.label}. The token buttons above give the same weights as text.`}>
            <InferenceHeatmap
              tokens={labels}
              matrix={matrix}
              hoveredRow={row}
              onHoverRow={(i) => { if (i !== null) onRow(i); }}
              maskUpperTriangle
              cellSize={Math.max(13, Math.min(28, Math.floor(240 / n)))}
              rightPad={24}
            />
          </div>
          <p className="text-xs text-muted-foreground">
            Rows look at columns; darker is more. Grey cells are the <strong>causal mask</strong>: GPT-2 predicts what
            comes next, so no token may look at later ones. Each row adds up to 100%.
          </p>
        </div>
      </div>
    </div>
  );
}
