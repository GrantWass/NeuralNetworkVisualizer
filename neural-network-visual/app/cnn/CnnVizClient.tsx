"use client";

import { useEffect, useMemo, useState, type CSSProperties } from "react";
import Link from "next/link";
import { FaqSection } from "@/components/FaqSection";
import {
  INPUT_DIGITS,
  KERNEL_PRESETS,
  applyRelu,
  convolve,
  maxPool2x2,
} from "@/lib/cnn";
import { CNN_FAQS } from "./faqs";
import { OutputSizeCalculator } from "./OutputSizeCalculator";

function clamp(value: number, lo = 0, hi = 1) {
  return Math.max(lo, Math.min(hi, value));
}

function signedStyle(value: number, maxAbs: number): CSSProperties {
  if (maxAbs <= 0 || Math.abs(value) < 0.005) return { background: "#eef2f7" };
  const t = clamp(Math.abs(value) / maxAbs);
  return value > 0
    ? { background: `rgba(79, 70, 229, ${(0.14 + 0.82 * t).toFixed(3)})` }
    : { background: `rgba(234, 88, 12, ${(0.14 + 0.82 * t).toFixed(3)})` };
}

function kernelCellStyle(value: number): CSSProperties {
  if (value > 0) return { background: "rgba(79, 70, 229, 0.16)", color: "#312e81" };
  if (value < 0) return { background: "rgba(234, 88, 12, 0.16)", color: "#7c2d12" };
  return { background: "#f1f5f9", color: "#475569" };
}

function formatKernel(value: number) {
  const rounded = Math.round(value * 100) / 100;
  return Number.isInteger(rounded) ? String(rounded) : rounded.toFixed(2);
}

const uncomputedStyle: CSSProperties = {
  background: "#f8fafc",
  border: "1px solid #e2e8f0",
};

// One 3×3 patch on the left edge of a stroke, read by the vertical-edge kernel.
const EXAMPLE_PATCH = [
  [0, 0, 1],
  [0, 1, 1],
  [0, 1, 1],
];
const EXAMPLE_KERNEL = KERNEL_PRESETS[0].data;

const CNN_STEPS = [
  {
    title: "Input image",
    body: "A grayscale image is a grid of pixel intensities. Here a 12×12 handwritten digit stands in for a larger photo; in a real CNN this might be 224×224 or more.",
  },
  {
    title: "Convolution layer",
    body: "A small kernel slides over the image and computes a weighted sum at every position, producing a feature map. Different kernels act as edge detectors, sharpeners or blurs — during training a CNN learns the kernel weights itself.",
  },
  {
    title: "ReLU activation",
    body: "ReLU zeroes out negative responses and keeps positive ones. This non-linearity lets stacked layers represent patterns that a single linear filter could not.",
  },
  {
    title: "Max pooling",
    body: "A 2×2 max-pool window keeps only the strongest response in each block, halving the map's width and height. The result is smaller and more tolerant of tiny shifts in the input.",
  },
  {
    title: "Fully connected layers",
    body: "After several convolution and pooling blocks, the feature maps are flattened into a vector and passed to dense layers that produce class probabilities. You can explore how those layers learn in the neural network simulator.",
  },
];

export default function CnnVizClient() {
  const [digitId, setDigitId] = useState(INPUT_DIGITS[0].id);
  const [kernelId, setKernelId] = useState(KERNEL_PRESETS[0].id);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const digit = INPUT_DIGITS.find((d) => d.id === digitId) ?? INPUT_DIGITS[0];
  const kernel = KERNEL_PRESETS.find((k) => k.id === kernelId) ?? KERNEL_PRESETS[0];
  const input = digit.data;

  const raw = useMemo(() => convolve(input, kernel.data), [input, kernel]);
  const relu = useMemo(() => applyRelu(raw), [raw]);
  const pooled = useMemo(() => maxPool2x2(relu), [relu]);

  const outH = raw.length;
  const outW = raw[0]?.length ?? 0;
  const total = outH * outW;
  const safeStep = Math.min(step, Math.max(0, total - 1));
  const stepRow = outW > 0 ? Math.floor(safeStep / outW) : 0;
  const stepCol = outW > 0 ? safeStep % outW : 0;

  const maxRaw = useMemo(
    () => Math.max(0.001, ...raw.flat().map((v) => Math.abs(v))),
    [raw],
  );
  const maxRelu = useMemo(() => Math.max(0.001, ...relu.flat()), [relu]);
  const maxPool = useMemo(
    () => Math.max(0.001, ...pooled.flat()),
    [pooled],
  );

  useEffect(() => {
    if (!playing || total <= 0) return;
    const timer = setInterval(() => {
      setStep((prev) => (prev + 1) % total);
    }, 130);
    return () => clearInterval(timer);
  }, [playing, total]);

  function pickDigit(id: string) {
    setDigitId(id);
    setStep(0);
    setPlaying(false);
  }

  function pickKernel(id: string) {
    setKernelId(id);
    setStep(0);
    setPlaying(false);
  }

  const rawValue = raw[stepRow]?.[stepCol] ?? 0;
  const reluValue = relu[stepRow]?.[stepCol] ?? 0;
  const inputCols = input[0].length;

  return (
    <div className="mx-auto max-w-6xl space-y-10 p-4">
      <header className="mb-6 mt-4 space-y-4 border-b border-border pb-6">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-widest text-indigo-600 dark:text-indigo-400">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-indigo-500" />
          Interactive Visualization
        </span>
        <h1 className="text-3xl font-bold tracking-tight">
          CNN Visualization: Convolution and Feature Maps
        </h1>
        <p className="max-w-2xl leading-relaxed text-muted-foreground">
          A convolutional neural network (CNN) sees images through small learnable filters. Use this
          free online CNN simulator to step a 3×3 kernel across an image and watch a feature map
          build cell by cell, then apply ReLU and 2×2 max pooling.
        </p>
      </header>

      <section
        aria-labelledby="cnn-demo"
        className="space-y-5 rounded-xl border border-border bg-card p-4 sm:p-6"
      >
        <div className="space-y-1">
          <h2 id="cnn-demo" className="text-xl font-semibold">
            Interactive CNN Simulator
          </h2>
          <p className="max-w-2xl text-sm text-muted-foreground">
            Pick an image and a kernel, then press play or drag the step slider. The highlighted
            3×3 patch is the window the kernel is reading at the current step.
          </p>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:gap-6">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-muted-foreground">Image</span>
            <div role="group" aria-label="Input image" className="flex flex-wrap gap-1.5">
              {INPUT_DIGITS.map((d) => {
                const active = d.id === digitId;
                return (
                  <button
                    key={d.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => pickDigit(d.id)}
                    className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                      active
                        ? "border-indigo-600 bg-indigo-600 text-white"
                        : "border-border bg-background text-muted-foreground hover:border-indigo-300 hover:text-foreground"
                    }`}
                  >
                    {d.label}
                  </button>
                );
              })}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-muted-foreground">Filter</span>
            <div role="group" aria-label="Convolution kernel" className="flex flex-wrap gap-1.5">
              {KERNEL_PRESETS.map((k) => {
                const active = k.id === kernelId;
                return (
                  <button
                    key={k.id}
                    type="button"
                    aria-pressed={active}
                    onClick={() => pickKernel(k.id)}
                    className={`rounded-full border px-3 py-1 text-xs transition-colors ${
                      active
                        ? "border-indigo-600 bg-indigo-600 text-white"
                        : "border-border bg-background text-muted-foreground hover:border-indigo-300 hover:text-foreground"
                    }`}
                  >
                    {k.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => setPlaying((p) => !p)}
            className="rounded-md bg-indigo-600 px-3 py-2 text-sm font-medium text-white transition-colors hover:bg-indigo-700"
          >
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            onClick={() => {
              setPlaying(false);
              setStep(0);
            }}
            className="rounded-md border border-border px-3 py-2 text-sm text-muted-foreground transition-colors hover:text-foreground"
          >
            Reset
          </button>
          <label className="flex min-w-[220px] flex-1 items-center gap-3 text-xs text-muted-foreground">
            <span className="whitespace-nowrap tabular-nums">
              Step {safeStep + 1} / {total} · row {stepRow + 1}, col {stepCol + 1}
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(0, total - 1)}
              value={safeStep}
              aria-label="Kernel position"
              onChange={(e) => {
                setStep(Number(e.target.value));
                setPlaying(false);
              }}
              className="h-1 w-full cursor-pointer accent-indigo-600"
            />
          </label>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <div className="space-y-2">
            <h3 className="text-sm font-semibold">
              Input image <span className="font-normal text-muted-foreground">({input.length}×{inputCols})</span>
            </h3>
            <p className="max-w-md text-xs text-muted-foreground">
              Darker cells are brighter pixels. The outlined 3×3 window moves left to right, top to
              bottom, one cell at a time.
            </p>
            <div
              className="grid w-full max-w-[320px] gap-[2px]"
              style={{ gridTemplateColumns: `repeat(${inputCols}, minmax(0, 1fr))` }}
              aria-hidden="true"
            >
              {input.map((row, r) =>
                row.map((value, c) => {
                  const inWindow =
                    r >= stepRow && r < stepRow + 3 && c >= stepCol && c < stepCol + 3;
                  return (
                    <div
                      key={`in-${r}-${c}`}
                      className={`aspect-square rounded-[2px] ${
                        inWindow ? "relative z-10 ring-2 ring-indigo-500" : ""
                      }`}
                      style={{
                        background: `rgba(15, 23, 42, ${(0.06 + 0.86 * clamp(value)).toFixed(3)})`,
                      }}
                    />
                  );
                }),
              )}
            </div>
          </div>

          <div className="space-y-3">
            <div>
              <h3 className="text-sm font-semibold">
                Convolution kernel <span className="font-normal text-muted-foreground">(3×3)</span>
              </h3>
              <p className="max-w-md text-xs text-muted-foreground">{kernel.description}</p>
            </div>
            <div className="grid w-full max-w-[132px] grid-cols-3 gap-1.5" aria-hidden="true">
              {kernel.data.map((row, r) =>
                row.map((value, c) => (
                  <div
                    key={`k-${r}-${c}`}
                    className="flex aspect-square items-center justify-center rounded-md font-mono text-xs font-semibold"
                    style={kernelCellStyle(value)}
                  >
                    {formatKernel(value)}
                  </div>
                )),
              )}
            </div>
            <div className="max-w-[320px] space-y-1 rounded-lg border border-border bg-muted/40 p-3 text-xs leading-relaxed text-muted-foreground">
              <p>
                Current output cell:{" "}
                <span className="font-mono text-foreground">
                  row {stepRow + 1}, col {stepCol + 1}
                </span>
              </p>
              <p>
                Sum of patch × kernel ={" "}
                <span className="font-mono font-semibold text-foreground">
                  {rawValue.toFixed(2)}
                </span>
              </p>
              <p>
                After ReLU ={" "}
                <span className="font-mono font-semibold text-foreground">
                  {reluValue.toFixed(2)}
                </span>
              </p>
            </div>
          </div>
        </div>

        <div className="grid gap-6 md:grid-cols-3">
          <div className="space-y-2">
            <h3 className="text-sm font-semibold">
              Feature map after convolution{" "}
              <span className="font-normal text-muted-foreground">({outH}×{outW})</span>
            </h3>
            <p className="max-w-xs text-xs text-muted-foreground">
              Indigo is a positive response, orange a negative one. Cells fill in as the kernel
              moves.
            </p>
            <div
              className="grid w-full max-w-[300px] gap-[2px]"
              style={{ gridTemplateColumns: `repeat(${outW}, minmax(0, 1fr))` }}
            >
              {raw.map((row, r) =>
                row.map((value, c) => {
                  const idx = r * outW + c;
                  const revealed = idx <= safeStep;
                  return (
                    <button
                      key={`raw-${r}-${c}`}
                      type="button"
                      tabIndex={-1}
                      onClick={() => {
                        setStep(idx);
                        setPlaying(false);
                      }}
                      aria-label={`Output cell row ${r + 1}, column ${c + 1}${
                        revealed ? `, value ${value.toFixed(2)}` : ", not computed yet"
                      }`}
                      title={revealed ? `${value.toFixed(2)}` : "Not computed yet"}
                      className="aspect-square rounded-[2px]"
                      style={revealed ? signedStyle(value, maxRaw) : uncomputedStyle}
                    />
                  );
                }),
              )}
            </div>
          </div>

          <div className="space-y-2">
            <h3 className="text-sm font-semibold">
              After ReLU <span className="font-normal text-muted-foreground">({outH}×{outW})</span>
            </h3>
            <p className="max-w-xs text-xs text-muted-foreground">
              Negative responses become zero, so only the strongest positive activations remain.
            </p>
            <div
              className="grid w-full max-w-[300px] gap-[2px]"
              style={{ gridTemplateColumns: `repeat(${outW}, minmax(0, 1fr))` }}
              aria-hidden="true"
            >
              {relu.map((row, r) =>
                row.map((value, c) => {
                  const revealed = r * outW + c <= safeStep;
                  return (
                    <div
                      key={`relu-${r}-${c}`}
                      className="aspect-square rounded-[2px]"
                      style={revealed ? signedStyle(value, maxRelu) : uncomputedStyle}
                    />
                  );
                }),
              )}
            </div>
          </div>

          <div className="space-y-2">
            <h3 className="text-sm font-semibold">
              After 2×2 max pooling{" "}
              <span className="font-normal text-muted-foreground">({pooled.length}×{pooled[0]?.length ?? 0})</span>
            </h3>
            <p className="max-w-xs text-xs text-muted-foreground">
              Each 2×2 block keeps its largest value, shrinking the feature map to a quarter of its
              cells.
            </p>
            <div
              className="grid w-full max-w-[220px] gap-1"
              style={{ gridTemplateColumns: `repeat(${pooled[0]?.length ?? 1}, minmax(0, 1fr))` }}
              aria-hidden="true"
            >
              {pooled.map((row, r) =>
                row.map((value, c) => {
                  const maxIdx = Math.min(total - 1, (r * 2 + 1) * outW + (c * 2 + 1));
                  const revealed = safeStep >= maxIdx;
                  return (
                    <div
                      key={`pool-${r}-${c}`}
                      className="aspect-square rounded-md"
                      style={revealed ? signedStyle(value, maxPool) : uncomputedStyle}
                    />
                  );
                }),
              )}
            </div>
          </div>
        </div>

        <p className="max-w-3xl text-xs leading-relaxed text-muted-foreground">
          The output size follows from the input size, kernel size and stride: a 12×12 input with a
          3×3 kernel and stride 1 gives a 10×10 feature map, then 5×5 after 2×2 pooling. Real CNNs
          learn many kernels per layer and repeat these blocks before a fully connected classifier.
        </p>
      </section>

      <section className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">What the Filters Do</h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          A CNN slides small filters across an image and maps where each pattern appears. Switch
          between the vertical-edge and horizontal-edge filters above to see the same digit produce
          two different feature maps.
        </p>
      </section>

      <section className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">Convolution Example, Step by Step</h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          One cell of a feature map takes nine multiplications and one sum. Here the vertical-edge
          kernel reads a patch where the image goes from dark (0) on the left to bright (1) on the
          right.
        </p>
        <div className="flex flex-wrap items-center gap-4">
          {[
            { label: "Image patch", grid: EXAMPLE_PATCH },
            { label: "Kernel", grid: EXAMPLE_KERNEL },
          ].map(({ label, grid }) => (
            <figure key={label} className="space-y-1">
              <figcaption className="text-xs font-medium text-muted-foreground">{label}</figcaption>
              <div className="grid grid-cols-3 gap-1">
                {grid.flat().map((value, index) => (
                  <span
                    key={index}
                    className="flex h-10 w-10 items-center justify-center rounded-md font-mono text-sm"
                    style={kernelCellStyle(value)}
                  >
                    {value}
                  </span>
                ))}
              </div>
            </figure>
          ))}
        </div>
        <ol className="max-w-3xl list-decimal space-y-1 pl-5 leading-relaxed text-muted-foreground">
          <li>Multiply each pixel by the kernel number in the same position.</li>
          <li>Top row: 0×(−1) + 0×0 + 1×1 = 1.</li>
          <li>Middle row: 0×(−2) + 1×0 + 1×2 = 2.</li>
          <li>Bottom row: 0×(−1) + 1×0 + 1×1 = 1.</li>
          <li>Add them up: 1 + 2 + 1 = 4. That is one cell of the feature map.</li>
        </ol>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          On a patch where every pixel is the same, the positive and negative sides cancel and the
          answer is 0. That is why this kernel responds to vertical edges.
        </p>
      </section>

      <section className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">CNN Output Size Calculator</h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          Stride is how many cells the kernel moves each step; a stride of 2 roughly halves the map.
          Padding adds a border of zeros, so the kernel can also center on edge pixels. A 3×3 kernel
          with stride 1 and padding 1 keeps the size the same.
        </p>
        <OutputSizeCalculator />
      </section>

      <section className="space-y-4">
        <h2 className="text-2xl font-semibold tracking-tight">
          CNN Architecture: From Pixels to Prediction
        </h2>
        <p className="max-w-3xl leading-relaxed text-muted-foreground">
          A full network repeats the convolution, ReLU and pooling steps several times, then classifies
          the result.
        </p>
        <div className="grid gap-4 md:grid-cols-2">
          {CNN_STEPS.map((stepItem, index) => (
            <div
              key={stepItem.title}
              className={`space-y-2 rounded-lg border border-border bg-card p-4 ${
                index === CNN_STEPS.length - 1 ? "md:col-span-2" : ""
              }`}
            >
              <h3 className="font-semibold">{stepItem.title}</h3>
              <p className="text-sm leading-relaxed text-muted-foreground">{stepItem.body}</p>
            </div>
          ))}
        </div>
      </section>

      <FaqSection
        title="Common Questions"
        items={CNN_FAQS}
        id="cnn-faq"
      />

      <section className="space-y-3 border-t border-border pt-6">
        <h2 className="text-base font-semibold uppercase tracking-wide text-muted-foreground">
          Continue learning
        </h2>
        <p className="text-muted-foreground">
          <Link href="/" className="underline underline-offset-4 hover:text-foreground">
            Neural network simulator
          </Link>{" "}
          ·{" "}
          <Link href="/diagram" className="underline underline-offset-4 hover:text-foreground">
            Neural network diagram
          </Link>{" "}
          ·{" "}
          <Link href="/attention" className="underline underline-offset-4 hover:text-foreground">
            Self-attention visualization
          </Link>{" "}
          ·{" "}
          <Link href="/transformers" className="underline underline-offset-4 hover:text-foreground">
            Transformer architecture visualization
          </Link>
        </p>
      </section>
    </div>
  );
}
