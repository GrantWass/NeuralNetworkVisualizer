export type MathView = "forward" | "calculation" | "backward";

/**
 * Which step of a math view shows a traced value, such as "W:1" or "input".
 * Forward steps run first layer to last; the other two run last to first.
 */
export function stepForValue(view: MathView, valueId: string, stepCount: number): number {
  const [type, index] = valueId.split(":");
  const layer = Number(index ?? -1); // "input" sits just before layer 0
  const last = stepCount - 1;
  let step = 0;
  if (view === "forward") step = layer;
  else if (view === "calculation") step = type === "A" ? 0 : type === "W" ? stepCount - layer : last - layer;
  // A layer's activations are the input to the next layer's update
  else step = type === "A" || type === "input" ? last - (layer + 1) : last - layer;
  return Math.min(Math.max(step, 0), Math.max(last, 0));
}

/** The part of the network one math step works on. Column 0 is the input layer. */
export interface StepFocus {
  /** Which set of connections is used, or null when the step only looks at neurons. */
  weights: number | null;
  /** Columns of neurons involved. */
  columns: number[];
  /** The column whose values are being worked out, or null when it's the weights that change. */
  target: number | null;
}

export function stepFocus(view: MathView, step: number, stepCount: number): StepFocus {
  if (view === "forward") return { weights: step, columns: [step, step + 1], target: step + 1 };
  if (view === "calculation") {
    // First the error at the output, then back one layer at a time
    if (step === 0) return { weights: null, columns: [stepCount], target: stepCount };
    const layer = stepCount - step;
    return { weights: layer, columns: [layer, layer + 1], target: layer };
  }
  const layer = stepCount - 1 - step;
  return { weights: layer, columns: [layer, layer + 1], target: null };
}

/** On phones the weight update is split in two. These values only appear in the "apply" half. */
export function valueInApplyHalf(valueId: string): boolean {
  return ["W", "B", "currentW", "currentB"].includes(valueId.split(":")[0]);
}
