// Activation functions used by the interactive Comparator lab.
// Kept free of React so the math can be unit-tested in Node.

export type ActivationKey =
  | "relu"
  | "leaky_relu"
  | "gelu"
  | "sigmoid"
  | "tanh"
  | "swish"
  | "linear";

export interface ActivationDef {
  key: ActivationKey;
  name: string;
  formula: string;
  fn: (x: number) => number;
  /** Exact slope, for functions with a kink where a numeric one would be wrong. */
  slope?: (x: number) => number;
}

const GELU_C = Math.sqrt(2 / Math.PI);
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export const ACTIVATIONS: ActivationDef[] = [
  {
    key: "relu",
    name: "ReLU",
    formula: "max(0, x)",
    fn: (x) => Math.max(0, x),
    slope: (x) => (x > 0 ? 1 : 0),
  },
  {
    key: "leaky_relu",
    name: "Leaky ReLU",
    formula: "x if x > 0, else 0.1x",
    fn: (x) => (x > 0 ? x : 0.1 * x),
    slope: (x) => (x > 0 ? 1 : 0.1),
  },
  {
    key: "gelu",
    name: "GELU",
    formula: "x · Φ(x), tanh approximation",
    fn: (x) => 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x ** 3))),
  },
  {
    key: "sigmoid",
    name: "Sigmoid",
    formula: "1 / (1 + e⁻ˣ)",
    fn: sigmoid,
  },
  {
    key: "tanh",
    name: "Tanh",
    formula: "tanh(x)",
    fn: Math.tanh,
  },
  {
    key: "swish",
    name: "Swish / SiLU",
    formula: "x · σ(x)",
    fn: (x) => x * sigmoid(x),
  },
  {
    key: "linear",
    name: "Linear",
    formula: "x",
    fn: (x) => x,
  },
];

export function getActivation(key: ActivationKey): ActivationDef {
  return ACTIVATIONS.find((a) => a.key === key) ?? ACTIVATIONS[0];
}

/** Central-difference derivative. Accurate to ~1e-8 for every function here. */
export function derivative(fn: (x: number) => number, x: number, h = 1e-4): number {
  return (fn(x + h) - fn(x - h)) / (2 * h);
}

/** Slope used for learning. At a kink this takes the left side, as the simulator does. */
export function slopeAt(def: ActivationDef, x: number): number {
  return def.slope ? def.slope(x) : derivative(def.fn, x);
}

/** Plain-language note about what the slope at x means for learning. */
export function slopeNote(def: ActivationDef, x: number): string {
  const d = Math.abs(slopeAt(def, x));
  if (d === 0) return "Slope is 0, so the neuron learns nothing from this input.";
  if (d < 0.02) return "Nearly flat: almost no gradient gets through.";
  if (def.key === "sigmoid" && d > 0.2) return "Near sigmoid's steepest point, which is only 0.25.";
  if (d < 0.25) return "Shallow slope: learning is slow here.";
  if (d > 0.95) return "Full-strength gradient gets through.";
  return "A useful share of the gradient gets through.";
}
