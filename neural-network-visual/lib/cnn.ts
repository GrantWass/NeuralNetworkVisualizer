export type Grid = number[][];
export type Kernel = number[][];

export type DigitPreset = {
  id: string;
  label: string;
  data: Grid;
};

export type KernelPreset = {
  id: string;
  label: string;
  description: string;
  data: Kernel;
};

const DIGIT_SEVEN: Grid = [
  [0, 0, 0.9, 1, 1, 1, 1, 1, 1, 0.9, 0, 0],
  [0, 0, 0.8, 1, 1, 1, 1, 1, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0.9, 1, 0.6, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0.9, 1, 0.5, 0, 0],
  [0, 0, 0, 0, 0, 0, 0.8, 1, 0.7, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0.9, 1, 0.5, 0, 0, 0],
  [0, 0, 0, 0, 0, 0.8, 1, 0.7, 0, 0, 0, 0],
  [0, 0, 0, 0, 0.2, 0.9, 1, 0.3, 0, 0, 0, 0],
  [0, 0, 0, 0.2, 0.9, 1, 0.3, 0, 0, 0, 0, 0],
  [0, 0, 0.1, 0.8, 1, 0.4, 0, 0, 0, 0, 0, 0],
  [0, 0.2, 0.9, 0.8, 0.1, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

const DIGIT_ZERO: Grid = [
  [0, 0, 0.6, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.6, 0, 0],
  [0, 0.7, 1, 0.9, 0.8, 0.8, 0.8, 0.8, 0.9, 1, 0.7, 0],
  [0.1, 0.85, 0.9, 0.1, 0, 0, 0, 0, 0.1, 0.9, 0.85, 0.1],
  [0.2, 0.9, 0.5, 0, 0, 0, 0, 0, 0, 0.5, 0.9, 0.2],
  [0.2, 0.9, 0.4, 0, 0, 0, 0, 0, 0, 0.4, 0.9, 0.2],
  [0.2, 0.9, 0.4, 0, 0, 0, 0, 0, 0, 0.4, 0.9, 0.2],
  [0.2, 0.9, 0.4, 0, 0, 0, 0, 0, 0, 0.4, 0.9, 0.2],
  [0.2, 0.9, 0.45, 0, 0, 0, 0, 0, 0, 0.45, 0.9, 0.2],
  [0.2, 0.9, 0.8, 0.05, 0, 0, 0, 0, 0.05, 0.8, 0.9, 0.2],
  [0.1, 0.85, 0.95, 0.25, 0, 0, 0, 0, 0.2, 0.9, 0.85, 0.1],
  [0, 0.7, 1, 0.9, 0.8, 0.8, 0.8, 0.8, 0.9, 1, 0.7, 0],
  [0, 0, 0.6, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 0.6, 0, 0],
];

export const INPUT_DIGITS: readonly DigitPreset[] = [
  { id: "seven", label: "Handwritten 7", data: DIGIT_SEVEN },
  { id: "zero", label: "Handwritten 0", data: DIGIT_ZERO },
];

export const KERNEL_PRESETS: readonly KernelPreset[] = [
  {
    id: "vertical",
    label: "Vertical edges",
    description: "Highlights vertical boundaries (Sobel X).",
    data: [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1],
    ],
  },
  {
    id: "horizontal",
    label: "Horizontal edges",
    description: "Highlights horizontal boundaries (Sobel Y).",
    data: [
      [-1, -2, -1],
      [0, 0, 0],
      [1, 2, 1],
    ],
  },
  {
    id: "sharpen",
    label: "Sharpen",
    description: "Boosts local contrast so edges become more pronounced.",
    data: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
  },
  {
    id: "blur",
    label: "Blur",
    description: "Averages each 3×3 neighbourhood to smooth fine detail.",
    data: [
      [1 / 9, 1 / 9, 1 / 9],
      [1 / 9, 1 / 9, 1 / 9],
      [1 / 9, 1 / 9, 1 / 9],
    ],
  },
];

function round(value: number, digits = 2) {
  const factor = 10 ** digits;
  return Math.round((value + Number.EPSILON) * factor) / factor;
}

/** Valid convolution: slides the kernel over the input one cell at a time (stride 1, no padding). */
export function convolve(input: Grid, kernel: Kernel): Grid {
  if (input.length === 0 || kernel.length === 0) return [];
  const outHeight = input.length - kernel.length + 1;
  const outWidth = input[0].length - kernel[0].length + 1;
  if (outHeight <= 0 || outWidth <= 0) return [];
  const out: Grid = [];
  for (let r = 0; r < outHeight; r++) {
    const row: number[] = [];
    for (let c = 0; c < outWidth; c++) {
      let sum = 0;
      for (let kr = 0; kr < kernel.length; kr++) {
        for (let kc = 0; kc < kernel[0].length; kc++) {
          sum += input[r + kr][c + kc] * kernel[kr][kc];
        }
      }
      row.push(round(sum));
    }
    out.push(row);
  }
  return out;
}

/** ReLU: keep positive values, replace negatives with zero. */
export function applyRelu(grid: Grid): Grid {
  return grid.map((row) => row.map((value) => Math.max(0, value)));
}

/** 2×2 max pooling with stride 2. Trailing row/column is ignored for odd sizes. */
export function maxPool2x2(grid: Grid): Grid {
  const out: Grid = [];
  const width = grid[0]?.length ?? 0;
  for (let r = 0; r + 1 < grid.length; r += 2) {
    const row: number[] = [];
    for (let c = 0; c + 1 < width; c += 2) {
      row.push(Math.max(grid[r][c], grid[r][c + 1], grid[r + 1][c], grid[r + 1][c + 1]));
    }
    out.push(row);
  }
  return out;
}

/** Side length of the feature map, or 0 when the kernel does not fit. */
export function convOutputSize(input: number, kernel: number, stride: number, padding: number): number {
  const room = input + 2 * padding - kernel;
  return room < 0 ? 0 : Math.floor(room / stride) + 1;
}
