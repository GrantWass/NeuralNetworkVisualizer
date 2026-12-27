import assert from "node:assert/strict";
import { test } from "node:test";
import {
  INPUT_DIGITS,
  KERNEL_PRESETS,
  applyRelu,
  convolve,
  maxPool2x2,
} from "../lib/cnn";

test("convolve multiplies each 3x3 patch by the kernel and sums the products", () => {
  const input = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
  ];
  const identity = [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ];
  assert.deepEqual(convolve(input, identity), [
    [6, 7],
    [10, 11],
  ]);

  const edge = [
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1],
  ];
  // At the top-left patch: (3-1) + (7-5) + (11-9) = 6
  assert.deepEqual(convolve(input, edge), [
    [6, 6],
    [6, 6],
  ]);
});

test("convolve returns an empty grid when the kernel is larger than the input", () => {
  assert.deepEqual(
    convolve([[1, 2]], [
      [1, 0, 1],
      [0, 1, 0],
      [1, 0, 1],
    ]),
    [],
  );
});

test("applyRelu clamps negative values to zero", () => {
  assert.deepEqual(applyRelu([[-2, 0, 3.5], [1, -0.01, 4]]), [
    [0, 0, 3.5],
    [1, 0, 4],
  ]);
});

test("maxPool2x2 keeps the largest value in each 2x2 window", () => {
  assert.deepEqual(
    maxPool2x2([
      [1, 4, 2, 0],
      [3, 2, 8, 1],
      [9, 0, 2, 3],
      [1, 5, 1, 7],
    ]),
    [
      [4, 8],
      [9, 7],
    ],
  );
  // Odd dimensions: the trailing row and column are ignored.
  assert.deepEqual(
    maxPool2x2([
      [1, 2, 3],
      [4, 5, 6],
      [7, 8, 9],
    ]),
    [[5]],
  );
});

test("digit presets and kernels have the expected shapes", () => {
  for (const digit of INPUT_DIGITS) {
    assert.equal(digit.data.length, 12);
    for (const row of digit.data) assert.equal(row.length, 12);
    const raw = convolve(digit.data, KERNEL_PRESETS[0].data);
    assert.equal(raw.length, 10);
    assert.equal(raw[0].length, 10);
    assert.equal(maxPool2x2(applyRelu(raw)).length, 5);
  }
  for (const preset of KERNEL_PRESETS) {
    assert.equal(preset.data.length, 3);
    for (const row of preset.data) assert.equal(row.length, 3);
  }
});
