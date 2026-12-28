import assert from "node:assert/strict";
import { test } from "node:test";
import { ACTIVATIONS, derivative, getActivation, slopeAt, slopeNote } from "../lib/activation";
import {
  attentionSplit,
  dot,
  softmax,
} from "../lib/transformerLabs";
import { stepFocus, stepForValue, valueInApplyHalf } from "../lib/mathSteps";
import { computeInkImportance, peakMagnitude } from "../lib/saliency";
import { NeuronLayer } from "../components/network/static/types";
import type { NetworkState } from "../components/network/static/types";
import { computeLossSlice, localLoss } from "../components/network/lib/lossLandscape";
import { computeLayerHealth } from "../components/network/neuron-health";
import { internalsWarning } from "../components/network/network-internals";

const close = (a: number, b: number, eps = 1e-6) =>
  assert.ok(Math.abs(a - b) < eps, `expected ${a} to be close to ${b}`);

// ─── Activation lab ──────────────────────────────────────────────────────────

test("every activation definition returns finite numbers across the slider range", () => {
  for (const a of ACTIVATIONS) {
    for (let x = -6; x <= 6; x += 0.5) {
      assert.ok(Number.isFinite(a.fn(x)), `${a.key} at ${x}`);
      assert.ok(Number.isFinite(derivative(a.fn, x)), `${a.key} derivative at ${x}`);
    }
  }
});

test("activation derivatives match known values", () => {
  close(derivative(getActivation("relu").fn, 2), 1);
  close(derivative(getActivation("relu").fn, -2), 0);
  close(derivative(getActivation("sigmoid").fn, 0), 0.25, 1e-4);
  close(derivative(getActivation("tanh").fn, 0), 1, 1e-4);
  close(derivative(getActivation("leaky_relu").fn, -1), 0.1, 1e-4);
  close(derivative(getActivation("linear").fn, 3), 1);
});

test("slope notes match the slope, including at ReLU's kink", () => {
  assert.equal(slopeAt(getActivation("relu"), 0), 0);
  assert.match(slopeNote(getActivation("relu"), 0), /learns nothing/);
  assert.match(slopeNote(getActivation("sigmoid"), 6), /flat/);
  assert.match(slopeNote(getActivation("sigmoid"), 0), /steepest/);
  assert.match(slopeNote(getActivation("linear"), 2), /Full-strength/);
});

// ─── QKV and softmax ─────────────────────────────────────────────────────────

test("softmax weights are positive and sum to one; temperature sharpens", () => {
  const cold = softmax([1, 2, 3], 0.5);
  const hot = softmax([1, 2, 3], 2);
  close(cold.reduce((a, b) => a + b, 0), 1, 1e-9);
  close(hot.reduce((a, b) => a + b, 0), 1, 1e-9);
  assert.ok(cold[2] > hot[2], "lower temperature should concentrate weight on the top score");
  assert.ok(hot[0] > cold[0]);
  assert.deepEqual(softmax([5, 5, 5], 1).map((v) => +v.toFixed(6)), [0.333333, 0.333333, 0.333333]);
  close(dot([1, 2], [3, 4]), 11);
});

// ─── Head attention split ────────────────────────────────────────────────────

test("attention split sorts each row's weight by position and sums to one", () => {
  const split = attentionSplit(
    ["a", "b", "c"],
    [
      [0.5, 0.25, 0.25],
      [0.4, 0.6, 0],
      [0.2, 0.3, 0.5],
    ],
  );
  close(split.self, (0.5 + 0.6 + 0.5) / 3);
  close(split.previous, (0.4 + 0.3) / 3);
  close(split.earlier, 0.2 / 3);
  close(split.later, 0.5 / 3);
  close(split.self + split.previous + split.earlier + split.later, 1);
});

test("attention split drops special tokens and rescales the rest", () => {
  const split = attentionSplit(
    ["[CLS]", "a", "b", "[SEP]"],
    [
      [1, 0, 0, 0],
      [0.8, 0.1, 0.1, 0],
      [0, 0.1, 0.3, 0.6],
      [1, 0, 0, 0],
    ],
  );
  close(split.self, (0.5 + 0.75) / 2);
  close(split.later, 0.25);
  close(split.previous, 0.125);
});

// ─── Local loss landscape ────────────────────────────────────────────────────

function makeLayer(size: number, nextSize: number, activation: string, weights: number[][], biases: number[]): NeuronLayer {
  const layer = new NeuronLayer(size, activation, 0, 2);
  layer.weights = weights;
  layer.biases = biases;
  return layer;
}

function xorNetwork(w: number): NetworkState {
  // 2 -> 1 sigmoid with w = [[w],[w]], bias 0. Loss = BCE on XOR truth table.
  // The frontend network keeps a placeholder layer after the output layer.
  const layers = [
    makeLayer(2, 1, "sigmoid", [[w], [w]], [0]),
    new NeuronLayer(1, "sigmoid", 1, 2),
  ];
  const input = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  return { input, layers, initialized: true };
}

const xorData = [
  [0, 0, 0],
  [0, 1, 1],
  [1, 0, 1],
  [1, 1, 0],
];

test("local loss matches binary cross-entropy for a one-weight XOR network", () => {
  const net = xorNetwork(0);
  const loss = localLoss(net, xorData, "xor", null, null)!;
  // All predictions 0.5 → -log(0.5)
  close(loss, Math.log(2), 1e-6);
  const pushed = localLoss(net, xorData, "xor", null, null, {
    layerIndex: 0,
    fromIndex: 0,
    toIndex: 0,
    value: 2,
  })!;
  const manual: NetworkState = {
    input: xorNetwork(0).input,
    layers: [makeLayer(2, 1, "sigmoid", [[2], [0]], [0]), new NeuronLayer(1, "sigmoid", 1, 2)],
    initialized: true,
  };
  close(pushed, localLoss(manual, xorData, "xor", null, null)!, 1e-9);
  assert.ok(pushed !== loss);
});

test("loss slice brackets the current weight, includes the lowest point", () => {
  const net = xorNetwork(0.4);
  const slice = computeLossSlice(net, xorData, "xor", null, null, {
    layerIndex: 0,
    fromIndex: 0,
    toIndex: 0,
    weight: 0.4,
  }, 12)!;
  assert.equal(slice.points.length, 13);
  close(slice.minW, 0.4 - 1.25);
  close(slice.maxW, 0.4 + 1.25);
  assert.ok(slice.points.every((p) => Number.isFinite(p.loss) && p.loss >= 0));
  const minPoint = slice.points.reduce((a, b) => (b.loss < a.loss ? b : a));
  close(slice.lowest.loss, minPoint.loss);
  close(slice.currentLoss, localLoss(net, xorData, "xor", null, null)!, 1e-9);
  assert.ok(slice.points.some((p) => p.loss < slice.currentLoss + 1e-6));
  assert.ok(slice.points.some((p) => p.loss < slice.currentLoss - 1e-6));
});

test("loss slice handles regression targets scaled back by yMean/yStd", () => {
  const layer = makeLayer(1, 1, "linear", [[1]], [0]);
  const net: NetworkState = {
    input: [[2], [3]],
    layers: [layer, new NeuronLayer(1, "linear", 1, 2)],
    initialized: true,
  };
  const data = [
    [2, 14], // scaled target (14 - 10) / 2 = 2 → prediction 2 → zero error
    [3, 16], // scaled target 3 → prediction 3 → zero error
  ];
  close(localLoss(net, data, "auto_mpg", 10, 2)!, 0, 1e-9);
  const slice = computeLossSlice(net, data, "auto_mpg", 10, 2, {
    layerIndex: 0,
    fromIndex: 0,
    toIndex: 0,
    weight: 1,
  })!;
  assert.ok(slice.points.some((p) => p.loss > 0));
});

test("loss slice ignores a drawn digit stored in the network's inputs", () => {
  const first = makeLayer(784, 10, "softmax", Array.from({ length: 784 }, (_, i) => Array.from({ length: 10 }, (_, j) => (i % 10 === j ? 1 : 0))), new Array(10).fill(0));
  const pixels = Array.from({ length: 784 }, (_, i) => (i % 10 === 3 ? 0.05 : 0));
  const row = [...pixels, ...Array.from({ length: 10 }, (_, j) => (j === 3 ? 1 : 0))];
  const layers = [first, new NeuronLayer(10, "softmax", 1, 2)];
  const clean = localLoss({ input: [pixels], layers, initialized: true }, [row], "mnist", null, null)!;
  const drawn = localLoss({ input: [new Array(784).fill(1)], layers, initialized: true }, [row], "mnist", null, null)!;
  close(drawn, clean, 1e-12);
});

// ─── Neuron health ───────────────────────────────────────────────────────────

function healthNetwork(hiddenA: number[][], activation = "relu"): NetworkState {
  const hidden = makeLayer(2, 2, activation, [[1, 0], [0, 1]], [0, 0]);
  hidden.A = hiddenA;
  const out = makeLayer(2, 1, "sigmoid", [[1], [1]], [0]);
  out.A = hiddenA.map(() => [0.5]);
  return { input: [[0, 0]], layers: [hidden, out, new NeuronLayer(1, "sigmoid", 2, 3)], initialized: true };
}

test("neuron health reports hidden ReLU firing rates and counts dead neurons", () => {
  const layers = computeLayerHealth(healthNetwork([[0.5, 0], [0.01, 0], [0, 0], [0.9, 0]]));
  assert.equal(layers.length, 1, "the output layer is left out");
  assert.equal(layers[0].name, "Hidden 1");
  assert.deepEqual(layers[0].rates, [0.75, 0]);
  assert.equal(layers[0].deadCount, 1);
  assert.equal(layers[0].sampleCount, 4);
});

test("neuron health skips other activations and untrained models", () => {
  assert.deepEqual(computeLayerHealth(healthNetwork([[0.5, 0]], "tanh")), []);
  assert.deepEqual(computeLayerHealth(null), []);
  assert.deepEqual(computeLayerHealth({ input: [], layers: [], initialized: false }), []);
});

test("the closed internals row warns about dead neurons and extreme weights only", () => {
  const withWeights = (samples: number[][], w: number) => {
    const net = healthNetwork(samples);
    net.layers[0].weights = [[w, -w], [-w, w]];
    net.layers[1].weights = [[w], [-w]];
    return net;
  };
  const firing = [[0.5, 0.2], [0.1, 0]];
  assert.equal(internalsWarning(withWeights(firing, 0.5)), null);
  assert.equal(internalsWarning(withWeights([[0.5, 0], [0.1, 0]], 0.5)), "1 dead neuron");
  assert.equal(internalsWarning(withWeights([[0, 0]], 3)), "2 dead neurons, very large weights");
  assert.equal(internalsWarning(withWeights(firing, 0.01)), "weights near zero");
  assert.equal(internalsWarning(null), null);
});

// ─── Saliency ────────────────────────────────────────────────────────────────

test("ink importance credits helpful ink, blames harmful ink and ignores blank pixels", () => {
  const HELPS = 5 * 28 + 5;
  const HURTS = 20 * 28 + 20;
  const BLANK = 10 * 28 + 20; // strong weight, but nothing drawn there
  const weights = Array.from({ length: 784 }, (_, i) =>
    Array.from({ length: 10 }, (_, j) => (j !== 3 ? 0 : i === HELPS || i === BLANK ? 2 : i === HURTS ? -2 : 0)),
  );
  const layers = [makeLayer(784, 10, "softmax", weights, new Array(10).fill(0)), new NeuronLayer(10, "softmax", 1, 2)];
  const net: NetworkState = { input: [], layers, initialized: true };
  const pixels = new Array(784).fill(0);
  pixels[HELPS] = 1;
  pixels[HURTS] = 1;

  const importance = computeInkImportance(net, pixels, 3)!;
  assert.ok(importance[HELPS] > 0);
  assert.ok(importance[HURTS] < 0);
  assert.equal(importance[BLANK], 0);
  assert.ok(peakMagnitude(importance) > 0);
  assert.equal(computeInkImportance(net, new Array(10).fill(0), 3), null);
});

// ─── Math steps ──────────────────────────────────────────────────────────────

test("jumping to a traced value opens the step that shows it", () => {
  // Three weight layers: hidden 0, hidden 1, output 2
  assert.equal(stepForValue("forward", "W:1", 3), 1);
  assert.equal(stepForValue("forward", "input", 3), 0);
  assert.equal(stepForValue("calculation", "dZ:2", 3), 0);
  assert.equal(stepForValue("calculation", "dZ:0", 3), 2);
  assert.equal(stepForValue("calculation", "W:2", 3), 1);
  assert.equal(stepForValue("backward", "dW:2", 3), 0);
  assert.equal(stepForValue("backward", "A:1", 3), 0);
  assert.equal(stepForValue("backward", "input", 3), 2);
});

test("each math step points at the layer it works on", () => {
  // Input (0), hidden (1), hidden (2), output (3)
  assert.deepEqual(stepFocus("forward", 0, 3), { weights: 0, columns: [0, 1], target: 1 });
  assert.deepEqual(stepFocus("forward", 2, 3), { weights: 2, columns: [2, 3], target: 3 });
  assert.deepEqual(stepFocus("calculation", 0, 3), { weights: null, columns: [3], target: 3 });
  assert.deepEqual(stepFocus("calculation", 1, 3), { weights: 2, columns: [2, 3], target: 2 });
  assert.deepEqual(stepFocus("calculation", 2, 3), { weights: 1, columns: [1, 2], target: 1 });
  assert.deepEqual(stepFocus("backward", 0, 3), { weights: 2, columns: [2, 3], target: null });
  assert.deepEqual(stepFocus("backward", 2, 3), { weights: 0, columns: [0, 1], target: null });
});

test("only old and new weights sit in the apply half of an update", () => {
  assert.ok(valueInApplyHalf("W:0") && valueInApplyHalf("currentB:1"));
  assert.ok(!valueInApplyHalf("dW:0") && !valueInApplyHalf("input"));
});
