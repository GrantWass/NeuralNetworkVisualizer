import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { Network } from "../components/network/network";
import { SampleVisual } from "../components/network/sample-visual";
import { getSampleOutput } from "../components/network/lib/networkUtils";
import { renderResults } from "../components/network/results";
import { NeuronLayer, type NetworkState } from "../components/network/static/types";

const original = [5.1, 3.5, 1.4, 0.2, 1, 0, 0];
function network(output: number[] | undefined, initialized = true): NetworkState {
  const layers = [new NeuronLayer(4, "relu", 0, 3), new NeuronLayer(4, "softmax", 1, 3), new NeuronLayer(3, "", 2, 3)];
  layers[1].A = output ? [output] : [];
  return { initialized, input: [[0, 0, 0, 0]], layers };
}
function diagram(state: NetworkState) {
  return renderToStaticMarkup(createElement("svg", {}, createElement(Network, {
    SVGWIDTH: 1000, SVGHEIGHT: 500, network: state, dataset: "iris", sampleIndex: 0,
    original, setHoveredConnection: () => {}, setHoveredNode: () => {},
  })));
}
function sample(state: NetworkState) {
  return renderToStaticMarkup(createElement(SampleVisual, {
    dataset: "iris", original, network: state, sampleIndex: 0, yMean: null, yStd: null,
  }));
}

for (const output of [undefined, [], [0, 0, 0], [NaN, 0.5, 0.5], [Infinity, 0, 0], [1], [-0.1, 0.5, 0.6]]) {
  test(`missing or invalid outputs are not predictions: ${JSON.stringify(output)}`, () => {
    const state = network(output);
    assert.equal(getSampleOutput(state, "iris", 0), null);
    assert.doesNotMatch(diagram(state), /0\.0%|✓|Setosa|Versicolor|Virginica/);
    assert.doesNotMatch(sample(state), /33%|0%|✓/);
    assert.match(sample(state), /Actual: Setosa/);
  });
}
test("configuration preview and unavailable samples never show predictions", () => {
  assert.equal(getSampleOutput(network([1, 0, 0], false), "iris", 0), null);
  assert.equal(getSampleOutput(network([1, 0, 0]), "iris", 1), null);
});
test("valid predictions retain genuine zero probabilities and correctness", () => {
  const state = network([1, 0, 0]);
  assert.deepEqual(getSampleOutput(state, "iris", 0), [1, 0, 0]);
  assert.match(diagram(state), /100\.0%/);
  assert.match(diagram(state), /✓/);
  assert.match(sample(state), /100%/);
});
test("unknown or drawn targets never receive correctness marks", () => {
  const result = renderResults({ SVGWIDTH: 1000, SVGHEIGHT: 500, cx: 800, cy: 100,
    dataset: "mnist", ni: 0, activationValue: 1, fontSize: 14, isPredicted: true,
    original: [...Array(784).fill(0), 1, ...Array(9).fill(0)], drawnDigitPresent: true,
  });
  const markup = renderToStaticMarkup(createElement("svg", {}, result));
  assert.doesNotMatch(markup, /✓|#dc2626/);
  assert.match(markup, /100\.0%/);
});
test("normalized regression output is not mislabeled as MPG without its scale", () => {
  assert.equal(renderResults({ SVGWIDTH: 1000, SVGHEIGHT: 500, cx: 800, cy: 100,
    dataset: "auto_mpg", ni: 0, activationValue: 0, fontSize: 14,
  }), null);
  const state = network([0]);
  assert.deepEqual(getSampleOutput(state, "auto_mpg", 0), [0]);
  assert.deepEqual(getSampleOutput(state, "xor", 0), [0]);
});
