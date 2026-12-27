import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, test } from "node:test";
import { EXERCISES } from "../app/teach/exercises";
import { hasSetup, parseSetup, setupPath } from "../components/network/lib/setupLink";
import useStore from "../components/network/lib/store";

const initialState = useStore.getInitialState();
const originalFetch = globalThis.fetch;
beforeEach(() => useStore.setState(initialState, true));
afterEach(() => { globalThis.fetch = originalFetch; });

const query = (path: string) => path.slice(path.indexOf("?"));

test("a setup survives the trip through a link", () => {
  const setup = {
    dataset: "mnist", hiddenLayers: [128, 1, 32], activations: ["relu", "linear", "tanh"],
    learningRate: 0.07, epochs: 999,
  };
  assert.deepEqual(parseSetup(query(setupPath(setup))), setup);
});

test("every exercise on the teach page opens exactly the network it describes", () => {
  for (const { setups } of EXERCISES) {
    for (const { setup } of setups) assert.deepEqual(parseSetup(query(setupPath(setup))), setup);
  }
});

test("a link without a known dataset is not a setup", () => {
  for (const search of ["", "?utm_source=x", "?data=", "?data=cifar", "?data=__proto__", "?layers=4&act=relu"]) {
    assert.equal(parseSetup(search), null);
    assert.equal(hasSetup(search), false);
  }
});

test("out-of-range values fall back to the dataset's defaults", () => {
  const defaults = {
    dataset: "xor", hiddenLayers: [4, 4], activations: ["tanh", "tanh"], learningRate: 0.3, epochs: 1,
  };
  assert.deepEqual(parseSetup("?data=xor"), defaults);
  for (const layers of ["7", "0", "-1", "4-4-4-4", "4-", "2.5", "1e1", "abc", "4-99999"]) {
    assert.deepEqual(parseSetup(`?data=xor&layers=${layers}`), defaults, layers);
  }
  for (const lr of ["0", "-1", "2", "NaN", "Infinity"]) {
    assert.equal(parseSetup(`?data=xor&lr=${lr}`)?.learningRate, 0.3, lr);
  }
  for (const epochs of ["0", "1000", "-5", "x"]) {
    assert.equal(parseSetup(`?data=xor&epochs=${epochs}`)?.epochs, 1, epochs);
  }
  assert.deepEqual(parseSetup("?data=iris&layers=3-2&act=softmax-sigmoid")?.activations, ["relu", "sigmoid"]);
  assert.deepEqual(parseSetup("?data=iris&layers=3-2&act=tanh")?.activations, ["tanh", "relu"]);
});

test("opening a setup replaces the old model and previews the new one", () => {
  const cleared: string[] = [];
  globalThis.fetch = async (url) => { cleared.push(String(url)); return new Response("{}"); };
  useStore.setState({ sessionId: "old", epoch: 40, losses: [1] });
  useStore.getState().applySetup(parseSetup("?data=xor&layers=3&act=linear&lr=0.2&epochs=250")!);
  const state = useStore.getState();
  assert.deepEqual(state.network?.layers.map((l) => l.size), [2, 3, 1]);
  assert.equal(state.network?.layers[1].activation, "linear");
  assert.deepEqual([state.learningRate, state.trainingEpochs], [0.2, 250]);
  assert.deepEqual([state.sessionId, state.epoch, state.losses], [null, 0, []]);
  assert.match(cleared[0], /session_id=old/);
});

test("editing one network never changes the dataset defaults", () => {
  const store = useStore.getState();
  store.handleDatasetChange("xor");
  store.updateHiddenLayer(0, 2);
  store.updateActivation(0, "relu");
  store.handleDatasetChange("xor");
  assert.deepEqual(useStore.getState().hiddenLayers, [4, 4]);
  assert.deepEqual(useStore.getState().activations, ["tanh", "tanh"]);
});

test("the worksheet page never shows an exercise's answers", () => {
  const page = readFileSync(new URL("../app/teach/worksheet/page.tsx", import.meta.url), "utf8");
  assert.doesNotMatch(page, /exercise\.(expect|why)/);
});
