import assert from "node:assert/strict";
import { afterEach, beforeEach, test } from "node:test";
import useStore from "../components/network/lib/store";

const initialState = useStore.getInitialState();
const originalFetch = globalThis.fetch;
beforeEach(() => useStore.setState(initialState, true));
afterEach(() => { globalThis.fetch = originalFetch; });

function assertPreview() {
  const { network, hiddenLayers, activations } = useStore.getState();
  assert.deepEqual(network?.layers.slice(1, -1).map(layer => layer.size), hiddenLayers);
  assert.deepEqual(network?.layers.slice(1, -1).map(layer => layer.activation), activations);
}

test("architecture edits persist and the preview uses each hidden layer's activation", () => {
  const store = useStore.getState();
  store.initModelFrontend();
  store.addHiddenLayer();
  assert.deepEqual(useStore.getState().hiddenLayers, [4, 4, 4]);
  store.updateHiddenLayer(0, 6);
  store.updateActivation(0, "sigmoid");
  store.updateActivation(1, "tanh");
  assert.deepEqual(useStore.getState().hiddenLayers, [6, 4, 4]);
  assert.deepEqual(useStore.getState().activations, ["sigmoid", "tanh", "relu"]);
  assertPreview();
  store.removeHiddenLayer();
  store.removeHiddenLayer();
  store.removeHiddenLayer();
  assert.deepEqual(useStore.getState().hiddenLayers, [6]);
  assertPreview();
});

test("dataset defaults survive preview rebuilding and subsequent edits", () => {
  const store = useStore.getState();
  store.handleDatasetChange("mnist");
  assert.deepEqual(useStore.getState().hiddenLayers, [12, 10]);
  assert.equal(useStore.getState().learningRate, 0.05);
  assertPreview();
  store.updateHiddenLayer(1, 32);
  assert.deepEqual(useStore.getState().hiddenLayers, [12, 32]);
  store.handleDatasetChange("xor");
  assert.deepEqual(useStore.getState().activations, ["tanh", "tanh"]);
  assert.equal(useStore.getState().learningRate, 0.3);
  assertPreview();
});

test("slow session cleanup cannot overwrite newer edits or a new session", async () => {
  let finish!: (response: Response) => void;
  globalThis.fetch = () => new Promise(resolve => { finish = resolve; });
  useStore.setState({ sessionId: "old", epoch: 9, sampleIndex: 25, runModel: true });
  const cleanup = useStore.getState().clearSessionAndReset();
  assert.equal(useStore.getState().sessionId, null);
  assert.equal(useStore.getState().epoch, 0);
  assert.equal(useStore.getState().sampleIndex, 0);
  assert.equal(useStore.getState().runModel, false);
  useStore.getState().handleDatasetChange("mnist");
  useStore.getState().updateHiddenLayer(0, 24);
  useStore.setState({ sessionId: "new", epoch: 1 });
  finish(Response.json({}));
  await cleanup;
  assert.deepEqual(useStore.getState().hiddenLayers, [24, 10]);
  assert.equal(useStore.getState().sessionId, "new");
  assert.equal(useStore.getState().epoch, 1);
  assertPreview();
});

test("initialization sends the edited configuration and ignores obsolete responses", async () => {
  let finish!: (response: Response) => void;
  const requests: { url: string; body?: string }[] = [];
  globalThis.fetch = async (url, init) => {
    requests.push({ url: String(url), body: init?.body as string });
    if (String(url).endsWith("/init_model")) return new Promise(resolve => { finish = resolve; });
    return Response.json({});
  };
  const store = useStore.getState();
  store.updateHiddenLayer(0, 6);
  store.updateActivation(0, "tanh");
  const initializing = store.initModel();
  await store.initModel(); // A second click must not create another session.
  assert.equal(requests.length, 1);
  assert.deepEqual(JSON.parse(requests[0].body!), {
    layer_sizes: [6, 4], activations: ["tanh", "relu"], dataset: initialState.dataset,
  });
  store.handleDatasetChange("mnist");
  finish(Response.json({ session_id: "obsolete" }));
  await initializing;
  assert.equal(useStore.getState().sessionId, null);
  assert.deepEqual(useStore.getState().hiddenLayers, [12, 10]);
  assert.equal(useStore.getState().isInitializing, false);
  assert.ok(requests.some(request => request.url.includes("clear_session?session_id=obsolete")));
  assertPreview();
});

for (const operation of ["setWeight", "predictDigit"] as const) {
  for (const status of [200, 404, "failure"] as const) {
    test(`${operation} ignores obsolete ${status} responses after changing models`, async () => {
      let finish!: (response: Response) => void;
      let fail!: (error: Error) => void;
      globalThis.fetch = async (url) => {
        if (String(url).includes(operation === "setWeight" ? "/set_weights" : "/predict")) {
          return new Promise((resolve, reject) => { finish = resolve; fail = reject; });
        }
        return Response.json({});
      };
      const store = useStore.getState();
      store.initModelFrontend();
      useStore.setState({ sessionId: "old" });
      const pending = operation === "setWeight" ? store.setWeight(0, 0, 0, 0.5) : store.predictDigit(Array(784).fill(0));
      store.handleDatasetChange("xor");
      useStore.setState({ sessionId: "new" });
      const newNetwork = useStore.getState().network;
      if (status === "failure") fail(new Error("late network error"));
      else finish(Response.json(status === 200
        ? { layers: [], predicted_class: 7, confidences: [1] }
        : { detail: "old session expired" }, { status }));
      await pending;
      assert.equal(useStore.getState().sessionId, "new");
      assert.equal(useStore.getState().network, newNetwork);
      assert.equal(useStore.getState().drawnDigitPrediction, null);
    });
  }
}

test("leaderboard submission sends only the session and username", async () => {
  let submitted: unknown;
  globalThis.fetch = async (_url, init) => {
    submitted = JSON.parse(init?.body as string);
    return Response.json({ accepted: true, rank: 1, entries: [] });
  };
  useStore.setState({ sessionId: "verified-session", submittableScore: 99, epoch: 100 });
  await useStore.getState().submitLeaderboardScore("learner");
  assert.deepEqual(submitted, { session_id: "verified-session", username: "learner" });
});

test("ownership conflicts return a message for the submission form", async () => {
  globalThis.fetch = async () => Response.json({ detail: "Name already taken. Choose a new name for this training session." }, { status: 409 });
  useStore.setState({ sessionId: "other-session", submittableScore: 99, epoch: 100 });
  const result = await useStore.getState().submitLeaderboardScore("taken");
  assert.equal(result?.accepted, false);
  assert.equal(result?.error, "Name already taken. Choose a new name for this training session.");
});
