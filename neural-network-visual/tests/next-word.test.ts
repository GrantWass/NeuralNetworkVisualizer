import assert from "node:assert/strict";
import { test } from "node:test";
import { averageHeads, HIDDEN_NEXT_IDS, normalizeSentence, tokenLabel, topNextIds, unpackAttention } from "../lib/nextWord";

test("typed sentences lose stray spaces, and blank input becomes empty", () => {
  assert.equal(normalizeSentence("  The   cat \n sat "), "The cat sat");
  assert.equal(normalizeSentence(" \t\n "), "");
});

test("next-token probabilities use only the last position and cover the whole vocabulary", () => {
  // Two positions, vocabulary of 4. The first position must be ignored.
  const logits = [99, 0, 0, 0, Math.log(1), Math.log(4), Math.log(2), Math.log(3)];
  const top = topNextIds(logits, 4, 3);
  assert.deepEqual(top.map((t) => t.id), [1, 3, 2]);
  [0.4, 0.3, 0.2].forEach((p, i) => assert.ok(Math.abs(top[i].prob - p) < 1e-9));
});

test("skipped tokens are left out without inflating the others, and large logits stay finite", () => {
  const top = topNextIds([1000, 1000, 1000, 1000], 4, 4, [2]);
  assert.deepEqual(top.map((t) => t.id), [0, 1, 3]);
  top.forEach((t) => assert.equal(t.prob, 0.25));
});

test("line breaks and the end marker are never offered as next words", () => {
  const logits = new Array(50257).fill(0);
  for (const id of [198, 628, 50256]) logits[id] = 20;
  const top = topNextIds(logits, 50257, 8, HIDDEN_NEXT_IDS);
  assert.equal(top.length, 8);
  assert.ok(top.every((t) => ![198, 628, 50256].includes(t.id)));
});

test("attention unpacks as [head][from][to] and averages across heads", () => {
  const heads = unpackAttention([1, 0, 0.25, 0.75, 1, 0, 0.75, 0.25], 2, 2);
  assert.deepEqual(heads, [[[1, 0], [0.25, 0.75]], [[1, 0], [0.75, 0.25]]]);
  assert.deepEqual(averageHeads(heads), [[1, 0], [0.5, 0.5]]);
});

test("token labels show which pieces join the previous word", () => {
  assert.equal(tokenLabel(" dog"), "dog");
  assert.equal(tokenLabel("The"), "The");
  assert.equal(tokenLabel("ing", " walk"), "-ing");
  assert.equal(tokenLabel("The", "\n"), "The");
  assert.equal(tokenLabel("'t", " didn"), "'t");
  assert.equal(tokenLabel(".", " end"), ".");
  assert.equal(tokenLabel("\n"), "↵ new line");
  assert.equal(tokenLabel("\uFFFD"), "part of a symbol");
});
