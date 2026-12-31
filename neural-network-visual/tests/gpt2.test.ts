import assert from "node:assert/strict";
import { test } from "node:test";
import { GPT2_SIZES, gpt2Parameters } from "../lib/gpt2";

test("gpt2Parameters matches the released models", () => {
  assert.deepEqual(
    GPT2_SIZES.map((size) => gpt2Parameters(size).total),
    [124_439_808, 354_823_168, 774_030_080, 1_557_611_200],
  );
});
