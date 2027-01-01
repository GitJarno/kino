import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { encode } from "../scripts/knl3/encode.mjs";
import { oracle } from "../scripts/knl3/oracle.mjs";

test("entropy table selection preserves the original merge order and bytes", () => {
  // Eight strips of decreasing noise. This grayscale predictor activates
  // 140 contexts, forcing merges above the 96-table limit before the
  // encoder can choose whether each remaining merge saves space.
  let seed = 123;
  function sample() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed >>> 24;
  }
  const width = 256, height = 128, rgba = Buffer.alloc(4 * width * height, 255);
  for (let i = 0; i < rgba.length; i += 4) {
    const strip = Math.floor(i / (4 * width * 16));
    rgba[i] = rgba[i + 1] = rgba[i + 2] = sample() >> strip;
  }

  const params = Buffer.alloc(1340);
  params.writeUInt16LE(28871, 0);
  params.writeUInt16LE(25000, 2);
  const middle = 4 + 16 * 57 + 32;
  for (let i = 0; i < 16 * 57; i++) params[4 + i] = (sample() - 128) >> 1;
  for (let i = 0; i < 16 * 16; i++) params[middle + i] = (sample() - 128) >> 1;
  for (let i = 0; i < 32; i++) params.writeInt16LE(2 * (sample() - 128), params.length - 72 + 2 * i);

  const kernel = new WebAssembly.Module(readFileSync(new URL("../scripts/knl3/encode.wasm", import.meta.url)));
  const data = encode(kernel, rgba, width, height, 3, params);
  assert.equal(data[9], 4);
  assert.equal(createHash("sha256").update(data).digest("hex"),
    "f87ea94b1fa935ae66cf6b084fcc251011a8b1216072e70a3c3e5df3156d9fc8");
  assert.deepEqual(Buffer.from(oracle(data).rgba), rgba);
});
