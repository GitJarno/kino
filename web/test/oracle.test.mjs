import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { encode } from "../scripts/knl3/encode.mjs";
import { oracle } from "../scripts/knl3/oracle.mjs";
import { decodeLossless } from "../src/learned.js";

const encoder = new WebAssembly.Module(readFileSync(new URL("../scripts/knl3/encode.wasm", import.meta.url)));

// Fully positive first activations and all sign combinations of the two
// extreme weights bring the paired dot products close to their limits.
// Set the biases so that even a unit carry can cross a shift boundary.
function model(flags, varying) {
  const phase = Buffer.alloc(4, varying ? 255 : 0);
  const blocks = [phase];
  for (let ch = flags & 1; ch < (flags & 2 ? 2 : 4); ch++) {
    const signed = 25 + 8 * Math.max(0, ch - 1) + 2 * (ch > 1);
    const features = signed + 3 + 2 * (ch > 1) + 2 * (ch > 0 && !(flags & 1));
    const input = Buffer.alloc(16 * (features + signed + 4));
    const b0 = Buffer.alloc(32), weights = Buffer.alloc(256), b1 = Buffer.alloc(64);
    const output = Buffer.alloc(72);
    if (varying) {
      for (let j = 0; j < input.length; j++) input[j] = (j ^ (j >> 6)) & 1 ? 127 : 128;
    }
    for (let j = 0; j < 16; j++) {
      b0.writeInt16LE(varying && j % 3 === 0 ? -32768 : 32767, 2 * j);
      const weight = varying ? j - 8 : [-128, -128, 127, 127, -128, 127, 127, -128][j % 8];
      weights.fill(weight, 16 * j, 16 * (j + 1));
      const boundary = 256 * (j + 1) - (j % 4 < 2 ? 1 : 0);
      let bias = boundary - 16 * weight * 32767;
      if (varying) {
        bias = 127;
        if (j === 14) bias = 2147483647;
        if (j === 15) bias = -2147483648;
      }
      b1.writeInt32LE(bias, 4 * j);
      const scale = j >= 14 ? 1 : 99;
      output.writeInt16LE(varying ? j * 7 - 47 : (j & 1 ? -2047 : 2047), 2 * j);
      output.writeInt16LE(varying ? scale : 2047, 32 + 2 * j);
    }
    blocks.push(input, b0, weights, b1, output);
  }
  return Buffer.concat(blocks);
}

for (const varying of [false, true]) {
  const scenario = varying ? "signed table entries and bias wrapping" : "maximum hidden activations";
  test("scalar decoding agrees at " + scenario, () => {
    const w = 17, h = 13;
    for (const flags of [0, 1, 2, 3, 4, 6]) {
      const pixels = Buffer.alloc(4 * w * h);
      for (let j = 0; j < pixels.length; j += 4) {
        const v = (j * 41) & 255;
        pixels[j] = v;
        pixels[j + 1] = flags & 2 ? v : 255 - v;
        pixels[j + 2] = flags & 2 ? v : v ^ 128;
        pixels[j + 3] = flags & 1 ? 255 : v + 1;
      }
      const data = encode(encoder, pixels, w, h, flags, model(flags, varying));
      assert.deepEqual(Buffer.from(oracle(data).rgba), pixels);
      assert.deepEqual(Buffer.from(decodeLossless(data).rgba), pixels);
    }
  });
}
