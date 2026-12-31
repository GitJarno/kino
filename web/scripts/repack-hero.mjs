// Encode a sparse map of absolute sRGB pixel replacements. The caller
// selects pixels offline. Every transmitted byte counts toward the result.
import assert from "node:assert/strict";
import { readHeader, separate, repairMagic } from "../src/hero-corrections.js";
import { heroMetadata } from "./build-hero.mjs";

export function repairHero(original, rgb, indices) {
  const { width, height } = heroMetadata(original);
  assert(!readHeader(original).repaired);
  assert(rgb instanceof Uint8Array && rgb.length === width * height * 3);
  assert(indices.length >= 1 && indices.length <= 16384);
  const runs = [];
  let previous = -1;
  for (const pixel of indices) {
    assert(Number.isSafeInteger(pixel) && pixel > previous && pixel < width * height, "unsorted or invalid pixel");
    const last = runs.at(-1);
    if (!last || pixel !== previous + 1 || pixel % width === 0 || last.n === 256)
      runs.push({ first: pixel, n: 1 });
    else last.n++;
    previous = pixel;
  }
  assert(runs.length <= 2048, "too many repair runs");
  const extra = runs.length * 4 + indices.length * 3;
  const bytes = Buffer.alloc(original.length + extra);
  bytes.set(original);
  bytes.set(repairMagic);
  let pos = original.length;
  for (const { first, n } of runs) {
    bytes.writeUInt32LE(first + (n - 1) * 16777216, pos);
    bytes.set(rgb.subarray(3 * first, 3 * (first + n)), pos + 4);
    pos += 4 + 3 * n;
  }
  const verified = separate(bytes);
  assert.equal(pos, bytes.length);
  assert(Buffer.from(verified.base).equals(original));
  assert.equal(verified.patches.runs.length, runs.length);
  const meta = heroMetadata(bytes);
  return { bytes, meta, runs: runs.length, pixels: indices.length, extra };
}
