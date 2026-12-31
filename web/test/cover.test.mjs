import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { encode } from "../scripts/knl3/encode.mjs";
import { coverRect, coverVariant } from "../scripts/repack-cover.mjs";
import { MODEL } from "../src/knl4-framing.js";
import { decodeParallel } from "../src/parallel.js";

const view = (width, height) => ({ width, height });
const encoder = new WebAssembly.Module(readFileSync(new URL("../scripts/knl3/encode.wasm", import.meta.url)));
const width = 67, height = 47;
const pixels = Buffer.alloc(width * height * 4, 255);
for (let i = 0; i < pixels.length; i++) if (i % 4 !== 3) pixels[i] = (i * 13 + (i >>> 4)) & 255;
const params = Buffer.alloc(MODEL);
params.writeUInt16LE(27487, 2);
const original = encode(encoder, pixels, width, height, 1, params);

test("only clipped symmetric pairs are removed, with room for a resampling guard", () => {
  const box = view(1440, 367);
  assert.deepEqual(coverRect(1440, 480, box), { left: 0, top: 56, width: 1440, height: 368 });
  assert.deepEqual(coverRect(1440, 480, box, 2), { left: 0, top: 54, width: 1440, height: 372 });
  for (const w of [1, 2, 35, 44, 80, 1440, 16384]) for (const h of [1, 2, 30, 47, 300, 16384]) {
    const r = coverRect(width, height, view(w, h));
    assert.equal(r.left * 2 + r.width, width);
    assert.equal(r.top * 2 + r.height, height);
    assert.equal(r.left * r.top, 0);
    const scale = Math.max(w / width, h / height);
    assert.equal(Math.max(w / r.width, h / r.height), scale);
    assert(r.height >= 4);
    if (r.left > 0) assert(w / (r.width - 2) > scale || r.width < 3);
    if (r.top > 0) assert(h / (r.height - 2) > scale || r.height < 6);
  }
});

test("both axes retain precisely the source samples and the same model", () => {
  for (const slot of [view(42, 17), view(17, 42), view(width, height)]) {
    const padded = Buffer.concat([Buffer.of(1), original]);
    const { manifest: { crop }, parallel, single } = coverVariant(padded.subarray(1), slot);
    const { rgba } = decodeParallel(parallel, crop);
    assert.deepEqual(Buffer.from(single.subarray(20, 20 + MODEL)), params);
    for (let y = 0; y < crop.height; y++) {
      const start = 4 * (width * (y + crop.top) + crop.left), stride = 4 * crop.width;
      assert.deepEqual(Buffer.from(rgba.subarray(y * stride, (y + 1) * stride)),
        pixels.subarray(start, start + stride));
    }
    if (!crop.top && !crop.left) assert.deepEqual(Buffer.from(single), Buffer.from(original));
  }
});

test("invalid sources, geometry and padding are rejected", () => {
  for (const slot of [view(2.5, 3), view(0, 2), view(1, 16385), view(1, NaN)])
    assert.throws(() => coverVariant(original, slot));
  for (const guard of [-1, 8193, true, Infinity])
    assert.throws(() => coverVariant(original, view(1, 1), guard));
  assert.throws(() => coverVariant(original.subarray(0, -1), view(2, 7)));
  const other = original.slice();
  other[8] = 3;
  assert.throws(() => coverVariant(other, view(2, 7)), /three-plane/);
});
