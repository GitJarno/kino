// Test the offline Python → JS → WebAssembly bridge on small generated data.
// The browser runtime does not import this file.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { prepare, prepareParallel } from "./prepare.mjs";
import { repackParallel } from "../repack-parallel.mjs";
import { decodeLossless, decodeLosslessStream } from "../../src/learned.js";
import { oracle } from "./oracle.mjs";
const python = process.argv[2] ?? "python3";
const width = 31,
  height = 27;
const source = new Uint8ClampedArray(width * height * 4);
for (let y = 0; y < height; y++)
  for (let x = 0; x < width; x++) {
    const i = 4 * (y * width + x);
    const a = (x + 3 * y) % 4 === 0 ? 0 : 1 + ((x * 13 + y * 19) % 255);
    const value = (31 * x + 17 * y) & 255;
    source[i] = source[i + 1] = source[i + 2] = value;
    if (!a) source[i + 2] = value ^ 255;
    source[i + 3] = a;
  }

const visible = source.slice();
for (let i = 0; i < visible.length; i += 4) if (!visible[i + 3]) visible.fill(0, i, i + 4);
const settings = { python, steps: 48 };
let first;
for (const preserveHidden of [false, true]) {
  const truth = preserveHidden ? source : visible;
  const { data, details } = prepare(source, width, height, { ...settings, preserveHidden });
  assert.equal(details.flags, preserveHidden ? 4 : 2);
  assert.equal(details.wasm, details.oracle);
  const stream = new ReadableStream({
    start(controller) {
      for (let i = 0; i < data.length; i += 37) controller.enqueue(data.subarray(i, i + 37));
      controller.close();
    },
  });
  const a = decodeLossless(data, { width, height }),
    b = oracle(data);
  const c = await decodeLosslessStream(stream, { width, height });
  for (const image of [a, b, c]) assert.deepEqual(image.rgba, truth);
  if (preserveHidden) first = data;
}

const again = prepare(source, width, height, settings);
assert.deepEqual(again.data, first);
const empty = prepare(Uint8Array.of(7, 8, 9, 0), 1, 1, { ...settings, preserveHidden: false });
assert.deepEqual(decodeLossless(empty.data).rgba, Uint8ClampedArray.of(0, 0, 0, 0));
for (const [input, w, h, opts] of [
  [source, 0, height, settings],
  [source, width, height + 1, settings],
  [source, width, height, { ...settings, steps: 0 }],
  [source, width, height, { ...settings, preserveHidden: 1 }],
]) {
  assert.throws(() => prepare(input, w, h, opts), /Invalid KNL3 input/);
}
const opaque = source.slice();
for (let i = 3; i < opaque.length; i += 4) opaque[i] = 255;
const legacy = prepare(opaque, width, height, { ...settings, preserveHidden: false });
const repacked = repackParallel(legacy.data);
const direct = prepareParallel(opaque, width, height, settings);
assert.deepEqual(direct.data, repacked.data);
assert.deepEqual(direct.details.cuts, repacked.info.cuts);
assert.equal(direct.details.profile, "KNL4");
assert.equal(direct.details.repackMs, 0);
assert.equal(direct.details.sha256, createHash("sha256").update(direct.data).digest("hex"));
for (const key of ["source", "params", "flags", "wasm", "oracle"])
  assert.equal(direct.details[key], legacy.details[key]);
assert.throws(() => prepareParallel(source, width, height, settings), /three-plane fit/);

console.log("Offline round trip, hidden colors, empty foreground, deterministic repeat and argument guards passed");
