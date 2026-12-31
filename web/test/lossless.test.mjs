import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { encodeLossless } from "../src/encode-lossless.js";
import { decodeLossless, decodeLosslessStream } from "../src/lossless.js";
import { checksum } from "../src/lossless-shared.js";
import { displayLossless } from "../src/display-lossless.js";

const next = seed => () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed >>> 24;
};
const w = 67, h = 47;
const pattern = Uint8Array.from({ length: 4 * w * h }, (_, j) => {
  const x = (j >>> 2) % w, y = Math.floor(j / (4 * w));
  return [x * 5, y * 7, (x ^ y) * 11, x % 9 < 2 ? 0 : y % 5 ? 255 : x * 17][j & 3];
});

function streamOf(bytes, size = 1) {
  let i = 0;
  return new ReadableStream({
    pull(c) {
      if (i >= bytes.length) c.close();
      else { c.enqueue(bytes.subarray(i, i + size)); i += size; }
    },
  });
}

test("independent KNL1 vector preserves hidden RGB and odd borders", () => {
  const base = ext => new URL("../../tests/vectors/web/knl1_67x47." + ext, import.meta.url);
  const bytes = encodeLossless(pattern, w, h);
  if (process.env.KINO_BLESS === "1") {
    writeFileSync(base("kino"), bytes);
    writeFileSync(base("rgba"), pattern);
  }
  assert.deepEqual(bytes, new Uint8Array(readFileSync(base("kino"))));
  assert.deepEqual(pattern, new Uint8Array(readFileSync(base("rgba"))));
  assert.deepEqual(decodeLossless(bytes), { width: w, height: h, rgba: new Uint8ClampedArray(pattern) });
});

test("random, uniform, grayscale, alpha and multiple groups round trip exactly", async () => {
  const random = next(42);
  for (const [width, height] of [[1, 1], [1, 8192], [8192, 1], [127, 65], [389, 54], [256, 200]]) {
    for (const mode of ["color", "gray", "transparent", "opaque", "white"]) {
      const px = Uint8Array.from({ length: width * height * 4 }, random);
      for (let i = 0; i < px.length; i += 4) {
        if (mode === "gray") px[i + 1] = px[i + 2] = px[i];
        if (mode === "white") px.fill(255, i, i + 4);
        if (mode === "opaque") px[i + 3] = 255;
        if (mode === "transparent") px[i + 3] = 0;
      }
      for (const preserveHidden of [true, false]) {
        const input = px.slice();
        const bytes = encodeLossless(input, width, height, { preserveHidden, search: height < 100 });
        assert.deepEqual(input, px, "input changed");
        const expected = new Uint8ClampedArray(px);
        if (!preserveHidden) {
          for (let i = 0; i < expected.length; i += 4) if (!expected[i + 3]) expected.fill(0, i, i + 3);
        }
        assert.deepEqual(decodeLossless(bytes).rgba, expected);
        const stream = streamOf(bytes, 1501);
        assert.deepEqual((await decodeLosslessStream(stream)).rgba, expected);
        assert(!stream.locked);
      }
    }
  }
});

test("split headers, model tables, words and unaligned views", async () => {
  const wire = encodeLossless(pattern, w, h, { preserveHidden: false });
  const shifted = new Uint8Array(wire.length + 3);
  shifted.set(wire, 1);
  const padded = shifted.subarray(1, wire.length + 1);
  assert.deepEqual(await decodeLosslessStream(streamOf(padded)), decodeLossless(wire));
  assert.deepEqual(decodeLossless(padded), decodeLossless(wire));
  for (const step of [2, 19, 20, 21, 130, 1024, 10240]) {
    assert.deepEqual(await decodeLosslessStream(streamOf(wire, step)), decodeLossless(wire));
  }
});

test("invalid header, context, model, state and checksum fail closed", async () => {
  const wire = encodeLossless(pattern, w, h);
  const header = new DataView(wire.buffer).getUint16(10, true);
  let models = 20;
  for (let n = 0; n < 648;) n += (wire[models++] >> 5) + 1;
  for (const [pos, value, len] of [
    [0, 0, 1], [4, 0, 2], [6, 8193, 2], [8, 64, 1], [9, 0, 1], [9, 33, 1],
    [10, 0, 2], [10, header - 1, 2], [12, 0xffffffff, 4], [models, 0, 4], [models, 1 << 28, 4],
    [header, 0, 4], [header, 9, 4], [header, 0xfffffffe, 4], [header + 4, 0, 4],
  ]) {
    const broken = wire.slice(), view = new DataView(broken.buffer);
    view["setUint" + len * 8](pos, value, true);
    view.setUint32(16, checksum(broken), true);
    assert.throws(() => decodeLossless(broken), /KNL1/, String(pos));
  }
  for (const i of [0, 1, 16, 19, 20, header, header + 6, wire.length - 1]) {
    await assert.rejects(decodeLosslessStream(streamOf(wire.subarray(0, i), 512)), /KNL1/);
  }
  const bad = wire.slice();
  bad[17] ^= 16;
  assert.throws(() => decodeLossless(bad), /KNL1/);
  assert.throws(() => decodeLossless(new Uint8Array([...wire, 0])), /KNL1/);
  assert.throws(() => encodeLossless(pattern, w, h + 1), /KNL1/);
  assert.throws(() => encodeLossless(pattern, -1, 0), /KNL1/);
  assert.throws(() => encodeLossless(pattern, 8192, 8192), /KNL1/);
  assert.throws(() => encodeLossless(pattern, w, h, { preserveHidden: 0 }), /KNL1/);
});

test("bad streams cancel their upstream reader and release their lock", async () => {
  let cancelled = false;
  const stream = new ReadableStream({
    start(c) { c.enqueue(new Uint8Array(20)); },
    cancel() { cancelled = true; },
  });
  await assert.rejects(decodeLosslessStream(stream), /KNL1/);
  assert(cancelled && !stream.locked);
});

test("an aborted image never replaces a newer one with the fallback", async () => {
  const ac = new AbortController();
  ac.abort(new Error("superseded"));
  await assert.rejects(displayLossless({ width: 1, height: 1 }, "data:,", "other.avif",
    { signal: ac.signal }), /superseded/);
});

test("reject surprising dimensions and impossible groups before waiting for a body", async () => {
  const valid = encodeLossless(pattern, w, h);
  const bytes = valid.slice();
  const view = new DataView(bytes.buffer);
  const offset = view.getUint16(10, true);
  view.setUint16(4, 8192, true);
  view.setUint16(6, 1024, true);
  view.setUint32(12, 8192 + 16 * 8388608, true);
  view.setUint32(offset, 131082, true);
  for (const [cut, expected] of [[20, { width: w, height: h }], [offset + 8, undefined]]) {
    let cancelled = false;
    const stream = new ReadableStream({
      start(c) { c.enqueue(bytes.subarray(0, cut)); },
      cancel() { cancelled = true; },
    });
    await assert.rejects(decodeLosslessStream(stream, expected), /KNL1/);
    assert(cancelled && !stream.locked);
  }
  assert.deepEqual(await decodeLosslessStream(streamOf(valid, 20), { width: w, height: h }), decodeLossless(valid));
});

test("incremental checksum agrees with an independent byte-at-a-time implementation", () => {
  for (const length of [20, 3800, 3820, 8192, 131080, 512071]) {
    const data = Uint8Array.from({ length }, (_, i) => (i & 65535) ? 255 : 0);
    let a = 1, b = 0;
    for (let i = 0; i < length; i++) {
      if (i >= 16 && i < 20) continue;
      a = (a + data[i]) % 65521;
      b = (b + a) % 65521;
    }
    const expected = (a + b * 65536) >>> 0;
    assert.equal(checksum(data), expected);
    let value = checksum(data.subarray(0, 20));
    for (let i = 20; i < length; i += 567) value = checksum(data.subarray(i, i + 567), value);
    assert.equal(value, expected);
  }
});
