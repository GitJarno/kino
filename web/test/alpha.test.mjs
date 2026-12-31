import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { checksum } from "../src/lossless-shared.js";
import { encodeAlpha, splitWebP } from "../src/encode-alpha.js";
import { toWebP, toWebPStream } from "../src/alpha.js";
import { bitmap } from "../src/native-image.js";
import { decodeLossless } from "kino-web-sdk/lossless";
import { decodeAlphaMask } from "kino-web-sdk/alpha";
import { encodeAlphaMask } from "kino-web-sdk/encode-alpha";

const vector = file => new Uint8Array(readFileSync(new URL("../../tests/vectors/web/" + file, import.meta.url)));
const original = vector("kna1_67x47.bin"), bytes = vector("kna1_67x47.kino");
const alpha = vector("knl1_67x47.rgba").filter((_, i) => i % 4 === 3);
const dimensions = { width: 67, height: 47 };

function stream(data, step) {
  let n = 0;
  return new ReadableStream({
    pull(c) {
      if (n >= data.length) c.close();
      else {
        c.enqueue(data.subarray(n, n + step));
        n += step;
      }
    },
  });
}

test("KNA1 conformance preserves a real VP8 frame and recreates the exact odd-size alpha plane", async () => {
  const built = encodeAlpha(original, alpha);
  assert.deepEqual(built, bytes);
  const wrapped = toWebP(bytes, dimensions);
  assert.deepEqual(splitWebP(wrapped).frame, splitWebP(original).frame);
  assert.equal(splitWebP(wrapped).alphaBytes, 1 + alpha.length);
  assert.equal(wrapped[38], 0);
  assert.deepEqual(wrapped.subarray(39, 39 + alpha.length), alpha);
  assert.deepEqual(encodeAlpha(wrapped, alpha), bytes);
  const padded = new Uint8Array(bytes.length + 5);
  padded.set(bytes, 3);
  assert.deepEqual(toWebP(padded.subarray(3, -2)), wrapped);
  for (const step of [1, 2, 19, 20, 21, bytes.length - 1, bytes.length, bytes.length + 1]) {
    const input = stream(bytes, step);
    assert.deepEqual(await toWebPStream(input, dimensions), wrapped);
    assert(!input.locked);
  }
});

test("reject truncated, unscaled-dimension mismatch, non-key frame and corrupt payloads", async () => {
  const frame = 20 + new DataView(bytes.buffer).getUint32(8, true);
  for (const offset of [0, 4, 6, 8, 12, 20, 22, frame, frame + 3, frame + 6, frame + 8]) {
    const bad = bytes.slice();
    bad[offset] ^= 1;
    new DataView(bad.buffer).setUint32(16, checksum(bad), true);
    assert.throws(() => toWebP(bad));
    await assert.rejects(toWebPStream(stream(bad, 100)));
  }
  const bad = bytes.slice();
  bad[bad.length - 1] ^= 1;
  for (const data of [bad, bytes.subarray(0, 18), bytes.subarray(0, frame), bytes.subarray(0, -1),
    Uint8Array.of(...bytes, 0)]) {
    assert.throws(() => toWebP(data));
    await assert.rejects(toWebPStream(stream(data, 20)));
  }
  const invalid = { ...dimensions, height: 1 };
  assert.throws(() => toWebP(bytes, invalid));
  let cancelled = false;
  const input = new ReadableStream({
    start(c) { c.enqueue(bytes.slice(0, 20)); },
    cancel() { cancelled = true; },
  });
  await assert.rejects(toWebPStream(input, invalid));
  assert(cancelled && !input.locked);
});

test("refuse extra WebP chunks, animation, color management and bad RIFF sizes", () => {
  for (const offset of [0, 4, 8, 12, 16, 20, 21, 24, 26, 27, 29, 30, 34, 38]) {
    const bad = original.slice();
    bad[offset] ^= offset === 38 ? 2 : 1;
    assert.throws(() => splitWebP(bad), String(offset));
  }
  const extra = Uint8Array.of(...original, ...new Uint8Array(8));
  new DataView(extra.buffer).setUint32(4, extra.length - 8, true);
  assert.throws(() => splitWebP(extra));
  assert.throws(() => encodeAlpha(original, alpha.subarray(1)));
  for (const preprocessing of [0x10, 0x20, 0x30]) {
    const bad = original.slice();
    bad[38] |= preprocessing;
    assert.throws(() => splitWebP(bad), /KNA1/);
    assert.throws(() => encodeAlpha(bad, alpha), /KNA1/);
  }
});

test("public APIs enforce enclosing and standalone bounds before reading the payload", async () => {
  const plane = encodeAlphaMask(alpha, 67, 47);
  assert.deepEqual(decodeAlphaMask(plane, 67, 47), alpha);
  const header = bytes.slice(0, 20), fields = new DataView(header.buffer);
  fields.setUint16(4, 1, true);
  fields.setUint16(6, 1, true);
  fields.setUint32(8, 2435, true);
  let cancelled = false;
  const input = new ReadableStream({
    start(c) { c.enqueue(header); },
    cancel() { cancelled = true; },
  });
  await assert.rejects(toWebPStream(input), /KNA1/);
  assert(cancelled);
  const lossless = vector("knl1_67x47.kino");
  assert.equal(decodeLossless(lossless, dimensions).width, 67);
  assert.throws(() => decodeLossless(lossless, { ...dimensions, height: 1 }), /KNL1/);
});

test("in-memory bitmap declares top-down RGBA masks, dimensions, type and length", async () => {
  const rgba = new Uint8ClampedArray(vector("knl1_67x47.rgba"));
  const file = bitmap({ ...dimensions, rgba });
  assert.equal(file.type, "image/bmp");
  const buffer = await file.arrayBuffer(), view = new DataView(buffer);
  assert.equal(view.getUint16(0, true), 0x4d42);
  assert.equal(view.getUint32(2, true), buffer.byteLength);
  assert.equal(view.getUint32(10, true), 122);
  assert.equal(view.getUint32(14, true), 108);
  assert.equal(view.getInt32(18, true), 67);
  assert.equal(view.getInt32(22, true), -47);
  for (let i = 0; i < 4; i++) assert.equal(view.getUint32(54 + 4 * i, true), 255 * 256 ** i);
  assert.deepEqual(new Uint8ClampedArray(buffer, 122), rgba);
  assert.throws(() => bitmap({ ...dimensions, rgba: rgba.subarray(4) }));
});
