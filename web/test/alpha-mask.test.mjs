import test from "node:test";
import assert from "node:assert/strict";
import { encodeAlphaMask as encode } from "../src/encode-alpha-mask.js";
import { decodeAlphaMask as decode } from "../src/alpha-mask.js";

function randomBytes(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed >>> 24;
  };
}

function roundtrip(alpha, width, height) {
  const expected = Uint8Array.from(alpha);
  const bytes = encode(alpha, width, height);
  assert(bytes instanceof Uint8Array);
  assert.deepEqual(Uint8Array.from(alpha), expected);
  const padded = new Uint8Array(bytes.length + 5).fill(255);
  padded.set(bytes, 3);
  assert.deepEqual(decode(padded.subarray(3, -2), width, height), expected);
  assert.deepEqual(padded.subarray(3, -2), bytes);
  return bytes;
}

const word = n => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, n >>> 24];
const runs = Array(36).fill(0xe0); // 36 runs of 8, all using model zero
function single(token, state = 65536, code) {
  // A single-symbol model is the identity operation on the rANS state.
  const mask = code === undefined ? [0, 0] : [1, 255, ...word(5), 0, ...word(code).reverse()];
  return Uint8Array.of(78, 70, 1, 0, 1, 0, ...mask, 1, ...runs, ...word(1 << token), ...word(state));
}

test("hand-built one-pixel NF streams cover both mask classes and all 256 folded values", () => {
  for (let v = 0; v < 256; v++) {
    // At the top left the transparent border predicts 2 in direct mode.
    const z = v < 5 ? [4, 2, 0, 1, 3][v] : v;
    const n = z < 16 ? 0 : Math.floor(Math.log2(z)) - 2;
    const token = n ? 4 * (n + 1) + Math.floor(z / 2 ** n) : z;
    const bytes = single(token, 65536 * 2 ** n + z % 2 ** n);
    assert.deepEqual(decode(bytes, 1, 1), Uint8Array.of(v));
  }
  assert.deepEqual(decode(single(0, 65536, 0), 1, 1), Uint8Array.of(0));
  assert.deepEqual(decode(single(0, 65536, 0x7ffff800), 1, 1), Uint8Array.of(255));

  // Four negative range decisions select a mixed block, then a residual.
  let range = 0xffffffff, code = 0;
  for (const probability of [2048, 2048, 3960, 136]) {
    const bound = Math.floor(range / 4096) * probability;
    code += bound;
    range -= bound;
  }
  assert.deepEqual(decode(single(31, 65536 * 32 + 29, code), 1, 1), Uint8Array.of(254));
  for (const extra of [30, 31]) assert.throws(() => decode(single(31, 65536 * 32 + extra, code), 1, 1), /NF/);
});

// Frozen independently of the shared scanner. Includes a full transparent
// block, a high block, mixed blocks and clipped right and bottom edges.
const vector = Buffer.from("4e4611000b0001ef10000000006ff75528457648dbc6b6a4269ad82a01" + "e0".repeat(36) +
  "00001b36a402a402eb06c804a402a402ed06d1d8bb0129ae1eb365653e9e00b1", "hex");

test("NF 17 by 11 vector retains a nonopaque high class and partial blocks", () => {
  const alpha = Uint8Array.from({ length: 17 * 11 }, (_, i) => {
    const x = i % 17, y = Math.floor(i / 17);
    return x < 8 && y < 8 ? 0 : x < 16 && y < 8 ? 239 : (x ^ y) % 5 ? 0 : i;
  });
  assert.deepEqual(decode(vector, 17, 11), alpha);
  assert.deepEqual(encode(alpha, 17, 11), Uint8Array.from(vector));
});

test("constant, gradient, sparse and random alpha stay exact on odd and narrow planes", () => {
  const next = randomBytes(0x4e46);
  for (const [w, h] of [[1, 1], [1, 8192], [8192, 1], [9, 8], [16, 17], [255, 31], [63, 107]]) {
    for (const a of [0, 1, 128, 254, 255]) roundtrip(new Uint8Array(w * h).fill(a), w, h);
    roundtrip(Uint8ClampedArray.from({ length: w * h }, (_, i) => i % 256), w, h);
    roundtrip(Uint8Array.from({ length: w * h }, () => next() > 210 ? next() : 0), w, h);
    roundtrip(Uint8Array.from({ length: w * h }, next), w, h);
  }
  for (let k = 0; k < 48; k++) {
    const w = 1 + next() % 71, h = 1 + next() % 73;
    const rgba = Uint8Array.from({ length: w * h * 4 }, next);
    const alpha = rgba.filter((_, i) => (i & 3) === 3);
    for (let i = 0; i < alpha.length; i++) if (next() < 3 * k) alpha[i] = next() < 128 ? 0 : 255;
    roundtrip(alpha, w, h);
  }
});

test("invalid types, bounds, dimensions and mask headers fail closed", () => {
  const wire = single(0);
  for (const [w, h] of [[0, 1], [1, -1], [NaN, 1], [1, 1.5], [8193, 1], [1, 8193], [8192, 1025], [1, "1"]]) {
    assert.throws(() => decode(wire, w, h), /NF/);
    assert.throws(() => encode(Uint8Array.of(0), w, h), /NF/);
  }
  for (const data of [null, [], new Uint16Array(1), new Uint8Array(2)]) {
    assert.throws(() => decode(data, 1, 1), /NF/);
    assert.throws(() => encode(data, 1, 1), /alpha/);
  }
  assert.throws(() => decode(vector, 18, 11), /NF/);
  assert.throws(() => decode(vector, 17, 10), /NF/);
  const bad = (original, i, v) => {
    const bytes = Uint8Array.from(original);
    bytes[i] = v;
    assert.throws(() => decode(bytes, 1, 1), /NF/);
  };
  for (const [offset, v] of [[0, 0], [1, 0], [2, 2], [4, 0], [6, 2], [7, 255]]) bad(wire, offset, v);
  const mask = single(0, 65536, 0);
  for (const [offset, v] of [[7, 127], [8, 4], [11, 255], [12, 1], [16, 1]]) bad(mask, offset, v);
  assert.throws(() => decode(single(0, 65536, 0xffffffff), 1, 1), /NF/);
  assert.throws(() => decode(Uint8Array.of(...mask.subarray(0, 8), ...word(6), ...mask.subarray(12, 17), 0,
    ...mask.subarray(17)), 1, 1), /NF/);
});

test("reject invalid table counts, map runs, frequencies, arithmetic states and tails", () => {
  const wire = single(0);
  const invalid = bytes => assert.throws(() => decode(bytes, 1, 1), /NF/);
  for (const [i, v] of [[8, 0], [8, 33], [9, 0xe1], [45, 0]]) {
    const b = wire.slice();
    b[i] = v;
    invalid(b);
  }
  invalid(Uint8Array.of(...wire.subarray(0, 9), 0, ...wire.subarray(9)));
  for (const freq of [[128, 0], [255, 31], [255, 255]]) {
    invalid(Uint8Array.of(...wire.subarray(0, 45), ...word(3), ...freq, ...word(65536)));
  }
  for (const state of [0, 1, 65535, 65537, 0xffffffff]) invalid(single(0, state));
  invalid(Uint8Array.of(...wire, 0));
  invalid(Uint8Array.of(...wire, 0, 0));
  for (let end = 0; end < vector.length; end++) assert.throws(() => decode(vector.subarray(0, end), 17, 11), /NF/);
});

test("every single-bit mutation of the odd-size vector fails structurally or is a complete new plane", () => {
  // The enclosing frame protects integrity. Another valid code might have
  // a different output or change metadata in unused contexts.
  let rejected = 0;
  for (let i = 0; i < vector.length * 8; i++) {
    const b = Uint8Array.from(vector);
    b[i >>> 3] ^= 1 << (i & 7);
    let alpha;
    try { alpha = decode(b, 17, 11); }
    catch (e) { assert.match(e.message, /Invalid NF/); rejected++; continue; }
    assert(alpha instanceof Uint8Array && alpha.length === 17 * 11);
    assert.deepEqual(decode(b, 17, 11), alpha);
  }
  assert(rejected > vector.length);
});

test("the full table count, token bitmap and frequency boundaries are legal", () => {
  const prefix = single(0).subarray(0, 8);
  const models = Array.from({ length: 32 }, (_, i) => word(i === 31 ? 2 : 1)).flat();
  const max = Uint8Array.of(...prefix, 32, ...Array(36).fill(255), ...models, ...word(65536));
  assert.deepEqual(decode(max, 1, 1), Uint8Array.of(3));

  // Select token 31 from 32 equal intervals, followed by five one bits.
  const uniform = Uint8Array.of(...prefix, 1, ...runs, ...word(0xffffffff), ...Array(31).fill(127),
    ...word(16384 * 4096 + 31 * 128 + 31));
  assert.deepEqual(decode(uniform, 1, 1), Uint8Array.of(255));

  // Two tokens, decoded token 0 with explicitly coded frequency f.
  for (const f of [1, 127, 128, 129, 255, 256, 4095]) {
    const n = f - 1;
    const frequency = n < 128 ? [n] : [(n % 128) + 128, Math.floor(n / 128)];
    const state = Math.floor(65536 / f) * 4096 + 65536 % f;
    const bytes = Uint8Array.of(...prefix, 1, ...runs, ...word(3), ...frequency, ...word(state));
    assert.deepEqual(decode(bytes, 1, 1), Uint8Array.of(2));
  }
});

test("a valid change in the high value needs the outer integrity check", () => {
  const bytes = single(0, 65536, 0x7ffff800);
  for (const value of [128, 191, 254, 255]) {
    bytes[7] = value;
    assert.deepEqual(decode(bytes, 1, 1), Uint8Array.of(value));
  }
});

test("recomputed dimension and section lengths cannot legitimize invalid model data", () => {
  const next = randomBytes(0x4e464e46);
  for (let k = 0; k < 128; k++) {
    const w = 1 + next(), h = 1 + next();
    const length = 5 + next();
    const bytes = Uint8Array.of(78, 70, ...word(w).slice(0, 2), ...word(h).slice(0, 2), 1, 255,
      ...word(length), 0, ...Array.from({ length: length - 1 }, next),
      1, ...runs, ...word(0), ...Array.from({ length: 4 + 2 * next() }, next));
    assert.throws(() => decode(bytes, w, h), /Invalid NF/);
  }
});
