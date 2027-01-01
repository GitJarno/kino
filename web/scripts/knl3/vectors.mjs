// Hand-built fixtures. These tests construct wire bytes directly.
// They deliberately import neither the encoder nor the checksum helper.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { decodeLossless, decodeLosslessStream } from "../../src/learned.js";
import { oracle } from "./oracle.mjs";

const hash = (b) => createHash("sha256").update(b).digest("hex");
function seal(data) {
  let a = 1,
    b = 0;
  for (let i = 0; i < data.length; i++)
    if (i < 16 || i >= 20) {
      a = (a + data[i]) % 65521;
      b = (b + a) % 65521;
    }
  data.writeUInt32LE(65536 * b + a, 16);
  return data;
}

function blank(w, h, color = false) {
  if (color) assert.equal(w * h, 1);
  // For grayscale S=25, F=28. The two chroma planes have S=35,43 and F=40,48.
  const network = color ? [1336, 1688, 1944] : [1336];
  const header = 24 + network.reduce((a, b) => a + b, 0) + 160 + 4;
  const groups = Math.ceil(h / Math.floor(8192 / w));
  const data = Buffer.alloc(header + 8 * groups);
  data.write("KNL3", 0, "ascii");
  data.writeUInt16LE(w, 4);
  data.writeUInt16LE(h, 6);
  data[8] = color ? 1 : 3;
  data[9] = 1;
  data.writeUInt16LE(header, 10);
  data.writeUInt32LE(data.length, 12);
  data.writeUInt16LE(21973, 20);
  data.writeUInt16LE(61440, 22);
  let p = 24;
  for (const size of network) {
    p += size;
    // v=256 gives an exact center of 2. At the first pixel G=2 and
    // both centered differences are 2, yielding RGB=(132,2,132).
    if (color) data.writeInt32LE(262144, p - 8);
  }
  data.writeUInt32LE(1, header - 4);
  for (let i = 0; i < groups; i++) {
    data.writeUInt32LE(8, header + 8 * i);
    data.writeUInt32LE(65536, header + 8 * i + 4);
  }
  return seal(data);
}

const results = { vectors: [], rejected: 0 };
for (const [w, h, color] of [
  [1, 1, false],
  [1, 1, true],
  [8192, 1, false],
  [1, 8192, false],
  [3, 6001, false],
]) {
  const data = blank(w, h, color);
  const rgba = Buffer.alloc(w * h * 4);
  for (let i = 3; i < rgba.length; i += 4) rgba[i] = 255;
  if (color) rgba.set([132, 2, 132, 255]);
  const stream = new ReadableStream({
    start(controller) {
      for (const v of data) controller.enqueue(Uint8Array.of(v));
      controller.close();
    },
  });
  const slow = oracle(data),
    fast = decodeLossless(data),
    tiny = await decodeLosslessStream(stream);
  for (const result of [slow, fast, tiny]) {
    assert.equal(result.width, w);
    assert.equal(result.height, h);
    assert.deepEqual(Buffer.from(result.rgba), rgba);
  }
  results.vectors.push({ w, h, color, bytes: data.length, file: hash(data), rgba: hash(rgba) });
}
// Single-band arithmetic vectors. Every state and expected pixel below is
// specified literally, independent of the entropy encoder and network code.
const w0 = 24,
  b0 = w0 + 57 * 16,
  w1 = b0 + 32,
  b1 = w1 + 16 * 16,
  w2 = b1 + 64,
  b2 = w2 + 64,
  map = b2 + 8;
assert.equal(map, 24 + 1336);
function arithmetic({ w = 1, h = 1, state = 65536, table = [1, 0, 0, 0], body = [], edit = () => {} }) {
  const first = blank(w, h).subarray(0, map + 160);
  const header = first.length + table.length;
  const group = Buffer.alloc(8 + body.length * 2);
  group.writeUInt32LE(group.length);
  group.writeUInt32LE(state, 4);
  body.forEach((v, i) => group.writeUInt16LE(v, 8 + 2 * i));
  const data = Buffer.concat([first, Buffer.from(table), group]);
  data.writeUInt16LE(header, 10);
  data.writeUInt32LE(data.length, 12);
  edit(data);
  return seal(data);
}
const arithmeticCases = [
  // Token 8 consumes one bypass bit set to 1, yielding z=9 and X=-5 mod 256.
  ["one bypass bit", [251], { state: 131073, table: [0, 1, 0, 0] }],
  // Token 27 has frequency 1 and start 4095. The first state step gives
  // 32, requiring word 31 before reading five bypass bits, hence z=255.
  ["normalization and maximum token", [128], { state: 135167, table: [1, 0, 0, 8, 254, 31], body: [31] }],
  // All 27 boundaries split distinct 16-slot pages. State 135167
  // selects slot 4095, the final entry of the last split page.
  ["last split page", [128], { state: 135167, table: [255, 255, 255, 15, 222, 28, ...Array(26).fill(15)], body: [31] }],
  ["one-byte frequency", [1], { state: 65553, table: [5, 0, 0, 0, 0] }],
  ["two-byte frequency", [1], { state: 268439551, table: [5, 0, 0, 0, 254, 31] }],
  // Equal frequencies for tokens 1 and 2, read in order 2,1,1,2. The
  // first three pixels force the negative orientation at the fourth.
  ["reflected edge", [1, 0, 0, 255], { w: 2, h: 2, state: 1067008, table: [6, 0, 0, 0, 255, 15] }],
  ["fractional flip", [255], { table: [4, 0, 0, 0], edit: (data) => data.writeInt32LE(-65536, b2) }],
  [
    "phase through off-diagonal weights",
    [2],
    {
      edit: (data) => {
        data.writeInt8(64, w0 + 54 * 16 + 15);
        data.writeInt8(64, w1 + 13 * 16 + 15);
        data.writeInt16LE(2048, w2 + 13 * 2);
      },
    },
  ],
  [
    "16-bit sum wraps before activation",
    [2],
    {
      edit: (data) => {
        data.writeInt8(1, w0 + 53 * 16 + 14);
        data.writeInt16LE(32767, b0 + 14 * 2);
        data.writeInt8(-16, w1 + 7 * 16 + 14);
        data.writeInt16LE(1024, w2 + 7 * 2);
      },
    },
  ],
  [
    "32-bit sum wraps before saturation",
    [2],
    {
      edit: (data) => {
        data.writeInt16LE(16, b0 + 3 * 2);
        data.writeInt8(1, w1 + 9 * 16 + 3);
        data.writeInt32LE(2147483647, b1 + 9 * 4);
        data.writeInt16LE(-64, w2 + 9 * 2);
      },
    },
  ],
  [
    "lowest context",
    [1],
    {
      table: [1, 0, 0, 0, 4, 0, 0, 0],
      edit: (data) => {
        data[9] = 2;
        data[map] = 1;
        data.writeInt32LE(-2097152, b2 + 4);
      },
    },
  ],
  [
    "highest context",
    [2],
    {
      table: [1, 0, 0, 0, 2, 0, 0, 0],
      edit: (data) => {
        data[9] = 2;
        data[map + 159] = 1;
        data.writeInt32LE(88064, b2);
        data.writeInt32LE(2097152, b2 + 4);
      },
    },
  ],
];
for (const [name, values, config] of arithmeticCases) {
  const data = arithmetic(config);
  const expected = Buffer.from(values.flatMap((x) => [x, x, x, 255]));
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(data.subarray(0, 19));
      controller.enqueue(data.subarray(19, data.length - 1));
      controller.enqueue(data.subarray(data.length - 1));
      controller.close();
    },
  });
  const a = decodeLossless(data),
    b = oracle(data),
    c = await decodeLosslessStream(stream);
  for (const image of [a, b, c]) assert.deepEqual(Buffer.from(image.rgba), expected, name);
  results.vectors.push({ name, bytes: data.length, file: hash(data), rgba: hash(expected) });
}
// Two groups, one row each, always token 2. At the second row's first
// pixel the north neighbor must still be 1. Carry and reflection around
// every 256-value wrap give the explicit row pattern below.
{
  const w = 4097,
    data = blank(w, 2),
    header = data.readUInt16LE(10);
  data.writeUInt32LE(4, header - 4);
  seal(data);
  const expected = Buffer.alloc(w * 8);
  for (let x = 0; x < w; x++) {
    const i = x % 256;
    const north = (x + 1) & 255;
    const south = i === 255 ? 255 : x >= 256 && i === 0 ? 0 : x >= 256 && i === 1 ? 2 : (x + 2) & 255;
    for (let k = 0; k < 4; k++) {
      expected[4 * x + k] = k === 3 ? 255 : north;
      expected[4 * (x + w) + k] = k === 3 ? 255 : south;
    }
  }
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(data.subarray(0, header + 8));
      controller.enqueue(data.subarray(header + 8));
      controller.close();
    },
  });
  const a = decodeLossless(data),
    b = oracle(data),
    c = await decodeLosslessStream(stream);
  for (const image of [a, b, c]) assert.deepEqual(Buffer.from(image.rgba), expected, "group carry");
  results.vectors.push({ name: "group carry", bytes: data.length, file: hash(data), rgba: hash(expected) });
}
const ok = blank(1, 1),
  prefix = ok.readUInt16LE(10);
const last = 24 + 1336;
for (const edit of [
  (b) => b.writeInt16LE(-32768, last - 72),
  (b) => b.writeInt16LE(32767, last - 72) && b.writeInt16LE(1, last - 70),
  (b) => b.writeInt16LE(32767, last - 40) && b.writeInt16LE(1, last - 38),
  (b) => b.writeInt32LE(1000000001, last - 8),
  (b) => b.writeInt32LE(-1000000001, last - 4),
  (b) => (b[last] = 1),
  (b) => (b[last + 159] = 1),
  (b) => b.writeUInt32LE(0, prefix - 4),
  (b) => b.writeUInt32LE(1 << 28, prefix - 4),
  (b) => b.writeUInt32LE(3, prefix - 4),
  (b) => b.writeUInt32LE(7, prefix),
  (b) => b.writeUInt32LE(65535, prefix + 4),
  (b) => b.writeUInt32LE(65537, prefix + 4),
  (b) => b.writeUInt16LE(8192, 4) && b.writeUInt16LE(1025, 6),
  (b) => b.writeUInt16LE(0, 4),
  (b) => b.writeUInt16LE(0, 6),
  (b) => (b[8] = 7),
  (b) => (b[9] = 97),
  (b) => b.writeUInt16LE(32769, 10),
]) {
  const data = Buffer.from(ok);
  edit(data);
  seal(data);
  assert.throws(() => decodeLossless(data));
  assert.throws(() => oracle(data));
  results.rejected++;
}
for (const bytes of [
  [128, 0],
  [255, 31],
  [128, 32],
  [128, 255],
]) {
  const data = Buffer.concat([ok.subarray(0, prefix), Buffer.from(bytes), ok.subarray(prefix)]);
  data.writeUInt32LE(3, prefix - 4);
  data.writeUInt16LE(prefix + 2, 10);
  data.writeUInt32LE(data.length, 12);
  seal(data);
  assert.throws(() => decodeLossless(data));
  assert.throws(() => oracle(data));
  results.rejected++;
}
const answer = new URL("./vectors.json", import.meta.url);
if (process.argv.includes("--record")) writeFileSync(answer, JSON.stringify(results, null, 2) + "\n");
else assert.deepEqual(results, JSON.parse(readFileSync(answer)));
console.log(results.vectors.length, "hand-built files,", results.rejected, "malformed files");
