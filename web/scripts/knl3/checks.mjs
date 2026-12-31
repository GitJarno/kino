import { readFileSync as file, existsSync as exists, writeFileSync as write } from "node:fs";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { encode } from "./encode.mjs";
import { oracle } from "./oracle.mjs";
import { checksum } from "../../src/knl3-core.js";
const dir = fileURLToPath(new URL(".", import.meta.url));
const read = (p) => {
  assert(exists(p), p);
  return file(p);
};
import { decodeLossless, decodeLosslessStream } from "../../src/learned.js";
const encoder = new WebAssembly.Module(read(dir + "/encode.wasm"));
const digest = (b) => createHash("sha256").update(b).digest("hex");
let seed = 20261228;
function random() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed;
}
function params(flags) {
  const step = Buffer.alloc(4);
  step.writeUInt32LE(random());
  const blocks = [step];
  for (let ch = flags & 1; ch < (flags & 2 ? 2 : 4); ch++) {
    const n = 2 * (25 + 8 * Math.max(0, ch - 1) + 2 * (ch > 1)) + 3 + 2 * (ch > 1) + 2 * (ch > 0 && !(flags & 1));
    const data = Buffer.alloc(16 * (n + 6) + 16 * 24 + 8);
    for (let i = 0; i < data.length; i++) data[i] = random() >>> 24;
    for (let j = 0; j < 32; j++) data.writeInt16LE((random() >>> 22) - 512, data.length - 72 + 2 * j);
    data.writeInt32LE(555, data.length - 8);
    data.writeInt32LE(-1234, data.length - 4);
    blocks.push(data);
  }
  return Buffer.concat(blocks);
}
function input(w, h, flags, mode) {
  const p = Buffer.alloc(w * h * 4);
  for (let j = 0; j < p.length; j += 4) {
    p[j] = random() >>> 24;
    if (flags & 2) {
      p[j + 1] = p[j];
      p[j + 2] = p[j];
    } else {
      p[j + 1] = random() >>> 24;
      p[j + 2] = random() >>> 24;
    }
    p[j + 3] = flags & 1 ? 255 : random() >>> 30 ? random() >>> 24 : 0;
    if (mode === 1 && !(flags & 1)) p[j + 3] = 0;
    if (mode === 2) p.fill(255, j, j + 4);
  }
  return p;
}
function canonical(original, flags) {
  const p = Buffer.from(original);
  if (!(flags & 4)) for (let j = 0; j < p.length; j += 4) if (!p[j + 3]) p.fill(0, j, j + 4);
  return p;
}
const results = { seed, fixtures: [], mutations: { tested: 0, valid: 0, invalid: 0 }, conformance: 0 };
let vector;
for (const flags of [0, 1, 2, 3, 4, 6]) {
  for (const [w, h, mode] of [
    [1, 1, 1],
    [9, 73, 0],
    [67, 47, 0],
    [117, 72, 2],
    [720, 13, 0],
    [1440, 7, 0],
    [8192, 2, 0],
  ]) {
    const rgba = input(w, h, flags, mode),
      truth = canonical(rgba, flags);
    const data = encode(encoder, rgba, w, h, flags, params(flags));
    const oc = oracle(data),
      ws = decodeLossless(data, { width: w, height: h });
    assert(truth.equals(Buffer.from(oc.rgba)) && truth.equals(Buffer.from(ws.rgba)));
    const stream = new ReadableStream({
      pull(controller) {
        const p = this.pos ?? 0;
        if (p >= data.length) return controller.close();
        const n = 1 + (random() >>> 23);
        controller.enqueue(data.subarray(p, p + n));
        this.pos = p + n;
      },
    });
    const inc = await decodeLosslessStream(stream, { width: w, height: h });
    assert(truth.equals(Buffer.from(inc.rgba)));
    results.fixtures.push({ w, h, mode, flags, bytes: data.length, stream: digest(data), rgba: digest(truth) });
    if (flags === 0 && w === 67) vector = Buffer.from(data);
  }
}
function mutated(fix) {
  const data = Buffer.from(vector);
  fix(data);
  data.writeUInt32LE(checksum(data), 16);
  return data;
}
function compare(data) {
  const outcome = (f) => {
    try {
      return digest(f(data).rgba);
    } catch {
      return null;
    }
  };
  const a = outcome(decodeLossless),
    b = outcome(oracle);
  assert.equal(a, b);
  results.mutations.tested++;
  results.mutations[a ? "valid" : "invalid"]++;
}
for (let i = 0; i < 256; i++) {
  const header = vector.readUInt16LE(10);
  const x =
    i % 3 === 0
      ? random() % 20
      : i % 3 === 1
        ? 20 + (random() % (header - 20))
        : header + (random() % (vector.length - header));
  compare(
    mutated((data) => {
      data[x] ^= 1 << (random() & 7);
    }),
  );
}
for (const bad of [
  (b) => b.writeUInt16LE(0, 4),
  (b) => b.writeUInt16LE(8193, 6),
  (b) => b.writeUInt16LE(8192, 4),
  (b) => (b[8] = 5),
  (b) => (b[8] = 255),
  (b) => (b[9] = 0),
  (b) => (b[9] = 97),
  (b) => b.writeUInt16LE(20, 10),
  (b) => b.writeUInt32LE(2 ** 32 - 1, 12),
  (b) => b.writeUInt32LE(0, b.readUInt16LE(10)),
  (b) => b.writeUInt32LE(0, b.readUInt16LE(10) + 4),
  (b) => b.writeUInt32LE(131082, b.readUInt16LE(10)),
]) {
  const data = mutated(bad);
  assert.throws(() => decodeLossless(data));
  assert.throws(() => oracle(data));
  results.conformance++;
}
for (const size of [0, 1, 19, 20, vector.readUInt16LE(10) - 1, vector.readUInt16LE(10) + 1, vector.length - 1]) {
  const data = vector.subarray(0, size);
  assert.throws(() => decodeLossless(data));
  assert.throws(() => oracle(data));
  results.conformance++;
}
assert.throws(() => decodeLossless(vector, { width: 66, height: 47 }));
assert.throws(() => decodeLossless(Buffer.concat([vector, Buffer.from([1])])));
const corrupt = Buffer.from(vector);
corrupt[16] ^= 1;
assert.throws(() => decodeLossless(corrupt));
let cancelled = false;
const stream = new ReadableStream({
  start(controller) {
    controller.enqueue(new Uint8Array(20));
  },
  cancel() {
    cancelled = true;
  },
});
await assert.rejects(decodeLosslessStream(stream));
assert(cancelled && !stream.locked);
results.conformance += 4;
console.log(results.fixtures.length, results.mutations, results.conformance);
if (process.argv.includes("--record")) write(dir + "/checks.json", JSON.stringify(results, null, 2) + "\n");
else assert.deepEqual(results, JSON.parse(read(dir + "/checks.json")));
