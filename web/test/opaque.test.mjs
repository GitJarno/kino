import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { decodeLossless } from "kino-web-sdk/learned";
import { encode } from "../scripts/knl3/encode.mjs";
import { checksum, reader } from "../src/knl3-core.js";
import { serveParallel } from "kino-web-sdk/display-parallel";
import general from "../src/knl3-kernel.js";
import kernel from "../src/knl4-kernel.js";

const encodeModule = new WebAssembly.Module(readFileSync(new URL("../scripts/knl3/encode.wasm", import.meta.url)));
const parallel = new WebAssembly.Module(Buffer.from(kernel, "hex"));

test("the opaque reader uses less linear memory than the general reader", () => {
  const full = new WebAssembly.Module(Buffer.from(general, "hex"));
  const size = module => new WebAssembly.Instance(module).exports.memory.buffer.byteLength;
  assert(size(parallel) < size(full));
});

function band(mode, width, height) {
  // Plane blocks gain two alpha features when the image carries alpha.
  let size = 4;
  for (let ch = mode & 1; ch < (mode & 2 ? 2 : 4); ch++) {
    size += [1336, 1336, 1688, 1944][ch] + (ch && !(mode & 1) ? 32 : 0);
  }
  const pixels = Buffer.alloc(4 * width * height, 255);
  for (let i = 0; i < pixels.length; i += 4) {
    pixels[i] = (i * 13 + (i >>> 4)) & 255;
    pixels[i + 1] = mode & 2 ? pixels[i] : (i >>> 8) & 255;
    pixels[i + 2] = mode & 2 ? pixels[i] : 255 - pixels[i];
  }
  return { pixels, data: encode(encodeModule, pixels, width, height, mode, Buffer.alloc(size)) };
}

function opaque(data) {
  const sink = reader(parallel);
  sink.write(data);
  return Buffer.from(sink.finish().rgba);
}

test("only the KNL4 reader requires opaque RGB", () => {
  for (const mode of [0, 1, 2, 3, 4, 6]) {
    const { pixels, data } = band(mode, 67, 47);
    assert.deepEqual(Buffer.from(decodeLossless(data).rgba), pixels);
    if (mode === 1) assert.deepEqual(opaque(data), pixels);
    else assert.throws(() => opaque(data), /Invalid/);
  }
});

test("opaque KNL4 bands preserve width and row boundaries and reject malformed groups", () => {
  for (const [w, h] of [[1, 1], [1, 8192], [8192, 2], [257, 129]]) {
    const { pixels, data } = band(1, w, h);
    assert.deepEqual(opaque(data), pixels);
    assert.throws(() => opaque(data.subarray(0, -1)), /Invalid/);
    const broken = Buffer.from(data);
    broken.writeUInt32LE(0, broken.readUInt16LE(10) + 4);
    broken.writeUInt32LE(checksum(broken), 16);
    assert.throws(() => opaque(broken), /Invalid/);
  }
});

test("the dedicated reader retries compilation and isolates each image", async t => {
  const { data, pixels } = band(1, 257, 129);
  const original = Object.getOwnPropertyDescriptor(Uint8Array, "fromHex");
  const Module = WebAssembly.Module;
  t.after(() => {
    if (original) Object.defineProperty(Uint8Array, "fromHex", original);
    else delete Uint8Array.fromHex;
    WebAssembly.Module = Module;
  });
  let calls = 0;
  Object.defineProperty(Uint8Array, "fromHex", { value: undefined, configurable: true });
  WebAssembly.Module = class extends Module {
    constructor(bytes) {
      if (++calls === 1) throw Error("temporary compile failure");
      super(bytes);
    }
  };
  const { bandReader } = await import("../src/parallel-reader.js?fresh");
  assert.throws(() => bandReader(), /temporary compile failure/);
  const a = bandReader(), b = bandReader();
  a.write(data.subarray(0, 100));
  b.write(data);
  a.write(data.subarray(100));
  assert.deepEqual(Buffer.from(a.finish().rgba), pixels);
  assert.deepEqual(Buffer.from(b.finish().rgba), pixels);
  assert.equal(calls, 2);
});

test("a worker waits for the end marker before transferring a complete band", t => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, "self");
  t.after(() => {
    if (prior) Object.defineProperty(globalThis, "self", prior);
    else delete globalThis.self;
  });
  const { data, pixels } = band(1, 257, 129);
  const replies = [];
  globalThis.self = { postMessage(value, transfer) { replies.push(structuredClone(value, { transfer })); } };
  serveParallel();
  for (let i = 0; i < data.length; i += 17) self.onmessage({ data: data.subarray(i, i + 17) });
  assert.equal(replies.length, 0);
  self.onmessage({ data: null });
  assert.equal(replies.length, 1);
  assert.deepEqual(Buffer.from(replies[0]), pixels);
  assert.equal(self.onmessage, null);
  assert.equal(self.onmessageerror, null);
});

test("a worker rejects unreadable, invalid and incomplete transfers", async t => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, "self");
  t.after(() => {
    if (prior) Object.defineProperty(globalThis, "self", prior);
    else delete globalThis.self;
  });
  const { data } = band(1, 67, 47);
  for (const send of [
    () => self.onmessageerror(),
    () => self.onmessage({ data: {} }),
    () => self.onmessage({ data: null }),
    () => self.onmessage({ data: new Uint8Array(20) }),
    () => { self.onmessage({ data: data.subarray(0, -1) }); self.onmessage({ data: null }); },
  ]) {
    const { promise, resolve } = Promise.withResolvers();
    let replies = 0;
    globalThis.self = { postMessage(value) { replies++; resolve(value); } };
    serveParallel();
    send();
    assert.equal(await promise, null);
    await new Promise(resolve => setImmediate(resolve));
    assert.deepEqual([self.onmessage, self.onmessageerror, replies], [null, null, 1]);
  }
});
